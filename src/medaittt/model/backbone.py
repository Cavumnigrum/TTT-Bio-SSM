"""Сборка ядра MedAITTTModel (12.0M) и замкнутый 1-шаговый оператор Phi_ref."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from medaittt.config import ModelConfig
from medaittt.model.bio_ssm import BioSSMBlock, zoh_discretize_2x2
from medaittt.model.ettt import ElasticGatedTTTBlock, LoRAFastState
from medaittt.model.frontend import DualPathFrontEnd
from medaittt.model.jepa_head import MultiHorizonJEPAHead
from medaittt.shards.schema import EXO_DIM, TokenBatch

_NUM_SSM_LAYERS: int = 4
_NUM_ETTT_LAYERS: int = 2


class ETTTAuxPair(NamedTuple):
    """Пара последовательных входов для вспомогательной потери ``L_aux`` слоя E-TTT.

    Совместима как с позиционной распаковкой ``(h_curr, h_next, u_exo_next, dt_next)``,
    так и с именованным доступом без удержания полных траекторий состояний ``Bio-SSM``.
    """

    h_curr: Tensor
    h_next: Tensor
    u_exo_next: Tensor
    dt_next: Tensor


@dataclass(frozen=True)
class SequenceForwardOutput:
    """Результат параллельного прогона окна через ``MedAITTTModel.forward_sequence``.

    Attributes:
        x_enc: Выход ``DualPathFrontEnd`` формы ``(B, L, d_model)``.
        h_top: Выход верхнего слоя ``ETTT-5`` формы ``(B, L, d_model)``.
        ettt_aux_pairs: Кортеж из двух пар ``ETTTAuxPair`` для ``ETTT-2`` и ``ETTT-5``.
        min_alphas: Минимальные скорости затухания по 4 слоям ``Bio-SSM`` формы ``(B, 4, L)``.
    """

    x_enc: Tensor
    h_top: Tensor
    ettt_aux_pairs: tuple[ETTTAuxPair, ETTTAuxPair]
    min_alphas: Tensor


@dataclass(frozen=True)
class StepOutput:
    """Результат одного онлайн-шага ``MedAITTTModel.step``.

    Attributes:
        x_enc: Кодированный вход шага формы ``(B, d_model)``.
        h_top: Выход верхнего слоя ``ETTT-5`` формы ``(B, d_model)``.
        min_alphas: Минимальные скорости затухания по 4 слоям ``Bio-SSM`` формы ``(B, 4)``.
    """

    x_enc: Tensor
    h_top: Tensor
    min_alphas: Tensor


@dataclass
class RecurrentCarry:
    """FP32-контейнер рекуррентного состояния 4 слоёв ``Bio-SSM`` и прошлого входа ``prev_x_enc``.

    Attributes:
        ssm_states: Список из 4 тензоров FP32 формы ``(B, inner_dim, n_modes, 2)``.
        prev_x_enc: Закэшированный выход ``Front-End`` предыдущего шага формы ``(B, d_model)``.
    """

    ssm_states: list[Tensor]
    prev_x_enc: Tensor

    def __post_init__(self) -> None:
        """Проверяет согласованность форм и удерживает состояния ``ssm_states`` в FP32."""
        if len(self.ssm_states) != _NUM_SSM_LAYERS:
            raise ValueError(
                f"Ожидалось ровно {_NUM_SSM_LAYERS} состояний Bio-SSM, получено: {len(self.ssm_states)}"
            )
        if self.prev_x_enc.ndim != 2:
            raise ValueError(
                f"Ожидалась двумерная форма prev_x_enc (B, d_model), получено: {tuple(self.prev_x_enc.shape)}"
            )
        batch_size = int(self.prev_x_enc.shape[0])
        ref_shape = tuple(int(dim) for dim in self.ssm_states[0].shape)
        if len(ref_shape) != 4 or ref_shape[0] != batch_size or ref_shape[-1] != 2:
            raise ValueError(
                f"Неверная форма состояния ssm_states[0]: {ref_shape} для batch_size={batch_size}"
            )
        normalized: list[Tensor] = []
        for idx, state in enumerate(self.ssm_states):
            if tuple(int(dim) for dim in state.shape) != ref_shape:
                raise ValueError(
                    f"Несовпадение формы ssm_states[{idx}]: ожидалось {ref_shape}, получено {tuple(state.shape)}"
                )
            normalized.append(state if state.dtype == torch.float32 else state.to(dtype=torch.float32))
        self.ssm_states = normalized

    def flatten_states(self) -> Tensor:
        """Упаковывает 4 состояния ``ssm_states`` в плоский FP32-вектор формы ``(B, D_flat)``."""
        batch_size = int(self.prev_x_enc.shape[0])
        return torch.cat([state.float().reshape(batch_size, -1) for state in self.ssm_states], dim=-1)

    def unflatten_states(self, vec: Tensor) -> RecurrentCarry:
        """Распаковывает ``vec`` в новый ``RecurrentCarry`` без мутации исходного объекта.

        Args:
            vec: Плоский вектор состояний формы ``(B, D_flat)``.

        Returns:
            Новый экземпляр ``RecurrentCarry`` с FP32-состояниями и копией ``prev_x_enc``.

        Raises:
            ValueError: Если форма ``vec`` не совпадает с ``(B, D_flat)``.
        """
        state_shape = tuple(int(dim) for dim in self.ssm_states[0].shape)
        batch_size = state_shape[0]
        per_layer = state_shape[1] * state_shape[2] * state_shape[3]
        expected_flat = _NUM_SSM_LAYERS * per_layer
        if vec.ndim != 2 or tuple(int(dim) for dim in vec.shape) != (batch_size, expected_flat):
            raise ValueError(
                f"Ожидалась форма вектора состояний ({batch_size}, {expected_flat}), "
                f"получено: {tuple(vec.shape)}"
            )
        chunks = vec.float().split(per_layer, dim=-1)
        restored = [chunk.reshape(state_shape) for chunk in chunks]
        return RecurrentCarry(ssm_states=restored, prev_x_enc=self.prev_x_enc.clone())


def _sanitize_mask(mask: Tensor) -> Tensor:
    """Очищает маску от NaN/Inf и ограничивает её интервалом ``[0, 1]``."""
    return torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)


def _compute_m_obs(sqi: Tensor, m_wave: Tensor, m_num: Tensor) -> Tensor:
    """Вычисляет интегральную маску качества наблюдения ``sqi * max(m_wave, mean(m_num))``."""
    sqi_c = _sanitize_mask(sqi.float())
    m_wave_c = _sanitize_mask(m_wave.float())
    m_num_frac = _sanitize_mask(m_num.float()).mean(dim=-1)
    return sqi_c * torch.maximum(m_wave_c, m_num_frac)


def _normalize_seq_meta(batch: TokenBatch) -> tuple[Tensor, Tensor, Tensor]:
    """Извлекает ``(dt_sec, m_obs, u_exo)`` в батчированных формах ``(B, L, ...)``."""
    if batch.x_num.ndim == 2:
        dt_sec = batch.dt_sec.unsqueeze(0)
        sqi = batch.sqi.unsqueeze(0)
        m_wave = batch.m_wave.unsqueeze(0)
        m_num = batch.m_num.unsqueeze(0)
        u_exo = batch.u_exo.unsqueeze(0)
    elif batch.x_num.ndim == 3:
        dt_sec = batch.dt_sec
        sqi = batch.sqi
        m_wave = batch.m_wave
        m_num = batch.m_num
        u_exo = batch.u_exo
    else:
        raise ValueError(
            f"Ожидалась форма x_num (L, 8) или (B, L, 8), получено: {tuple(batch.x_num.shape)}"
        )
    return dt_sec, _compute_m_obs(sqi, m_wave, m_num), u_exo


def _normalize_step_meta(step_batch: TokenBatch) -> tuple[Tensor, Tensor, Tensor]:
    """Извлекает ``(dt_t, m_obs_t, u_exo_t)`` в шаговых формах ``(B, ...)``."""
    ndim = step_batch.x_num.ndim
    if ndim == 1:
        dt_t = step_batch.dt_sec.view(1)
        sqi_t = step_batch.sqi.view(1)
        m_wave_t = step_batch.m_wave.view(1)
        m_num_t = step_batch.m_num.view(1, -1)
        u_exo_t = step_batch.u_exo.view(1, -1)
    elif ndim == 2:
        dt_t = step_batch.dt_sec
        sqi_t = step_batch.sqi
        m_wave_t = step_batch.m_wave
        m_num_t = step_batch.m_num
        u_exo_t = step_batch.u_exo
    elif ndim == 3 and step_batch.x_num.shape[1] == 1:
        dt_t = step_batch.dt_sec[:, 0]
        sqi_t = step_batch.sqi[:, 0]
        m_wave_t = step_batch.m_wave[:, 0]
        m_num_t = step_batch.m_num[:, 0]
        u_exo_t = step_batch.u_exo[:, 0]
    else:
        raise ValueError(
            f"Ожидалась шаговая форма x_num (8,), (B, 8) или (B, 1, 8), получено: {tuple(step_batch.x_num.shape)}"
        )
    return dt_t, _compute_m_obs(sqi_t, m_wave_t, m_num_t), u_exo_t


def _bio_ssm_step_fp32(
    block: BioSSMBlock,
    x_t: Tensor,
    dt_t: Tensor,
    m_obs_t: Tensor,
    u_exo_t: Tensor,
    h_prev: Tensor,
) -> tuple[Tensor, Tensor]:
    """Выполняет шаг ``BioSSMBlock`` строго на FP32-копиях весов без мутации модели.

    Используется внутри ``closed_loop_step_phi_ref``, когда веса модели переведены в FP16/BF16,
    чтобы возмущение ``eps = 1e-3`` не терялось при усечении входов до ``float16``.
    """
    x_f = x_t.float()
    x_norm = F.layer_norm(
        x_f,
        block.norm.normalized_shape,
        None if block.norm.weight is None else block.norm.weight.float(),
        None if block.norm.bias is None else block.norm.bias.float(),
        block.norm.eps,
    )
    u_raw, gate_raw = F.linear(
        x_norm,
        block.in_proj.weight.float(),
        None if block.in_proj.bias is None else block.in_proj.bias.float(),
    ).chunk(2, dim=-1)
    ch_f = F.linear(
        x_norm,
        block.ch_mod.weight.float(),
        None if block.ch_mod.bias is None else block.ch_mod.bias.float(),
    )
    mode_f = F.linear(
        x_norm,
        block.mode_proj.weight.float(),
        None if block.mode_proj.bias is None else block.mode_proj.bias.float(),
    ).view(x_f.shape[0], block.n_modes, 6)

    u_act = F.silu(u_raw)
    gate = F.silu(gate_raw)
    raw_alpha, raw_omega, raw_b_re, raw_b_im, raw_c_re, raw_c_im = mode_f.unbind(dim=-1)

    alpha = (
        F.softplus(raw_alpha.unsqueeze(-2) + 0.5 * torch.tanh(ch_f).unsqueeze(-1) + block.b_alpha.float())
        + block.ALPHA_MIN
    )
    omega = block.alpha_init.float() * raw_omega.unsqueeze(-2) + block.b_omega.float()

    m_obs_clean = _sanitize_mask(m_obs_t.float())
    u_masked = u_act * m_obs_clean.unsqueeze(-1)
    b_raw = torch.stack(
        (u_masked.unsqueeze(-1) * raw_b_re.unsqueeze(-2), u_masked.unsqueeze(-1) * raw_b_im.unsqueeze(-2)),
        dim=-1,
    )
    u_exo_clean = torch.nan_to_num(u_exo_t.float(), nan=0.0, posinf=0.0, neginf=0.0)
    exo_ch = F.linear(u_exo_clean, block.exo_proj.weight.float(), None).view(
        x_f.shape[0], block.inner_dim, 2
    )
    g_raw = exo_ch.unsqueeze(-2) * block.exo_mode_weight.float()

    alpha_scale = alpha.unsqueeze(-1)
    dt_bc = dt_t.float().unsqueeze(-1).unsqueeze(-1)
    a, b, rhs = zoh_discretize_2x2(alpha, omega, dt_bc, alpha_scale * b_raw, alpha_scale * g_raw)

    h_prev_f = h_prev.float()
    h_re = a * h_prev_f[..., 0] - b * h_prev_f[..., 1]
    h_im = b * h_prev_f[..., 0] + a * h_prev_f[..., 1]
    h_curr = torch.stack((h_re + rhs[..., 0], h_im + rhs[..., 1]), dim=-1)

    state_out = (raw_c_re.unsqueeze(-2) * h_curr[..., 0] + raw_c_im.unsqueeze(-2) * h_curr[..., 1]).sum(dim=-1)
    y_ch = (state_out + block.skip_d.float() * u_act) * gate
    y_t = F.linear(
        y_ch,
        block.out_proj.weight.float(),
        None if block.out_proj.bias is None else block.out_proj.bias.float(),
    )
    return y_t, h_curr


def _is_layer_fp32(block: BioSSMBlock) -> bool:
    """Проверяет, что все параметры блока ``BioSSMBlock`` находятся в FP32."""
    return all(param.dtype == torch.float32 for param in block.parameters())


def _normalize_dt_1d(dt_next: Tensor, batch_size: int) -> Tensor:
    """Приводит ``dt_next`` к форме ``(B,)``."""
    if tuple(int(dim) for dim in dt_next.shape) == (batch_size,):
        return dt_next
    if tuple(int(dim) for dim in dt_next.shape) == (batch_size, 1):
        return dt_next.squeeze(-1)
    raise ValueError(
        f"Ожидалась форма dt_next ({batch_size},) или ({batch_size}, 1), получено: {tuple(dt_next.shape)}"
    )


class MedAITTTModel(nn.Module):
    """Полное нейросетевое ядро MedAITTT: Front-End + 4×BioSSM + 2×E-TTT + JEPA Head.

    Порядок стека: ``BioSSM-0 → BioSSM-1 → ETTT-2 → BioSSM-3 → BioSSM-4 → ETTT-5``.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Собирает все подсистемы модели по ``ModelConfig``.

        Args:
            cfg: Неизменяемая конфигурация модели ``ModelConfig``.
        """
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.inner_dim = cfg.d_model * cfg.ssm_expand
        self.n_modes = cfg.n_modes
        self.per_layer_state_dim = self.inner_dim * self.n_modes * 2
        self.flat_state_dim = _NUM_SSM_LAYERS * self.per_layer_state_dim

        self.frontend = DualPathFrontEnd(cfg)
        self.ssm_layers = nn.ModuleList([BioSSMBlock(cfg) for _ in range(_NUM_SSM_LAYERS)])
        self.ettt_layers = nn.ModuleList([ElasticGatedTTTBlock(cfg) for _ in range(_NUM_ETTT_LAYERS)])
        self.jepa_head = MultiHorizonJEPAHead(cfg)

    def _validate_fast_states(
        self,
        fast_states: tuple[LoRAFastState, LoRAFastState],
    ) -> tuple[LoRAFastState, LoRAFastState]:
        """Проверяет, что передана корректная пара состояний быстрых весов E-TTT."""
        if len(fast_states) != _NUM_ETTT_LAYERS:
            raise ValueError(
                f"Ожидалась пара из {_NUM_ETTT_LAYERS} состояний LoRAFastState, "
                f"получено: {len(fast_states)}"
            )
        return fast_states[0], fast_states[1]

    def _unflatten_states_tensor(self, flat_h: Tensor) -> list[Tensor]:
        """Распаковывает плоский вектор ``(B, flat_state_dim)`` в 4 FP32-состояния ``Bio-SSM``."""
        if flat_h.ndim != 2 or int(flat_h.shape[1]) != self.flat_state_dim:
            raise ValueError(
                f"Ожидалась форма flat_h_prev (B, {self.flat_state_dim}), получено: {tuple(flat_h.shape)}"
            )
        batch_size = int(flat_h.shape[0])
        state_shape = (batch_size, self.inner_dim, self.n_modes, 2)
        chunks = flat_h.float().split(self.per_layer_state_dim, dim=-1)
        return [chunk.reshape(state_shape) for chunk in chunks]

    def _make_aux_pair(self, h_in: Tensor, u_exo: Tensor, dt_sec: Tensor) -> ETTTAuxPair:
        """Формирует пару сдвинутых представлений ``(t, t+1)`` для ``L_aux`` без копирования."""
        return ETTTAuxPair(
            h_curr=h_in[:, :-1],
            h_next=h_in[:, 1:],
            u_exo_next=u_exo[:, 1:],
            dt_next=dt_sec[:, 1:],
        )

    def parameter_breakdown(self) -> dict[str, int]:
        """Подсчитывает число медленных и быстрых LoRA-параметров по подсистемам.

        Returns:
            Словарь со счётчиками ``frontend``, ``bio_ssm``, ``ettt_slow``, ``jepa_head``,
            ``total_slow``, ``fast_lora_params``, ``total_fast``, ``total_all``.
        """
        frontend_params = sum(int(p.numel()) for p in self.frontend.parameters())
        bio_ssm_params = sum(int(p.numel()) for p in self.ssm_layers.parameters())
        ettt_slow_params = sum(int(p.numel()) for p in self.ettt_layers.parameters())
        jepa_head_params = sum(int(p.numel()) for p in self.jepa_head.parameters())
        total_slow = frontend_params + bio_ssm_params + ettt_slow_params + jepa_head_params
        fast_lora_params = (
            _NUM_ETTT_LAYERS
            * 2
            * (self.cfg.ttt_mlp_hidden + self.cfg.d_model)
            * self.cfg.lora_max_rank
        )
        return {
            "frontend": frontend_params,
            "bio_ssm": bio_ssm_params,
            "ettt_slow": ettt_slow_params,
            "jepa_head": jepa_head_params,
            "total_slow": total_slow,
            "fast_lora_params": fast_lora_params,
            "total_fast": fast_lora_params,
            "total_all": total_slow + fast_lora_params,
        }

    def init_fast_states(self, active_rank: int | None = None) -> tuple[LoRAFastState, LoRAFastState]:
        """Создаёт стартовые FP32 состояния быстрых весов LoRA для ``ETTT-2`` и ``ETTT-5``.

        Args:
            active_rank: Число активных ведущих столбцов (по умолчанию ``cfg.lora_max_rank``).

        Returns:
            Кортеж ``(fast_state_ettt2, fast_state_ettt5)``.
        """
        ettt_2 = self.ettt_layers[0]
        ettt_5 = self.ettt_layers[1]
        return (
            ettt_2.init_fast_state(active_rank=active_rank),
            ettt_5.init_fast_state(active_rank=active_rank),
        )

    def init_carry(self, batch_size: int, device: torch.device) -> RecurrentCarry:
        """Создаёт нулевой FP32 контейнер ``RecurrentCarry`` для онлайн-мониторинга.

        Args:
            batch_size: Размер батча (``>= 1``).
            device: Целевое устройство тензоров.

        Returns:
            Новый экземпляр ``RecurrentCarry`` с нулевыми состояниями.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(f"Параметр batch_size должен быть целым числом >= 1, получено: {batch_size!r}")
        ssm_states = [
            torch.zeros(
                (batch_size, self.inner_dim, self.n_modes, 2),
                dtype=torch.float32,
                device=device,
            )
            for _ in range(_NUM_SSM_LAYERS)
        ]
        prev_x_enc = torch.zeros((batch_size, self.d_model), dtype=torch.float32, device=device)
        return RecurrentCarry(ssm_states=ssm_states, prev_x_enc=prev_x_enc)

    def forward_sequence(
        self,
        batch: TokenBatch,
        fast_states: tuple[LoRAFastState, LoRAFastState] | None = None,
        modality_dropout_p: float = 0.0,
    ) -> SequenceForwardOutput:
        """Выполняет параллельный проход окна через весь стек без удержания ``h_seq`` слоёв SSM.

        Args:
            batch: Пакет макро-токенов и волн ``TokenBatch`` формы ``(L, ...)`` или ``(B, L, ...)``.
            fast_states: Необязательная пара быстрых состояний LoRA; при ``None`` берётся ``init_fast_states()``.
            modality_dropout_p: Вероятность отбрасывания волновой ветки в режиме ``train``.

        Returns:
            Экземпляр ``SequenceForwardOutput`` с ``x_enc``, ``h_top``, ``ettt_aux_pairs``, ``min_alphas``.
        """
        dt_sec, m_obs, u_exo = _normalize_seq_meta(batch)
        fs_2, fs_5 = self.init_fast_states() if fast_states is None else self._validate_fast_states(fast_states)

        x_enc = self.frontend(batch, modality_dropout_p=modality_dropout_p)
        h = x_enc

        # return_h_seq=False освобождает полные траектории (B, L, D, M, 2) всех 4 слоёв для экономии VRAM T4.
        y0, _h0, a0 = self.ssm_layers[0].forward_sequence(h, dt_sec, m_obs, u_exo, h0=None, return_h_seq=False)
        h = h + y0
        y1, _h1, a1 = self.ssm_layers[1].forward_sequence(h, dt_sec, m_obs, u_exo, h0=None, return_h_seq=False)
        h = h + y1

        aux_2 = self._make_aux_pair(h, u_exo, dt_sec)
        h = self.ettt_layers[0].forward_with_state(h, fs_2)

        y3, _h3, a3 = self.ssm_layers[2].forward_sequence(h, dt_sec, m_obs, u_exo, h0=None, return_h_seq=False)
        h = h + y3
        y4, _h4, a4 = self.ssm_layers[3].forward_sequence(h, dt_sec, m_obs, u_exo, h0=None, return_h_seq=False)
        h = h + y4

        aux_5 = self._make_aux_pair(h, u_exo, dt_sec)
        h_top = self.ettt_layers[1].forward_with_state(h, fs_5)

        min_alphas = torch.stack((a0, a1, a3, a4), dim=1)
        return SequenceForwardOutput(
            x_enc=x_enc,
            h_top=h_top,
            ettt_aux_pairs=(aux_2, aux_5),
            min_alphas=min_alphas,
        )

    def step(
        self,
        step_batch: TokenBatch,
        carry: RecurrentCarry,
        fast_states: tuple[LoRAFastState, LoRAFastState],
    ) -> tuple[StepOutput, RecurrentCarry]:
        """Выполняет один рекуррентный ``O(1)`` шаг без мутации входного ``carry``.

        Args:
            step_batch: Одношаговый ``TokenBatch`` с формами ``(...)``, ``(B, ...)`` или ``(B, 1, ...)``.
            carry: Предыдущий контейнер ``RecurrentCarry``.
            fast_states: Пара быстрых состояний LoRA для ``ETTT-2`` и ``ETTT-5``.

        Returns:
            Кортеж ``(step_output, new_carry)``.
        """
        dt_t, m_obs_t, u_exo_t = _normalize_step_meta(step_batch)
        batch_size = int(dt_t.shape[0])
        if int(carry.prev_x_enc.shape[0]) != batch_size:
            raise ValueError(
                f"Несовпадение batch_size между step_batch ({batch_size}) и carry ({carry.prev_x_enc.shape[0]})."
            )
        fs_2, fs_5 = self._validate_fast_states(fast_states)

        x_t = self.frontend.encode_step(step_batch)
        h = x_t

        y0, h0_new, a0 = self.ssm_layers[0].step(h, dt_t, m_obs_t, u_exo_t, carry.ssm_states[0])
        h = h + y0
        y1, h1_new, a1 = self.ssm_layers[1].step(h, dt_t, m_obs_t, u_exo_t, carry.ssm_states[1])
        h = h + y1

        h = self.ettt_layers[0].forward_with_state(h, fs_2)

        y3, h3_new, a3 = self.ssm_layers[2].step(h, dt_t, m_obs_t, u_exo_t, carry.ssm_states[2])
        h = h + y3
        y4, h4_new, a4 = self.ssm_layers[3].step(h, dt_t, m_obs_t, u_exo_t, carry.ssm_states[3])
        h = h + y4

        h_top = self.ettt_layers[1].forward_with_state(h, fs_5)

        min_alphas = torch.stack((a0, a1, a3, a4), dim=1)
        new_carry = RecurrentCarry(
            ssm_states=[h0_new, h1_new, h3_new, h4_new],
            prev_x_enc=x_t,
        )
        return StepOutput(x_enc=x_t, h_top=h_top, min_alphas=min_alphas), new_carry

    def _transition_ssm_fp32(
        self,
        block: BioSSMBlock,
        x_t: Tensor,
        dt_t: Tensor,
        m_obs_t: Tensor,
        u_exo_t: Tensor,
        h_prev: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Делает шаг ``Bio-SSM`` в FP32, выбирая прямой ``step`` или FP32-фоллбек для FP16-весов."""
        if _is_layer_fp32(block):
            y_t, h_new, _alpha_min = block.step(x_t, dt_t, m_obs_t, u_exo_t, h_prev)
            return y_t, h_new
        return _bio_ssm_step_fp32(block, x_t, dt_t, m_obs_t, u_exo_t, h_prev)

    def closed_loop_step_phi_ref(
        self,
        flat_h_prev: Tensor,
        prev_x_enc: Tensor,
        u_exo_next: Tensor,
        dt_next: Tensor,
        ref_fast_states: tuple[LoRAFastState, LoRAFastState],
    ) -> Tensor:
        """Замкнутый 1-шаговый оператор ``Phi_ref`` строго в FP32 для расчёта ``FD-FTLE``.

        1. Распаковывает ``flat_h_prev`` в 4 состояния ``Bio-SSM``, выполняет послойный readout
           на закэшированном ``prev_x_enc`` с якорем ``ref_fast_states`` и получает прогноз
           ``z_hat_mean = JEPAHead(h=1)``.
        2. Выполняет шаг перехода всех 6 слоёв от входа ``z_hat_mean`` при ``m_obs = 1.0``,
           ``u_exo_next``, ``dt_next`` и возвращает новый плоский вектор состояний.

        Не мутирует переданные тензоры и ``ref_fast_states``.

        Args:
            flat_h_prev: Плоский вектор состояний формы ``(B, flat_state_dim)``.
            prev_x_enc: Закэшированный вход предыдущего шага формы ``(B, d_model)``.
            u_exo_next: Экзогенный вектор следующего шага формы ``(B, 12)``.
            dt_next: Шаг времени до следующего состояния формы ``(B,)`` или ``(B, 1)``.
            ref_fast_states: Якорная пара ``LoRAFastState`` для ``ETTT-2`` и ``ETTT-5``.

        Returns:
            Новый плоский FP32-вектор состояний формы ``(B, flat_state_dim)``.
        """
        states_prev = self._unflatten_states_tensor(flat_h_prev)
        batch_size = int(flat_h_prev.shape[0])
        if prev_x_enc.ndim != 2 or tuple(int(dim) for dim in prev_x_enc.shape) != (batch_size, self.d_model):
            raise ValueError(
                f"Ожидалась форма prev_x_enc ({batch_size}, {self.d_model}), "
                f"получено: {tuple(prev_x_enc.shape)}"
            )
        if u_exo_next.ndim != 2 or tuple(int(dim) for dim in u_exo_next.shape) != (batch_size, EXO_DIM):
            raise ValueError(
                f"Ожидалась форма u_exo_next ({batch_size}, {EXO_DIM}), "
                f"получено: {tuple(u_exo_next.shape)}"
            )
        dt_1d = _normalize_dt_1d(dt_next, batch_size)
        ref_2, ref_5 = self._validate_fast_states(ref_fast_states)

        device = flat_h_prev.device
        # Полный отключённый autocast сохраняет точность конечной разности при eps = 1e-3 на T4.
        with torch.amp.autocast(device_type=device.type, enabled=False):
            # Стадия 1: послойный readout из возмущённого состояния и прогноз JEPA (h=1).
            h_ro = prev_x_enc.float()
            h_ro = h_ro + self.ssm_layers[0].readout_only(h_ro, states_prev[0], force_fp32=True)
            h_ro = h_ro + self.ssm_layers[1].readout_only(h_ro, states_prev[1], force_fp32=True)
            h_ro = self.ettt_layers[0].forward_with_state(h_ro, ref_2, force_fp32=True)
            h_ro = h_ro + self.ssm_layers[2].readout_only(h_ro, states_prev[2], force_fp32=True)
            h_ro = h_ro + self.ssm_layers[3].readout_only(h_ro, states_prev[3], force_fp32=True)
            h_ro = self.ettt_layers[1].forward_with_state(h_ro, ref_5, force_fp32=True)

            u_exo_f = u_exo_next.float()
            dt_f = dt_1d.float()
            z_hat_mean, _z_hat_logvar = self.jepa_head(
                h_ro, u_exo_f, dt_f, horizon_idx=0, force_fp32=True
            )

            # Стадия 2: замкнутый шаг перехода всех 6 слоёв от входа z_hat_mean с m_obs = 1.0.
            m_obs_one = torch.ones((batch_size,), dtype=torch.float32, device=device)
            h_step = z_hat_mean.float()
            y0, h0_next = self._transition_ssm_fp32(
                self.ssm_layers[0], h_step, dt_f, m_obs_one, u_exo_f, states_prev[0]
            )
            h_step = h_step + y0
            y1, h1_next = self._transition_ssm_fp32(
                self.ssm_layers[1], h_step, dt_f, m_obs_one, u_exo_f, states_prev[1]
            )
            h_step = h_step + y1
            h_step = self.ettt_layers[0].forward_with_state(h_step, ref_2, force_fp32=True)
            y3, h3_next = self._transition_ssm_fp32(
                self.ssm_layers[2], h_step, dt_f, m_obs_one, u_exo_f, states_prev[2]
            )
            h_step = h_step + y3
            _y4, h4_next = self._transition_ssm_fp32(
                self.ssm_layers[3], h_step, dt_f, m_obs_one, u_exo_f, states_prev[3]
            )

            return torch.cat(
                [state.reshape(batch_size, -1) for state in (h0_next, h1_next, h3_next, h4_next)],
                dim=-1,
            )
