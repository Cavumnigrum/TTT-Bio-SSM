"""Двухфазный онлайн-монитор устойчивости аттрактора с защитой от «лягушки в кипятке»."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from medaittt.config import MonitorRegimePreset
from medaittt.model.backbone import MedAITTTModel, RecurrentCarry
from medaittt.model.ettt import (
    LoRAFastState,
    analytic_ttt_grad,
    apply_preconditioned_lora_step,
    compute_plasticity_gate,
)
from medaittt.monitor.csd import (
    CSDWindowMetrics,
    OneStepFDFTLE,
    compose_robust_csd_index,
    compute_csd_window_metrics,
)
from medaittt.monitor.cusum import ConformalCusumDetector
from medaittt.monitor.engram import EngramRankSizer, _validate_state_pair
from medaittt.shards.schema import TokenBatch
from medaittt.train.stages import Stage3Artifacts

MonitorMode = Literal["full", "frozen", "ungated"]
MonitorPhase = Literal["skip", "calibration", "monitoring"]

_VALID_MODES: frozenset[str] = frozenset({"full", "frozen", "ungated"})
_LORA_MAT_NAMES: tuple[str, ...] = ("U1", "V1", "U2", "V2")
_TOKEN_BATCH_FIELDS: tuple[str, ...] = (
    "t_sec",
    "dt_sec",
    "x_num",
    "m_num",
    "delta_num",
    "sqi",
    "u_exo",
    "m_exo",
    "x_wave",
    "m_wave",
    "valid_mask",
)
_MAD_SCALE: float = 1.4826
_MAD_FLOOR: float = 1e-6
_DEFAULT_TAU_REF_SEC: float = 3_888_000.0
_DEFAULT_REF_UPDATE_P_THRESH: float = 0.25


@dataclass(frozen=True)
class MonitorStepOutput:
    """Результат одного пошагового обновления ``OnlineAttractorMonitor``.

    Attributes:
        t_sec: Временная метка текущего макро-токена в секундах.
        phase: Текущая фаза монитора (``"skip"``, ``"calibration"``, ``"monitoring"``).
        is_calibrated: Признак завершённой персональной калибровки Фазы I.
        active_rank: Активный ранг LoRA, подобранный ``EngramRankSizer`` или заданный вручную.
        gate_g: Значение вентиля пластичности ``g_gate`` в ``[0, 1]``.
        csd_t: Последнее значение композитного индекса ``CSD_t``.
        cusum_s: Накопленная статистика ``S_t`` детектора CUSUM.
        tilde_s: Непрерывный стандартизованный счёт ``tilde_S_t``.
        p_smooth: Сглаженный или ранговый конформный p-value.
        alarm: Флаг подтверждённой тревоги после ``k_persist`` последовательных окон.
        ftle: Последняя оценка показателя Ляпунова ``lambda_hat_FTLE`` (по умолчанию ``0.0``).
        autocorr_a: Последняя оценка ``arctanh``-автокорреляции ``A_t`` (по умолчанию ``0.0``).
    """

    t_sec: float
    phase: MonitorPhase
    is_calibrated: bool
    active_rank: int
    gate_g: float
    csd_t: float
    cusum_s: float
    tilde_s: float
    p_smooth: float
    alarm: bool
    ftle: float = 0.0
    autocorr_a: float = 0.0


def _require_nonneg_finite(name: str, value: float) -> float:
    """Проверяет, что скалярный параметр конечен и неотрицателен."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Параметр {name} должен быть числом, получено: {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Параметр {name} должен быть конечным и >= 0, получено: {value!r}")
    return val


def _require_pos_finite(name: str, value: float) -> float:
    """Проверяет, что скалярный параметр конечен и строго положителен."""
    val = _require_nonneg_finite(name, value)
    if val <= 0.0:
        raise ValueError(f"Параметр {name} должен быть строго > 0, получено: {value!r}")
    return val


def _clone_state_pair(
    states: tuple[LoRAFastState, LoRAFastState],
) -> tuple[LoRAFastState, LoRAFastState]:
    """Создаёт независимую копию пары состояний ``LoRAFastState``."""
    return states[0].clone(), states[1].clone()


def _extract_step_token(step_batch: TokenBatch, device: torch.device) -> tuple[TokenBatch, float, float, float, bool]:
    """Нормализует одношаговый ``TokenBatch`` к форме ``(1, ...)`` и извлекает метаданные."""
    ndim = step_batch.x_num.ndim
    if ndim == 1:
        tensors = {name: getattr(step_batch, name).unsqueeze(0).to(device=device) for name in _TOKEN_BATCH_FIELDS}
    elif ndim == 2 and int(step_batch.x_num.shape[0]) == 1:
        tensors = {name: getattr(step_batch, name).to(device=device) for name in _TOKEN_BATCH_FIELDS}
    elif ndim == 3 and int(step_batch.x_num.shape[0]) == 1 and int(step_batch.x_num.shape[1]) == 1:
        tensors = {name: getattr(step_batch, name)[:, 0].to(device=device) for name in _TOKEN_BATCH_FIELDS}
    else:
        raise ValueError(
            "OnlineAttractorMonitor.step ожидает один шаг при B=1: форма x_num "
            f"(8,), (1, 8) или (1, 1, 8), получено: {tuple(step_batch.x_num.shape)}"
        )

    norm_step = TokenBatch(**tensors)
    t_val = float(norm_step.t_sec.reshape(-1)[0].item())
    dt_raw = float(norm_step.dt_sec.reshape(-1)[0].item())
    dt_val = dt_raw if (math.isfinite(dt_raw) and dt_raw >= 0.0) else 0.0
    sqi_raw = float(norm_step.sqi.reshape(-1)[0].item())
    sqi_val = min(1.0, max(0.0, sqi_raw)) if math.isfinite(sqi_raw) else 0.0
    is_valid = bool(norm_step.valid_mask.reshape(-1)[0].item())
    return norm_step, t_val, dt_val, sqi_val, is_valid


def _concat_steps_to_seq(steps: list[TokenBatch]) -> TokenBatch:
    """Объединяет список одношаговых ``TokenBatch`` формы ``(1, ...)`` в ``(1, L, ...)``."""
    return TokenBatch(
        **{
            name: torch.cat([item_tensor.unsqueeze(1) for item_tensor in (getattr(s, name) for s in steps)], dim=1)
            for name in _TOKEN_BATCH_FIELDS
        }
    )


def _adapt_lora_states(
    model: MedAITTTModel,
    seq_batch: TokenBatch,
    start_states: tuple[LoRAFastState, LoRAFastState],
    fisher_dev: tuple[LoRAFastState, LoRAFastState],
    ref_states: tuple[LoRAFastState, LoRAFastState] | None,
    *,
    lr: float,
    gate_g: float,
    n_steps: int,
    beta_fisher: float,
    gamma_ewc: float,
    gamma_ref: float,
    max_frob_radius: float,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Выполняет ``n_steps`` аналитических шагов LoRA на последовательности ``(1, L, ...)``."""
    if n_steps <= 0 or lr <= 0.0 or gate_g <= 0.0:
        return _clone_state_pair(start_states)
    pair_mask = seq_batch.valid_mask[:, :-1] & seq_batch.valid_mask[:, 1:]
    if int(seq_batch.valid_mask.shape[1]) < 2 or not bool(pair_mask.any()):
        return _clone_state_pair(start_states)

    out_seq = model.forward_sequence(seq_batch, fast_states=start_states, modality_dropout_p=0.0)
    updated: list[LoRAFastState] = []
    for idx, (block, pair, cur_init) in enumerate(
        zip(model.ettt_layers, out_seq.ettt_aux_pairs, start_states)
    ):
        key_full, target_full = block.compute_key_and_target(*pair, force_fp32=True)
        q_batch = key_full[pair_mask]
        t_batch = target_full[pair_mask]
        ref_s = None if ref_states is None else ref_states[idx]
        cur_s = cur_init.clone()
        for _ in range(n_steps):
            _loss, grads = analytic_ttt_grad(
                q_batch=q_batch,
                target_batch=t_batch,
                w1_tilde=block.w1_tilde,
                w2_tilde=block.w2_tilde,
                state=cur_s,
                fisher_diag=fisher_dev[idx],
                ref_state=ref_s,
                gamma_ewc=gamma_ewc,
                gamma_ref=gamma_ref,
                ln_weight=block.ttt_norm.weight,
                ln_bias=block.ttt_norm.bias,
                ln_eps=block.ttt_norm.eps,
            )
            cur_s = apply_preconditioned_lora_step(
                state=cur_s,
                grads=grads,
                fisher_diag=fisher_dev[idx],
                lr=lr,
                gate_g=gate_g,
                beta_fisher=beta_fisher,
                max_frob_radius=max_frob_radius,
            )
        updated.append(cur_s)
    return updated[0], updated[1]


def _ema_blend_states(
    ref_states: tuple[LoRAFastState, LoRAFastState],
    work_states: tuple[LoRAFastState, LoRAFastState],
    alpha: float,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Выполняет FP32 EMA-смешивание эталона ``ref`` в сторону рабочих весов ``work``."""
    keep = 1.0 - alpha
    blended: list[LoRAFastState] = []
    for ref_s, work_s in zip(ref_states, work_states):
        mats = {
            name: (keep * getattr(ref_s, name).float() + alpha * getattr(work_s, name).float())
            for name in _LORA_MAT_NAMES
        }
        blended.append(
            LoRAFastState(
                U1=mats["U1"],
                V1=mats["V1"],
                U2=mats["U2"],
                V2=mats["V2"],
                U1_init=ref_s.U1_init.float().clone(),
                V1_init=ref_s.V1_init.float().clone(),
                U2_init=ref_s.U2_init.float().clone(),
                V2_init=ref_s.V2_init.float().clone(),
                active_rank=ref_s.active_rank,
            )
        )
    return blended[0], blended[1]


class OnlineAttractorMonitor:
    """Двухфазный онлайн-монитор критического замедления на потоке макро-токенов.

    На Фазе I (после пропуска ``preset.skip_initial_sec``) выбирает персональный
    ранг LoRA через ``EngramRankSizer``, обучает эталон ``ref_fast_states``, калибрует
    медианы/MAD 5 компонентов CSD и ``ConformalCusumDetector``.

    На Фазе II рассчитывает инновации строго относительно ``ref_fast_states`` и
    поддерживает фиксированные кольцевые буферы ``collections.deque(maxlen=...)``,
    удерживая потребление памяти окна на уровне ``O(1)`` даже на многомесячных потоках.
    """

    def __init__(
        self,
        model: MedAITTTModel,
        stage3: Stage3Artifacts,
        preset: MonitorRegimePreset,
        mode: MonitorMode = "full",
        fixed_rank_override: int | None = None,
        *,
        lr_cal: float = 0.05,
        lr_online: float = 0.02,
        n_cal_steps: int = 3,
        beta_fisher: float = 1.0,
        gamma_ewc: float = 0.1,
        gamma_ref: float = 0.05,
        max_frob_radius: float = 1.0,
        ftle_eps: float = 1e-3,
        trend_len: int = 8,
        cusum_k_slack: float = 0.5,
        cusum_alpha_alarm: float = 0.01,
        tau_ref_sec: float = _DEFAULT_TAU_REF_SEC,
        ref_update_p_thresh: float = _DEFAULT_REF_UPDATE_P_THRESH,
        csd_weights: np.ndarray | None = None,
    ) -> None:
        """Инициализирует онлайн-монитор и переносит копии ``fisher_diags`` на устройство модели.

        Args:
            model: Обученное ядро ``MedAITTTModel``.
            stage3: Артефакты калибровки Этапа 3 (не мутируются).
            preset: Пресет временной шкалы ``MonitorRegimePreset``.
            mode: Режим пластичности: ``"full"``, ``"frozen"`` или ``"ungated"``.
            fixed_rank_override: Необязательный фиксированный ранг LoRA вместо ``EngramRankSizer``.
            lr_cal: Скорость обучения эталона на Фазе I.
            lr_online: Скорость пакетных онлайн-обновлений E-TTT на Фазе II.
            n_cal_steps: Число аналитических шагов калибровки Фазы I.
            beta_fisher: Коэффициент предобусловливателя Фишера.
            gamma_ewc: Коэффициент EWC-штрафа к SVD-инициализации.
            gamma_ref: Коэффициент якорения рабочих весов к ``ref_fast_states``.
            max_frob_radius: Предельный радиус шара Фробениуса ``R_max``.
            ftle_eps: Шаг конечных разностей ``OneStepFDFTLE``.
            trend_len: Длина хвоста для вычисления тренда Кендалла.
            cusum_k_slack: Параметр сноса ``ConformalCusumDetector``.
            cusum_alpha_alarm: Порог значимости тревоги ``alpha_alarm``.
            tau_ref_sec: Постоянная времени EMA-якоря в секундах (по умолчанию 45 суток).
            ref_update_p_thresh: Порог ``p_smooth``, выше которого разрешён EMA-сдвиг эталона.
            csd_weights: Необязательные веса 5 индикаторов CSD формы ``(5,)``.
        """
        if mode not in _VALID_MODES:
            raise ValueError(f"Недопустимый режим mode={mode!r}, ожидалось одно из {sorted(_VALID_MODES)}")
        if fixed_rank_override is not None:
            if (
                isinstance(fixed_rank_override, bool)
                or not isinstance(fixed_rank_override, int)
                or not (1 <= fixed_rank_override <= model.cfg.lora_max_rank)
            ):
                raise ValueError(
                    f"Параметр fixed_rank_override должен лежать в [1, {model.cfg.lora_max_rank}], "
                    f"получено: {fixed_rank_override!r}"
                )
        if isinstance(n_cal_steps, bool) or not isinstance(n_cal_steps, int) or n_cal_steps < 0:
            raise ValueError(f"Параметр n_cal_steps должен быть int >= 0, получено: {n_cal_steps!r}")
        if isinstance(trend_len, bool) or not isinstance(trend_len, int) or trend_len <= 0:
            raise ValueError(f"Параметр trend_len должен быть int > 0, получено: {trend_len!r}")
        if not (0.0 <= float(ref_update_p_thresh) <= 1.0):
            raise ValueError(
                f"Параметр ref_update_p_thresh должен лежать в [0, 1], получено: {ref_update_p_thresh!r}"
            )

        self.model = model
        self.preset = preset
        self.mode: MonitorMode = mode
        self.fixed_rank_override = fixed_rank_override
        self.lr_cal = _require_nonneg_finite("lr_cal", lr_cal)
        self.lr_online = _require_nonneg_finite("lr_online", lr_online)
        self.n_cal_steps = n_cal_steps
        self.beta_fisher = _require_nonneg_finite("beta_fisher", beta_fisher)
        self.gamma_ewc = _require_nonneg_finite("gamma_ewc", gamma_ewc)
        self.gamma_ref = _require_nonneg_finite("gamma_ref", gamma_ref)
        self.max_frob_radius = _require_pos_finite("max_frob_radius", max_frob_radius)
        self.trend_len = trend_len
        self.tau_ref_sec = _require_pos_finite("tau_ref_sec", tau_ref_sec)
        self.ref_update_p_thresh = float(ref_update_p_thresh)
        self._csd_weights = None if csd_weights is None else np.asarray(csd_weights, dtype=np.float64).copy()

        self._device = next(model.parameters()).device
        # Копируем диагонали Фишера на устройство модели без мутации исходного Stage3Artifacts.
        self._fisher_dev = _validate_state_pair(stage3.fisher_diags, "stage3.fisher_diags", self._device)
        n_params_per_rank = 2 * 2 * (model.cfg.ttt_mlp_hidden + model.cfg.d_model)
        self._engram_sizer = EngramRankSizer(
            kappa_bits_table=dict(stage3.engram_kappa_bits),
            n_params_per_rank=n_params_per_rank,
            n_probe_steps=max(1, n_cal_steps),
            beta_fisher=self.beta_fisher,
            max_frob_radius=self.max_frob_radius,
        )
        # Интеграл FTLE считается по внешнему кольцевому self._ftle_buf, поэтому внутренний список отключён.
        self._ftle_tracker = OneStepFDFTLE(eps=ftle_eps, seed=0, max_history=0)
        self._cusum = ConformalCusumDetector(
            k_slack=cusum_k_slack,
            alpha_alarm=cusum_alpha_alarm,
            k_persist=preset.k_persist,
        )

        self._window_cap = max(2, int(round(preset.window_sec / preset.dt_nominal_sec)))
        self._res_buf: deque[np.ndarray] = deque(maxlen=self._window_cap)
        self._dt_buf: deque[float] = deque(maxlen=self._window_cap)
        self._logvar_buf: deque[np.ndarray] = deque(maxlen=self._window_cap)
        self._alpha_buf: deque[np.ndarray] = deque(maxlen=self._window_cap)
        self._ftle_buf: deque[tuple[float, float]] = deque(maxlen=self._window_cap)
        self._csd_history: deque[CSDWindowMetrics] = deque(maxlen=self.trend_len)
        self._ttt_buf: deque[TokenBatch] = deque(maxlen=preset.ttt_batch_size)
        self._cal_buffer: list[TokenBatch] = []

        self.reset()

    @property
    def ref_fast_states(self) -> tuple[LoRAFastState, LoRAFastState] | None:
        """Якорные быстрые веса ``ref_fast_states`` (или ``None`` до окончания Фазы I)."""
        return self._ref_fast_states

    @property
    def work_fast_states(self) -> tuple[LoRAFastState, LoRAFastState] | None:
        """Рабочие быстрые веса ``work_fast_states`` (или ``None`` до окончания Фазы I)."""
        return self._work_fast_states

    def reset(self) -> None:
        """Полностью сбрасывает онлайн-состояние и кольцевые буферы для нового субъекта."""
        self._t0: float | None = None
        self._is_calibrated: bool = False
        self._active_rank: int = 0
        self._ref_fast_states: tuple[LoRAFastState, LoRAFastState] | None = None
        self._work_fast_states: tuple[LoRAFastState, LoRAFastState] | None = None
        self._ref_carry: RecurrentCarry | None = None
        self._last_h_top: Tensor | None = None
        self._cal_medians: np.ndarray = np.zeros(5, dtype=np.float64)
        self._cal_mads: np.ndarray = np.zeros(5, dtype=np.float64)
        self._last_stride_elapsed: float = -math.inf
        self._last_gate_g: float = 0.0
        self._last_csd: float = 0.0
        self._last_ftle: float = 0.0
        self._last_autocorr_a: float = 0.0
        self._last_cusum_s: float = 0.0
        self._last_tilde_s: float = 0.0
        self._last_p_smooth: float = 1.0
        self._last_alarm: bool = False
        self._last_z_nll: float = 0.0

        self._cal_buffer.clear()
        self._res_buf.clear()
        self._dt_buf.clear()
        self._logvar_buf.clear()
        self._alpha_buf.clear()
        self._ftle_buf.clear()
        self._csd_history.clear()
        self._ttt_buf.clear()
        self._ftle_tracker.reset()
        self._cusum.reset()

    def _make_output(self, t_sec: float, phase: MonitorPhase) -> MonitorStepOutput:
        """Формирует неизменяемую сводку состояния ``MonitorStepOutput``."""
        return MonitorStepOutput(
            t_sec=float(t_sec),
            phase=phase,
            is_calibrated=self._is_calibrated,
            active_rank=self._active_rank,
            gate_g=float(self._last_gate_g),
            csd_t=float(self._last_csd),
            cusum_s=float(self._last_cusum_s),
            tilde_s=float(self._last_tilde_s),
            p_smooth=float(self._last_p_smooth),
            alarm=bool(self._last_alarm),
            ftle=float(self._last_ftle),
            autocorr_a=float(self._last_autocorr_a),
        )

    def _select_active_rank(self, cal_seq: TokenBatch, n_cal_tokens: int) -> int:
        """Подбирает персональный ранг через ``EngramRankSizer`` либо берёт override."""
        if self.fixed_rank_override is not None:
            return self.fixed_rank_override
        delta_bits = self._engram_sizer.estimate_delta_i_bits(
            model=self.model,
            cal_window=cal_seq,
            fisher_diags=self._fisher_dev,
            lr_cal=self.lr_cal,
        )
        rank = self._engram_sizer.select_rank(
            delta_i_bits=delta_bits,
            n_cal_tokens=n_cal_tokens,
            max_rank_cap=self.preset.max_rank_cap,
        )
        return min(rank, self.model.cfg.lora_max_rank)

    def _advance_ref_observation(
        self,
        step_tok: TokenBatch,
        dt_val: float,
    ) -> None:
        """Делает один FP32-шаг эталона, вычисляет инновацию и шаг ``OneStepFDFTLE``."""
        assert self._ref_fast_states is not None
        if self._ref_carry is None or self._last_h_top is None:
            carry0 = self.model.init_carry(batch_size=1, device=self._device)
            step_out, new_carry = self.model.step(step_tok, carry0, self._ref_fast_states)
            self._ref_carry = new_carry
            self._last_h_top = step_out.h_top.detach().float()
            return

        dt_tensor = torch.tensor([dt_val], dtype=torch.float32, device=self._device)
        u_exo_k = step_tok.u_exo.float()
        z_mean, z_logvar = self.model.jepa_head(
            self._last_h_top, u_exo_k, dt_tensor, horizon_idx=0, force_fp32=True
        )
        log_sigma_k = self._ftle_tracker.step(
            model=self.model,
            flat_h_prev=self._ref_carry.flatten_states(),
            prev_x_enc=self._ref_carry.prev_x_enc,
            u_exo_next=u_exo_k,
            dt_next=dt_tensor,
            ref_fast_states=self._ref_fast_states,
        )
        step_out, new_carry = self.model.step(step_tok, self._ref_carry, self._ref_fast_states)
        residual = (step_out.x_enc.float() - z_mean.float()).squeeze(0).cpu().numpy().astype(np.float64)
        logvar_np = z_logvar.float().squeeze(0).cpu().numpy().astype(np.float64)
        alphas_np = step_out.min_alphas.float().squeeze(0).cpu().numpy().astype(np.float64)

        self._res_buf.append(np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0))
        self._dt_buf.append(dt_val)
        self._logvar_buf.append(np.nan_to_num(logvar_np, nan=0.0, posinf=0.0, neginf=0.0))
        self._alpha_buf.append(np.nan_to_num(alphas_np, nan=1.0, posinf=1e6, neginf=1e-6))
        self._ftle_buf.append((log_sigma_k, dt_val))

        self._ref_carry = new_carry
        self._last_h_top = step_out.h_top.detach().float()

    def _window_csd_metrics(self) -> CSDWindowMetrics:
        """Собирает 5 индикаторов CSD из текущих кольцевых буферов окна."""
        residuals = np.stack(list(self._res_buf), axis=0)
        dt_arr = np.asarray(list(self._dt_buf), dtype=np.float64)
        logvar_arr = np.stack(list(self._logvar_buf), axis=0)
        min_alphas = np.stack(list(self._alpha_buf), axis=0)

        total_dt = float(sum(dt_item for _ls, dt_item in self._ftle_buf))
        if math.isfinite(total_dt) and total_dt > 0.0:
            ftle_val = float(sum(ls_item for ls_item, _dt in self._ftle_buf)) / total_dt
        else:
            ftle_val = 0.0

        return compute_csd_window_metrics(
            residuals=residuals,
            dt_sec=dt_arr,
            ftle=ftle_val,
            min_alphas=min_alphas,
            dt_nominal_sec=self.preset.dt_nominal_sec,
            pred_logvar=logvar_arr,
        )

    def _replay_calibration_metrics(self, cal_steps: list[TokenBatch]) -> list[CSDWindowMetrics]:
        """Прогоняет калибровочный буфер через ``ref_fast_states`` и собирает окна CSD."""
        assert self._t0 is not None
        cal_metrics: list[CSDWindowMetrics] = []
        last_stride_elapsed = -math.inf
        last_elapsed = 0.0
        for step_tok in cal_steps:
            t_val = float(step_tok.t_sec.reshape(-1)[0].item())
            dt_raw = float(step_tok.dt_sec.reshape(-1)[0].item())
            dt_val = dt_raw if (math.isfinite(dt_raw) and dt_raw >= 0.0) else 0.0
            last_elapsed = t_val - self._t0
            self._advance_ref_observation(step_tok, dt_val)
            if len(self._res_buf) >= 2 and (last_elapsed - last_stride_elapsed) >= self.preset.stride_sec:
                cal_metrics.append(self._window_csd_metrics())
                last_stride_elapsed = last_elapsed

        if not cal_metrics:
            if len(self._res_buf) >= 1:
                cal_metrics.append(self._window_csd_metrics())
            else:
                cal_metrics.append(CSDWindowMetrics(0.0, 0.0, math.log(1e-12), 0.0, 0.0))
        self._last_stride_elapsed = last_elapsed
        return cal_metrics

    def _finalize_calibration(self) -> None:
        """Завершает Фазу I: сайзинг ранга, обучение эталона и калибровка CSD/CUSUM."""
        cal_steps = self._cal_buffer
        n_cal = len(cal_steps)
        if n_cal == 0:
            self._active_rank = self.fixed_rank_override or 1
            init_states = self.model.init_fast_states(active_rank=self._active_rank)
            self._ref_fast_states = init_states
            self._work_fast_states = _clone_state_pair(init_states)
            self._cusum.fit_calibration([0.0])
            self._is_calibrated = True
            self._last_stride_elapsed = 0.0
            return

        cal_seq = _concat_steps_to_seq(cal_steps)
        self._active_rank = self._select_active_rank(cal_seq, n_cal)
        init_states = self.model.init_fast_states(active_rank=self._active_rank)
        if self.mode == "frozen":
            self._ref_fast_states = init_states
            self._work_fast_states = _clone_state_pair(init_states)
        else:
            adapted = _adapt_lora_states(
                model=self.model,
                seq_batch=cal_seq,
                start_states=init_states,
                fisher_dev=self._fisher_dev,
                ref_states=None,
                lr=self.lr_cal,
                gate_g=1.0,
                n_steps=self.n_cal_steps,
                beta_fisher=self.beta_fisher,
                gamma_ewc=self.gamma_ewc,
                gamma_ref=0.0,
                max_frob_radius=self.max_frob_radius,
            )
            self._ref_fast_states = adapted
            self._work_fast_states = _clone_state_pair(adapted)

        cal_metrics = self._replay_calibration_metrics(cal_steps)
        mat = np.stack([item.as_array() for item in cal_metrics], axis=0)
        self._cal_medians = np.median(mat, axis=0)
        self._cal_mads = np.median(np.abs(mat - self._cal_medians[None, :]), axis=0)

        hist_cal: deque[CSDWindowMetrics] = deque(maxlen=self.trend_len)
        cal_csd_scores: list[float] = []
        for item in cal_metrics:
            hist_cal.append(item)
            score = compose_robust_csd_index(
                list(hist_cal),
                self._cal_medians,
                self._cal_mads,
                trend_len=self.trend_len,
                weights=self._csd_weights,
            )
            cal_csd_scores.append(score)

        self._csd_history.clear()
        self._csd_history.extend(hist_cal)
        self._cusum.fit_calibration(cal_csd_scores)
        self._last_csd = cal_csd_scores[-1]
        self._last_ftle = cal_metrics[-1].ftle
        self._last_autocorr_a = cal_metrics[-1].autocorr_a
        self._last_z_nll = 0.0
        self._last_gate_g = 0.0 if self.mode == "frozen" else 1.0
        self._is_calibrated = True
        # Освобождаем калибровочные токены сразу после Фазы I для O(1) памяти на Фазе II.
        self._cal_buffer.clear()

    def _maybe_ema_update_ref(self, dt_elapsed_sec: float, p_smooth: float) -> None:
        """Медленно сдвигает эталон ``ref`` к ``work`` в режиме ``full`` при ``p_smooth > 0.25``."""
        if (
            self.mode != "full"
            or self._ref_fast_states is None
            or self._work_fast_states is None
            or p_smooth <= self.ref_update_p_thresh
            or dt_elapsed_sec <= 0.0
        ):
            return
        alpha = 1.0 - math.exp(-dt_elapsed_sec / self.tau_ref_sec)
        if alpha <= 0.0:
            return
        self._ref_fast_states = _ema_blend_states(self._ref_fast_states, self._work_fast_states, alpha)

    def _evaluate_csd_window(self, elapsed: float) -> None:
        """Пересчитывает CSD, CUSUM, ``p_smooth`` и при необходимости запускает EMA-якорь."""
        dt_since = elapsed - self._last_stride_elapsed
        if dt_since < self.preset.stride_sec or len(self._res_buf) < 2:
            return

        metrics = self._window_csd_metrics()
        self._csd_history.append(metrics)
        csd_t = compose_robust_csd_index(
            list(self._csd_history),
            self._cal_medians,
            self._cal_mads,
            trend_len=self.trend_len,
            weights=self._csd_weights,
        )
        cusum_s, tilde_s, p_smooth, alarm = self._cusum.update(csd_t)

        nll_denom = max(_MAD_SCALE * float(max(self._cal_mads[4], 0.0)), _MAD_FLOOR)
        z_nll = (metrics.surprise_e - float(self._cal_medians[4])) / nll_denom

        self._last_csd = csd_t
        self._last_ftle = metrics.ftle
        self._last_autocorr_a = metrics.autocorr_a
        self._last_cusum_s = cusum_s
        self._last_tilde_s = tilde_s
        self._last_p_smooth = p_smooth
        self._last_alarm = alarm
        self._last_z_nll = z_nll if math.isfinite(z_nll) else 0.0
        self._last_stride_elapsed = elapsed

        self._maybe_ema_update_ref(dt_elapsed_sec=dt_since, p_smooth=p_smooth)

    def _maybe_update_work_states(self, step_tok: TokenBatch, sqi_val: float) -> None:
        """Выполняет пакетную онлайн-адаптацию E-TTT при заполнении ``ttt_batch_size``."""
        if self.mode == "frozen":
            self._last_gate_g = 0.0
            return

        assert self._work_fast_states is not None and self._ref_fast_states is not None
        self._ttt_buf.append(step_tok)

        if self.mode == "ungated":
            gate_now = 1.0
        else:
            gate_now = compute_plasticity_gate(sqi_val, self._last_z_nll, self._last_csd)
        self._last_gate_g = gate_now

        if len(self._ttt_buf) < self.preset.ttt_batch_size:
            return

        pkg_steps = list(self._ttt_buf)
        self._ttt_buf.clear()
        mean_sqi = float(np.mean([float(item.sqi.reshape(-1)[0].item()) for item in pkg_steps]))
        mean_sqi = min(1.0, max(0.0, mean_sqi)) if math.isfinite(mean_sqi) else 0.0
        gate_pkg = (
            1.0
            if self.mode == "ungated"
            else compute_plasticity_gate(mean_sqi, self._last_z_nll, self._last_csd)
        )
        self._last_gate_g = gate_pkg

        if gate_pkg > 0.0:
            pkg_seq = _concat_steps_to_seq(pkg_steps)
            gamma_ref_eff = 0.0 if self.mode == "ungated" else self.gamma_ref
            ref_anchor = None if self.mode == "ungated" else self._ref_fast_states
            self._work_fast_states = _adapt_lora_states(
                model=self.model,
                seq_batch=pkg_seq,
                start_states=self._work_fast_states,
                fisher_dev=self._fisher_dev,
                ref_states=ref_anchor,
                lr=self.lr_online,
                gate_g=gate_pkg,
                n_steps=1,
                beta_fisher=self.beta_fisher,
                gamma_ewc=self.gamma_ewc,
                gamma_ref=gamma_ref_eff,
                max_frob_radius=self.max_frob_radius,
            )

        # В абляции ungated эталон следует за рабочими весами, воспроизводя «лягушку в кипятке».
        if self.mode == "ungated":
            self._ref_fast_states = _clone_state_pair(self._work_fast_states)

    def step(self, step_batch: TokenBatch) -> MonitorStepOutput:
        """Обрабатывает один макро-токен (``B=1``) строго в FP32 вне ``autocast``.

        Args:
            step_batch: Одношаговый ``TokenBatch`` формы ``(8,)``, ``(1, 8)`` или ``(1, 1, 8)``.

        Returns:
            Актуальная диагностическая запись ``MonitorStepOutput``.
        """
        step_tok, t_val, dt_val, sqi_val, is_valid = _extract_step_token(step_batch, self._device)
        if not is_valid:
            fallback_phase: MonitorPhase = "monitoring" if self._is_calibrated else "skip"
            return self._make_output(t_val, fallback_phase)

        if self._t0 is None:
            self._t0 = t_val
        elapsed = t_val - self._t0

        if elapsed < self.preset.skip_initial_sec:
            return self._make_output(t_val, "skip")

        cal_end = self.preset.skip_initial_sec + self.preset.t_cal_sec
        if not self._is_calibrated and elapsed <= cal_end:
            self._cal_buffer.append(step_tok)
            return self._make_output(t_val, "calibration")

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad(), torch.amp.autocast(device_type=self._device.type, enabled=False):
                if not self._is_calibrated:
                    self._finalize_calibration()
                self._advance_ref_observation(step_tok, dt_val)
                self._evaluate_csd_window(elapsed)
                self._maybe_update_work_states(step_tok, sqi_val)
        finally:
            self.model.train(was_training)

        return self._make_output(t_val, "monitoring")

    def run_subject(self, tokens: TokenBatch) -> list[MonitorStepOutput]:
        """Последовательно прогоняет полную траекторию одного субъекта через ``step``.

        Args:
            tokens: Траектория субъекта ``TokenBatch`` формы ``(L, ...)`` или ``(1, L, ...)``.

        Returns:
            Список ``MonitorStepOutput`` длины ``L``.

        Raises:
            ValueError: Если форма ``tokens`` не соответствует одному субъекту.
        """
        self.reset()
        ndim = tokens.x_num.ndim
        if ndim == 2:
            seq_len = int(tokens.x_num.shape[0])
            outputs: list[MonitorStepOutput] = []
            for idx in range(seq_len):
                step_tok = TokenBatch(**{name: getattr(tokens, name)[idx] for name in _TOKEN_BATCH_FIELDS})
                outputs.append(self.step(step_tok))
            return outputs
        if ndim == 3 and int(tokens.x_num.shape[0]) == 1:
            seq_len = int(tokens.x_num.shape[1])
            outputs = []
            for idx in range(seq_len):
                step_tok = TokenBatch(**{name: getattr(tokens, name)[0, idx] for name in _TOKEN_BATCH_FIELDS})
                outputs.append(self.step(step_tok))
            return outputs
        raise ValueError(
            "OnlineAttractorMonitor.run_subject ожидает форму x_num (L, 8) или (1, L, 8), "
            f"получено: {tuple(tokens.x_num.shape)}"
        )
