"""Информационный сайзинг EngramRankSizer и битовая метрика забывания FLR."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from medaittt.model.backbone import MedAITTTModel, SequenceForwardOutput
from medaittt.model.ettt import (
    LoRAFastState,
    analytic_ttt_grad,
    apply_preconditioned_lora_step,
)
from medaittt.shards.schema import TokenBatch
from medaittt.train.losses import gaussian_jepa_nll

_ENGRAM_RANKS: tuple[int, ...] = (1, 2, 4, 8, 16)
_LOG_2: float = math.log(2.0)
_COVERAGE_RATIO: float = 0.95
_MIN_CAL_TOKENS: int = 8
_N_CHRONO_BLOCKS: int = 4
_FLR_DENOM_FLOOR: float = 1e-12
_FLR_MAX_FINITE: float = 1e12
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


def _require_nonneg_finite(name: str, value: float) -> float:
    """Проверяет, что скалярный параметр является конечным неотрицательным числом."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Параметр {name} должен быть числом, получено: {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Параметр {name} должен быть конечным и >= 0, получено: {value!r}")
    return val


def _require_pos_int(name: str, value: int) -> int:
    """Проверяет, что параметр является положительным целым числом."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Параметр {name} должен быть int > 0, получено: {value!r}")
    return value


def _ensure_batched_to_device(batch: TokenBatch, device: torch.device) -> TokenBatch:
    """Приводит ``TokenBatch`` к форме ``(B, L, ...)`` и переносит его на ``device``."""
    ndim = batch.x_num.ndim
    if ndim == 2:
        return TokenBatch(
            **{name: getattr(batch, name).unsqueeze(0).to(device=device) for name in _TOKEN_BATCH_FIELDS}
        )
    if ndim == 3:
        return TokenBatch(**{name: getattr(batch, name).to(device=device) for name in _TOKEN_BATCH_FIELDS})
    raise ValueError(
        f"Ожидалась форма x_num (L, 8) или (B, L, 8), получено: {tuple(batch.x_num.shape)}"
    )


def _lora_state_to_device(state: LoRAFastState, device: torch.device) -> LoRAFastState:
    """Возвращает копию ``LoRAFastState`` на ``device`` без мутации исходного объекта."""
    return LoRAFastState(
        U1=state.U1.to(device=device),
        V1=state.V1.to(device=device),
        U2=state.U2.to(device=device),
        V2=state.V2.to(device=device),
        U1_init=state.U1_init.to(device=device),
        V1_init=state.V1_init.to(device=device),
        U2_init=state.U2_init.to(device=device),
        V2_init=state.V2_init.to(device=device),
        active_rank=state.active_rank,
    )


def _validate_state_pair(
    states: tuple[LoRAFastState, LoRAFastState],
    name: str,
    device: torch.device,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Проверяет длину пары состояний E-TTT и переносит их на устройство модели."""
    if len(states) != 2:
        raise ValueError(f"Ожидалась пара из 2 состояний {name}, получено: {len(states)}")
    return _lora_state_to_device(states[0], device), _lora_state_to_device(states[1], device)


def _compute_horizon_dt(dt_sec: Tensor, horizon: int) -> Tensor:
    """Суммирует интервалы ``dt_sec[:, k+1..k+h]`` без потери точности от ``t_sec``."""
    seq_len = int(dt_sec.shape[1])
    dt_clean = torch.nan_to_num(dt_sec.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    total = dt_clean[:, 1 : seq_len - horizon + 1].clone()
    for offset in range(2, horizon + 1):
        total = total + dt_clean[:, offset : seq_len - horizon + offset]
    return total


def _jepa_h1_nll_per_coord(
    model: MedAITTTModel,
    batch_dev: TokenBatch,
    out: SequenceForwardOutput,
    pair_mask: Tensor,
) -> float:
    """Вычисляет гауссовский NLL горизонта ``h=1`` (наты на координату) через ``gaussian_jepa_nll``."""
    horizon = model.cfg.jepa_horizons[0]
    seq_len = int(batch_dev.valid_mask.shape[1])
    if seq_len <= horizon or not bool(pair_mask.any()):
        return 0.0
    dt_h = _compute_horizon_dt(batch_dev.dt_sec, horizon)
    z_mean, z_logvar = model.jepa_head(
        out.h_top[:, :-horizon],
        batch_dev.u_exo[:, horizon:],
        dt_h,
        horizon_idx=0,
        force_fp32=True,
    )
    z_target = out.x_enc[:, horizon:].detach()
    loss = gaussian_jepa_nll(z_mean, z_logvar, z_target, pair_mask)
    return float(loss.item())


def _adapt_lora_on_mask(
    model: MedAITTTModel,
    out_base: SequenceForwardOutput,
    init_states: tuple[LoRAFastState, LoRAFastState],
    fisher_dev: tuple[LoRAFastState, LoRAFastState] | None,
    fit_pair_mask: Tensor,
    *,
    lr_cal: float,
    n_probe_steps: int,
    beta_fisher: float,
    max_frob_radius: float,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Выполняет ``n_probe_steps`` аналитических шагов LoRA на маске обучающих пар ``fit``."""
    adapted: list[LoRAFastState] = []
    for idx, (block, pair, init_s) in enumerate(
        zip(model.ettt_layers, out_base.ettt_aux_pairs, init_states)
    ):
        key_full, target_full = block.compute_key_and_target(*pair, force_fp32=True)
        q_fit = key_full[fit_pair_mask]
        t_fit = target_full[fit_pair_mask]
        f_diag = None if fisher_dev is None else fisher_dev[idx]
        cur_s = init_s
        for _ in range(n_probe_steps):
            _loss, grads = analytic_ttt_grad(
                q_batch=q_fit,
                target_batch=t_fit,
                w1_tilde=block.w1_tilde,
                w2_tilde=block.w2_tilde,
                state=cur_s,
                fisher_diag=f_diag,
                ref_state=None,
                gamma_ewc=0.0,
                gamma_ref=0.0,
                ln_weight=block.ttt_norm.weight,
                ln_bias=block.ttt_norm.bias,
                ln_eps=block.ttt_norm.eps,
            )
            cur_s = apply_preconditioned_lora_step(
                state=cur_s,
                grads=grads,
                fisher_diag=f_diag,
                lr=lr_cal,
                gate_g=1.0,
                beta_fisher=beta_fisher,
                max_frob_radius=max_frob_radius,
            )
        adapted.append(cur_s)
    return adapted[0], adapted[1]


def _build_chrono_blocks(valid_mask: Tensor) -> list[np.ndarray]:
    """Делит валидный временной диапазон на 4 последовательных хронологических блока."""
    batch_size, seq_len = int(valid_mask.shape[0]), int(valid_mask.shape[1])
    if batch_size == 1:
        active_idx = torch.nonzero(valid_mask[0], as_tuple=False).squeeze(-1).cpu().numpy()
        # Исключаем хвостовой паддинг, чтобы все 4 блока содержали реальные наблюдения.
        return [blk for blk in np.array_split(active_idx, _N_CHRONO_BLOCKS) if len(blk) > 0]
    return [blk for blk in np.array_split(np.arange(seq_len), _N_CHRONO_BLOCKS) if len(blk) > 0]


class EngramRankSizer:
    """Подбирает эффективный ранг LoRA по информационному выигрышу Engram в битах.

    Оценивает обобщающий прирост NLL в битах методом 4-блочной хронологической
    кросс-оценки ``fit`` (75%) / ``holdout`` (25%) и выбирает минимальный ранг
    ``r in {1, 2, 4, 8, 16}``, покрывающий ``0.95 * delta_i_bits`` с ограничением
    ёмкости малых окон.
    """

    def __init__(
        self,
        kappa_bits_table: dict[int, float],
        n_params_per_rank: int = 4608,
        *,
        n_probe_steps: int = 3,
        beta_fisher: float = 1.0,
        max_frob_radius: float = 1.0,
    ) -> None:
        """Инициализирует сайзер рангов по калибровочной таблице ``engram_kappa_bits``.

        Args:
            kappa_bits_table: Отображение ранга ``r`` в откалиброванные бит/параметр.
            n_params_per_rank: Число адаптируемых параметров LoRA на единицу ранга
                (по умолчанию ``4608`` для ``base_12m``).
            n_probe_steps: Число пробных внутренних шагов LoRA на каждом фолде.
            beta_fisher: Коэффициент предобусловливателя Фишера при пробной адаптации.
            max_frob_radius: Радиус шара Фробениуса ``R_max`` пробной адаптации.
        """
        _require_pos_int("n_params_per_rank", n_params_per_rank)
        if isinstance(n_probe_steps, bool) or not isinstance(n_probe_steps, int) or n_probe_steps < 0:
            raise ValueError(f"Параметр n_probe_steps должен быть int >= 0, получено: {n_probe_steps!r}")
        beta_val = _require_nonneg_finite("beta_fisher", beta_fisher)
        radius_val = float(max_frob_radius)
        if isinstance(max_frob_radius, bool) or not math.isfinite(radius_val) or radius_val <= 0.0:
            raise ValueError(
                f"Параметр max_frob_radius должен быть конечным и > 0, получено: {max_frob_radius!r}"
            )
        cleaned_table: dict[int, float] = {}
        for rank_key, kappa_val in kappa_bits_table.items():
            rk = _require_pos_int("kappa_bits_table key", rank_key)
            cleaned_table[rk] = _require_nonneg_finite(f"kappa_bits_table[{rk}]", kappa_val)

        self.kappa_bits_table = cleaned_table
        self.n_params_per_rank = n_params_per_rank
        self.n_probe_steps = n_probe_steps
        self.beta_fisher = beta_val
        self.max_frob_radius = radius_val

    def estimate_delta_i_bits(
        self,
        model: MedAITTTModel,
        cal_window: TokenBatch,
        fisher_diags: tuple[LoRAFastState, LoRAFastState] | None,
        lr_cal: float,
    ) -> float:
        """Оценивает информационный выигрыш адаптации в битах на калибровочном окне.

        Выполняет 4-блочную хронологическую оценку (``fit`` 75% / ``holdout`` 25%)
        строго в FP32 вне ``autocast``. Для исключения смещения вверх суммирование
        разности ``nll_base - nll_adapt`` выполняется до обрезки в нуль.

        Args:
            model: Модель ``MedAITTTModel``.
            cal_window: Калибровочное окно ``TokenBatch`` формы ``(L, ...)`` или ``(B, L, ...)``.
            fisher_diags: Диагонали Фишера ``F0`` для ``ETTT-2`` и ``ETTT-5`` (либо ``None``).
            lr_cal: Скорость пробной адаптации ``>= 0``.

        Returns:
            Неотрицательная конечная оценка ``delta_i_bits`` в битах.
        """
        lr_val = _require_nonneg_finite("lr_cal", lr_cal)
        device = next(model.parameters()).device
        batch_dev = _ensure_batched_to_device(cal_window, device)
        fisher_dev = (
            None if fisher_diags is None else _validate_state_pair(fisher_diags, "fisher_diags", device)
        )

        n_cal_total = int(batch_dev.valid_mask.sum().item())
        horizon = model.cfg.jepa_horizons[0]
        seq_len = int(batch_dev.valid_mask.shape[1])
        if lr_val == 0.0 or self.n_probe_steps == 0 or n_cal_total < _MIN_CAL_TOKENS or seq_len <= horizon:
            return 0.0

        blocks = _build_chrono_blocks(batch_dev.valid_mask)
        if len(blocks) < 2:
            return 0.0

        was_training = model.training
        model.eval()
        sum_gain_nats = 0.0
        n_hold_total = 0
        try:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                init_states = model.init_fast_states()
                out_base = model.forward_sequence(batch_dev, fast_states=init_states, modality_dropout_p=0.0)
                base_pair_valid = batch_dev.valid_mask[:, :-1] & batch_dev.valid_mask[:, 1:]
                hold_pair_valid = batch_dev.valid_mask[:, :-horizon] & batch_dev.valid_mask[:, horizon:]

                for block_indices in blocks:
                    hold_pos = torch.zeros((seq_len,), dtype=torch.bool, device=device)
                    hold_pos[torch.as_tensor(block_indices, dtype=torch.long, device=device)] = True
                    fit_pos = ~hold_pos

                    # Обе точки пары fit лежат вне holdout, чтобы исключить утечку цели t+1.
                    fit_pair_mask = base_pair_valid & fit_pos[:-1].unsqueeze(0) & fit_pos[1:].unsqueeze(0)
                    # Целевой токен прогноза t+h обязан принадлежать текущему holdout-блоку.
                    hold_pair_mask = hold_pair_valid & hold_pos[horizon:].unsqueeze(0)
                    n_hold_f = int(hold_pair_mask.sum().item())
                    if n_hold_f == 0 or not bool(fit_pair_mask.any()):
                        continue

                    adapted_states = _adapt_lora_on_mask(
                        model=model,
                        out_base=out_base,
                        init_states=init_states,
                        fisher_dev=fisher_dev,
                        fit_pair_mask=fit_pair_mask,
                        lr_cal=lr_val,
                        n_probe_steps=self.n_probe_steps,
                        beta_fisher=self.beta_fisher,
                        max_frob_radius=self.max_frob_radius,
                    )
                    out_adapt = model.forward_sequence(
                        batch_dev, fast_states=adapted_states, modality_dropout_p=0.0
                    )
                    nll_base_f = _jepa_h1_nll_per_coord(model, batch_dev, out_base, hold_pair_mask)
                    nll_adapt_f = _jepa_h1_nll_per_coord(model, batch_dev, out_adapt, hold_pair_mask)
                    # Взрыв NLL (NaN/Inf) означает отсутствие обобщающего выигрыша.
                    if not math.isfinite(nll_base_f) or not math.isfinite(nll_adapt_f):
                        return 0.0
                    sum_gain_nats += (nll_base_f - nll_adapt_f) * float(model.d_model) * float(n_hold_f)
                    n_hold_total += n_hold_f
        finally:
            model.train(was_training)

        if n_hold_total == 0 or not math.isfinite(sum_gain_nats):
            return 0.0
        # Обрезка после суммирования по всем фолдам сохраняет несмещённую оценку чистого выигрыша.
        gain_nats = max(0.0, sum_gain_nats)
        delta_bits = (float(n_cal_total) / (float(n_hold_total) * _LOG_2)) * gain_nats
        return float(delta_bits) if math.isfinite(delta_bits) else 0.0

    def select_rank(
        self,
        delta_i_bits: float,
        n_cal_tokens: int,
        max_rank_cap: int = 16,
    ) -> int:
        """Выбирает минимальный эффективный ранг ``r in {1, 2, 4, 8, 16}``.

        Гарантирует выполнение ограничения ``r <= min(max_rank_cap, max(1, n_cal_tokens // 8))``
        и выбирает минимальный ``r`` с ёмкостью ``C(r) >= 0.95 * delta_i_bits``.

        Args:
            delta_i_bits: Оценённый информационный выигрыш в битах.
            n_cal_tokens: Число валидных токенов калибровочного окна.
            max_rank_cap: Верхний предел ранга из пресета режима мониторинга.

        Returns:
            Выбранный эффективный ранг ``r_eff^*``.

        Raises:
            ValueError: Если переданы некорректные лимиты или в таблице отсутствует нужный ранг.
        """
        if isinstance(n_cal_tokens, bool) or not isinstance(n_cal_tokens, int) or n_cal_tokens < 0:
            raise ValueError(f"Параметр n_cal_tokens должен быть int >= 0, получено: {n_cal_tokens!r}")
        cap_val = _require_pos_int("max_rank_cap", max_rank_cap)
        upper_cap = min(cap_val, max(1, n_cal_tokens // 8))

        if not math.isfinite(delta_i_bits) or delta_i_bits <= 0.0:
            return 1

        candidates = [rank for rank in _ENGRAM_RANKS if rank <= upper_cap]
        if not candidates:
            return 1

        target_bits = _COVERAGE_RATIO * float(delta_i_bits)
        for rank in candidates:
            if rank not in self.kappa_bits_table:
                raise ValueError(f"В таблице kappa_bits_table отсутствует запись для ранга r={rank}.")
            capacity = self.kappa_bits_table[rank] * float(self.n_params_per_rank) * float(rank)
            if capacity >= target_bits:
                return rank
        return candidates[-1]


def compute_forgetting_to_learning_ratio(
    model: MedAITTTModel,
    adapted_states: tuple[LoRAFastState, LoRAFastState],
    holdout_patient_batch: TokenBatch,
    anchor_tier0_batch: TokenBatch,
) -> dict[str, float]:
    """Вычисляет отношение забытых бит к выученным битам ``FLR`` строго в FP32.

    Оценивает изменение гауссовского NLL горизонта ``h=1`` (пересчитанного в биты на шаг
    через умножение на ``d_model / ln(2)``) на контрольном окне пациента и на якорном
    буфере ``Tier 0``.

    Args:
        model: Модель ``MedAITTTModel``.
        adapted_states: Адаптированные быстрые состояния ``(ETTT-2, ETTT-5)``.
        holdout_patient_batch: Отложенное окно текущего пациента ``TokenBatch``.
        anchor_tier0_batch: Якорный буфер базовых сегментов ``Tier 0``.

    Returns:
        Словарь с конечными ключами ``bits_learned_per_step``,
        ``bits_forgotten_per_step`` и ``flr``.
    """
    device = next(model.parameters()).device
    adapted_dev = _validate_state_pair(adapted_states, "adapted_states", device)
    pat_dev = _ensure_batched_to_device(holdout_patient_batch, device)
    anc_dev = _ensure_batched_to_device(anchor_tier0_batch, device)

    horizon = model.cfg.jepa_horizons[0]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
            base_2, _ = model.init_fast_states(active_rank=adapted_dev[0].active_rank)
            _, base_5 = model.init_fast_states(active_rank=adapted_dev[1].active_rank)
            base_states = (base_2, base_5)

            scale = float(model.d_model) / _LOG_2
            pat_mask = (
                pat_dev.valid_mask[:, :-horizon] & pat_dev.valid_mask[:, horizon:]
                if int(pat_dev.valid_mask.shape[1]) > horizon
                else torch.zeros((int(pat_dev.valid_mask.shape[0]), 0), dtype=torch.bool, device=device)
            )
            anc_mask = (
                anc_dev.valid_mask[:, :-horizon] & anc_dev.valid_mask[:, horizon:]
                if int(anc_dev.valid_mask.shape[1]) > horizon
                else torch.zeros((int(anc_dev.valid_mask.shape[0]), 0), dtype=torch.bool, device=device)
            )

            pat_base_out = model.forward_sequence(pat_dev, fast_states=base_states, modality_dropout_p=0.0)
            pat_adapt_out = model.forward_sequence(pat_dev, fast_states=adapted_dev, modality_dropout_p=0.0)
            nll_p_base = _jepa_h1_nll_per_coord(model, pat_dev, pat_base_out, pat_mask)
            nll_p_adapt = _jepa_h1_nll_per_coord(model, pat_dev, pat_adapt_out, pat_mask)

            anc_base_out = model.forward_sequence(anc_dev, fast_states=base_states, modality_dropout_p=0.0)
            anc_adapt_out = model.forward_sequence(anc_dev, fast_states=adapted_dev, modality_dropout_p=0.0)
            nll_a_base = _jepa_h1_nll_per_coord(model, anc_dev, anc_base_out, anc_mask)
            nll_a_adapt = _jepa_h1_nll_per_coord(model, anc_dev, anc_adapt_out, anc_mask)
    finally:
        model.train(was_training)

    if not math.isfinite(nll_p_base) or not math.isfinite(nll_p_adapt):
        bits_learned = 0.0
    else:
        learned_raw = (nll_p_base - nll_p_adapt) * scale
        bits_learned = max(0.0, learned_raw) if math.isfinite(learned_raw) else 0.0

    # Взрыв NLL на якоре нельзя маскировать нулём: сигнализируем максимальным конечным FLR.
    if not math.isfinite(nll_a_base) or not math.isfinite(nll_a_adapt):
        bits_forgotten = _FLR_MAX_FINITE
        flr = _FLR_MAX_FINITE
    else:
        forgotten_raw = (nll_a_adapt - nll_a_base) * scale
        bits_forgotten = max(0.0, forgotten_raw) if math.isfinite(forgotten_raw) else _FLR_MAX_FINITE
        # Безопасное деление исключает NaN/Inf при почти нулевом приросте на пациенте.
        if bits_learned <= _FLR_DENOM_FLOOR and bits_forgotten <= _FLR_DENOM_FLOOR:
            flr = 0.0
        else:
            raw_flr = bits_forgotten / max(bits_learned, _FLR_DENOM_FLOOR)
            flr = float(raw_flr) if math.isfinite(raw_flr) else _FLR_MAX_FINITE

    return {
        "bits_learned_per_step": float(bits_learned),
        "bits_forgotten_per_step": float(bits_forgotten),
        "flr": float(flr),
    }
