"""Тесты EngramRankSizer, метрики FLR, OneStepFDFTLE и индикаторов CSD."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import Tensor

from medaittt.config import ModelConfig
from medaittt.model.backbone import MedAITTTModel
from medaittt.model.ettt import LoRAFastState, apply_preconditioned_lora_step
from medaittt.monitor import (
    CSDWindowMetrics,
    EngramRankSizer,
    OneStepFDFTLE,
    compose_robust_csd_index,
    compute_csd_window_metrics,
    compute_forgetting_to_learning_ratio,
)
from medaittt.shards.schema import EXO_DIM, EXO_MASK_DIM, NUM_CHANNELS, TokenBatch, WAVE_CHANNELS, WAVE_SAMPLES
from medaittt.train.losses import gaussian_jepa_nll
from medaittt.train.stages import run_stage1_step


def _make_synthetic_batch(
    *,
    batch_size: int,
    seq_len: int,
    seed: int,
    shift_scale: float = 0.0,
    freq: float = 0.2,
    dt_val: float = 60.0,
    batched: bool = True,
) -> TokenBatch:
    """Создаёт детерминированный синтетический ``TokenBatch`` для тестов Engram и FLR."""
    rng = np.random.default_rng(seed)
    t_row = np.arange(seq_len, dtype=np.float64) * dt_val
    t_sec = np.broadcast_to(t_row[None, :], (batch_size, seq_len)).copy()
    dt_sec = np.full((batch_size, seq_len), dt_val, dtype=np.float32)

    phase = np.linspace(0.0, freq * seq_len, seq_len, dtype=np.float32)[None, :, None]
    harmonics = np.arange(1, NUM_CHANNELS + 1, dtype=np.float32)[None, None, :]
    x_num = np.sin(phase * harmonics * 0.25) + shift_scale * np.cos(phase * 0.5 + harmonics)
    x_num = x_num + rng.normal(0.0, 0.05, size=(batch_size, seq_len, NUM_CHANNELS)).astype(np.float32)
    x_num = x_num.astype(np.float32)

    m_num = np.ones((batch_size, seq_len, NUM_CHANNELS), dtype=np.float32)
    delta_num = np.zeros((batch_size, seq_len, NUM_CHANNELS), dtype=np.float32)
    sqi = np.ones((batch_size, seq_len), dtype=np.float32)
    u_exo = np.zeros((batch_size, seq_len, EXO_DIM), dtype=np.float32)
    u_exo[:, :, 0] = np.sin(phase[:, :, 0] * 0.3)
    m_exo = np.ones((batch_size, seq_len, EXO_MASK_DIM), dtype=np.float32)
    x_wave = np.zeros((batch_size, seq_len, WAVE_CHANNELS, WAVE_SAMPLES), dtype=np.float32)
    m_wave = np.zeros((batch_size, seq_len), dtype=np.float32)
    valid_mask = np.ones((batch_size, seq_len), dtype=bool)

    tensors = {
        "t_sec": torch.from_numpy(t_sec),
        "dt_sec": torch.from_numpy(dt_sec),
        "x_num": torch.from_numpy(x_num),
        "m_num": torch.from_numpy(m_num),
        "delta_num": torch.from_numpy(delta_num),
        "sqi": torch.from_numpy(sqi),
        "u_exo": torch.from_numpy(u_exo),
        "m_exo": torch.from_numpy(m_exo),
        "x_wave": torch.from_numpy(x_wave),
        "m_wave": torch.from_numpy(m_wave),
        "valid_mask": torch.from_numpy(valid_mask),
    }
    if not batched:
        assert batch_size == 1
        tensors = {k: v[0] for k, v in tensors.items()}
    return TokenBatch(**tensors)


def _install_test_svd_basis(model: MedAITTTModel, scale: float = 0.05) -> None:
    """Устанавливает ненулевой ортогональный базис в E-TTT слоях для невырожденных градиентов."""
    gen = torch.Generator(device="cpu").manual_seed(2026)
    for block in model.ettt_layers:
        h, d, r = block.ttt_mlp_hidden, block.d_model, block.lora_max_rank
        u1, _ = torch.linalg.qr(torch.randn((h, r), generator=gen, dtype=torch.float32), mode="reduced")
        v1, _ = torch.linalg.qr(torch.randn((d, r), generator=gen, dtype=torch.float32), mode="reduced")
        u2, _ = torch.linalg.qr(torch.randn((d, r), generator=gen, dtype=torch.float32), mode="reduced")
        v2, _ = torch.linalg.qr(torch.randn((h, r), generator=gen, dtype=torch.float32), mode="reduced")
        block.install_gradient_svd_basis(u1 * scale, v1 * scale, u2 * scale, v2 * scale)


def _make_uniform_fisher(
    model: MedAITTTModel,
    value: float = 1.0,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Создаёт пару диагоналей Фишера с постоянным значением ``value``."""
    states = model.init_fast_states()
    result: list[LoRAFastState] = []
    for st in states:
        result.append(
            LoRAFastState(
                U1=torch.full_like(st.U1, value),
                V1=torch.full_like(st.V1, value),
                U2=torch.full_like(st.U2, value),
                V2=torch.full_like(st.V2, value),
                U1_init=torch.zeros_like(st.U1),
                V1_init=torch.zeros_like(st.V1),
                U2_init=torch.zeros_like(st.U2),
                V2_init=torch.zeros_like(st.V2),
                active_rank=st.active_rank,
            )
        )
    return result[0], result[1]


def _estimate_anchor_jepa_fisher(
    model: MedAITTTModel,
    anchor_batch: TokenBatch,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Оценивает нормированную диагональ Фишера ``F0`` по чувствительности JEPA NLL якоря."""
    init_states = model.init_fast_states()
    for state in init_states:
        for name in ("U1", "V1", "U2", "V2"):
            getattr(state, name).requires_grad_(True)
    out = model.forward_sequence(anchor_batch, fast_states=init_states, modality_dropout_p=0.0)
    z_mean, z_logvar = model.jepa_head(
        out.h_top[:, :-1],
        anchor_batch.u_exo[:, 1:],
        anchor_batch.dt_sec[:, 1:],
        horizon_idx=0,
        force_fp32=True,
    )
    pair_mask = anchor_batch.valid_mask[:, :-1] & anchor_batch.valid_mask[:, 1:]
    nll = gaussian_jepa_nll(z_mean, z_logvar, out.x_enc[:, 1:].detach(), pair_mask)
    nll.backward()

    raw_sq = [getattr(st, name).grad.detach().square() for st in init_states for name in ("U1", "V1", "U2", "V2")]
    mean_f = torch.cat([tensor.reshape(-1) for tensor in raw_sq]).mean().clamp_min(1e-12)
    diags: list[LoRAFastState] = []
    for st in init_states:
        diags.append(
            LoRAFastState(
                U1=st.U1.grad.detach().square() / mean_f + 1e-8,
                V1=st.V1.grad.detach().square() / mean_f + 1e-8,
                U2=st.U2.grad.detach().square() / mean_f + 1e-8,
                V2=st.V2.grad.detach().square() / mean_f + 1e-8,
                U1_init=torch.zeros_like(st.U1),
                V1_init=torch.zeros_like(st.V1),
                U2_init=torch.zeros_like(st.U2),
                V2_init=torch.zeros_like(st.V2),
                active_rank=st.active_rank,
            )
        )
    return diags[0], diags[1]


def _adapt_patient_jepa(
    model: MedAITTTModel,
    cal_batch: TokenBatch,
    fisher_diags: tuple[LoRAFastState, LoRAFastState] | None,
    *,
    lr: float,
    n_steps: int,
    beta_fisher: float,
    gamma_ewc: float,
    max_frob_radius: float = 5.0,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Адаптирует быстрые веса LoRA на окне пациента с опциональным EWC/Фишер-предобусловливанием."""
    cur_states = model.init_fast_states()
    pair_mask = cal_batch.valid_mask[:, :-1] & cal_batch.valid_mask[:, 1:]
    for _ in range(n_steps):
        req_states = tuple(
            LoRAFastState(
                U1=st.U1.detach().clone().requires_grad_(True),
                V1=st.V1.detach().clone().requires_grad_(True),
                U2=st.U2.detach().clone().requires_grad_(True),
                V2=st.V2.detach().clone().requires_grad_(True),
                U1_init=st.U1_init.detach(),
                V1_init=st.V1_init.detach(),
                U2_init=st.U2_init.detach(),
                V2_init=st.V2_init.detach(),
                active_rank=st.active_rank,
            )
            for st in cur_states
        )
        out = model.forward_sequence(cal_batch, fast_states=req_states, modality_dropout_p=0.0)
        z_mean, z_logvar = model.jepa_head(
            out.h_top[:, :-1],
            cal_batch.u_exo[:, 1:],
            cal_batch.dt_sec[:, 1:],
            horizon_idx=0,
            force_fp32=True,
        )
        loss = gaussian_jepa_nll(z_mean, z_logvar, out.x_enc[:, 1:].detach(), pair_mask)
        if fisher_diags is not None and gamma_ewc > 0.0:
            for st, f_st in zip(req_states, fisher_diags):
                for name in ("U1", "V1", "U2", "V2"):
                    diff = getattr(st, name) - getattr(st, f"{name}_init")
                    loss = loss + 0.5 * gamma_ewc * (getattr(f_st, name) * diff.square()).sum()
        loss.backward()

        next_states: list[LoRAFastState] = []
        for idx, st in enumerate(req_states):
            grads = LoRAFastState(
                U1=st.U1.grad.detach(),
                V1=st.V1.grad.detach(),
                U2=st.U2.grad.detach(),
                V2=st.V2.grad.detach(),
                U1_init=torch.zeros_like(st.U1),
                V1_init=torch.zeros_like(st.V1),
                U2_init=torch.zeros_like(st.U2),
                V2_init=torch.zeros_like(st.V2),
                active_rank=st.active_rank,
            )
            next_states.append(
                apply_preconditioned_lora_step(
                    state=st,
                    grads=grads,
                    fisher_diag=None if fisher_diags is None else fisher_diags[idx],
                    lr=lr,
                    gate_g=1.0,
                    beta_fisher=beta_fisher,
                    max_frob_radius=max_frob_radius,
                )
            )
        cur_states = (next_states[0], next_states[1])
    return cur_states


def _simulate_ou(
    *,
    kappa: float,
    n_steps: int,
    dt: float,
    sigma: float,
    seed: int,
) -> np.ndarray:
    """Генерирует точный 1D процесс Орнштейна–Уленбека с заданной скоростью релаксации."""
    rng = np.random.default_rng(seed)
    phi = math.exp(-kappa * dt)
    innov_std = sigma * math.sqrt((1.0 - phi * phi) / (2.0 * kappa))
    x = np.zeros(n_steps, dtype=np.float64)
    for idx in range(1, n_steps):
        x[idx] = phi * x[idx - 1] + rng.normal(0.0, innov_std)
    return x


def test_engram_rank_sizer_caps_and_monotonic_selection() -> None:
    """Проверяет ограничение ранга на малых окнах CinC 2019 и выбор ранга при сдвиге."""
    kappa_table = {1: 0.01, 2: 0.01, 4: 0.01, 8: 0.01, 16: 0.01}
    sizer = EngramRankSizer(kappa_bits_table=kappa_table, n_params_per_rank=4608)

    # Малое окно CinC 2019 (12 токенов): даже при гигантском delta_i_bits ранг <= 2.
    rank_cinc = sizer.select_rank(delta_i_bits=1.0e6, n_cal_tokens=12, max_rank_cap=16)
    assert rank_cinc <= 2
    assert rank_cinc == 1

    # Нулевой индивидуальный сдвиг -> минимальный ранг r_eff^* = 1.
    rank_zero = sizer.select_rank(delta_i_bits=0.0, n_cal_tokens=512, max_rank_cap=16)
    assert rank_zero == 1

    # Большой стационарный сдвиг на длинном окне (512 токенов) -> старший ранг 16.
    cap_r8 = kappa_table[8] * 4608 * 8
    rank_high = sizer.select_rank(delta_i_bits=cap_r8 * 1.5, n_cal_tokens=512, max_rank_cap=16)
    assert rank_high == 16

    # Промежуточное значение выбирает минимальный ранг с C(r) >= 0.95 * delta_i_bits.
    cap_r4 = kappa_table[4] * 4608 * 4
    rank_mid = sizer.select_rank(delta_i_bits=cap_r4 / 0.95, n_cal_tokens=512, max_rank_cap=16)
    assert rank_mid == 4

    # Реальная 4-блочная оценка estimate_delta_i_bits на модели tiny.
    torch.manual_seed(11)
    model = MedAITTTModel(ModelConfig.tiny())
    _install_test_svd_basis(model)
    fisher = _make_uniform_fisher(model, value=1.0)

    # Нулевая скорость калибровки -> ровно 0.0 бит (нет смещения вверх).
    cal_12 = _make_synthetic_batch(batch_size=1, seq_len=12, seed=101, batched=False)
    bits_zero = sizer.estimate_delta_i_bits(model, cal_12, fisher, lr_cal=0.0)
    assert math.isfinite(bits_zero) and bits_zero == 0.0
    assert sizer.select_rank(bits_zero, n_cal_tokens=12) <= 2

    # Короткое окно (< 8 токенов) возвращает конечный 0.0 без исключений.
    cal_short = _make_synthetic_batch(batch_size=1, seq_len=6, seed=102, batched=True)
    assert sizer.estimate_delta_i_bits(model, cal_short, fisher, lr_cal=0.05) == 0.0

    # Информативное окно с ненулевой калибровкой возвращает строго положительный выигрыш в битах.
    cal_long = _make_synthetic_batch(batch_size=1, seq_len=48, seed=103, shift_scale=3.0, batched=True)
    bits_pos = sizer.estimate_delta_i_bits(model, cal_long, fisher, lr_cal=0.1)
    assert math.isfinite(bits_pos) and bits_pos > 0.0

    # Проверка, что переданные fisher_diags не были мутированы.
    assert float(fisher[0].U1.min().item()) == 1.0
    assert float(fisher[0].U1.max().item()) == 1.0


def test_engram_estimate_delta_i_bits_unbiased_sum_without_per_token_clamp() -> None:
    """Проверяет отсутствие смещения вверх при смешанных знаках разницы NLL по токенам."""
    torch.manual_seed(17)
    model = MedAITTTModel(ModelConfig.tiny())
    _install_test_svd_basis(model)
    fisher = _make_uniform_fisher(model, value=1.0)
    sizer = EngramRankSizer(kappa_bits_table={1: 1.0, 2: 1.0, 4: 1.0, 8: 1.0, 16: 1.0}, n_params_per_rank=384)

    # При огромном lr_cal адаптация на малом окне ухудшает суммарный holdout NLL.
    cal_batch = _make_synthetic_batch(batch_size=1, seq_len=24, seed=205, shift_scale=0.1, batched=True)
    bits = sizer.estimate_delta_i_bits(model, cal_batch, fisher, lr_cal=5.0)
    assert math.isfinite(bits)
    assert bits >= 0.0
    assert bits == 0.0


def test_flr_reduced_by_fisher_preconditioning_and_zero_safe() -> None:
    """Проверяет строгое снижение FLR при предобусловливании F0 и защиту деления на ноль."""
    torch.manual_seed(23)
    model = MedAITTTModel(ModelConfig.tiny())
    _install_test_svd_basis(model, scale=0.1)

    anchor_batch = _make_synthetic_batch(batch_size=2, seq_len=24, seed=301, shift_scale=0.0, freq=0.15)
    patient_cal = _make_synthetic_batch(batch_size=1, seq_len=24, seed=302, shift_scale=3.0, freq=0.6)
    patient_hold = _make_synthetic_batch(batch_size=1, seq_len=24, seed=303, shift_scale=3.0, freq=0.6)

    # Обучаем базовую модель на якорном распределении Tier 0, чтобы забывание было реальным.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(15):
        run_stage1_step(model, anchor_batch, opt, modality_dropout_p=0.0, lambda_vic=0.1, lambda_aux=0.5)

    # Нулевая адаптация -> нулевое обучение, нулевое забывание и FLR = 0.0 без NaN/Inf.
    base_states = model.init_fast_states()
    zero_metrics = compute_forgetting_to_learning_ratio(model, base_states, patient_hold, anchor_batch)
    assert set(zero_metrics.keys()) == {"bits_learned_per_step", "bits_forgotten_per_step", "flr"}
    assert zero_metrics["bits_learned_per_step"] == 0.0
    assert zero_metrics["bits_forgotten_per_step"] == 0.0
    assert zero_metrics["flr"] == 0.0

    # Оцениваем чувствительность якоря и сравниваем адаптацию с F0 против адаптации без F0.
    fisher_anchor = _estimate_anchor_jepa_fisher(model, anchor_batch)
    adapted_no_f = _adapt_patient_jepa(
        model,
        patient_cal,
        fisher_diags=None,
        lr=50.0,
        n_steps=5,
        beta_fisher=0.0,
        gamma_ewc=0.0,
        max_frob_radius=5.0,
    )
    adapted_with_f = _adapt_patient_jepa(
        model,
        patient_cal,
        fisher_diags=fisher_anchor,
        lr=50.0,
        n_steps=5,
        beta_fisher=50.0,
        gamma_ewc=0.0,
        max_frob_radius=5.0,
    )

    m_no_f = compute_forgetting_to_learning_ratio(model, adapted_no_f, patient_hold, anchor_batch)
    m_with_f = compute_forgetting_to_learning_ratio(model, adapted_with_f, patient_hold, anchor_batch)
    for metrics in (m_no_f, m_with_f):
        for val in metrics.values():
            assert isinstance(val, float) and math.isfinite(val) and val >= 0.0

    assert m_no_f["bits_forgotten_per_step"] > 0.0
    assert m_with_f["bits_learned_per_step"] > 0.0
    assert m_with_f["bits_forgotten_per_step"] < m_no_f["bits_forgotten_per_step"]
    assert m_with_f["flr"] < m_no_f["flr"]

    # Краевой случай: bits_learned_per_step == 0.0 при положительном забывании -> конечный float.
    pat_too_short = _make_synthetic_batch(batch_size=1, seq_len=1, seed=304)
    m_div_guard = compute_forgetting_to_learning_ratio(model, adapted_no_f, pat_too_short, anchor_batch)
    assert m_div_guard["bits_learned_per_step"] == 0.0
    assert m_div_guard["bits_forgotten_per_step"] > 0.0
    assert math.isfinite(m_div_guard["flr"]) and m_div_guard["flr"] > 0.0


def test_one_step_fd_ftle_and_reinit_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверяет 1-шаговый замкнутый FD-FTLE, ре-инициализацию v и безопасный sum(dt) <= 0."""
    torch.manual_seed(29)
    model = MedAITTTModel(ModelConfig.tiny())
    _install_test_svd_basis(model)
    ref_states = model.init_fast_states()
    carry = model.init_carry(batch_size=1, device=torch.device("cpu"))
    flat_h = carry.flatten_states()
    prev_x = torch.randn((1, model.d_model), dtype=torch.float32)
    u_exo = torch.randn((1, EXO_DIM), dtype=torch.float32)
    dt_next = torch.tensor([60.0], dtype=torch.float32)

    tracker = OneStepFDFTLE(eps=1e-3)
    assert tracker.estimate_ftle() == 0.0

    log_s1 = tracker.step(model, flat_h, prev_x, u_exo, dt_next, ref_states)
    log_s2 = tracker.step(model, flat_h, prev_x, u_exo, dt_next, ref_states)
    ftle = tracker.estimate_ftle()
    assert math.isfinite(log_s1) and math.isfinite(log_s2) and math.isfinite(ftle)
    assert abs(ftle - (log_s1 + log_s2) / 120.0) < 1e-9

    # Защита при sum(dt) <= 0 -> 0.0 без деления на ноль.
    tracker_zero_dt = OneStepFDFTLE(eps=1e-3)
    tracker_zero_dt.step(model, flat_h, prev_x, u_exo, torch.tensor([0.0]), ref_states)
    assert tracker_zero_dt.estimate_ftle() == 0.0

    # Защита при ||v_tilde||_2 < 1e-12: направление v ре-инициализируется к норме 1.0.
    def _constant_phi(
        flat_h_prev: Tensor,
        prev_x_enc: Tensor,
        u_exo_next: Tensor,
        dt_next_in: Tensor,
        ref_fast_states: tuple[LoRAFastState, LoRAFastState],
    ) -> Tensor:
        return torch.zeros_like(flat_h_prev, dtype=torch.float32)

    monkeypatch.setattr(model, "closed_loop_step_phi_ref", _constant_phi)
    tracker_flat = OneStepFDFTLE(eps=1e-3)
    log_s_zero = tracker_flat.step(model, flat_h, prev_x, u_exo, dt_next, ref_states)
    assert math.isfinite(log_s_zero)
    assert math.isclose(log_s_zero, math.log(1e-12), rel_tol=1e-6)
    assert tracker_flat.direction is not None
    v_norm = float(torch.linalg.vector_norm(tracker_flat.direction, dim=-1).item())
    assert math.isclose(v_norm, 1.0, rel_tol=1e-5, abs_tol=1e-5)
    assert math.isfinite(tracker_flat.estimate_ftle())


def test_csd_monotonic_on_ou_approaching_bifurcation() -> None:
    """Проверяет одновременный рост variance_v, autocorr_a и CSD_t при kappa(t) -> 0+."""
    kappas = [0.8, 0.3, 0.1, 0.03, 0.01]
    dt = 1.0
    window_len = 800
    metrics_list: list[CSDWindowMetrics] = []
    rng_aux = np.random.default_rng(77)

    for idx, kappa in enumerate(kappas):
        u_1d = _simulate_ou(kappa=kappa, n_steps=window_len, dt=dt, sigma=0.5, seed=500 + idx)
        residuals = np.zeros((window_len, 4), dtype=np.float64)
        residuals[:, 0] = u_1d
        residuals[:, 1:] = rng_aux.normal(0.0, 0.02, size=(window_len, 3))
        dt_arr = np.full(window_len, dt, dtype=np.float64)
        min_alphas = np.full((window_len, 4), kappa, dtype=np.float64)
        m = compute_csd_window_metrics(
            residuals=residuals,
            dt_sec=dt_arr,
            ftle=-kappa,
            min_alphas=min_alphas,
            dt_nominal_sec=dt,
        )
        metrics_list.append(m)

    # По мере замедления релаксации растут variance_v и autocorr_a (и log_tau_ssm, ftle).
    assert metrics_list[-1].variance_v > metrics_list[0].variance_v
    assert metrics_list[-1].autocorr_a > metrics_list[0].autocorr_a
    assert metrics_list[-1].log_tau_ssm > metrics_list[0].log_tau_ssm
    assert metrics_list[-1].ftle > metrics_list[0].ftle
    assert metrics_list[2].variance_v > metrics_list[0].variance_v
    assert metrics_list[2].autocorr_a > metrics_list[0].autocorr_a

    # Калибровка по первому стабильному режиму: композитный индекс CSD_t растёт.
    cal_m0 = np.array(
        [
            metrics_list[0].ftle,
            metrics_list[0].log_tau_ssm,
            metrics_list[0].variance_v,
            metrics_list[0].autocorr_a,
            metrics_list[0].surprise_e,
        ],
        dtype=np.float64,
    )
    cal_mads = np.full(5, 0.2, dtype=np.float64)
    csd_scores: list[float] = []
    for end_idx in range(1, len(metrics_list) + 1):
        score = compose_robust_csd_index(
            history=metrics_list[:end_idx],
            cal_medians=cal_m0,
            cal_mads=cal_mads,
            trend_len=5,
        )
        assert math.isfinite(score)
        csd_scores.append(score)

    assert csd_scores[-1] > csd_scores[1] > csd_scores[0]


def test_csd_ledoit_wolf_and_daily_dt_scale() -> None:
    """Проверяет сжатие Ледуа–Вульфа при W_pts < 16 и сходимость kappa на суточной сетке."""
    rng = np.random.default_rng(42)
    r_small = rng.normal(0.0, 0.5, size=(6, 8)).astype(np.float64)
    r_centered = r_small - r_small.mean(axis=0, keepdims=True)
    s_hat = (r_centered.T @ r_centered) / float(len(r_small) - 1)
    s_reg = s_hat + (1e-3 * float(np.trace(s_hat)) / 8.0) * np.eye(8, dtype=np.float64)
    expected_lam_max = float(np.linalg.eigvalsh(s_reg)[-1])

    m_small = compute_csd_window_metrics(
        residuals=r_small,
        dt_sec=np.full(6, 3600.0, dtype=np.float64),
        ftle=-1e-4,
        min_alphas=np.full(4, 1e-4, dtype=np.float64),
        dt_nominal_sec=3600.0,
    )
    assert math.isfinite(m_small.variance_v)
    assert math.isclose(m_small.variance_v, math.log(expected_lam_max), rel_tol=1e-9, abs_tol=1e-9)

    # Точное восстановление autocorr_a на CinC 2019 (dt = 3600, tau = 12 ч) и chronic_daily (dt = 86400, tau = 10 сут).
    for dt_val, tau_mult, seed in ((3600.0, 12.0, 911), (86400.0, 10.0, 912)):
        kappa_true = 1.0 / (tau_mult * dt_val)
        u_series = _simulate_ou(kappa=kappa_true, n_steps=1500, dt=dt_val, sigma=1e-2, seed=seed)
        metrics = compute_csd_window_metrics(
            residuals=u_series[:, None],
            dt_sec=np.full(1500, dt_val, dtype=np.float64),
            ftle=-kappa_true,
            min_alphas=np.full(4, kappa_true, dtype=np.float64),
            dt_nominal_sec=dt_val,
        )
        expected_a = math.atanh(min(0.995, math.exp(-kappa_true * dt_val)))
        assert math.isclose(metrics.autocorr_a, expected_a, abs_tol=0.15)


def test_csd_flat_sensor_zero_mad_and_huge_dt_gap() -> None:
    """Review Focus #1 и #2: нулевые остатки, нулевой MAD и разрыв dt = 172800.0 без NaN/Inf."""
    r_zero = np.zeros((10, 6), dtype=np.float64)
    dt_gap = np.full(10, 300.0, dtype=np.float64)
    dt_gap[5] = 172800.0
    pred_logvar = np.full((10, 6), -2.0, dtype=np.float64)

    m_zero = compute_csd_window_metrics(
        residuals=r_zero,
        dt_sec=dt_gap,
        ftle=0.0,
        min_alphas=np.zeros((10, 4), dtype=np.float64),
        dt_nominal_sec=300.0,
        pred_logvar=pred_logvar,
    )
    for field_val in (
        m_zero.ftle,
        m_zero.log_tau_ssm,
        m_zero.variance_v,
        m_zero.autocorr_a,
        m_zero.surprise_e,
    ):
        assert isinstance(field_val, float)
        assert math.isfinite(field_val)

    # Целое окно со скачками dt = 172800.0 на ненулевом ряде (проверка защиты exp(-kappa * dt)).
    rng = np.random.default_rng(12)
    r_nz = rng.normal(0.0, 0.3, size=(12, 4)).astype(np.float64)
    m_gap_all = compute_csd_window_metrics(
        residuals=r_nz,
        dt_sec=np.full(12, 172800.0, dtype=np.float64),
        ftle=-0.01,
        min_alphas=np.full(4, 1e-3, dtype=np.float64),
        dt_nominal_sec=300.0,
    )
    for field_val in (
        m_gap_all.ftle,
        m_gap_all.log_tau_ssm,
        m_gap_all.variance_v,
        m_gap_all.autocorr_a,
        m_gap_all.surprise_e,
    ):
        assert isinstance(field_val, float)
        assert math.isfinite(field_val)

    # Константная история и нулевой MAD -> kendalltau(nan -> 0.0), пол 1e-6, конечный float.
    cal_med = np.array(
        [m_zero.ftle, m_zero.log_tau_ssm, m_zero.variance_v, m_zero.autocorr_a, m_zero.surprise_e],
        dtype=np.float64,
    )
    cal_mads_zero = np.zeros(5, dtype=np.float64)
    csd_const = compose_robust_csd_index([m_zero] * 8, cal_med, cal_mads_zero, trend_len=8)
    assert isinstance(csd_const, float) and math.isfinite(csd_const)
    assert csd_const == 0.0

    # Проверка ненулевого отклонения при нулевом MAD (пол 1e-6, но не Inf/NaN).
    csd_shift = compose_robust_csd_index(
        [m_zero] * 7 + [CSDWindowMetrics(0.1, m_zero.log_tau_ssm, m_zero.variance_v, 0.0, m_zero.surprise_e)],
        cal_med,
        cal_mads_zero,
        trend_len=8,
    )
    assert isinstance(csd_shift, float) and math.isfinite(csd_shift) and csd_shift > 0.0


def test_csd_white_noise_with_huge_dt_gap_not_stuck_high() -> None:
    """Проверяет, что белый шум с разрывом dt = 172800 при dt_0 = 300 не даёт ложный autocorr_a."""
    rng = np.random.default_rng(123)
    # Одиночный огромный разрыв на фоне регулярного шага 300 с.
    r_one_gap = rng.normal(0.0, 0.3, size=(40, 4)).astype(np.float64)
    dt_one_gap = np.full(40, 300.0, dtype=np.float64)
    dt_one_gap[20] = 172800.0
    m_one_gap = compute_csd_window_metrics(
        residuals=r_one_gap,
        dt_sec=dt_one_gap,
        ftle=-0.01,
        min_alphas=np.full(4, 1e-3, dtype=np.float64),
        dt_nominal_sec=300.0,
    )
    assert math.isfinite(m_one_gap.autocorr_a) and m_one_gap.autocorr_a < 0.5

    # Длинное окно белого шума со сплошными разрывами dt = 172800 с при dt_nominal_sec = 300 с.
    r_all_gap = rng.normal(0.0, 0.3, size=(200, 4)).astype(np.float64)
    m_all_gap = compute_csd_window_metrics(
        residuals=r_all_gap,
        dt_sec=np.full(200, 172800.0, dtype=np.float64),
        ftle=-0.01,
        min_alphas=np.full(4, 1e-3, dtype=np.float64),
        dt_nominal_sec=300.0,
    )
    assert math.isfinite(m_all_gap.autocorr_a) and m_all_gap.autocorr_a < 0.5


def test_compose_robust_csd_index_kendall_directions() -> None:
    """Проверяет множители Кендалла при z_last > 0: константа (0.5) и убывание (0.0)."""
    cal_med = np.zeros(5, dtype=np.float64)
    cal_mads = np.full(5, 1.0 / 1.4826, dtype=np.float64)
    weights = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    # Константный положительный хвост (z_last = 2.0, tau = 0.0 -> множитель 0.5 -> индекс 1.0).
    const_hist = [CSDWindowMetrics(2.0, 0.0, 0.0, 0.0, 0.0) for _ in range(6)]
    score_const = compose_robust_csd_index(const_hist, cal_med, cal_mads, trend_len=6, weights=weights)
    assert math.isclose(score_const, 1.0, rel_tol=1e-9, abs_tol=1e-9)

    # Убывающий положительный хвост (z_last = 2.0, tau < 0 -> множитель 0.0 -> вклад 0.0).
    down_hist = [CSDWindowMetrics(val, 0.0, 0.0, 0.0, 0.0) for val in (7.0, 6.0, 5.0, 4.0, 3.0, 2.0)]
    score_down = compose_robust_csd_index(down_hist, cal_med, cal_mads, trend_len=6, weights=weights)
    assert score_down == 0.0


def test_nonfinite_nll_not_masked_as_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """Проверяет явную обработку NaN/Inf NLL в FLR (максимальный конечный штраф) и Engram (0.0)."""
    import medaittt.monitor.engram as engram_mod

    torch.manual_seed(31)
    model = MedAITTTModel(ModelConfig.tiny())
    _install_test_svd_basis(model)
    fisher = _make_uniform_fisher(model, value=1.0)
    sizer = EngramRankSizer(kappa_bits_table={1: 1.0, 2: 1.0, 4: 1.0, 8: 1.0, 16: 1.0}, n_params_per_rank=384)
    batch = _make_synthetic_batch(batch_size=1, seq_len=16, seed=401, shift_scale=1.0)
    states = model.init_fast_states()

    for bad_val in (float("nan"), float("inf")):
        def _bad_nll(
            z_pred_mean: Tensor,
            z_pred_logvar: Tensor,
            z_target_sg: Tensor,
            mask: Tensor | None = None,
            _val: float = bad_val,
        ) -> Tensor:
            return torch.tensor(_val, dtype=torch.float32, device=z_pred_mean.device)

        monkeypatch.setattr(engram_mod, "gaussian_jepa_nll", _bad_nll)
        assert sizer.estimate_delta_i_bits(model, batch, fisher, lr_cal=0.1) == 0.0

        flr_metrics = compute_forgetting_to_learning_ratio(model, states, batch, batch)
        assert flr_metrics["bits_learned_per_step"] == 0.0
        assert flr_metrics["bits_forgotten_per_step"] == engram_mod._FLR_MAX_FINITE
        assert flr_metrics["flr"] == engram_mod._FLR_MAX_FINITE


def test_monitor_modules_have_no_leakage_references() -> None:
    """Проверяет отсутствие ссылок на файлы разметки событий в модулях monitor."""
    monitor_dir = Path(__file__).resolve().parent.parent / "src" / "medaittt" / "monitor"
    py_files = sorted(monitor_dir.glob("*.py"))
    assert len(py_files) >= 3
    forbidden = ("events" + ".parquet", "Clinical" + "EventRecord")
    for path in py_files:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Обнаружен запрещённый токен {token!r} в {path}"
