"""Тесты DualPathFrontEnd, ZOH-дискретизации, ассоциативного скана и BioSSMBlock."""

from __future__ import annotations

import math

import pytest
import torch

from medaittt.config import ModelConfig
from medaittt.model import (
    BioSSMBlock,
    DualPathFrontEnd,
    parallel_scan_2x2,
    zoh_discretize_2x2,
)
from medaittt.shards.schema import EXO_DIM, EXO_MASK_DIM, NUM_CHANNELS, TokenBatch, WAVE_CHANNELS, WAVE_SAMPLES


def _make_batch(
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
    m_wave_prob: float = 0.5,
) -> TokenBatch:
    """Формирует батчированный синтетический TokenBatch для тестов фронтенда."""
    t_sec = torch.cumsum(
        torch.empty(batch_size, seq_len, dtype=torch.float64).uniform_(1.0, 60.0, generator=generator),
        dim=1,
    )
    dt_sec = torch.empty(batch_size, seq_len, dtype=torch.float32).uniform_(0.5, 120.0, generator=generator)
    x_num = torch.randn(batch_size, seq_len, NUM_CHANNELS, generator=generator)
    m_num = (torch.rand(batch_size, seq_len, NUM_CHANNELS, generator=generator) > 0.2).float()
    delta_num = torch.empty(batch_size, seq_len, NUM_CHANNELS).uniform_(0.0, 300.0, generator=generator)
    sqi = torch.empty(batch_size, seq_len).uniform_(0.1, 1.0, generator=generator)
    u_exo = torch.randn(batch_size, seq_len, EXO_DIM, generator=generator)
    m_exo = (torch.rand(batch_size, seq_len, EXO_MASK_DIM, generator=generator) > 0.3).float()
    m_exo[:, :, 0] = 1.0
    x_wave = torch.randn(batch_size, seq_len, WAVE_CHANNELS, WAVE_SAMPLES, generator=generator)
    m_wave = (torch.rand(batch_size, seq_len, generator=generator) < m_wave_prob).float()
    valid_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    return TokenBatch(
        t_sec=t_sec,
        dt_sec=dt_sec,
        x_num=x_num,
        m_num=m_num,
        delta_num=delta_num,
        sqi=sqi,
        u_exo=u_exo,
        m_exo=m_exo,
        x_wave=x_wave,
        m_wave=m_wave,
        valid_mask=valid_mask,
    )


def _slice_step_batch(batch: TokenBatch, step_idx: int) -> TokenBatch:
    """Извлекает один временной шаг (B, ...) из батчированного TokenBatch."""
    return TokenBatch(
        t_sec=batch.t_sec[:, step_idx],
        dt_sec=batch.dt_sec[:, step_idx],
        x_num=batch.x_num[:, step_idx],
        m_num=batch.m_num[:, step_idx],
        delta_num=batch.delta_num[:, step_idx],
        sqi=batch.sqi[:, step_idx],
        u_exo=batch.u_exo[:, step_idx],
        m_exo=batch.m_exo[:, step_idx],
        x_wave=batch.x_wave[:, step_idx],
        m_wave=batch.m_wave[:, step_idx],
        valid_mask=batch.valid_mask[:, step_idx],
    )


def _count_params(module: torch.nn.Module) -> int:
    """Подсчитывает общее число параметров PyTorch-модуля."""
    return sum(param.numel() for param in module.parameters())


def test_scan_equals_step_irregular_dt_and_missing_obs() -> None:
    """Проверяет эквивалентность parallel scan и O(1) step на L=129 с пропусками."""
    torch.manual_seed(42)
    cfg = ModelConfig.tiny()
    block = BioSSMBlock(cfg)
    block.eval()

    batch_size = 2
    seq_len = 129
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(batch_size, seq_len, cfg.d_model, generator=gen)
    # Лог-равномерный разброс dt в [0.001, 7200.0] с.
    log_dt = torch.empty(batch_size, seq_len).uniform_(math.log(0.001), math.log(7200.0), generator=gen)
    dt_sec = torch.exp(log_dt)
    obs_choices = torch.tensor([0.0, 0.5, 1.0], dtype=torch.float32)
    obs_idx = torch.randint(0, 3, (batch_size, seq_len), generator=gen)
    m_obs = obs_choices[obs_idx]
    u_exo = torch.randn(batch_size, seq_len, EXO_DIM, generator=gen)
    h0 = torch.randn(batch_size, cfg.d_model * cfg.ssm_expand, cfg.n_modes, 2, generator=gen) * 0.25

    with torch.no_grad():
        y_seq, h_seq, alpha_min_seq = block.forward_sequence(x, dt_sec, m_obs, u_exo, h0=h0)

        h_curr = h0.clone()
        y_steps: list[torch.Tensor] = []
        h_steps: list[torch.Tensor] = []
        alpha_steps: list[torch.Tensor] = []
        for idx in range(seq_len):
            y_t, h_curr, alpha_t = block.step(
                x[:, idx],
                dt_sec[:, idx],
                m_obs[:, idx],
                u_exo[:, idx],
                h_curr,
            )
            y_ro = block.readout_only(x[:, idx], h_curr)
            assert torch.allclose(y_ro, y_t, atol=1e-6, rtol=1e-6)
            y_steps.append(y_t)
            h_steps.append(h_curr)
            alpha_steps.append(alpha_t)

        y_loop = torch.stack(y_steps, dim=1)
        h_loop = torch.stack(h_steps, dim=1)
        alpha_loop = torch.stack(alpha_steps, dim=1)

    max_y_diff = (y_seq - y_loop).abs().max().item()
    max_h_diff = (h_seq - h_loop).abs().max().item()
    max_a_diff = (alpha_min_seq - alpha_loop).abs().max().item()
    assert y_seq.shape == (batch_size, seq_len, cfg.d_model)
    assert max_y_diff < 1e-5, f"Расхождение по y превысило 1e-5: {max_y_diff}"
    assert max_h_diff < 1e-5, f"Расхождение по h превысило 1e-5: {max_h_diff}"
    assert max_a_diff < 1e-6, f"Расхождение по alpha_min превысило 1e-6: {max_a_diff}"


def test_zoh_taylor_continuity_and_gradients() -> None:
    """Проверяет гладкость перехода к ряду Тейлора около порога 1e-4 и конечность градиентов."""
    angles = torch.tensor([0.0, 0.4, 1.1, math.pi / 2.0, -0.7], dtype=torch.float32)
    dt_vals = torch.tensor([1.0, 1.0, 2.5, 0.5, 1.0], dtype=torch.float32)
    # Пары (alpha, omega) строго по обе стороны порога dt * sqrt(alpha^2 + omega^2) = 1e-4.
    radii_left = 0.99e-4 / dt_vals
    radii_right = 1.01e-4 / dt_vals

    alpha_l = (radii_left * torch.cos(angles).abs()).requires_grad_(True)
    omega_l = (radii_left * torch.sin(angles)).requires_grad_(True)
    alpha_r = (radii_right * torch.cos(angles).abs()).requires_grad_(True)
    omega_r = (radii_right * torch.sin(angles)).requires_grad_(True)

    # Единичный базисный вход [1, 0] извлекает первый столбец (q_r, q_i) матрицы B_bar.
    b_unit = torch.tensor([1.0, 0.0], dtype=torch.float32).expand(angles.shape[0], 2)
    g_zero = torch.zeros_like(b_unit)

    a_l, b_l, q_l = zoh_discretize_2x2(alpha_l, omega_l, dt_vals, b_unit, g_zero)
    a_r, b_r, q_r = zoh_discretize_2x2(alpha_r, omega_r, dt_vals, b_unit, g_zero)

    # Сверяем обе ветки с аналитическим эталоном float64 (исключая наклон самой функции).
    def _exact_q_f64(alpha: torch.Tensor, omega: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        lam = torch.complex(-alpha.detach().double(), omega.detach().double())
        q = (torch.exp(lam * dt.double()) - 1.0) / lam
        return torch.stack((q.real.float(), q.imag.float()), dim=-1)

    err_l = (q_l.detach() - _exact_q_f64(alpha_l, omega_l, dt_vals)).abs().max().item()
    err_r = (q_r.detach() - _exact_q_f64(alpha_r, omega_r, dt_vals)).abs().max().item()
    assert err_l < 1e-7, f"Ошибка Taylor-ветки превысила 1e-7: {err_l}"
    assert err_r < 3e-7, f"Ошибка exact-ветки превысила 3e-7: {err_r}"

    # При dt = 0.01 наклон функции < 1e-8, поэтому прямой скачок |q_r - q_l| < 1e-7.
    dt_small = torch.full_like(angles, 0.01)
    _, _, q_sl = zoh_discretize_2x2(
        (0.99e-4 / dt_small) * torch.cos(angles).abs(),
        (0.99e-4 / dt_small) * torch.sin(angles),
        dt_small,
        b_unit,
        g_zero,
    )
    _, _, q_sr = zoh_discretize_2x2(
        (1.01e-4 / dt_small) * torch.cos(angles).abs(),
        (1.01e-4 / dt_small) * torch.sin(angles),
        dt_small,
        b_unit,
        g_zero,
    )
    jump_q = (q_sr - q_sl).abs().max().item()
    assert jump_q < 1e-7, f"Скачок B_bar на пороге Тейлора превысил 1e-7: {jump_q}"
    assert (a_r - a_l).abs().max().item() < 1e-5
    assert (b_r - b_l).abs().max().item() < 1e-5

    loss = (a_l.sum() + b_l.sum() + q_l.sum()) + (a_r.sum() + b_r.sum() + q_r.sum())
    loss.backward()
    for grad in (alpha_l.grad, omega_l.grad, alpha_r.grad, omega_r.grad):
        assert grad is not None
        assert torch.isfinite(grad).all()

    # Проверка крайнего нуля: alpha = omega = 0 => A_bar = I, B_bar = dt * I.
    a0, b0, q0 = zoh_discretize_2x2(
        torch.zeros(1),
        torch.zeros(1),
        torch.tensor([3.5]),
        torch.tensor([[1.0, 2.0]]),
        torch.zeros(1, 2),
    )
    assert torch.allclose(a0, torch.tensor([1.0]))
    assert torch.allclose(b0, torch.tensor([0.0]))
    assert torch.allclose(q0, torch.tensor([[3.5, 7.0]]))


def test_nan_in_masked_channels_and_48h_gap_decay() -> None:
    """Review Focus #1: NaN при m=0 не протекает, а при dt=172800 и m_obs=0 норма строго убывает."""
    torch.manual_seed(11)
    cfg = ModelConfig.tiny()
    frontend = DualPathFrontEnd(cfg)
    ssm = BioSSMBlock(cfg)

    gen = torch.Generator().manual_seed(19)
    batch = _make_batch(batch_size=2, seq_len=8, generator=gen, m_wave_prob=0.5)
    # Инъекция NaN и Inf в замаскированные каналы x_num и x_wave.
    m_num = batch.m_num.clone()
    x_num = batch.x_num.clone()
    m_num[:, :, 2] = 0.0
    x_num[:, :, 2] = float("nan")
    m_wave = batch.m_wave.clone()
    x_wave = batch.x_wave.clone()
    m_wave[:, 0] = 0.0
    x_wave[:, 0] = float("inf")
    u_exo = batch.u_exo.clone()
    m_exo = batch.m_exo.clone()
    m_exo[:, :, 1] = 0.0
    u_exo[:, :, 8] = float("nan")
    dirty_batch = TokenBatch(
        t_sec=batch.t_sec,
        dt_sec=batch.dt_sec,
        x_num=x_num,
        m_num=m_num,
        delta_num=batch.delta_num,
        sqi=batch.sqi,
        u_exo=u_exo,
        m_exo=m_exo,
        x_wave=x_wave,
        m_wave=m_wave,
        valid_mask=batch.valid_mask,
    )

    x_enc = frontend(dirty_batch, modality_dropout_p=0.5)
    assert torch.isfinite(x_enc).all()

    # Создаём 48-часовой разрыв на шаге 4 с нулевой наблюдаемостью и нулевым u_exo.
    dt_sec = torch.full((2, 8), 30.0, dtype=torch.float32)
    dt_sec[:, 4] = 172800.0
    m_obs = torch.ones((2, 8), dtype=torch.float32)
    m_obs[:, 4] = 0.0
    u_exo_ssm = torch.zeros((2, 8, EXO_DIM), dtype=torch.float32)

    y_seq, h_seq, alpha_min = ssm.forward_sequence(x_enc, dt_sec, m_obs, u_exo_ssm)
    assert torch.isfinite(y_seq).all()
    assert torch.isfinite(h_seq).all()
    assert torch.isfinite(alpha_min).all()

    norm_prev = torch.linalg.vector_norm(h_seq[:, 3].reshape(2, -1), dim=-1)
    norm_gap = torch.linalg.vector_norm(h_seq[:, 4].reshape(2, -1), dim=-1)
    assert torch.all(norm_gap > 0.0), f"Норма состояния выродилась в 0: {norm_gap}"
    assert torch.all(norm_gap < norm_prev), f"Норма не убыла: prev={norm_prev}, gap={norm_gap}"

    # Проверяем конечность градиентов сквозного обратного прохода через NaN-маску и разрыв.
    loss = y_seq.pow(2).mean()
    loss.backward()
    for module in (frontend, ssm):
        for name, param in module.named_parameters():
            if param.grad is not None:
                assert torch.isfinite(param.grad).all(), f"Неконечный градиент в {name}"


def test_zoh_and_scan_force_fp32_under_autocast_fp16() -> None:
    """Проверяет принудительное вычисление ZOH и скана в FP32 внутри autocast(float16)."""
    torch.manual_seed(3)
    alpha = torch.full((2, 16, 4), 1e-3, dtype=torch.float32)
    omega = torch.linspace(0.0, 0.05, 4, dtype=torch.float32).view(1, 1, 4).expand(2, 16, 4)
    dt_sec = torch.full((2, 16, 1), 120.0, dtype=torch.float32)
    b_vec = torch.randn(2, 16, 4, 2, dtype=torch.float32)
    g_u = torch.randn(2, 16, 4, 2, dtype=torch.float32) * 0.1

    a_ref, b_ref, rhs_ref = zoh_discretize_2x2(alpha, omega, dt_sec, b_vec, g_u)
    h_ref = parallel_scan_2x2(a_ref, b_ref, rhs_ref)

    with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        a_fp, b_fp, rhs_fp = zoh_discretize_2x2(alpha, omega, dt_sec, b_vec, g_u)
        h_fp = parallel_scan_2x2(a_fp, b_fp, rhs_fp)

        a_half, b_half, rhs_half = zoh_discretize_2x2(
            alpha.half(),
            omega.half(),
            dt_sec.half(),
            b_vec.half(),
            g_u.half(),
        )
        h_half = parallel_scan_2x2(a_half, b_half, rhs_half)

        cfg = ModelConfig.tiny()
        ssm = BioSSMBlock(cfg)
        x = torch.randn(2, 16, cfg.d_model)
        u_exo = torch.randn(2, 16, EXO_DIM)
        y_ssm, h_ssm, alpha_min = ssm.forward_sequence(
            x,
            torch.full((2, 16), 30.0),
            torch.ones(2, 16),
            u_exo,
        )

    assert a_fp.dtype == torch.float32 and h_fp.dtype == torch.float32
    assert torch.allclose(h_fp, h_ref, atol=1e-6, rtol=1e-6)
    assert a_half.dtype == torch.float32
    assert b_half.dtype == torch.float32
    assert rhs_half.dtype == torch.float32
    assert h_half.dtype == torch.float32
    assert torch.isfinite(h_half).all()
    assert h_ssm.dtype == torch.float32
    assert alpha_min.dtype == torch.float32
    assert torch.isfinite(y_ssm).all()
    assert torch.isfinite(h_ssm).all()


def test_frontend_forward_matches_encode_step_and_modality_dropout() -> None:
    """Проверяет поточечную эквивариантность forward и encode_step и работу dropout."""
    torch.manual_seed(23)
    cfg = ModelConfig.tiny()
    frontend = DualPathFrontEnd(cfg)
    frontend.eval()
    gen = torch.Generator().manual_seed(29)
    batch = _make_batch(batch_size=3, seq_len=5, generator=gen, m_wave_prob=0.6)

    with torch.no_grad():
        seq_out = frontend(batch, modality_dropout_p=0.0)
        for step_idx in range(5):
            step_out = frontend.encode_step(_slice_step_batch(batch, step_idx))
            assert step_out.shape == (3, cfg.d_model)
            assert torch.allclose(seq_out[:, step_idx], step_out, atol=1e-6, rtol=1e-6)

        # Полный modality dropout в train-режиме должен совпасть с m_wave = 0.
        no_wave_batch = TokenBatch(
            t_sec=batch.t_sec,
            dt_sec=batch.dt_sec,
            x_num=batch.x_num,
            m_num=batch.m_num,
            delta_num=batch.delta_num,
            sqi=batch.sqi,
            u_exo=batch.u_exo,
            m_exo=batch.m_exo,
            x_wave=batch.x_wave,
            m_wave=torch.zeros_like(batch.m_wave),
            valid_mask=batch.valid_mask,
        )
        ref_no_wave = frontend(no_wave_batch, modality_dropout_p=0.0)
        frontend.train()
        dropped = frontend(batch, modality_dropout_p=1.0)
        assert torch.allclose(dropped, ref_no_wave, atol=1e-6, rtol=1e-6)


def test_base_12m_parameter_budget_and_log_uniform_tau_init() -> None:
    """Проверяет лог-равномерную инициализацию tau и бюджет параметров base_12m."""
    cfg = ModelConfig.base_12m()
    frontend = DualPathFrontEnd(cfg)
    ssm = BioSSMBlock(cfg)

    alpha_init = torch.nn.functional.softplus(ssm.b_alpha.detach()) + ssm.ALPHA_MIN
    tau_init = 1.0 / alpha_init
    assert math.isclose(tau_init[0].item(), 30.0, rel_tol=1e-4)
    assert math.isclose(tau_init[-1].item(), 259200.0, rel_tol=1e-4)
    assert torch.all(tau_init[1:] > tau_init[:-1])

    fe_params = _count_params(frontend)
    ssm_params = _count_params(ssm)
    assert 500_000 <= fe_params <= 800_000, f"Неожиданный бюджет FrontEnd: {fe_params}"
    assert 1_100_000 <= ssm_params <= 1_350_000, f"Неожиданный бюджет 1xBioSSM: {ssm_params}"
