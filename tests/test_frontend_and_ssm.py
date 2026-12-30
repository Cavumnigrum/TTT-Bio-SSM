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
    """Проверяет гладкость перехода к ряду Тейлора 4-го порядка около порога 1e-2."""
    angles = torch.tensor([0.0, 0.4, math.pi / 4.0, 1.1, math.pi / 2.0, -0.7], dtype=torch.float32)
    dt_vals = torch.tensor([1.0, 1.0, 30.0, 2.5, 0.5, 30.0], dtype=torch.float32)
    # Пары (alpha, omega) строго по обе стороны порога dt * sqrt(alpha^2 + omega^2) = 1e-2.
    radii_left = 0.99e-2 / dt_vals
    radii_right = 1.01e-2 / dt_vals

    alpha_l = (radii_left * torch.cos(angles).abs()).requires_grad_(True)
    omega_l = (radii_left * torch.sin(angles)).requires_grad_(True)
    alpha_r = (radii_right * torch.cos(angles).abs()).requires_grad_(True)
    omega_r = (radii_right * torch.sin(angles)).requires_grad_(True)

    # Единичный базисный вход [1, 0] извлекает первый столбец (q_r, q_i) матрицы B_bar.
    b_unit = torch.tensor([1.0, 0.0], dtype=torch.float32).expand(angles.shape[0], 2)
    g_zero = torch.zeros_like(b_unit)

    a_l, b_l, q_l = zoh_discretize_2x2(alpha_l, omega_l, dt_vals, b_unit, g_zero)
    a_r, b_r, q_r = zoh_discretize_2x2(alpha_r, omega_r, dt_vals, b_unit, g_zero)

    def _exact_q_f64(alpha: torch.Tensor, omega: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        lam = torch.complex(-alpha.detach().double(), omega.detach().double())
        q = (torch.exp(lam * dt.double()) - 1.0) / lam
        return torch.stack((q.real.float(), q.imag.float()), dim=-1)

    err_l = (q_l.detach() - _exact_q_f64(alpha_l, omega_l, dt_vals)).abs().max().item()
    err_r = (q_r.detach() - _exact_q_f64(alpha_r, omega_r, dt_vals)).abs().max().item()
    assert err_l < 1e-7, f"Ошибка Taylor-ветки превысила 1e-7: {err_l}"
    assert err_r < 1e-7, f"Ошибка exact-ветки превысила 1e-7: {err_r}"

    # Прямой скачок обеих ветвей в самой точке границы dt * r = 1e-2 (alpha ≈ omega, dt=2.5 и 30.0).
    dt_edge = torch.tensor([1.0, 2.5, 30.0], dtype=torch.float32)
    r_b_left = math.nextafter(1e-2, 0.0) / dt_edge
    r_b_right = 1e-2 / dt_edge
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    b_edge = torch.tensor([1.0, 0.0], dtype=torch.float32).expand(3, 2)
    g_edge = torch.zeros_like(b_edge)
    _, _, q_el = zoh_discretize_2x2(r_b_left * inv_sqrt2, r_b_left * inv_sqrt2, dt_edge, b_edge, g_edge)
    _, _, q_er = zoh_discretize_2x2(r_b_right * inv_sqrt2, r_b_right * inv_sqrt2, dt_edge, b_edge, g_edge)
    jump_q = (q_er - q_el).abs().max().item()
    assert jump_q < 1e-7, f"Скачок B_bar на пороге Тейлора 1e-2 превысил 1e-7: {jump_q}"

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


def test_parallel_scan_backward_matches_loop_and_gradcheck() -> None:
    """Сверяет O(L)-autograd parallel_scan_2x2 с рекуррентным циклом и gradcheck в FP64."""
    torch.manual_seed(101)
    # 1. FP32 проверка на длине нестепени двойки (L=17) и случайной проекции потерь.
    batch_size, seq_len, channels = 2, 17, 5
    a_base = torch.empty(batch_size, seq_len, channels).uniform_(0.3, 0.9)
    b_base = torch.empty(batch_size, seq_len, channels).uniform_(-0.3, 0.3)
    rhs_base = torch.randn(batch_size, seq_len, channels, 2)
    h0_base = torch.randn(batch_size, channels, 2)
    grad_target = torch.randn(batch_size, seq_len, channels, 2)

    a_scan = a_base.clone().requires_grad_(True)
    b_scan = b_base.clone().requires_grad_(True)
    rhs_scan = rhs_base.clone().requires_grad_(True)
    h0_scan = h0_base.clone().requires_grad_(True)
    h_scan = parallel_scan_2x2(a_scan, b_scan, rhs_scan, h0=h0_scan)
    (h_scan * grad_target).sum().backward()

    a_ref = a_base.clone().requires_grad_(True)
    b_ref = b_base.clone().requires_grad_(True)
    rhs_ref = rhs_base.clone().requires_grad_(True)
    h0_ref = h0_base.clone().requires_grad_(True)
    h_curr = h0_ref
    states: list[torch.Tensor] = []
    for idx in range(seq_len):
        h_re = a_ref[:, idx] * h_curr[..., 0] - b_ref[:, idx] * h_curr[..., 1] + rhs_ref[:, idx, ..., 0]
        h_im = a_ref[:, idx] * h_curr[..., 1] + b_ref[:, idx] * h_curr[..., 0] + rhs_ref[:, idx, ..., 1]
        h_curr = torch.stack((h_re, h_im), dim=-1)
        states.append(h_curr)
    h_loop = torch.stack(states, dim=1)
    (h_loop * grad_target).sum().backward()

    assert torch.allclose(h_scan, h_loop, atol=1e-5, rtol=1e-5)
    for name, g_scan, g_ref in (
        ("grad_a", a_scan.grad, a_ref.grad),
        ("grad_b", b_scan.grad, b_ref.grad),
        ("grad_rhs", rhs_scan.grad, rhs_ref.grad),
        ("grad_h0", h0_scan.grad, h0_ref.grad),
    ):
        assert g_scan is not None and g_ref is not None
        diff = (g_scan - g_ref).abs().max().item()
        assert diff < 1e-5, f"Расхождение {name} в FP32 превысило 1e-5: {diff}"

    # 2. Строгий gradcheck в FP64 на малой форме (включая ветку h0=None и L=1).
    a64 = torch.empty(2, 5, 2, dtype=torch.float64).uniform_(0.4, 0.85).requires_grad_(True)
    b64 = torch.empty(2, 5, 2, dtype=torch.float64).uniform_(-0.25, 0.25).requires_grad_(True)
    rhs64 = torch.randn(2, 5, 2, 2, dtype=torch.float64, requires_grad=True)
    h0_64 = torch.randn(2, 2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda aa, bb, rr, hh: parallel_scan_2x2(aa, bb, rr, h0=hh),
        (a64, b64, rhs64, h0_64),
        eps=1e-6,
        atol=1e-9,
        rtol=1e-7,
    )
    assert torch.autograd.gradcheck(
        lambda aa, bb, rr: parallel_scan_2x2(aa, bb, rr, h0=None),
        (a64[:, :1], b64[:, :1], rhs64[:, :1]),
        eps=1e-6,
        atol=1e-9,
        rtol=1e-7,
    )


def test_omega_decoupled_from_dynamic_alpha_and_return_h_last() -> None:
    """Проверяет, что частота omega не схлопывается при изменении b_alpha (alpha -> 0+)."""
    torch.manual_seed(5)
    cfg = ModelConfig.tiny()
    block = BioSSMBlock(cfg).eval()
    x = torch.randn(2, 6, cfg.d_model)
    m_obs = torch.ones(2, 6)
    u_exo = torch.randn(2, 6, EXO_DIM)

    with torch.no_grad():
        u_act, _gate, ch_s, mode_raw = block._project_inputs(x)
        alpha_1, omega_1, _, _, _, _ = block._build_ssm_params(u_act, ch_s, mode_raw, m_obs, u_exo)
        # Имитируем приближение к бифуркации Хопфа: резко уменьшаем b_alpha.
        block.b_alpha.fill_(-30.0)
        alpha_2, omega_2, _, _, _, _ = block._build_ssm_params(u_act, ch_s, mode_raw, m_obs, u_exo)

        assert torch.all(alpha_2 < alpha_1)
        assert torch.allclose(omega_1, omega_2, atol=1e-12, rtol=0.0)

        # Проверяем return_h_seq=False в forward_sequence.
        dt_sec = torch.full((2, 6), 30.0)
        _y_full, h_full, _a_full = block.forward_sequence(x, dt_sec, m_obs, u_exo, return_h_seq=True)
        _y_last, h_last, _a_last = block.forward_sequence(x, dt_sec, m_obs, u_exo, return_h_seq=False)
        assert h_last.shape == (2, cfg.d_model * cfg.ssm_expand, cfg.n_modes, 2)
        assert torch.allclose(h_last, h_full[:, -1], atol=0.0, rtol=0.0)


def test_readout_only_force_fp32_preserves_eps_perturbation_on_fp16_model() -> None:
    """Проверяет, что readout_only(..., force_fp32=True) сохраняет отклик на eps=1e-3 в FP16."""
    torch.manual_seed(17)
    cfg = ModelConfig.tiny()
    block_fp32 = BioSSMBlock(cfg).eval()
    block_fp16 = BioSSMBlock(cfg).eval()
    block_fp16.load_state_dict(block_fp32.state_dict())
    block_fp16.half()

    x_t = torch.randn(2, cfg.d_model)
    h_curr = torch.randn(2, cfg.d_model * cfg.ssm_expand, cfg.n_modes, 2)
    direction = torch.randn_like(h_curr)
    direction = direction / torch.linalg.vector_norm(direction.reshape(2, -1), dim=-1).view(2, 1, 1, 1)
    h_pert = h_curr + 1e-3 * direction

    with torch.no_grad():
        ref_base = block_fp32.readout_only(x_t, h_curr, force_fp32=True)
        ref_pert = block_fp32.readout_only(x_t, h_pert, force_fp32=True)
        ref_delta = ref_pert - ref_base

        with torch.amp.autocast(device_type="cpu", dtype=torch.float16):
            y_base = block_fp16.readout_only(x_t.half(), h_curr, force_fp32=True)
            y_pert = block_fp16.readout_only(x_t.half(), h_pert, force_fp32=True)

    assert y_base.dtype == torch.float32
    assert y_pert.dtype == torch.float32
    actual_delta = y_pert - y_base
    assert torch.linalg.vector_norm(actual_delta) > 0.0
    assert torch.allclose(actual_delta, ref_delta, atol=2e-5, rtol=5e-2)


def test_checkpointed_chunked_ssm_and_frontend_exact_grads_and_low_memory() -> None:
    """Проверяет экономию >= 6x буферов autograd и точность forward/grad при L=300."""
    from medaittt.model.backbone import MedAITTTModel

    cfg = ModelConfig.tiny()
    gen = torch.Generator().manual_seed(77)
    batch = _make_batch(batch_size=2, seq_len=300, generator=gen, m_wave_prob=0.7)

    def _run_with_mem(checkpointing: bool) -> tuple[int, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        torch.manual_seed(123)
        model = MedAITTTModel(cfg)
        model.train()
        model.set_activation_checkpointing(checkpointing)
        seen_storages: dict[int, int] = {}

        def _pack(tensor: torch.Tensor) -> torch.Tensor:
            if tensor.requires_grad or tensor.grad_fn is not None:
                storage = tensor.untyped_storage()
                seen_storages[storage.data_ptr()] = max(
                    seen_storages.get(storage.data_ptr(), 0),
                    int(storage.nbytes()),
                )
            return tensor

        def _unpack(tensor: torch.Tensor) -> torch.Tensor:
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            out = model.forward_sequence(batch, modality_dropout_p=0.0)
            loss = out.h_top.square().mean() + out.x_enc.square().mean()
        loss.backward()

        saved_bytes = sum(seen_storages.values())
        outputs = {
            "x_enc": out.x_enc.detach().clone(),
            "h_top": out.h_top.detach().clone(),
            "min_alphas": out.min_alphas.detach().clone(),
        }
        grads = {
            name: (torch.zeros_like(param) if param.grad is None else param.grad.detach().clone())
            for name, param in model.named_parameters()
        }
        return saved_bytes, outputs, grads

    bytes_raw, out_raw, grads_raw = _run_with_mem(checkpointing=False)
    bytes_opt, out_opt, grads_opt = _run_with_mem(checkpointing=True)

    assert bytes_opt * 6 < bytes_raw, (
        f"Ожидалось сокращение буферов >= 6x: raw={bytes_raw}, opt={bytes_opt}, "
        f"ratio={bytes_raw / max(bytes_opt, 1):.2f}x"
    )
    for key in ("x_enc", "h_top", "min_alphas"):
        assert torch.allclose(out_opt[key], out_raw[key], atol=1e-6, rtol=1e-5), f"Расхождение {key}"
    for name in grads_raw:
        assert torch.allclose(grads_opt[name], grads_raw[name], atol=1e-5, rtol=1e-5), (
            f"Расхождение градиента {name}: max_diff={(grads_opt[name] - grads_raw[name]).abs().max().item()}"
        )


def test_extreme_physical_exo_and_num_stay_finite_under_fp16_autocast() -> None:
    """Проверяет устойчивость FP16-прохода и равенство scan==step при u_exo=75000 и x_num=80000."""
    from medaittt.model.backbone import MedAITTTModel
    from medaittt.train.losses import vicreg_loss
    from medaittt.train.stages import _compute_aux_ttt_loss, _compute_multih_jepa_loss

    torch.manual_seed(31)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg).train()
    gen = torch.Generator().manual_seed(37)
    batch = _make_batch(batch_size=2, seq_len=32, generator=gen, m_wave_prob=0.5)
    x_num = batch.x_num.clone()
    x_num[:, :, 0] = 80000.0
    u_exo = batch.u_exo.clone()
    u_exo[:, :, 8] = 75000.0
    m_num = batch.m_num.clone()
    m_num[:, :, 0] = 1.0
    m_exo = batch.m_exo.clone()
    m_exo[:, :, 1] = 1.0
    extreme = TokenBatch(
        t_sec=batch.t_sec,
        dt_sec=batch.dt_sec,
        x_num=x_num,
        m_num=m_num,
        delta_num=batch.delta_num,
        sqi=batch.sqi,
        u_exo=u_exo,
        m_exo=m_exo,
        x_wave=batch.x_wave,
        m_wave=batch.m_wave,
        valid_mask=batch.valid_mask,
    )

    with torch.amp.autocast(device_type="cpu", dtype=torch.float16, enabled=True):
        fs = model.init_fast_states()
        out = model.forward_sequence(extreme, fast_states=fs, modality_dropout_p=0.0)
        jepa_loss = _compute_multih_jepa_loss(model, extreme, out)
        vic_loss = vicreg_loss(out.x_enc, extreme.valid_mask) + vicreg_loss(out.h_top, extreme.valid_mask)
        aux_loss = _compute_aux_ttt_loss(model, extreme, out, fs)
        total_loss = jepa_loss + vic_loss + 0.5 * aux_loss

        # Имитируем CUDA FP16 half-активации на входах jepa_head и compute_key_and_target.
        z_m, z_lv = model.jepa_head(
            out.h_top[:, :-1].half(),
            extreme.u_exo[:, 1:].half(),
            extreme.dt_sec[:, 1:],
            horizon_idx=0,
        )
        key_half, tgt_half = model.ettt_layers[0].compute_key_and_target(
            out.ettt_aux_pairs[0].h_curr.half(),
            out.ettt_aux_pairs[0].h_next.half(),
            extreme.u_exo[:, 1:].half(),
            extreme.dt_sec[:, 1:],
        )

    assert torch.isfinite(out.x_enc).all()
    assert torch.isfinite(out.h_top).all()
    assert torch.isfinite(z_m).all() and torch.isfinite(z_lv).all()
    assert torch.isfinite(key_half).all() and torch.isfinite(tgt_half).all()
    for name, val in (("jepa", jepa_loss), ("vic", vic_loss), ("aux", aux_loss), ("total", total_loss)):
        assert torch.isfinite(val), f"Неконечный {name}: {val}"
        assert float(val.item()) < 50.0, f"Взрыв масштаба {name}: {val.item()}"

    total_loss.backward()
    for name, param in model.named_parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"Неконечный градиент {name}"

    # Проверка эквивалентности forward_sequence == step на экстремальном u_exo=75000.
    model.eval()
    with torch.no_grad():
        fs_eval = model.init_fast_states()
        out_seq = model.forward_sequence(extreme, fast_states=fs_eval, modality_dropout_p=0.0)
        carry = model.init_carry(batch_size=2, device=extreme.x_num.device)
        h_steps: list[torch.Tensor] = []
        for idx in range(32):
            step_out, carry = model.step(_slice_step_batch(extreme, idx), carry, fs_eval)
            h_steps.append(step_out.h_top)
        h_loop = torch.stack(h_steps, dim=1)
        assert torch.allclose(out_seq.h_top, h_loop, atol=1e-5, rtol=1e-5)
