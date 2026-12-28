"""Тесты ElasticGatedTTTBlock, Gradient-SVD Residual Init, аналитического LoRA backward и вентиля g_gate."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from medaittt.config import ModelConfig
from medaittt.model.ettt import (
    ElasticGatedTTTBlock,
    LoRAFastState,
    analytic_ttt_grad,
    apply_preconditioned_lora_step,
    compute_plasticity_gate,
    differentiable_inner_adapt,
)
from medaittt.shards.schema import EXO_DIM


def _make_lora_state(
    d_model: int,
    hidden_dim: int,
    r_max: int,
    active_rank: int,
    gen: torch.Generator,
    init_scale: float = 0.02,
    delta_scale: float = 0.03,
) -> LoRAFastState:
    """Создаёт синтетический FP32 LoRAFastState с ненулевым init и активным смещением."""
    u1_init = torch.randn(hidden_dim, r_max, generator=gen, dtype=torch.float32) * init_scale
    v1_init = torch.randn(d_model, r_max, generator=gen, dtype=torch.float32) * init_scale
    u2_init = torch.randn(d_model, r_max, generator=gen, dtype=torch.float32) * init_scale
    v2_init = torch.randn(hidden_dim, r_max, generator=gen, dtype=torch.float32) * init_scale

    u1 = u1_init.clone()
    v1 = v1_init.clone()
    u2 = u2_init.clone()
    v2 = v2_init.clone()
    if active_rank > 0 and delta_scale > 0.0:
        u1[:, :active_rank] += (
            torch.randn(hidden_dim, active_rank, generator=gen, dtype=torch.float32) * delta_scale
        )
        v1[:, :active_rank] += (
            torch.randn(d_model, active_rank, generator=gen, dtype=torch.float32) * delta_scale
        )
        u2[:, :active_rank] += (
            torch.randn(d_model, active_rank, generator=gen, dtype=torch.float32) * delta_scale
        )
        v2[:, :active_rank] += (
            torch.randn(hidden_dim, active_rank, generator=gen, dtype=torch.float32) * delta_scale
        )

    return LoRAFastState(
        U1=u1,
        V1=v1,
        U2=u2,
        V2=v2,
        U1_init=u1_init,
        V1_init=v1_init,
        U2_init=u2_init,
        V2_init=v2_init,
        active_rank=active_rank,
    )


def _reference_inner_loss_and_grads(
    q_batch: Tensor,
    target_batch: Tensor,
    w1_tilde: Tensor,
    w2_tilde: Tensor,
    state: LoRAFastState,
    fisher_diag: LoRAFastState | None,
    ref_state: LoRAFastState | None,
    gamma_ewc: float,
    gamma_ref: float,
    ln_weight: Tensor | None = None,
    ln_bias: Tensor | None = None,
    ln_eps: float = 1e-5,
) -> tuple[float, dict[str, Tensor]]:
    """Эталонный расчёт inner_loss и градиентов через torch.autograd.grad в FP32."""
    u1 = state.U1.detach().float().clone().requires_grad_(True)
    v1 = state.V1.detach().float().clone().requires_grad_(True)
    u2 = state.U2.detach().float().clone().requires_grad_(True)
    v2 = state.V2.detach().float().clone().requires_grad_(True)

    q_f = q_batch.detach().float()
    t_f = target_batch.detach().float()
    w1_eff = w1_tilde.detach().float() + u1 @ v1.t()
    w2_eff = w2_tilde.detach().float() + u2 @ v2.t()
    h1 = F.gelu(F.linear(q_f, w1_eff), approximate="none")
    p2 = F.linear(h1, w2_eff)
    ln_w = None if ln_weight is None else ln_weight.detach().float()
    ln_b = None if ln_bias is None else ln_bias.detach().float()
    f_out = q_f + F.layer_norm(p2, (q_f.shape[-1],), weight=ln_w, bias=ln_b, eps=ln_eps)

    batch_size = q_f.shape[0]
    loss = 0.5 * (f_out - t_f).square().sum() / float(batch_size)

    params = (u1, v1, u2, v2)
    inits = (state.U1_init, state.V1_init, state.U2_init, state.V2_init)
    if fisher_diag is not None and gamma_ewc != 0.0:
        fishers = (fisher_diag.U1, fisher_diag.V1, fisher_diag.U2, fisher_diag.V2)
        for param, init_val, f_val in zip(params, inits, fishers):
            loss = loss + 0.5 * gamma_ewc * (
                f_val.detach().float() * (param - init_val.detach().float()).square()
            ).sum()
    if ref_state is not None and gamma_ref != 0.0:
        refs = (ref_state.U1, ref_state.V1, ref_state.U2, ref_state.V2)
        for param, ref_val in zip(params, refs):
            loss = loss + 0.5 * gamma_ref * (param - ref_val.detach().float()).square().sum()

    gu1, gv1, gu2, gv2 = torch.autograd.grad(loss, params)
    r = state.active_rank
    grads: dict[str, Tensor] = {}
    for name, grad in (("U1", gu1), ("V1", gv1), ("U2", gu2), ("V2", gv2)):
        masked = torch.zeros_like(grad)
        if r > 0:
            masked[:, :r] = grad[:, :r]
        grads[name] = masked
    return float(loss.item()), grads


def _make_positive_fisher(
    d_model: int,
    hidden_dim: int,
    r_max: int,
    gen: torch.Generator,
) -> LoRAFastState:
    """Формирует положительную диагональную матрицу Фишера в контейнере LoRAFastState."""
    u1_f = torch.rand(hidden_dim, r_max, generator=gen, dtype=torch.float32) * 1.5 + 0.05
    v1_f = torch.rand(d_model, r_max, generator=gen, dtype=torch.float32) * 1.5 + 0.05
    u2_f = torch.rand(d_model, r_max, generator=gen, dtype=torch.float32) * 1.5 + 0.05
    v2_f = torch.rand(hidden_dim, r_max, generator=gen, dtype=torch.float32) * 1.5 + 0.05
    return LoRAFastState(
        U1=u1_f,
        V1=v1_f,
        U2=u2_f,
        V2=v2_f,
        U1_init=torch.zeros_like(u1_f),
        V1_init=torch.zeros_like(v1_f),
        U2_init=torch.zeros_like(u2_f),
        V2_init=torch.zeros_like(v2_f),
        active_rank=r_max,
    )


def test_analytic_ttt_grad_matches_autograd_with_ewc_ref_and_rank_mask() -> None:
    """Проверяет точность аналитического backward LoRA (< 1e-5) и нули на столбцах 4..16."""
    gen = torch.Generator().manual_seed(123)
    batch_size = 16
    d_model = 32
    hidden_dim = 64
    r_max = 16
    active_rank = 4
    gamma_ewc = 0.3
    gamma_ref = 0.5

    q_batch = torch.randn(batch_size, d_model, generator=gen, dtype=torch.float32)
    target_batch = torch.randn(batch_size, d_model, generator=gen, dtype=torch.float32)
    w1_tilde = torch.randn(hidden_dim, d_model, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(d_model))
    w2_tilde = torch.randn(d_model, hidden_dim, generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(hidden_dim))

    state = _make_lora_state(d_model, hidden_dim, r_max, active_rank, gen, init_scale=0.05, delta_scale=0.08)
    fisher_diag = _make_positive_fisher(d_model, hidden_dim, r_max, gen)
    ref_state = _make_lora_state(d_model, hidden_dim, r_max, r_max, gen, init_scale=0.04, delta_scale=0.04)

    ref_loss, ref_grads = _reference_inner_loss_and_grads(
        q_batch,
        target_batch,
        w1_tilde,
        w2_tilde,
        state,
        fisher_diag,
        ref_state,
        gamma_ewc,
        gamma_ref,
    )

    # Расчёт выполняется строго под torch.no_grad(), подтверждая отсутствие torch.autograd.
    with torch.no_grad():
        ana_loss, ana_grads = analytic_ttt_grad(
            q_batch,
            target_batch,
            w1_tilde,
            w2_tilde,
            state,
            fisher_diag,
            ref_state,
            gamma_ewc,
            gamma_ref,
        )

    assert abs(ana_loss - ref_loss) < 1e-5
    for name in ("U1", "V1", "U2", "V2"):
        ana_t = getattr(ana_grads, name)
        ref_t = ref_grads[name]
        assert ana_t.dtype == torch.float32
        max_err = float((ana_t - ref_t).abs().max().item())
        assert max_err < 1e-5, f"Превышена ошибка градиента по {name}: {max_err:.3e}"
        assert torch.all(ana_t[:, active_rank:r_max] == 0.0)


def test_analytic_ttt_grad_matches_autograd_with_affine_layernorm_and_autocast() -> None:
    """Проверяет точность Якобиана LayerNorm с нетривиальными gamma/beta и под autocast(fp16)."""
    gen = torch.Generator().manual_seed(321)
    batch_size = 16
    d_model = 32
    hidden_dim = 64
    r_max = 16
    active_rank = 6

    q_batch = torch.randn(batch_size, d_model, generator=gen, dtype=torch.float32)
    target_batch = torch.randn(batch_size, d_model, generator=gen, dtype=torch.float32)
    w1_tilde = torch.randn(hidden_dim, d_model, generator=gen, dtype=torch.float32) * 0.15
    w2_tilde = torch.randn(d_model, hidden_dim, generator=gen, dtype=torch.float32) * 0.15
    ln_weight = 0.5 + torch.rand(d_model, generator=gen, dtype=torch.float32) * 1.5
    ln_bias = torch.randn(d_model, generator=gen, dtype=torch.float32) * 0.3

    state = _make_lora_state(d_model, hidden_dim, r_max, active_rank, gen, init_scale=0.04, delta_scale=0.07)
    fisher_diag = _make_positive_fisher(d_model, hidden_dim, r_max, gen)
    ref_state = _make_lora_state(d_model, hidden_dim, r_max, r_max, gen, init_scale=0.02, delta_scale=0.03)

    ref_loss, ref_grads = _reference_inner_loss_and_grads(
        q_batch,
        target_batch,
        w1_tilde,
        w2_tilde,
        state,
        fisher_diag,
        ref_state,
        gamma_ewc=0.3,
        gamma_ref=0.5,
        ln_weight=ln_weight,
        ln_bias=ln_bias,
        ln_eps=1e-5,
    )

    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        ana_loss, ana_grads = analytic_ttt_grad(
            q_batch,
            target_batch,
            w1_tilde,
            w2_tilde,
            state,
            fisher_diag,
            ref_state,
            gamma_ewc=0.3,
            gamma_ref=0.5,
            ln_weight=ln_weight,
            ln_bias=ln_bias,
            ln_eps=1e-5,
        )

    assert abs(ana_loss - ref_loss) < 1e-5
    for name in ("U1", "V1", "U2", "V2"):
        ana_t = getattr(ana_grads, name)
        assert ana_t.dtype == torch.float32
        assert float((ana_t - ref_grads[name]).abs().max().item()) < 1e-5
        assert torch.all(ana_t[:, active_rank:r_max] == 0.0)


def test_analytic_ttt_grad_boundary_ranks_zero_and_full() -> None:
    """Проверяет граничные значения active_rank=0 (все нули) и active_rank=r_max."""
    gen = torch.Generator().manual_seed(99)
    cfg = ModelConfig.tiny()
    d_model = cfg.d_model
    hidden_dim = cfg.ttt_mlp_hidden
    r_max = cfg.lora_max_rank

    q_batch = torch.randn(8, d_model, generator=gen)
    target_batch = torch.randn(8, d_model, generator=gen)
    w1_tilde = torch.randn(hidden_dim, d_model, generator=gen) * 0.1
    w2_tilde = torch.randn(d_model, hidden_dim, generator=gen) * 0.1

    state_zero = _make_lora_state(d_model, hidden_dim, r_max, 0, gen, init_scale=0.05, delta_scale=0.0)
    with torch.no_grad():
        _loss_z, grads_z = analytic_ttt_grad(
            q_batch, target_batch, w1_tilde, w2_tilde, state_zero, None, None, 0.0, 0.0
        )
    for name in ("U1", "V1", "U2", "V2"):
        assert torch.all(getattr(grads_z, name) == 0.0)

    state_full = _make_lora_state(d_model, hidden_dim, r_max, r_max, gen, init_scale=0.05, delta_scale=0.05)
    ref_loss, ref_grads = _reference_inner_loss_and_grads(
        q_batch, target_batch, w1_tilde, w2_tilde, state_full, None, None, 0.0, 0.0
    )
    with torch.no_grad():
        ana_loss, ana_grads = analytic_ttt_grad(
            q_batch, target_batch, w1_tilde, w2_tilde, state_full, None, None, 0.0, 0.0
        )
    assert abs(ana_loss - ref_loss) < 1e-5
    for name in ("U1", "V1", "U2", "V2"):
        assert float((getattr(ana_grads, name) - ref_grads[name]).abs().max().item()) < 1e-5


def test_gradient_svd_residual_init_invariance_and_non_degeneracy() -> None:
    """Проверяет инвариантность forward до/после init, невырожденность grad U/V и идемпотентность."""
    torch.manual_seed(17)
    cfg = ModelConfig.tiny()
    block = ElasticGatedTTTBlock(cfg)
    block.eval()

    gen = torch.Generator().manual_seed(55)
    x = torch.randn(2, 12, cfg.d_model, generator=gen)
    q_batch = torch.randn(16, cfg.d_model, generator=gen)
    target_batch = torch.randn(16, cfg.d_model, generator=gen)

    # При нулевой инициализации градиенты по всем 4 LoRA-матрицам тождественно нулевые.
    zero_state = block.init_fast_state()
    with torch.no_grad():
        y_before = block.forward_with_state(x, zero_state)
        _loss_zero, grads_zero = analytic_ttt_grad(
            q_batch,
            target_batch,
            block.w1_tilde,
            block.w2_tilde,
            zero_state,
            None,
            None,
            0.0,
            0.0,
            ln_weight=block.ttt_norm.weight,
            ln_bias=block.ttt_norm.bias,
            ln_eps=block.ttt_norm.eps,
        )
    for name in ("U1", "V1", "U2", "V2"):
        assert float(getattr(grads_zero, name).norm().item()) == 0.0

    # Устанавливаем ненулевой SVD-базис масштаба 1e-2.
    u1_init = torch.randn(cfg.ttt_mlp_hidden, cfg.lora_max_rank, generator=gen) * 0.01
    v1_init = torch.randn(cfg.d_model, cfg.lora_max_rank, generator=gen) * 0.01
    u2_init = torch.randn(cfg.d_model, cfg.lora_max_rank, generator=gen) * 0.01
    v2_init = torch.randn(cfg.ttt_mlp_hidden, cfg.lora_max_rank, generator=gen) * 0.01

    block.install_gradient_svd_basis(u1_init, v1_init, u2_init, v2_init)
    svd_state = block.init_fast_state()
    assert svd_state.delta_norm() == 0.0

    with torch.no_grad():
        y_after = block.forward_with_state(x, svd_state)
        _loss_svd, grads_svd = analytic_ttt_grad(
            q_batch,
            target_batch,
            block.w1_tilde,
            block.w2_tilde,
            svd_state,
            None,
            None,
            0.0,
            0.0,
            ln_weight=block.ttt_norm.weight,
            ln_bias=block.ttt_norm.bias,
            ln_eps=block.ttt_norm.eps,
        )

    assert float((y_after - y_before).abs().max().item()) < 1e-5
    for name in ("U1", "V1", "U2", "V2"):
        assert float(getattr(grads_svd, name).norm().item()) > 0.0

    # Повторный вызов должен восстанавливать исходную базу W0 до вычитания нового базиса.
    block.install_gradient_svd_basis(u1_init * 2.0, v1_init * 1.5, u2_init * 1.3, v2_init * 2.1)
    with torch.no_grad():
        y_after_second = block.forward_with_state(x, block.init_fast_state())
    assert float((y_after_second - y_before).abs().max().item()) < 1e-5


def test_apply_preconditioned_lora_step_fisher_projection_and_frozen_cols() -> None:
    """Проверяет EWC-предобусловливатель, проекцию на шар Фробениуса и неизменность хвоста столбцов."""
    gen = torch.Generator().manual_seed(77)
    d_model = 16
    hidden_dim = 32
    r_max = 8
    active_rank = 3

    state = _make_lora_state(d_model, hidden_dim, r_max, active_rank, gen, init_scale=0.05, delta_scale=0.0)
    grads = _make_lora_state(d_model, hidden_dim, r_max, active_rank, gen, init_scale=0.0, delta_scale=1.0)
    fisher = _make_positive_fisher(d_model, hidden_dim, r_max, gen)

    # Без клиппинга: проверяем точную формулу M_ewc = (1 + beta_F * F0)^{-1}.
    updated = apply_preconditioned_lora_step(
        state=state,
        grads=grads,
        fisher_diag=fisher,
        lr=0.1,
        gate_g=0.5,
        beta_fisher=2.0,
        max_frob_radius=100.0,
    )
    for name in ("U1", "V1", "U2", "V2"):
        s_t = getattr(state, name)
        g_t = getattr(grads, name)
        f_t = getattr(fisher, name)
        u_t = getattr(updated, name)
        assert u_t.dtype == torch.float32
        expected_act = s_t[:, :active_rank] - 0.05 * g_t[:, :active_rank] / (1.0 + 2.0 * f_t[:, :active_rank])
        assert torch.allclose(u_t[:, :active_rank], expected_act, atol=1e-6, rtol=1e-6)
        assert torch.equal(u_t[:, active_rank:], getattr(state, f"{name}_init")[:, active_rank:])

    # Сильный шаг обязан спроецироваться на сферу радиуса max_frob_radius.
    radius = 0.25
    clipped = apply_preconditioned_lora_step(
        state=state,
        grads=grads,
        fisher_diag=fisher,
        lr=10.0,
        gate_g=1.0,
        beta_fisher=0.5,
        max_frob_radius=radius,
    )
    assert abs(clipped.delta_norm() - radius) < 1e-5
    for name in ("U1", "V1", "U2", "V2"):
        u_t = getattr(clipped, name)
        assert torch.equal(u_t[:, active_rank:], getattr(state, f"{name}_init")[:, active_rank:])

    # При gate_g = 0.0 состояние внутри шара остаётся неизменным.
    frozen = apply_preconditioned_lora_step(
        state=clipped,
        grads=grads,
        fisher_diag=fisher,
        lr=5.0,
        gate_g=0.0,
        beta_fisher=0.5,
        max_frob_radius=radius + 0.1,
    )
    for name in ("U1", "V1", "U2", "V2"):
        assert torch.equal(getattr(frozen, name), getattr(clipped, name))

    # При ненулевом смещении в неактивном хвосте (например, после понижения active_rank)
    # обновление обязано вернуть хвост в init и удержать полную delta_norm в шаре.
    dirty_state = _make_lora_state(d_model, hidden_dim, r_max, r_max, gen, init_scale=0.05, delta_scale=0.5)
    dirty_state.active_rank = active_rank
    repaired = apply_preconditioned_lora_step(
        state=dirty_state,
        grads=grads,
        fisher_diag=fisher,
        lr=1.0,
        gate_g=1.0,
        beta_fisher=0.5,
        max_frob_radius=radius,
    )
    assert repaired.delta_norm() <= radius + 1e-6
    for name in ("U1", "V1", "U2", "V2"):
        assert torch.equal(getattr(repaired, name)[:, active_rank:], getattr(dirty_state, f"{name}_init")[:, active_rank:])


def test_compute_plasticity_gate_properties_and_edge_cases() -> None:
    """Проверяет обнуление при низком SQI, монотонность по z_nll/prev_csd и устойчивость к крайним входам."""
    assert compute_plasticity_gate(mean_sqi=0.499, z_nll=0.0, prev_csd=0.0) == 0.0
    assert compute_plasticity_gate(mean_sqi=float("nan"), z_nll=0.0, prev_csd=0.0) == 0.0
    assert compute_plasticity_gate(mean_sqi=0.9, z_nll=float("nan"), prev_csd=0.0) == 0.0
    assert compute_plasticity_gate(mean_sqi=0.9, z_nll=0.0, prev_csd=float("inf")) == 0.0

    # Монотонное стремление к 0 при росте z_nll.
    z_values = [-2.0, 0.0, 1.5, 3.0, 6.0, 12.0]
    gates_z = [compute_plasticity_gate(mean_sqi=0.8, z_nll=z, prev_csd=0.0) for z in z_values]
    assert all(gates_z[i] > gates_z[i + 1] for i in range(len(gates_z) - 1))
    assert gates_z[0] > 0.99
    assert gates_z[-1] < 1e-6

    # Монотонное стремление к 0 при росте prev_csd выше theta_csd = 1.5.
    csd_values = [1.5, 2.0, 3.0, 5.0, 8.0]
    gates_csd = [compute_plasticity_gate(mean_sqi=0.8, z_nll=0.0, prev_csd=c) for c in csd_values]
    assert all(gates_csd[i] > gates_csd[i + 1] for i in range(len(gates_csd) - 1))
    assert gates_csd[-1] < 1e-8

    # Крайние конечные аргументы не вызывают OverflowError.
    assert compute_plasticity_gate(mean_sqi=1.0, z_nll=1000.0, prev_csd=0.0) == 0.0
    assert compute_plasticity_gate(mean_sqi=1.0, z_nll=-1000.0, prev_csd=-10.0) == 1.0
    assert compute_plasticity_gate(mean_sqi=1.0, z_nll=0.0, prev_csd=1000.0) == 0.0
    assert compute_plasticity_gate(mean_sqi=1.0, z_nll=0.0, prev_csd=1e200, sigma_csd=1.0) == 0.0
    assert compute_plasticity_gate(mean_sqi=1.0, z_nll=0.0, prev_csd=2.5, theta_csd=1.5, sigma_csd=1e-200) == 0.0

    with pytest.raises(ValueError, match="sigma_csd"):
        compute_plasticity_gate(mean_sqi=0.8, z_nll=0.0, prev_csd=0.0, sigma_csd=0.0)


def test_differentiable_inner_adapt_matches_analytic_and_supports_grad_of_grad() -> None:
    """Проверяет совпадение differentiable_inner_adapt с аналитическим циклом и градиенты 2-го порядка."""
    torch.manual_seed(2026)
    cfg = ModelConfig.tiny()
    block = ElasticGatedTTTBlock(cfg)
    u1_init = torch.randn(cfg.ttt_mlp_hidden, cfg.lora_max_rank) * 0.02
    v1_init = torch.randn(cfg.d_model, cfg.lora_max_rank) * 0.02
    u2_init = torch.randn(cfg.d_model, cfg.lora_max_rank) * 0.02
    v2_init = torch.randn(cfg.ttt_mlp_hidden, cfg.lora_max_rank) * 0.02
    block.install_gradient_svd_basis(u1_init, v1_init, u2_init, v2_init)

    gen = torch.Generator().manual_seed(88)
    h_curr = torch.randn(16, cfg.d_model, generator=gen)
    h_next = torch.randn(16, cfg.d_model, generator=gen)
    u_exo_next = torch.randn(16, EXO_DIM, generator=gen)
    dt_next = torch.exp(torch.empty(16).uniform_(math.log(10.0), math.log(3600.0), generator=gen))
    h_eval = torch.randn(2, 4, cfg.d_model, generator=gen)

    fisher = _make_positive_fisher(cfg.d_model, cfg.ttt_mlp_hidden, cfg.lora_max_rank, gen)
    init_state = block.init_fast_state(active_rank=2)
    ref_state = _make_lora_state(cfg.d_model, cfg.ttt_mlp_hidden, cfg.lora_max_rank, 2, gen, init_scale=0.02, delta_scale=0.03)

    # 1. Совпадение траектории с ручным циклом analytic_ttt_grad + apply_preconditioned_lora_step.
    k_det, t_det = block.compute_key_and_target(h_curr, h_next, u_exo_next, dt_next)
    assert not t_det.requires_grad
    manual_state = init_state.clone()
    with torch.no_grad():
        for _ in range(3):
            _l, g = analytic_ttt_grad(
                k_det,
                t_det,
                block.w1_tilde,
                block.w2_tilde,
                manual_state,
                fisher,
                ref_state,
                gamma_ewc=0.1,
                gamma_ref=0.2,
                ln_weight=block.ttt_norm.weight,
                ln_bias=block.ttt_norm.bias,
                ln_eps=block.ttt_norm.eps,
            )
            manual_state = apply_preconditioned_lora_step(
                manual_state,
                g,
                fisher,
                lr=0.05,
                gate_g=0.8,
                beta_fisher=0.5,
                max_frob_radius=1.0,
            )

    # 2. Внешний grad-of-grad (Этап 2) по lr, проекциям ключа и базовым весам.
    eta_cal = torch.tensor(0.05, dtype=torch.float32, requires_grad=True)
    k_live, t_live = block.compute_key_and_target(h_curr, h_next, u_exo_next, dt_next)
    adapted = differentiable_inner_adapt(
        k_live,
        t_live,
        block.w1_tilde,
        block.w2_tilde,
        block.init_fast_state(active_rank=2),
        n_steps=3,
        lr=eta_cal,
        fisher_diag=fisher,
        ref_state=ref_state,
        gamma_ewc=0.1,
        gamma_ref=0.2,
        beta_fisher=0.5,
        gate_g=0.8,
        max_frob_radius=1.0,
        ln_weight=block.ttt_norm.weight,
        ln_bias=block.ttt_norm.bias,
        ln_eps=block.ttt_norm.eps,
    )

    for name in ("U1", "V1", "U2", "V2"):
        assert torch.allclose(getattr(adapted, name), getattr(manual_state, name), atol=1e-5, rtol=1e-5)

    out_eval = block.forward_with_state(h_eval, adapted)
    outer_loss = out_eval.square().mean()
    outer_loss.backward()

    assert eta_cal.grad is not None and torch.isfinite(eta_cal.grad) and eta_cal.grad.abs().item() > 0.0
    for param_name, param in (
        ("p_k.weight", block.p_k.weight),
        ("p_u.weight", block.p_u.weight),
        ("p_delta.weight", block.p_delta.weight),
        ("w1_tilde", block.w1_tilde),
        ("w2_tilde", block.w2_tilde),
        ("ttt_norm.weight", block.ttt_norm.weight),
    ):
        assert param.grad is not None, f"Нет внешнего градиента для {param_name}"
        assert torch.isfinite(param.grad).all(), f"Неконечный градиент для {param_name}"
        assert float(param.grad.norm().item()) > 0.0, f"Нулевой градиент для {param_name}"


def test_force_fp32_readout_preserves_small_perturbation_and_key_depends_on_dt() -> None:
    """Проверяет чувствительность force_fp32=True к eps=1e-3 на FP16-модели и зависимость ключа от dt/u_exo."""
    torch.manual_seed(11)
    cfg = ModelConfig.tiny()
    block = ElasticGatedTTTBlock(cfg)
    u1_init = torch.randn(cfg.ttt_mlp_hidden, cfg.lora_max_rank) * 0.02
    v1_init = torch.randn(cfg.d_model, cfg.lora_max_rank) * 0.02
    u2_init = torch.randn(cfg.d_model, cfg.lora_max_rank) * 0.02
    v2_init = torch.randn(cfg.ttt_mlp_hidden, cfg.lora_max_rank) * 0.02
    block.install_gradient_svd_basis(u1_init, v1_init, u2_init, v2_init)

    ref_state = block.init_fast_state()
    h_base = torch.randn(1, cfg.d_model)
    v_dir = torch.randn(1, cfg.d_model)
    v_dir = v_dir / v_dir.norm()
    eps = 1e-3

    svd_before_half = {
        "u1_init": block.u1_init.clone(),
        "v1_init": block.v1_init.clone(),
        "u2_init": block.u2_init.clone(),
        "v2_init": block.v2_init.clone(),
    }
    block_fp16 = block.half()
    for name, orig in svd_before_half.items():
        buf = getattr(block_fp16, name)
        assert buf.dtype == torch.float32
        assert torch.equal(buf, orig)

    with pytest.raises(ValueError, match="FP32/FP64"):
        block_fp16.install_gradient_svd_basis(u1_init, v1_init, u2_init, v2_init)

    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.float16):
        y0 = block_fp16.forward_with_state(h_base, ref_state, force_fp32=True)
        y1 = block_fp16.forward_with_state(h_base + eps * v_dir, ref_state, force_fp32=True)
    assert y0.dtype == torch.float32
    assert y1.dtype == torch.float32
    assert float((y1 - y0).norm().item()) > 1e-4

    # Проверка зависимости ключа от u_exo_next и dt_next.
    h_c = torch.randn(2, cfg.d_model)
    h_n = torch.randn(2, cfg.d_model)
    u_a = torch.zeros(2, EXO_DIM)
    u_b = torch.ones(2, EXO_DIM)
    dt_a = torch.full((2,), 30.0)
    dt_b = torch.full((2,), 3600.0)
    block_fp32 = block_fp16.float()
    k_a, _t_a = block_fp32.compute_key_and_target(h_c, h_n, u_a, dt_a)
    k_u, _t_u = block_fp32.compute_key_and_target(h_c, h_n, u_b, dt_a)
    k_dt, _t_dt = block_fp32.compute_key_and_target(h_c, h_n, u_a, dt_b)
    assert float((k_u - k_a).abs().max().item()) > 1e-4
    assert float((k_dt - k_a).abs().max().item()) > 1e-4


def test_base_12m_parameter_budget_and_validation_errors() -> None:
    """Проверяет бюджет параметров base_12m (~2.96M slow, 36_864 fast) и валидацию некорректных входов."""
    cfg = ModelConfig.base_12m()
    block = ElasticGatedTTTBlock(cfg)
    slow_params = sum(param.numel() for param in block.parameters())
    fast_state = block.init_fast_state()
    fast_params = (
        fast_state.U1.numel() + fast_state.V1.numel() + fast_state.U2.numel() + fast_state.V2.numel()
    )
    assert 2_940_000 <= slow_params <= 2_980_000
    assert fast_params == 36_864
    assert fast_state.active_rank == 16

    cloned = fast_state.clone()
    cloned.U1.add_(1.0)
    assert fast_state.delta_norm() == 0.0

    with pytest.raises(ValueError, match="active_rank"):
        block.init_fast_state(active_rank=cfg.lora_max_rank + 1)

    with pytest.raises(ValueError, match="форма"):
        block.install_gradient_svd_basis(
            torch.zeros(10, cfg.lora_max_rank),
            torch.zeros(cfg.d_model, cfg.lora_max_rank),
            torch.zeros(cfg.d_model, cfg.lora_max_rank),
            torch.zeros(cfg.ttt_mlp_hidden, cfg.lora_max_rank),
        )
