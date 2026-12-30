"""Тесты MultiHorizonJEPAHead, MedAITTTModel (12.0M) и замкнутого оператора Phi_ref."""

from __future__ import annotations

import copy

import pytest
import torch
from torch import Tensor

from medaittt.config import ModelConfig
from medaittt.model.backbone import MedAITTTModel, RecurrentCarry, SequenceForwardOutput, StepOutput
from medaittt.model.ettt import LoRAFastState
from medaittt.model.jepa_head import MultiHorizonJEPAHead
from medaittt.shards.schema import EXO_DIM, EXO_MASK_DIM, NUM_CHANNELS, TokenBatch, WAVE_CHANNELS, WAVE_SAMPLES


def _make_token_batch(
    batch_size: int | None,
    seq_len: int,
    seed: int = 42,
    with_waves: bool = True,
) -> TokenBatch:
    """Создаёт детерминированный синтетический пакет ``TokenBatch`` для тестов ядра."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    lead = (seq_len,) if batch_size is None else (batch_size, seq_len)

    dt_sec = 30.0 + 90.0 * torch.rand(lead, generator=gen, dtype=torch.float32)
    t_sec = torch.cumsum(dt_sec.to(dtype=torch.float64), dim=-1)
    x_num = torch.randn((*lead, NUM_CHANNELS), generator=gen, dtype=torch.float32)
    m_num = (torch.rand((*lead, NUM_CHANNELS), generator=gen) > 0.15).to(dtype=torch.float32)
    delta_num = 60.0 * torch.rand((*lead, NUM_CHANNELS), generator=gen, dtype=torch.float32)
    sqi = 0.2 + 0.8 * torch.rand(lead, generator=gen, dtype=torch.float32)
    u_exo = torch.randn((*lead, EXO_DIM), generator=gen, dtype=torch.float32)
    m_exo = (torch.rand((*lead, EXO_MASK_DIM), generator=gen) > 0.1).to(dtype=torch.float32)
    x_wave = torch.randn((*lead, WAVE_CHANNELS, WAVE_SAMPLES), generator=gen, dtype=torch.float32)
    if with_waves:
        m_wave = (torch.rand(lead, generator=gen) > 0.3).to(dtype=torch.float32)
    else:
        m_wave = torch.zeros(lead, dtype=torch.float32)
    valid_mask = torch.ones(lead, dtype=torch.bool)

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


def _slice_step_batch(batch: TokenBatch, time_idx: int) -> TokenBatch:
    """Извлекает один временной срез ``time_idx`` из батчированного ``TokenBatch``."""
    return TokenBatch(
        t_sec=batch.t_sec[:, time_idx],
        dt_sec=batch.dt_sec[:, time_idx],
        x_num=batch.x_num[:, time_idx],
        m_num=batch.m_num[:, time_idx],
        delta_num=batch.delta_num[:, time_idx],
        sqi=batch.sqi[:, time_idx],
        u_exo=batch.u_exo[:, time_idx],
        m_exo=batch.m_exo[:, time_idx],
        x_wave=batch.x_wave[:, time_idx],
        m_wave=batch.m_wave[:, time_idx],
        valid_mask=batch.valid_mask[:, time_idx],
    )


def _clone_fast_pair(pair: tuple[LoRAFastState, LoRAFastState]) -> tuple[LoRAFastState, LoRAFastState]:
    """Создаёт глубокую копию пары состояний быстрых весов E-TTT."""
    return pair[0].clone(), pair[1].clone()


def _perturb_fast_state(
    state: LoRAFastState,
    seed: int,
    scale: float = 0.25,
) -> LoRAFastState:
    """Возвращает новое состояние ``LoRAFastState`` с ненулевым смещением активных столбцов."""
    gen = torch.Generator(device=state.U1.device).manual_seed(seed)
    r = state.active_rank
    u1 = state.U1.clone()
    v1 = state.V1.clone()
    u2 = state.U2.clone()
    v2 = state.V2.clone()
    u1[:, :r] = u1[:, :r] + scale * torch.randn(u1.shape[0], r, generator=gen, device=u1.device)
    v1[:, :r] = v1[:, :r] + scale * torch.randn(v1.shape[0], r, generator=gen, device=v1.device)
    u2[:, :r] = u2[:, :r] + scale * torch.randn(u2.shape[0], r, generator=gen, device=u2.device)
    v2[:, :r] = v2[:, :r] + scale * torch.randn(v2.shape[0], r, generator=gen, device=v2.device)
    return LoRAFastState(
        U1=u1,
        V1=v1,
        U2=u2,
        V2=v2,
        U1_init=state.U1_init.clone(),
        V1_init=state.V1_init.clone(),
        U2_init=state.U2_init.clone(),
        V2_init=state.V2_init.clone(),
        active_rank=r,
    )


def _assert_fast_pair_equal(
    actual: tuple[LoRAFastState, LoRAFastState],
    expected: tuple[LoRAFastState, LoRAFastState],
) -> None:
    """Проверяет побитовое равенство всех полей пары ``LoRAFastState``."""
    for a, b in zip(actual, expected):
        assert a.active_rank == b.active_rank
        for name in ("U1", "V1", "U2", "V2", "U1_init", "V1_init", "U2_init", "V2_init"):
            assert torch.equal(getattr(a, name), getattr(b, name))


def test_base_12m_parameter_budget_and_breakdown() -> None:
    """Проверяет бюджет параметров base_12m, структуру breakdown и точное число fast LoRA."""
    cfg = ModelConfig.base_12m()
    model = MedAITTTModel(cfg)
    breakdown = model.parameter_breakdown()

    assert breakdown["fast_lora_params"] == 73_728
    assert breakdown["total_fast"] == 73_728
    assert breakdown["total_slow"] == sum(p.numel() for p in model.parameters())
    assert breakdown["total_slow"] == (
        breakdown["frontend"]
        + breakdown["bio_ssm"]
        + breakdown["ettt_slow"]
        + breakdown["jepa_head"]
    )
    assert breakdown["total_all"] == breakdown["total_slow"] + breakdown["total_fast"]
    assert 11_500_000 <= breakdown["total_slow"] + breakdown["total_fast"] <= 12_500_000
    assert breakdown["jepa_head"] == 638_400


def test_jepa_head_soft_clamp_fp32_and_validation() -> None:
    """Проверяет мягкий клэмпинг logvar в [-8, 6], очистку NaN, FP32-режим и валидацию входов."""
    cfg = ModelConfig.tiny()
    head = MultiHorizonJEPAHead(cfg)
    h_top = torch.randn(3, 5, cfg.d_model)
    u_exo = torch.randn(3, 5, EXO_DIM)
    dt_h = torch.full((3, 5), 120.0)

    z_mean, z_logvar = head(h_top, u_exo, dt_h, horizon_idx=1)
    assert z_mean.shape == (3, 5, cfg.d_model)
    assert z_logvar.shape == (3, 5, cfg.d_model)
    assert torch.isfinite(z_mean).all()
    assert torch.isfinite(z_logvar).all()
    assert float(z_logvar.min().item()) >= -8.0
    assert float(z_logvar.max().item()) <= 6.0

    # Экстремальные входы и NaN/Inf не должны выводить logvar за [-8, 6] или рождать NaN.
    u_bad = u_exo.clone()
    u_bad[0, 0, 0] = float("nan")
    u_bad[0, 1, 2] = float("inf")
    dt_bad = dt_h.clone()
    dt_bad[0, 0] = float("nan")
    dt_bad[0, 1] = -10.0
    z_m_ext, z_lv_ext = head(1000.0 * h_top, u_bad, dt_bad, horizon_idx=0)
    assert torch.isfinite(z_m_ext).all()
    assert torch.isfinite(z_lv_ext).all()
    assert float(z_lv_ext.min().item()) >= -8.0
    assert float(z_lv_ext.max().item()) <= 6.0

    # Проверка force_fp32=True на FP16-голове внутри autocast.
    head_half = MultiHorizonJEPAHead(cfg)
    head_half.load_state_dict(head.state_dict())
    head_half.half()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        z_m_f32, z_lv_f32 = head_half(h_top, u_exo, dt_h, horizon_idx=2, force_fp32=True)
    assert z_m_f32.dtype == torch.float32
    assert z_lv_f32.dtype == torch.float32

    with pytest.raises(ValueError):
        head(h_top, u_exo, dt_h, horizon_idx=-1)
    with pytest.raises(ValueError):
        head(h_top, u_exo, dt_h, horizon_idx=len(cfg.jepa_horizons))
    with pytest.raises(ValueError):
        head(h_top, u_exo[:, :, :-1], dt_h, horizon_idx=0)
    with pytest.raises(ValueError):
        head(h_top, u_exo, dt_h[:, :-1], horizon_idx=0)


@pytest.mark.parametrize("batch_size", [1, 2])
def test_forward_sequence_matches_step_end_to_end(batch_size: int) -> None:
    """Проверяет сквозное совпадение forward_sequence и пошагового step до < 1e-5."""
    torch.manual_seed(7)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg).eval()
    batch = _make_token_batch(batch_size=batch_size, seq_len=12, seed=100 + batch_size)

    fast_states = (
        _perturb_fast_state(model.init_fast_states()[0], seed=11, scale=0.05),
        _perturb_fast_state(model.init_fast_states()[1], seed=12, scale=0.05),
    )
    fast_snapshot = _clone_fast_pair(fast_states)

    with torch.no_grad():
        seq_out: SequenceForwardOutput = model.forward_sequence(
            batch,
            fast_states=fast_states,
            modality_dropout_p=0.0,
        )
        carry: RecurrentCarry = model.init_carry(batch_size=batch_size, device=batch.x_num.device)
        step_h_list: list[Tensor] = []
        step_alpha_list: list[Tensor] = []
        for t in range(batch.x_num.shape[1]):
            step_out: StepOutput
            step_out, carry = model.step(_slice_step_batch(batch, t), carry, fast_states)
            step_h_list.append(step_out.h_top)
            step_alpha_list.append(step_out.min_alphas)

    h_step = torch.stack(step_h_list, dim=1)
    alphas_step = torch.stack(step_alpha_list, dim=2)

    assert seq_out.x_enc.shape == (batch_size, 12, cfg.d_model)
    assert seq_out.h_top.shape == (batch_size, 12, cfg.d_model)
    assert seq_out.min_alphas.shape == (batch_size, 4, 12)
    assert len(seq_out.ettt_aux_pairs) == 2
    for h_curr, h_next, u_exo_next, dt_next in seq_out.ettt_aux_pairs:
        assert h_curr.shape == (batch_size, 11, cfg.d_model)
        assert h_next.shape == (batch_size, 11, cfg.d_model)
        assert u_exo_next.shape == (batch_size, 11, EXO_DIM)
        assert dt_next.shape == (batch_size, 11)

    max_err_h = float((seq_out.h_top - h_step).abs().max().item())
    max_err_a = float((seq_out.min_alphas - alphas_step).abs().max().item())
    assert max_err_h < 1e-5, f"Расхождение h_top между forward_sequence и step: {max_err_h}"
    assert max_err_a < 1e-6, f"Расхождение min_alphas между forward_sequence и step: {max_err_a}"
    _assert_fast_pair_equal(fast_states, fast_snapshot)


def test_recurrent_carry_flatten_unflatten_roundtrip_and_immutability() -> None:
    """Проверяет обратимость flatten/unflatten и отсутствие мутации исходного carry."""
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg)
    carry = model.init_carry(batch_size=3, device=torch.device("cpu"))
    custom_states = [torch.randn_like(s) for s in carry.ssm_states]
    custom_prev_x = torch.randn_like(carry.prev_x_enc)
    orig = RecurrentCarry(ssm_states=custom_states, prev_x_enc=custom_prev_x)
    saved_states = [s.clone() for s in orig.ssm_states]
    saved_prev_x = orig.prev_x_enc.clone()

    flat = orig.flatten_states()
    expected_dim = 4 * (cfg.d_model * cfg.ssm_expand) * cfg.n_modes * 2
    assert flat.shape == (3, expected_dim)
    assert flat.dtype == torch.float32

    restored = orig.unflatten_states(flat + 0.5)
    assert restored is not orig
    for s_orig, s_saved, s_rest in zip(orig.ssm_states, saved_states, restored.ssm_states):
        assert torch.equal(s_orig, s_saved)
        assert torch.allclose(s_rest, s_orig + 0.5, atol=1e-6)
    assert torch.equal(orig.prev_x_enc, saved_prev_x)
    assert torch.equal(restored.prev_x_enc, saved_prev_x)

    with pytest.raises(ValueError):
        orig.unflatten_states(flat[:, :-1])
    with pytest.raises(ValueError):
        orig.unflatten_states(flat[:2])


@pytest.mark.parametrize("use_half", [False, True])
def test_closed_loop_phi_ref_couples_top_ettt5_to_bottom_biossm0(use_half: bool) -> None:
    """Доказывает невырожденность Phi_ref: правка ETTT-5 меняет FD-отклик BioSSM-0."""
    torch.manual_seed(123)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg).eval()
    if use_half:
        model.half()

    batch_size = 2
    state_dim = cfg.d_model * cfg.ssm_expand * cfg.n_modes * 2
    gen = torch.Generator(device="cpu").manual_seed(2026)

    carry = RecurrentCarry(
        ssm_states=[
            0.2 * torch.randn(batch_size, cfg.d_model * cfg.ssm_expand, cfg.n_modes, 2, generator=gen)
            for _ in range(4)
        ],
        prev_x_enc=0.3 * torch.randn(batch_size, cfg.d_model, generator=gen),
    )
    carry_saved_states = [s.clone() for s in carry.ssm_states]
    carry_saved_prev_x = carry.prev_x_enc.clone()

    ref_a = model.init_fast_states()
    # Меняем быстрые веса ТОЛЬКО в верхнем слое ETTT-5.
    ref_b = (ref_a[0].clone(), _perturb_fast_state(ref_a[1], seed=99, scale=0.4))
    ref_a_saved = _clone_fast_pair(ref_a)
    ref_b_saved = _clone_fast_pair(ref_b)

    flat_h_prev = carry.flatten_states()
    v_raw = torch.randn(
        flat_h_prev.shape,
        dtype=flat_h_prev.dtype,
        device=flat_h_prev.device,
        generator=gen,
    )
    v_unit = v_raw / v_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    eps = 1e-3
    u_exo_next = torch.randn(batch_size, EXO_DIM, generator=gen)
    dt_next = torch.full((batch_size,), 60.0)

    with torch.no_grad():
        base_a = model.closed_loop_step_phi_ref(
            flat_h_prev, carry.prev_x_enc, u_exo_next, dt_next, ref_a
        )
        pert_a = model.closed_loop_step_phi_ref(
            flat_h_prev + eps * v_unit, carry.prev_x_enc, u_exo_next, dt_next, ref_a
        )
        base_b = model.closed_loop_step_phi_ref(
            flat_h_prev, carry.prev_x_enc, u_exo_next, dt_next, ref_b
        )
        pert_b = model.closed_loop_step_phi_ref(
            flat_h_prev + eps * v_unit, carry.prev_x_enc, u_exo_next, dt_next, ref_b
        )

    assert base_a.dtype == torch.float32
    assert pert_a.dtype == torch.float32
    assert base_b.dtype == torch.float32
    assert pert_b.dtype == torch.float32

    # Выделяем срез состояний нижнего слоя BioSSM-0.
    fd_a_ssm0 = (pert_a - base_a)[:, :state_dim]
    fd_b_ssm0 = (pert_b - base_b)[:, :state_dim]
    norm_diff = float((fd_b_ssm0 - fd_a_ssm0).norm().item())
    assert norm_diff > 1e-6, (
        f"Замкнутая петля Phi_ref вырождена (use_half={use_half}): norm_diff={norm_diff}"
    )

    # Проверяем отсутствие мутации переданных carry и ref_fast_states.
    for s_now, s_saved in zip(carry.ssm_states, carry_saved_states):
        assert torch.equal(s_now, s_saved)
    assert torch.equal(carry.prev_x_enc, carry_saved_prev_x)
    _assert_fast_pair_equal(ref_a, ref_a_saved)
    _assert_fast_pair_equal(ref_b, ref_b_saved)


def test_forward_sequence_uses_return_h_seq_false_and_supports_backward() -> None:
    """Проверяет передачу return_h_seq=False в BioSSM и корректный backward без NaN."""
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg).train()
    seen_flags: list[bool] = []
    handles = []

    for ssm in model.ssm_layers:
        orig_forward = ssm.forward_sequence

        def _wrapped(
            x: Tensor,
            dt_sec: Tensor,
            m_obs: Tensor,
            u_exo: Tensor,
            h0: Tensor | None = None,
            return_h_seq: bool = True,
            _orig: object = orig_forward,
        ) -> tuple[Tensor, Tensor, Tensor]:
            seen_flags.append(return_h_seq)
            return _orig(x, dt_sec, m_obs, u_exo, h0=h0, return_h_seq=return_h_seq)  # type: ignore[operator]

        ssm.forward_sequence = _wrapped  # type: ignore[method-assign]
        handles.append((ssm, orig_forward))

    try:
        batch = _make_token_batch(batch_size=2, seq_len=8, seed=77)
        out = model.forward_sequence(batch, fast_states=None, modality_dropout_p=0.5)
    finally:
        for ssm, orig_forward in handles:
            ssm.forward_sequence = orig_forward  # type: ignore[method-assign]

    assert seen_flags == [False, False, False, False]

    # Короткая проверка обратного прохода через JEPA head и вспомогательные пары E-TTT.
    z_mean, z_logvar = model.jepa_head(out.h_top[:, :-1], batch.u_exo[:, 1:], batch.dt_sec[:, 1:], 0)
    target = out.x_enc[:, 1:].detach()
    loss_jepa = (0.5 * torch.exp(-z_logvar) * (target - z_mean).square() + 0.5 * z_logvar).mean()
    loss_aux = sum(
        model.ettt_layers[idx].compute_key_and_target(*pair)[0].square().mean()
        + model.ettt_layers[idx].p_v(pair.h_next).square().mean()
        for idx, pair in enumerate(out.ettt_aux_pairs)
    )
    (loss_jepa + loss_aux).backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Отсутствует градиент для параметра {name}"
        assert torch.isfinite(param.grad).all(), f"Неконечный градиент для параметра {name}"


def test_unbatched_seq_and_length_one_edge_cases() -> None:
    """Проверяет небатчированный TokenBatch, окно длины L=1 и валидацию неверных аргументов."""
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg).eval()

    unbatched = _make_token_batch(batch_size=None, seq_len=1, seed=5)
    out = model.forward_sequence(unbatched)
    assert out.x_enc.shape == (1, 1, cfg.d_model)
    assert out.h_top.shape == (1, 1, cfg.d_model)
    assert out.min_alphas.shape == (1, 4, 1)
    for h_curr, h_next, u_exo_next, dt_next in out.ettt_aux_pairs:
        assert h_curr.shape == (1, 0, cfg.d_model)
        assert h_next.shape == (1, 0, cfg.d_model)
        assert u_exo_next.shape == (1, 0, EXO_DIM)
        assert dt_next.shape == (1, 0)

    carry = model.init_carry(batch_size=1, device=torch.device("cpu"))
    bad_carry = model.init_carry(batch_size=2, device=torch.device("cpu"))
    fast = model.init_fast_states()
    with pytest.raises(ValueError):
        model.step(_slice_step_batch(_make_token_batch(1, 2, seed=6), 0), bad_carry, fast)
    with pytest.raises(ValueError):
        model.closed_loop_step_phi_ref(
            carry.flatten_states()[:, :-1],
            carry.prev_x_enc,
            torch.zeros(1, EXO_DIM),
            torch.ones(1),
            fast,
        )
    with pytest.raises(ValueError):
        model.forward_sequence(_make_token_batch(1, 3, seed=8), modality_dropout_p=1.5)


def test_biossm_step_force_fp32_matches_default_and_phi_ref_matches_quantized_fp32() -> None:
    """Проверяет равенство step(force_fp32) в FP32 и Phi_ref на half() vs тех же весах в FP32."""
    torch.manual_seed(314)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg).eval()
    batch_size = 2
    gen = torch.Generator(device="cpu").manual_seed(2718)

    x_t = torch.randn(batch_size, cfg.d_model, generator=gen)
    dt_t = torch.full((batch_size,), 75.0)
    m_obs_t = torch.tensor([1.0, 0.65], dtype=torch.float32)
    u_exo_t = torch.randn(batch_size, EXO_DIM, generator=gen)
    h_prev = 0.25 * torch.randn(
        batch_size, cfg.d_model * cfg.ssm_expand, cfg.n_modes, 2, generator=gen
    )

    with torch.no_grad():
        y_def, h_def, a_def = model.ssm_layers[0].step(
            x_t, dt_t, m_obs_t, u_exo_t, h_prev, force_fp32=False
        )
        y_f32, h_f32, a_f32 = model.ssm_layers[0].step(
            x_t, dt_t, m_obs_t, u_exo_t, h_prev, force_fp32=True
        )
    assert torch.equal(y_def, y_f32)
    assert torch.equal(h_def, h_f32)
    assert torch.equal(a_def, a_f32)

    # Квантуем веса в FP16 и сравниваем Phi_ref на half()-модели с FP32-копией тех же весов.
    model_half = copy.deepcopy(model).half().eval()
    model_half_as_fp32 = copy.deepcopy(model_half).float().eval()

    carry = RecurrentCarry(
        ssm_states=[
            0.2 * torch.randn(
                batch_size, cfg.d_model * cfg.ssm_expand, cfg.n_modes, 2, generator=gen
            )
            for _ in range(4)
        ],
        prev_x_enc=0.3 * torch.randn(batch_size, cfg.d_model, generator=gen),
    )
    flat_h_prev = carry.flatten_states()
    v_raw = torch.randn(
        flat_h_prev.shape,
        dtype=flat_h_prev.dtype,
        device=flat_h_prev.device,
        generator=gen,
    )
    v_unit = v_raw / v_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    eps = 1e-3
    ref_states = (
        _perturb_fast_state(model.init_fast_states()[0], seed=21, scale=0.15),
        _perturb_fast_state(model.init_fast_states()[1], seed=22, scale=0.25),
    )

    with torch.no_grad():
        out_half_base = model_half.closed_loop_step_phi_ref(
            flat_h_prev, carry.prev_x_enc, u_exo_t, dt_t, ref_states
        )
        out_fp32_base = model_half_as_fp32.closed_loop_step_phi_ref(
            flat_h_prev, carry.prev_x_enc, u_exo_t, dt_t, ref_states
        )
        out_half_pert = model_half.closed_loop_step_phi_ref(
            flat_h_prev + eps * v_unit, carry.prev_x_enc, u_exo_t, dt_t, ref_states
        )
        out_fp32_pert = model_half_as_fp32.closed_loop_step_phi_ref(
            flat_h_prev + eps * v_unit, carry.prev_x_enc, u_exo_t, dt_t, ref_states
        )

    assert out_half_base.dtype == torch.float32
    assert out_half_pert.dtype == torch.float32
    max_err_base = float((out_half_base - out_fp32_base).abs().max().item())
    max_err_pert = float((out_half_pert - out_fp32_pert).abs().max().item())
    assert max_err_base < 1e-6, f"Расхождение Phi_ref half vs quantized FP32 (base): {max_err_base}"
    assert max_err_pert < 1e-6, f"Расхождение Phi_ref half vs quantized FP32 (pert): {max_err_pert}"
