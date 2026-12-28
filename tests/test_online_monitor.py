"""Тесты ConformalCusumDetector и двухфазного OnlineAttractorMonitor (Task 8)."""

from __future__ import annotations

import inspect
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from medaittt.config import ModelConfig, MonitorRegimePreset
from medaittt.model.backbone import MedAITTTModel
from medaittt.model.ettt import LoRAFastState
from medaittt.monitor import (
    ConformalCusumDetector,
    MonitorStepOutput,
    OnlineAttractorMonitor,
)
from medaittt.shards.adapters.base import resample_stream_to_tokens
from medaittt.shards.adapters.synthetic import SyntheticBifurcationAdapter
from medaittt.shards.schema import (
    EXO_DIM,
    EXO_MASK_DIM,
    NUM_CHANNELS,
    TokenBatch,
    WAVE_CHANNELS,
    WAVE_SAMPLES,
)
from medaittt.train.sampler import stack_token_batches
from medaittt.train.stages import (
    LayerSVDBasis,
    Stage3Artifacts,
    build_stage2_optimizer,
    run_stage1_step,
    run_stage2_bilevel_step,
)


def _tokens_np_to_batch(tokens: np.ndarray) -> TokenBatch:
    """Преобразует структурированный массив ``TOKEN_DTYPE`` в небатчированный ``TokenBatch``."""
    length = int(tokens.shape[0])
    return TokenBatch(
        t_sec=torch.from_numpy(tokens["t_sec"].astype(np.float64, copy=True)),
        dt_sec=torch.from_numpy(tokens["dt_sec"].astype(np.float32, copy=True)),
        x_num=torch.from_numpy(tokens["x_num"].astype(np.float32, copy=True)),
        m_num=torch.from_numpy(tokens["m_num"].astype(np.float32, copy=True)),
        delta_num=torch.from_numpy(tokens["delta_num"].astype(np.float32, copy=True)),
        sqi=torch.from_numpy(tokens["sqi"].astype(np.float32, copy=True)),
        u_exo=torch.from_numpy(tokens["u_exo"].astype(np.float32, copy=True)),
        m_exo=torch.from_numpy(tokens["m_exo"].astype(np.float32, copy=True)),
        x_wave=torch.zeros((length, WAVE_CHANNELS, WAVE_SAMPLES), dtype=torch.float32),
        m_wave=torch.zeros((length,), dtype=torch.float32),
        valid_mask=torch.ones((length,), dtype=torch.bool),
    )


def _make_flat_batch(seq_len: int, dt_sec: float = 30.0) -> TokenBatch:
    """Создаёт полностью нулевой (плоский) валидный ``TokenBatch`` для проверки устойчивости."""
    t_sec = np.arange(seq_len, dtype=np.float64) * dt_sec
    return TokenBatch(
        t_sec=torch.from_numpy(t_sec),
        dt_sec=torch.full((seq_len,), dt_sec, dtype=torch.float32),
        x_num=torch.zeros((seq_len, NUM_CHANNELS), dtype=torch.float32),
        m_num=torch.ones((seq_len, NUM_CHANNELS), dtype=torch.float32),
        delta_num=torch.zeros((seq_len, NUM_CHANNELS), dtype=torch.float32),
        sqi=torch.ones((seq_len,), dtype=torch.float32),
        u_exo=torch.zeros((seq_len, EXO_DIM), dtype=torch.float32),
        m_exo=torch.ones((seq_len, EXO_MASK_DIM), dtype=torch.float32),
        x_wave=torch.zeros((seq_len, WAVE_CHANNELS, WAVE_SAMPLES), dtype=torch.float32),
        m_wave=torch.zeros((seq_len,), dtype=torch.float32),
        valid_mask=torch.ones((seq_len,), dtype=torch.bool),
    )


def _make_batched_slice(batch: TokenBatch, start: int | None = None, end: int | None = None) -> TokenBatch:
    """Формирует батчированный срез ``(1, L, ...)`` для вызовов Stage 1 / Stage 2."""
    sl = slice(start, end) if start is not None else slice(None)
    return TokenBatch(**{k: getattr(batch, k)[sl].unsqueeze(0) for k in batch.__dataclass_fields__})


def _install_ortho_basis_and_build_stage3(
    model: MedAITTTModel,
    anchor_batch: TokenBatch,
    *,
    basis_scale: float = 0.05,
    fisher_value: float = 1.0,
) -> Stage3Artifacts:
    """Устанавливает ортогональный SVD-базис в модель и формирует корректный ``Stage3Artifacts``."""
    gen = torch.Generator(device="cpu").manual_seed(202612)
    bases: list[LayerSVDBasis] = []
    fishers: list[LoRAFastState] = []
    for block in model.ettt_layers:
        h, d, r = block.ttt_mlp_hidden, block.d_model, block.lora_max_rank
        u1, _ = torch.linalg.qr(torch.randn((h, r), generator=gen, dtype=torch.float32), mode="reduced")
        v1, _ = torch.linalg.qr(torch.randn((d, r), generator=gen, dtype=torch.float32), mode="reduced")
        u2, _ = torch.linalg.qr(torch.randn((d, r), generator=gen, dtype=torch.float32), mode="reduced")
        v2, _ = torch.linalg.qr(torch.randn((h, r), generator=gen, dtype=torch.float32), mode="reduced")
        u1_s, v1_s, u2_s, v2_s = u1 * basis_scale, v1 * basis_scale, u2 * basis_scale, v2 * basis_scale
        block.install_gradient_svd_basis(u1_s, v1_s, u2_s, v2_s)
        bases.append(
            LayerSVDBasis(
                u1_init=u1_s.clone(),
                v1_init=v1_s.clone(),
                u2_init=u2_s.clone(),
                v2_init=v2_s.clone(),
                s1=torch.ones((r,), dtype=torch.float32),
                s2=torch.ones((r,), dtype=torch.float32),
            )
        )
        fishers.append(
            LoRAFastState(
                U1=torch.full((h, r), fisher_value, dtype=torch.float32),
                V1=torch.full((d, r), fisher_value, dtype=torch.float32),
                U2=torch.full((d, r), fisher_value, dtype=torch.float32),
                V2=torch.full((h, r), fisher_value, dtype=torch.float32),
                U1_init=torch.zeros((h, r), dtype=torch.float32),
                V1_init=torch.zeros((d, r), dtype=torch.float32),
                U2_init=torch.zeros((d, r), dtype=torch.float32),
                V2_init=torch.zeros((h, r), dtype=torch.float32),
                active_rank=r,
            )
        )
    return Stage3Artifacts(
        svd_bases=(bases[0], bases[1]),
        fisher_diags=(fishers[0], fishers[1]),
        engram_kappa_bits={1: 0.05, 2: 0.05, 4: 0.05, 8: 0.05, 16: 0.05},
        anchor_segments=_make_batched_slice(anchor_batch),
        config_fingerprint=model.cfg.fingerprint(),
        n_segments=1,
    )


def test_cusum_small_m_breaks_discrete_floor_and_no_false_alarms() -> None:
    """При M=7 сглаженный хвост даёт p_smooth < 0.01 и тревогу на выбросе, но молчит на шуме."""
    detector = ConformalCusumDetector(k_slack=0.5, alpha_alarm=0.01, k_persist=2)
    cal_scores = [0.1, 0.2, 0.0, 0.35, 0.15, 0.05, 0.25]
    detector.fit_calibration(cal_scores)

    # Стационарный поток около калибровочного уровня не должен поднимать тревог.
    for score in [0.1, 0.3, 0.0, 0.45, 0.2, 0.7, 0.1, 0.0, 0.25, 0.15]:
        s_t, tilde_s, p_smooth, alarm = detector.update(score)
        assert math.isfinite(s_t) and math.isfinite(tilde_s) and math.isfinite(p_smooth)
        assert 0.0 <= p_smooth <= 1.0
        assert not alarm

    # Двукратный сильный выброс пробивает дискретный потолок 1/(7+1) = 0.125.
    s1, tilde1, p1, alarm1 = detector.update(8.0)
    assert p1 < 0.01
    assert s1 > 0.0 and tilde1 > 0.0
    assert not alarm1

    s2, tilde2, p2, alarm2 = detector.update(8.0)
    assert s2 > s1 and tilde2 > tilde1
    assert p2 < 0.01
    assert alarm2


def test_cusum_large_m_uses_rank_conformal_pvalue() -> None:
    """При M >= 100 используется точный ранговый p-value и проверка персистентности k_persist=3."""
    detector = ConformalCusumDetector(k_slack=0.5, alpha_alarm=0.01, k_persist=3)
    cal_scores = [0.2 if idx % 10 != 0 else 0.9 for idx in range(200)]
    detector.fit_calibration(cal_scores)

    # Огромный выброс превышает все 200 калибровочных траекторий -> p = 1 / 201.
    expected_p = 1.0 / (len(cal_scores) + 1)
    _, _, p1, a1 = detector.update(100.0)
    _, _, p2, a2 = detector.update(100.0)
    _, _, p3, a3 = detector.update(100.0)
    assert math.isclose(p1, expected_p, rel_tol=1e-12)
    assert math.isclose(p2, expected_p, rel_tol=1e-12)
    assert math.isclose(p3, expected_p, rel_tol=1e-12)
    assert not a1 and not a2 and a3


def test_cusum_constant_calibration_no_nan() -> None:
    """Константная калибровка [0.0]*12 даёт конечные tilde_s и p_smooth без NaN/Inf."""
    detector = ConformalCusumDetector(k_slack=0.5, alpha_alarm=0.01, k_persist=2)
    detector.fit_calibration([0.0] * 12)

    for score in [0.0, 0.0, 0.0, 0.4, 0.0]:
        s_t, tilde_s, p_smooth, alarm = detector.update(score)
        assert math.isfinite(s_t) and math.isfinite(tilde_s) and math.isfinite(p_smooth)
        assert 0.0 <= p_smooth <= 1.0
        assert not alarm

    s_hi, tilde_hi, p_hi, alarm_hi = detector.update(8.0)
    assert math.isfinite(s_hi) and math.isfinite(tilde_hi) and math.isfinite(p_hi)
    assert p_hi < 0.01 and not alarm_hi
    _, _, p_hi2, alarm_hi2 = detector.update(8.0)
    assert p_hi2 < 0.01 and alarm_hi2


def test_cusum_errors_on_uncalibrated_and_invalid_inputs() -> None:
    """Проверяет строгую валидацию до калибровки и на некорректных параметрах."""
    detector = ConformalCusumDetector()
    with pytest.raises(RuntimeError):
        detector.update(1.0)
    with pytest.raises(ValueError):
        detector.fit_calibration([])
    with pytest.raises(ValueError):
        ConformalCusumDetector(k_slack=-0.1)
    with pytest.raises(ValueError):
        ConformalCusumDetector(alpha_alarm=0.0)
    with pytest.raises(ValueError):
        ConformalCusumDetector(alpha_alarm=1.5)
    with pytest.raises(ValueError):
        ConformalCusumDetector(k_persist=0)


def test_online_monitor_no_event_leakage_in_signatures() -> None:
    """Проверяет отсутствие событийных типов/путей в сигнатурах и исходниках monitor/."""
    forbidden_tokens = ("events.parquet", "ClinicalEventRecord")
    for cls in (OnlineAttractorMonitor, ConformalCusumDetector):
        for attr_name in dir(cls):
            if attr_name.startswith("_") and attr_name != "__init__":
                continue
            attr = getattr(cls, attr_name)
            if not callable(attr):
                continue
            sig_text = str(inspect.signature(attr))
            for token in forbidden_tokens:
                assert token not in sig_text, f"Утечка {token} в сигнатуре {cls.__name__}.{attr_name}"

    monitor_dir = Path(__file__).resolve().parents[1] / "src" / "medaittt" / "monitor"
    for py_file in sorted(monitor_dir.glob("*.py")):
        src_text = py_file.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in src_text, f"Утечка {token} в файле {py_file.name}"


def test_online_monitor_skip_calibration_frozen_and_flat_inputs() -> None:
    """Проверяет фазу skip, fixed_rank_override, неизменность frozen и плоские остатки."""
    torch.manual_seed(7)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg)
    flat = _make_flat_batch(seq_len=32, dt_sec=30.0)
    stage3 = _install_ortho_basis_and_build_stage3(model, flat)
    fisher_before = tuple(st.U1.clone() for st in stage3.fisher_diags)

    preset = MonitorRegimePreset(
        name="test_skip",
        dt_nominal_sec=30.0,
        skip_initial_sec=90.0,
        t_cal_sec=240.0,
        window_sec=120.0,
        stride_sec=60.0,
        ttt_batch_size=8,
        max_rank_cap=4,
        k_persist=2,
    )
    monitor = OnlineAttractorMonitor(
        model=model,
        stage3=stage3,
        preset=preset,
        mode="frozen",
        fixed_rank_override=2,
    )
    outputs = monitor.run_subject(flat)
    assert len(outputs) == 32
    assert all(isinstance(out, MonitorStepOutput) for out in outputs)

    skip_outs = [out for out in outputs if out.t_sec < 90.0]
    cal_outs = [out for out in outputs if 90.0 <= out.t_sec <= 330.0]
    mon_outs = [out for out in outputs if out.t_sec > 330.0]
    assert len(skip_outs) == 3 and all(out.phase == "skip" and not out.is_calibrated for out in skip_outs)
    assert len(cal_outs) > 0 and all(out.phase == "calibration" for out in cal_outs)
    assert len(mon_outs) > 0 and all(out.phase == "monitoring" and out.is_calibrated for out in mon_outs)
    assert all(out.active_rank == 2 and out.gate_g == 0.0 for out in mon_outs)
    assert all(
        math.isfinite(out.csd_t)
        and math.isfinite(out.cusum_s)
        and math.isfinite(out.tilde_s)
        and math.isfinite(out.p_smooth)
        for out in outputs
    )

    # Режим frozen не должен менять веса от init и не должен мутировать stage3.
    init_states = model.init_fast_states(active_rank=2)
    assert monitor.ref_fast_states is not None and monitor.work_fast_states is not None
    for s_ref, s_work, s_init in zip(monitor.ref_fast_states, monitor.work_fast_states, init_states):
        assert torch.equal(s_ref.U1, s_init.U1)
        assert torch.equal(s_work.U1, s_init.U1)
    for before, st_after in zip(fisher_before, stage3.fisher_diags):
        assert torch.equal(before, st_after.U1)


def test_online_monitor_ring_buffers_bounded_o1_ram() -> None:
    """Кольцевые буферы сохраняют фиксированную ёмкость maxlen на длинной траектории."""
    torch.manual_seed(11)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg)
    flat = _make_flat_batch(seq_len=40, dt_sec=30.0)
    stage3 = _install_ortho_basis_and_build_stage3(model, flat)

    preset = MonitorRegimePreset(
        name="test_ring",
        dt_nominal_sec=30.0,
        skip_initial_sec=0.0,
        t_cal_sec=180.0,
        window_sec=180.0,
        stride_sec=30.0,
        ttt_batch_size=8,
        max_rank_cap=2,
        k_persist=2,
    )
    monitor = OnlineAttractorMonitor(
        model=model,
        stage3=stage3,
        preset=preset,
        mode="full",
        fixed_rank_override=2,
    )
    _ = monitor.run_subject(flat)

    assert len(monitor._res_buf) == monitor._res_buf.maxlen == 6
    assert len(monitor._dt_buf) == monitor._dt_buf.maxlen == 6
    assert len(monitor._ftle_buf) == monitor._ftle_buf.maxlen == 6
    assert len(monitor._csd_history) <= (monitor._csd_history.maxlen or 0)
    assert len(monitor._ttt_buf) < preset.ttt_batch_size
    assert len(monitor._cal_buffer) == 0
    # Строгое O(1) RAM: внутренние буферы OneStepFDFTLE отключены через max_history=0.
    assert len(monitor._ftle_tracker._log_sigmas) == 0
    assert len(monitor._ftle_tracker._dts) == 0
    with pytest.raises(ValueError):
        monitor._ftle_tracker.estimate_ftle()


def test_online_monitor_full_ema_only_when_p_above_threshold() -> None:
    """EMA-обновление эталона в режиме full происходит только при p_smooth > 0.25."""
    torch.manual_seed(19)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg)
    adapter = SyntheticBifurcationAdapter(
        n_subjects=4,
        n_tokens=80,
        cal_tokens=24,
        dt_sec=60.0,
        mu_stable=0.8,
        mu_critical=0.05,
        seed=5,
    )
    subjects = [_tokens_np_to_batch(resample_stream_to_tokens(s)[0]) for s, _e in adapter.iter_subjects()]
    stage3 = _install_ortho_basis_and_build_stage3(model, subjects[2])
    preset = MonitorRegimePreset(
        name="test_ema",
        dt_nominal_sec=60.0,
        skip_initial_sec=0.0,
        t_cal_sec=23 * 60.0,
        window_sec=6 * 60.0,
        stride_sec=60.0,
        ttt_batch_size=4,
        max_rank_cap=2,
        k_persist=2,
    )

    # Стабильный негативный контроль -> p_smooth > 0.25 -> медленный EMA-сдвиг ref к work.
    mon_stable = OnlineAttractorMonitor(
        model=model,
        stage3=stage3,
        preset=preset,
        mode="full",
        fixed_rank_override=2,
        lr_online=0.1,
        tau_ref_sec=3_888_000.0,
        ref_update_p_thresh=0.25,
    )
    stable_batch = subjects[2]
    outs_before_mon = [
        mon_stable.step(TokenBatch(**{k: getattr(stable_batch, k)[i] for k in stable_batch.__dataclass_fields__}))
        for i in range(25)
    ]
    assert outs_before_mon[-1].is_calibrated
    assert mon_stable.ref_fast_states is not None
    ref_snap = mon_stable.ref_fast_states[0].U1.clone()
    saw_high_p = False
    for idx in range(25, 36):
        step_tok = TokenBatch(**{k: getattr(stable_batch, k)[idx] for k in stable_batch.__dataclass_fields__})
        out = mon_stable.step(step_tok)
        if out.p_smooth > 0.25:
            saw_high_p = True
    assert saw_high_p
    diff_ema = float((mon_stable.ref_fast_states[0].U1 - ref_snap).abs().max().item())
    assert diff_ema > 0.0
    assert diff_ema < 1e-2

    # При низком p_smooth <= 0.25 EMA строго заблокирован.
    mon_blocked = OnlineAttractorMonitor(
        model=model,
        stage3=stage3,
        preset=preset,
        mode="full",
        fixed_rank_override=2,
        lr_online=0.1,
        tau_ref_sec=3_888_000.0,
        ref_update_p_thresh=0.25,
    )
    for idx in range(25):
        step_tok = TokenBatch(**{k: getattr(stable_batch, k)[idx] for k in stable_batch.__dataclass_fields__})
        mon_blocked.step(step_tok)
    assert mon_blocked.ref_fast_states is not None and mon_blocked.work_fast_states is not None
    ref_fixed = mon_blocked.ref_fast_states[0].U1.clone()
    mon_blocked._work_fast_states = (
        LoRAFastState(
            U1=mon_blocked.work_fast_states[0].U1 + 0.5,
            V1=mon_blocked.work_fast_states[0].V1,
            U2=mon_blocked.work_fast_states[0].U2,
            V2=mon_blocked.work_fast_states[0].V2,
            U1_init=mon_blocked.work_fast_states[0].U1_init,
            V1_init=mon_blocked.work_fast_states[0].V1_init,
            U2_init=mon_blocked.work_fast_states[0].U2_init,
            V2_init=mon_blocked.work_fast_states[0].V2_init,
            active_rank=mon_blocked.work_fast_states[0].active_rank,
        ),
        mon_blocked.work_fast_states[1],
    )
    mon_blocked._maybe_ema_update_ref(dt_elapsed_sec=60.0, p_smooth=0.20)
    assert torch.equal(mon_blocked.ref_fast_states[0].U1, ref_fixed)


def test_ftle_max_history_deque_and_validation() -> None:
    """Проверяет режимы max_history > 0 (deque + срез window_len) и валидацию."""
    from medaittt.monitor import OneStepFDFTLE

    with pytest.raises(ValueError):
        OneStepFDFTLE(max_history=-1)
    with pytest.raises(ValueError):
        OneStepFDFTLE(max_history=True)  # type: ignore[arg-type]

    torch.manual_seed(3)
    model = MedAITTTModel(ModelConfig.tiny())
    tracker = OneStepFDFTLE(eps=1e-3, seed=0, max_history=3)
    flat = _make_flat_batch(seq_len=6, dt_sec=10.0)
    init_states = model.init_fast_states()
    carry = model.init_carry(batch_size=1, device=torch.device("cpu"))
    for idx in range(5):
        step_tok = TokenBatch(**{k: getattr(flat, k)[idx].unsqueeze(0) for k in flat.__dataclass_fields__})
        _ = tracker.step(
            model,
            carry.flatten_states(),
            carry.prev_x_enc,
            step_tok.u_exo,
            step_tok.dt_sec,
            init_states,
        )
    assert len(tracker._log_sigmas) == 3
    assert len(tracker._dts) == 3
    assert math.isfinite(tracker.estimate_ftle())
    assert math.isfinite(tracker.estimate_ftle(window_len=2))


def test_online_monitor_boiling_frog_full_vs_ungated() -> None:
    """Эксперимент «Лягушка в кипятке»: заморозка вентиля, тревога, дрейф эталона и пик tilde_s.

    Короткий претрейн (Stage 1 + Stage 2 с ``k_inner=2``) проводится на популяции с
    разными уровнями равновесия ``x*`` и скоростями релаксации ``mu``. На тестовом
    субъекте из ``SyntheticBifurcationAdapter`` после Фазы I добавлен плавный
    предкризисный сдвиг равновесия аттрактора ``delta_x*(t)`` (нормальная форма
    седлоузловой бифуркации). Все метрики оцениваются строго при ``t < event_time_sec``.
    """
    torch.manual_seed(42)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg)

    # Популяция стационарных режимов с разными уровнями равновесия и релаксацией mu.
    population: list[TokenBatch] = []
    for idx, (mu, level) in enumerate([(0.15, -1.5), (0.35, -0.5), (0.55, 0.0), (0.75, 0.8), (0.85, 1.5)]):
        ad = SyntheticBifurcationAdapter(
            n_subjects=4,
            n_tokens=40,
            cal_tokens=13,
            dt_sec=60.0,
            mu_stable=mu,
            mu_critical=mu * 0.99,
            sigma_noise=0.25,
            circadian_amp=0.1,
            impulse_amp=0.35,
            impulse_prob=0.02,
            seed=900 + idx * 31,
        )
        for s_idx, (stream, _events) in enumerate(ad.iter_subjects()):
            if s_idx == 2:
                tok = _tokens_np_to_batch(resample_stream_to_tokens(stream)[0])
                population.append(
                    TokenBatch(
                        **{
                            k: (v + level if k == "x_num" else v)
                            for k, v in ((f, getattr(tok, f)) for f in tok.__dataclass_fields__)
                        }
                    )
                )

    eval_adapter = SyntheticBifurcationAdapter(
        n_subjects=4,
        n_tokens=72,
        cal_tokens=24,
        dt_sec=60.0,
        mu_stable=0.85,
        mu_critical=0.02,
        sigma_noise=0.25,
        circadian_amp=0.1,
        impulse_amp=0.35,
        impulse_prob=0.02,
        seed=123,
    )
    deconv_stream, deconv_events = next(eval_adapter.iter_subjects())
    raw_deconv = _tokens_np_to_batch(resample_stream_to_tokens(deconv_stream)[0])
    # Плавный предкризисный сдвиг равновесия x*(t) после Фазы I (седлоузловая бифуркация).
    n_tok = int(raw_deconv.x_num.shape[0])
    eq_drift = torch.zeros((n_tok, 1), dtype=torch.float32)
    eq_drift[24:] = torch.linspace(0.0, 1.5, n_tok - 24).unsqueeze(1)
    deconv_subject = TokenBatch(
        **{
            k: (v + eq_drift if k == "x_num" else v)
            for k, v in ((f, getattr(raw_deconv, f)) for f in raw_deconv.__dataclass_fields__)
        }
    )
    event_time_sec = float(deconv_events[0].event_time_sec)

    # Батчевый претрейн B=5 на коротких окнах ускоряет Stage 1/Stage 2 в ~3x на CPU.
    population_batch = stack_token_batches(population)
    cal_batch = TokenBatch(**{k: getattr(population_batch, k)[:, :18] for k in population_batch.__dataclass_fields__})
    eval_batch = TokenBatch(**{k: getattr(population_batch, k)[:, 20:38] for k in population_batch.__dataclass_fields__})

    opt1 = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=0.0)
    for _step_idx in range(6):
        run_stage1_step(
            model,
            population_batch,
            opt1,
            modality_dropout_p=0.0,
            lambda_vic=0.5,
            lambda_aux=0.5,
        )

    stage3 = _install_ortho_basis_and_build_stage3(model, population[2], basis_scale=0.1)
    log_eta = torch.nn.Parameter(torch.full((2,), -1.5))
    opt2 = build_stage2_optimizer(model, log_eta, lr=8e-3, weight_decay=0.0)
    for _step_idx in range(4):
        run_stage2_bilevel_step(
            model,
            cal_batch,
            eval_batch,
            opt2,
            log_eta,
            k_inner=2,
            max_frob_radius=3.0,
        )

    preset = MonitorRegimePreset(
        name="synthetic_bifurcation",
        dt_nominal_sec=60.0,
        skip_initial_sec=0.0,
        t_cal_sec=23 * 60.0,
        window_sec=10 * 60.0,
        stride_sec=4 * 60.0,
        ttt_batch_size=4,
        max_rank_cap=4,
        k_persist=2,
    )
    mon_full = OnlineAttractorMonitor(
        model=model,
        stage3=stage3,
        preset=preset,
        mode="full",
        fixed_rank_override=4,
        lr_cal=0.02,
        lr_online=0.8,
        gamma_ewc=0.0,
        max_frob_radius=3.0,
    )
    mon_ungated = OnlineAttractorMonitor(
        model=model,
        stage3=stage3,
        preset=preset,
        mode="ungated",
        fixed_rank_override=4,
        lr_cal=0.02,
        lr_online=0.8,
        gamma_ewc=0.0,
        max_frob_radius=3.0,
    )

    outs_full = mon_full.run_subject(deconv_subject)
    outs_ungated = mon_ungated.run_subject(deconv_subject)
    # Строго исключаем граничный шаг t == event_time_sec из предсобытийных метрик.
    mon_full_steps = [
        out for out in outs_full if out.phase == "monitoring" and out.t_sec < event_time_sec
    ]
    mon_ungated_steps = [
        out for out in outs_ungated if out.phase == "monitoring" and out.t_sec < event_time_sec
    ]
    assert len(mon_full_steps) > 0 and len(mon_ungated_steps) == len(mon_full_steps)

    # 1) В режиме full вентиль закрывается < 0.1 и тревога срабатывает строго до события.
    min_gate_full = min(out.gate_g for out in mon_full_steps)
    first_alarm_t = next((out.t_sec for out in mon_full_steps if out.alarm), None)
    assert min_gate_full < 0.1, f"Ожидалось закрытие вентиля g_gate < 0.1, получено: {min_gate_full:.4f}"
    assert first_alarm_t is not None and first_alarm_t < event_time_sec

    # 2) В режиме ungated вентиль всегда 1.0, а эталон совпадает с рабочими весами и уползает >10x дальше.
    assert all(out.gate_g == 1.0 for out in mon_ungated_steps)
    assert mon_full.ref_fast_states is not None
    assert mon_ungated.ref_fast_states is not None and mon_ungated.work_fast_states is not None
    for s_ref, s_work in zip(mon_ungated.ref_fast_states, mon_ungated.work_fast_states):
        assert torch.equal(s_ref.U1, s_work.U1)
    ref_delta_full = mon_full.ref_fast_states[0].delta_norm()
    ref_delta_ungated = mon_ungated.ref_fast_states[0].delta_norm()
    assert ref_delta_full < 0.1
    assert ref_delta_ungated > ref_delta_full * 10.0

    # 3) В режиме full предсобытийный пиковый tilde_s строго выше, чем в ungated.
    peak_tilde_full = max(out.tilde_s for out in mon_full_steps)
    peak_tilde_ungated = max(out.tilde_s for out in mon_ungated_steps)
    assert math.isfinite(peak_tilde_full) and math.isfinite(peak_tilde_ungated)
    assert peak_tilde_full > peak_tilde_ungated
