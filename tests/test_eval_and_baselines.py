"""Тесты оценки FROC, цензурирования, бейзлайнов, CinC 2019 Utility и Auricle probe (Task 9)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from sklearn.model_selection import GroupKFold

from medaittt.config import ModelConfig, MonitorRegimePreset
from medaittt.eval import (
    BenchmarkSuiteRunner,
    CohortBenchmarkMetrics,
    HR_CHANNEL_INDEX,
    NEWS2_CHANNEL_MAPS,
    News2Baseline,
    NightSignalBaseline,
    RHR_CHANNEL_INDEX,
    SchefferClassicalCSDBaseline,
    SubjectEvalTrace,
    SupervisedOutOfDomainBaseline,
    compute_cinc2019_utility_score,
    evaluate_cohort_traces,
    resolve_channel_index,
    run_auricle_linear_probe,
)
from medaittt.eval.benchmark import (
    _aggregate_flr_samples,
    _compute_cal_end_sec,
    _monitor_outputs_to_trace,
    _slice_holdout_batch,
)
from medaittt.monitor.online import MonitorStepOutput, OnlineAttractorMonitor
from medaittt.model.backbone import MedAITTTModel
from medaittt.model.ettt import LoRAFastState
from medaittt.shards import (
    ClinicalEventRecord,
    EXO_DIM,
    EXO_MASK_DIM,
    NUM_CHANNELS,
    TOKEN_DTYPE,
    TokenBatch,
    TokenShardWriter,
    WAVE_CHANNELS,
    WAVE_SAMPLES,
    write_events_parquet,
)
from medaittt.train.stages import LayerSVDBasis, Stage3Artifacts


def _make_trace(
    subject_id: str,
    timestamps: list[float],
    scores_tilde_s: list[float],
    p_values: list[float],
    cal_end_sec: float,
    *,
    csd_ftle: list[float] | None = None,
    csd_autocorr: list[float] | None = None,
) -> SubjectEvalTrace:
    """Формирует ``SubjectEvalTrace`` с дефолтными рядами CSD той же длины."""
    length = len(timestamps)
    return SubjectEvalTrace(
        subject_id=subject_id,
        timestamps=np.asarray(timestamps, dtype=np.float64),
        scores_tilde_s=np.asarray(scores_tilde_s, dtype=np.float64),
        p_values=np.asarray(p_values, dtype=np.float64),
        csd_ftle=(
            np.zeros(length, dtype=np.float64)
            if csd_ftle is None
            else np.asarray(csd_ftle, dtype=np.float64)
        ),
        csd_autocorr=(
            np.zeros(length, dtype=np.float64)
            if csd_autocorr is None
            else np.asarray(csd_autocorr, dtype=np.float64)
        ),
        cal_end_sec=float(cal_end_sec),
    )


def _make_token_batch(
    t_sec: np.ndarray,
    x_num: np.ndarray,
    m_num: np.ndarray | None = None,
) -> TokenBatch:
    """Строит валидный ``TokenBatch`` формы ``(L, ...)`` из массивов NumPy."""
    length = int(t_sec.shape[0])
    dt = np.diff(t_sec, prepend=t_sec[0] - (t_sec[1] - t_sec[0] if length > 1 else 60.0))
    dt = np.maximum(dt, 1.0).astype(np.float32)
    mask = np.isfinite(x_num).astype(np.float32) if m_num is None else m_num.astype(np.float32)
    x_clean = np.where(mask > 0.5, x_num, 0.0).astype(np.float32)
    return TokenBatch(
        t_sec=torch.from_numpy(t_sec.astype(np.float64)),
        dt_sec=torch.from_numpy(dt),
        x_num=torch.from_numpy(x_clean),
        m_num=torch.from_numpy(mask),
        delta_num=torch.zeros((length, NUM_CHANNELS), dtype=torch.float32),
        sqi=torch.ones((length,), dtype=torch.float32),
        u_exo=torch.zeros((length, EXO_DIM), dtype=torch.float32),
        m_exo=torch.ones((length, EXO_MASK_DIM), dtype=torch.float32),
        x_wave=torch.zeros((length, WAVE_CHANNELS, WAVE_SAMPLES), dtype=torch.float32),
        m_wave=torch.zeros((length,), dtype=torch.float32),
        valid_mask=torch.ones((length,), dtype=torch.bool),
    )


def _make_structured_tokens(t_sec: np.ndarray, x_num: np.ndarray) -> np.ndarray:
    """Строит структурированный массив ``TOKEN_DTYPE`` для записи в шард."""
    length = int(t_sec.shape[0])
    tokens = np.zeros(length, dtype=TOKEN_DTYPE)
    tokens["t_sec"] = t_sec.astype(np.float64)
    dt = np.diff(t_sec, prepend=t_sec[0] - (t_sec[1] - t_sec[0] if length > 1 else 60.0))
    tokens["dt_sec"] = np.maximum(dt, 1.0).astype(np.float32)
    mask = np.isfinite(x_num).astype(np.float32)
    tokens["x_num"] = np.where(mask > 0.5, x_num, 0.0).astype(np.float32)
    tokens["m_num"] = mask
    tokens["delta_num"] = 0.0
    tokens["sqi"] = 1.0
    tokens["u_exo"] = 0.0
    tokens["m_exo"] = 1.0
    tokens["wave_offset"] = -1
    return tokens


def _build_tiny_model_and_stage3(seed: int = 123) -> tuple[MedAITTTModel, Stage3Artifacts]:
    """Создаёт ``MedAITTTModel(tiny)`` с установленным ортогональным базисом и ``Stage3Artifacts``."""
    torch.manual_seed(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cfg = ModelConfig.tiny()
    model = MedAITTTModel(cfg)
    bases: list[LayerSVDBasis] = []
    fishers: list[LoRAFastState] = []
    for block in model.ettt_layers:
        h, d, r = block.ttt_mlp_hidden, block.d_model, block.lora_max_rank
        u1, _ = torch.linalg.qr(torch.randn((h, r), generator=gen), mode="reduced")
        v1, _ = torch.linalg.qr(torch.randn((d, r), generator=gen), mode="reduced")
        u2, _ = torch.linalg.qr(torch.randn((d, r), generator=gen), mode="reduced")
        v2, _ = torch.linalg.qr(torch.randn((h, r), generator=gen), mode="reduced")
        u1_s, v1_s, u2_s, v2_s = u1 * 0.05, v1 * 0.05, u2 * 0.05, v2 * 0.05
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
                U1=torch.ones((h, r), dtype=torch.float32),
                V1=torch.ones((d, r), dtype=torch.float32),
                U2=torch.ones((d, r), dtype=torch.float32),
                V2=torch.ones((h, r), dtype=torch.float32),
                U1_init=torch.zeros((h, r), dtype=torch.float32),
                V1_init=torch.zeros((d, r), dtype=torch.float32),
                U2_init=torch.zeros((d, r), dtype=torch.float32),
                V2_init=torch.zeros((h, r), dtype=torch.float32),
                active_rank=r,
            )
        )
    t_anc = np.arange(8, dtype=np.float64) * 60.0
    x_anc = np.random.default_rng(seed).normal(0.0, 0.5, size=(8, NUM_CHANNELS)).astype(np.float32)
    anc = _make_token_batch(t_anc, x_anc)
    anc_b = TokenBatch(**{k: getattr(anc, k).unsqueeze(0) for k in anc.__dataclass_fields__})
    stage3 = Stage3Artifacts(
        svd_bases=(bases[0], bases[1]),
        fisher_diags=(fishers[0], fishers[1]),
        engram_kappa_bits={1: 0.05, 2: 0.05, 4: 0.05, 8: 0.05, 16: 0.05},
        anchor_segments=anc_b,
        config_fingerprint=cfg.fingerprint(),
        n_segments=1,
    )
    return model, stage3


def test_vasopressor_censoring_blocks_post_intervention_alarm() -> None:
    """Тревога после censor_time_sec=2900 не засчитывается как детекция события в t=3600."""
    ts = [0.0, 1800.0, 2400.0, 2700.0, 3000.0, 3300.0, 3600.0]
    censored_pos = _make_trace(
        "p_censored",
        timestamps=ts,
        scores_tilde_s=[0.0, 0.0, 0.1, 0.2, 12.0, 14.0, 15.0],
        p_values=[1.0, 1.0, 0.8, 0.7, 0.001, 0.001, 0.001],
        cal_end_sec=1800.0,
    )
    control = _make_trace(
        "c_clean",
        timestamps=[0.0, 1800.0, 88200.0],
        scores_tilde_s=[0.0, 0.1, 0.2],
        p_values=[1.0, 0.9, 0.8],
        cal_end_sec=1800.0,
    )
    events = [
        ClinicalEventRecord(
            subject_id="p_censored",
            event_time_sec=3600.0,
            event_type="hypotension",
            censor_time_sec=2900.0,
        )
    ]

    metrics = evaluate_cohort_traces([censored_pos, control], events, k_persist=1, per_operation_mode=True)
    assert isinstance(metrics, CohortBenchmarkMetrics)
    assert metrics.zero_threshold_sensitivity == 0.0
    assert metrics.zero_threshold_far_per_day == 0.0
    assert metrics.sensitivity_at_target_far[0.05] == 0.0
    assert metrics.sensitivity_at_target_far[0.10] == 0.0
    assert metrics.cold_start_excluded_ratio == 0.0
    assert metrics.cinc2019_utility is None

    # Та же тревога до цензурирования (в t=2400, 2700 < 2900) обязана засчитываться.
    early_pos = _make_trace(
        "p_early",
        timestamps=ts,
        scores_tilde_s=[0.0, 0.0, 10.0, 11.0, 0.0, 0.0, 0.0],
        p_values=[1.0, 1.0, 0.005, 0.005, 1.0, 1.0, 1.0],
        cal_end_sec=1800.0,
    )
    events_early = [
        ClinicalEventRecord(
            subject_id="p_early",
            event_time_sec=3600.0,
            event_type="hypotension",
            censor_time_sec=2900.0,
        )
    ]
    m_early = evaluate_cohort_traces([early_pos, control], events_early, k_persist=2, per_operation_mode=True)
    assert math.isclose(m_early.zero_threshold_sensitivity, 1.0)
    assert math.isclose(m_early.sensitivity_at_target_far[0.05], 1.0)
    assert math.isclose(m_early.lead_time_median_sec, 900.0)


def test_cold_start_exclusion_and_froc_lead_time_wilcoxon() -> None:
    """Субъекты с min(event, censor) <= cal_end_sec исключаются из чувствительности и FAR."""
    # Холодный старт по событию (1000 <= 1800) и по цензурированию (1500 <= 1800).
    cs_event = _make_trace(
        "cs_ev",
        timestamps=[0.0, 1000.0, 2400.0],
        scores_tilde_s=[0.0, 10.0, 10.0],
        p_values=[1.0, 0.001, 0.001],
        cal_end_sec=1800.0,
    )
    cs_censor = _make_trace(
        "cs_cen",
        timestamps=[0.0, 1500.0, 88200.0],
        scores_tilde_s=[0.0, 10.0, 10.0],
        p_values=[1.0, 0.001, 0.001],
        cal_end_sec=1800.0,
    )
    # Два валидных позитива с разными lead time (1200 с и 600 с) и растущим CSD.
    pos_1 = _make_trace(
        "pos_1",
        timestamps=[0.0, 1800.0, 2100.0, 2400.0, 3000.0, 3600.0],
        scores_tilde_s=[0.0, 0.2, 5.0, 6.0, 7.0, 8.0],
        p_values=[1.0, 0.8, 0.002, 0.002, 0.001, 0.001],
        cal_end_sec=1800.0,
        csd_ftle=[-1.0, -0.9, -0.6, -0.4, -0.2, -0.1],
        csd_autocorr=[0.1, 0.2, 0.4, 0.6, 0.8, 0.9],
    )
    pos_2 = _make_trace(
        "pos_2",
        timestamps=[0.0, 1800.0, 2400.0, 2700.0, 3000.0, 3600.0],
        scores_tilde_s=[0.0, 0.2, 0.4, 4.5, 5.5, 6.5],
        p_values=[1.0, 0.9, 0.5, 0.004, 0.003, 0.002],
        cal_end_sec=1800.0,
        csd_ftle=[-1.0, -0.8, -0.7, -0.5, -0.3, -0.1],
        csd_autocorr=[0.1, 0.2, 0.3, 0.5, 0.7, 0.85],
    )
    # Два валидных контроля без тревог и с падающим CSD (по 10 суток каждый -> 20 пациенто-дней).
    neg_1 = _make_trace(
        "neg_1",
        timestamps=[0.0, 1800.0, 200000.0, 400000.0, 865800.0],
        scores_tilde_s=[0.0, 0.1, 0.2, 0.3, 0.2],
        p_values=[1.0, 0.9, 0.8, 0.7, 0.8],
        cal_end_sec=1800.0,
        csd_ftle=[-0.5, -0.6, -0.7, -0.8, -0.9],
        csd_autocorr=[0.8, 0.6, 0.5, 0.3, 0.2],
    )
    neg_2 = _make_trace(
        "neg_2",
        timestamps=[0.0, 1800.0, 200000.0, 400000.0, 865800.0],
        scores_tilde_s=[0.0, 0.1, 0.15, 0.25, 0.2],
        p_values=[1.0, 0.9, 0.85, 0.75, 0.8],
        cal_end_sec=1800.0,
        csd_ftle=[-0.5, -0.55, -0.65, -0.75, -0.95],
        csd_autocorr=[0.7, 0.6, 0.4, 0.3, 0.1],
    )
    events = [
        ClinicalEventRecord("cs_ev", event_time_sec=1000.0, event_type="hypotension"),
        ClinicalEventRecord("cs_cen", event_time_sec=5000.0, event_type="vasopressor_censor", censor_time_sec=1500.0),
        ClinicalEventRecord("pos_1", event_time_sec=3600.0, event_type="hypotension"),
        ClinicalEventRecord("pos_2", event_time_sec=3600.0, event_type="hypotension"),
    ]

    metrics = evaluate_cohort_traces(
        [cs_event, cs_censor, pos_1, pos_2, neg_1, neg_2],
        events,
        k_persist=2,
        target_fars_per_day=(0.05, 0.10),
    )
    assert math.isclose(metrics.cold_start_excluded_ratio, 2.0 / 6.0)
    assert math.isclose(metrics.zero_threshold_sensitivity, 1.0)
    assert math.isclose(metrics.zero_threshold_far_per_day, 0.0)
    assert math.isclose(metrics.sensitivity_at_target_far[0.05], 1.0)
    assert math.isclose(metrics.lead_time_median_sec, 900.0)
    assert math.isclose(metrics.lead_time_iqr_sec, 300.0)
    assert metrics.wilcoxon_csd_pvalue is not None
    assert 0.0 <= metrics.wilcoxon_csd_pvalue <= 1.0


def test_degenerate_cohorts_return_explicit_zeros_and_none() -> None:
    """Пустые когорты, только события и только контроли не вызывают ZeroDivisionError/NaN."""
    empty = evaluate_cohort_traces([], [], k_persist=2)
    assert empty.cold_start_excluded_ratio == 0.0
    assert empty.zero_threshold_sensitivity == 0.0
    assert empty.zero_threshold_far_per_day == 0.0
    assert empty.sensitivity_at_target_far == {0.05: 0.0, 0.10: 0.0}
    assert empty.wilcoxon_csd_pvalue is None

    pos_only = _make_trace("p", [0.0, 100.0, 200.0], [0.0, 1.0, 2.0], [1.0, 0.001, 0.001], 0.0)
    m_pos = evaluate_cohort_traces([pos_only], [ClinicalEventRecord("p", 500.0, "event")], k_persist=1)
    assert m_pos.zero_threshold_sensitivity == 1.0
    assert m_pos.zero_threshold_far_per_day == 0.0
    assert m_pos.sensitivity_at_target_far[0.05] == 0.0
    assert m_pos.wilcoxon_csd_pvalue is None

    neg_only = _make_trace("n", [0.0, 100.0, 200.0], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 0.0)
    m_neg = evaluate_cohort_traces([neg_only], [], k_persist=1)
    assert m_neg.zero_threshold_sensitivity == 0.0
    assert m_neg.zero_threshold_far_per_day == 0.0
    assert m_neg.lead_time_median_sec == 0.0
    assert m_neg.lead_time_iqr_sec == 0.0
    assert m_neg.wilcoxon_csd_pvalue is None


def test_cinc2019_utility_boundary_rewards_and_normalization() -> None:
    """Проверяет официальные кусочно-линейные награды PhysioNet/CinC 2019 и защиту u_opt==u_inact."""
    h = 3600.0
    t_sepsis = 20.0 * h
    ts = [t_sepsis - 13.0 * h, t_sepsis - 12.0 * h, t_sepsis - 6.0 * h, t_sepsis - 1.5 * h, t_sepsis + 3.0 * h, t_sepsis + 4.0 * h]
    pos_trace = _make_trace("s1", ts, [0.0] * 6, [1.0] * 6, cal_end_sec=-1e9)
    neg_trace = _make_trace("n1", [0.0, h], [0.0, 0.0], [1.0, 1.0], cal_end_sec=-1e9)
    events = [ClinicalEventRecord("s1", event_time_sec=t_sepsis, event_type="sepsis_onset")]

    # Оптимальная стратегия: 1 строго в [-12ч, +3ч], 0 вне его и на контроле -> utility = 1.0.
    u_opt = compute_cinc2019_utility_score(
        [pos_trace, neg_trace],
        events,
        predictions_by_subject={"s1": np.array([0, 1, 1, 1, 1, 0]), "n1": np.array([0, 0])},
    )
    assert math.isclose(u_opt, 1.0, rel_tol=1e-9)

    # Бездействие (все 0) -> utility = 0.0.
    u_zero = compute_cinc2019_utility_score(
        [pos_trace, neg_trace],
        events,
        predictions_by_subject={"s1": np.zeros(6), "n1": np.zeros(2)},
    )
    assert math.isclose(u_zero, 0.0, abs_tol=1e-12)

    # Точная проверка штрафа -0.05 на -13ч, 0 на -12ч, +1.0 на -6ч, -1.0 за FN на -1.5ч, -2.0 за FN на +3ч.
    # u_obs = (-0.05) + 0.0 + 1.0 + (-1.0) + (-2.0) + 0.0 + (-0.05) + 0.0 = -2.10
    # u_inaction = 0.0 + 0.0 + 0.0 + (-1.0) + (-2.0) + 0.0 + 0.0 + 0.0 = -3.00
    # u_optimal = 0.0 + 0.0 + 1.0 + 0.5 + 0.0 + 0.0 + 0.0 + 0.0 = 1.50
    u_mix = compute_cinc2019_utility_score(
        [pos_trace, neg_trace],
        events,
        predictions_by_subject={"s1": np.array([1, 1, 1, 0, 0, 1]), "n1": np.array([1, 0])},
    )
    expected = (-2.10 - (-3.00)) / (1.50 - (-3.00))
    assert math.isclose(u_mix, expected, rel_tol=1e-9)

    # При отсутствии сепсиса u_optimal == u_inaction == 0.0 -> явный 0.0 без ZeroDivisionError.
    assert compute_cinc2019_utility_score([neg_trace], [], predictions_by_subject={"n1": np.array([1, 0])}) == 0.0


def test_four_clinical_baselines_unified_trace_contract() -> None:
    """Все 4 бейзлайна возвращают валидный ``SubjectEvalTrace`` и реагируют на ухудшение."""
    rng = np.random.default_rng(7)
    preset = MonitorRegimePreset(
        name="test_base",
        dt_nominal_sec=3600.0,
        skip_initial_sec=0.0,
        t_cal_sec=12.0 * 3600.0,
        window_sec=6.0 * 3600.0,
        stride_sec=3600.0,
        ttt_batch_size=4,
        max_rank_cap=2,
        k_persist=2,
    )
    length = 40
    t_sec = np.arange(length, dtype=np.float64) * 3600.0
    # CinC 2019 схема: (HR, O2Sat, Temp, SBP, MAP, DBP, Resp, unused)
    x_num = np.zeros((length, NUM_CHANNELS), dtype=np.float32)
    x_num[:, 0] = 72.0 + rng.normal(0.0, 1.0, size=length)
    x_num[:, 1] = 98.0
    x_num[:, 2] = 36.8
    x_num[:, 3] = 120.0
    x_num[:, 4] = 85.0
    x_num[:, 5] = 70.0
    x_num[:, 6] = 14.0
    # Имитация декомпенсации на хвосте.
    x_num[24:, 0] = 128.0 + rng.normal(0.0, 8.0, size=length - 24)
    x_num[24:, 1] = 89.0
    x_num[24:, 2] = 39.5
    x_num[24:, 3] = 85.0
    x_num[24:, 6] = 28.0
    batch = _make_token_batch(t_sec, x_num)

    # 1. NEWS2
    tr_news = News2Baseline().predict_subject(batch, "p1", preset)
    assert isinstance(tr_news, SubjectEvalTrace)
    assert tr_news.timestamps.shape == (length,)
    assert np.all(np.isfinite(tr_news.scores_tilde_s))
    assert float(tr_news.scores_tilde_s[30]) > float(tr_news.scores_tilde_s[5])
    assert float(tr_news.p_values[30]) <= 0.01

    # 2. NightSignal
    tr_ns = NightSignalBaseline(rhr_channel_idx=0).predict_subject(batch, "p1", preset)
    assert tr_ns.scores_tilde_s.shape == (length,)
    assert float(tr_ns.scores_tilde_s[30]) > float(tr_ns.scores_tilde_s[5]) + 10.0
    assert float(tr_ns.p_values[30]) <= 0.01

    # 3. Classical CSD (Scheffer AR(1) + Var)
    ar_vals = np.zeros(length, dtype=np.float64)
    for idx in range(1, length):
        rho = 0.1 if idx < 18 else 0.92
        sigma = 0.3 if idx < 18 else 3.0
        ar_vals[idx] = rho * ar_vals[idx - 1] + rng.normal(0.0, sigma)
    x_csd = x_num.copy()
    x_csd[:, 0] = (72.0 + ar_vals).astype(np.float32)
    tr_csd = SchefferClassicalCSDBaseline(hr_channel_idx=0).predict_subject(
        _make_token_batch(t_sec, x_csd), "p1", preset
    )
    assert tr_csd.csd_autocorr.shape == (length,)
    assert np.all(np.isfinite(tr_csd.scores_tilde_s))
    assert float(np.max(tr_csd.scores_tilde_s[24:])) > float(np.median(tr_csd.scores_tilde_s[:13]))

    # 4. Supervised Out-of-Domain LightGBM (клиника A -> клиника B) + защита от 1 класса.
    sup = SupervisedOutOfDomainBaseline(horizon_sec=6.0 * 3600.0)
    x_neg = np.zeros((length, NUM_CHANNELS), dtype=np.float32)
    x_neg[:, 0] = 72.0 + rng.normal(0.0, 1.0, size=length)
    x_neg[:, 1] = 98.0
    x_neg[:, 2] = 36.8
    x_neg[:, 3] = 120.0
    x_neg[:, 6] = 14.0
    train_batches = {"a_pos": batch, "a_neg": _make_token_batch(t_sec, x_neg)}
    train_events = [ClinicalEventRecord("a_pos", event_time_sec=30.0 * 3600.0, event_type="sepsis_onset")]
    sup.fit(train_batches, train_events, preset)
    tr_sup_pos = sup.predict_subject(batch, "b_pos", preset)
    tr_sup_neg = sup.predict_subject(_make_token_batch(t_sec, x_neg), "b_neg", preset)
    assert np.all(np.isfinite(tr_sup_pos.scores_tilde_s))
    assert np.all((tr_sup_pos.p_values >= 0.0) & (tr_sup_pos.p_values <= 1.0))
    assert float(tr_sup_pos.scores_tilde_s[28]) > float(tr_sup_neg.scores_tilde_s[28])

    sup_one_class = SupervisedOutOfDomainBaseline()
    sup_one_class.fit({"only_neg": _make_token_batch(t_sec, x_neg)}, [], preset)
    tr_one = sup_one_class.predict_subject(_make_token_batch(t_sec, x_neg), "b_neg", preset)
    assert np.all(np.isfinite(tr_one.scores_tilde_s))


def test_auricle_linear_probe_group_kfold_no_leakage_and_edge_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет отсутствие пересечения ``subject_id`` в ``GroupKFold`` и устойчивость к 1 классу."""
    rng = np.random.default_rng(17)
    shard_dir = tmp_path / "auricle"
    n_subjects = 10
    n_tok = 6
    hemo_rows: dict[str, list[Any]] = {
        "subject_id": [],
        "t_sec": [],
        "SV": [],
        "CO": [],
        "SVR": [],
        "hf_label": [],
    }
    with TokenShardWriter(shard_dir, dataset_id="auricle") as writer:
        for s_idx in range(n_subjects):
            sid = f"au_{s_idx:02d}"
            hf_val = int(s_idx >= 5)
            base_shift = 2.0 * hf_val + 0.1 * s_idx
            t_sec = np.arange(n_tok, dtype=np.float64) * 10.0
            x_num = rng.normal(base_shift, 0.2, size=(n_tok, NUM_CHANNELS)).astype(np.float32)
            writer.append_subject(sid, _make_structured_tokens(t_sec, x_num))
            for step in range(n_tok):
                hemo_rows["subject_id"].append(sid)
                hemo_rows["t_sec"].append(float(t_sec[step]))
                hemo_rows["SV"].append(60.0 + 10.0 * base_shift + 0.2 * step)
                hemo_rows["CO"].append(4.0 + 0.8 * base_shift + 0.05 * step)
                hemo_rows["SVR"].append(1200.0 - 80.0 * base_shift)
                hemo_rows["hf_label"].append(hf_val)
        writer.finalize()

    hemo_schema = pa.schema(
        [
            pa.field("subject_id", pa.string(), nullable=False),
            pa.field("t_sec", pa.float64(), nullable=False),
            pa.field("SV", pa.float64(), nullable=True),
            pa.field("CO", pa.float64(), nullable=True),
            pa.field("SVR", pa.float64(), nullable=True),
            pa.field("hf_label", pa.int64(), nullable=True),
        ]
    )
    pq.write_table(pa.table(hemo_rows, schema=hemo_schema), shard_dir / "hemodynamics.parquet")

    # Перехватываем все разбиения GroupKFold, чтобы строго доказать отсутствие пересечения субъектов.
    observed_overlaps: list[int] = []
    orig_split = GroupKFold.split

    def _spy_split(self: GroupKFold, X: Any, y: Any = None, groups: Any = None) -> Any:
        groups_arr = np.asarray(groups)
        for tr_idx, va_idx in orig_split(self, X, y, groups):
            tr_set = set(groups_arr[tr_idx].tolist())
            va_set = set(groups_arr[va_idx].tolist())
            observed_overlaps.append(len(tr_set & va_set))
            yield tr_idx, va_idx

    monkeypatch.setattr(GroupKFold, "split", _spy_split)

    torch.manual_seed(17)
    model = MedAITTTModel(ModelConfig.tiny())
    metrics = run_auricle_linear_probe(model, shard_dir, n_splits=5)

    assert len(observed_overlaps) > 0
    assert all(overlap == 0 for overlap in observed_overlaps)
    expected_keys = {"SV_r2", "SV_r", "CO_r2", "CO_r", "SVR_r2", "SVR_r", "hf_auroc"}
    assert expected_keys.issubset(metrics.keys())
    for key in expected_keys:
        assert math.isfinite(metrics[key]), f"Неконечная метрика {key}: {metrics[key]}"
    assert 0.0 <= metrics["hf_auroc"] <= 1.0

    # Проверка одного класса hf_label и нулевой дисперсии SV -> явные 0.0 без ошибок.
    edge_dir = tmp_path / "auricle_edge"
    with TokenShardWriter(edge_dir, dataset_id="auricle") as writer:
        for s_idx in range(4):
            t_sec = np.arange(4, dtype=np.float64) * 10.0
            x_num = rng.normal(0.0, 0.2, size=(4, NUM_CHANNELS)).astype(np.float32)
            writer.append_subject(f"e_{s_idx}", _make_structured_tokens(t_sec, x_num))
        writer.finalize()
    edge_rows = {
        "subject_id": [f"e_{i}" for i in range(4)],
        "t_sec": [0.0] * 4,
        "SV": [70.0] * 4,
        "CO": [5.0] * 4,
        "SVR": [1100.0] * 4,
        "hf_label": [1] * 4,
    }
    pq.write_table(pa.table(edge_rows, schema=hemo_schema), edge_dir / "hemodynamics.parquet")
    edge_metrics = run_auricle_linear_probe(model, edge_dir, n_splits=4)
    assert edge_metrics["SV_r2"] == 0.0
    assert edge_metrics["SV_r"] == 0.0
    assert edge_metrics["hf_auroc"] == 0.0


def test_benchmark_suite_runner_7_configs_rank_scan_and_reports(tmp_path: Path) -> None:
    """Прогоняет 7 конфигураций §5.7 + ранг-скан с FLR и пишет JSON/Markdown без BOM."""
    rng = np.random.default_rng(55)
    preset = MonitorRegimePreset(
        name="bench_tiny",
        dt_nominal_sec=60.0,
        skip_initial_sec=0.0,
        t_cal_sec=4.0 * 60.0,
        window_sec=3.0 * 60.0,
        stride_sec=2.0 * 60.0,
        ttt_batch_size=4,
        max_rank_cap=4,
        k_persist=2,
    )
    shard_a = tmp_path / "clinic_a"
    shard_b = tmp_path / "clinic_b"
    n_tok = 11
    for s_dir, prefix in ((shard_a, "a"), (shard_b, "b")):
        events: list[ClinicalEventRecord] = []
        with TokenShardWriter(s_dir, dataset_id="cinc2019") as writer:
            for idx in range(2):
                sid = f"{prefix}_{idx}"
                t_sec = np.arange(n_tok, dtype=np.float64) * 60.0
                x_num = np.zeros((n_tok, NUM_CHANNELS), dtype=np.float32)
                x_num[:, 0] = 72.0 + rng.normal(0.0, 1.0, size=n_tok)
                x_num[:, 1] = 98.0
                x_num[:, 2] = 36.8
                x_num[:, 3] = 120.0
                x_num[:, 6] = 14.0
                if idx == 0:
                    x_num[6:, 0] += 40.0
                    x_num[6:, 1] = 90.0
                    x_num[6:, 6] = 26.0
                    events.append(ClinicalEventRecord(sid, event_time_sec=9.0 * 60.0, event_type="sepsis_onset"))
                writer.append_subject(sid, _make_structured_tokens(t_sec, x_num))
            writer.finalize()
        write_events_parquet(s_dir / "events.parquet", events)

    model, stage3 = _build_tiny_model_and_stage3(seed=21)
    jepa_model, jepa_stage3 = _build_tiny_model_and_stage3(seed=22)
    out_dir = tmp_path / "reports"

    runner = BenchmarkSuiteRunner(
        model=model,
        stage3=stage3,
        preset=preset,
        jepa_only_model=jepa_model,
        jepa_only_stage3=jepa_stage3,
        train_shard_dir=shard_a,
        train_events_path=shard_a / "events.parquet",
        rank_scan=(1, 2, 4, 8, 16),
        monitor_n_cal_steps=1,
    )
    report = runner.run(shard_b, shard_b / "events.parquet", output_dir=out_dir)

    expected_configs = {
        "clinical_rule_news2",
        "classical_csd_scheffer",
        "frozen_bio_ssm",
        "jepa_only_ettt",
        "ungated_ettt",
        "supervised_ood_lightgbm",
        "full_medaittt",
    }
    assert set(report["configurations"].keys()) == expected_configs
    assert set(report["rank_scan"].keys()) == {"1", "2", "4", "8", "16"}
    for rank_key in ("1", "2", "4"):
        entry = report["rank_scan"][rank_key]
        assert entry["status"] == "ok"
        assert math.isfinite(entry["flr"])
        assert math.isfinite(entry["flr_median"])
        assert math.isfinite(entry["flr_ratio_of_sums"])
        assert entry["flr"] == entry["flr_median"]
    for rank_key in ("8", "16"):
        assert report["rank_scan"][rank_key]["status"] == "skipped_exceeds_max_rank"
    for cfg_name in expected_configs:
        assert report["configurations"][cfg_name]["status"] == "ok"

    json_path = out_dir / "benchmark_report.json"
    md_path = out_dir / "benchmark_report.md"
    assert json_path.exists() and md_path.exists()
    raw_json = json_path.read_bytes()
    raw_md = md_path.read_bytes()
    assert not raw_json.startswith(b"\xef\xbb\xbf")
    assert not raw_md.startswith(b"\xef\xbb\xbf")
    parsed = json.loads(raw_json.decode("utf-8"))
    assert "configurations" in parsed and "rank_scan" in parsed
    assert "full_medaittt" in raw_md.decode("utf-8")


def test_events_and_hemodynamics_isolation_boundary() -> None:
    """Только ``medaittt.eval`` и ``medaittt.shards`` обращаются к ``read_events_parquet``/``hemodynamics``."""
    src_root = Path(__file__).resolve().parents[1] / "src" / "medaittt"
    for py_file in sorted(src_root.rglob("*.py")):
        rel = py_file.relative_to(src_root).as_posix()
        if rel.startswith("eval/") or rel.startswith("shards/"):
            continue
        text = py_file.read_text(encoding="utf-8")
        assert "read_events_parquet" not in text, f"Утечка read_events_parquet в {rel}"
        assert "hemodynamics.parquet" not in text, f"Утечка hemodynamics.parquet в {rel}"


def test_fix_round1_channel_maps_and_strict_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет реальные dataset_id в картах каналов, ValueError и выбор RHR/HR в раннере."""
    assert "stanford_covid" in NEWS2_CHANNEL_MAPS
    assert "tolife_copd" in NEWS2_CHANNEL_MAPS
    assert "stanford" not in NEWS2_CHANNEL_MAPS
    assert "tolife" not in NEWS2_CHANNEL_MAPS

    with pytest.raises(ValueError):
        News2Baseline(dataset_id="stanford")
    with pytest.raises(ValueError):
        News2Baseline(dataset_id="unknown_dataset")

    assert resolve_channel_index(RHR_CHANNEL_INDEX, "stanford_covid", role="RHR") == 1
    assert resolve_channel_index(HR_CHANNEL_INDEX, "stanford_covid", role="HR") == 0
    assert resolve_channel_index(RHR_CHANNEL_INDEX, "tolife_copd", role="RHR") == 5
    assert resolve_channel_index(HR_CHANNEL_INDEX, "synthetic_custom", role="HR") == 0
    with pytest.raises(ValueError):
        resolve_channel_index(RHR_CHANNEL_INDEX, "unknown_dataset", role="RHR")

    # Проверяем, что BenchmarkSuiteRunner передаёт RHR=1 и HR=0 для stanford_covid.
    captured_rhr: list[int] = []
    captured_hr: list[int] = []
    orig_ns_init = NightSignalBaseline.__init__
    orig_sch_init = SchefferClassicalCSDBaseline.__init__

    def _spy_ns_init(self: NightSignalBaseline, rhr_channel_idx: int = 0, **kwargs: Any) -> None:
        captured_rhr.append(rhr_channel_idx)
        orig_ns_init(self, rhr_channel_idx=rhr_channel_idx, **kwargs)

    def _spy_sch_init(self: SchefferClassicalCSDBaseline, hr_channel_idx: int = 0, **kwargs: Any) -> None:
        captured_hr.append(hr_channel_idx)
        orig_sch_init(self, hr_channel_idx=hr_channel_idx, **kwargs)

    monkeypatch.setattr(NightSignalBaseline, "__init__", _spy_ns_init)
    monkeypatch.setattr(SchefferClassicalCSDBaseline, "__init__", _spy_sch_init)

    sc_dir = tmp_path / "stanford_covid_shard"
    t_sec = np.arange(8, dtype=np.float64) * 60.0
    x_num = np.full((8, NUM_CHANNELS), 70.0, dtype=np.float32)
    with TokenShardWriter(sc_dir, dataset_id="stanford_covid") as writer:
        writer.append_subject("sc_1", _make_structured_tokens(t_sec, x_num))
        writer.finalize()
    ev_path = sc_dir / "events.parquet"
    write_events_parquet(ev_path, [])

    model, stage3 = _build_tiny_model_and_stage3(seed=31)
    preset = MonitorRegimePreset(
        name="sc_test",
        dt_nominal_sec=60.0,
        skip_initial_sec=0.0,
        t_cal_sec=3.0 * 60.0,
        window_sec=2.0 * 60.0,
        stride_sec=60.0,
        ttt_batch_size=4,
        max_rank_cap=2,
        k_persist=2,
    )
    runner = BenchmarkSuiteRunner(
        model=model,
        stage3=stage3,
        preset=preset,
        clinical_rule="nightsignal",
        rank_scan=(),
        monitor_n_cal_steps=1,
    )
    _ = runner.run(sc_dir, ev_path)
    assert captured_rhr == [1]
    assert captured_hr == [0]


def test_fix_round1_monitor_separate_ftle_and_autocorr_a() -> None:
    """Проверяет проброс раздельных ``ftle`` и ``autocorr_a`` из монитора в траекторию."""
    step_a = MonitorStepOutput(
        t_sec=60.0,
        phase="monitoring",
        is_calibrated=True,
        active_rank=2,
        gate_g=1.0,
        csd_t=0.9,
        cusum_s=1.2,
        tilde_s=2.5,
        p_smooth=0.02,
        alarm=False,
        ftle=-0.123,
        autocorr_a=0.789,
    )
    trace = _monitor_outputs_to_trace("s1", [step_a], cal_end_sec=0.0)
    assert math.isclose(float(trace.csd_ftle[0]), -0.123)
    assert math.isclose(float(trace.csd_autocorr[0]), 0.789)
    assert not math.isclose(float(trace.csd_ftle[0]), float(trace.csd_autocorr[0]))

    model, stage3 = _build_tiny_model_and_stage3(seed=41)
    t_sec = np.arange(14, dtype=np.float64) * 60.0
    x_num = np.random.default_rng(41).normal(0.0, 0.5, size=(14, NUM_CHANNELS)).astype(np.float32)
    preset = MonitorRegimePreset(
        name="ftle_plumb",
        dt_nominal_sec=60.0,
        skip_initial_sec=0.0,
        t_cal_sec=5.0 * 60.0,
        window_sec=4.0 * 60.0,
        stride_sec=60.0,
        ttt_batch_size=4,
        max_rank_cap=2,
        k_persist=2,
    )
    mon = OnlineAttractorMonitor(model=model, stage3=stage3, preset=preset, mode="frozen", n_cal_steps=1)
    outs = [o for o in mon.run_subject(_make_token_batch(t_sec, x_num)) if o.phase == "monitoring"]
    assert outs
    assert all(math.isfinite(o.ftle) and math.isfinite(o.autocorr_a) for o in outs)
    assert any(o.autocorr_a != o.csd_t or o.ftle != o.csd_t for o in outs)


def test_fix_round1_cinc_filtering_cold_start_and_shift() -> None:
    """Проверяет фильтр ``sepsis_onset``, исключение холодного старта и сдвиг ``+6 ч``."""
    h = 3600.0
    # Позитив с двумя событиями: hypotension в 1ч игнорируется, берётся sepsis_onset в 14ч + 6ч = 20ч.
    # На t=14ч при сдвиге +6ч delta = -6ч -> оптимальный пик +1.0!
    pos_tr = _make_trace("p_mix", [14.0 * h, 23.0 * h], [0.0, 0.0], [0.001, 1.0], cal_end_sec=0.0)
    # Субъект с единственным событием hypotension НЕ должен трактоваться как sepsis позитив.
    non_sep_tr = _make_trace("p_hypo", [10.0 * h], [0.0], [0.001], cal_end_sec=0.0)
    # Субъект холодного старта (sepsis_onset <= cal_end_sec) должен исключаться из utility.
    cs_tr = _make_trace("p_cs", [0.0, 2.0 * h], [0.0, 0.0], [1.0, 1.0], cal_end_sec=5.0 * h)
    events = [
        ClinicalEventRecord("p_mix", event_time_sec=1.0 * h, event_type="hypotension"),
        ClinicalEventRecord("p_mix", event_time_sec=14.0 * h, event_type="sepsis_onset"),
        ClinicalEventRecord("p_hypo", event_time_sec=10.0 * h, event_type="hypotension"),
        ClinicalEventRecord("p_cs", event_time_sec=2.0 * h, event_type="sepsis_onset"),
    ]

    # Проверяем compute_cinc2019_utility_score напрямую со сдвигом +6ч (21600 с).
    # p_mix: t=14ч (delta=-6ч, pred=1 -> +1.0, opt=+1.0, inact=0.0),
    #        t=23ч (delta=+3ч, pred=0 -> -2.0, opt=0.0, inact=-2.0)
    # p_hypo: без sepsis_onset, t=10ч (pred=1 -> -0.05, opt=0.0, inact=0.0)
    u_shift = compute_cinc2019_utility_score(
        [pos_tr, non_sep_tr],
        events,
        predictions_by_subject={"p_mix": np.array([1, 0]), "p_hypo": np.array([1])},
        sepsis_onset_shift_sec=21600.0,
    )
    expected_u = ((1.0 - 2.0 - 0.05) - (-2.0)) / ((1.0 + 0.0) - (-2.0))
    assert math.isclose(u_shift, expected_u, rel_tol=1e-9)

    # В evaluate_cohort_traces холодный старт p_cs исключается, поэтому utility совпадает с расчётом без p_cs.
    m_with_cs = evaluate_cohort_traces(
        [pos_tr, non_sep_tr, cs_tr],
        events,
        k_persist=1,
        sepsis_onset_shift_sec=21600.0,
    )
    m_no_cs = evaluate_cohort_traces(
        [pos_tr, non_sep_tr],
        events,
        k_persist=1,
        sepsis_onset_shift_sec=21600.0,
    )
    assert m_with_cs.cinc2019_utility is not None
    assert math.isclose(m_with_cs.cinc2019_utility, float(m_no_cs.cinc2019_utility or 0.0), rel_tol=1e-12)
    assert math.isclose(m_with_cs.cold_start_excluded_ratio, 1.0 / 3.0)


def test_fix_round1_cal_end_valid_token_and_flr_no_fallback_robust_agg() -> None:
    """Проверяет ``cal_end_sec`` по валидному токену, отказ от fallback в ``FLR`` и медиану."""
    preset = MonitorRegimePreset(
        name="cal_end_test",
        dt_nominal_sec=60.0,
        skip_initial_sec=100.0,
        t_cal_sec=300.0,
        window_sec=120.0,
        stride_sec=60.0,
        ttt_batch_size=4,
        max_rank_cap=2,
        k_persist=2,
    )
    t_sec = np.array([0.0, 500.0, 600.0, 950.0], dtype=np.float64)
    x_num = np.zeros((4, NUM_CHANNELS), dtype=np.float32)
    batch = _make_token_batch(t_sec, x_num)
    masked_valid = torch.tensor([False, True, True, True], dtype=torch.bool)
    batch_lead_invalid = TokenBatch(**{**{k: getattr(batch, k) for k in batch.__dataclass_fields__}, "valid_mask": masked_valid})

    cal_end = _compute_cal_end_sec(batch_lead_invalid, preset)
    assert math.isclose(cal_end, 500.0 + 100.0 + 300.0)

    # При <= min_horizon точек после cal_end _slice_holdout_batch обязан вернуть None (без fallback).
    assert _slice_holdout_batch(batch_lead_invalid, cal_end, min_horizon=1) is None

    # Один экстремальный выброс 1e12 не должен доминировать над медианой и отношением сумм.
    agg = _aggregate_flr_samples(
        [
            {"bits_learned_per_step": 2.0, "bits_forgotten_per_step": 0.2, "flr": 0.1},
            {"bits_learned_per_step": 3.0, "bits_forgotten_per_step": 0.3, "flr": 0.1},
            {"bits_learned_per_step": 0.0, "bits_forgotten_per_step": 1.0, "flr": 1e12},
        ]
    )
    assert math.isclose(agg["flr_median"], 0.1, rel_tol=1e-12)
    assert math.isclose(agg["flr"], 0.1, rel_tol=1e-12)
    assert math.isclose(agg["flr_ratio_of_sums"], 1.5 / 5.0, rel_tol=1e-12)


def test_wichers_csd_eval_auto_skips_vital_baselines_in_process(tmp_path: Path) -> None:
    """``eval-benchmark --clinical-rule auto`` на ``wichers_csd`` явно пропускает витальные бейзлайны."""
    from medaittt.cli import _resolve_clinical_rule, main as cli_main
    from medaittt.train.stages import save_stage3_artifacts

    shard_dir = tmp_path / "wichers_shard"
    rng = np.random.default_rng(77)
    t_sec = np.arange(8, dtype=np.float64) * 86400.0
    x_num = rng.normal(3.0, 0.5, size=(8, NUM_CHANNELS)).astype(np.float32)
    with TokenShardWriter(shard_dir, dataset_id="wichers_csd") as writer:
        writer.append_subject("w_1", _make_structured_tokens(t_sec, x_num))
        writer.finalize()
    write_events_parquet(shard_dir / "events.parquet", [])

    assert _resolve_clinical_rule("auto", shard_dir) == "skip"

    model, stage3 = _build_tiny_model_and_stage3(seed=91)
    ckpt_path = tmp_path / "ckpt.pt"
    stage3_path = tmp_path / "stage3.pt"
    torch.save(
        {
            "model_config_fingerprint": model.cfg.fingerprint(),
            "model_state_dict": model.state_dict(),
        },
        ckpt_path,
    )
    save_stage3_artifacts(stage3, stage3_path)

    out_dir = tmp_path / "eval_out"
    rc = cli_main(
        [
            "eval-benchmark",
            "--shard-dir",
            str(shard_dir),
            "--checkpoint",
            str(ckpt_path),
            "--stage3",
            str(stage3_path),
            "--out-dir",
            str(out_dir),
            "--preset",
            "tiny",
            "--regime",
            "chronic_daily",
            "--clinical-rule",
            "auto",
            "--rank-scan",
            "",
            "--monitor-n-cal-steps",
            "1",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["configurations"]["clinical_rule"]["status"] == "skipped_no_vital_channels"
    assert report["configurations"]["classical_csd_scheffer"]["status"] == "skipped_no_vital_channels"
    assert report["configurations"]["full_medaittt"]["status"] == "ok"


def test_cli_eval_benchmark_jepa_only_flags_in_process(tmp_path: Path) -> None:
    """In-process проверка проброса ``--jepa-only-checkpoint`` и ``--jepa-only-stage3``."""
    from medaittt.cli import main as cli_main
    from medaittt.train.stages import save_stage3_artifacts

    shard_dir = tmp_path / "cinc_shard"
    rng = np.random.default_rng(88)
    t_sec = np.arange(8, dtype=np.float64) * 3600.0
    x_num = np.full((8, NUM_CHANNELS), 72.0, dtype=np.float32)
    x_num[:, 1] = 98.0
    x_num[:, 2] = 36.8
    x_num[:, 3] = 120.0
    x_num[:, 6] = 14.0
    x_num[:, 0] += rng.normal(0.0, 0.5, size=8).astype(np.float32)
    with TokenShardWriter(shard_dir, dataset_id="cinc2019") as writer:
        writer.append_subject("c_1", _make_structured_tokens(t_sec, x_num))
        writer.finalize()
    write_events_parquet(shard_dir / "events.parquet", [])

    model, stage3 = _build_tiny_model_and_stage3(seed=101)
    jepa_model, jepa_stage3 = _build_tiny_model_and_stage3(seed=102)
    ckpt_path = tmp_path / "ckpt.pt"
    stage3_path = tmp_path / "stage3.pt"
    jepa_ckpt_path = tmp_path / "jepa_ckpt.pt"
    jepa_stage3_path = tmp_path / "jepa_stage3.pt"
    for mod, s3, cp, sp in (
        (model, stage3, ckpt_path, stage3_path),
        (jepa_model, jepa_stage3, jepa_ckpt_path, jepa_stage3_path),
    ):
        torch.save(
            {
                "model_config_fingerprint": mod.cfg.fingerprint(),
                "model_state_dict": mod.state_dict(),
            },
            cp,
        )
        save_stage3_artifacts(s3, sp)

    # Непарный флаг обязан падать с явным ValueError.
    with pytest.raises(ValueError, match="оба флага"):
        cli_main(
            [
                "eval-benchmark",
                "--shard-dir",
                str(shard_dir),
                "--checkpoint",
                str(ckpt_path),
                "--stage3",
                str(stage3_path),
                "--jepa-only-checkpoint",
                str(jepa_ckpt_path),
                "--out-dir",
                str(tmp_path / "bad_eval"),
                "--preset",
                "tiny",
                "--regime",
                "icu_hourly",
                "--rank-scan",
                "",
            ]
        )

    out_dir = tmp_path / "jepa_eval"
    rc = cli_main(
        [
            "eval-benchmark",
            "--shard-dir",
            str(shard_dir),
            "--checkpoint",
            str(ckpt_path),
            "--stage3",
            str(stage3_path),
            "--jepa-only-checkpoint",
            str(jepa_ckpt_path),
            "--jepa-only-stage3",
            str(jepa_stage3_path),
            "--out-dir",
            str(out_dir),
            "--preset",
            "tiny",
            "--regime",
            "icu_hourly",
            "--rank-scan",
            "",
            "--monitor-n-cal-steps",
            "1",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["configurations"]["jepa_only_ettt"]["status"] == "ok"
