"""Тесты адаптеров датасетов Tier 0–3E и синтетического генератора бифуркации ОУ."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy import stats

from medaittt.shards.adapters import (
    AuricleAdapter,
    BigIdeasGlycemicAdapter,
    CinC2019Adapter,
    DatasetAdapter,
    MIMICWaveformStreamAdapter,
    MySeizureGaugeAdapter,
    PerHeartAdapter,
    RawSubjectStream,
    StanfordCovidAdapter,
    SyntheticBifurcationAdapter,
    TolifeCopdAdapter,
    VitalDBAdapter,
    WearablePretrainAdapter,
    WichersCSDAdapter,
    compile_adapter_to_shard,
    compute_circadian_fourier,
    compute_delta_num,
    resample_stream_to_tokens,
    resample_waveform_window,
)
from medaittt.shards.adapters.base import extract_time_column, read_tabular_file
from medaittt.shards.io import TokenShardReader
from medaittt.shards.schema import (
    EXO_DIM,
    NUM_CHANNELS,
    WAVE_CHANNELS,
    WAVE_SAMPLES,
    ClinicalEventRecord,
    read_events_parquet,
)


def _lag1_autocorr(series: np.ndarray) -> float:
    """Вычисляет эмпирическую автокорреляцию лага 1 по одномерному ряду."""
    x = np.asarray(series, dtype=np.float64)
    x0 = x[:-1] - np.mean(x[:-1])
    x1 = x[1:] - np.mean(x[1:])
    denom = float(np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(x0 * x1) / denom)


def _read_all_subject_arrays(
    shard_dir: Path,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Читает все массивы токенов субъектов через изолированный TokenShardReader."""
    result: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    with TokenShardReader(shard_dir) as reader:
        for subj in reader.list_subjects():
            batch = reader.read_window(subj.subject_idx, start=0, length=subj.n_tokens)
            result[subj.subject_id] = (
                batch.t_sec.numpy(),
                batch.x_num.numpy(),
                batch.m_num.numpy(),
                batch.delta_num.numpy(),
                batch.u_exo.numpy(),
            )
    return result


def test_compute_circadian_fourier_periodicity_and_shape() -> None:
    """Проверяет форму (N, 8), границы [-1, 1] и суточную периодичность 86400 с."""
    t_sec = np.array([0.0, 3600.0, 21600.0, 43200.0, 86400.0], dtype=np.float64)
    feats = compute_circadian_fourier(t_sec)
    assert feats.shape == (5, 8)
    assert feats.dtype == np.float32
    assert np.all(np.isfinite(feats))
    assert np.all(feats >= -1.0 - 1e-6)
    assert np.all(feats <= 1.0 + 1e-6)
    np.testing.assert_allclose(feats[0], feats[4], atol=1e-5)


def test_compute_delta_num_and_waveform_resampling() -> None:
    """Проверяет накопление delta_num на пропусках и ресемплинг волн до (4, 320)."""
    t_sec = np.array([0.0, 30.0, 90.0, 120.0], dtype=np.float64)
    m_num = np.zeros((4, NUM_CHANNELS), dtype=np.float32)
    m_num[0, 0] = 1.0
    m_num[3, 0] = 1.0
    m_num[1, 2] = 1.0
    delta = compute_delta_num(t_sec, m_num)
    np.testing.assert_allclose(delta[:, 0], [0.0, 30.0, 90.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(delta[:, 2], [0.0, 0.0, 60.0, 90.0], atol=1e-5)

    # 10 секунд синусоиды 1 Гц, дискретизированной на 64 Гц (2 канала), -> (4, 320) на 32 Гц
    t_raw = np.arange(640, dtype=np.float64) / 64.0
    raw_wave = np.stack([np.sin(2.0 * np.pi * t_raw), np.cos(2.0 * np.pi * t_raw)], axis=0)
    resampled = resample_waveform_window(raw_wave, src_fs_hz=64.0, target_fs_hz=32.0, target_samples=320)
    assert resampled.shape == (WAVE_CHANNELS, WAVE_SAMPLES)
    assert resampled.dtype == np.float16
    assert np.allclose(resampled[2:], 0.0)
    t_target = np.arange(320, dtype=np.float64) / 32.0
    np.testing.assert_allclose(
        resampled[0].astype(np.float32),
        np.sin(2.0 * np.pi * t_target),
        atol=0.05,
    )


def test_compile_adapter_sparse_waves_roundtrip(tmp_path: Path) -> None:
    """Проверяет запись разреженных волн в shard через compile_adapter_to_shard."""
    t_sec = np.arange(6, dtype=np.float64) * 10.0
    x_num = np.ones((6, NUM_CHANNELS), dtype=np.float32)
    sparse_waves = np.full((2, WAVE_CHANNELS, WAVE_SAMPLES), 0.25, dtype=np.float32)
    sparse_idx = np.array([1, 4], dtype=np.int64)

    class _MiniWaveAdapter:
        dataset_id = "mini_wave"
        tier = "tier0"
        is_eval_only = False

        def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
            yield (
                RawSubjectStream(
                    subject_id="w0",
                    t_sec=t_sec,
                    x_num=x_num,
                    waves=sparse_waves,
                    wave_indices=sparse_idx,
                ),
                [],
            )

    adapter: DatasetAdapter = _MiniWaveAdapter()
    out_dir = compile_adapter_to_shard(adapter, tmp_path / "mini_wave_shard", write_events=False)
    assert not (out_dir / "events.parquet").exists()
    with TokenShardReader(out_dir) as reader:
        batch = reader.read_window(0, start=0, length=6)
        assert batch.m_wave.tolist() == [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]
        np.testing.assert_allclose(batch.x_wave[1].numpy(), 0.25, atol=1e-3)
        np.testing.assert_allclose(batch.x_wave[4].numpy(), 0.25, atol=1e-3)


def test_synthetic_bifurcation_csd_autocorr(tmp_path: Path) -> None:
    """Проверяет статистически значимый рост AR(1) перед событием только у декомпенсирующихся."""
    adapter = SyntheticBifurcationAdapter(
        n_subjects=20,
        n_tokens=400,
        cal_tokens=120,
        dt_sec=60.0,
        seed=42,
    )
    shard_dir = compile_adapter_to_shard(adapter, tmp_path / "synth_shard", write_events=True)
    events = read_events_parquet(shard_dir / "events.parquet")
    events_by_subj = {ev.subject_id: ev for ev in events}
    assert len(events_by_subj) == 10

    data = _read_all_subject_arrays(shard_dir)
    assert len(data) == 20

    deconv_cal_ar1: list[float] = []
    deconv_pre_ar1: list[float] = []
    ctrl_cal_ar1: list[float] = []
    ctrl_pre_ar1: list[float] = []

    for sid, (t_sec, x_num, _m_num, _delta, _u_exo) in data.items():
        # Усредняем по каналам с учётом знака или считаем по каналу 0
        cal_ar = float(np.mean([_lag1_autocorr(x_num[:120, ch]) for ch in range(NUM_CHANNELS)]))
        if sid in events_by_subj:
            ev_t = events_by_subj[sid].event_time_sec
            pre_mask = (t_sec >= t_sec[120]) & (t_sec < ev_t)
            pre_ar = float(
                np.mean([_lag1_autocorr(x_num[pre_mask, ch]) for ch in range(NUM_CHANNELS)])
            )
            deconv_cal_ar1.append(cal_ar)
            deconv_pre_ar1.append(pre_ar)
        else:
            pre_ar = float(np.mean([_lag1_autocorr(x_num[120:, ch]) for ch in range(NUM_CHANNELS)]))
            ctrl_cal_ar1.append(cal_ar)
            ctrl_pre_ar1.append(pre_ar)

    # У декомпенсирующихся AR(1) значимо выше калибровки.
    stat = stats.ttest_rel(deconv_pre_ar1, deconv_cal_ar1, alternative="greater")
    assert float(np.mean(deconv_pre_ar1)) > float(np.mean(deconv_cal_ar1)) + 0.15
    assert float(stat.pvalue) < 1e-4

    # Негативный контроль остаётся стационарным.
    assert abs(float(np.mean(ctrl_pre_ar1)) - float(np.mean(ctrl_cal_ar1))) < 0.1


def test_cinc2019_adapter_strips_labs_and_extracts_sepsis_onset(tmp_path: Path) -> None:
    """Лабораторные столбцы .psv не попадают в токены, старт SepsisLabel идёт в events.parquet."""
    raw_dir = tmp_path / "cinc2019" / "training_setA"
    raw_dir.mkdir(parents=True)
    header = "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|Lactate|WBC|Creatinine|Glucose|ICULOS|SepsisLabel\n"
    rows = [
        "80|98|36.8|120|85|70|16|999999|888888|777777|666666|1|0",
        "82|97|36.9|118|84|68|18|999999|888888|777777|666666|2|0",
        "95|94|38.1|102|72|58|24|999999|888888|777777|666666|3|1",
        "105|92|38.5|95|66|52|28|999999|888888|777777|666666|4|1",
    ]
    (raw_dir / "p000001.psv").write_text(header + "\n".join(rows) + "\n", encoding="utf-8")

    adapter = CinC2019Adapter(tmp_path / "cinc2019")
    shard_dir = compile_adapter_to_shard(adapter, tmp_path / "cinc_shard", write_events=True)
    events = read_events_parquet(shard_dir / "events.parquet")
    assert len(events) == 1
    assert events[0].subject_id == "p000001"
    assert events[0].event_type == "sepsis_onset"
    assert events[0].event_time_sec == 7200.0
    assert events[0].censor_time_sec is None

    data = _read_all_subject_arrays(shard_dir)
    _t, x_num, m_num, _delta, u_exo = data["p000001"]
    assert x_num.shape == (4, NUM_CHANNELS)
    assert u_exo.shape == (4, EXO_DIM)
    assert np.max(np.abs(x_num)) < 1000.0
    assert np.max(np.abs(u_exo)) < 10.0
    assert np.all(m_num[:, :7] == 1.0)
    assert np.all(m_num[:, 7] == 0.0)


def test_vitaldb_adapter_hides_abp_and_applies_induction_censor_rule(tmp_path: Path) -> None:
    """VitalDB скрывает ABP/MAP, игнорирует вазопрессор < 900 с и цензурирует на 2400 с."""
    raw_dir = tmp_path / "vitaldb"
    raw_dir.mkdir(parents=True)

    # Случай 1: вазопрессор на 300 с (индукция) не цензурирует; гипотензия с 1500 до 1560 с.
    lines_c1 = ["t_sec,HR,SpO2,Resp,Temp,EtCO2,PLETH_AMP,ABP,MAP,vasopressor"]
    for t in range(0, 2100, 30):
        map_val = 58.0 if 1500 <= t <= 1560 else 80.0
        abp_val = 555555.0
        vaso = 1.0 if t == 300 else 0.0
        lines_c1.append(f"{t},72,99,12,36.6,35,1.5,{abp_val},{map_val},{vaso}")
    (raw_dir / "case_001.csv").write_text("\n".join(lines_c1) + "\n", encoding="utf-8")

    # Случай 2: терапевтический вазопрессор на 2400 с цензурирует запись.
    lines_c2 = ["t_sec,HR,SpO2,Resp,Temp,EtCO2,PLETH_AMP,ABP,MAP,norepinephrine"]
    for t in range(0, 2700, 30):
        map_val = 60.0 if 2100 <= t <= 2160 else 78.0
        vaso = 1.0 if t == 2400 else 0.0
        lines_c2.append(f"{t},75,98,14,36.5,34,1.2,444444.0,{map_val},{vaso}")
    (raw_dir / "case_002.csv").write_text("\n".join(lines_c2) + "\n", encoding="utf-8")

    adapter = VitalDBAdapter(raw_dir)
    shard_dir = compile_adapter_to_shard(adapter, tmp_path / "vitaldb_shard", write_events=True)
    events = {ev.subject_id: ev for ev in read_events_parquet(shard_dir / "events.parquet")}

    assert events["case_001"].event_type == "hypotension"
    assert events["case_001"].event_time_sec == 1500.0
    assert events["case_001"].censor_time_sec is None

    assert events["case_002"].event_type == "hypotension"
    assert events["case_002"].event_time_sec == 2100.0
    assert events["case_002"].censor_time_sec == 2400.0

    data = _read_all_subject_arrays(shard_dir)
    for sid, forbidden_markers in (
        ("case_001", (555555.0, 58.0, 80.0)),
        ("case_002", (444444.0, 60.0, 78.0)),
    ):
        _t, x_num, _m_num, _delta, u_exo = data[sid]
        assert np.max(np.abs(x_num)) < 1000.0
        assert np.max(np.abs(u_exo)) < 10.0
        for marker in forbidden_markers:
            assert np.all(x_num != marker)
            assert np.all(u_exo != marker)


def test_perheart_and_big_ideas_hide_targets_and_emit_events(tmp_path: Path) -> None:
    """PerHeart и BigIdeas не пускают домашние приборы/CGM в tokens.bin, но пишут events.parquet."""
    # PerHeart
    ph_dir = tmp_path / "perheart"
    ph_dir.mkdir(parents=True)
    ph_rows = [
        "t_sec,imu_x,imu_y,imu_z,barometer,hr,skin_temp,home_weight_kg,home_spo2,home_sbp,home_dbp",
        "0,0.1,0.2,9.8,1013.2,70,33.5,80.0,96,125,78",
        "86400,0.2,0.1,9.7,1012.8,74,33.6,82.5,88,185,95",
        "172800,0.1,0.3,9.9,1013.0,78,33.7,81.0,95,85,55",
    ]
    (ph_dir / "ph_01.csv").write_text("\n".join(ph_rows) + "\n", encoding="utf-8")

    # Заменим значения на огромные маркеры для жёсткого теста утечки:
    ph_leak_rows = [
        "t_sec,imu_x,imu_y,imu_z,barometer,hr,skin_temp,weight_kg,spo2,sbp,dbp",
        "0,0.1,0.2,9.8,1013.2,70,33.5,80.0,96,125,78",
        "86400,0.2,0.1,9.7,1012.8,74,33.6,82.2,89,182,110",
        "172800,0.1,0.3,9.9,1013.0,78,33.7,82.2,95,88,52",
    ]
    (ph_dir / "ph_02.csv").write_text("\n".join(ph_leak_rows) + "\n", encoding="utf-8")

    ph_shard = compile_adapter_to_shard(PerHeartAdapter(ph_dir), tmp_path / "ph_shard", write_events=True)
    ph_events = read_events_parquet(ph_shard / "events.parquet")
    ph_types_01 = {(ev.event_type, ev.event_time_sec) for ev in ph_events if ev.subject_id == "ph_01"}
    assert ("weight_gain", 86400.0) in ph_types_01
    assert ("desaturation", 86400.0) in ph_types_01
    assert ("hypertensive_crisis", 86400.0) in ph_types_01
    assert ("hypotension", 172800.0) in ph_types_01

    ph_types_02 = {(ev.event_type, ev.event_time_sec) for ev in ph_events if ev.subject_id == "ph_02"}
    assert ("weight_gain", 86400.0) in ph_types_02
    assert ("desaturation", 86400.0) in ph_types_02
    assert ("hypertensive_crisis", 86400.0) in ph_types_02
    assert ("hypotension", 172800.0) in ph_types_02

    ph_data = _read_all_subject_arrays(ph_shard)
    for sid, forbidden_vals in (
        ("ph_01", (80.0, 82.5, 185.0, 88.0)),
        ("ph_02", (80.0, 82.2, 182.0, 89.0, 88.0)),
    ):
        _t, ph_x, _ph_m, _ph_d, ph_u = ph_data[sid]
        for marker in forbidden_vals:
            assert np.all(ph_x != marker)
            assert np.all(ph_u != marker)

    # BigIdeas Glycemic
    bg_dir = tmp_path / "big_ideas"
    bg_dir.mkdir(parents=True)
    bg_rows = [
        "t_sec,HR,EDA,TEMP,BVP,ACC_X,ACC_Y,ACC_Z,CGM_Dexcom_G6",
        "0,70,1.2,33.1,0.1,0.0,0.1,9.8,110",
        "300,92,3.4,32.7,0.3,0.1,0.2,9.7,64",
        "600,80,1.9,33.0,0.2,0.0,0.1,9.8,130",
        "900,88,2.5,33.3,0.4,0.2,0.1,9.8,245",
    ]
    (bg_dir / "bg_01.csv").write_text("\n".join(bg_rows) + "\n", encoding="utf-8")

    bg_shard = compile_adapter_to_shard(
        BigIdeasGlycemicAdapter(bg_dir), tmp_path / "bg_shard", write_events=True
    )
    bg_events = read_events_parquet(bg_shard / "events.parquet")
    bg_pairs = {(ev.event_type, ev.event_time_sec) for ev in bg_events}
    assert ("hypoglycemia", 300.0) in bg_pairs
    assert ("hyperglycemia", 900.0) in bg_pairs

    bg_data = _read_all_subject_arrays(bg_shard)
    _t, bg_x, _bg_m, _bg_d, bg_u = bg_data["bg_01"]
    assert np.all(bg_x != 64.0)
    assert np.all(bg_x != 245.0)
    assert np.all(bg_x != 110.0)
    assert np.all(bg_u != 245.0)


def test_auricle_and_remaining_open_access_adapters(tmp_path: Path) -> None:
    """Проверяет Auricle hemodynamics.parquet, StanfordCovid, Tolife, Seizure, Wichers и Tier 0."""
    # Auricle
    au_dir = tmp_path / "auricle"
    au_dir.mkdir(parents=True)
    (au_dir / "au_01.csv").write_text(
        "t_sec,PPG,ECG,SCG,HR,SpO2,SV,CO,SVR,hf_label\n"
        "0,0.1,0.2,0.05,72,97,70.5,5.1,1200.0,1\n"
        "10,0.2,0.3,0.04,74,97,69.0,5.0,1220.0,1\n",
        encoding="utf-8",
    )
    au_shard = compile_adapter_to_shard(AuricleAdapter(au_dir), tmp_path / "au_shard", write_events=True)
    hemo_path = au_shard / "hemodynamics.parquet"
    assert hemo_path.exists()
    hemo_table = pq.read_table(hemo_path)
    assert set(hemo_table.column_names) == {"subject_id", "t_sec", "SV", "CO", "SVR", "hf_label"}
    assert hemo_table.num_rows == 2
    au_data = _read_all_subject_arrays(au_shard)
    au_x = au_data["au_01"][1]
    assert np.max(np.abs(au_x)) < 500.0
    for marker in (70.5, 69.0, 5.1, 5.0, 1200.0, 1220.0, 1.0):
        assert np.all(au_x != marker)

    # Stanford COVID
    sc_dir = tmp_path / "stanford"
    sc_dir.mkdir(parents=True)
    (sc_dir / "p1.csv").write_text(
        "t_sec,HR,Steps,Sleep,symptom_onset\n"
        "0,62,100,1,0\n"
        "300,68,0,1,0\n"
        "600,82,20,0,1\n",
        encoding="utf-8",
    )
    sc_shard = compile_adapter_to_shard(
        StanfordCovidAdapter(sc_dir), tmp_path / "sc_shard", write_events=True
    )
    sc_ev = read_events_parquet(sc_shard / "events.parquet")
    assert len(sc_ev) == 1 and sc_ev[0].event_type == "symptom_onset" and sc_ev[0].event_time_sec == 600.0

    # Tolife COPD
    tl_dir = tmp_path / "tolife"
    tl_dir.mkdir(parents=True)
    (tl_dir / "copd_1.csv").write_text(
        "t_sec,SHRI,BRI,PRVI,MI\n"
        "0,1.1,0.9,0.5,0.2\n"
        "86400,1.4,1.2,0.4,0.1\n",
        encoding="utf-8",
    )
    (tl_dir / "exacerbations_register.csv").write_text(
        "subject_id,event_time_sec\n"
        "copd_1,86400\n",
        encoding="utf-8",
    )
    tl_shard = compile_adapter_to_shard(
        TolifeCopdAdapter(tl_dir), tmp_path / "tl_shard", write_events=True
    )
    tl_ev = read_events_parquet(tl_shard / "events.parquet")
    assert len(tl_ev) == 1 and tl_ev[0].event_type == "exacerbation_onset"

    # MySeizureGauge
    sg_dir = tmp_path / "seizure"
    sg_dir.mkdir(parents=True)
    (sg_dir / "sg_1.csv").write_text(
        "t_sec,HR,EDA,TEMP,ACC_X,ACC_Y,ACC_Z,seizure\n"
        "0,70,0.5,34.0,0.0,0.1,9.8,0\n"
        "300,98,3.2,34.2,0.5,0.4,9.5,1\n",
        encoding="utf-8",
    )
    sg_shard = compile_adapter_to_shard(
        MySeizureGaugeAdapter(sg_dir), tmp_path / "sg_shard", write_events=True
    )
    sg_ev = read_events_parquet(sg_shard / "events.parquet")
    assert len(sg_ev) == 1 and sg_ev[0].event_type == "seizure_onset"

    # Wichers CSD
    wi_dir = tmp_path / "wichers"
    wi_dir.mkdir(parents=True)
    (wi_dir / "w_1.csv").write_text(
        "t_sec,mood,anxious,energy,activity,phase_transition\n"
        "0,5.0,2.0,4.5,3.0,0\n"
        "86400,2.1,5.8,1.5,1.0,1\n",
        encoding="utf-8",
    )
    wi_shard = compile_adapter_to_shard(
        WichersCSDAdapter(wi_dir), tmp_path / "wi_shard", write_events=True
    )
    wi_ev = read_events_parquet(wi_shard / "events.parquet")
    assert len(wi_ev) == 1 and wi_ev[0].event_type == "phase_transition"

    # Tier 0 WearablePretrainAdapter + MIMICWaveformStreamAdapter (0 меток!)
    wp_dir = tmp_path / "wildppg"
    wp_dir.mkdir(parents=True)
    (wp_dir / "subj_a.csv").write_text(
        "t_sec,HR,PPG,TEMP,ACC_X,ACC_Y,ACC_Z,label\n"
        "0,72,0.5,34.1,0.1,0.0,9.8,99999\n"
        "60,75,0.6,34.2,0.2,0.1,9.7,99999\n",
        encoding="utf-8",
    )
    wp_adapter = WearablePretrainAdapter(wp_dir, dataset_id="wildppg")
    assert wp_adapter.is_eval_only is False
    wp_shard = compile_adapter_to_shard(wp_adapter, tmp_path / "wp_shard", write_events=True)
    assert read_events_parquet(wp_shard / "events.parquet") == []
    assert np.max(np.abs(_read_all_subject_arrays(wp_shard)["subj_a"][1])) < 500.0

    mimic_dir = tmp_path / "mimic"
    mimic_dir.mkdir(parents=True)
    (mimic_dir / "rec_1.csv").write_text(
        "t_sec,PLETH,II,RESP,HR,SpO2\n"
        "0,0.4,0.2,14,76,98\n"
        "15,0.5,0.3,15,77,98\n",
        encoding="utf-8",
    )
    mimic_adapter = MIMICWaveformStreamAdapter(mimic_dir)
    assert mimic_adapter.is_eval_only is False
    mimic_shard = compile_adapter_to_shard(mimic_adapter, tmp_path / "mimic_shard", write_events=True)
    assert read_events_parquet(mimic_shard / "events.parquet") == []


def test_binning_wave_collision_prefers_latest_time_and_rejects_bad_indices() -> None:
    """Проверяет выбор последнего по времени окна при коллизии, лимит бинов и валидацию wave_indices."""
    t_sec = np.array([10.0, 0.0, 50.0], dtype=np.float64)
    x_num = np.array(
        [
            [10.0] * NUM_CHANNELS,
            [2.0] * NUM_CHANNELS,
            [6.0] * NUM_CHANNELS,
        ],
        dtype=np.float32,
    )
    waves = np.stack(
        [
            np.full((WAVE_CHANNELS, WAVE_SAMPLES), 1.0, dtype=np.float32),
            np.full((WAVE_CHANNELS, WAVE_SAMPLES), 2.0, dtype=np.float32),
        ],
        axis=0,
    )
    # Индекс 0 (t=10.0) должен победить индекс 1 (t=0.0), даже стоя раньше в wave_indices.
    stream = RawSubjectStream(
        subject_id="bin_s",
        t_sec=t_sec,
        x_num=x_num,
        waves=waves,
        wave_indices=np.array([0, 1], dtype=np.int64),
    )
    tokens, out_waves, out_idx = resample_stream_to_tokens(stream, dt_target_sec=30.0)
    assert tokens.shape[0] == 2
    assert tokens["x_num"][0, 0] == pytest.approx(6.0)
    assert tokens["x_num"][1, 0] == pytest.approx(6.0)
    assert out_waves is not None and out_idx is not None
    assert out_idx.tolist() == [0]
    np.testing.assert_allclose(out_waves[0].astype(np.float32), 1.0, atol=1e-3)

    # Огромный разрыв при keep_empty_bins=True обязан отклоняться ValueError.
    huge_stream = RawSubjectStream(
        subject_id="huge_s",
        t_sec=np.array([0.0, 1e9], dtype=np.float64),
        x_num=np.ones((2, NUM_CHANNELS), dtype=np.float32),
    )
    with pytest.raises(ValueError):
        resample_stream_to_tokens(huge_stream, dt_target_sec=1.0, keep_empty_bins=True)

    # Невалидные wave_indices отклоняются до индексации.
    bad_streams = [
        RawSubjectStream(
            subject_id="neg",
            t_sec=np.array([0.0, 10.0]),
            x_num=np.ones((2, NUM_CHANNELS), dtype=np.float32),
            waves=waves[:1],
            wave_indices=np.array([-1], dtype=np.int64),
        ),
        RawSubjectStream(
            subject_id="dup",
            t_sec=np.array([0.0, 10.0]),
            x_num=np.ones((2, NUM_CHANNELS), dtype=np.float32),
            waves=waves,
            wave_indices=np.array([0, 0], dtype=np.int64),
        ),
        RawSubjectStream(
            subject_id="empty_w",
            t_sec=np.array([0.0, 10.0]),
            x_num=np.ones((2, NUM_CHANNELS), dtype=np.float32),
            waves=np.empty((0, WAVE_CHANNELS, WAVE_SAMPLES), dtype=np.float32),
            wave_indices=np.array([0], dtype=np.int64),
        ),
    ]
    for bad in bad_streams:
        with pytest.raises(ValueError):
            resample_stream_to_tokens(bad, dt_target_sec=30.0)


def test_vitaldb_edge_cases_short_hypo_gap_boundary_and_no_raw_abp(tmp_path: Path) -> None:
    """Проверяет < 60 с, границу 900 с, разрыв строк и отсутствие реакции на сырой ABP."""
    raw_dir = tmp_path / "vitaldb_edges"
    raw_dir.mkdir(parents=True)

    # Эпизод < 60 с (0 и 30 с), разрыв между 100 и 500 с, вазопрессор ровно на 900 с.
    (raw_dir / "short_and_gap.csv").write_text(
        "t_sec,HR,MAP,vasopressor\n"
        "0,70,58,0\n"
        "30,70,58,0\n"
        "60,70,80,0\n"
        "100,70,55,0\n"
        "500,70,55,0\n"
        "900,70,82,1\n",
        encoding="utf-8",
    )
    # Только сырой ABP без MAP не должен порождать событие гипотензии.
    (raw_dir / "raw_abp_only.csv").write_text(
        "t_sec,HR,ABP\n"
        "0,70,40\n"
        "30,70,40\n"
        "60,70,40\n"
        "90,70,40\n",
        encoding="utf-8",
    )

    shard_dir = compile_adapter_to_shard(VitalDBAdapter(raw_dir), tmp_path / "v_edge_shard", write_events=True)
    assert read_events_parquet(shard_dir / "events.parquet") == []


def test_time_validation_nested_tolife_register_and_parquet_bool_handling(tmp_path: Path) -> None:
    """Проверяет отказ на битом времени, вложенный реестр Tolife и обработку Parquet."""
    # 1. NaN в t_sec и в ICULOS должны вызывать ValueError, а не подмену на arange.
    with pytest.raises(ValueError):
        extract_time_column({"t_sec": np.array([0.0, float("nan"), 60.0])}, n_rows=3, context="unit")

    cinc_dir = tmp_path / "bad_cinc"
    cinc_dir.mkdir()
    (cinc_dir / "bad.psv").write_text(
        "HR|ICULOS|SepsisLabel\n80|1|0\n82|NaN|0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        list(CinC2019Adapter(cinc_dir).iter_subjects())

    # 2. Вложенный реестр Tolife + ошибка на inf в event_time_sec.
    tl_nested = tmp_path / "tolife_nested"
    (tl_nested / "subjects").mkdir(parents=True)
    (tl_nested / "meta").mkdir(parents=True)
    (tl_nested / "subjects" / "c1.csv").write_text(
        "t_sec,SHRI,BRI,PRVI,MI\n0,1.0,1.0,0.5,0.2\n86400,1.1,1.2,0.4,0.1\n",
        encoding="utf-8",
    )
    (tl_nested / "meta" / "exacerbations_register.csv").write_text(
        "subject_id,event_time_sec\nc1,86400\n",
        encoding="utf-8",
    )
    tl_shard = compile_adapter_to_shard(TolifeCopdAdapter(tl_nested), tmp_path / "tl_nested_shard")
    tl_ev = read_events_parquet(tl_shard / "events.parquet")
    assert len(tl_ev) == 1 and tl_ev[0].subject_id == "c1" and tl_ev[0].event_time_sec == 86400.0

    (tl_nested / "meta" / "exacerbations_register.csv").write_text(
        "subject_id,event_time_sec\nc1,inf\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        list(TolifeCopdAdapter(tl_nested).iter_subjects())

    # 3. Parquet: bool-колонка исключена, timestamp переведён в секунды, строковый t_sec -> ValueError.
    pq_ok = tmp_path / "ok.parquet"
    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 1, 0, 5, tzinfo=timezone.utc)
    pq.write_table(
        pa.table(
            {
                "timestamp": pa.array([t0, t1], type=pa.timestamp("us", tz="UTC")),
                "HR": pa.array([70.0, 72.0], type=pa.float64()),
                "flag": pa.array([True, False], type=pa.bool_()),
            }
        ),
        pq_ok,
    )
    n_rows, cols = read_tabular_file(pq_ok)
    assert n_rows == 2
    assert "flag" not in cols
    assert "HR" in cols
    t_vals = extract_time_column(cols, n_rows)
    assert (t_vals[1] - t_vals[0]) == pytest.approx(300.0)

    pq_bad_time = tmp_path / "bad_time.parquet"
    pq.write_table(pa.table({"t_sec": ["a", "b"], "HR": [70.0, 72.0]}), pq_bad_time)
    with pytest.raises(ValueError):
        read_tabular_file(pq_bad_time)
