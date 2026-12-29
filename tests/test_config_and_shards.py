"""Тесты конфигурации, пресетов режимов и изолированного ShardFormat v1."""

from __future__ import annotations

import dataclasses
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from medaittt.config import ModelConfig, MonitorRegimePreset, REGIME_PRESETS
from medaittt.shards import io as shard_io
from medaittt.shards.io import TokenShardReader, TokenShardWriter
from medaittt.shards.schema import (
    EXO_DIM,
    EXO_MASK_DIM,
    NO_WAVE_OFFSET,
    NUM_CHANNELS,
    TOKEN_DTYPE,
    WAVE_CHANNELS,
    WAVE_SAMPLES,
    ClinicalEventRecord,
    TokenBatch,
    assign_subject_split,
    read_events_parquet,
    write_events_parquet,
)


def _make_tokens(
    n_tokens: int,
    seed: int,
    t0: float = 1_700_000_000.0,
    dt: float = 300.0,
) -> np.ndarray:
    """Создаёт детерминированный массив макро-токенов фиксированного формата."""
    rng = np.random.default_rng(seed)
    tokens = np.zeros(n_tokens, dtype=TOKEN_DTYPE)
    tokens["t_sec"] = t0 + np.arange(n_tokens, dtype=np.float64) * dt
    tokens["dt_sec"] = np.full(n_tokens, dt, dtype=np.float32)
    tokens["x_num"] = rng.normal(0.0, 1.0, size=(n_tokens, NUM_CHANNELS)).astype(np.float32)
    tokens["m_num"] = rng.integers(0, 2, size=(n_tokens, NUM_CHANNELS)).astype(np.float32)
    tokens["delta_num"] = rng.uniform(0.0, 600.0, size=(n_tokens, NUM_CHANNELS)).astype(np.float32)
    tokens["sqi"] = rng.uniform(0.2, 1.0, size=n_tokens).astype(np.float32)
    tokens["u_exo"] = rng.normal(0.0, 0.5, size=(n_tokens, EXO_DIM)).astype(np.float32)
    tokens["m_exo"] = rng.integers(0, 2, size=(n_tokens, EXO_MASK_DIM)).astype(np.float32)
    tokens["wave_offset"] = np.full(n_tokens, NO_WAVE_OFFSET, dtype=np.int64)
    return tokens


def _make_waves(n_waves: int, seed: int) -> np.ndarray:
    """Создаёт детерминированные волновые окна в точности float16."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.0, 1.0, size=(n_waves, WAVE_CHANNELS, WAVE_SAMPLES))
    return raw.astype(np.float16)


def _assert_token_batch_matches(
    batch: TokenBatch,
    tokens: np.ndarray,
    start: int,
    length: int,
    expected_waves: np.ndarray | None = None,
    wave_positions: list[int] | None = None,
) -> None:
    """Проверяет полное совпадение всех полей TokenBatch с исходными данными и паддингом."""
    n_tokens = len(tokens)
    actual_len = max(0, min(length, n_tokens - start))

    assert batch.t_sec.dtype == torch.float64
    assert batch.t_sec.shape == (length,)
    assert batch.dt_sec.dtype == torch.float32
    assert batch.dt_sec.shape == (length,)
    assert batch.x_num.shape == (length, NUM_CHANNELS)
    assert batch.m_num.shape == (length, NUM_CHANNELS)
    assert batch.delta_num.shape == (length, NUM_CHANNELS)
    assert batch.sqi.shape == (length,)
    assert batch.u_exo.shape == (length, EXO_DIM)
    assert batch.m_exo.shape == (length, EXO_MASK_DIM)
    assert batch.x_wave.shape == (length, WAVE_CHANNELS, WAVE_SAMPLES)
    assert batch.x_wave.dtype == torch.float32
    assert batch.m_wave.shape == (length,)
    assert batch.m_wave.dtype == torch.float32
    assert batch.valid_mask.dtype == torch.bool
    assert batch.valid_mask.shape == (length,)

    if actual_len > 0:
        assert torch.all(batch.valid_mask[:actual_len]).item() is True
        sl = tokens[start : start + actual_len]
        np.testing.assert_allclose(batch.t_sec[:actual_len].numpy(), sl["t_sec"], rtol=0, atol=0)
        np.testing.assert_allclose(batch.dt_sec[:actual_len].numpy(), sl["dt_sec"], rtol=0, atol=0)
        np.testing.assert_allclose(batch.x_num[:actual_len].numpy(), sl["x_num"], rtol=0, atol=0)
        np.testing.assert_allclose(batch.m_num[:actual_len].numpy(), sl["m_num"], rtol=0, atol=0)
        np.testing.assert_allclose(
            batch.delta_num[:actual_len].numpy(), sl["delta_num"], rtol=0, atol=0
        )
        np.testing.assert_allclose(batch.sqi[:actual_len].numpy(), sl["sqi"], rtol=0, atol=0)
        np.testing.assert_allclose(batch.u_exo[:actual_len].numpy(), sl["u_exo"], rtol=0, atol=0)
        np.testing.assert_allclose(batch.m_exo[:actual_len].numpy(), sl["m_exo"], rtol=0, atol=0)

        wave_map: dict[int, np.ndarray] = {}
        if expected_waves is not None:
            positions = (
                list(range(n_tokens)) if wave_positions is None else list(wave_positions)
            )
            for row_i, tok_i in enumerate(positions):
                wave_map[tok_i] = expected_waves[row_i].astype(np.float32)

        for local_i in range(actual_len):
            tok_i = start + local_i
            if tok_i in wave_map:
                assert batch.m_wave[local_i].item() == 1.0
                np.testing.assert_allclose(
                    batch.x_wave[local_i].numpy(), wave_map[tok_i], rtol=0, atol=0
                )
            else:
                assert batch.m_wave[local_i].item() == 0.0
                assert torch.count_nonzero(batch.x_wave[local_i]).item() == 0

    if actual_len < length:
        assert torch.any(batch.valid_mask[actual_len:]).item() is False
        for tensor in (
            batch.t_sec,
            batch.dt_sec,
            batch.x_num,
            batch.m_num,
            batch.delta_num,
            batch.sqi,
            batch.u_exo,
            batch.m_exo,
            batch.x_wave,
            batch.m_wave,
        ):
            assert torch.count_nonzero(tensor[actual_len:]).item() == 0


def test_model_config_base_12m_and_fingerprint() -> None:
    """Проверяет поля base_12m(), tiny() и чувствительность SHA-256 fingerprint."""
    base = ModelConfig.base_12m()
    assert base.d_model == 384
    assert base.ssm_expand == 2
    assert base.n_modes == 8
    assert base.ttt_mlp_hidden == 768
    assert base.swiglu_hidden == 1536
    assert base.lora_max_rank == 16
    assert base.jepa_horizons == (1, 4, 12)
    assert base.d_sel_rank > 0

    tiny = ModelConfig.tiny()
    assert 0 < tiny.d_model < base.d_model
    assert tiny.jepa_horizons == (1, 4, 12)
    assert tiny.fingerprint() != base.fingerprint()

    fp = base.fingerprint()
    assert re.fullmatch(r"[0-9a-f]{64}", fp) is not None
    assert fp == ModelConfig.base_12m().fingerprint()

    mutations: dict[str, object] = {
        "d_model": 385,
        "ssm_expand": 3,
        "n_modes": 9,
        "d_sel_rank": base.d_sel_rank + 1,
        "ttt_mlp_hidden": 769,
        "swiglu_hidden": 1537,
        "lora_max_rank": 17,
        "jepa_horizons": (1, 4, 8),
    }
    for field_name, new_value in mutations.items():
        changed = dataclasses.replace(base, **{field_name: new_value})
        assert changed.fingerprint() != fp, f"fingerprint не изменился для {field_name}"


def test_model_config_validation() -> None:
    """Отклоняет некорректные нулевые и отрицательные параметры конфигурации."""
    with pytest.raises(ValueError):
        dataclasses.replace(ModelConfig.tiny(), d_model=0)
    with pytest.raises(ValueError):
        dataclasses.replace(ModelConfig.tiny(), jepa_horizons=())
    with pytest.raises(ValueError):
        dataclasses.replace(ModelConfig.tiny(), jepa_horizons=(1, 0))


def test_regime_presets_match_spec_table_5_1() -> None:
    """Сверяет все 5 пресетов временных шкал с таблицей 5.1 спецификации."""
    expected = {
        "intraop_fast": MonitorRegimePreset(
            name="intraop_fast",
            dt_nominal_sec=30.0,
            skip_initial_sec=900.0,
            t_cal_sec=1800.0,
            window_sec=1200.0,
            stride_sec=120.0,
            ttt_batch_size=16,
            max_rank_cap=8,
            k_persist=2,
        ),
        "icu_hourly": MonitorRegimePreset(
            name="icu_hourly",
            dt_nominal_sec=3600.0,
            skip_initial_sec=0.0,
            t_cal_sec=43200.0,
            window_sec=21600.0,
            stride_sec=3600.0,
            ttt_batch_size=8,
            max_rank_cap=2,
            k_persist=2,
        ),
        "wearable_5min": MonitorRegimePreset(
            name="wearable_5min",
            dt_nominal_sec=300.0,
            skip_initial_sec=0.0,
            t_cal_sec=604800.0,
            window_sec=172800.0,
            stride_sec=14400.0,
            ttt_batch_size=32,
            max_rank_cap=16,
            k_persist=3,
        ),
        "wearable_short": MonitorRegimePreset(
            name="wearable_short",
            dt_nominal_sec=300.0,
            skip_initial_sec=0.0,
            t_cal_sec=86400.0,
            window_sec=21600.0,
            stride_sec=1800.0,
            ttt_batch_size=32,
            max_rank_cap=16,
            k_persist=2,
        ),
        "chronic_daily": MonitorRegimePreset(
            name="chronic_daily",
            dt_nominal_sec=86400.0,
            skip_initial_sec=0.0,
            t_cal_sec=1814400.0,
            window_sec=1209600.0,
            stride_sec=86400.0,
            ttt_batch_size=8,
            max_rank_cap=4,
            k_persist=2,
        ),
    }
    assert set(REGIME_PRESETS.keys()) == set(expected.keys())
    for key, exp_preset in expected.items():
        assert REGIME_PRESETS[key] == exp_preset

    assert REGIME_PRESETS["icu_hourly"].max_rank_cap == 2
    assert REGIME_PRESETS["chronic_daily"].dt_nominal_sec == 86400.0
    assert REGIME_PRESETS["intraop_fast"].skip_initial_sec == 900.0


def test_assign_subject_split_deterministic() -> None:
    """Проверяет детерминизм, границы val_ratio и валидацию входов сплита."""
    first = assign_subject_split("wildppg", "subj_001", val_ratio=0.15)
    second = assign_subject_split("wildppg", "subj_001", val_ratio=0.15)
    assert first == second
    assert first in {"pretrain_train", "pretrain_val"}

    assert assign_subject_split("wildppg", "subj_001", val_ratio=0.0) == "pretrain_train"
    assert assign_subject_split("wildppg", "subj_001", val_ratio=1.0) == "pretrain_val"

    with pytest.raises(ValueError):
        assign_subject_split("wildppg", "subj_001", val_ratio=-0.01)
    with pytest.raises(ValueError):
        assign_subject_split("wildppg", "subj_001", val_ratio=1.01)
    with pytest.raises(ValueError):
        assign_subject_split("", "subj_001")
    with pytest.raises(ValueError):
        assign_subject_split("wildppg", "")


def test_shard_writer_reader_roundtrip_mixed_waves_and_padding(tmp_path: Path) -> None:
    """Проверяет запись и чтение 3 субъектов с плотными, отсутствующими и разреженными волнами."""
    shard_dir = tmp_path / "mixed_shard"
    tok0 = _make_tokens(10, seed=1)
    waves0 = _make_waves(10, seed=101)
    tok1 = _make_tokens(6, seed=2)
    tok2 = _make_tokens(8, seed=3)
    sparse_indices = np.array([1, 4, 7], dtype=np.int64)
    waves2 = _make_waves(3, seed=103)

    with TokenShardWriter(shard_dir, dataset_id="unit_ds", val_ratio=0.5) as writer:
        writer.append_subject("s0", tok0, waves=waves0)
        writer.append_subject("s1", tok1, waves=None)
        writer.append_subject("s2", tok2, waves=waves2, wave_indices=sparse_indices)
        manifest_path = writer.finalize()

    assert manifest_path == shard_dir / "manifest.json"
    raw_manifest = manifest_path.read_bytes()
    assert not raw_manifest.startswith(b"\xef\xbb\xbf")
    manifest = json.loads(raw_manifest.decode("utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["total_tokens"] == 24
    assert manifest["total_waves"] == 13

    with TokenShardReader(shard_dir) as reader:
        assert isinstance(reader._tokens_mmap, np.memmap)
        assert reader._tokens_mmap.mode == "r"

        subjects = reader.list_subjects(None)
        assert len(subjects) == 3
        train_subjects = reader.list_subjects("pretrain_train")
        val_subjects = reader.list_subjects("pretrain_val")
        assert len(train_subjects) + len(val_subjects) == 3
        for subj in subjects:
            assert subj.split == assign_subject_split("unit_ds", subj.subject_id, val_ratio=0.5)

        assert subjects[0].has_waves is True
        assert subjects[1].has_waves is False
        assert subjects[2].has_waves is True

        # Полное окно с плотными волнами
        batch0 = reader.read_window(0, start=0, length=10)
        _assert_token_batch_matches(batch0, tok0, start=0, length=10, expected_waves=waves0)

        # Чтение с паддингом хвоста для субъекта без волн
        batch1 = reader.read_window(1, start=4, length=10)
        _assert_token_batch_matches(batch1, tok1, start=4, length=10, expected_waves=None)

        # Разреженные волны + паддинг за границей субъекта
        batch2 = reader.read_window(2, start=2, length=8)
        _assert_token_batch_matches(
            batch2,
            tok2,
            start=2,
            length=8,
            expected_waves=waves2,
            wave_positions=sparse_indices.tolist(),
        )

        # Старт строго за границей субъекта возвращает полностью невалидный нулевой батч
        batch_empty = reader.read_window(1, start=10, length=4)
        _assert_token_batch_matches(batch_empty, tok1, start=10, length=4, expected_waves=None)

        with pytest.raises(IndexError):
            reader.read_window(3, start=0, length=2)
        with pytest.raises(ValueError):
            reader.read_window(0, start=-1, length=2)
        with pytest.raises(ValueError):
            reader.read_window(0, start=0, length=0)


def test_numeric_only_shard_has_no_waves_file(tmp_path: Path) -> None:
    """Проверяет отсутствие waves.fp16.bin для чисто нумерического шарда."""
    shard_dir = tmp_path / "numeric_only"
    tok0 = _make_tokens(5, seed=11)
    tok1 = _make_tokens(4, seed=12)

    with TokenShardWriter(shard_dir, dataset_id="numeric_ds") as writer:
        writer.append_subject("n0", tok0, waves=None)
        writer.append_subject("n1", tok1, waves=None)
        writer.finalize()

    assert (shard_dir / "manifest.json").exists()
    assert (shard_dir / "tokens.bin").exists()
    assert not (shard_dir / "waves.fp16.bin").exists()

    with TokenShardReader(shard_dir) as reader:
        batch = reader.read_window(0, start=0, length=6)
        _assert_token_batch_matches(batch, tok0, start=0, length=6, expected_waves=None)


def test_shard_writer_rejects_invalid_inputs(tmp_path: Path) -> None:
    """Проверяет защиту от пустых субъектов, дубликатов и пустого шарда."""
    shard_dir = tmp_path / "invalid_shard"
    with TokenShardWriter(shard_dir, dataset_id="ds") as writer:
        with pytest.raises(ValueError):
            writer.finalize()
        with pytest.raises(ValueError):
            writer.append_subject("s0", _make_tokens(0, seed=1))
        writer.append_subject("s0", _make_tokens(3, seed=2))
        with pytest.raises(ValueError):
            writer.append_subject("s0", _make_tokens(3, seed=3))
        writer.finalize()
        with pytest.raises(RuntimeError):
            writer.append_subject("s1", _make_tokens(2, seed=4))


def test_token_shard_reader_is_isolated_from_events_parquet() -> None:
    """Гарантирует полное отсутствие ссылок на events.parquet в TokenShardReader и модуле io."""
    reader_src = inspect.getsource(TokenShardReader)
    io_src = Path(shard_io.__file__).read_text(encoding="utf-8")
    init_params = list(inspect.signature(TokenShardReader.__init__).parameters.keys())

    for forbidden in ("events.parquet", "events_parquet", "ClinicalEventRecord", "read_events"):
        assert forbidden not in reader_src
        assert forbidden not in io_src
        assert all(forbidden not in param for param in init_params)


def test_events_parquet_roundtrip_and_validation(tmp_path: Path) -> None:
    """Проверяет круговую сериализацию ClinicalEventRecord в Parquet и валидацию схемы."""
    events = [
        ClinicalEventRecord(
            subject_id="s0",
            event_time_sec=1_700_003_600.5,
            event_type="sepsis_onset",
            censor_time_sec=1_700_010_000.0,
        ),
        ClinicalEventRecord(
            subject_id="s1",
            event_time_sec=1_700_007_200.0,
            event_type="hypotension",
            censor_time_sec=None,
        ),
    ]
    events_path = tmp_path / "events.parquet"
    write_events_parquet(events_path, events)
    loaded = read_events_parquet(events_path)
    assert loaded == events

    empty_path = tmp_path / "empty_events.parquet"
    write_events_parquet(empty_path, [])
    assert read_events_parquet(empty_path) == []

    bad_path = tmp_path / "bad_events.parquet"
    pq.write_table(pa.table({"subject_id": ["s0"]}), bad_path)
    with pytest.raises(ValueError):
        read_events_parquet(bad_path)


def test_regime_preset_rejects_nan_inf_and_bad_types() -> None:
    """Отклоняет NaN, inf, -inf, bool и строки в вещественных полях MonitorRegimePreset."""
    base = REGIME_PRESETS["intraop_fast"]
    bad_positive: list[object] = [float("nan"), float("inf"), float("-inf"), True, False, "30", 0.0, -5.0]
    for field_name in ("dt_nominal_sec", "t_cal_sec", "window_sec", "stride_sec"):
        for bad_val in bad_positive:
            with pytest.raises(ValueError):
                dataclasses.replace(base, **{field_name: bad_val})

    bad_nonneg: list[object] = [float("nan"), float("inf"), float("-inf"), True, False, "0", -1.0]
    for bad_val in bad_nonneg:
        with pytest.raises(ValueError):
            dataclasses.replace(base, skip_initial_sec=bad_val)


def test_reader_rejects_corrupted_manifest_and_closes_mmap_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Проверяет отклонение битого манифеста и закрытие tokens.bin mmap при сбое инициализации."""
    shard_dir = tmp_path / "corrupt_shard"
    with TokenShardWriter(shard_dir, dataset_id="ds") as writer:
        writer.append_subject("s0", _make_tokens(5, seed=7), waves=_make_waves(5, seed=70))
        manifest_path = writer.finalize()

    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. total_waves < 0
    bad_neg_waves = json.loads(json.dumps(original_manifest))
    bad_neg_waves["total_waves"] = -1
    manifest_path.write_text(json.dumps(bad_neg_waves), encoding="utf-8")
    with pytest.raises(ValueError):
        TokenShardReader(shard_dir)

    # 2. token_offset < 0
    bad_neg_offset = json.loads(json.dumps(original_manifest))
    bad_neg_offset["subjects"][0]["token_offset"] = -1
    manifest_path.write_text(json.dumps(bad_neg_offset), encoding="utf-8")
    with pytest.raises(ValueError):
        TokenShardReader(shard_dir)

    # 3. token_offset + n_tokens > total_tokens
    bad_overflow = json.loads(json.dumps(original_manifest))
    bad_overflow["subjects"][0]["token_offset"] = 2
    bad_overflow["subjects"][0]["n_tokens"] = 5
    manifest_path.write_text(json.dumps(bad_overflow), encoding="utf-8")
    with pytest.raises(ValueError):
        TokenShardReader(shard_dir)

    # 4. n_tokens <= 0
    bad_zero_len = json.loads(json.dumps(original_manifest))
    bad_zero_len["subjects"][0]["n_tokens"] = 0
    manifest_path.write_text(json.dumps(bad_zero_len), encoding="utf-8")
    with pytest.raises(ValueError):
        TokenShardReader(shard_dir)

    # 5. Сбой при открытии waves.fp16.bin должен закрыть уже открытый tokens.bin mmap
    manifest_path.write_text(json.dumps(original_manifest), encoding="utf-8")
    close_calls = 0
    orig_close = TokenShardReader.close

    def _spy_close(self: TokenShardReader) -> None:
        nonlocal close_calls
        close_calls += 1
        orig_close(self)

    monkeypatch.setattr(TokenShardReader, "close", _spy_close)
    (shard_dir / "waves.fp16.bin").unlink()
    with pytest.raises(FileNotFoundError):
        TokenShardReader(shard_dir)
    assert close_calls >= 1
    # На Windows удаление tokens.bin проходит только если mmap действительно закрыт.
    (shard_dir / "tokens.bin").unlink()


def test_shard_writer_validates_token_subfield_shapes_and_types(tmp_path: Path) -> None:
    """Отклоняет структурированные массивы с неверной формой или скалярным типом субполей."""
    bad_shape_dtype = np.dtype(
        [
            ("t_sec", "<f8"),
            ("dt_sec", "<f4"),
            ("x_num", "<f4", (1,)),
            ("m_num", "<f4", (NUM_CHANNELS,)),
            ("delta_num", "<f4", (NUM_CHANNELS,)),
            ("sqi", "<f4"),
            ("u_exo", "<f4", (EXO_DIM,)),
            ("m_exo", "<f4", (EXO_MASK_DIM,)),
            ("wave_offset", "<i8"),
        ],
        align=False,
    )
    bad_scalar_dtype = np.dtype(
        [
            ("t_sec", "<f8"),
            ("dt_sec", "<f4"),
            ("x_num", "<f8", (NUM_CHANNELS,)),
            ("m_num", "<f4", (NUM_CHANNELS,)),
            ("delta_num", "<f4", (NUM_CHANNELS,)),
            ("sqi", "<f4"),
            ("u_exo", "<f4", (EXO_DIM,)),
            ("m_exo", "<f4", (EXO_MASK_DIM,)),
            ("wave_offset", "<i8"),
        ],
        align=False,
    )
    bad_t_dtype = np.dtype(
        [
            ("t_sec", "<i8"),
            ("dt_sec", "<f4"),
            ("x_num", "<f4", (NUM_CHANNELS,)),
            ("m_num", "<f4", (NUM_CHANNELS,)),
            ("delta_num", "<f4", (NUM_CHANNELS,)),
            ("sqi", "<f4"),
            ("u_exo", "<f4", (EXO_DIM,)),
            ("m_exo", "<f4", (EXO_MASK_DIM,)),
            ("wave_offset", "<i8"),
        ],
        align=False,
    )

    for idx, dtype in enumerate((bad_shape_dtype, bad_scalar_dtype, bad_t_dtype)):
        with TokenShardWriter(tmp_path / f"bad_dtype_{idx}", dataset_id="ds") as writer:
            with pytest.raises(ValueError):
                writer.append_subject("s0", np.zeros(3, dtype=dtype))


def test_shard_writer_sparse_waves_without_wave_indices(tmp_path: Path) -> None:
    """Проверяет строгий маппинг локальных wave_offset при wave_indices=None и k_waves < n_tokens."""
    # Переставленные валидные локальные смещения: токен 1 -> waves[1], токен 3 -> waves[0]
    shard_dir = tmp_path / "permuted_waves"
    tokens = _make_tokens(5, seed=21)
    tokens["wave_offset"] = np.array([-1, 1, -1, 0, -1], dtype=np.int64)
    waves = _make_waves(2, seed=22)

    with TokenShardWriter(shard_dir, dataset_id="ds") as writer:
        writer.append_subject("s0", tokens, waves=waves)
        writer.finalize()

    with TokenShardReader(shard_dir) as reader:
        batch = reader.read_window(0, start=0, length=5)
        assert batch.m_wave.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0]
        np.testing.assert_allclose(batch.x_wave[1].numpy(), waves[1].astype(np.float32), rtol=0, atol=0)
        np.testing.assert_allclose(batch.x_wave[3].numpy(), waves[0].astype(np.float32), rtol=0, atol=0)

    # Неоднозначные и невалидные случаи должны отклоняться ValueError
    invalid_offsets = [
        np.array([-1, -1, -1, -1, -1], dtype=np.int64),
        np.array([-1, 0, -1, 0, -1], dtype=np.int64),
        np.array([-1, 0, -1, 2, -1], dtype=np.int64),
        np.array([-1, 0, -1, -1, -1], dtype=np.int64),
    ]
    for idx, offsets in enumerate(invalid_offsets):
        bad_tokens = _make_tokens(5, seed=30 + idx)
        bad_tokens["wave_offset"] = offsets
        with TokenShardWriter(tmp_path / f"bad_sparse_{idx}", dataset_id="ds") as writer:
            with pytest.raises(ValueError):
                writer.append_subject("s0", bad_tokens, waves=waves)


def test_shard_writer_is_atomic_and_preserves_existing_shard_on_abort(tmp_path: Path) -> None:
    """Прерванная перезапись не портит готовый шард, а финализация без волн удаляет старый waves.fp16.bin."""
    shard_dir = tmp_path / "atomic_shard"
    orig_tokens = _make_tokens(6, seed=101)
    orig_waves = _make_waves(6, seed=202)
    with TokenShardWriter(shard_dir, dataset_id="ds") as writer:
        writer.append_subject("s0", orig_tokens, waves=orig_waves)
        writer.finalize()

    manifest_path = shard_dir / "manifest.json"
    tokens_path = shard_dir / "tokens.bin"
    waves_path = shard_dir / "waves.fp16.bin"
    ref_manifest = manifest_path.read_bytes()
    ref_tokens = tokens_path.read_bytes()
    ref_waves = waves_path.read_bytes()

    # Имитация Ctrl+C при повторном запуске: до и после записи субъекта без вызова finalize().
    with pytest.raises(RuntimeError, match="Simulated Ctrl\\+C"):
        with TokenShardWriter(shard_dir, dataset_id="ds") as aborted_writer:
            aborted_writer.append_subject("s_new", _make_tokens(4, seed=303), waves=_make_waves(4, seed=404))
            raise RuntimeError("Simulated Ctrl+C")

    assert list(shard_dir.glob("*.tmp")) == []
    assert manifest_path.read_bytes() == ref_manifest
    assert tokens_path.read_bytes() == ref_tokens
    assert waves_path.read_bytes() == ref_waves
    with TokenShardReader(shard_dir) as reader:
        subjects = reader.list_subjects()
        assert len(subjects) == 1
        assert subjects[0].subject_id == "s0"
        assert subjects[0].n_tokens == 6
        assert subjects[0].has_waves is True
        batch = reader.read_window(0, start=0, length=6)
        assert batch.m_wave.tolist() == [1.0] * 6

    # Перекомпиляция того же шарда без волн должна удалить устаревший waves.fp16.bin.
    with TokenShardWriter(shard_dir, dataset_id="ds") as writer_no_waves:
        writer_no_waves.append_subject("s0", _make_tokens(3, seed=505), waves=None)
        writer_no_waves.finalize()

    assert list(shard_dir.glob("*.tmp")) == []
    assert not waves_path.exists()
    manifest_after = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest_after["total_tokens"] == 3
    assert manifest_after["has_waves"] is False
    assert manifest_after["total_waves"] == 0
    with TokenShardReader(shard_dir) as reader_after:
        subjects_after = reader_after.list_subjects()
        assert len(subjects_after) == 1
        assert subjects_after[0].n_tokens == 3
        assert subjects_after[0].has_waves is False
        assert reader_after.read_window(0, start=0, length=3).m_wave.tolist() == [0.0, 0.0, 0.0]
