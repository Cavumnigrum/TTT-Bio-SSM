"""Офлайн-тесты безопасного HTTPS-загрузчика, Zip Slip и конвертеров `.mat`/`.edf`/`.zip`/VitalDB."""

from __future__ import annotations

import gzip
import io
import math
import ssl
import subprocess
import sys
import urllib.error
import zipfile
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from medaittt.shards.adapters import compile_adapter_to_shard
from medaittt.shards.download import (
    DATASET_REGISTRY,
    BidmcWaveAdapter,
    convert_stanford_covid_zip,
    download_and_compile_dataset,
    read_edf_signals,
    safe_extract_zip,
    validate_https_url,
)
from medaittt.shards.download.transport import download_https_file, fetch_https_bytes
from medaittt.shards.io import TokenShardReader
from medaittt.shards.schema import read_events_parquet


def _make_mini_edf_bytes(signal_vals: np.ndarray, *, label: str = "Resp", fs_hz: float = 10.0) -> bytes:
    """Формирует валидный одноканальный файл EDF в памяти для проверки парсера."""
    n_samples = int(signal_vals.shape[0])
    n_records = 1
    dur = float(n_samples) / fs_hz
    header_bytes = 256 + 256
    phys_min, phys_max = -100.0, 100.0
    dig_min, dig_max = -32768, 32767
    scaled = np.clip((signal_vals - phys_min) / (phys_max - phys_min) * (dig_max - dig_min) + dig_min, dig_min, dig_max)
    pcm = np.round(scaled).astype("<i2").tobytes()

    def _pad(text: str, width: int) -> bytes:
        return text.ljust(width)[:width].encode("ascii")

    hdr = b"".join(
        [
            _pad("0", 8),
            _pad("X X X X", 80),
            _pad("Startdate X X X", 80),
            _pad("01.01.20", 8),
            _pad("00.00.00", 8),
            _pad(str(header_bytes), 8),
            _pad("", 44),
            _pad(str(n_records), 8),
            _pad(f"{dur:.2f}", 8),
            _pad("1", 4),
            _pad(label, 16),
            _pad("transducer", 80),
            _pad("uV", 8),
            _pad(f"{phys_min:.1f}", 8),
            _pad(f"{phys_max:.1f}", 8),
            _pad(str(dig_min), 8),
            _pad(str(dig_max), 8),
            _pad("none", 80),
            _pad(str(n_samples), 8),
            _pad("", 32),
        ]
    )
    assert len(hdr) == header_bytes
    return hdr + pcm


def test_security_https_only_zip_slip_and_ssl_clock_hint(tmp_path: Path) -> None:
    """Проверяет запрет HTTP/file URL, защиту от Zip Slip и понятную диагностику SSL-часов."""
    for bad_url in ("http://example.com/data.zip", "file:///C:/secret.txt", "https:///no-host"):
        with pytest.raises(ValueError):
            validate_https_url(bad_url)

    # Zip Slip обязан отклоняться без записи файла вне целевого каталога.
    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.csv", "a,b\n1,2\n")
    dest = tmp_path / "extract"
    with pytest.raises(ValueError, match="Zip Slip"):
        safe_extract_zip(bad_zip, dest)
    assert not (tmp_path / "escape.csv").exists()

    # Диагностика просроченного SSL-сертификата из-за сдвинутых системных часов.
    def _expired_opener(_req: object, timeout: float = 10.0) -> None:
        _ = timeout
        raise urllib.error.URLError(
            ssl.SSLCertVerificationError(1, "certificate verify failed: certificate has expired")
        )

    with pytest.raises(RuntimeError, match="Синхронизировать") as exc_info:
        fetch_https_bytes("https://physionet.org/files/challenge-2019/1.0.0/RECORDS", opener=_expired_opener)
    msg = str(exc_info.value)
    assert "wildppg" in msg and "vitaldb" in msg and "tolife_copd" in msg

    with pytest.raises(RuntimeError, match="Синхронизировать"):
        download_https_file("https://physionet.org/files/bidmc/1.0.0/RECORDS", tmp_path / "rec", opener=_expired_opener)


def test_wildppg_mat_downloader_and_shard(tmp_path: Path) -> None:
    """Проверяет конвертацию cell-массивов ``WildPPG.mat`` в валидный Tier 0 шард без BOM."""
    mat_src = tmp_path / "src_wildppg.mat"
    bpm_cells = np.empty((2, 1), dtype=object)
    ppg_cells = np.empty((2, 1), dtype=object)
    alt_cells = np.empty((2, 1), dtype=object)
    bpm_cells[0, 0] = np.full((60, 1), 72.0, dtype=np.float64)
    bpm_cells[1, 0] = np.concatenate([np.full((30, 1), 10.0), np.full((30, 1), 85.0)])
    ppg_cells[0, 0] = np.linspace(0.1, 1.0, 600, dtype=np.float64).reshape(-1, 1)
    ppg_cells[1, 0] = np.linspace(0.2, 1.2, 600, dtype=np.float64).reshape(-1, 1)
    alt_cells[0, 0] = np.full((60, 1), 450.0, dtype=np.float64)
    alt_cells[1, 0] = np.full((60, 1), 460.0, dtype=np.float64)
    scipy.io.savemat(
        str(mat_src),
        {"data_bpm_values": bpm_cells, "data_ppg_wrist": ppg_cells, "data_altitude_values": alt_cells},
    )

    def _fake_dl(_url: str, dst: Path) -> Path:
        dst.write_bytes(mat_src.read_bytes())
        return dst

    shard_dir = download_and_compile_dataset(
        "wildppg",
        tmp_path / "wildppg_shard",
        dt_sec=15.0,
        write_events=False,
        download_fn=_fake_dl,
    )
    assert not (shard_dir / "events.parquet").exists()
    with TokenShardReader(shard_dir) as reader:
        entries = reader.list_subjects()
        assert len(entries) == 2
        b0 = reader.read_window(0, 0, 4)
        assert math.isclose(float(b0.x_num[0, 0]), 72.0, abs_tol=1e-4)
        assert float(b0.m_num[0, 1]) == 1.0  # PPG канал
        b1 = reader.read_window(1, 0, 4)
        # Нефизиологический HR=10 на первых 30 с обязан стать пропуском (m_num=0).
        assert float(b1.m_num[0, 0]) == 0.0
        assert math.isclose(float(b1.x_num[2, 0]), 85.0, abs_tol=1e-4)


def test_vitaldb_gzip_api_filters_artifacts_and_hides_map(tmp_path: Path) -> None:
    """Артефакт катетера ``-8`` не создаёт ложное событие; ``ART_MBP`` скрыт из ``x_num``."""
    cases_csv = "caseid,subjectid\n1,100\n"
    trks_csv = (
        "caseid,tname,tid\n"
        "1,Solar8000/HR,tid_hr\n"
        "1,Solar8000/PLETH_SPO2,tid_spo2\n"
        "1,Solar8000/ART_MBP,tid_mbp\n"
        "1,Orchestra/NEPI_RATE,tid_nepi\n"
    )
    hr_csv = "Time,Solar8000/HR\n2,72\n1500,90\n1560,95\n1620,100\n2000,88\n"
    spo2_csv = "Time,Solar8000/PLETH_SPO2\n2,98\n1500,96\n1560,95\n1620,94\n2000,97\n"
    # Стартовый артефакт -8 на t=2..90 с обязан быть отброшен (<= 20 мм рт. ст.).
    mbp_csv = (
        "Time,Solar8000/ART_MBP\n"
        "2,-8\n30,-8\n90,-8\n"
        "1200,85\n"
        "1500,55\n1530,54\n1560,55\n1590,56\n1620,55\n"
        "2000,75\n"
    )
    nepi_csv = "Time,Orchestra/NEPI_RATE\n2000,0.08\n"
    blobs = {
        "https://api.vitaldb.net/cases": gzip.compress(cases_csv.encode("utf-8")),
        "https://api.vitaldb.net/trks": gzip.compress(trks_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_hr": gzip.compress(hr_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_spo2": gzip.compress(spo2_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_mbp": gzip.compress(mbp_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_nepi": gzip.compress(nepi_csv.encode("utf-8")),
    }

    shard_dir = download_and_compile_dataset(
        "vitaldb",
        tmp_path / "vitaldb_shard",
        max_subjects=1,
        write_events=True,
        fetch_bytes_fn=lambda url: blobs[url],
    )
    events = read_events_parquet(shard_dir / "events.parquet")
    assert len(events) == 1
    assert math.isclose(events[0].event_time_sec, 1500.0, abs_tol=1e-6)
    assert events[0].censor_time_sec is not None
    assert math.isclose(events[0].censor_time_sec, 2000.0, abs_tol=1e-6)
    with TokenShardReader(shard_dir) as reader:
        batch = reader.read_window(0, 0, reader.list_subjects()[0].n_tokens)
        # Значения 54..56 мм рт. ст. из скрытого ART_MBP не должны попасть в каналы x_num.
        present = batch.x_num[batch.m_num > 0.5].numpy()
        assert not np.any((present >= 50.0) & (present <= 60.0))


def test_tolife_zip_respects_index_validity_and_exacerbation_register(tmp_path: Path) -> None:
    """Нули при ``index_validity=0`` становятся ``m_num=0``; даты обострений точны в секундах."""
    zip_path = tmp_path / "tolife.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "index/GERMANY/GER-002/SHRI.csv",
            "Timestamp,hr_mean,hr_std,hr_max,hr_min,index_validity,data_validity\n"
            "2024-06-13T22:00:00Z,0,0,0,0,0,0\n"
            "2024-06-14T22:00:00Z,71.5,5,85,60,1,1\n"
            "2024-06-15T22:00:00Z,0,0,0,0,0,1\n"
            "2024-06-16T22:00:00Z,74.0,6,88,61,1,1\n",
        )
        zf.writestr(
            "index/GERMANY/GER-002/BRI.csv",
            "Timestamp,rf_mean,index_validity,data_validity\n"
            "2024-06-14T22:00:00Z,16.5,1,1\n"
            "2024-06-16T22:00:00Z,19.0,1,1\n",
        )
        zf.writestr(
            "index/exacerbations_all.csv",
            "Date,PatientId,Kit-id,Type,Country\n"
            "2024-06-16,21003,GER-002,Moderate,GERMANY\n",
        )

    shard_dir = download_and_compile_dataset(
        "tolife_copd",
        tmp_path / "tolife_shard",
        download_fn=lambda _url, dst: (dst.write_bytes(zip_path.read_bytes()) and dst) or dst,
    )
    events = read_events_parquet(shard_dir / "events.parquet")
    assert len(events) == 1
    assert events[0].subject_id == "GER-002"
    assert math.isclose(events[0].event_time_sec, 2.0 * 86400.0, abs_tol=1e-6)
    with TokenShardReader(shard_dir) as reader:
        b = reader.read_window(0, 0, reader.list_subjects()[0].n_tokens)
        assert float(b.m_num[0, 0]) == 1.0
        assert math.isclose(float(b.x_num[0, 0]), 71.5, abs_tol=1e-4)
        # Невалидный день 2024-06-15 с нулём не должен содержать нулевой пульс.
        assert not np.any((b.m_num.numpy() > 0.5) & (b.x_num.numpy() == 0.0))


def test_stanford_bidmc_waves_edf_and_cli_lazy_imports(tmp_path: Path) -> None:
    """Проверяет Stanford COVID zip, реальный ``waves.fp16.bin`` BIDMC, EDF-ридер и ленивый CLI."""
    # 1. Stanford COVID Phase 1 zip
    st_zip = tmp_path / "stanford.zip"
    with zipfile.ZipFile(st_zip, "w") as zf:
        zf.writestr(
            "COVID-19-Wearables/U1_hr.csv",
            '"user","datetime","heartrate"\n"U1","2024-08-10 01:00:00",60\n"U1","2024-08-10 01:05:00",80\n',
        )
        zf.writestr(
            "COVID-19-Wearables/U1_steps.csv",
            '"user","datetime","steps"\n"U1","2024-08-10 01:00:00",0\n"U1","2024-08-10 01:05:00",120\n',
        )
        zf.writestr(
            "COVID-19-Wearables/U1_sleep.csv",
            '"user","datetime","stage_duration","stage"\n"U1","2024-08-10 01:00:00",300,"light"\n',
        )
    st_out = convert_stanford_covid_zip(st_zip, tmp_path / "st_tab", bin_dt_sec=300.0)
    assert (st_out / "U1.parquet").is_file()

    # 2. BIDMC волны 125 Гц -> 32 Гц (настоящий waves.fp16.bin!)
    bidmc_dir = tmp_path / "bidmc_raw"
    bidmc_dir.mkdir()
    num_lines = ["Time [s], HR, PULSE, RESP, SpO2"] + [f"{t},75,75,16,98" for t in range(20)]
    (bidmc_dir / "bidmc_01_Numerics.csv").write_text("\n".join(num_lines) + "\n", encoding="utf-8")
    sig_lines = ["Time [s], RESP, PLETH, II, V"]
    for i in range(2500):
        t = i / 125.0
        sig_lines.append(f"{t:.3f},{math.sin(t):.4f},{math.cos(t):.4f},{0.5 * math.sin(2 * t):.4f},0.1")
    (bidmc_dir / "bidmc_01_Signals.csv").write_text("\n".join(sig_lines) + "\n", encoding="utf-8")
    bidmc_shard = compile_adapter_to_shard(BidmcWaveAdapter(bidmc_dir, dt_sec=10.0), tmp_path / "bidmc_shard", write_events=False)
    assert (bidmc_shard / "waves.fp16.bin").is_file()
    with TokenShardReader(bidmc_shard) as reader:
        wb = reader.read_window(0, 0, 2)
        assert tuple(wb.x_wave.shape) == (2, 4, 320)
        assert bool(wb.m_wave.all())

    # 3. Чистый EDF-парсер
    t_sig = np.linspace(0.0, 2.0 * math.pi, 100, dtype=np.float64)
    expected_edf = (50.0 * np.sin(t_sig)).astype(np.float32)
    edf_path = tmp_path / "sample.edf"
    edf_path.write_bytes(_make_mini_edf_bytes(expected_edf, label="Resp", fs_hz=10.0))
    signals, duration = read_edf_signals(edf_path)
    assert math.isclose(duration, 10.0, abs_tol=1e-6)
    assert "Resp" in signals
    arr, fs_hz = signals["Resp"]
    assert math.isclose(fs_hz, 10.0, abs_tol=1e-6)
    assert np.allclose(arr, expected_edf, atol=0.02)

    # 4. CLI --list и сохранение ленивого импорта (без torch/numpy/scipy).
    from medaittt.cli import main as cli_main

    assert cli_main(["download", "--list"]) == 0
    assert len(DATASET_REGISTRY) == 10
    assert "stanford_covid_phase2" in DATASET_REGISTRY
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, medaittt.cli; assert 'torch' not in sys.modules; assert 'numpy' not in sys.modules; assert 'scipy' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"CLI потянул тяжёлые импорты: {proc.stderr}"


class _FakeHttpResponse:
    """Минимальная имитация HTTPResponse для тестов обрыва и Range-докачки."""

    def __init__(self, status: int, headers: dict[str, str], payload: bytes) -> None:
        self.status = status
        self.headers = headers
        self._buf = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _FakeHttpResponse:
        return self

    def __exit__(self, *_args: object) -> None:
        self._buf.close()


def test_download_truncated_stream_resumes_and_migrates_legacy_cache(tmp_path: Path) -> None:
    """Проверяет автодокачку оборванного потока без исключения и миграцию кэша без маркера."""
    full_data = bytes((i * 37) % 256 for i in range(10_000))

    # 1. Имитация тихого обрыва TCP после 4000 из 10000 байт -> Range-докачка хвоста.
    seen_ranges: list[str | None] = []

    def _trunc_opener(req: object, timeout: float = 60.0) -> _FakeHttpResponse:
        _ = timeout
        rng_hdr = req.headers.get("Range") if hasattr(req, "headers") else None  # type: ignore[union-attr]
        seen_ranges.append(rng_hdr)
        if rng_hdr is None:
            return _FakeHttpResponse(200, {"Content-Length": "10000"}, full_data[:4000])
        assert rng_hdr == "bytes=4000-"
        return _FakeHttpResponse(
            206,
            {"Content-Length": "6000", "Content-Range": "bytes 4000-9999/10000"},
            full_data[4000:],
        )

    dst = tmp_path / "trunc.bin"
    out = download_https_file("https://example.com/trunc.bin", dst, show_progress=False, opener=_trunc_opener)
    assert out == dst
    assert dst.read_bytes() == full_data
    assert seen_ranges == [None, "bytes=4000-"]
    assert dst.with_name("trunc.bin.complete.json").is_file()

    # 2. Миграция уже существующего усечённого файла (3500 байт) без .complete.json.
    legacy_dst = tmp_path / "legacy.bin"
    legacy_dst.write_bytes(full_data[:3500])
    legacy_calls: list[str | None] = []

    def _legacy_opener(req: object, timeout: float = 60.0) -> _FakeHttpResponse:
        _ = timeout
        rng_hdr = req.headers.get("Range") if hasattr(req, "headers") else None  # type: ignore[union-attr]
        legacy_calls.append(rng_hdr)
        assert rng_hdr == "bytes=3500-"
        return _FakeHttpResponse(
            206,
            {"Content-Length": "6500", "Content-Range": "bytes 3500-9999/10000"},
            full_data[3500:],
        )

    download_https_file("https://example.com/legacy.bin", legacy_dst, show_progress=False, opener=_legacy_opener)
    assert legacy_dst.read_bytes() == full_data
    assert legacy_calls == ["bytes=3500-"]

    # Повторный вызов при наличии валидного .complete.json не должен обращаться в сеть.
    download_https_file("https://example.com/legacy.bin", legacy_dst, show_progress=False, opener=_legacy_opener)
    assert len(legacy_calls) == 1


def test_wildppg_2d_windows_use_8sec_step(tmp_path: Path) -> None:
    """Для реальной 2D-структуры WildPPG ``(N_win, 200)`` шаг окна равен ``8.0 с``."""
    mat_src = tmp_path / "wildppg_2d.mat"
    bpm_cells = np.empty((1, 1), dtype=object)
    ppg_cells = np.empty((1, 1), dtype=object)
    bpm_cells[0, 0] = np.full((10, 1), 68.0, dtype=np.float64)
    ppg_cells[0, 0] = np.ones((10, 200), dtype=np.float64) * 0.5
    scipy.io.savemat(str(mat_src), {"data_bpm_values": bpm_cells, "data_ppg_wrist": ppg_cells})

    shard_dir = download_and_compile_dataset(
        "wildppg",
        tmp_path / "wildppg_2d_shard",
        dt_sec=16.0,
        write_events=False,
        download_fn=lambda _url, dst: (dst.write_bytes(mat_src.read_bytes()) and dst) or dst,
    )
    with TokenShardReader(shard_dir) as reader:
        entry = reader.list_subjects()[0]
        # 10 окон * 8.0 с = 80.0 с; при bin_dt_sec=16.0 с получаем 5 токенов [0, 16, 32, 48, 64].
        assert entry.n_tokens == 5
        batch = reader.read_window(0, 0, 5)
        assert math.isclose(float(batch.t_sec[-1]), 64.0, abs_tol=1e-6)
        assert math.isclose(float(batch.x_num[0, 0]), 68.0, abs_tol=1e-4)
        assert math.isclose(float(batch.x_num[0, 1]), 0.5, abs_tol=1e-4)


def test_http_416_without_content_range_probes_total_and_2d_inf_no_warning(tmp_path: Path) -> None:
    """HTTP 416 без ``Content-Range`` разрешается зондом ``bytes=0-0``, а ``±inf`` не даёт warning."""
    import email.message
    import warnings
    from medaittt.shards.download.converters import _bin_mean_1d

    full_data = bytes((i * 19) % 256 for i in range(10_000))

    # 1. Уже полный файл без .complete.json -> 416 без Content-Range -> зонд bytes=0-0 -> done без перекачивания.
    exact_dst = tmp_path / "zenodo_exact.zip"
    exact_dst.write_bytes(full_data)
    exact_ranges: list[str | None] = []

    def _exact_opener(req: object, timeout: float = 60.0) -> _FakeHttpResponse:
        _ = timeout
        rng_hdr = req.headers.get("Range") if hasattr(req, "headers") else None  # type: ignore[union-attr]
        exact_ranges.append(rng_hdr)
        if rng_hdr == "bytes=10000-":
            raise urllib.error.HTTPError(
                "https://zenodo.org/api/records/1/files/index.zip/content",
                416,
                "REQUESTED_RANGE_NOT_SATISFIABLE",
                email.message.Message(),
                None,
            )
        assert rng_hdr == "bytes=0-0"
        return _FakeHttpResponse(206, {"Content-Range": "bytes 0-0/10000", "Content-Length": "1"}, full_data[:1])

    download_https_file(
        "https://zenodo.org/api/records/1/files/index.zip/content",
        exact_dst,
        show_progress=False,
        opener=_exact_opener,
    )
    assert exact_ranges == ["bytes=10000-", "bytes=0-0"]
    assert exact_dst.read_bytes() == full_data
    assert exact_dst.with_name("zenodo_exact.zip.complete.json").is_file()

    # 2. Мусорный файл длиннее удалённого -> 416 без Content-Range -> зонд -> сброс и чистая загрузка.
    bad_dst = tmp_path / "zenodo_oversized.zip"
    bad_dst.write_bytes(b"X" * 12_000)
    bad_ranges: list[str | None] = []

    def _oversized_opener(req: object, timeout: float = 60.0) -> _FakeHttpResponse:
        _ = timeout
        rng_hdr = req.headers.get("Range") if hasattr(req, "headers") else None  # type: ignore[union-attr]
        bad_ranges.append(rng_hdr)
        if rng_hdr == "bytes=12000-":
            raise urllib.error.HTTPError(
                "https://zenodo.org/api/records/1/files/index.zip/content",
                416,
                "REQUESTED_RANGE_NOT_SATISFIABLE",
                email.message.Message(),
                None,
            )
        if rng_hdr == "bytes=0-0":
            return _FakeHttpResponse(206, {"Content-Range": "bytes 0-0/10000", "Content-Length": "1"}, full_data[:1])
        assert rng_hdr is None
        return _FakeHttpResponse(200, {"Content-Length": "10000"}, full_data)

    download_https_file(
        "https://zenodo.org/api/records/1/files/index.zip/content",
        bad_dst,
        show_progress=False,
        opener=_oversized_opener,
    )
    assert bad_ranges == ["bytes=12000-", "bytes=0-0", None]
    assert bad_dst.read_bytes() == full_data
    assert bad_dst.with_name("zenodo_oversized.zip.complete.json").is_file()

    # 3. Усреднение 2D-окон с +inf и -inf не выбрасывает RuntimeWarning.
    arr_2d = np.array(
        [
            [2.0, np.inf, -np.inf, 6.0],
            [np.inf, -np.inf, np.nan, np.inf],
        ],
        dtype=np.float64,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        binned = _bin_mean_1d(arr_2d, 2)
    assert len(caught) == 0, f"Неожиданные предупреждения NumPy: {caught}"
    assert math.isclose(float(binned[0]), 4.0, abs_tol=1e-6)
    assert np.isnan(binned[1])


def test_wildppg_wave_adapter_preserves_4ch_waves_imu_temp_and_altitude(tmp_path: Path) -> None:
    """WildPPGWaveAdapter сохраняет 4-канальные волны 25->32 Гц, IMU, Temp и высоту в u_exo."""
    mat_src = tmp_path / "wildppg_full.mat"
    n_subj, n_win = 2, 12
    t_grid = np.linspace(0.0, 8.0, 200, endpoint=False, dtype=np.float64)

    def _make_cells(builder: object) -> np.ndarray:
        cells = np.empty((n_subj, 1), dtype=object)
        for s_idx in range(n_subj):
            cells[s_idx, 0] = builder(s_idx)  # type: ignore[operator]
        return cells

    def _ppg_wave(phase: float) -> np.ndarray:
        rows = np.tile(np.sin(2.0 * np.pi * 1.2 * t_grid + phase), (n_win, 1))
        rows[3, :] = np.nan
        rows[3, :10] = np.inf
        return rows

    payload = {
        "data_bpm_values": _make_cells(lambda s: np.full((n_win, 1), 70.0 + s * 5.0, dtype=np.float64)),
        "data_ppg_wrist": _make_cells(lambda s: _ppg_wave(0.0 + s)),
        "data_ppg_chest": _make_cells(lambda s: _ppg_wave(0.5 + s)),
        "data_ppg_head": _make_cells(lambda s: _ppg_wave(1.0 + s)),
        "data_ppg_ankle": _make_cells(lambda s: _ppg_wave(1.5 + s)),
        "data_temp_wrist": _make_cells(lambda _s: np.full((n_win, 1), 31.0, dtype=np.float64)),
        "data_temp_chest": _make_cells(lambda _s: np.full((n_win, 1), 33.5, dtype=np.float64)),
        "data_temp_head": _make_cells(lambda _s: np.full((n_win, 1), 32.0, dtype=np.float64)),
        "data_temp_ankle": _make_cells(lambda _s: np.full((n_win, 1), 29.5, dtype=np.float64)),
        "data_imu_wrist": _make_cells(lambda _s: np.full((n_win, 1), 0.95, dtype=np.float64)),
        "data_imu_chest": _make_cells(lambda _s: np.full((n_win, 1), 1.02, dtype=np.float64)),
        "data_imu_head": _make_cells(lambda _s: np.full((n_win, 1), 0.98, dtype=np.float64)),
        "data_imu_ankle": _make_cells(lambda _s: np.full((n_win, 1), 1.15, dtype=np.float64)),
        "data_altitude_values": _make_cells(lambda _s: np.full((n_win, 1), 1200.0, dtype=np.float64)),
    }
    scipy.io.savemat(str(mat_src), payload)

    def _fake_dl(_url: str, dst: Path) -> Path:
        dst.write_bytes(mat_src.read_bytes())
        return dst

    shard_dir = download_and_compile_dataset(
        "wildppg",
        tmp_path / "w_shard",
        write_events=False,
        download_fn=_fake_dl,
    )
    assert (shard_dir / "waves.fp16.bin").is_file()
    with TokenShardReader(shard_dir) as reader:
        assert len(reader.list_subjects()) == n_subj
        batch = reader.read_window(0, 0, n_win)
        assert math.isclose(float(batch.t_sec[-1]), 88.0, abs_tol=1e-6)
        valid_steps = [i for i in range(n_win) if i != 3]
        # Окно 3 полностью состоит из NaN/Inf, поэтому PPG_MEAN (канал 1) там честно помечен пропуском.
        assert float(batch.m_num[3, 1]) == 0.0
        assert bool((batch.m_num[valid_steps] == 1.0).all())
        assert bool((batch.m_num[:, [0, 2, 3, 4, 5, 6, 7]] == 1.0).all())
        assert math.isclose(float(batch.x_num[0, 0]), 70.0, abs_tol=1e-4)
        assert math.isclose(float(batch.x_num[0, 2]), 31.0, abs_tol=1e-4)
        assert math.isclose(float(batch.x_num[0, 3]), 33.5, abs_tol=1e-4)
        assert math.isclose(float(batch.x_num[0, 4]), 32.0, abs_tol=1e-4)
        assert math.isclose(float(batch.x_num[0, 5]), 0.95, abs_tol=1e-4)
        assert math.isclose(float(batch.x_num[0, 6]), 1.02, abs_tol=1e-4)
        assert math.isclose(float(batch.x_num[0, 7]), 1.15, abs_tol=1e-4)

        assert math.isclose(float(batch.u_exo[0, 8]), 0.95, abs_tol=1e-4)
        assert math.isclose(float(batch.u_exo[0, 9]), 1.15, abs_tol=1e-4)
        assert math.isclose(float(batch.u_exo[0, 10]), 1.2, abs_tol=1e-4)
        assert math.isclose(float(batch.u_exo[0, 11]), 2.5, abs_tol=1e-4)
        assert bool((batch.m_exo[:, 1:4] == 1.0).all())

        assert tuple(batch.x_wave.shape) == (n_win, 4, 320)
        assert float(batch.m_wave[3]) == 0.0
        valid_steps = [i for i in range(n_win) if i != 3]
        assert bool((batch.m_wave[valid_steps] == 1.0).all())
        waves_np = batch.x_wave[valid_steps].numpy()
        assert np.all(np.isfinite(waves_np))
        for ch_idx in range(4):
            assert float(np.std(waves_np[:, ch_idx, :])) > 0.1
        # Каузальная склейка 2 с префикса + 8 с текущего окна заполняет хвост 256:320 ненулевыми значениями.
        assert float(np.std(batch.x_wave[1, :, 256:320].numpy())) > 0.1

    no_wave_dir = download_and_compile_dataset(
        "wildppg",
        tmp_path / "w_shard_nowave",
        write_events=False,
        include_waves=False,
        download_fn=_fake_dl,
    )
    assert not (no_wave_dir / "waves.fp16.bin").exists()


def test_vitaldb_implicit_500hz_waves_parallel_cache_and_no_art_leak(tmp_path: Path) -> None:
    """VitalDB парсит implicit 500 Гц волны, кэширует треки и никогда не запрашивает SNUADC/ART."""
    cases_csv = "caseid,subjectid\n1,100\n"
    trks_csv = (
        "caseid,tname,tid\n"
        "1,Solar8000/HR,tid_hr\n"
        "1,Solar8000/PLETH_SPO2,tid_spo2\n"
        "1,Solar8000/ART_MBP,tid_mbp\n"
        "1,SNUADC/PLETH,tid_pleth\n"
        "1,SNUADC/ECG_II,tid_ecg\n"
        "1,SNUADC/ART,tid_snuadc_art\n"
    )
    hr_csv = "Time,Solar8000/HR\n0,72\n30,74\n60,76\n"
    spo2_csv = "Time,Solar8000/PLETH_SPO2\n0,98\n30,97\n60,99\n"
    mbp_csv = "Time,Solar8000/ART_MBP\n0,85\n30,82\n60,84\n"

    # Реальный implicit-timestamp формат VitalDB: t0, t1 определяют dt=0.002 (500 Гц), далее ",val".
    n_samples = 60 * 500 + 10
    pleth_lines = ["Time,SNUADC/PLETH", "0,", "0.002,"]
    ecg_lines = ["Time,SNUADC/ECG_II", "0,0.0", "0.002,0.02"]
    for i in range(2, n_samples):
        pleth_lines.append(f",{50.0 + 15.0 * math.sin(i * 0.02):.3f}")
        ecg_lines.append(f",{0.8 * math.sin(i * 0.05):.3f}")
    art_lines = ["Time,SNUADC/ART", "0,99.0", "0.002,99.0"] + [",99.0"] * 100

    blobs = {
        "https://api.vitaldb.net/cases": gzip.compress(cases_csv.encode("utf-8")),
        "https://api.vitaldb.net/trks": gzip.compress(trks_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_hr": gzip.compress(hr_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_spo2": gzip.compress(spo2_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_mbp": gzip.compress(mbp_csv.encode("utf-8")),
        "https://api.vitaldb.net/tid_pleth": gzip.compress(("\n".join(pleth_lines) + "\n").encode("utf-8")),
        "https://api.vitaldb.net/tid_ecg": gzip.compress(("\n".join(ecg_lines) + "\n").encode("utf-8")),
        "https://api.vitaldb.net/tid_snuadc_art": gzip.compress(("\n".join(art_lines) + "\n").encode("utf-8")),
    }
    requested_urls: list[str] = []

    def _fetch(url: str) -> bytes:
        requested_urls.append(url)
        return blobs[url]

    cache_dir = tmp_path / "v_cache"
    shard_dir = download_and_compile_dataset(
        "vitaldb",
        tmp_path / "v_shard",
        raw_cache_dir=cache_dir,
        keep_raw=True,
        max_subjects=1,
        write_events=True,
        include_waves=True,
        max_workers=4,
        fetch_bytes_fn=_fetch,
    )
    assert "https://api.vitaldb.net/tid_snuadc_art" not in requested_urls
    assert (shard_dir / "waves.fp16.bin").is_file()
    assert (cache_dir / "api" / "tracks" / "tid_pleth.gz").is_file()
    assert (cache_dir / "api" / "tracks" / "tid_ecg.gz").is_file()

    with TokenShardReader(shard_dir) as reader:
        n_tok = reader.list_subjects()[0].n_tokens
        batch = reader.read_window(0, 0, n_tok)
        assert tuple(batch.x_wave.shape) == (n_tok, 4, 320)
        assert bool((batch.m_wave >= 0.5).any())
        valid_waves = batch.x_wave[batch.m_wave > 0.5].numpy()
        assert np.all(np.isfinite(valid_waves))
        assert not np.any(np.isclose(valid_waves, 99.0, atol=1.0))
        # Каналы 5 (PLETH_AMP) и 6 (ECG_AMP) рассчитаны из 32 Гц волн.
        assert bool((batch.m_num[:, 5] > 0.5).any())
        assert bool((batch.m_num[:, 6] > 0.5).any())

    # Повторный запуск с тем же raw_cache_dir не должен делать сетевых запросов к трекам.
    requested_urls.clear()
    download_and_compile_dataset(
        "vitaldb",
        tmp_path / "v_shard_cached",
        raw_cache_dir=cache_dir,
        keep_raw=True,
        max_subjects=1,
        write_events=True,
        include_waves=True,
        max_workers=4,
        fetch_bytes_fn=_fetch,
    )
    assert requested_urls == []


def test_stanford_phase2_streaming_handles_blank_first_line_and_nonfitbit_schema(tmp_path: Path) -> None:
    """StanfordPhase2StreamingAdapter потоково читает CSV с пустой 1-й строкой и отклоняет Zip Slip."""
    p2_zip = tmp_path / "phase2.zip"
    with zipfile.ZipFile(p2_zip, "w") as zf:
        zf.writestr(
            "COVID-19-Phase2-Wearables/P100001/Orig_Fitbit_HR.csv",
            "\n"
            "datetime,heartrate\n"
            "2027-11-06 01:00:00,62\n"
            "2027-11-06 01:02:00,10\n"
            "2027-11-06 01:05:00,300\n"
            "2027-11-06 10:00:00,84\n",
        )
        zf.writestr(
            "COVID-19-Phase2-Wearables/P100001/Orig_Fitbit_ST.csv",
            "\n"
            "datetime,steps\n"
            "2027-11-06 01:00:00,0\n"
            "2027-11-06 01:05:00,0\n"
            "2027-11-06 10:00:00,120\n",
        )
        zf.writestr(
            "COVID-19-Phase2-Wearables/P100002/Orig_NonFitbit_HR.csv",
            "\n"
            "device,datetime,heartrate\n"
            "HK Apple Watch,2023-08-31 02:00:00,58\n"
            "HK Apple Watch,2023-08-31 09:00:00,79\n",
        )
        zf.writestr(
            "COVID-19-Phase2-Wearables/P100002/Orig_NonFitbit_ST.csv",
            "\n"
            "device,start_datetime,end_datetime,steps\n"
            "HK Apple Watch,2023-08-31 02:00:00,2023-08-31 02:02:00,0\n"
            "HK Apple Watch,2023-08-31 09:00:00,2023-08-31 09:03:00,65\n",
        )

    cache_dir = tmp_path / "p2_cache"
    shard_dir = download_and_compile_dataset(
        "stanford_covid_phase2",
        tmp_path / "p2_shard",
        raw_cache_dir=cache_dir,
        write_events=False,
        download_fn=lambda _url, dst: (dst.write_bytes(p2_zip.read_bytes()) and dst) or dst,
    )
    # Проверяем отсутствие распакованных CSV на диске (потоковое чтение ZIP).
    assert list(cache_dir.rglob("*.csv")) == []
    with TokenShardReader(shard_dir) as reader:
        entries = reader.list_subjects()
        assert [e.subject_id for e in entries] == ["P100001", "P100002"]
        b0 = reader.read_window(0, 0, entries[0].n_tokens)
        assert math.isclose(float(b0.x_num[0, 0]), 62.0, abs_tol=1e-4)
        assert math.isclose(float(b0.x_num[0, 1]), 62.0, abs_tol=1e-4)
        assert math.isclose(float(b0.u_exo[0, 8]), 0.0, abs_tol=1e-4)
        assert math.isclose(float(b0.u_exo[-1, 8]), 120.0, abs_tol=1e-4)
        assert bool((b0.m_exo[:, 1] == 1.0).all())
        # Нефизиологический пульс 10 и 300 на 01:05 отброшен.
        assert float(b0.m_num[1, 0]) == 0.0

        b1 = reader.read_window(1, 0, entries[1].n_tokens)
        assert math.isclose(float(b1.x_num[0, 0]), 58.0, abs_tol=1e-4)
        assert math.isclose(float(b1.x_num[0, 1]), 58.0, abs_tol=1e-4)
        assert math.isclose(float(b1.u_exo[-1, 8]), 65.0, abs_tol=1e-4)

    # Проверка защиты от Zip Slip в потоковом ридере Phase 2.
    evil_zip = tmp_path / "phase2_evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../evil.csv", "datetime,heartrate\n2024-01-01 00:00:00,70\n")
    with pytest.raises(ValueError, match="Zip Slip"):
        download_and_compile_dataset(
            "stanford_covid_phase2",
            tmp_path / "p2_evil_shard",
            write_events=False,
            download_fn=lambda _url, dst: (dst.write_bytes(evil_zip.read_bytes()) and dst) or dst,
        )


def test_verify_and_repair_zip_heals_zero_hole_via_http_range(tmp_path: Path) -> None:
    """Точечный HTTP Range-ремонт лечит нулевую дыру (Bad CRC-32 + Bad magic) без перекачивания архива."""
    import json
    from medaittt.shards.download import StanfordPhase2StreamingAdapter, verify_and_repair_zip

    clean_zip = tmp_path / "clean_phase2.zip"
    with zipfile.ZipFile(clean_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for i in range(1, 5):
            pid = f"P10000{i}"
            # Достаточный объём текста гарантирует нетривиальный deflate-блок для теста дыры.
            rows = ["", "datetime,heartrate"] + [
                f"2027-11-06 {m // 60:02d}:{m % 60:02d}:00,{60 + (m + i) % 35}" for m in range(300)
            ]
            zf.writestr(f"COVID-19-Phase2-Wearables/{pid}/Orig_Fitbit_HR.csv", "\n".join(rows) + "\n")

    clean_bytes = clean_zip.read_bytes()
    with zipfile.ZipFile(clean_zip, "r") as zf:
        infos = sorted(zf.infolist(), key=lambda item: item.header_offset)
        assert len(infos) == 4
        hole_start = infos[1].header_offset - 16
        hole_end = infos[2].header_offset + 64

    corrupt_zip = tmp_path / "corrupt_phase2.zip"
    corrupt_buf = bytearray(clean_bytes)
    corrupt_buf[hole_start:hole_end] = b"\x00" * (hole_end - hole_start)
    corrupt_zip.write_bytes(bytes(corrupt_buf))
    url = "https://example.com/COVID-19-Phase2-Wearables.zip"
    corrupt_zip.with_name(f"{corrupt_zip.name}.complete.json").write_text(
        json.dumps({"url": url, "size_bytes": len(clean_bytes)}),
        encoding="utf-8",
    )

    seen_ranges: list[tuple[int, int]] = []

    def _range_opener(req: object, timeout: float = 60.0) -> _FakeHttpResponse:
        _ = timeout
        rng_hdr = str(req.headers.get("Range"))  # type: ignore[union-attr]
        assert rng_hdr.startswith("bytes=")
        s_str, e_str = rng_hdr[6:].split("-", 1)
        start, end = int(s_str), int(e_str)
        seen_ranges.append((start, end))
        slice_bytes = clean_bytes[start : end + 1]
        return _FakeHttpResponse(
            206,
            {
                "Content-Length": str(len(slice_bytes)),
                "Content-Range": f"bytes {start}-{end}/{len(clean_bytes)}",
            },
            slice_bytes,
        )

    repaired_spans = verify_and_repair_zip(corrupt_zip, show_progress=False, opener=_range_opener)
    assert repaired_spans >= 1
    assert len(seen_ranges) >= 1
    total_fetched = sum(e - s + 1 for s, e in seen_ranges)
    assert total_fetched < len(clean_bytes)

    adapter = StanfordPhase2StreamingAdapter(corrupt_zip, repair_url=url, opener=_range_opener)
    subjects = [stream.subject_id for stream, _events in adapter.iter_subjects()]
    assert subjects == ["P100001", "P100002", "P100003", "P100004"]


def test_vitaldb_wave_parser_handles_trailing_explicit_timestamp_and_reuses_tabular(tmp_path: Path) -> None:
    """Парсер VitalDB обрабатывает явную финальную метку, ресинк после паузы и кэширует tabular."""
    from medaittt.shards.download.converters import (
        _parse_vitaldb_snuadc_wave,
        fetch_and_convert_vitaldb,
    )

    lines = ["Time,SNUADC/PLETH", "0,10.0", "0.002,20.0"]
    lines.extend(f",{30.0 + (i % 5):.1f}" for i in range(2, 5000))
    # Явная финальная метка (как в реальных SNUADC/*) + ресинк после паузы монитора.
    lines.extend(["10.0,", "20.0,55.0", ",56.0", "20.004,"])
    raw_gz = gzip.compress(("\n".join(lines) + "\n").encode("utf-8"))
    t0_sec, wave = _parse_vitaldb_snuadc_wave(raw_gz, target_fs_hz=32.0)
    assert math.isclose(t0_sec, 0.0, abs_tol=1e-6)
    assert wave.shape[0] >= int(20.0 * 32.0)
    assert math.isclose(float(wave[0]), 28.0, abs_tol=4.5)
    assert math.isclose(float(wave[int(20.0 * 32.0)]), 55.5, abs_tol=1e-3)

    # Проверяем переиспользование валидных parquet/waves.npz и очистку лишнего кейса при сжатии лимита.
    cases_csv = "caseid,subjectid\n1,10\n2,20\n"
    trks_csv = (
        "caseid,tname,tid\n"
        "1,Solar8000/HR,h1\n1,Solar8000/PLETH_SPO2,s1\n1,Solar8000/ART_MBP,m1\n1,SNUADC/PLETH,p1\n"
        "2,Solar8000/HR,h2\n2,Solar8000/PLETH_SPO2,s2\n2,Solar8000/ART_MBP,m2\n2,SNUADC/PLETH,p2\n"
    )
    hr = gzip.compress(b"Time,Solar8000/HR\n0,70\n30,72\n60,74\n")
    sp = gzip.compress(b"Time,Solar8000/PLETH_SPO2\n0,98\n30,98\n60,97\n")
    mb = gzip.compress(b"Time,Solar8000/ART_MBP\n0,85\n30,84\n60,83\n")
    blobs = {
        "https://api.vitaldb.net/cases": gzip.compress(cases_csv.encode("utf-8")),
        "https://api.vitaldb.net/trks": gzip.compress(trks_csv.encode("utf-8")),
        "https://api.vitaldb.net/h1": hr,
        "https://api.vitaldb.net/s1": sp,
        "https://api.vitaldb.net/m1": mb,
        "https://api.vitaldb.net/p1": raw_gz,
        "https://api.vitaldb.net/h2": hr,
        "https://api.vitaldb.net/s2": sp,
        "https://api.vitaldb.net/m2": mb,
        "https://api.vitaldb.net/p2": raw_gz,
    }
    api_dir = tmp_path / "v_api"
    tab_dir = tmp_path / "v_tab"
    fetch_and_convert_vitaldb(api_dir, tab_dir, fetch_bytes_fn=lambda u: blobs[u], max_subjects=2, include_waves=True, max_workers=2)
    c1_pq = tab_dir / "case_0001.parquet"
    c1_npz = tab_dir / "case_0001.waves.npz"
    assert c1_pq.is_file() and c1_npz.is_file()
    assert (tab_dir / "case_0002.parquet").is_file()
    mtime_before = c1_pq.stat().st_mtime_ns
    npz_mtime_before = c1_npz.stat().st_mtime_ns

    # При уменьшении max_subjects до 1 кейс 1 переиспользуется без перезаписи, а кейс 2 удаляется.
    fetch_and_convert_vitaldb(api_dir, tab_dir, fetch_bytes_fn=lambda u: blobs[u], max_subjects=1, include_waves=True, max_workers=2)
    assert c1_pq.stat().st_mtime_ns == mtime_before
    assert c1_npz.stat().st_mtime_ns == npz_mtime_before
    assert not (tab_dir / "case_0002.parquet").exists()
    assert not (tab_dir / "case_0002.waves.npz").exists()
