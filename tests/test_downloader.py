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
    assert len(DATASET_REGISTRY) == 9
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
