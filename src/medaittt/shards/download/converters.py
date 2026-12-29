"""Конвертеры реальных сырых форматов Open Access датасетов (`.mat`, `.edf`, `.zip`, gzip REST)."""

from __future__ import annotations

import csv
import gzip
import io
import math
import re
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.io

from medaittt.shards.adapters.base import RawSubjectStream
from medaittt.shards.download.transport import BytesFetchFn, UrlDownloadFn, safe_extract_zip
from medaittt.shards.schema import ClinicalEventRecord

_VITALDB_API_BASE: str = "https://api.vitaldb.net"
_PHYSIONET_CINC_BASE: str = "https://physionet.org/files/challenge-2019/1.0.0"
_PHYSIONET_BIDMC_BASE: str = "https://physionet.org/files/bidmc/1.0.0"
_PHYSIONET_SLEEP_BASE: str = "https://physionet.org/files/sleep-edfx/1.0.0"
_PHYSIONET_BIG_IDEAS_BASE: str = "https://physionet.org/files/big-ideas-glycemic-wearable/1.1.2"
_TOLIFE_CSV_MAP: dict[str, tuple[str, tuple[str, ...], str]] = {
    "SHRI.csv": ("SHRI", ("hr_mean",), "index_validity"),
    "BRI.csv": ("BRI", ("rf_mean",), "index_validity"),
    "PRVI.csv": ("PRVI", ("rmssd",), "index_validity"),
    "MI.csv": ("MI", ("smwd_mean", "walked_dist"), "index_validity"),
}
_VITALDB_NONINVASIVE_MAP: dict[str, tuple[str, ...]] = {
    "HR": ("Solar8000/HR", "Solar8000/PLETH_HR"),
    "SpO2": ("Solar8000/PLETH_SPO2",),
    "Resp": ("Solar8000/RR_CO2", "Solar8000/VENT_RR", "Primus/RR_CO2"),
    "Temp": ("Solar8000/BT",),
    "EtCO2": ("Solar8000/ETCO2", "Primus/ETCO2"),
}
_VITALDB_VASOPRESSOR_TRACKS: tuple[str, ...] = (
    "Orchestra/NEPI_RATE",
    "Orchestra/EPI_RATE",
    "Orchestra/PHEN_RATE",
    "Orchestra/EPH_BOLUS",
    "Orchestra/VASO_RATE",
)
_PERHEART_NAME_RE: re.Pattern[str] = re.compile(
    r"user_(?P<uid>\d+)_file_(?P<fno>\d+)_(?P<kind>inertial|pressure|steps)_(?P<t0>\d+)\.parquet$",
    re.IGNORECASE,
)


def _write_parquet_columns(path: Path, columns: dict[str, np.ndarray]) -> Path:
    """Записывает словарь 1D-массивов в Parquet (``t_sec`` -> float64, сигналы -> float32)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, pa.Array] = {}
    for name, arr in columns.items():
        dtype = np.float64 if name == "t_sec" else np.float32
        arrays[name] = pa.array(np.asarray(arr, dtype=dtype))
    pq.write_table(pa.table(arrays), target)
    return target


def _parse_float(raw: str | None) -> float:
    """Разбирает числовое строковое поле CSV, возвращая ``NaN`` при пропуске."""
    if raw is None:
        return float("nan")
    text = raw.strip()
    if not text or text.lower() in {"na", "nan", "null", "none"}:
        return float("nan")
    try:
        val = float(text)
    except ValueError:
        return float("nan")
    return val if math.isfinite(val) else float("nan")


def _parse_iso_to_epoch(raw: str) -> float | None:
    """Преобразует дату/время ISO-8601 или ``YYYY-MM-DD HH:MM:SS`` в UTC epoch секунды."""
    text = raw.strip().strip('"')
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _bin_mean_1d(arr: np.ndarray, n_bins: int) -> np.ndarray:
    """Усредняет одномерный или многомерный сигнал по ``n_bins`` равномерным временным окнам."""
    flat = np.asarray(arr, dtype=np.float64)
    if flat.size == 0 or n_bins <= 0:
        return np.full(max(n_bins, 0), np.nan, dtype=np.float32)
    if flat.ndim == 2:
        if flat.shape[1] == 1:
            flat = flat[:, 0]
        elif flat.shape[0] == 1:
            flat = flat[0, :]
        else:
            # Игнорируем NaN и ±Inf до редукции, чтобы избежать RuntimeWarning на окнах WildPPG.
            finite_2d = np.isfinite(flat)
            counts = finite_2d.sum(axis=1)
            sums = np.where(finite_2d, flat, 0.0).sum(axis=1)
            flat = np.divide(
                sums,
                counts,
                out=np.full(flat.shape[0], np.nan, dtype=np.float64),
                where=counts > 0,
            )
    else:
        flat = flat.reshape(-1)
    edges = np.linspace(0, flat.shape[0], n_bins + 1, dtype=np.int64)
    out = np.full(n_bins, np.nan, dtype=np.float32)
    for b_idx in range(n_bins):
        seg = flat[edges[b_idx] : edges[b_idx + 1]]
        finite = seg[np.isfinite(seg)]
        if finite.size > 0:
            out[b_idx] = float(np.mean(finite))
    return out


def _extract_cell_entry(mat_dict: dict[str, object], key: str, subj_idx: int) -> np.ndarray | None:
    """Извлекает массив одного участника из cell-массива ``scipy.io.loadmat``."""
    raw = mat_dict.get(key)
    if raw is None or not isinstance(raw, np.ndarray):
        return None
    if raw.dtype == object:
        flat_cells = raw.reshape(-1)
        if subj_idx >= flat_cells.shape[0]:
            return None
        return np.asarray(flat_cells[subj_idx], dtype=np.float64)
    if raw.ndim >= 2 and subj_idx < raw.shape[0]:
        return np.asarray(raw[subj_idx], dtype=np.float64)
    return None


def _extract_acc_axes(mat_dict: dict[str, object], subj_idx: int, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Извлекает 3-осевой акселерометр из cell-массива WildPPG, если он присутствует."""
    acc_key = next((k for k in sorted(mat_dict) if not k.startswith("__") and "acc" in k.lower()), None)
    nan_arr = np.full(n_bins, np.nan, dtype=np.float32)
    if acc_key is None:
        return nan_arr.copy(), nan_arr.copy(), nan_arr.copy()
    raw = _extract_cell_entry(mat_dict, acc_key, subj_idx)
    if raw is None or raw.ndim != 2:
        return nan_arr.copy(), nan_arr.copy(), nan_arr.copy()
    if raw.shape[1] >= 3:
        return (
            _bin_mean_1d(raw[:, 0], n_bins),
            _bin_mean_1d(raw[:, 1], n_bins),
            _bin_mean_1d(raw[:, 2], n_bins),
        )
    if raw.shape[0] >= 3:
        return (
            _bin_mean_1d(raw[0, :], n_bins),
            _bin_mean_1d(raw[1, :], n_bins),
            _bin_mean_1d(raw[2, :], n_bins),
        )
    return nan_arr.copy(), nan_arr.copy(), nan_arr.copy()


def _load_single_mat_var(mat_path: Path, var_name: str | None) -> np.ndarray | None:
    """Читает ровно одну переменную из ``.mat`` файла без загрузки всего архива в RAM."""
    if var_name is None:
        return None
    loaded = scipy.io.loadmat(str(mat_path), variable_names=[var_name], squeeze_me=False)
    arr = loaded.get(var_name)
    return arr if isinstance(arr, np.ndarray) else None


def convert_wildppg_mat(
    mat_path: Path,
    out_tabular_dir: Path,
    *,
    max_subjects: int | None = None,
    bin_dt_sec: float = 15.0,
) -> Path:
    """Конвертирует ``WildPPG.mat`` (cell-массивы ETH Zürich) в Parquet-таблицы субъектов.

    Переменные загружаются по одной через ``variable_names`` для снижения пикового RAM;
    для 2D-окон PPG формы ``(N_win, 200)`` при ``N_win == len(bpm)`` используется шаг ``8.0 с``.

    Args:
        mat_path: Путь к MATLAB v5 файлу ``WildPPG.mat``.
        out_tabular_dir: Целевая директория для ``wildppg_subj_XX.parquet``.
        max_subjects: Необязательный лимит числа участников.
        bin_dt_sec: Шаг агрегации в секундах (по умолчанию ``15.0`` с).

    Returns:
        Путь к ``out_tabular_dir``.
    """
    if bin_dt_sec <= 0.0:
        raise ValueError(f"bin_dt_sec должен быть > 0, получено: {bin_dt_sec}")
    var_infos = scipy.io.whosmat(str(mat_path))
    var_names = sorted({name for name, _shape, _dtype in var_infos})
    if "data_bpm_values" not in var_names:
        raise ValueError("В файле WildPPG.mat отсутствует обязательный ключ 'data_bpm_values'.")

    ppg_candidates = ("data_ppg_wrist", "data_ppg_chest", "data_ppg_head", "data_ppg_ankle")
    ppg_key = next((k for k in ppg_candidates if k in var_names), None)
    if ppg_key is None:
        ppg_key = next((k for k in var_names if "ppg" in k.lower()), None)
    ecg_key = next((k for k in var_names if "ecg" in k.lower()), None)
    temp_key = next((k for k in var_names if "temp" in k.lower()), None)
    acc_key = next((k for k in var_names if "acc" in k.lower()), None)

    mat_dict: dict[str, object] = {}
    for selected_key in ("data_bpm_values", ppg_key, ecg_key, temp_key, acc_key):
        if selected_key is not None:
            loaded_var = _load_single_mat_var(mat_path, selected_key)
            if loaded_var is not None:
                mat_dict[selected_key] = loaded_var

    bpm_raw = mat_dict["data_bpm_values"]
    assert isinstance(bpm_raw, np.ndarray)
    n_total = bpm_raw.reshape(-1).shape[0]
    n_subjects = n_total if max_subjects is None else min(n_total, max(0, max_subjects))

    out_dir = Path(out_tabular_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for subj_idx in range(n_subjects):
        bpm = _extract_cell_entry(mat_dict, "data_bpm_values", subj_idx)
        if bpm is None or bpm.size == 0:
            continue
        bpm_1d = bpm.reshape(-1).astype(np.float64)
        # Отсекаем физиологически невозможные значения пульса, оставляя NaN в маске.
        bpm_1d[(~np.isfinite(bpm_1d)) | (bpm_1d < 25.0) | (bpm_1d > 240.0)] = np.nan
        ppg_entry = _extract_cell_entry(mat_dict, ppg_key, subj_idx) if ppg_key is not None else None
        # В реальном WildPPG.mat окна PPG имеют форму (N_win, 200) @ 25 Гц = 8.0 с на окно.
        is_wildppg_windows = (
            ppg_entry is not None
            and ppg_entry.ndim == 2
            and ppg_entry.shape[1] == 200
            and ppg_entry.shape[0] == bpm_1d.shape[0]
        )
        raw_dt_sec = 8.0 if is_wildppg_windows else 1.0
        total_sec = float(bpm_1d.shape[0]) * raw_dt_sec
        n_bins = max(1, int(math.ceil(total_sec / bin_dt_sec)))
        t_sec = np.arange(n_bins, dtype=np.float64) * float(bin_dt_sec)
        ecg_entry = _extract_cell_entry(mat_dict, ecg_key, subj_idx) if ecg_key is not None else None
        temp_entry = _extract_cell_entry(mat_dict, temp_key, subj_idx) if temp_key is not None else None
        cols: dict[str, np.ndarray] = {
            "t_sec": t_sec,
            "HR": _bin_mean_1d(bpm_1d, n_bins),
            "PPG": _bin_mean_1d(ppg_entry, n_bins)
            if ppg_entry is not None
            else np.full(n_bins, np.nan, dtype=np.float32),
            "ECG": _bin_mean_1d(ecg_entry, n_bins)
            if ecg_entry is not None
            else np.full(n_bins, np.nan, dtype=np.float32),
            "TEMP": _bin_mean_1d(temp_entry, n_bins)
            if temp_entry is not None
            else np.full(n_bins, np.nan, dtype=np.float32),
        }
        acc_x, acc_y, acc_z = _extract_acc_axes(mat_dict, subj_idx, n_bins)
        cols["ACC_X"] = acc_x
        cols["ACC_Y"] = acc_y
        cols["ACC_Z"] = acc_z
        _write_parquet_columns(out_dir / f"wildppg_subj_{subj_idx:02d}.parquet", cols)
    return out_dir


def _decode_gzip_csv(raw_bytes: bytes) -> list[dict[str, str]]:
    """Распаковывает gzip-сжатый CSV (или обычный UTF-8 CSV) в список словарей строк."""
    data = gzip.decompress(raw_bytes) if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes
    text = data.decode("utf-8-sig", errors="replace")
    return list(csv.DictReader(io.StringIO(text)))


def _parse_vitaldb_track(raw_bytes: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Извлекает пару ``(t_sec, values)`` из gzip-ответа ``api.vitaldb.net/<tid>``."""
    data = gzip.decompress(raw_bytes) if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes
    text = data.decode("utf-8-sig", errors="replace")
    times: list[float] = []
    values: list[float] = []
    reader = csv.reader(io.StringIO(text))
    next(reader, None)
    for row in reader:
        if len(row) < 2:
            continue
        t_val = _parse_float(row[0])
        v_val = _parse_float(row[1])
        if math.isfinite(t_val):
            times.append(t_val)
            values.append(v_val)
    return np.asarray(times, dtype=np.float64), np.asarray(values, dtype=np.float64)


def _align_tracks_on_union_time(
    named_tracks: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Выравнивает треки по точному объединению временных меток без искусственного ``ffill``."""
    all_times = [t_arr for t_arr, _ in named_tracks.values() if t_arr.size > 0]
    if not all_times:
        return {}
    t_union = np.unique(np.concatenate(all_times))
    result: dict[str, np.ndarray] = {"t_sec": t_union}
    for name, (t_arr, v_arr) in named_tracks.items():
        aligned = np.full(t_union.shape[0], np.nan, dtype=np.float32)
        if t_arr.size > 0:
            order = np.argsort(t_arr, kind="mergesort")
            t_sorted = t_arr[order]
            v_sorted = v_arr[order]
            idx = np.searchsorted(t_union, t_sorted)
            aligned[idx] = v_sorted.astype(np.float32)
        result[name] = aligned
    return result


def fetch_and_convert_vitaldb(
    raw_dir: Path,
    out_tabular_dir: Path,
    *,
    fetch_bytes_fn: BytesFetchFn,
    max_subjects: int = 30,
) -> Path:
    """Загружает операции VitalDB через открытый gzip REST API и сохраняет Parquet для ``VitalDBAdapter``.

    Args:
        raw_dir: Каталог кэша таблиц ``cases`` и ``trks``.
        out_tabular_dir: Целевой каталог для ``case_<id>.parquet``.
        fetch_bytes_fn: Функция загрузки байтов по HTTPS URL.
        max_subjects: Максимальное число отбираемых операций с ``HR``, ``SpO2`` и ``ART_MBP``.

    Returns:
        Путь к ``out_tabular_dir``.
    """
    cache_dir = Path(raw_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cases_path = cache_dir / "cases.csv.gz"
    trks_path = cache_dir / "trks.csv.gz"
    if not cases_path.is_file():
        cases_path.write_bytes(fetch_bytes_fn(f"{_VITALDB_API_BASE}/cases"))
    if not trks_path.is_file():
        trks_path.write_bytes(fetch_bytes_fn(f"{_VITALDB_API_BASE}/trks"))

    _ = _decode_gzip_csv(cases_path.read_bytes())
    tracks_by_case: dict[int, dict[str, str]] = {}
    for row in _decode_gzip_csv(trks_path.read_bytes()):
        try:
            cid = int(str(row.get("caseid", "")).strip())
        except ValueError:
            continue
        tname = str(row.get("tname", "")).strip()
        tid = str(row.get("tid", "")).strip()
        if tname and tid:
            tracks_by_case.setdefault(cid, {})[tname] = tid

    selected: list[int] = []
    for cid in sorted(tracks_by_case):
        tmap = tracks_by_case[cid]
        has_hr = any(name in tmap for name in _VITALDB_NONINVASIVE_MAP["HR"])
        has_spo2 = any(name in tmap for name in _VITALDB_NONINVASIVE_MAP["SpO2"])
        if has_hr and has_spo2 and "Solar8000/ART_MBP" in tmap:
            selected.append(cid)
            if len(selected) >= max_subjects:
                break

    out_dir = Path(out_tabular_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cid in selected:
        tmap = tracks_by_case[cid]
        named_tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for out_col, candidates in _VITALDB_NONINVASIVE_MAP.items():
            chosen = next((tmap[c] for c in candidates if c in tmap), None)
            if chosen is not None:
                named_tracks[out_col] = _parse_vitaldb_track(fetch_bytes_fn(f"{_VITALDB_API_BASE}/{chosen}"))

        t_mbp, v_mbp = _parse_vitaldb_track(fetch_bytes_fn(f"{_VITALDB_API_BASE}/{tmap['Solar8000/ART_MBP']}"))
        # Артефакты катетера (<= 20 или >= 250 мм рт. ст.) вычищаем до поиска эпизодов гипотензии.
        v_mbp = v_mbp.copy()
        v_mbp[(~np.isfinite(v_mbp)) | (v_mbp <= 20.0) | (v_mbp >= 250.0)] = np.nan
        named_tracks["Solar8000/ART_MBP"] = (t_mbp, v_mbp)

        vaso_tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for v_name in _VITALDB_VASOPRESSOR_TRACKS:
            if v_name in tmap:
                vaso_tracks[v_name] = _parse_vitaldb_track(fetch_bytes_fn(f"{_VITALDB_API_BASE}/{tmap[v_name]}"))
        if vaso_tracks:
            vaso_aligned = _align_tracks_on_union_time(vaso_tracks)
            t_vaso = vaso_aligned.pop("t_sec")
            stacked = np.vstack([arr.astype(np.float64) for arr in vaso_aligned.values()])
            valid_any = np.any(np.isfinite(stacked), axis=0)
            vaso_sum = np.where(valid_any, np.nansum(stacked, axis=0), np.nan)
            named_tracks["vasopressor"] = (t_vaso, vaso_sum)

        table_cols = _align_tracks_on_union_time(named_tracks)
        if table_cols:
            _write_parquet_columns(out_dir / f"case_{cid:04d}.parquet", table_cols)
    return out_dir


def _read_tolife_daily_metric(
    csv_path: Path,
    value_candidates: tuple[str, ...],
    validity_col: str,
) -> dict[int, float]:
    """Читает суточный индекс TOLIFE, отбрасывая нули при ``index_validity <= 0.5``."""
    out: dict[int, float] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        norm_fields = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        ts_field = norm_fields.get("timestamp")
        val_field = next((norm_fields[c] for c in value_candidates if c in norm_fields), None)
        valid_field = norm_fields.get(validity_col.lower())
        if ts_field is None or val_field is None:
            return out
        for row in reader:
            epoch = _parse_iso_to_epoch(row.get(ts_field, ""))
            if epoch is None:
                continue
            if valid_field is not None:
                flag = _parse_float(row.get(valid_field))
                if not math.isfinite(flag) or flag <= 0.5:
                    continue
            val = _parse_float(row.get(val_field))
            if math.isfinite(val):
                day_ord = datetime.fromtimestamp(epoch, tz=timezone.utc).date().toordinal()
                out[day_ord] = val
    return out


def convert_tolife_zip(
    zip_path: Path,
    out_tabular_dir: Path,
    *,
    max_subjects: int | None = None,
) -> Path:
    """Конвертирует ``index.zip`` TOLIFE COPD v2.0 в суточные Parquet и ``exacerbations_register.csv``.

    Args:
        zip_path: Путь к архиву ``index.zip`` с Zenodo ``23263785``.
        out_tabular_dir: Выходной каталог для ``TolifeCopdAdapter``.
        max_subjects: Необязательный лимит участников.

    Returns:
        Путь к ``out_tabular_dir``.
    """
    out_dir = Path(out_tabular_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Распаковываем вне out_dir, чтобы TolifeCopdAdapter.rglob() не подхватил сырые CSV.
    extract_dir = out_dir.parent / "_unzipped_tolife"
    safe_extract_zip(zip_path, extract_dir, allow_extensions=(".csv",))

    kit_dirs = sorted(
        path.parent
        for path in extract_dir.rglob("SHRI.csv")
        if path.is_file()
    )
    if max_subjects is not None:
        kit_dirs = kit_dirs[: max(0, max_subjects)]

    first_day_by_kit: dict[str, int] = {}
    for kit_dir in kit_dirs:
        kit_id = kit_dir.name
        metrics: dict[str, dict[int, float]] = {}
        all_days: set[int] = set()
        for fname, (col_name, val_cands, valid_col) in _TOLIFE_CSV_MAP.items():
            fpath = kit_dir / fname
            if fpath.is_file():
                series = _read_tolife_daily_metric(fpath, val_cands, valid_col)
                metrics[col_name] = series
                all_days.update(series.keys())
        if not all_days:
            continue
        sorted_days = sorted(all_days)
        first_day = sorted_days[0]
        first_day_by_kit[kit_id] = first_day
        t_sec = np.asarray([(d - first_day) * 86400.0 for d in sorted_days], dtype=np.float64)
        prvi_hr = (
            _read_tolife_daily_metric(kit_dir / "PRVI.csv", ("mean_hr",), "data_validity")
            if (kit_dir / "PRVI.csv").is_file()
            else {}
        )
        cols: dict[str, np.ndarray] = {"t_sec": t_sec}
        for col_name in ("SHRI", "BRI", "PRVI", "MI"):
            series = metrics.get(col_name, {})
            cols[col_name] = np.asarray([series.get(d, float("nan")) for d in sorted_days], dtype=np.float32)
        # Дублируем валидные пульс/дыхание в HR/Resp для совместимости с NEWS2/NightSignal.
        shri_map = metrics.get("SHRI", {})
        cols["HR"] = np.asarray(
            [prvi_hr.get(d, shri_map.get(d, float("nan"))) for d in sorted_days],
            dtype=np.float32,
        )
        bri_map = metrics.get("BRI", {})
        cols["Resp"] = np.asarray([bri_map.get(d, float("nan")) for d in sorted_days], dtype=np.float32)
        _write_parquet_columns(out_dir / f"{kit_id}.parquet", cols)

    reg_hits = sorted(extract_dir.rglob("exacerbations_all.csv"))
    reg_out = out_dir / "exacerbations_register.csv"
    with reg_out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["subject_id", "event_time_sec"])
        for reg_path in reg_hits:
            with reg_path.open("r", encoding="utf-8-sig", newline="") as src:
                for row in csv.DictReader(src):
                    kit_id = (row.get("Kit-id") or row.get("Kit-ID") or "").strip()
                    raw_date = (row.get("Date") or "").strip()
                    if kit_id not in first_day_by_kit or not raw_date:
                        continue
                    epoch = _parse_iso_to_epoch(raw_date)
                    if epoch is None:
                        continue
                    ev_day = datetime.fromtimestamp(epoch, tz=timezone.utc).date().toordinal()
                    ev_sec = (ev_day - first_day_by_kit[kit_id]) * 86400.0
                    writer.writerow([kit_id, f"{ev_sec:.1f}"])
    return out_dir


def _load_onset_metadata(metadata_csv: Path | None) -> dict[str, float]:
    """Читает опциональную таблицу ``symptom_onset`` для Stanford COVID-19."""
    if metadata_csv is None or not Path(metadata_csv).is_file():
        return {}
    mapping: dict[str, float] = {}
    with Path(metadata_csv).open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
            uid = norm.get("user") or norm.get("subject_id") or ""
            raw_onset = norm.get("symptom_onset") or norm.get("onset") or ""
            if not uid or not raw_onset:
                continue
            epoch = _parse_iso_to_epoch(raw_onset)
            if epoch is not None:
                mapping[uid] = epoch
            else:
                num = _parse_float(raw_onset)
                if math.isfinite(num):
                    mapping[uid] = num
    return mapping


def _read_stanford_series(path: Path, value_col: str) -> list[tuple[float, float]]:
    """Читает пары ``(epoch_sec, value)`` из CSV-файла Stanford COVID-19."""
    rows: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        norm_fields = {name.strip().lower().strip('"'): name for name in (reader.fieldnames or [])}
        dt_field = norm_fields.get("datetime")
        val_field = norm_fields.get(value_col.lower())
        if dt_field is None or val_field is None:
            return rows
        for row in reader:
            epoch = _parse_iso_to_epoch(row.get(dt_field, ""))
            val = _parse_float(row.get(val_field))
            if epoch is not None and math.isfinite(val):
                rows.append((epoch, val))
    return rows


def _read_stanford_sleep_intervals(path: Path) -> list[tuple[float, float]]:
    """Извлекает интервалы сна (стадии, отличные от ``wake``) из ``_sleep.csv``."""
    intervals: list[tuple[float, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        norm_fields = {name.strip().lower().strip('"'): name for name in (reader.fieldnames or [])}
        dt_field = norm_fields.get("datetime")
        dur_field = norm_fields.get("stage_duration")
        stage_field = norm_fields.get("stage")
        if dt_field is None or dur_field is None or stage_field is None:
            return intervals
        for row in reader:
            stage = (row.get(stage_field) or "").strip().strip('"').lower()
            if stage == "wake" or not stage:
                continue
            start = _parse_iso_to_epoch(row.get(dt_field, ""))
            dur = _parse_float(row.get(dur_field))
            if start is not None and math.isfinite(dur) and dur > 0.0:
                intervals.append((start, start + dur))
    return intervals


def convert_stanford_covid_zip(
    zip_path: Path,
    out_tabular_dir: Path,
    *,
    metadata_csv: Path | None = None,
    max_subjects: int | None = None,
    bin_dt_sec: float = 300.0,
) -> Path:
    """Конвертирует ``COVID-19-Wearables.zip`` (Phase 1) в Parquet для ``StanfordCovidAdapter``."""
    if bin_dt_sec <= 0.0:
        raise ValueError(f"bin_dt_sec должен быть > 0, получено: {bin_dt_sec}")
    out_dir = Path(out_tabular_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Распаковываем вне out_dir, чтобы StanfordCovidAdapter.rglob() читал только готовые Parquet.
    extract_dir = out_dir.parent / "_unzipped_stanford"
    safe_extract_zip(zip_path, extract_dir, allow_extensions=(".csv",))

    hr_files = sorted(extract_dir.rglob("*_hr.csv"))
    if max_subjects is not None:
        hr_files = hr_files[: max(0, max_subjects)]
    onsets = _load_onset_metadata(metadata_csv)

    for hr_path in hr_files:
        uid = hr_path.name[: -len("_hr.csv")]
        hr_rows = _read_stanford_series(hr_path, "heartrate")
        if not hr_rows:
            continue
        steps_path = hr_path.with_name(f"{uid}_steps.csv")
        sleep_path = hr_path.with_name(f"{uid}_sleep.csv")
        steps_rows = _read_stanford_series(steps_path, "steps") if steps_path.is_file() else []
        sleep_intervals = _read_stanford_sleep_intervals(sleep_path) if sleep_path.is_file() else []

        hr_sums: dict[int, float] = {}
        hr_cnts: dict[int, int] = {}
        for epoch, val in hr_rows:
            b = int(math.floor(epoch / bin_dt_sec))
            hr_sums[b] = hr_sums.get(b, 0.0) + val
            hr_cnts[b] = hr_cnts.get(b, 0) + 1

        step_sums: dict[int, float] = {}
        for epoch, val in steps_rows:
            b = int(math.floor(epoch / bin_dt_sec))
            step_sums[b] = step_sums.get(b, 0.0) + val

        sleep_bins: set[int] = set()
        for start, end in sleep_intervals:
            b0 = int(math.floor(start / bin_dt_sec))
            b1 = int(math.floor(max(start, end - 1e-6) / bin_dt_sec))
            for b in range(b0, b1 + 1):
                sleep_bins.add(b)

        all_bins = sorted(set(hr_sums) | set(step_sums))
        if not all_bins:
            continue
        b_min = all_bins[0]
        t_sec = np.asarray([(b - b_min) * float(bin_dt_sec) for b in all_bins], dtype=np.float64)
        hr_arr = np.asarray(
            [hr_sums[b] / hr_cnts[b] if b in hr_cnts else float("nan") for b in all_bins],
            dtype=np.float32,
        )
        steps_arr = np.asarray([step_sums.get(b, float("nan")) for b in all_bins], dtype=np.float32)
        sleep_arr = np.asarray([1.0 if b in sleep_bins else 0.0 for b in all_bins], dtype=np.float32)
        rhr_vals: list[float] = []
        for idx, b in enumerate(all_bins):
            hour_utc = datetime.fromtimestamp(b * bin_dt_sec, tz=timezone.utc).hour
            is_rest = (not math.isfinite(steps_arr[idx]) or steps_arr[idx] == 0.0) and (
                sleep_arr[idx] > 0.5 or hour_utc < 6
            )
            rhr_vals.append(float(hr_arr[idx]) if is_rest and math.isfinite(hr_arr[idx]) else float("nan"))

        cols: dict[str, np.ndarray] = {
            "t_sec": t_sec,
            "HR": hr_arr,
            "RHR": np.asarray(rhr_vals, dtype=np.float32),
            "Steps": steps_arr,
            "Sleep": sleep_arr,
        }
        if uid in onsets:
            onset_val = onsets[uid]
            threshold = onset_val if onset_val > 1e8 else (b_min * bin_dt_sec + onset_val)
            cols["symptom_onset"] = np.asarray(
                [1.0 if b * bin_dt_sec >= threshold else 0.0 for b in all_bins],
                dtype=np.float32,
            )
        _write_parquet_columns(out_dir / f"{uid}.parquet", cols)
    return out_dir


def _accumulate_perheart_medical(
    med_dir: Path,
    bin_dt_sec: float,
) -> dict[str, dict[str, dict[int, list[float]]]]:
    """Читает домашние таблицы ``medical.zip`` по ``user_id`` и временным бинам."""
    spec = {
        "blood_pressure.csv": (("bp_sys", "home_sbp"), ("hr", "hr")),
        "body_mass.csv": (("value", "home_weight_kg"),),
        "oxidation.csv": (("value", "home_spo2"),),
        "temperature.csv": (("value", "skin_temp"),),
    }
    by_user: dict[str, dict[str, dict[int, list[float]]]] = {}
    for fname, col_pairs in spec.items():
        hits = sorted(med_dir.rglob(fname))
        if not hits:
            continue
        with hits[0].open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                raw_uid = (row.get("user_id") or "").strip()
                ts = _parse_float(row.get("ts"))
                if not raw_uid or not math.isfinite(ts):
                    continue
                try:
                    uid = str(int(float(raw_uid)))
                except ValueError:
                    uid = raw_uid
                b = int(math.floor(ts / bin_dt_sec))
                user_map = by_user.setdefault(uid, {})
                for src_col, dst_col in col_pairs:
                    val = _parse_float(row.get(src_col))
                    if math.isfinite(val):
                        user_map.setdefault(dst_col, {}).setdefault(b, []).append(val)
    return by_user


def _accumulate_perheart_wrist(
    wrist_dir: Path,
    bin_dt_sec: float,
    max_subjects: int | None,
) -> dict[str, dict[str, dict[int, list[float]]]]:
    """Агрегирует Parquet-файлы браслета PerHeart (50 Гц IMU, 2.5 Гц барометр, шаги)."""
    by_user: dict[str, dict[str, dict[int, list[float]]]] = {}
    periods = {"inertial": 0.02, "pressure": 0.4, "steps": 3.2}
    for pq_path in sorted(wrist_dir.rglob("*.parquet")):
        match = _PERHEART_NAME_RE.search(pq_path.name)
        if match is None:
            continue
        uid = str(int(match.group("uid")))
        if max_subjects is not None and uid not in by_user and len(by_user) >= max_subjects:
            continue
        kind = match.group("kind").lower()
        t0 = float(match.group("t0"))
        tbl = pq.read_table(pq_path)
        n_rows = tbl.num_rows
        if n_rows == 0:
            continue
        bins = np.floor((t0 + np.arange(n_rows, dtype=np.float64) * periods[kind]) / bin_dt_sec).astype(np.int64)
        user_map = by_user.setdefault(uid, {})
        cols_lower = {name.lower(): tbl.column(name).to_numpy(zero_copy_only=False) for name in tbl.column_names}
        uniq_bins = np.unique(bins)
        if kind == "inertial":
            x_arr = cols_lower.get("acc_x", cols_lower.get("x"))
            y_arr = cols_lower.get("acc_y", cols_lower.get("y"))
            z_arr = cols_lower.get("acc_z", cols_lower.get("z"))
            if x_arr is not None and y_arr is not None and z_arr is not None:
                xf, yf, zf = x_arr.astype(np.float64), y_arr.astype(np.float64), z_arr.astype(np.float64)
                mag = np.sqrt(xf * xf + yf * yf + zf * zf)
                for b in uniq_bins:
                    mask = bins == b
                    for cname, vec in (("imu_x", xf), ("imu_y", yf), ("imu_z", zf), ("imu_mag", mag)):
                        fin = vec[mask & np.isfinite(vec)]
                        if fin.size > 0:
                            user_map.setdefault(cname, {}).setdefault(int(b), []).append(float(np.mean(fin)))
        elif kind == "pressure":
            p_arr = next((cols_lower[k] for k in ("pressure", "barometer", "value") if k in cols_lower), None)
            if p_arr is not None:
                pf = p_arr.astype(np.float64)
                for b in uniq_bins:
                    fin = pf[(bins == b) & np.isfinite(pf)]
                    if fin.size > 0:
                        user_map.setdefault("barometer", {}).setdefault(int(b), []).append(float(np.mean(fin)))
        elif kind == "steps":
            s_arr = next((cols_lower[k] for k in ("steps", "step_count", "value") if k in cols_lower), None)
            if s_arr is not None:
                sf = s_arr.astype(np.float64)
                for b in uniq_bins:
                    fin = sf[(bins == b) & np.isfinite(sf)]
                    if fin.size > 0:
                        user_map.setdefault("wearable_steps", {}).setdefault(int(b), []).append(float(np.sum(fin)))
    return by_user


def convert_perheart_archives(
    medical_zip: Path,
    wrist_zip: Path | None,
    out_tabular_dir: Path,
    *,
    max_subjects: int | None = None,
    bin_dt_sec: float = 300.0,
) -> Path:
    """Конвертирует архивы PerHeart Pilot (``medical.zip`` и ``wrist.zip``) для ``PerHeartAdapter``."""
    out_dir = Path(out_tabular_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Распаковываем вне out_dir, чтобы PerHeartAdapter.rglob() не смешивал сырые файлы с таблицами субъектов.
    med_dir = out_dir.parent / "_unzipped_perheart_med"
    safe_extract_zip(medical_zip, med_dir, allow_extensions=(".csv",))
    med_map = _accumulate_perheart_medical(med_dir, bin_dt_sec)
    wrist_map: dict[str, dict[str, dict[int, list[float]]]] = {}
    if wrist_zip is not None and Path(wrist_zip).is_file():
        wrist_dir = out_dir.parent / "_unzipped_perheart_wrist"
        safe_extract_zip(wrist_zip, wrist_dir, allow_extensions=(".parquet",))
        wrist_map = _accumulate_perheart_wrist(wrist_dir, bin_dt_sec, max_subjects)

    all_uids = sorted(set(med_map) | set(wrist_map))
    if max_subjects is not None:
        all_uids = all_uids[: max(0, max_subjects)]
    for uid in all_uids:
        combined: dict[str, dict[int, list[float]]] = {}
        for src in (wrist_map.get(uid, {}), med_map.get(uid, {})):
            for col_name, bin_dict in src.items():
                target_dict = combined.setdefault(col_name, {})
                for b, vals in bin_dict.items():
                    target_dict.setdefault(b, []).extend(vals)
        all_bins = sorted({b for bd in combined.values() for b in bd})
        if not all_bins:
            continue
        b_min = all_bins[0]
        cols: dict[str, np.ndarray] = {
            "t_sec": np.asarray([(b - b_min) * float(bin_dt_sec) for b in all_bins], dtype=np.float64)
        }
        for col_name, bin_dict in combined.items():
            cols[col_name] = np.asarray(
                [float(np.mean(bin_dict[b])) if b in bin_dict else float("nan") for b in all_bins],
                dtype=np.float32,
            )
        _write_parquet_columns(out_dir / f"user_{uid}.parquet", cols)
    return out_dir


def prepare_cinc2019_psv(
    raw_dir: Path,
    out_psv_dir: Path,
    *,
    fetch_bytes_fn: BytesFetchFn,
    max_subjects: int = 50,
) -> Path:
    """Скачивает ``.psv`` файлы PhysioNet/CinC 2019 по ``RECORDS`` для ``CinC2019Adapter``."""
    out_dir = Path(out_psv_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(raw_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing_zips = sorted(cache_dir.glob("*.zip"))
    if existing_zips:
        for zpath in existing_zips:
            safe_extract_zip(zpath, out_dir, allow_extensions=(".psv", ".zip"))
        for nested in sorted(out_dir.rglob("*.zip")):
            safe_extract_zip(nested, nested.parent, allow_extensions=(".psv",))
        return out_dir

    records_text = fetch_bytes_fn(f"{_PHYSIONET_CINC_BASE}/RECORDS").decode("utf-8", errors="replace")
    rel_paths = [ln.strip() for ln in records_text.splitlines() if ln.strip().endswith(".psv")]
    for rel in rel_paths[: max(0, max_subjects)]:
        target = out_dir / Path(rel).name
        if not target.is_file():
            target.write_bytes(fetch_bytes_fn(f"{_PHYSIONET_CINC_BASE}/{rel}"))
    return out_dir


def _read_spaced_csv(path: Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """Читает CSV с пробелами вокруг имён колонок (формат PhysioNet BIDMC)."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        headers = [name.strip() for name in (reader.fieldnames or [])]
        raw_fields = list(reader.fieldnames or [])
        buffers: dict[str, list[float]] = {h: [] for h in headers}
        for row in reader:
            for orig, clean in zip(raw_fields, headers):
                buffers[clean].append(_parse_float(row.get(orig)))
    return headers, {k: np.asarray(v, dtype=np.float64) for k, v in buffers.items()}


class BidmcWaveAdapter:
    """Адаптер BIDMC PPG & Respiration (Tier 0): нумерики 1 Гц и волны ``PLETH/II/V/RESP`` 125 Гц."""

    dataset_id: str = "bidmc"
    tier: str = "tier0"
    is_eval_only: bool = False

    def __init__(
        self,
        root_dir: Path,
        *,
        dt_sec: float = 10.0,
        wave_fs_hz: float = 125.0,
    ) -> None:
        """Создаёт адаптер над парами ``bidmc_<NN>_Numerics.csv`` и ``bidmc_<NN>_Signals.csv``."""
        self._root_dir = Path(root_dir)
        self.dt_sec = float(dt_sec)
        self.wave_fs_hz = float(wave_fs_hz)

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Отдаёт нумерики и реальные 4-канальные волновые окна для ресемплинга 125 → 32 Гц."""
        win_len = int(round(self.dt_sec * self.wave_fs_hz))
        for num_path in sorted(self._root_dir.rglob("*_Numerics.csv")):
            sid = num_path.name[: -len("_Numerics.csv")]
            sig_path = num_path.with_name(f"{sid}_Signals.csv")
            _, num_cols = _read_spaced_csv(num_path)
            t_num = num_cols.get("Time [s]")
            if t_num is None or t_num.size == 0:
                continue
            t_min = float(t_num[0])
            n_tokens = max(1, int(math.ceil((float(t_num[-1]) - t_min + 1.0) / self.dt_sec)))
            t_tokens = t_min + np.arange(n_tokens, dtype=np.float64) * self.dt_sec
            x_num = np.full((n_tokens, 8), np.nan, dtype=np.float32)
            col_order = ("HR", "SpO2", "RESP", "PULSE")
            bin_idx = np.clip(np.floor((t_num - t_min) / self.dt_sec).astype(np.int64), 0, n_tokens - 1)
            for ch_i, cname in enumerate(col_order):
                arr = num_cols.get(cname)
                if arr is None:
                    continue
                for tok_i in range(n_tokens):
                    fin = arr[(bin_idx == tok_i) & np.isfinite(arr)]
                    if fin.size > 0:
                        x_num[tok_i, ch_i] = float(np.mean(fin))

            waves: np.ndarray | None = None
            wave_indices: np.ndarray | None = None
            if sig_path.is_file() and win_len > 0:
                _, sig_cols = _read_spaced_csv(sig_path)
                sig_channels = [sig_cols.get(k) for k in ("PLETH", "II", "V", "RESP")]
                n_sig = min((c.shape[0] for c in sig_channels if c is not None), default=0)
                n_win = min(n_tokens, n_sig // win_len)
                if n_win > 0:
                    waves = np.zeros((n_win, 4, win_len), dtype=np.float32)
                    for ch_i, arr in enumerate(sig_channels):
                        if arr is not None:
                            seg = arr[: n_win * win_len].reshape(n_win, win_len)
                            waves[:, ch_i, :] = np.nan_to_num(seg, nan=0.0)
                    wave_indices = np.arange(n_win, dtype=np.int64)

            yield (
                RawSubjectStream(
                    subject_id=sid,
                    t_sec=t_tokens,
                    x_num=x_num,
                    waves=waves,
                    wave_fs_hz=self.wave_fs_hz if waves is not None else None,
                    wave_indices=wave_indices,
                ),
                [],
            )


def download_bidmc_files(
    raw_dir: Path,
    *,
    fetch_bytes_fn: BytesFetchFn,
    max_subjects: int = 20,
) -> Path:
    """Скачивает пары CSV-файлов ``bidmc_csv`` по ``RECORDS`` с PhysioNet."""
    target_dir = Path(raw_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    records_text = fetch_bytes_fn(f"{_PHYSIONET_BIDMC_BASE}/RECORDS").decode("utf-8", errors="replace")
    record_ids = [ln.strip() for ln in records_text.splitlines() if ln.strip()]
    for rec in record_ids[: max(0, max_subjects)]:
        rec_name = Path(rec).name
        for suffix in ("_Numerics.csv", "_Signals.csv"):
            fname = f"{rec_name}{suffix}"
            dst = target_dir / fname
            if not dst.is_file():
                dst.write_bytes(fetch_bytes_fn(f"{_PHYSIONET_BIDMC_BASE}/bidmc_csv/{fname}"))
    return target_dir


def read_edf_signals(edf_path: Path) -> tuple[dict[str, tuple[np.ndarray, float]], float]:
    """Читает стандартный файл EDF/EDF+ на чистом Python + NumPy без внешних библиотек.

    Args:
        edf_path: Путь к файлу ``.edf``.

    Returns:
        Кортеж ``({имя_канала: (сигнал_float32, fs_hz)}, общая_длительность_сек)``.
    """
    raw = Path(edf_path).read_bytes()
    if len(raw) < 256:
        raise ValueError(f"Файл EDF слишком мал ({len(raw)} байт): {edf_path}")
    header_bytes = int(raw[184:192].decode("ascii").strip())
    n_records = int(raw[236:244].decode("ascii").strip())
    record_duration = float(raw[244:252].decode("ascii").strip())
    n_signals = int(raw[252:256].decode("ascii").strip())
    if n_records < 0 or n_signals <= 0 or record_duration <= 0.0:
        raise ValueError(f"Некорректный заголовок EDF: records={n_records}, ns={n_signals}, dur={record_duration}")
    if len(raw) < header_bytes:
        raise ValueError(f"Усечённый заголовок EDF: {len(raw)} < {header_bytes}")

    def _read_fields(offset: int, width: int) -> tuple[list[str], int]:
        items = [
            raw[offset + i * width : offset + (i + 1) * width].decode("ascii", errors="replace").strip()
            for i in range(n_signals)
        ]
        return items, offset + n_signals * width

    pos = 256
    labels, pos = _read_fields(pos, 16)
    _, pos = _read_fields(pos, 80)  # transducer type
    _, pos = _read_fields(pos, 8)  # physical dimension
    phys_min_s, pos = _read_fields(pos, 8)
    phys_max_s, pos = _read_fields(pos, 8)
    dig_min_s, pos = _read_fields(pos, 8)
    dig_max_s, pos = _read_fields(pos, 8)
    _, pos = _read_fields(pos, 80)  # prefiltering
    n_samp_s, pos = _read_fields(pos, 8)

    phys_min = [float(x) for x in phys_min_s]
    phys_max = [float(x) for x in phys_max_s]
    dig_min = [float(x) for x in dig_min_s]
    dig_max = [float(x) for x in dig_max_s]
    samples_per_rec = [int(x) for x in n_samp_s]

    data_i16 = np.frombuffer(raw, dtype="<i2", offset=header_bytes)
    rec_stride = sum(samples_per_rec)
    expected_total = n_records * rec_stride
    if data_i16.shape[0] < expected_total:
        raise ValueError(f"Усечённые данные EDF: {data_i16.shape[0]} < {expected_total}")
    records = data_i16[:expected_total].reshape(n_records, rec_stride)

    signals: dict[str, tuple[np.ndarray, float]] = {}
    col_offset = 0
    for idx, label in enumerate(labels):
        ns_rec = samples_per_rec[idx]
        if label.lower() == "edf annotations":
            col_offset += ns_rec
            continue
        dig = records[:, col_offset : col_offset + ns_rec].reshape(-1).astype(np.float64)
        col_offset += ns_rec
        denom = dig_max[idx] - dig_min[idx]
        if abs(denom) < 1e-12:
            phys = np.zeros_like(dig, dtype=np.float32)
        else:
            scale = (phys_max[idx] - phys_min[idx]) / denom
            phys = (phys_min[idx] + (dig - dig_min[idx]) * scale).astype(np.float32)
        signals[label] = (phys, float(ns_rec) / record_duration)
    return signals, float(n_records) * record_duration


def convert_sleep_edfx_files(
    raw_dir: Path,
    out_tabular_dir: Path,
    *,
    download_fn: UrlDownloadFn,
    fetch_bytes_fn: BytesFetchFn,
    max_subjects: int = 10,
    bin_dt_sec: float = 30.0,
) -> Path:
    """Скачивает PSG-файлы Sleep-EDF Expanded (`.edf`) и переводит в Parquet для ``WearablePretrainAdapter``."""
    raw_path = Path(raw_dir)
    out_dir = Path(out_tabular_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_text = fetch_bytes_fn(f"{_PHYSIONET_SLEEP_BASE}/RECORDS").decode("utf-8", errors="replace")
    psg_files = [ln.strip() for ln in records_text.splitlines() if ln.strip().endswith("-PSG.edf")]
    for rel in psg_files[: max(0, max_subjects)]:
        local_edf = raw_path / Path(rel).name
        download_fn(f"{_PHYSIONET_SLEEP_BASE}/{rel}", local_edf)
        signals, duration = read_edf_signals(local_edf)
        n_bins = max(1, int(math.ceil(duration / bin_dt_sec)))
        cols: dict[str, np.ndarray] = {"t_sec": np.arange(n_bins, dtype=np.float64) * float(bin_dt_sec)}
        for label, (arr, _fs) in signals.items():
            low = label.lower()
            if "resp" in low:
                cols["ECG"] = _bin_mean_1d(arr, n_bins)
            elif "temp" in low:
                cols["TEMP"] = _bin_mean_1d(arr, n_bins)
            elif "emg" in low and "ACC_X" not in cols:
                cols["ACC_X"] = _bin_mean_1d(arr, n_bins)
            elif "fpz-cz" in low and "PPG" not in cols:
                cols["PPG"] = _bin_mean_1d(arr, n_bins)
        _write_parquet_columns(out_dir / f"{local_edf.stem}.parquet", cols)
    return out_dir


def _read_empatica_column_csv(path: Path, col_names: tuple[str, ...]) -> tuple[np.ndarray, list[np.ndarray]]:
    """Читает CSV формата Empatica E4 (первая строка — ``t0``, вторая — ``fs_hz``)."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 3:
        return np.empty(0, dtype=np.float64), [np.empty(0, dtype=np.float64) for _ in col_names]
    t0 = _parse_float(lines[0].split(",")[0])
    fs_hz = _parse_float(lines[1].split(",")[0])
    if not math.isfinite(t0) or not math.isfinite(fs_hz) or fs_hz <= 0.0:
        return np.empty(0, dtype=np.float64), [np.empty(0, dtype=np.float64) for _ in col_names]
    data_rows: list[list[float]] = []
    for ln in lines[2:]:
        parts = ln.split(",")
        vals = [_parse_float(parts[i]) if i < len(parts) else float("nan") for i in range(len(col_names))]
        data_rows.append(vals)
    mat = np.asarray(data_rows, dtype=np.float64)
    t_sec = t0 + np.arange(mat.shape[0], dtype=np.float64) / fs_hz
    return t_sec, [mat[:, i] for i in range(len(col_names))]


def convert_big_ideas_files(
    raw_dir: Path,
    out_tabular_dir: Path,
    *,
    download_fn: UrlDownloadFn,
    max_subjects: int = 4,
    bin_dt_sec: float = 300.0,
) -> Path:
    """Скачивает субъектов ``001..016`` BIG IDEAs Lab Glycemic и сводит Empatica E4 + CGM в Parquet."""
    raw_path = Path(raw_dir)
    out_dir = Path(out_tabular_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    sids = [f"{i:03d}" for i in range(1, min(16, max(0, max_subjects)) + 1)]
    for sid in sids:
        subj_raw = raw_path / sid
        subj_raw.mkdir(parents=True, exist_ok=True)
        for mod in ("HR", "EDA", "TEMP", "BVP", "ACC", "IBI", "Dexcom"):
            fname = f"{mod}_{sid}.csv"
            download_fn(f"{_PHYSIONET_BIG_IDEAS_BASE}/{sid}/{fname}", subj_raw / fname)
        series_map: dict[str, dict[int, list[float]]] = {}
        for mod, names in (
            ("HR", ("HR",)),
            ("EDA", ("EDA",)),
            ("TEMP", ("TEMP",)),
            ("BVP", ("BVP",)),
            ("ACC", ("ACC_X", "ACC_Y", "ACC_Z")),
        ):
            t_arr, cols_arr = _read_empatica_column_csv(subj_raw / f"{mod}_{sid}.csv", names)
            if t_arr.size == 0:
                continue
            bins = np.floor(t_arr / bin_dt_sec).astype(np.int64)
            for cname, vec in zip(names, cols_arr):
                for b, v in zip(bins, vec):
                    if math.isfinite(v):
                        series_map.setdefault(cname, {}).setdefault(int(b), []).append(float(v))

        dexcom_path = subj_raw / f"Dexcom_{sid}.csv"
        if dexcom_path.is_file():
            with dexcom_path.open("r", encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k is not None}
                    ts = next((_parse_iso_to_epoch(norm[k]) for k in norm if "timestamp" in k), None)
                    glu = next((_parse_float(norm[k]) for k in norm if "glucose" in k), float("nan"))
                    if ts is not None and math.isfinite(glu):
                        b = int(math.floor(ts / bin_dt_sec))
                        series_map.setdefault("glucose_mg_dl", {}).setdefault(b, []).append(glu)

        all_bins = sorted({b for bd in series_map.values() for b in bd})
        if not all_bins:
            continue
        b_min = all_bins[0]
        cols: dict[str, np.ndarray] = {
            "t_sec": np.asarray([(b - b_min) * float(bin_dt_sec) for b in all_bins], dtype=np.float64)
        }
        for cname, bd in series_map.items():
            cols[cname] = np.asarray(
                [float(np.mean(bd[b])) if b in bd else float("nan") for b in all_bins],
                dtype=np.float32,
            )
        _write_parquet_columns(out_dir / f"{sid}.parquet", cols)
    return out_dir
