"""Конвертеры реальных сырых форматов Open Access датасетов (`.mat`, `.edf`, `.zip`, gzip REST)."""

from __future__ import annotations

import concurrent.futures
import csv
import gzip
import io
import math
import os
import re
import zipfile
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy.io

from medaittt.shards.adapters.base import RawSubjectStream
from medaittt.shards.download.transport import BytesFetchFn, UrlDownloadFn, safe_extract_zip
from medaittt.shards.schema import ClinicalEventRecord, WAVE_CHANNELS, WAVE_DTYPE, WAVE_SAMPLES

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
# Строгий белый список неинвазивных волн VitalDB (инвазивные ART/ABP/FEM/CVP/PAP запрещены).
_VITALDB_WAVE_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("PLETH", ("SNUADC/PLETH",)),
    ("ECG_II", ("SNUADC/ECG_II",)),
    ("ECG_AUX", ("SNUADC/ECG_V5", "SNUADC/ECG_I")),
    ("CO2", ("Primus/CO2",)),
)
_WILDPPG_PPG_KEYS: tuple[str, ...] = (
    "data_ppg_wrist",
    "data_ppg_chest",
    "data_ppg_head",
    "data_ppg_ankle",
)
_WILDPPG_TEMP_KEYS: tuple[str, ...] = (
    "data_temp_wrist",
    "data_temp_chest",
    "data_temp_head",
    "data_temp_ankle",
)
_WILDPPG_IMU_KEYS: tuple[str, ...] = (
    "data_imu_wrist",
    "data_imu_chest",
    "data_imu_head",
    "data_imu_ankle",
)
_PHASE2_ALLOWED_CSVS: frozenset[str] = frozenset(
    {
        "orig_fitbit_hr.csv",
        "orig_fitbit_st.csv",
        "orig_nonfitbit_hr.csv",
        "orig_nonfitbit_st.csv",
    }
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


def _build_wildppg_waves_32hz(
    ppg_channels: list[np.ndarray | None],
    n_win: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Строит каузальные 10-секундные окна (K, 4, 320) @ 32 Гц из 4 размещений PPG 25 Гц."""
    aligned: list[np.ndarray | None] = []
    has_any_2d = False
    for arr in ppg_channels[:WAVE_CHANNELS]:
        if arr is not None and arr.ndim == 2 and arr.shape[0] == n_win and arr.shape[1] == 200:
            aligned.append(arr)
            has_any_2d = True
        else:
            aligned.append(None)
    if not has_any_2d:
        return None, None

    valid_mask = np.zeros(n_win, dtype=bool)
    for arr in aligned:
        if arr is not None:
            valid_mask |= np.isfinite(arr).sum(axis=1) >= 16
    valid_indices = np.flatnonzero(valid_mask).astype(np.int64)
    if valid_indices.size == 0:
        return None, None

    k_win = int(valid_indices.shape[0])
    # 2 с каузального префикса (50 отсчётов) + 8 с текущего окна (200 отсчётов) = 10 с @ 25 Гц.
    buf_25hz = np.zeros((k_win, WAVE_CHANNELS, 250), dtype=np.float32)
    for ch_idx, arr in enumerate(aligned):
        if arr is None:
            continue
        for out_row, win_idx in enumerate(valid_indices.tolist()):
            curr = arr[win_idx]
            fin = np.isfinite(curr)
            if int(fin.sum()) < 16:
                continue
            mean_val = float(curr[fin].mean())
            curr_clean = np.where(fin, curr, mean_val).astype(np.float32)
            if win_idx > 0:
                prev_tail = arr[win_idx - 1, -50:]
                prev_fin = np.isfinite(prev_tail)
                if int(prev_fin.sum()) >= 16:
                    tail_mean = float(prev_tail[prev_fin].mean())
                    prefix = np.where(prev_fin, prev_tail, tail_mean).astype(np.float32)
                else:
                    prefix = np.full(50, curr_clean[0], dtype=np.float32)
            else:
                prefix = np.full(50, curr_clean[0], dtype=np.float32)
            buf_25hz[out_row, ch_idx, :50] = prefix
            buf_25hz[out_row, ch_idx, 50:] = curr_clean

    # Векторизованная линейная интерполяция 250 @ 25 Гц -> 320 @ 32 Гц без Python-цикла по окнам.
    pos = np.arange(WAVE_SAMPLES, dtype=np.float32) * np.float32(25.0 / 32.0)
    idx0 = np.floor(pos).astype(np.int64)
    idx1 = np.minimum(idx0 + 1, 249)
    alpha = (pos - idx0.astype(np.float32)).reshape(1, 1, WAVE_SAMPLES)
    interp = buf_25hz[:, :, idx0] * (1.0 - alpha) + buf_25hz[:, :, idx1] * alpha
    np.clip(interp, -65504.0, 65504.0, out=interp)
    return np.ascontiguousarray(interp.astype(WAVE_DTYPE)), valid_indices


def _reduce_wildppg_scalar(arr: np.ndarray | None, n_win: int) -> np.ndarray:
    """Сводит cell-массив WildPPG к длине ``n_win``, подавляя предупреждения на ``±inf``."""
    if arr is None or arr.size == 0:
        return np.full(n_win, np.nan, dtype=np.float32)
    return _bin_mean_1d(arr, n_win)


def _assemble_wildppg_subject(
    loaded_vars: dict[str, np.ndarray],
    subj_idx: int,
    *,
    include_waves: bool,
) -> RawSubjectStream | None:
    """Собирает ``RawSubjectStream`` одного участника WildPPG со всеми 4 PPG, IMU, Temp и высотой."""
    bpm = _extract_cell_entry(loaded_vars, "data_bpm_values", subj_idx)
    if bpm is None or bpm.size == 0:
        return None
    bpm_1d = bpm.reshape(-1).astype(np.float64)
    bpm_1d[(~np.isfinite(bpm_1d)) | (bpm_1d < 25.0) | (bpm_1d > 240.0)] = np.nan
    n_win = int(bpm_1d.shape[0])

    ppg_list = [
        _extract_cell_entry(loaded_vars, key, subj_idx) if key in loaded_vars else None
        for key in _WILDPPG_PPG_KEYS
    ]
    primary_ppg = next((p for p in ppg_list if p is not None), None)
    if primary_ppg is None:
        fallback_ppg_key = next((k for k in loaded_vars if "ppg" in k.lower()), None)
        primary_ppg = _extract_cell_entry(loaded_vars, fallback_ppg_key, subj_idx) if fallback_ppg_key else None
    is_2d_windows = (
        primary_ppg is not None and primary_ppg.ndim == 2 and primary_ppg.shape[1] == 200 and primary_ppg.shape[0] == n_win
    )
    t_sec = np.arange(n_win, dtype=np.float64) * (8.0 if is_2d_windows else 1.0)

    t_w = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_temp_wrist", subj_idx), n_win)
    t_c = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_temp_chest", subj_idx), n_win)
    t_h = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_temp_head", subj_idx), n_win)
    t_a = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_temp_ankle", subj_idx), n_win)
    if np.all(np.isnan(t_w)):
        alt_t = next((k for k in loaded_vars if "temp" in k.lower() and k not in _WILDPPG_TEMP_KEYS), None)
        if alt_t is not None:
            t_w = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, alt_t, subj_idx), n_win)
    temp_head_or_ankle = np.where(np.isfinite(t_h), t_h, t_a)

    i_w = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_imu_wrist", subj_idx), n_win)
    i_c = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_imu_chest", subj_idx), n_win)
    i_h = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_imu_head", subj_idx), n_win)
    i_a = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_imu_ankle", subj_idx), n_win)
    if np.all(np.isnan(i_w)) and np.all(np.isnan(i_c)) and np.all(np.isnan(i_a)):
        i_w, i_c, i_a = _extract_acc_axes(loaded_vars, subj_idx, n_win)
    imu_ankle_or_head = np.where(np.isfinite(i_a), i_a, i_h)

    alt_km = _reduce_wildppg_scalar(_extract_cell_entry(loaded_vars, "data_altitude_values", subj_idx), n_win) / 1000.0
    x_num = np.column_stack(
        [
            bpm_1d.astype(np.float32),
            _reduce_wildppg_scalar(primary_ppg, n_win),
            t_w,
            t_c,
            temp_head_or_ankle,
            i_w,
            i_c,
            imu_ankle_or_head,
        ]
    ).astype(np.float32)
    u_exo = np.column_stack([i_w, imu_ankle_or_head, alt_km, t_c - t_w]).astype(np.float32)
    waves, wave_indices = (
        _build_wildppg_waves_32hz(ppg_list, n_win) if include_waves and is_2d_windows else (None, None)
    )
    return RawSubjectStream(
        subject_id=f"wildppg_subj_{subj_idx:02d}",
        t_sec=t_sec,
        x_num=x_num,
        u_exo=u_exo,
        waves=waves,
        wave_fs_hz=None,
        wave_indices=wave_indices,
    )


class WildPPGWaveAdapter:
    """Адаптер ``WildPPG.mat`` (Tier 0) с полным сохранением 4 PPG 25→32 Гц, IMU, Temp и высоты."""

    dataset_id: str = "wildppg"
    tier: str = "tier0"
    is_eval_only: bool = False

    def __init__(
        self,
        mat_path: Path,
        *,
        max_subjects: int | None = None,
        dt_target_sec: float | None = None,
        include_waves: bool = True,
    ) -> None:
        """Создаёт потоковый адаптер напрямую над ``WildPPG.mat`` без промежуточных Parquet."""
        self._mat_path = Path(mat_path)
        self._max_subjects = max_subjects
        self.dt_target_sec = dt_target_sec
        self._include_waves = bool(include_waves)

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Загружает переменные по одной и отдаёт 4-канальные волны 32 Гц и мультисенсорные ряды."""
        var_names = sorted({name for name, _shape, _dtype in scipy.io.whosmat(str(self._mat_path))})
        if "data_bpm_values" not in var_names:
            raise ValueError("В файле WildPPG.mat отсутствует обязательный ключ 'data_bpm_values'.")

        keys_to_load = {"data_bpm_values", "data_altitude_values", *_WILDPPG_TEMP_KEYS, *_WILDPPG_IMU_KEYS}
        for key in var_names:
            low = key.lower()
            if "temp" in low or "acc" in low:
                keys_to_load.add(key)
        ppg_present = [k for k in _WILDPPG_PPG_KEYS if k in var_names]
        if not ppg_present:
            ppg_present = [k for k in var_names if "ppg" in k.lower()][:1]
        keys_to_load.update(ppg_present)

        loaded_vars: dict[str, np.ndarray] = {}
        for key in sorted(keys_to_load):
            if key in var_names:
                arr = _load_single_mat_var(self._mat_path, key)
                if arr is not None:
                    loaded_vars[key] = arr

        bpm_raw = loaded_vars["data_bpm_values"]
        n_total = int(bpm_raw.reshape(-1).shape[0])
        n_subjects = n_total if self._max_subjects is None else min(n_total, max(0, self._max_subjects))
        for subj_idx in range(n_subjects):
            stream = _assemble_wildppg_subject(loaded_vars, subj_idx, include_waves=self._include_waves)
            if stream is not None:
                yield stream, []


def _scale_vitaldb_wave_32hz(kind: str, values: np.ndarray) -> np.ndarray:
    """Каузально переводит сырую волну VitalDB в масштаб ``[-15, 15]`` без заглядывания в будущее."""
    out = values.astype(np.float32, copy=True)
    finite = np.isfinite(out)
    if kind == "PLETH":
        out[finite] = (out[finite] - 50.0) / 25.0
    elif kind == "CO2":
        out[finite] = (out[finite] - 20.0) / 20.0
    out[finite] = np.clip(out[finite], -15.0, 15.0)
    return out


def _bin_irregular_to_32hz(
    times: np.ndarray,
    values: np.ndarray,
    target_fs_hz: float,
) -> tuple[float, np.ndarray]:
    """Агрегирует пары ``(t, val)`` в равномерную сетку ``target_fs_hz`` через ``np.add.at``."""
    finite_t = np.isfinite(times)
    if not np.any(finite_t):
        return 0.0, np.empty(0, dtype=np.float32)
    t_valid = times[finite_t]
    v_valid = values[finite_t]
    t0_grid = float(math.floor(float(np.min(t_valid))))
    idx = np.floor((t_valid - t0_grid) * target_fs_hz).astype(np.int64)
    n_bins = int(np.max(idx)) + 1
    sums = np.zeros(n_bins, dtype=np.float64)
    counts = np.zeros(n_bins, dtype=np.int64)
    fin_v = np.isfinite(v_valid)
    np.add.at(sums, idx[fin_v], v_valid[fin_v])
    np.add.at(counts, idx[fin_v], 1)
    wave = np.full(n_bins, np.nan, dtype=np.float32)
    np.divide(sums, counts, out=wave, where=counts > 0)
    return t0_grid, wave


def _try_parse_implicit_snuadc_fast(
    data: bytes,
    target_fs_hz: float,
) -> tuple[float, np.ndarray] | None:
    """Быстрый C-парсер стандартного implicit-time формата VitalDB (``t0,``, ``t1,``, ``,val``)."""
    lines = data.split(b"\n")
    if len(lines) < 4:
        return None
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) < 4:
        return None
    try:
        p0 = lines[1].split(b",", 1)
        p1 = lines[2].split(b",", 1)
        if len(p0) != 2 or len(p1) != 2:
            return None
        t0 = float(p0[0].strip())
        t1 = float(p1[0].strip())
        dt = t1 - t0
        if not (math.isfinite(t0) and math.isfinite(dt) and dt > 0.0):
            return None
        v0 = float(p0[1].strip()) if p0[1].strip() else float("nan")
        v1 = float(p1[1].strip()) if p1[1].strip() else float("nan")
    except ValueError:
        return None

    tail_lines = lines[3:]
    if any(not ln.startswith(b",") for ln in tail_lines):
        return None
    # Заменяем пустые строки значений на nan, чтобы np.fromstring распарсил весь хвост в C.
    tail_buf = b"\n".join(ln[1:].strip() or b"nan" for ln in tail_lines)
    tail_vals = np.fromstring(tail_buf.decode("ascii", errors="replace"), dtype=np.float64, sep="\n")
    if tail_vals.shape[0] != len(tail_lines):
        return None
    values = np.empty(2 + tail_vals.shape[0], dtype=np.float64)
    values[0] = v0
    values[1] = v1
    values[2:] = tail_vals
    times = t0 + np.arange(values.shape[0], dtype=np.float64) * dt
    return _bin_irregular_to_32hz(times, values, target_fs_hz)


def _parse_vitaldb_snuadc_wave(raw_bytes: bytes, target_fs_hz: float = 32.0) -> tuple[float, np.ndarray]:
    """Парсит высокочастотный трек VitalDB (implicit 500 Гц или explicit CSV) и сводит к 32 Гц."""
    data = gzip.decompress(raw_bytes) if raw_bytes[:2] == b"\x1f\x8b" else raw_bytes
    normalized = data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    fast_res = _try_parse_implicit_snuadc_fast(normalized, target_fs_hz)
    if fast_res is not None:
        return fast_res

    text = normalized.decode("utf-8-sig", errors="replace")
    times: list[float] = []
    values: list[float] = []
    curr_t: float | None = None
    prev_t: float | None = None
    dt = 0.002
    for row_idx, line in enumerate(text.splitlines()):
        if row_idx == 0 or not line.strip():
            continue
        parts = line.split(",", 1)
        if len(parts) < 2:
            continue
        raw_t = parts[0].strip()
        if raw_t:
            parsed_t = _parse_float(raw_t)
            if math.isfinite(parsed_t):
                if prev_t is not None and parsed_t > prev_t:
                    dt = parsed_t - prev_t
                prev_t = parsed_t
                curr_t = parsed_t
            else:
                continue
        elif curr_t is not None:
            curr_t += dt
        else:
            continue
        times.append(curr_t)
        values.append(_parse_float(parts[1]))
    return _bin_irregular_to_32hz(
        np.asarray(times, dtype=np.float64),
        np.asarray(values, dtype=np.float64),
        target_fs_hz,
    )


def _download_vitaldb_track_cached(track_path: Path, tid: str, fetch_bytes_fn: BytesFetchFn) -> Path:
    """Атомарно сохраняет gzip-трек VitalDB на диск при отсутствии в локальном кэше."""
    if not track_path.is_file():
        payload = fetch_bytes_fn(f"{_VITALDB_API_BASE}/{tid}")
        tmp_path = track_path.with_name(f"{track_path.name}.tmp")
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, track_path)
    return track_path


def _prefetch_vitaldb_tracks(
    cache_dir: Path,
    tids: set[str],
    fetch_bytes_fn: BytesFetchFn,
    max_workers: int,
) -> dict[str, Path]:
    """Параллельно подкачивает отсутствующие треки VitalDB в ``cache_dir/tracks/<tid>.gz``."""
    tracks_dir = cache_dir / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Path] = {}
    missing: list[str] = []
    for tid in sorted(tids):
        dst = tracks_dir / f"{tid}.gz"
        if dst.is_file():
            result[tid] = dst
        else:
            missing.append(tid)

    if not missing:
        return result
    workers = max(1, int(max_workers))
    if workers == 1 or len(missing) == 1:
        for tid in missing:
            result[tid] = _download_vitaldb_track_cached(tracks_dir / f"{tid}.gz", tid, fetch_bytes_fn)
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(_download_vitaldb_track_cached, tracks_dir / f"{tid}.gz", tid, fetch_bytes_fn): tid
            for tid in missing
        }
        for fut in concurrent.futures.as_completed(futures):
            tid = futures[fut]
            result[tid] = fut.result()
    return result


def _causal_wave_amp(
    t_union: np.ndarray,
    t0_sec: float,
    wave_1d: np.ndarray,
    fs_hz: float = 32.0,
    window_sec: float = 10.0,
) -> np.ndarray:
    """Вычисляет каузальную амплитуду (std) волны на интервале ``[t - window_sec, t]``."""
    out = np.full(t_union.shape[0], np.nan, dtype=np.float32)
    n_len = int(wave_1d.shape[0])
    if n_len == 0:
        return out
    for idx, t_val in enumerate(t_union.tolist()):
        end_i = int(math.floor((t_val - t0_sec) * fs_hz)) + 1
        start_i = int(math.floor((t_val - window_sec - t0_sec) * fs_hz))
        lo = max(0, start_i)
        hi = min(n_len, end_i)
        if hi - lo < 2:
            continue
        seg = wave_1d[lo:hi]
        fin = seg[np.isfinite(seg)]
        if fin.size >= 2:
            out[idx] = float(np.std(fin))
    return out


def _save_vitaldb_case_waves(
    tmap: dict[str, str],
    track_paths: dict[str, Path],
    npz_path: Path,
    t_union: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Сохраняет 4-канальную матрицу 32 Гц ``(4, L)`` и возвращает ``(PLETH_AMP, ECG_AMP)``."""
    parsed: list[tuple[str, float, np.ndarray] | None] = []
    min_t0: float | None = None
    max_end: float | None = None
    for kind, candidates in _VITALDB_WAVE_SPECS:
        tid = next((tmap[c] for c in candidates if c in tmap), None)
        if tid is None or tid not in track_paths:
            parsed.append(None)
            continue
        t0_sec, raw_wave = _parse_vitaldb_snuadc_wave(track_paths[tid].read_bytes(), target_fs_hz=32.0)
        if raw_wave.size == 0:
            parsed.append(None)
            continue
        scaled = _scale_vitaldb_wave_32hz(kind, raw_wave)
        end_sec = t0_sec + float(scaled.shape[0]) / 32.0
        min_t0 = t0_sec if min_t0 is None else min(min_t0, t0_sec)
        max_end = end_sec if max_end is None else max(max_end, end_sec)
        parsed.append((kind, t0_sec, scaled))

    if min_t0 is None or max_end is None:
        return None, None
    total_len = max(1, int(math.ceil((max_end - min_t0) * 32.0)))
    mat = np.full((WAVE_CHANNELS, total_len), np.nan, dtype=np.float32)
    for ch_idx, entry in enumerate(parsed):
        if entry is None:
            continue
        _kind, t0_sec, arr = entry
        offset = max(0, int(round((t0_sec - min_t0) * 32.0)))
        copy_len = min(arr.shape[0], total_len - offset)
        if copy_len > 0:
            mat[ch_idx, offset : offset + copy_len] = arr[:copy_len]

    np.savez_compressed(
        npz_path,
        t0_sec=np.float64(min_t0),
        waves_32hz=mat.astype(WAVE_DTYPE),
    )
    pleth_amp = _causal_wave_amp(t_union, min_t0, mat[0]) if parsed[0] is not None else None
    ecg_amp = _causal_wave_amp(t_union, min_t0, mat[1]) if parsed[1] is not None else None
    return pleth_amp, ecg_amp


def fetch_and_convert_vitaldb(
    raw_dir: Path,
    out_tabular_dir: Path,
    *,
    fetch_bytes_fn: BytesFetchFn,
    max_subjects: int = 30,
    include_waves: bool = False,
    max_workers: int = 8,
) -> Path:
    """Загружает операции VitalDB через gzip REST API (многопоточно с дисковым кэшем треков).

    Args:
        raw_dir: Каталог кэша таблиц ``cases``, ``trks`` и папки ``tracks/<tid>.gz``.
        out_tabular_dir: Целевой каталог для ``case_<id>.parquet`` и ``case_<id>.waves.npz``.
        fetch_bytes_fn: Функция загрузки байтов по HTTPS URL.
        max_subjects: Максимальное число отбираемых операций с ``HR``, ``SpO2`` и ``ART_MBP``.
        include_waves: Скачивать ли неинвазивные волны ``SNUADC`` / ``Primus/CO2`` (строго без ``ART``).
        max_workers: Число потоков ``ThreadPoolExecutor`` для параллельной подкачки треков.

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

    selected = [
        cid
        for cid in sorted(tracks_by_case)
        if any(n in tracks_by_case[cid] for n in _VITALDB_NONINVASIVE_MAP["HR"])
        and any(n in tracks_by_case[cid] for n in _VITALDB_NONINVASIVE_MAP["SpO2"])
        and "Solar8000/ART_MBP" in tracks_by_case[cid]
    ][: max(0, max_subjects)]

    needed_tids: set[str] = set()
    for cid in selected:
        tmap = tracks_by_case[cid]
        for candidates in _VITALDB_NONINVASIVE_MAP.values():
            chosen = next((tmap[c] for c in candidates if c in tmap), None)
            if chosen is not None:
                needed_tids.add(chosen)
        needed_tids.add(tmap["Solar8000/ART_MBP"])
        for v_name in _VITALDB_VASOPRESSOR_TRACKS:
            if v_name in tmap:
                needed_tids.add(tmap[v_name])
        if include_waves:
            for _kind, candidates in _VITALDB_WAVE_SPECS:
                chosen = next((tmap[c] for c in candidates if c in tmap), None)
                if chosen is not None:
                    needed_tids.add(chosen)

    track_paths = _prefetch_vitaldb_tracks(cache_dir, needed_tids, fetch_bytes_fn, max_workers)
    out_dir = Path(out_tabular_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cid in selected:
        tmap = tracks_by_case[cid]
        named_tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for out_col, candidates in _VITALDB_NONINVASIVE_MAP.items():
            chosen = next((tmap[c] for c in candidates if c in tmap), None)
            if chosen is not None:
                named_tracks[out_col] = _parse_vitaldb_track(track_paths[chosen].read_bytes())

        t_mbp, v_mbp = _parse_vitaldb_track(track_paths[tmap["Solar8000/ART_MBP"]].read_bytes())
        v_mbp = v_mbp.copy()
        v_mbp[(~np.isfinite(v_mbp)) | (v_mbp <= 20.0) | (v_mbp >= 250.0)] = np.nan
        named_tracks["Solar8000/ART_MBP"] = (t_mbp, v_mbp)

        vaso_tracks = {
            v_name: _parse_vitaldb_track(track_paths[tmap[v_name]].read_bytes())
            for v_name in _VITALDB_VASOPRESSOR_TRACKS
            if v_name in tmap
        }
        if vaso_tracks:
            vaso_aligned = _align_tracks_on_union_time(vaso_tracks)
            t_vaso = vaso_aligned.pop("t_sec")
            stacked = np.vstack([arr.astype(np.float64) for arr in vaso_aligned.values()])
            valid_any = np.any(np.isfinite(stacked), axis=0)
            named_tracks["vasopressor"] = (t_vaso, np.where(valid_any, np.nansum(stacked, axis=0), np.nan))

        table_cols = _align_tracks_on_union_time(named_tracks)
        if not table_cols:
            continue
        if include_waves:
            pleth_amp, ecg_amp = _save_vitaldb_case_waves(
                tmap, track_paths, out_dir / f"case_{cid:04d}.waves.npz", table_cols["t_sec"]
            )
            if pleth_amp is not None:
                table_cols["PLETH_AMP"] = pleth_amp
            if ecg_amp is not None:
                table_cols["ECG_AMP"] = ecg_amp
        _write_parquet_columns(out_dir / f"case_{cid:04d}.parquet", table_cols)
    return out_dir


def _slice_causal_vitaldb_windows(
    t_sec: np.ndarray,
    npz_path: Path,
    dt_target_sec: float | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Извлекает каузальные 10-с окна ``(K, 4, 320)`` @ 32 Гц строго внутри каждого бина."""
    with np.load(npz_path) as data:
        t0_sec = float(data["t0_sec"])
        mat = np.asarray(data["waves_32hz"], dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] != WAVE_CHANNELS or mat.shape[1] == 0:
        return None, None
    t0_stream = float(t_sec[0])
    if dt_target_sec is not None and dt_target_sec > 0.0:
        bin_ids = np.floor((t_sec - t0_stream) / dt_target_sec).astype(np.int64)
        # Привязываем окно к последнему индексу внутри каждого бина, чтобы _bin_stream сохранил именно его.
        last_idx_by_bin: dict[int, int] = {}
        for tok_i, b_id in enumerate(bin_ids.tolist()):
            last_idx_by_bin[b_id] = tok_i
        targets = [
            (last_idx_by_bin[b_id], t0_stream + float(b_id + 1) * dt_target_sec)
            for b_id in sorted(last_idx_by_bin)
        ]
    else:
        targets = [(tok_i, float(t_val)) for tok_i, t_val in enumerate(t_sec.tolist())]

    selected_idx: list[int] = []
    selected_wins: list[np.ndarray] = []
    n_len = int(mat.shape[1])
    for tok_i, bin_end in targets:
        hi = int(math.floor((bin_end - t0_sec) * 32.0))
        lo = hi - WAVE_SAMPLES
        src_lo = max(0, lo)
        src_hi = min(n_len, hi)
        if src_hi <= src_lo:
            continue
        win = np.full((WAVE_CHANNELS, WAVE_SAMPLES), np.nan, dtype=np.float32)
        win[:, src_lo - lo : src_hi - lo] = mat[:, src_lo:src_hi]
        if not np.any(np.isfinite(win).sum(axis=1) >= 32):
            continue
        win_clean = np.where(np.isfinite(win), win, 0.0)
        np.clip(win_clean, -65504.0, 65504.0, out=win_clean)
        selected_idx.append(tok_i)
        selected_wins.append(win_clean.astype(WAVE_DTYPE))

    if not selected_wins:
        return None, None
    return np.stack(selected_wins, axis=0), np.asarray(selected_idx, dtype=np.int64)


class VitalDBWaveAdapter:
    """Адаптер VitalDB (Tier 1) с каузальными неинвазивными волнами ``SNUADC`` 500→32 Гц."""

    dataset_id: str = "vitaldb"
    tier: str = "tier1"
    is_eval_only: bool = True

    def __init__(
        self,
        root_dir: Path,
        dt_target_sec: float | None = None,
        max_gap_sec: float = 30.0,
    ) -> None:
        """Обогащает ``VitalDBAdapter`` локальными неинвазивными волнами ``case_XXXX.waves.npz``."""
        from medaittt.shards.adapters.clinical import VitalDBAdapter

        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec
        self._base = VitalDBAdapter(self._root_dir, dt_target_sec=dt_target_sec, max_gap_sec=max_gap_sec)

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Возвращает неинвазивные каналы, волны 32 Гц (если есть) и изолированные события гипотензии."""
        for stream, events in self._base.iter_subjects():
            npz_path = self._root_dir / f"{stream.subject_id}.waves.npz"
            if not npz_path.is_file():
                yield stream, events
                continue
            waves, wave_indices = _slice_causal_vitaldb_windows(stream.t_sec, npz_path, self.dt_target_sec)
            if waves is None or wave_indices is None:
                yield stream, events
                continue
            yield (
                RawSubjectStream(
                    subject_id=stream.subject_id,
                    t_sec=stream.t_sec,
                    x_num=stream.x_num,
                    sqi=stream.sqi,
                    u_exo=stream.u_exo,
                    m_exo=stream.m_exo,
                    waves=waves,
                    wave_fs_hz=None,
                    wave_indices=wave_indices,
                ),
                events,
            )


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


def _validate_zip_member_path(member_name: str) -> PurePosixPath:
    """Проверяет имя записи ZIP на отсутствие абсолютных путей, дисков и сегментов ``..``."""
    posix_name = member_name.replace("\\", "/")
    if ":" in posix_name or posix_name.startswith("/"):
        raise ValueError(f"Обнаружена попытка Zip Slip в архиве: {member_name!r}")
    rel = PurePosixPath(posix_name)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Обнаружена попытка Zip Slip в архиве: {member_name!r}")
    return rel


def _iter_nonempty_csv_lines(binary_stream: io.BufferedIOBase | object) -> Iterator[str]:
    """Пропускает ведущие пустые строки CSV (особенность всех таблиц Stanford COVID Phase 2)."""
    text_stream = io.TextIOWrapper(binary_stream, encoding="utf-8-sig", errors="replace", newline="")  # type: ignore[arg-type]
    header_seen = False
    for line in text_stream:
        if not header_seen:
            if not line.strip():
                continue
            header_seen = True
        yield line


def _stream_phase2_member(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    bin_dt_sec: float,
    hr_sums: dict[int, float],
    hr_cnts: dict[int, int],
    step_sums: dict[int, float],
) -> None:
    """Потоково агрегирует один CSV участника Phase 2 без сохранения распакованного файла на диск."""
    name_low = PurePosixPath(info.filename.replace("\\", "/")).name.lower()
    is_hr = name_low.endswith("_hr.csv")
    with zf.open(info, "r") as raw_handle:
        reader = csv.DictReader(_iter_nonempty_csv_lines(raw_handle))
        norm = {f.strip().lower().strip('"'): f for f in (reader.fieldnames or [])}
        dt_field = norm.get("datetime") or norm.get("start_datetime")
        val_field = norm.get("heartrate") if is_hr else norm.get("steps")
        if dt_field is None or val_field is None:
            return
        for row in reader:
            epoch = _parse_iso_to_epoch(row.get(dt_field, "") or "")
            val = _parse_float(row.get(val_field))
            if epoch is None or not math.isfinite(val):
                continue
            b = int(math.floor(epoch / bin_dt_sec))
            if is_hr:
                if 25.0 <= val <= 240.0:
                    hr_sums[b] = hr_sums.get(b, 0.0) + val
                    hr_cnts[b] = hr_cnts.get(b, 0) + 1
            elif val >= 0.0:
                step_sums[b] = step_sums.get(b, 0.0) + val


class StanfordPhase2StreamingAdapter:
    """Потоковый Tier 0 адаптер ``COVID-19-Phase2-Wearables.zip`` (>1000 участников, 0 ГБ распаковки)."""

    dataset_id: str = "stanford_covid_phase2"
    tier: str = "tier0"
    is_eval_only: bool = False

    def __init__(
        self,
        zip_path: Path,
        *,
        max_subjects: int | None = None,
        bin_dt_sec: float = 300.0,
    ) -> None:
        """Создаёт потоковый адаптер напрямую над ZIP64-архивом Stanford COVID-19 Phase 2."""
        if bin_dt_sec <= 0.0:
            raise ValueError(f"bin_dt_sec должен быть > 0, получено: {bin_dt_sec}")
        self._zip_path = Path(zip_path)
        self._max_subjects = max_subjects
        self._bin_dt_sec = float(bin_dt_sec)
        self.dt_target_sec: float | None = None

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Читает участников ``PXXXXXX/`` потоком из ZIP и отдаёт 5-минутные ряды HR/RHR/Steps."""
        with zipfile.ZipFile(self._zip_path, mode="r") as zf:
            members_by_pid: dict[str, list[zipfile.ZipInfo]] = {}
            for info in zf.infolist():
                if info.is_dir():
                    continue
                rel = _validate_zip_member_path(info.filename)
                if len(rel.parts) < 2 or rel.name.lower() not in _PHASE2_ALLOWED_CSVS:
                    continue
                members_by_pid.setdefault(rel.parts[-2], []).append(info)

            pids = sorted(members_by_pid)
            if self._max_subjects is not None:
                pids = pids[: max(0, self._max_subjects)]

            for pid in pids:
                hr_sums: dict[int, float] = {}
                hr_cnts: dict[int, int] = {}
                step_sums: dict[int, float] = {}
                for info in sorted(members_by_pid[pid], key=lambda item: item.filename):
                    _stream_phase2_member(
                        zf,
                        info,
                        bin_dt_sec=self._bin_dt_sec,
                        hr_sums=hr_sums,
                        hr_cnts=hr_cnts,
                        step_sums=step_sums,
                    )
                all_bins = sorted(set(hr_sums) | set(step_sums))
                if not all_bins:
                    continue
                b_min = all_bins[0]
                t_sec = np.asarray([(b - b_min) * self._bin_dt_sec for b in all_bins], dtype=np.float64)
                x_num = np.full((len(all_bins), 8), np.nan, dtype=np.float32)
                u_exo = np.full((len(all_bins), 4), np.nan, dtype=np.float32)
                for idx, b in enumerate(all_bins):
                    hr_val = hr_sums[b] / hr_cnts[b] if b in hr_cnts else float("nan")
                    step_val = step_sums.get(b, float("nan"))
                    x_num[idx, 0] = hr_val
                    u_exo[idx, 0] = step_val
                    hour_utc = datetime.fromtimestamp(b * self._bin_dt_sec, tz=timezone.utc).hour
                    if math.isfinite(hr_val) and hour_utc < 6 and (not math.isfinite(step_val) or step_val == 0.0):
                        x_num[idx, 1] = hr_val
                yield RawSubjectStream(subject_id=pid, t_sec=t_sec, x_num=x_num, u_exo=u_exo), []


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
