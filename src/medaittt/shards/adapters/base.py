"""Базовые контракты, ресемплер макро-токенов/волн и утилиты адаптеров датасетов."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from medaittt.shards.io import TokenShardWriter
from medaittt.shards.schema import (
    EXO_DIM,
    EXO_MASK_DIM,
    NO_WAVE_OFFSET,
    NUM_CHANNELS,
    TOKEN_DTYPE,
    WAVE_CHANNELS,
    WAVE_DTYPE,
    WAVE_SAMPLES,
    ClinicalEventRecord,
    write_events_parquet,
)

CIRCADIAN_PERIOD_SEC: float = 86400.0
CIRCADIAN_HARMONICS: int = 4
TARGET_WAVE_FS_HZ: float = 32.0
_FLOAT16_LIMIT: float = 65504.0
_MAX_EMPTY_BINS: int = 2_000_000
_MISSING_TEXT_TOKENS: frozenset[str] = frozenset({"", "na", "nan", "null", "none"})
_TIME_COL_CANDIDATES: tuple[str, ...] = ("t_sec", "time_sec", "timestamp_sec", "timestamp", "time")
_PROTECTED_TIME_COL_NAMES: frozenset[str] = frozenset(
    name.lower() for name in (*_TIME_COL_CANDIDATES, "iculos")
)


@dataclass(frozen=True)
class RawSubjectStream:
    """Сырой поток наблюдений одного субъекта без клинических меток исхода.

    Attributes:
        subject_id: Уникальный идентификатор субъекта внутри датасета.
        t_sec: Временные метки наблюдений в секундах, одномерный массив (N,).
        x_num: Числовые физиологические каналы формы (N, 8); пропуски кодируются NaN.
        sqi: Необязательный индекс качества сигнала формы (N,) в диапазоне [0, 1].
        u_exo: Необязательные экзогенные признаки формы (N, 4) или (N, 12).
        m_exo: Необязательная маска наблюдаемости 4 экзогенных групп формы (N, 4).
        waves: Необязательные волновые окна формы (K, C, L), 1 <= C <= 4.
        wave_fs_hz: Исходная частота дискретизации волн в Гц для ресемплинга до 32 Гц.
        wave_indices: Индексы макро-токенов формы (K,) для разреженных волновых окон.
    """

    subject_id: str
    t_sec: np.ndarray
    x_num: np.ndarray
    sqi: np.ndarray | None = None
    u_exo: np.ndarray | None = None
    m_exo: np.ndarray | None = None
    waves: np.ndarray | None = None
    wave_fs_hz: float | None = None
    wave_indices: np.ndarray | None = None


@runtime_checkable
class DatasetAdapter(Protocol):
    """Протокол адаптера датасета, отдающего изолированный поток сигналов и события."""

    dataset_id: str
    tier: str
    is_eval_only: bool

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Итерирует пары ``(поток_сигналов, клинические_события)`` по субъектам."""
        ...


@runtime_checkable
class HemodynamicsExporter(Protocol):
    """Опциональный протокол выгрузки отдельной таблицы гемодинамических таргетов."""

    def write_hemodynamics_parquet(self, path: Path) -> None:
        """Записывает накопленные гемодинамические цели в отдельный Parquet-файл."""
        ...


def compute_circadian_fourier(t_sec: np.ndarray) -> np.ndarray:
    """Строит циркадный базис Фурье (n=1..4, период 86400 с) формы (N, 8).

    Args:
        t_sec: Одномерный массив временных меток в секундах.

    Returns:
        Массив float32 формы (N, 8) со значениями sin/cos гармоник 1..4.

    Raises:
        ValueError: Если ``t_sec`` не одномерный или содержит NaN/Inf.
    """
    t = np.asarray(t_sec, dtype=np.float64)
    if t.ndim != 1:
        raise ValueError(f"Ожидался одномерный массив t_sec, получена форма: {t.shape}.")
    if not np.all(np.isfinite(t)):
        raise ValueError("Массив t_sec содержит нечисловые или бесконечные значения.")

    out = np.empty((t.shape[0], CIRCADIAN_HARMONICS * 2), dtype=np.float32)
    base_phase = (2.0 * np.pi / CIRCADIAN_PERIOD_SEC) * t
    for idx in range(CIRCADIAN_HARMONICS):
        harmonic = float(idx + 1)
        phase = harmonic * base_phase
        out[:, 2 * idx] = np.sin(phase).astype(np.float32)
        out[:, 2 * idx + 1] = np.cos(phase).astype(np.float32)
    return out


def compute_delta_num(t_sec: np.ndarray, m_num: np.ndarray) -> np.ndarray:
    """Вычисляет время с последнего валидного (не-NaN) измерения каждого из 8 каналов.

    Args:
        t_sec: Отсортированный одномерный массив временных меток (N,).
        m_num: Маска наблюдаемости каналов формы (N, 8) с единицами на валидных отсчётах.

    Returns:
        Массив float32 формы (N, 8) с неотрицательными интервалами давности.

    Raises:
        ValueError: Если формы ``t_sec`` и ``m_num`` не согласованы.
    """
    t = np.asarray(t_sec, dtype=np.float64)
    mask = np.asarray(m_num, dtype=np.float32)
    if t.ndim != 1 or mask.shape != (t.shape[0], NUM_CHANNELS):
        raise ValueError(
            f"Ожидались формы t_sec=(N,) и m_num=(N, {NUM_CHANNELS}), получено {t.shape} и {mask.shape}."
        )
    n_rows = t.shape[0]
    delta = np.zeros((n_rows, NUM_CHANNELS), dtype=np.float32)
    if n_rows == 0:
        return delta

    # До первого наблюдения канала отсчитываем от начала записи, чтобы исключить NaN/Inf.
    last_seen = np.full(NUM_CHANNELS, t[0], dtype=np.float64)
    for row_idx in range(n_rows):
        now = t[row_idx]
        observed = mask[row_idx] > 0.5
        last_seen[observed] = now
        elapsed = np.maximum(0.0, now - last_seen)
        elapsed[observed] = 0.0
        delta[row_idx] = elapsed.astype(np.float32)
    return delta


def resample_waveform_window(
    wave: np.ndarray,
    src_fs_hz: float,
    target_fs_hz: float = TARGET_WAVE_FS_HZ,
    target_samples: int = WAVE_SAMPLES,
) -> np.ndarray:
    """Ресемплирует одно волновое окно в канонический формат float16 (4, 320).

    Args:
        wave: Двумерный массив сигнала формы (C, L), где 1 <= C <= 4 и L >= 1.
        src_fs_hz: Исходная частота дискретизации сигнала в Гц.
        target_fs_hz: Целевая частота дискретизации (по умолчанию 32 Гц).
        target_samples: Целевое число отсчётов на окно (по умолчанию 320).

    Returns:
        Массив dtype ``WAVE_DTYPE`` (little-endian float16) формы (4, target_samples).

    Raises:
        ValueError: Если форма волны или частоты дискретизации некорректны.
    """
    arr = np.asarray(wave, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[0] > WAVE_CHANNELS or arr.shape[1] < 1:
        raise ValueError(
            f"Ожидалась форма волны (C, L) с 1 <= C <= {WAVE_CHANNELS} и L >= 1, получено: {arr.shape}."
        )
    if not np.isfinite(src_fs_hz) or src_fs_hz <= 0.0:
        raise ValueError(f"Параметр src_fs_hz должен быть положительным, получено: {src_fs_hz}.")
    if not np.isfinite(target_fs_hz) or target_fs_hz <= 0.0:
        raise ValueError(f"Параметр target_fs_hz должен быть положительным, получено: {target_fs_hz}.")
    if target_samples <= 0:
        raise ValueError(f"Параметр target_samples должен быть положительным, получено: {target_samples}.")

    n_ch, n_src = arr.shape
    clean = np.where(np.isfinite(arr), arr, 0.0)
    if abs(src_fs_hz - target_fs_hz) <= 1e-9:
        resampled = clean
    else:
        n_out = max(1, int(round(n_src * (target_fs_hz / src_fs_hz))))
        t_src = np.arange(n_src, dtype=np.float64) / src_fs_hz
        t_dst = np.arange(n_out, dtype=np.float64) / target_fs_hz
        resampled = np.empty((n_ch, n_out), dtype=np.float64)
        for ch_idx in range(n_ch):
            resampled[ch_idx] = np.interp(t_dst, t_src, clean[ch_idx])

    out = np.zeros((WAVE_CHANNELS, target_samples), dtype=np.float64)
    copy_len = min(target_samples, resampled.shape[1])
    out[:n_ch, :copy_len] = resampled[:, :copy_len]
    # Клиппинг предотвращает переполнение в +-inf при приведении к float16.
    np.clip(out, -_FLOAT16_LIMIT, _FLOAT16_LIMIT, out=out)
    return out.astype(WAVE_DTYPE)


def _normalize_exo(
    t_sec: np.ndarray,
    u_exo_raw: np.ndarray | None,
    m_exo_raw: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Собирает матрицу u_exo (N, 12) с циркадным Фурье в 0..7 и маску m_exo (N, 4)."""
    n_rows = t_sec.shape[0]
    circadian = compute_circadian_fourier(t_sec)
    u_exo = np.zeros((n_rows, EXO_DIM), dtype=np.float32)
    u_exo[:, :8] = circadian
    m_exo = np.zeros((n_rows, EXO_MASK_DIM), dtype=np.float32)
    m_exo[:, 0] = 1.0

    if u_exo_raw is not None:
        raw = np.asarray(u_exo_raw, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[0] != n_rows or raw.shape[1] not in (4, EXO_DIM):
            raise ValueError(
                f"Ожидалась форма u_exo (N, 4) или (N, {EXO_DIM}), получено: {raw.shape}."
            )
        if raw.shape[1] == 4:
            extra = raw
        else:
            finite_circ = np.isfinite(raw[:, :8])
            u_exo[:, :8] = np.where(finite_circ, raw[:, :8], circadian)
            extra = raw[:, 8:]
        finite_extra = np.isfinite(extra)
        u_exo[:, 8:] = np.where(finite_extra, extra, 0.0)
        m_exo[:, 1] = finite_extra[:, 0].astype(np.float32)
        m_exo[:, 2] = finite_extra[:, 1].astype(np.float32)
        m_exo[:, 3] = np.any(finite_extra[:, 2:4], axis=1).astype(np.float32)

    if m_exo_raw is not None:
        mask = np.asarray(m_exo_raw, dtype=np.float32)
        if mask.shape != (n_rows, EXO_MASK_DIM):
            raise ValueError(
                f"Ожидалась форма m_exo ({n_rows}, {EXO_MASK_DIM}), получено: {mask.shape}."
            )
        m_exo = np.where(np.isfinite(mask), np.clip(mask, 0.0, 1.0), 0.0).astype(np.float32)

    return u_exo, m_exo


def _group_nanmean(
    values: np.ndarray,
    row_to_group: np.ndarray,
    n_groups: int,
) -> np.ndarray:
    """Вычисляет среднее с учётом NaN по группам за O(N) без квадратичных циклов."""
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    safe = np.where(finite, arr, 0.0)
    out_shape = (n_groups, *arr.shape[1:])
    sums = np.zeros(out_shape, dtype=np.float64)
    counts = np.zeros(out_shape, dtype=np.int64)
    np.add.at(sums, row_to_group, safe)
    np.add.at(counts, row_to_group, finite.astype(np.int64))
    out = np.full(out_shape, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=out, where=counts > 0)
    return out


def _validate_wave_indices(
    wave_indices: np.ndarray | None,
    k_waves: int,
    n_raw_tokens: int,
) -> np.ndarray | None:
    """Проверяет индексы волновых окон до любых операций индексации."""
    if k_waves == 0:
        if wave_indices is not None and np.asarray(wave_indices).size > 0:
            raise ValueError("Нельзя передавать непустой wave_indices при нулевом числе волновых окон.")
        return None
    if wave_indices is None:
        if k_waves == n_raw_tokens:
            return None
        raise ValueError("Для разреженных волн необходимо явно передать wave_indices.")

    idx = np.asarray(wave_indices)
    if (
        idx.ndim != 1
        or idx.dtype == np.bool_
        or not np.issubdtype(idx.dtype, np.integer)
    ):
        raise ValueError("Параметр wave_indices должен быть одномерным целочисленным массивом.")
    if idx.shape[0] != k_waves:
        raise ValueError(
            f"Длина wave_indices ({idx.shape[0]}) должна совпадать с числом волновых окон ({k_waves})."
        )
    if np.any(idx < 0) or np.any(idx >= n_raw_tokens):
        raise ValueError(f"Индексы wave_indices выходят за границы [0, {n_raw_tokens}).")
    if np.unique(idx).shape[0] != k_waves:
        raise ValueError("Массив wave_indices содержит дублирующиеся индексы.")
    return idx.astype(np.int64, copy=False)


def _bin_stream(
    t_sec: np.ndarray,
    x_num: np.ndarray,
    sqi: np.ndarray | None,
    u_exo: np.ndarray | None,
    m_exo: np.ndarray | None,
    dt_target_sec: float,
    keep_empty_bins: bool,
    wave_indices: np.ndarray | None,
    max_bins: int = _MAX_EMPTY_BINS,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
]:
    """Агрегирует поток по временным бинам ширины dt_target_sec за O(N)."""
    if not np.isfinite(dt_target_sec) or dt_target_sec <= 0.0:
        raise ValueError(f"Параметр dt_target_sec должен быть положительным, получено: {dt_target_sec}.")

    t0 = float(t_sec[0])
    bin_ids = np.floor((t_sec - t0) / dt_target_sec).astype(np.int64)
    n_bins_total = int(bin_ids[-1]) + 1
    if keep_empty_bins and n_bins_total > max_bins:
        raise ValueError(
            f"Число бинов ({n_bins_total}) превышает безопасный лимит max_bins={max_bins}."
        )

    # Сортируем по bin_ids на случай float-границ и группируем за один проход O(N).
    if np.any(np.diff(bin_ids) < 0):
        b_order = np.argsort(bin_ids, kind="mergesort")
        sorted_bins = bin_ids[b_order]
        inv_b = np.empty_like(b_order)
        inv_b[b_order] = np.arange(b_order.shape[0])
        x_g = x_num[b_order]
        sqi_g = None if sqi is None else sqi[b_order]
        u_g = None if u_exo is None else u_exo[b_order]
        m_g = None if m_exo is None else m_exo[b_order]
    else:
        sorted_bins = bin_ids
        inv_b = None
        x_g, sqi_g, u_g, m_g = x_num, sqi, u_exo, m_exo

    change_points = np.flatnonzero(np.diff(sorted_bins) > 0) + 1
    starts = np.concatenate(([0], change_points))
    unique_bins = sorted_bins[starts]
    n_groups = unique_bins.shape[0]
    ends = np.concatenate((change_points, [sorted_bins.shape[0]]))
    row_to_group = np.repeat(np.arange(n_groups, dtype=np.int64), ends - starts)

    grp_x = _group_nanmean(x_g, row_to_group, n_groups).astype(np.float32)
    grp_sqi = None if sqi_g is None else _group_nanmean(sqi_g, row_to_group, n_groups).astype(np.float32)
    grp_u = None if u_g is None else _group_nanmean(u_g, row_to_group, n_groups).astype(np.float32)
    grp_m = None if m_g is None else _group_nanmean(m_g, row_to_group, n_groups).astype(np.float32)

    if keep_empty_bins:
        out_t = t0 + np.arange(n_bins_total, dtype=np.float64) * dt_target_sec
        out_x = np.full((n_bins_total, NUM_CHANNELS), np.nan, dtype=np.float32)
        out_x[unique_bins] = grp_x
        out_sqi = None
        if grp_sqi is not None:
            out_sqi = np.full(n_bins_total, np.nan, dtype=np.float32)
            out_sqi[unique_bins] = grp_sqi
        out_u = None
        if grp_u is not None and u_exo is not None:
            out_u = np.full((n_bins_total, u_exo.shape[1]), np.nan, dtype=np.float32)
            out_u[unique_bins] = grp_u
        out_m = None
        if grp_m is not None:
            out_m = np.full((n_bins_total, EXO_MASK_DIM), np.nan, dtype=np.float32)
            out_m[unique_bins] = grp_m
    else:
        out_t = t0 + unique_bins.astype(np.float64) * dt_target_sec
        out_x, out_sqi, out_u, out_m = grp_x, grp_sqi, grp_u, grp_m

    if wave_indices is None:
        return out_t, out_x, out_sqi, out_u, out_m, None, None

    # При коллизии нескольких окон внутри одного бина выбираем окно с максимальным t_sec.
    kept_by_pos: dict[int, tuple[float, int]] = {}
    for wave_row, old_tok_idx in enumerate(wave_indices.tolist()):
        grp_pos = int(row_to_group[old_tok_idx if inv_b is None else int(inv_b[old_tok_idx])])
        new_pos = int(unique_bins[grp_pos]) if keep_empty_bins else grp_pos
        tok_time = float(t_sec[old_tok_idx])
        prev = kept_by_pos.get(new_pos)
        if prev is None or tok_time >= prev[0]:
            kept_by_pos[new_pos] = (tok_time, wave_row)
    new_positions = np.array(sorted(kept_by_pos.keys()), dtype=np.int64)
    keep_wave_rows = np.array([kept_by_pos[int(pos)][1] for pos in new_positions], dtype=np.int64)
    return out_t, out_x, out_sqi, out_u, out_m, new_positions, keep_wave_rows


def _prepare_stream_waves(
    stream: RawSubjectStream,
    validated_indices: np.ndarray | None,
    n_tokens: int,
    order_inv: np.ndarray | None,
    keep_wave_rows: np.ndarray | None,
    mapped_indices: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Приводит волновые окна субъекта к формату (K, 4, 320) float16 и согласованным индексам."""
    if stream.waves is None:
        return None, None

    raw_waves = np.asarray(stream.waves, dtype=np.float64)
    k_waves = int(raw_waves.shape[0])
    if k_waves == 0:
        return None, None

    if validated_indices is not None:
        w_idx = order_inv[validated_indices] if order_inv is not None else validated_indices
    else:
        w_idx = order_inv.copy() if order_inv is not None else np.arange(k_waves, dtype=np.int64)

    if mapped_indices is not None and keep_wave_rows is not None:
        raw_waves = raw_waves[keep_wave_rows]
        w_idx = mapped_indices
    elif validated_indices is None and len(w_idx) == n_tokens:
        # Плотный поток с сортировкой по времени переупорядочивает сами волны.
        sort_by_pos = np.argsort(w_idx)
        raw_waves = raw_waves[sort_by_pos]
        w_idx = w_idx[sort_by_pos]

    out_waves = np.empty((raw_waves.shape[0], WAVE_CHANNELS, WAVE_SAMPLES), dtype=WAVE_DTYPE)
    if stream.wave_fs_hz is not None or raw_waves.shape[1:] != (WAVE_CHANNELS, WAVE_SAMPLES):
        fs_hz = TARGET_WAVE_FS_HZ if stream.wave_fs_hz is None else float(stream.wave_fs_hz)
        for idx in range(raw_waves.shape[0]):
            out_waves[idx] = resample_waveform_window(raw_waves[idx], src_fs_hz=fs_hz)
    else:
        clean = np.where(np.isfinite(raw_waves), raw_waves, 0.0)
        np.clip(clean, -_FLOAT16_LIMIT, _FLOAT16_LIMIT, out=clean)
        out_waves = np.ascontiguousarray(clean.astype(WAVE_DTYPE))

    if np.any(w_idx < 0) or np.any(w_idx >= n_tokens):
        raise ValueError("Индексы волновых окон выходят за границы сформированной траектории.")
    if validated_indices is None and raw_waves.shape[0] == n_tokens:
        return out_waves, None
    return out_waves, w_idx


def resample_stream_to_tokens(
    stream: RawSubjectStream,
    dt_target_sec: float | None = None,
    keep_empty_bins: bool = False,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Конвертирует ``RawSubjectStream`` в массив ``TOKEN_DTYPE`` и опциональные волны.

    Args:
        stream: Сырой поток сигналов одного субъекта.
        dt_target_sec: Необязательный шаг биннинга по времени в секундах.
        keep_empty_bins: Сохранять ли полностью пустые бины при биннинге.

    Returns:
        Кортеж ``(tokens, waves, wave_indices)``, готовый для ``TokenShardWriter.append_subject``.

    Raises:
        ValueError: Если входы несогласованы, пусты или содержат некорректные метки времени.
    """
    if not stream.subject_id:
        raise ValueError("Поле subject_id не должно быть пустым.")
    t_raw = np.asarray(stream.t_sec, dtype=np.float64)
    x_raw = np.asarray(stream.x_num, dtype=np.float32)
    if t_raw.ndim != 1 or t_raw.shape[0] == 0:
        raise ValueError("Массив t_sec должен быть непустым одномерным массивом.")
    if not np.all(np.isfinite(t_raw)):
        raise ValueError("Массив t_sec содержит NaN или Inf.")
    if x_raw.shape != (t_raw.shape[0], NUM_CHANNELS):
        raise ValueError(f"Ожидалась форма x_num (N, {NUM_CHANNELS}), получено: {x_raw.shape}.")

    sqi_raw = None if stream.sqi is None else np.asarray(stream.sqi, dtype=np.float32)
    if sqi_raw is not None and sqi_raw.shape != (t_raw.shape[0],):
        raise ValueError(f"Ожидалась форма sqi (N,), получено: {sqi_raw.shape}.")

    validated_wave_indices: np.ndarray | None = None
    if stream.waves is None:
        if stream.wave_indices is not None:
            raise ValueError("Нельзя указывать wave_indices при waves=None.")
    else:
        raw_waves_check = np.asarray(stream.waves)
        if raw_waves_check.ndim != 3:
            raise ValueError(
                f"Ожидался трёхмерный массив waves (K, C, L), получено: {raw_waves_check.shape}."
            )
        validated_wave_indices = _validate_wave_indices(
            stream.wave_indices,
            k_waves=int(raw_waves_check.shape[0]),
            n_raw_tokens=int(t_raw.shape[0]),
        )

    order_inv: np.ndarray | None = None
    u_raw = None if stream.u_exo is None else np.asarray(stream.u_exo, dtype=np.float32)
    m_raw = None if stream.m_exo is None else np.asarray(stream.m_exo, dtype=np.float32)
    if np.any(np.diff(t_raw) < 0.0):
        order = np.argsort(t_raw, kind="mergesort")
        order_inv = np.empty_like(order)
        order_inv[order] = np.arange(order.shape[0])
        t_raw = t_raw[order]
        x_raw = x_raw[order]
        if sqi_raw is not None:
            sqi_raw = sqi_raw[order]
        if u_raw is not None:
            u_raw = u_raw[order]
        if m_raw is not None:
            m_raw = m_raw[order]

    mapped_indices: np.ndarray | None = None
    keep_wave_rows: np.ndarray | None = None
    if dt_target_sec is not None:
        in_wave_idx = None
        if stream.waves is not None and int(np.asarray(stream.waves).shape[0]) > 0:
            base_idx = (
                validated_wave_indices
                if validated_wave_indices is not None
                else np.arange(t_raw.shape[0], dtype=np.int64)
            )
            in_wave_idx = order_inv[base_idx] if order_inv is not None else base_idx
        t_sec, x_num, sqi_arr, u_arr, m_arr, mapped_indices, keep_wave_rows = _bin_stream(
            t_raw,
            x_raw,
            sqi_raw,
            u_raw,
            m_raw,
            dt_target_sec=dt_target_sec,
            keep_empty_bins=keep_empty_bins,
            wave_indices=in_wave_idx,
        )
    else:
        t_sec, x_num, sqi_arr, u_arr, m_arr = t_raw, x_raw, sqi_raw, u_raw, m_raw

    n_tokens = t_sec.shape[0]
    m_num = np.isfinite(x_num).astype(np.float32)
    x_clean = np.where(m_num > 0.5, x_num, 0.0).astype(np.float32)
    delta_num = compute_delta_num(t_sec, m_num)

    dt_sec = np.empty(n_tokens, dtype=np.float32)
    if n_tokens == 1:
        dt_sec[0] = float(dt_target_sec) if dt_target_sec is not None else 1.0
    else:
        diffs = np.maximum(0.0, np.diff(t_sec))
        pos_diffs = diffs[diffs > 0.0]
        if dt_target_sec is not None:
            dt_sec[0] = float(dt_target_sec)
        elif pos_diffs.size > 0:
            dt_sec[0] = float(np.median(pos_diffs))
        else:
            dt_sec[0] = 1.0
        dt_sec[1:] = diffs.astype(np.float32)

    if sqi_arr is None:
        sqi_clean = m_num.mean(axis=1).astype(np.float32)
    else:
        sqi_clean = np.where(np.isfinite(sqi_arr), np.clip(sqi_arr, 0.0, 1.0), 0.0).astype(
            np.float32
        )

    u_exo, m_exo = _normalize_exo(t_sec, u_arr, m_arr)

    tokens = np.zeros(n_tokens, dtype=TOKEN_DTYPE)
    tokens["t_sec"] = t_sec
    tokens["dt_sec"] = dt_sec
    tokens["x_num"] = x_clean
    tokens["m_num"] = m_num
    tokens["delta_num"] = delta_num
    tokens["sqi"] = sqi_clean
    tokens["u_exo"] = u_exo
    tokens["m_exo"] = m_exo
    tokens["wave_offset"] = NO_WAVE_OFFSET

    waves, wave_indices = _prepare_stream_waves(
        stream,
        validated_indices=validated_wave_indices,
        n_tokens=n_tokens,
        order_inv=order_inv,
        keep_wave_rows=keep_wave_rows,
        mapped_indices=mapped_indices,
    )
    return tokens, waves, wave_indices


def compile_adapter_to_shard(
    adapter: DatasetAdapter,
    out_dir: Path,
    write_events: bool = True,
) -> Path:
    """Компилирует поток адаптера в бинарный шард ShardFormat v1 и опциональный Parquet событий.

    Args:
        adapter: Адаптер, реализующий протокол ``DatasetAdapter``.
        out_dir: Целевая директория шарда.
        write_events: Записывать ли изолированный ``events.parquet`` (и ``hemodynamics.parquet``).

    Returns:
        Путь к директории созданного шарда.
    """
    target_dir = Path(out_dir)
    all_events: list[ClinicalEventRecord] = []
    dt_target = getattr(adapter, "dt_target_sec", None)

    with TokenShardWriter(target_dir, dataset_id=adapter.dataset_id) as writer:
        for stream, events in adapter.iter_subjects():
            tokens, waves, wave_indices = resample_stream_to_tokens(
                stream,
                dt_target_sec=dt_target,
            )
            writer.append_subject(
                stream.subject_id,
                tokens,
                waves=waves,
                dataset_id=adapter.dataset_id,
                wave_indices=wave_indices,
            )
            if write_events and events:
                all_events.extend(events)
        writer.finalize()

    if write_events:
        write_events_parquet(target_dir / "events.parquet", all_events)
        if isinstance(adapter, HemodynamicsExporter):
            adapter.write_hemodynamics_parquet(target_dir / "hemodynamics.parquet")

    return target_dir


def _parse_float_token(raw: str | None) -> float:
    """Безопасно переводит строковую ячейку CSV/PSV в float64 (пропуски -> NaN)."""
    if raw is None:
        return float("nan")
    text = raw.strip()
    if text.lower() in _MISSING_TEXT_TOKENS:
        return float("nan")
    return float(text)


_TIMESTAMP_SCALES: dict[str, float] = {
    "s": 1.0,
    "ms": 1e3,
    "us": 1e6,
    "ns": 1e9,
}


def _parquet_timestamp_to_seconds(column: pa.ChunkedArray, unit: str) -> np.ndarray:
    """Конвертирует Arrow timestamp (в т.ч. с tz) в секунды float64 без зависимости от tzdata."""
    scale = _TIMESTAMP_SCALES.get(unit)
    if scale is None:
        raise ValueError(f"Неподдерживаемая единица измерения timestamp: {unit!r}.")
    # Физическое представление Arrow timestamp уже хранится в UTC от Unix epoch.
    raw_ints = column.cast(pa.int64()).to_pylist()
    return np.asarray(
        [float("nan") if val is None else float(val) / scale for val in raw_ints],
        dtype=np.float64,
    )


def read_tabular_file(
    path: Path,
    delimiter: str = ",",
) -> tuple[int, dict[str, np.ndarray]]:
    """Читает числовые столбцы локального CSV/PSV или Parquet файла без внешних зависимостей.

    Args:
        path: Путь к файлу ``.csv``, ``.psv`` или ``.parquet``.
        delimiter: Разделитель для текстовых таблиц.

    Returns:
        Кортеж ``(n_rows, columns)``, где ключи словаря — оригинальные имена столбцов.

    Raises:
        ValueError: Если расширение файла или тип временной колонки не поддерживается.
    """
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".parquet":
        table = pq.read_table(target)
        n_rows = int(table.num_rows)
        cols: dict[str, np.ndarray] = {}
        for field in table.schema:
            name = field.name
            col_type = field.type
            is_time_col = name.strip().lower() in _PROTECTED_TIME_COL_NAMES

            # Булевы колонки не должны молча преобразовываться в числовые физиологические каналы.
            if pa.types.is_boolean(col_type):
                if is_time_col:
                    raise ValueError(
                        f"Временная колонка {name!r} в файле {target} имеет недопустимый тип bool."
                    )
                continue

            if pa.types.is_timestamp(col_type):
                cols[name] = _parquet_timestamp_to_seconds(table.column(name), col_type.unit)
                continue

            if pa.types.is_integer(col_type) or pa.types.is_floating(col_type):
                raw_list = table.column(name).to_pylist()
                cols[name] = np.asarray(
                    [float("nan") if val is None else float(val) for val in raw_list],
                    dtype=np.float64,
                )
                continue

            if is_time_col:
                raise ValueError(
                    f"Временная колонка {name!r} в файле {target} имеет неподдерживаемый тип: {col_type}."
                )
        return n_rows, cols

    if suffix not in {".csv", ".psv", ".tsv"}:
        raise ValueError(f"Неподдерживаемый формат файла таблицы: {target}.")

    with target.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        fieldnames = list(reader.fieldnames or [])
        buffers: dict[str, list[float]] = {name: [] for name in fieldnames}
        n_rows = 0
        for row in reader:
            n_rows += 1
            for name in fieldnames:
                val = row.get(name)
                try:
                    buffers[name].append(_parse_float_token(val))
                except ValueError:
                    buffers[name].append(float("nan"))

    cols = {name: np.asarray(values, dtype=np.float64) for name, values in buffers.items()}
    return n_rows, cols


def read_string_rows(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    """Читает строки текстовой таблицы (например, реестра обострений) без потери строк."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter=delimiter)
        return [
            {str(k).strip(): ("" if v is None else v.strip()) for k, v in row.items() if k is not None}
            for row in reader
        ]


def iter_tabular_files(
    root_dir: Path,
    suffixes: tuple[str, ...] = (".csv", ".parquet"),
    exclude_names: frozenset[str] = frozenset(),
) -> list[Path]:
    """Возвращает отсортированный список файлов данных в директории, исключая служебные."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Директория датасета не найдена: {root}.")
    lower_suffixes = {s.lower() for s in suffixes}
    excluded_lower = {name.lower() for name in exclude_names}
    files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path.suffix.lower() in lower_suffixes
        and path.name.lower() not in excluded_lower
    ]
    return files


def find_column(cols: dict[str, np.ndarray], candidates: tuple[str, ...]) -> np.ndarray | None:
    """Находит первый столбец по регистронезависимому списку допустимых имён."""
    normalized = {name.strip().lower(): arr for name, arr in cols.items()}
    for candidate in candidates:
        found = normalized.get(candidate.strip().lower())
        if found is not None:
            return found
    return None


def extract_time_column(
    cols: dict[str, np.ndarray],
    n_rows: int,
    default_dt_sec: float = 1.0,
    context: str = "",
) -> np.ndarray:
    """Извлекает временную ось в секундах либо строит сетку по умолчанию при её отсутствии.

    Raises:
        ValueError: Если найденная временная колонка содержит NaN/Inf или неверную длину.
    """
    normalized = {name.strip().lower(): (name, arr) for name, arr in cols.items()}
    for candidate in _TIME_COL_CANDIDATES:
        hit = normalized.get(candidate)
        if hit is None:
            continue
        col_name, time_col = hit
        if time_col.shape[0] != n_rows or not np.all(np.isfinite(time_col)):
            where = f" ({context})" if context else ""
            raise ValueError(
                f"Временная колонка {col_name!r}{where} содержит NaN/Inf или не совпадает с числом строк {n_rows}."
            )
        return time_col.astype(np.float64, copy=True)
    return np.arange(n_rows, dtype=np.float64) * float(default_dt_sec)


def sort_by_time(
    t_sec: np.ndarray,
    cols: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Сортирует временную ось и все числовые столбцы в хронологическом порядке."""
    if t_sec.shape[0] <= 1 or not np.any(np.diff(t_sec) < 0.0):
        return t_sec, cols
    order = np.argsort(t_sec, kind="mergesort")
    return t_sec[order], {name: arr[order] for name, arr in cols.items()}


def extract_allowlisted_channels(
    cols: dict[str, np.ndarray],
    allowlist: tuple[str, ...],
    n_rows: int,
) -> np.ndarray:
    """Формирует матрицу (N, 8) исключительно из явно разрешённых неинвазивных столбцов."""
    matrix = np.full((n_rows, NUM_CHANNELS), np.nan, dtype=np.float32)
    normalized = {name.strip().lower(): arr for name, arr in cols.items()}
    for ch_idx, col_name in enumerate(allowlist[:NUM_CHANNELS]):
        found = normalized.get(col_name.strip().lower())
        if found is not None and found.shape[0] == n_rows:
            matrix[:, ch_idx] = found.astype(np.float32)
    return matrix
