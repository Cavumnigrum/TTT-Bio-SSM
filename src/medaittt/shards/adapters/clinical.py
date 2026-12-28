"""Локальные Open Access адаптеры клинических датасетов (VitalDB, CinC 2019, Auricle)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from medaittt.shards.adapters.base import (
    RawSubjectStream,
    extract_allowlisted_channels,
    extract_time_column,
    find_column,
    iter_tabular_files,
    read_tabular_file,
    sort_by_time,
)
from medaittt.shards.schema import ClinicalEventRecord

# Строгие allowlist-перечни исключают утечку ABP/MAP, лабораторных анализов и гемодинамики.
_VITALDB_ALLOWLIST: tuple[str, ...] = (
    "HR",
    "SpO2",
    "Resp",
    "Temp",
    "EtCO2",
    "PLETH_AMP",
    "ECG_AMP",
    "PI",
)
_VITALDB_MAP_CANDIDATES: tuple[str, ...] = ("Solar8000/ART_MBP", "ART_MBP", "MAP", "MBP")
_VITALDB_VASOPRESSOR_CANDIDATES: tuple[str, ...] = (
    "vasopressor",
    "norepinephrine",
    "epinephrine",
    "phenylephrine",
    "ephedrine",
    "vasopressin",
)
_VITALDB_INDUCTION_SEC: float = 900.0
_VITALDB_HYPO_THRESHOLD: float = 65.0
_VITALDB_HYPO_MIN_SEC: float = 60.0
_VITALDB_MAX_GAP_SEC: float = 30.0

_CINC2019_ALLOWLIST: tuple[str, ...] = ("HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp")

_AURICLE_ALLOWLIST: tuple[str, ...] = ("PPG", "ECG", "SCG", "HR", "SpO2", "Resp", "Temp", "ACC_MAG")

_HEMODYNAMICS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("t_sec", pa.float64(), nullable=False),
        pa.field("SV", pa.float64(), nullable=True),
        pa.field("CO", pa.float64(), nullable=True),
        pa.field("SVR", pa.float64(), nullable=True),
        pa.field("hf_label", pa.int64(), nullable=True),
    ]
)


def _find_sustained_hypo_start(
    t_sec: np.ndarray,
    map_vals: np.ndarray,
    threshold: float = _VITALDB_HYPO_THRESHOLD,
    min_duration_sec: float = _VITALDB_HYPO_MIN_SEC,
    max_gap_sec: float = _VITALDB_MAX_GAP_SEC,
) -> float | None:
    """Возвращает начало первого непрерывного эпизода MAP < threshold длительностью >= min_duration_sec."""
    start_time: float | None = None
    prev_time: float | None = None
    for idx in range(t_sec.shape[0]):
        val = map_vals[idx]
        if np.isfinite(val) and val < threshold:
            now = float(t_sec[idx])
            # Большой разрыв между строками разрывает непрерывность эпизода гипотензии.
            if start_time is None or (prev_time is not None and now - prev_time > max_gap_sec):
                start_time = now
            prev_time = now
            if now - start_time >= min_duration_sec:
                return start_time
        else:
            start_time = None
            prev_time = None
    return None


def _find_first_therapeutic_vasopressor(
    t_sec: np.ndarray,
    cols: dict[str, np.ndarray],
    induction_sec: float = _VITALDB_INDUCTION_SEC,
) -> float | None:
    """Находит момент первого введения вазопрессора строго после окна индукции (> 900 с)."""
    normalized = {name.strip().lower(): arr for name, arr in cols.items()}
    earliest: float | None = None
    for candidate in _VITALDB_VASOPRESSOR_CANDIDATES:
        arr = normalized.get(candidate.lower())
        if arr is None or arr.shape[0] != t_sec.shape[0]:
            continue
        hit_mask = (t_sec > induction_sec) & np.isfinite(arr) & (arr > 0.0)
        if np.any(hit_mask):
            hit_time = float(t_sec[np.flatnonzero(hit_mask)[0]])
            if earliest is None or hit_time < earliest:
                earliest = hit_time
    return earliest


class VitalDBAdapter:
    """Адаптер VitalDB (Tier 1): скрывает ABP/MAP и цензурирует по вазопрессорам после 900 с."""

    dataset_id: str = "vitaldb"
    tier: str = "tier1"
    is_eval_only: bool = True

    def __init__(
        self,
        root_dir: Path,
        dt_target_sec: float | None = None,
        max_gap_sec: float = _VITALDB_MAX_GAP_SEC,
    ) -> None:
        """Создаёт адаптер над локальной директорией файлов VitalDB.

        Args:
            root_dir: Путь к локальной папке с CSV/Parquet записями операций.
            dt_target_sec: Необязательный шаг биннинга в секундах (по умолчанию без ресемплинга).
            max_gap_sec: Максимальный допустимый разрыв между соседними отсчётами гипотензии в секундах.
        """
        if not np.isfinite(max_gap_sec) or max_gap_sec <= 0.0:
            raise ValueError(f"Параметр max_gap_sec должен быть положительным, получено: {max_gap_sec}.")
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec
        self._max_gap_sec = float(max_gap_sec)

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Читает операции, формируя неинвазивные входы и скрытые события гипотензии."""
        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=30.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _VITALDB_ALLOWLIST, n_rows)

            sid = path.stem
            stream = RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num)

            map_col = find_column(cols, _VITALDB_MAP_CANDIDATES)
            hypo_t = (
                None
                if map_col is None
                else _find_sustained_hypo_start(t_sec, map_col, max_gap_sec=self._max_gap_sec)
            )
            censor_t = _find_first_therapeutic_vasopressor(t_sec, cols)

            events: list[ClinicalEventRecord] = []
            if hypo_t is not None:
                events.append(
                    ClinicalEventRecord(
                        subject_id=sid,
                        event_time_sec=hypo_t,
                        event_type="hypotension",
                        censor_time_sec=censor_t,
                    )
                )
            elif censor_t is not None:
                # Сохраняем метку цензурирования, даже если гипотензия не успела развиться.
                events.append(
                    ClinicalEventRecord(
                        subject_id=sid,
                        event_time_sec=censor_t,
                        event_type="vasopressor_censor",
                        censor_time_sec=censor_t,
                    )
                )
            yield stream, events


class CinC2019Adapter:
    """Адаптер PhysioNet/CinC 2019 (Tier 2A): строго 7 витальных каналов без лабораторных анализов."""

    dataset_id: str = "cinc2019"
    tier: str = "tier2a"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной директорией ``.psv`` файлов CinC 2019.

        Args:
            root_dir: Корневая директория с ``.psv`` (например, ``training_setA/B``).
            dt_target_sec: Необязательный шаг биннинга в секундах.
        """
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Читает ``.psv`` файлы, полностью игнорируя все лабораторные и демографические столбцы."""
        for path in iter_tabular_files(self._root_dir, suffixes=(".psv",)):
            n_rows, cols = read_tabular_file(path, delimiter="|")
            if n_rows == 0:
                continue

            iculos = find_column(cols, ("ICULOS",))
            if iculos is not None:
                if iculos.shape[0] != n_rows or not np.all(np.isfinite(iculos)):
                    raise ValueError(
                        f"Временная колонка 'ICULOS' ({path}) содержит NaN/Inf или не совпадает с числом строк {n_rows}."
                    )
                t_sec = (iculos - 1.0) * 3600.0
            else:
                t_sec = np.arange(n_rows, dtype=np.float64) * 3600.0
            t_sec, cols = sort_by_time(t_sec, cols)

            # 8-й канал остаётся NaN (m_num[:, 7] = 0), чтобы не пропустить ни одну лабораторию.
            x_num = extract_allowlisted_channels(cols, _CINC2019_ALLOWLIST, n_rows)
            sid = path.stem
            stream = RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num)

            events: list[ClinicalEventRecord] = []
            sepsis_col = find_column(cols, ("SepsisLabel",))
            if sepsis_col is not None and sepsis_col.shape[0] == n_rows:
                hits = np.flatnonzero(np.isfinite(sepsis_col) & (sepsis_col > 0.5))
                if hits.size > 0:
                    events.append(
                        ClinicalEventRecord(
                            subject_id=sid,
                            event_time_sec=float(t_sec[hits[0]]),
                            event_type="sepsis_onset",
                            censor_time_sec=None,
                        )
                    )
            yield stream, events


class AuricleAdapter:
    """Адаптер Auricle (Tier 3C): выносит SV/CO/SVR/hf_label в отдельный ``hemodynamics.parquet``."""

    dataset_id: str = "auricle"
    tier: str = "tier3c_auricle"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной директорией записей Auricle.

        Args:
            root_dir: Путь к локальной папке с CSV/Parquet файлами субъектов.
            dt_target_sec: Необязательный шаг биннинга в секундах.
        """
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec
        self._hemo_rows: dict[str, list[object]] = {
            "subject_id": [],
            "t_sec": [],
            "SV": [],
            "CO": [],
            "SVR": [],
            "hf_label": [],
        }

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Итерирует неинвазивные каналы и накапливает скрытые гемодинамические цели отдельно."""
        for key in self._hemo_rows:
            self._hemo_rows[key].clear()

        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=10.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _AURICLE_ALLOWLIST, n_rows)
            sid = path.stem

            sv_col = find_column(cols, ("SV",))
            co_col = find_column(cols, ("CO",))
            svr_col = find_column(cols, ("SVR",))
            hf_col = find_column(cols, ("hf_label",))
            for idx in range(n_rows):
                self._hemo_rows["subject_id"].append(sid)
                self._hemo_rows["t_sec"].append(float(t_sec[idx]))
                self._hemo_rows["SV"].append(
                    None if sv_col is None or not np.isfinite(sv_col[idx]) else float(sv_col[idx])
                )
                self._hemo_rows["CO"].append(
                    None if co_col is None or not np.isfinite(co_col[idx]) else float(co_col[idx])
                )
                self._hemo_rows["SVR"].append(
                    None if svr_col is None or not np.isfinite(svr_col[idx]) else float(svr_col[idx])
                )
                self._hemo_rows["hf_label"].append(
                    None if hf_col is None or not np.isfinite(hf_col[idx]) else int(round(float(hf_col[idx])))
                )

            yield RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num), []

    def write_hemodynamics_parquet(self, path: Path) -> None:
        """Сохраняет скрытые цели ``SV, CO, SVR, hf_label`` в отдельный Parquet-файл.

        Args:
            path: Целевой путь к ``hemodynamics.parquet``.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "subject_id": pa.array(self._hemo_rows["subject_id"], type=pa.string()),
                "t_sec": pa.array(self._hemo_rows["t_sec"], type=pa.float64()),
                "SV": pa.array(self._hemo_rows["SV"], type=pa.float64()),
                "CO": pa.array(self._hemo_rows["CO"], type=pa.float64()),
                "SVR": pa.array(self._hemo_rows["SVR"], type=pa.float64()),
                "hf_label": pa.array(self._hemo_rows["hf_label"], type=pa.int64()),
            },
            schema=_HEMODYNAMICS_SCHEMA,
        )
        pq.write_table(table, target)
