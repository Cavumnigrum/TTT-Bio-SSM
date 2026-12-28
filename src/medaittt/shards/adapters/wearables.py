"""Локальные Open Access адаптеры носимых датасетов (Tier 0 и Tier 3A–3E)."""

from __future__ import annotations

from collections.abc import Iterator
import math
from pathlib import Path

import numpy as np

from medaittt.shards.adapters.base import (
    RawSubjectStream,
    extract_allowlisted_channels,
    extract_time_column,
    find_column,
    iter_tabular_files,
    read_string_rows,
    read_tabular_file,
    sort_by_time,
)
from medaittt.shards.schema import ClinicalEventRecord

_STANFORD_ALLOWLIST: tuple[str, ...] = ("HR", "RHR", "SpO2", "Temp", "Resp", "HRV", "EDA", "ACC_MAG")
_TOLIFE_ALLOWLIST: tuple[str, ...] = ("SHRI", "BRI", "PRVI", "MI", "SpO2", "HR", "Resp", "Temp")
_TOLIFE_REGISTER_NAMES: frozenset[str] = frozenset(
    {"exacerbations_register.csv", "exacerbations register.csv"}
)
# В PerHeart разрешены только носимые IMU/барометр/ЧСС; домашние АД/SpO2/вес строго исключены.
_PERHEART_ALLOWLIST: tuple[str, ...] = (
    "imu_x",
    "imu_y",
    "imu_z",
    "imu_mag",
    "barometer",
    "hr",
    "skin_temp",
    "wearable_steps",
)
_PERHEART_WEIGHT_COLS: tuple[str, ...] = ("home_weight_kg", "home_weight", "weight_kg", "weight")
_PERHEART_SPO2_COLS: tuple[str, ...] = ("home_spo2", "spo2_home", "spo2")
_PERHEART_SBP_COLS: tuple[str, ...] = ("home_sbp", "bp_sbp", "sbp")
_PERHEART_WEIGHT_WINDOW_SEC: float = 72.0 * 3600.0
_PERHEART_WEIGHT_DELTA_KG: float = 2.0

_SEIZURE_ALLOWLIST: tuple[str, ...] = ("HR", "BVP", "EDA", "TEMP", "ACC_X", "ACC_Y", "ACC_Z", "IBI")
_WICHERS_ALLOWLIST: tuple[str, ...] = (
    "mood",
    "anxious",
    "energy",
    "sad",
    "irritated",
    "relaxed",
    "sleep_quality",
    "activity",
)
_BIG_IDEAS_ALLOWLIST: tuple[str, ...] = ("HR", "EDA", "TEMP", "BVP", "ACC_X", "ACC_Y", "ACC_Z", "IBI")
_BIG_IDEAS_CGM_COLS: tuple[str, ...] = (
    "CGM_Dexcom_G6",
    "cgm_dexcom",
    "dexcom_g6",
    "dexcom_mg_dl",
    "glucose_mg_dl",
    "cgm",
    "dexcom",
    "glucose",
)
_PRETRAIN_DEFAULT_ALLOWLIST: tuple[str, ...] = (
    "HR",
    "PPG",
    "ECG",
    "EDA",
    "TEMP",
    "ACC_X",
    "ACC_Y",
    "ACC_Z",
)
_MIMIC_DEFAULT_ALLOWLIST: tuple[str, ...] = ("PLETH", "II", "III", "V", "RESP", "HR", "SpO2", "Temp")


def _first_positive_event(
    sid: str,
    t_sec: np.ndarray,
    flag_col: np.ndarray | None,
    event_type: str,
) -> list[ClinicalEventRecord]:
    """Возвращает первое бинарное событие (> 0.5) из скрытого столбца разметки."""
    if flag_col is None or flag_col.shape[0] != t_sec.shape[0]:
        return []
    hits = np.flatnonzero(np.isfinite(flag_col) & (flag_col > 0.5))
    if hits.size == 0:
        return []
    return [
        ClinicalEventRecord(
            subject_id=sid,
            event_time_sec=float(t_sec[hits[0]]),
            event_type=event_type,
            censor_time_sec=None,
        )
    ]


def _extract_perheart_events(
    sid: str,
    t_sec: np.ndarray,
    cols: dict[str, np.ndarray],
) -> list[ClinicalEventRecord]:
    """Строит клинические события по скрытым домашним весу, SpO2 и SBP."""
    events: list[ClinicalEventRecord] = []

    weight_col = find_column(cols, _PERHEART_WEIGHT_COLS)
    if weight_col is not None and weight_col.shape[0] == t_sec.shape[0]:
        # Сравниваем каждый замер с минимумом предыдущих замеров за последние 72 часа.
        for idx in range(t_sec.shape[0]):
            w_now = weight_col[idx]
            if not np.isfinite(w_now):
                continue
            t_now = t_sec[idx]
            win_mask = (
                (t_sec >= t_now - _PERHEART_WEIGHT_WINDOW_SEC)
                & (t_sec < t_now)
                & np.isfinite(weight_col)
            )
            if np.any(win_mask) and float(w_now - np.min(weight_col[win_mask])) >= _PERHEART_WEIGHT_DELTA_KG:
                events.append(
                    ClinicalEventRecord(sid, float(t_now), "weight_gain", None)
                )
                break

    spo2_col = find_column(cols, _PERHEART_SPO2_COLS)
    if spo2_col is not None and spo2_col.shape[0] == t_sec.shape[0]:
        hits = np.flatnonzero(np.isfinite(spo2_col) & (spo2_col < 90.0))
        if hits.size > 0:
            events.append(
                ClinicalEventRecord(sid, float(t_sec[hits[0]]), "desaturation", None)
            )

    sbp_col = find_column(cols, _PERHEART_SBP_COLS)
    if sbp_col is not None and sbp_col.shape[0] == t_sec.shape[0]:
        high_hits = np.flatnonzero(np.isfinite(sbp_col) & (sbp_col > 180.0))
        if high_hits.size > 0:
            events.append(
                ClinicalEventRecord(sid, float(t_sec[high_hits[0]]), "hypertensive_crisis", None)
            )
        low_hits = np.flatnonzero(np.isfinite(sbp_col) & (sbp_col < 90.0))
        if low_hits.size > 0:
            events.append(
                ClinicalEventRecord(sid, float(t_sec[low_hits[0]]), "hypotension", None)
            )

    events.sort(key=lambda ev: ev.event_time_sec)
    return events


class StanfordCovidAdapter:
    """Адаптер Stanford COVID-19 Wearables (Tier 3A): HR, Steps, Sleep и скрытый symptom_onset."""

    dataset_id: str = "stanford_covid"
    tier: str = "tier3a"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной папкой файлов Stanford COVID-19."""
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Извлекает HR, шаги/сон в u_exo и событие ``symptom_onset``."""
        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=300.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _STANFORD_ALLOWLIST, n_rows)

            u_extra = np.full((n_rows, 4), np.nan, dtype=np.float32)
            steps_col = find_column(cols, ("Steps", "step_count"))
            sleep_col = find_column(cols, ("Sleep", "sleep_state"))
            if steps_col is not None and steps_col.shape[0] == n_rows:
                u_extra[:, 0] = steps_col.astype(np.float32)
            if sleep_col is not None and sleep_col.shape[0] == n_rows:
                u_extra[:, 1] = sleep_col.astype(np.float32)

            sid = path.stem
            onset_col = find_column(cols, ("symptom_onset", "onset"))
            events = _first_positive_event(sid, t_sec, onset_col, "symptom_onset")
            yield RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num, u_exo=u_extra), events


class TolifeCopdAdapter:
    """Адаптер EU HORIZON TOLIFE COPD (Tier 3B): суточные индексы и реестр обострений."""

    dataset_id: str = "tolife_copd"
    tier: str = "tier3b"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной папкой файлов TOLIFE COPD."""
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec

    def _load_register(self) -> dict[str, list[float]]:
        """Рекурсивно ищет и валидирует реестры обострений в директории датасета."""
        register: dict[str, list[float]] = {}
        reg_paths = [
            path
            for path in iter_tabular_files(self._root_dir, suffixes=(".csv",))
            if path.name.lower() in _TOLIFE_REGISTER_NAMES
        ]
        for reg_path in reg_paths:
            for row_idx, row in enumerate(read_string_rows(reg_path), start=2):
                sid = row.get("subject_id", "")
                raw_time = row.get("event_time_sec", "")
                if not sid or not raw_time:
                    continue
                try:
                    ev_time = float(raw_time)
                except ValueError as exc:
                    raise ValueError(
                        f"Некорректное event_time_sec={raw_time!r} в {reg_path}:{row_idx}."
                    ) from exc
                if not math.isfinite(ev_time):
                    raise ValueError(
                        f"Неконечное event_time_sec={raw_time!r} в {reg_path}:{row_idx}."
                    )
                register.setdefault(sid, []).append(ev_time)
        return register

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Читает суточные индексы ``SHRI, BRI, PRVI, MI`` и сопоставляет реестр обострений."""
        register = self._load_register()
        for path in iter_tabular_files(self._root_dir, exclude_names=_TOLIFE_REGISTER_NAMES):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=86400.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _TOLIFE_ALLOWLIST, n_rows)
            sid = path.stem

            if sid in register:
                events = [
                    ClinicalEventRecord(sid, ev_t, "exacerbation_onset", None)
                    for ev_t in sorted(register[sid])
                ]
            else:
                exac_col = find_column(cols, ("exacerbation", "exacerbation_onset"))
                events = _first_positive_event(sid, t_sec, exac_col, "exacerbation_onset")
            yield RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num), events


class PerHeartAdapter:
    """Адаптер PerHeart Pilot (Tier 3C): носимые IMU/барометр во вход, домашние приборы в события."""

    dataset_id: str = "perheart"
    tier: str = "tier3c_perheart"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной папкой файлов PerHeart."""
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Исключает домашние вес/АД/SpO2 из токенов и порождает события декомпенсации."""
        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=300.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _PERHEART_ALLOWLIST, n_rows)
            sid = path.stem
            events = _extract_perheart_events(sid, t_sec, cols)
            yield RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num), events


class MySeizureGaugeAdapter:
    """Адаптер My Seizure Gauge Wearable (Tier 3D): носимые сигналы и скрытые приступы ЭЭГ."""

    dataset_id: str = "my_seizure_gauge"
    tier: str = "tier3d_seizure"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной папкой файлов My Seizure Gauge."""
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Итерирует носимые каналы и извлекает первое событие приступа."""
        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=300.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _SEIZURE_ALLOWLIST, n_rows)
            sid = path.stem
            seizure_col = find_column(cols, ("seizure", "eeg_seizure", "seizure_onset"))
            events = _first_positive_event(sid, t_sec, seizure_col, "seizure_onset")
            yield RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num), events


class WichersCSDAdapter:
    """Адаптер Kossakowski/Wichers 239-day CSD (Tier 3D): эталон фазового перехода."""

    dataset_id: str = "wichers_csd"
    tier: str = "tier3d_wichers"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной папкой файлов Wichers CSD."""
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Читает суточные наблюдения без метки фазового перехода."""
        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=86400.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _WICHERS_ALLOWLIST, n_rows)
            sid = path.stem
            tr_col = find_column(cols, ("phase_transition", "relapse", "transition"))
            events = _first_positive_event(sid, t_sec, tr_col, "phase_transition")
            yield RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num), events


class BigIdeasGlycemicAdapter:
    """Адаптер BIG IDEAs Lab Glycemic (Tier 3E): скрывает CGM Dexcom G6 и ищет <70 / >200 мг/дл."""

    dataset_id: str = "big_ideas_glycemic"
    tier: str = "tier3e"
    is_eval_only: bool = True

    def __init__(self, root_dir: Path, dt_target_sec: float | None = None) -> None:
        """Создаёт адаптер над локальной папкой файлов Empatica E4 + Dexcom G6."""
        self._root_dir = Path(root_dir)
        self.dt_target_sec = dt_target_sec

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Передаёт только сигналы браслета, а события гипо/гипергликемии выносит в Parquet."""
        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=300.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, _BIG_IDEAS_ALLOWLIST, n_rows)
            sid = path.stem

            events: list[ClinicalEventRecord] = []
            cgm_col = find_column(cols, _BIG_IDEAS_CGM_COLS)
            if cgm_col is not None and cgm_col.shape[0] == t_sec.shape[0]:
                hypo_hits = np.flatnonzero(np.isfinite(cgm_col) & (cgm_col < 70.0))
                if hypo_hits.size > 0:
                    events.append(
                        ClinicalEventRecord(sid, float(t_sec[hypo_hits[0]]), "hypoglycemia", None)
                    )
                hyper_hits = np.flatnonzero(np.isfinite(cgm_col) & (cgm_col > 200.0))
                if hyper_hits.size > 0:
                    events.append(
                        ClinicalEventRecord(sid, float(t_sec[hyper_hits[0]]), "hyperglycemia", None)
                    )
                events.sort(key=lambda ev: ev.event_time_sec)
            yield RawSubjectStream(subject_id=sid, t_sec=t_sec, x_num=x_num), events


class WearablePretrainAdapter:
    """Универсальный Tier 0 адаптер без клинических меток (WildPPG, WESAD, PPG-DaLiA, GLOBEM и др.)."""

    tier: str = "tier0"
    is_eval_only: bool = False

    def __init__(
        self,
        root_dir: Path,
        dataset_id: str,
        *,
        dt_target_sec: float | None = None,
        channel_allowlist: tuple[str, ...] = _PRETRAIN_DEFAULT_ALLOWLIST,
    ) -> None:
        """Создаёт self-supervised адаптер с нулевым выходом клинических событий.

        Args:
            root_dir: Путь к локальной папке с CSV/Parquet записями субъектов.
            dataset_id: Идентификатор датасета (например, ``wildppg``, ``wesad``, ``globem``).
            dt_target_sec: Необязательный шаг биннинга в секундах.
            channel_allowlist: Разрешённые имена неинвазивных физиологических каналов.
        """
        if not isinstance(dataset_id, str) or not dataset_id.strip():
            raise ValueError("Параметр dataset_id не должен быть пустым.")
        self._root_dir = Path(root_dir)
        self.dataset_id = dataset_id.strip()
        self.dt_target_sec = dt_target_sec
        self._channel_allowlist = channel_allowlist

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Отдаёт только разрешённые физиологические каналы и всегда пустой список событий."""
        for path in iter_tabular_files(self._root_dir):
            n_rows, cols = read_tabular_file(path)
            if n_rows == 0:
                continue
            t_sec, cols = sort_by_time(
                extract_time_column(cols, n_rows, default_dt_sec=60.0, context=str(path)),
                cols,
            )
            x_num = extract_allowlisted_channels(cols, self._channel_allowlist, n_rows)
            yield RawSubjectStream(subject_id=path.stem, t_sec=t_sec, x_num=x_num), []


class MIMICWaveformStreamAdapter(WearablePretrainAdapter):
    """Адаптер потокового среза MIMIC-III Waveform (Tier 0, 0 клинических меток)."""

    def __init__(self, root_dir: Path, *, dt_target_sec: float | None = None) -> None:
        """Создаёт Tier 0 адаптер над локальными потоковыми записями MIMIC Waveform."""
        super().__init__(
            root_dir=root_dir,
            dataset_id="mimic_waveform",
            dt_target_sec=dt_target_sec,
            channel_allowlist=_MIMIC_DEFAULT_ALLOWLIST,
        )
