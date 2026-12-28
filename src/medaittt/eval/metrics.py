"""Метрики оценки FROC, анти-утечное цензурирование, CinC 2019 Utility и критерий Уилкоксона."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import kendalltau, wilcoxon

from medaittt.shards.schema import ClinicalEventRecord

_SECONDS_PER_DAY: float = 86400.0
_DEFAULT_ALPHA_ALARM: float = 0.01
_CENSOR_EVENT_TYPE: str = "vasopressor_censor"
_SEPSIS_EVENT_TYPE: str = "sepsis_onset"

# Официальные константы PhysioNet/CinC Challenge 2019 (в секундах).
_CINC_DT_EARLY_SEC: float = -12.0 * 3600.0
_CINC_DT_OPTIMAL_SEC: float = -6.0 * 3600.0
_CINC_DT_LATE_SEC: float = 3.0 * 3600.0
_CINC_MAX_U_TP: float = 1.0
_CINC_MIN_U_FN: float = -2.0
_CINC_U_FP: float = -0.05
_CINC_U_TN: float = 0.0


@dataclass(frozen=True)
class SubjectEvalTrace:
    """Единый формат временной траектории оценок риска одного субъекта.

    Attributes:
        subject_id: Идентификатор субъекта.
        timestamps: Временные метки в секундах, массив ``(T,)`` типа ``float64``.
        scores_tilde_s: Непрерывный счёт тревоги для кривой FROC, массив ``(T,)``.
        p_values: Конформные или калиброванные p-value для zero-label порога, массив ``(T,)``.
        csd_ftle: Ряд оценок ``lambda_hat_FTLE`` для критерия Уилкоксона, массив ``(T,)``.
        csd_autocorr: Ряд оценок автокорреляции ``A_t`` для критерия Уилкоксона, массив ``(T,)``.
        cal_end_sec: Временная граница окончания калибровки Фазы I в секундах.
    """

    subject_id: str
    timestamps: np.ndarray
    scores_tilde_s: np.ndarray
    p_values: np.ndarray
    csd_ftle: np.ndarray
    csd_autocorr: np.ndarray
    cal_end_sec: float

    def __post_init__(self) -> None:
        """Проверяет согласованность форм всех временных рядов и конечность ``cal_end_sec``."""
        if not self.subject_id:
            raise ValueError("Поле subject_id не должно быть пустым.")
        if not math.isfinite(float(self.cal_end_sec)):
            raise ValueError(f"Параметр cal_end_sec должен быть конечным, получено: {self.cal_end_sec!r}")

        ts = np.asarray(self.timestamps, dtype=np.float64)
        if ts.ndim != 1:
            raise ValueError(f"Ожидался одномерный массив timestamps, получена форма: {ts.shape}.")
        expected_shape = ts.shape
        for name in ("scores_tilde_s", "p_values", "csd_ftle", "csd_autocorr"):
            arr = np.asarray(getattr(self, name), dtype=np.float64)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"Несовпадение формы поля {name}: ожидалось {expected_shape}, получено {arr.shape}."
                )
            object.__setattr__(self, name, arr)
        object.__setattr__(self, "timestamps", ts)
        object.__setattr__(self, "cal_end_sec", float(self.cal_end_sec))


@dataclass(frozen=True)
class CohortBenchmarkMetrics:
    """Сводные метрики оценки когорты на фиксированных точках FAR и без подбора порога.

    Attributes:
        sensitivity_at_target_far: Чувствительность на уровне событий при целевых FAR.
        zero_threshold_far_per_day: Частота ложных тревог на контролях при ``p <= alpha_alarm``.
        zero_threshold_sensitivity: Чувствительность на валидных событиях при ``p <= alpha_alarm``.
        lead_time_median_sec: Медиана времени упреждения среди обнаруженных событий (с).
        lead_time_iqr_sec: Межквартильный размах времени упреждения (с).
        cold_start_excluded_ratio: Доля субъектов, исключённых из-за холодного старта.
        cinc2019_utility: Официальная нормализованная полезность CinC 2019 (или ``None``).
        wilcoxon_csd_pvalue: p-value парного критерия Уилкоксона по тренду CSD (или ``None``).
    """

    sensitivity_at_target_far: dict[float, float]
    zero_threshold_far_per_day: float
    zero_threshold_sensitivity: float
    lead_time_median_sec: float
    lead_time_iqr_sec: float
    cold_start_excluded_ratio: float
    cinc2019_utility: float | None
    wilcoxon_csd_pvalue: float | None


@dataclass(frozen=True)
class _SubjectEventSummary:
    """Сводка целевого события, ``sepsis_onset`` и границы цензурирования для субъекта."""

    event_time_sec: float | None
    censor_time_sec: float | None
    sepsis_onset_sec: float | None


@dataclass(frozen=True)
class _FilteredTrace:
    """Отцензурированный и отсортированный мониторинговый срез одного субъекта."""

    subject_id: str
    event_time_sec: float | None
    timestamps: np.ndarray
    scores: np.ndarray
    p_values: np.ndarray
    csd_ftle: np.ndarray
    csd_autocorr: np.ndarray
    exposure: float


def _group_subject_events(events: Sequence[ClinicalEventRecord]) -> dict[str, _SubjectEventSummary]:
    """Агрегирует события, ``sepsis_onset`` и минимальные метки цензурирования по субъектам."""
    grouped: dict[str, tuple[float | None, float | None, float | None]] = {}
    for ev in events:
        prev_event, prev_censor, prev_sepsis = grouped.get(ev.subject_id, (None, None, None))
        # Записи vasopressor_censor задают границу цензурирования и не являются клиническим событием.
        if ev.event_type != _CENSOR_EVENT_TYPE and math.isfinite(float(ev.event_time_sec)):
            ev_t = float(ev.event_time_sec)
            prev_event = ev_t if prev_event is None else min(prev_event, ev_t)
            if ev.event_type == _SEPSIS_EVENT_TYPE:
                prev_sepsis = ev_t if prev_sepsis is None else min(prev_sepsis, ev_t)
        if ev.censor_time_sec is not None and math.isfinite(float(ev.censor_time_sec)):
            cen_t = float(ev.censor_time_sec)
            prev_censor = cen_t if prev_censor is None else min(prev_censor, cen_t)
        grouped[ev.subject_id] = (prev_event, prev_censor, prev_sepsis)

    return {
        sid: _SubjectEventSummary(
            event_time_sec=ev_t,
            censor_time_sec=cen_t,
            sepsis_onset_sec=sep_t,
        )
        for sid, (ev_t, cen_t, sep_t) in grouped.items()
    }


def _censor_trace_arrays(
    trace: SubjectEvalTrace,
    censor_time_sec: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Сортирует траекторию, убирает неконечное время и жёстко отбрасывает ``t >= censor_time_sec``."""
    order = np.argsort(trace.timestamps, kind="mergesort")
    ts = trace.timestamps[order]
    finite_mask = np.isfinite(ts)
    if censor_time_sec is not None and math.isfinite(censor_time_sec):
        # Жёсткая отсечка до любого расчёта детекций исключает утечку реакций на вмешательство.
        keep = finite_mask & (ts < censor_time_sec)
    else:
        keep = finite_mask
    return (
        order[keep],
        ts[keep],
        trace.scores_tilde_s[order][keep],
        trace.p_values[order][keep],
        trace.csd_ftle[order][keep],
        trace.csd_autocorr[order][keep],
    )


def _is_cold_start_excluded(summary: _SubjectEventSummary | None, cal_end_sec: float) -> bool:
    """Проверяет критерий холодного старта: ``min(event_time_sec, censor_time_sec) <= cal_end_sec``."""
    if summary is None:
        return False
    cutoffs: list[float] = []
    if summary.event_time_sec is not None:
        cutoffs.append(summary.event_time_sec)
    if summary.censor_time_sec is not None:
        cutoffs.append(summary.censor_time_sec)
    return bool(cutoffs) and min(cutoffs) <= cal_end_sec


def _find_first_alarm_time(timestamps: np.ndarray, hits: np.ndarray, k_persist: int) -> float | None:
    """Возвращает момент подтверждения первой тревоги при ``k_persist`` подряд идущих ``True``."""
    run = 0
    for idx in range(hits.shape[0]):
        if bool(hits[idx]):
            run += 1
            if run >= k_persist:
                return float(timestamps[idx])
        else:
            run = 0
    return None


def _count_alarm_episodes(hits: np.ndarray, k_persist: int) -> int:
    """Считает число независимых эпизодов тревоги (переходов в подтверждённое состояние)."""
    run = 0
    episodes = 0
    in_alarm = False
    for flag in hits:
        if bool(flag):
            run += 1
            if run >= k_persist and not in_alarm:
                episodes += 1
                in_alarm = True
        else:
            run = 0
            in_alarm = False
    return episodes


def _compute_persistent_binary_preds(hits: np.ndarray, k_persist: int) -> np.ndarray:
    """Преобразует булеву маску превышений в бинарный ряд подтверждённых тревог (0/1)."""
    preds = np.zeros(hits.shape[0], dtype=np.int64)
    run = 0
    for idx in range(hits.shape[0]):
        if bool(hits[idx]):
            run += 1
            if run >= k_persist:
                preds[idx] = 1
        else:
            run = 0
    return preds


def _max_persistent_threshold(scores: np.ndarray, k_persist: int) -> float:
    """Находит максимальный порог ``theta``, при котором траектория даёт ``k_persist`` подряд."""
    clean = np.where(np.isfinite(scores), scores, -math.inf)
    if clean.shape[0] < k_persist:
        return -math.inf
    best = -math.inf
    for start in range(clean.shape[0] - k_persist + 1):
        win_min = float(np.min(clean[start : start + k_persist]))
        if win_min > best:
            best = win_min
    return best


def _safe_kendall_tau(timestamps: np.ndarray, values: np.ndarray) -> float:
    """Вычисляет коэффициент Кендалла, возвращая ``0.0`` на коротких или константных рядах."""
    if timestamps.shape[0] < 2:
        return 0.0
    finite = np.isfinite(timestamps) & np.isfinite(values)
    t_ok = timestamps[finite]
    v_ok = values[finite]
    if t_ok.shape[0] < 2 or float(np.ptp(t_ok)) == 0.0 or float(np.ptp(v_ok)) == 0.0:
        return 0.0
    stat = float(kendalltau(t_ok, v_ok).statistic)
    return stat if math.isfinite(stat) else 0.0


def _compute_wilcoxon_csd_pvalue(
    positives: Sequence[_FilteredTrace],
    controls: Sequence[_FilteredTrace],
) -> float | None:
    """Вычисляет односторонний парный критерий Уилкоксона по среднему ``tau_K(FTLE, A_t)``."""
    if not positives or not controls:
        return None
    pos_sorted = sorted(positives, key=lambda item: item.subject_id)
    neg_sorted = sorted(controls, key=lambda item: item.subject_id)
    n_pairs = min(len(pos_sorted), len(neg_sorted))
    pos_taus = np.array(
        [
            0.5 * (_safe_kendall_tau(tr.timestamps, tr.csd_ftle) + _safe_kendall_tau(tr.timestamps, tr.csd_autocorr))
            for tr in pos_sorted[:n_pairs]
        ],
        dtype=np.float64,
    )
    neg_taus = np.array(
        [
            0.5 * (_safe_kendall_tau(tr.timestamps, tr.csd_ftle) + _safe_kendall_tau(tr.timestamps, tr.csd_autocorr))
            for tr in neg_sorted[:n_pairs]
        ],
        dtype=np.float64,
    )
    diffs = pos_taus - neg_taus
    if np.allclose(diffs, 0.0):
        return 1.0
    res = wilcoxon(pos_taus, neg_taus, alternative="greater", zero_method="wilcox")
    p_val = float(res.pvalue)
    return p_val if math.isfinite(p_val) else None


def _cinc_step_utility(delta_sec: float, has_sepsis: bool, pred: int) -> float:
    """Возвращает официальную пошаговую полезность PhysioNet/CinC 2019."""
    if not has_sepsis:
        return _CINC_U_FP if pred == 1 else _CINC_U_TN

    if pred == 1:
        if delta_sec < _CINC_DT_EARLY_SEC:
            return _CINC_U_FP
        if delta_sec <= _CINC_DT_OPTIMAL_SEC:
            return _CINC_MAX_U_TP * (delta_sec - _CINC_DT_EARLY_SEC) / (_CINC_DT_OPTIMAL_SEC - _CINC_DT_EARLY_SEC)
        if delta_sec <= _CINC_DT_LATE_SEC:
            return _CINC_MAX_U_TP * (_CINC_DT_LATE_SEC - delta_sec) / (_CINC_DT_LATE_SEC - _CINC_DT_OPTIMAL_SEC)
        return 0.0

    if _CINC_DT_OPTIMAL_SEC <= delta_sec <= _CINC_DT_LATE_SEC:
        return _CINC_MIN_U_FN * (delta_sec - _CINC_DT_OPTIMAL_SEC) / (_CINC_DT_LATE_SEC - _CINC_DT_OPTIMAL_SEC)
    return 0.0


def compute_cinc2019_utility_score(
    traces: Sequence[SubjectEvalTrace],
    events: Sequence[ClinicalEventRecord],
    *,
    alpha_alarm: float = _DEFAULT_ALPHA_ALARM,
    k_persist: int = 1,
    predictions_by_subject: dict[str, np.ndarray] | None = None,
    sepsis_onset_shift_sec: float = 0.0,
) -> float:
    """Вычисляет официальный нормализованный счёт полезности PhysioNet/CinC 2019.

    Учитывает исключительно события типа ``"sepsis_onset"`` (другие типы событий
    игнорируются как негативы). Поскольку в разметке PhysioNet/CinC 2019 флаг
    ``SepsisLabel == 1`` ставится за 6 часов до клинического ``t_sepsis``, для
    шардов ``CinC2019Adapter`` передавайте ``sepsis_onset_shift_sec = 21600.0``.

    Кусочно-линейная функция награды: оптимальное окно ``[-12 ч, -6 ч]`` (пик ``+1.0``
    в ``-6 ч``), затухание до ``0.0`` в ``+3 ч``, штраф ``-0.05`` за ложную тревогу
    и ``-2.0`` за пропуск в ``+3 ч``. При ``u_optimal == u_inaction`` возвращает ``0.0``.

    Args:
        traces: Траектории субъектов.
        events: Записи клинических событий (включая возможный ``censor_time_sec``).
        alpha_alarm: Порог по ``p_values``, если ``predictions_by_subject`` не задан.
        k_persist: Требуемое число последовательных подтверждений для тревоги.
        predictions_by_subject: Необязательные бинарные векторы предсказаний (0/1).
        sepsis_onset_shift_sec: Сдвиг (в секундах), добавляемый к ``sepsis_onset_sec``
            для получения клинического ``t_sepsis`` (``21600.0`` для CinC 2019).

    Returns:
        Конечный нормализованный ``Utility Score`` (``0.0`` при вырожденном знаменателе).

    Raises:
        ValueError: Если ``k_persist < 1``, сдвиг неконечен или длина предсказаний неверна.
    """
    if isinstance(k_persist, bool) or not isinstance(k_persist, int) or k_persist < 1:
        raise ValueError(f"Параметр k_persist должен быть int >= 1, получено: {k_persist!r}")
    if not math.isfinite(float(sepsis_onset_shift_sec)):
        raise ValueError(
            f"Параметр sepsis_onset_shift_sec должен быть конечным, получено: {sepsis_onset_shift_sec!r}"
        )
    event_map = _group_subject_events(events)

    u_obs = 0.0
    u_opt = 0.0
    u_inact = 0.0

    for trace in traces:
        summary = event_map.get(trace.subject_id)
        censor_t = None if summary is None else summary.censor_time_sec
        keep_idx, ts, _scores, p_vals, _ftle, _ac = _censor_trace_arrays(trace, censor_t)
        if ts.shape[0] == 0:
            continue

        if predictions_by_subject is not None:
            raw_pred = np.asarray(predictions_by_subject[trace.subject_id], dtype=np.int64)
            if raw_pred.shape != trace.timestamps.shape:
                raise ValueError(
                    f"Длина predictions_by_subject[{trace.subject_id!r}] ({raw_pred.shape}) "
                    f"не совпадает с timestamps ({trace.timestamps.shape})."
                )
            preds = (raw_pred[keep_idx] > 0).astype(np.int64)
            eval_mask = np.ones(ts.shape[0], dtype=bool)
        else:
            mon_mask = ts > trace.cal_end_sec
            raw_hits = np.isfinite(p_vals) & (p_vals <= alpha_alarm) & mon_mask
            preds = _compute_persistent_binary_preds(raw_hits, k_persist)
            eval_mask = mon_mask

        # Используем строго sepsis_onset_sec, чтобы посторонние типы событий не искажали utility.
        raw_sepsis_t = None if summary is None else summary.sepsis_onset_sec
        has_sepsis = raw_sepsis_t is not None
        sepsis_t = float(raw_sepsis_t) + float(sepsis_onset_shift_sec) if raw_sepsis_t is not None else 0.0
        for idx in np.flatnonzero(eval_mask):
            delta = float(ts[idx]) - sepsis_t if has_sepsis else 0.0
            opt_pred = 1 if (has_sepsis and _CINC_DT_EARLY_SEC <= delta <= _CINC_DT_LATE_SEC) else 0
            u_obs += _cinc_step_utility(delta, has_sepsis, int(preds[idx]))
            u_opt += _cinc_step_utility(delta, has_sepsis, opt_pred)
            u_inact += _cinc_step_utility(delta, has_sepsis, 0)

    denom = u_opt - u_inact
    if not math.isfinite(denom) or abs(denom) <= 1e-12:
        return 0.0
    score = (u_obs - u_inact) / denom
    return float(score) if math.isfinite(score) else 0.0


def _scan_froc_sensitivities(
    positives: Sequence[_FilteredTrace],
    controls: Sequence[_FilteredTrace],
    k_persist: int,
    target_fars: Sequence[float],
) -> dict[float, float]:
    """Сканирует глобальный порог ``theta`` и находит точную ``Sensitivity @ Fixed FAR``."""
    targets = [float(val) for val in target_fars]
    total_exposure = float(sum(tr.exposure for tr in controls))
    if not positives or total_exposure <= 0.0:
        return {target: 0.0 for target in targets}

    pos_thresholds = np.array([_max_persistent_threshold(tr.scores, k_persist) for tr in positives], dtype=np.float64)
    # Включаем точные пороги обнаружения позитивов и +inf; при компактной выборке — все уникальные.
    finite_pos = pos_thresholds[np.isfinite(pos_thresholds)]
    all_scores_parts = [tr.scores[np.isfinite(tr.scores)] for tr in (*positives, *controls)]
    nonempty_parts = [part for part in all_scores_parts if part.size > 0]
    if nonempty_parts:
        all_unique = np.unique(np.concatenate(nonempty_parts))
    else:
        all_unique = np.empty(0, dtype=np.float64)

    if all_unique.size <= 2048:
        candidates = np.unique(np.concatenate([all_unique, finite_pos, np.array([math.inf], dtype=np.float64)]))
    else:
        candidates = np.unique(np.concatenate([finite_pos, np.array([math.inf], dtype=np.float64)]))

    n_pos = float(len(positives))
    best_sens = {target: 0.0 for target in targets}
    for theta in candidates:
        fp_total = sum(
            _count_alarm_episodes(np.isfinite(tr.scores) & (tr.scores >= theta), k_persist)
            for tr in controls
        )
        far = float(fp_total) / total_exposure
        sens = float(np.sum(pos_thresholds >= theta)) / n_pos
        for target in targets:
            if far <= target + 1e-12 and sens > best_sens[target]:
                best_sens[target] = sens
    return best_sens


def _build_filtered_cohorts(
    traces: Sequence[SubjectEvalTrace],
    event_map: dict[str, _SubjectEventSummary],
    per_operation_mode: bool,
) -> tuple[list[_FilteredTrace], list[_FilteredTrace], list[SubjectEvalTrace], int]:
    """Применяет анти-утечное цензурирование и отсев холодного старта ко всей когорте."""
    positives: list[_FilteredTrace] = []
    controls: list[_FilteredTrace] = []
    valid_traces: list[SubjectEvalTrace] = []
    cold_start_excluded = 0

    for trace in traces:
        summary = event_map.get(trace.subject_id)
        if _is_cold_start_excluded(summary, trace.cal_end_sec):
            cold_start_excluded += 1
            continue
        valid_traces.append(trace)

        censor_t = None if summary is None else summary.censor_time_sec
        _idx, ts, scores, p_vals, ftle, autocorr = _censor_trace_arrays(trace, censor_t)
        mon_mask = ts > trace.cal_end_sec
        event_t = None if summary is None else summary.event_time_sec

        if event_t is not None:
            # Для расчёта опережающей детекции учитываются только точки строго до события.
            pre_mask = mon_mask & (ts < event_t)
            positives.append(
                _FilteredTrace(
                    subject_id=trace.subject_id,
                    event_time_sec=event_t,
                    timestamps=ts[pre_mask],
                    scores=scores[pre_mask],
                    p_values=p_vals[pre_mask],
                    csd_ftle=ftle[pre_mask],
                    csd_autocorr=autocorr[pre_mask],
                    exposure=0.0,
                )
            )
            continue

        ts_mon = ts[mon_mask]
        if per_operation_mode:
            exposure = 1.0 if ts_mon.shape[0] > 0 else 0.0
        elif ts_mon.shape[0] > 0:
            exposure = max(float(ts_mon[-1]) - trace.cal_end_sec, 0.0) / _SECONDS_PER_DAY
        else:
            exposure = 0.0

        controls.append(
            _FilteredTrace(
                subject_id=trace.subject_id,
                event_time_sec=None,
                timestamps=ts_mon,
                scores=scores[mon_mask],
                p_values=p_vals[mon_mask],
                csd_ftle=ftle[mon_mask],
                csd_autocorr=autocorr[mon_mask],
                exposure=exposure,
            )
        )

    return positives, controls, valid_traces, cold_start_excluded


def evaluate_cohort_traces(
    traces: list[SubjectEvalTrace],
    events: list[ClinicalEventRecord],
    k_persist: int,
    target_fars_per_day: Sequence[float] = (0.05, 0.10),
    per_operation_mode: bool = False,
    *,
    alpha_alarm: float = _DEFAULT_ALPHA_ALARM,
    sepsis_onset_shift_sec: float = 0.0,
) -> CohortBenchmarkMetrics:
    """Оценивает когорту траекторий с жёстким цензурированием и контролем холодного старта.

    Args:
        traces: Список траекторий ``SubjectEvalTrace``.
        events: Клинические события и необязательные метки цензурирования.
        k_persist: Число последовательных окон для подтверждения тревоги.
        target_fars_per_day: Целевые уровни FAR (на пациенто-день или на операцию).
        per_operation_mode: Если ``True``, экспозиция контроля измеряется в операциях.
        alpha_alarm: Фиксированный zero-label порог по ``p_values`` (по умолчанию ``0.01``).
        sepsis_onset_shift_sec: Сдвиг (в с) к ``sepsis_onset_sec`` при расчёте CinC 2019 Utility.

    Returns:
        Объект ``CohortBenchmarkMetrics`` без ``ZeroDivisionError`` и ``NaN``.
    """
    if isinstance(k_persist, bool) or not isinstance(k_persist, int) or k_persist < 1:
        raise ValueError(f"Параметр k_persist должен быть int >= 1, получено: {k_persist!r}")
    if not math.isfinite(alpha_alarm) or not (0.0 < alpha_alarm <= 1.0):
        raise ValueError(f"Параметр alpha_alarm должен лежать в (0, 1], получено: {alpha_alarm!r}")

    event_map = _group_subject_events(events)
    positives, controls, valid_traces, cold_start_excluded = _build_filtered_cohorts(
        traces, event_map, per_operation_mode=per_operation_mode
    )
    cold_start_ratio = float(cold_start_excluded) / float(len(traces)) if traces else 0.0

    sens_at_far = _scan_froc_sensitivities(positives, controls, k_persist, target_fars_per_day)

    lead_times: list[float] = []
    for pos in positives:
        assert pos.event_time_sec is not None
        hits = np.isfinite(pos.p_values) & (pos.p_values <= alpha_alarm)
        alarm_t = _find_first_alarm_time(pos.timestamps, hits, k_persist)
        if alarm_t is not None and alarm_t < pos.event_time_sec:
            lead_times.append(pos.event_time_sec - alarm_t)

    zero_sens = float(len(lead_times)) / float(len(positives)) if positives else 0.0
    total_exposure = float(sum(tr.exposure for tr in controls))
    if total_exposure > 0.0:
        fp_zero = sum(
            _count_alarm_episodes(np.isfinite(tr.p_values) & (tr.p_values <= alpha_alarm), k_persist)
            for tr in controls
        )
        zero_far = float(fp_zero) / total_exposure
    else:
        zero_far = 0.0

    if lead_times:
        lt_arr = np.asarray(lead_times, dtype=np.float64)
        lt_median = float(np.median(lt_arr))
        q75, q25 = np.percentile(lt_arr, [75, 25])
        lt_iqr = float(q75 - q25)
    else:
        lt_median = 0.0
        lt_iqr = 0.0

    has_sepsis = any(item.sepsis_onset_sec is not None for item in event_map.values())
    cinc_utility = (
        compute_cinc2019_utility_score(
            valid_traces,
            events,
            alpha_alarm=alpha_alarm,
            k_persist=k_persist,
            sepsis_onset_shift_sec=sepsis_onset_shift_sec,
        )
        if has_sepsis
        else None
    )
    wilcoxon_p = _compute_wilcoxon_csd_pvalue(positives, controls)

    return CohortBenchmarkMetrics(
        sensitivity_at_target_far=sens_at_far,
        zero_threshold_far_per_day=zero_far,
        zero_threshold_sensitivity=zero_sens,
        lead_time_median_sec=lt_median,
        lead_time_iqr_sec=lt_iqr,
        cold_start_excluded_ratio=cold_start_ratio,
        cinc2019_utility=cinc_utility,
        wilcoxon_csd_pvalue=wilcoxon_p,
    )
