"""Клинические и классические бейзлайны с единым выходным форматом SubjectEvalTrace."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import lightgbm as lgb
import numpy as np

from medaittt.config import MonitorRegimePreset
from medaittt.eval.metrics import SubjectEvalTrace, _group_subject_events
from medaittt.monitor.cusum import ConformalCusumDetector
from medaittt.shards.schema import ClinicalEventRecord, NUM_CHANNELS, TokenBatch

NEWS2_CHANNEL_MAPS: dict[str, dict[str, int]] = {
    "cinc2019": {"hr": 0, "spo2": 1, "temp": 2, "sbp": 3, "resp": 6},
    "vitaldb": {"hr": 0, "spo2": 1, "resp": 2, "temp": 3},
    "stanford_covid": {"hr": 0, "spo2": 2, "temp": 3, "resp": 4},
    "tolife_copd": {"spo2": 4, "hr": 5, "resp": 6, "temp": 7},
    "auricle": {"hr": 3, "spo2": 4, "resp": 5, "temp": 6},
    "perheart": {"hr": 5, "temp": 6},
    "my_seizure_gauge": {"hr": 0, "temp": 3},
    "big_ideas_glycemic": {"hr": 0, "temp": 2},
    "mimic_waveform": {"resp": 4, "hr": 5, "spo2": 6, "temp": 7},
}

RHR_CHANNEL_INDEX: dict[str, int] = {
    "cinc2019": 0,
    "vitaldb": 0,
    "stanford_covid": 1,
    "tolife_copd": 5,
    "auricle": 3,
    "perheart": 5,
    "my_seizure_gauge": 0,
    "big_ideas_glycemic": 0,
    "mimic_waveform": 5,
    "synthetic_bifurcation": 0,
}

HR_CHANNEL_INDEX: dict[str, int] = {
    "cinc2019": 0,
    "vitaldb": 0,
    "stanford_covid": 0,
    "tolife_copd": 5,
    "auricle": 3,
    "perheart": 5,
    "my_seizure_gauge": 0,
    "big_ideas_glycemic": 0,
    "mimic_waveform": 5,
    "synthetic_bifurcation": 0,
}

# Адаптеры без витальных каналов (HR/RHR/SpO2/Temp/SBP/Resp) для NEWS2/NightSignal/Scheffer.
NO_VITAL_CHANNEL_DATASETS: frozenset[str] = frozenset({"wichers_csd"})


def resolve_channel_index(
    channel_table: Mapping[str, int],
    dataset_id: str,
    *,
    role: str,
) -> int:
    """Возвращает индекс канала ``RHR``/``HR`` по ``dataset_id`` без тихого отката."""
    if dataset_id in channel_table:
        return channel_table[dataset_id]
    # Префикс synthetic* покрывает пользовательские имена синтетических адаптеров в тестах.
    if dataset_id.startswith("synthetic"):
        return 0
    raise ValueError(f"Неизвестный индекс канала {role} для dataset_id={dataset_id!r}")

_MAD_SCALE: float = 1.4826
_MAD_FLOOR: float = 1e-6
_PROB_EPS: float = 1e-6
_LGBM_STATS_PER_CHANNEL: int = 6


def _extract_valid_numpy(tokens: TokenBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Извлекает валидные ``(t_sec, x_num, m_num)`` из ``TokenBatch`` в формате NumPy."""
    t_raw = tokens.t_sec.detach().cpu().numpy().astype(np.float64)
    x_raw = tokens.x_num.detach().cpu().numpy().astype(np.float64)
    m_raw = tokens.m_num.detach().cpu().numpy().astype(np.float64)
    valid = tokens.valid_mask.detach().cpu().numpy().astype(bool)
    if t_raw.ndim == 2 and t_raw.shape[0] == 1:
        t_raw, x_raw, m_raw, valid = t_raw[0], x_raw[0], m_raw[0], valid[0]
    t_ok = t_raw[valid]
    x_ok = x_raw[valid]
    m_ok = (m_raw[valid] > 0.5) & np.isfinite(x_ok)
    order = np.argsort(t_ok, kind="mergesort")
    return t_ok[order], x_ok[order], m_ok[order]


def _empty_trace(subject_id: str) -> SubjectEvalTrace:
    """Возвращает пустую траекторию при отсутствии валидных токенов."""
    empty = np.empty(0, dtype=np.float64)
    return SubjectEvalTrace(
        subject_id=subject_id,
        timestamps=empty,
        scores_tilde_s=empty,
        p_values=empty,
        csd_ftle=empty,
        csd_autocorr=empty,
        cal_end_sec=0.0,
    )


def _cal_end_time(timestamps: np.ndarray, preset: MonitorRegimePreset) -> float:
    """Вычисляет границу окончания калибровки Фазы I по пресету режима."""
    return float(timestamps[0]) + preset.skip_initial_sec + preset.t_cal_sec


def _score_news2_resp(val: float) -> int:
    """Балл NEWS2 по частоте дыхания (вдохов/мин)."""
    if val <= 8.0 or val >= 25.0:
        return 3
    if val >= 21.0:
        return 2
    if val <= 11.0:
        return 1
    return 0


def _score_news2_spo2(val: float) -> int:
    """Балл NEWS2 (шкала 1) по сатурации SpO2 (%)."""
    if val <= 91.0:
        return 3
    if val <= 93.0:
        return 2
    if val <= 95.0:
        return 1
    return 0


def _score_news2_sbp(val: float) -> int:
    """Балл NEWS2 по систолическому АД (мм рт. ст.)."""
    if val <= 90.0 or val >= 220.0:
        return 3
    if val <= 100.0:
        return 2
    if val <= 110.0:
        return 1
    return 0


def _score_news2_hr(val: float) -> int:
    """Балл NEWS2 по частоте сердечных сокращений (уд/мин)."""
    if val <= 40.0 or val >= 131.0:
        return 3
    if val >= 111.0:
        return 2
    if val <= 50.0 or val >= 91.0:
        return 1
    return 0


def _score_news2_temp(val: float) -> int:
    """Балл NEWS2 по температуре тела (град. C)."""
    if val <= 35.0:
        return 3
    if val >= 39.1:
        return 2
    if val <= 36.0 or val >= 38.1:
        return 1
    return 0


def _news2_to_pvalue(score: float) -> float:
    """Переводит суммарный балл NEWS2 в калиброванный псевдо-p-value (порог >= 5)."""
    if score >= 7.0:
        return 0.002
    if score >= 5.0:
        return 0.005
    if score >= 4.0:
        return 0.05
    if score >= 3.0:
        return 0.15
    if score >= 2.0:
        return 0.40
    return 1.0


class News2Baseline:
    """Клинический бейзлайн NEWS2 по наблюдаемым неинвазивным витальным признакам."""

    def __init__(
        self,
        channel_map: Mapping[str, int] | None = None,
        *,
        dataset_id: str = "cinc2019",
    ) -> None:
        """Создаёт калькулятор NEWS2 с явным или табличным маппингом каналов ``x_num``."""
        if channel_map is None:
            if dataset_id not in NEWS2_CHANNEL_MAPS:
                raise ValueError(f"Неизвестная карта каналов NEWS2 для dataset_id={dataset_id!r}")
            source: Mapping[str, int] = NEWS2_CHANNEL_MAPS[dataset_id]
        else:
            source = channel_map
        self._channel_map = dict(source)
        self._scorers = {
            "resp": _score_news2_resp,
            "spo2": _score_news2_spo2,
            "sbp": _score_news2_sbp,
            "hr": _score_news2_hr,
            "temp": _score_news2_temp,
        }

    def predict_subject(
        self,
        tokens: TokenBatch,
        subject_id: str,
        preset: MonitorRegimePreset,
    ) -> SubjectEvalTrace:
        """Вычисляет траекторию баллов NEWS2 одного субъекта."""
        ts, x_num, m_num = _extract_valid_numpy(tokens)
        if ts.shape[0] == 0:
            return _empty_trace(subject_id)

        length = ts.shape[0]
        scores = np.zeros(length, dtype=np.float64)
        for name, scorer in self._scorers.items():
            col_idx = self._channel_map.get(name)
            if col_idx is None or not (0 <= col_idx < x_num.shape[1]):
                continue
            for idx in range(length):
                if m_num[idx, col_idx]:
                    scores[idx] += float(scorer(float(x_num[idx, col_idx])))

        p_vals = np.array([_news2_to_pvalue(float(val)) for val in scores], dtype=np.float64)
        zeros = np.zeros(length, dtype=np.float64)
        return SubjectEvalTrace(
            subject_id=subject_id,
            timestamps=ts,
            scores_tilde_s=scores,
            p_values=p_vals,
            csd_ftle=zeros,
            csd_autocorr=zeros.copy(),
            cal_end_sec=_cal_end_time(ts, preset),
        )


class NightSignalBaseline:
    """Бейзлайн NightSignal (Alavi et al., 2022): сдвиг RHR над каузальной медианой."""

    def __init__(
        self,
        rhr_channel_idx: int = 0,
        *,
        yellow_threshold_bpm: float = 3.0,
        red_threshold_bpm: float = 4.0,
    ) -> None:
        """Инициализирует пороги отклонения покоящегося пульса (в уд/мин)."""
        self.rhr_channel_idx = int(rhr_channel_idx)
        self.yellow_threshold_bpm = float(yellow_threshold_bpm)
        self.red_threshold_bpm = float(red_threshold_bpm)

    def predict_subject(
        self,
        tokens: TokenBatch,
        subject_id: str,
        preset: MonitorRegimePreset,
    ) -> SubjectEvalTrace:
        """Оценивает отклонение текущего RHR от скользящей медианы прошлых наблюдений."""
        ts, x_num, m_num = _extract_valid_numpy(tokens)
        if ts.shape[0] == 0:
            return _empty_trace(subject_id)

        length = ts.shape[0]
        scores = np.zeros(length, dtype=np.float64)
        p_vals = np.ones(length, dtype=np.float64)
        history: list[float] = []
        col = self.rhr_channel_idx
        cal_end = _cal_end_time(ts, preset)

        for idx in range(length):
            if not (0 <= col < x_num.shape[1]) or not m_num[idx, col]:
                continue
            now_val = float(x_num[idx, col])
            # Базовая медиана строится строго по предшествующим точкам без утечки будущего.
            baseline = float(np.median(history)) if history else now_val
            delta = now_val - baseline
            scores[idx] = delta
            if delta >= self.red_threshold_bpm:
                p_vals[idx] = 0.005
            elif delta >= self.yellow_threshold_bpm:
                p_vals[idx] = 0.05
            else:
                p_vals[idx] = float(min(1.0, math.exp(-max(0.0, delta))))
            history.append(now_val)

        zeros = np.zeros(length, dtype=np.float64)
        return SubjectEvalTrace(
            subject_id=subject_id,
            timestamps=ts,
            scores_tilde_s=scores,
            p_values=p_vals,
            csd_ftle=zeros,
            csd_autocorr=zeros.copy(),
            cal_end_sec=cal_end,
        )


def _window_ar1_and_var(values: np.ndarray) -> tuple[float, float]:
    """Считает одномерный коэффициент AR(1) и лог-дисперсию на валидном окне."""
    if values.shape[0] < 3:
        return 0.0, math.log(1e-12)
    centered = values - float(np.mean(values))
    var = float(np.var(centered, ddof=1))
    denom = float(np.dot(centered[:-1], centered[:-1]))
    if var <= 1e-12 or denom <= 1e-12:
        return 0.0, math.log(max(var, 1e-12))
    rho = float(np.dot(centered[:-1], centered[1:]) / denom)
    rho_clipped = float(np.clip(rho, -0.999, 0.999))
    return rho_clipped, math.log(max(var, 1e-12))


class SchefferClassicalCSDBaseline:
    """Классический одномерный CSD (Scheffer): скользящие AR(1) и дисперсия на ЧСС."""

    def __init__(
        self,
        hr_channel_idx: int = 0,
        *,
        cusum_k_slack: float = 0.5,
        cusum_alpha_alarm: float = 0.01,
    ) -> None:
        """Создаёт детектор одномерного AR(1)+Var CSD с ``ConformalCusumDetector``."""
        self.hr_channel_idx = int(hr_channel_idx)
        self.cusum_k_slack = float(cusum_k_slack)
        self.cusum_alpha_alarm = float(cusum_alpha_alarm)

    def predict_subject(
        self,
        tokens: TokenBatch,
        subject_id: str,
        preset: MonitorRegimePreset,
    ) -> SubjectEvalTrace:
        """Рассчитывает AR(1), лог-дисперсию и конформный CUSUM-счёт по каналу ЧСС."""
        ts, x_num, m_num = _extract_valid_numpy(tokens)
        if ts.shape[0] == 0:
            return _empty_trace(subject_id)

        length = ts.shape[0]
        cal_end = _cal_end_time(ts, preset)
        win_pts = max(3, int(round(preset.window_sec / preset.dt_nominal_sec)))
        rho_arr = np.zeros(length, dtype=np.float64)
        logvar_arr = np.full(length, math.log(1e-12), dtype=np.float64)
        col = self.hr_channel_idx

        for idx in range(length):
            start = max(0, idx - win_pts + 1)
            if 0 <= col < x_num.shape[1]:
                win_mask = m_num[start : idx + 1, col]
                win_vals = x_num[start : idx + 1, col][win_mask]
                rho_arr[idx], logvar_arr[idx] = _window_ar1_and_var(win_vals)

        cal_mask = ts <= cal_end
        if not np.any(cal_mask):
            cal_mask = np.arange(length) < min(3, length)

        med_rho = float(np.median(rho_arr[cal_mask]))
        mad_rho = max(_MAD_SCALE * float(np.median(np.abs(rho_arr[cal_mask] - med_rho))), _MAD_FLOOR)
        med_lv = float(np.median(logvar_arr[cal_mask]))
        mad_lv = max(_MAD_SCALE * float(np.median(np.abs(logvar_arr[cal_mask] - med_lv))), _MAD_FLOOR)

        csd_raw = 0.5 * (
            np.maximum(0.0, (rho_arr - med_rho) / mad_rho)
            + np.maximum(0.0, (logvar_arr - med_lv) / mad_lv)
        )
        detector = ConformalCusumDetector(
            k_slack=self.cusum_k_slack,
            alpha_alarm=self.cusum_alpha_alarm,
            k_persist=preset.k_persist,
        )
        cal_scores = csd_raw[cal_mask].tolist()
        detector.fit_calibration(cal_scores if cal_scores else [0.0])

        scores = np.zeros(length, dtype=np.float64)
        p_vals = np.ones(length, dtype=np.float64)
        for idx in range(length):
            if ts[idx] <= cal_end:
                continue
            _s_t, tilde_s, p_sm, _alarm = detector.update(float(csd_raw[idx]))
            scores[idx] = tilde_s
            p_vals[idx] = p_sm

        return SubjectEvalTrace(
            subject_id=subject_id,
            timestamps=ts,
            scores_tilde_s=scores,
            p_values=p_vals,
            csd_ftle=np.zeros(length, dtype=np.float64),
            csd_autocorr=rho_arr,
            cal_end_sec=cal_end,
        )


def _build_causal_rolling_features(
    x_num: np.ndarray,
    m_num: np.ndarray,
    win_pts: int,
) -> np.ndarray:
    """Строит 48 каузальных скользящих статистик (``mean, std, min, max, delta, obs_frac``)."""
    length, n_ch = x_num.shape
    eff_ch = min(n_ch, NUM_CHANNELS)
    feats = np.zeros((length, NUM_CHANNELS * _LGBM_STATS_PER_CHANNEL), dtype=np.float32)

    for idx in range(length):
        start = max(0, idx - win_pts + 1)
        win_x = x_num[start : idx + 1]
        win_m = m_num[start : idx + 1]
        for ch in range(eff_ch):
            obs_mask = win_m[:, ch]
            obs_frac = float(np.mean(obs_mask))
            base = ch * _LGBM_STATS_PER_CHANNEL
            feats[idx, base + 5] = obs_frac
            if np.any(obs_mask):
                vals = win_x[obs_mask, ch]
                feats[idx, base] = float(np.mean(vals))
                feats[idx, base + 1] = float(np.std(vals))
                feats[idx, base + 2] = float(np.min(vals))
                feats[idx, base + 3] = float(np.max(vals))
                feats[idx, base + 4] = float(vals[-1] - vals[0])
    return feats


class SupervisedOutOfDomainBaseline:
    """Supervised LightGBM-бейзлайн: обучается на клинике A и выдаёт риск на клинике B."""

    def __init__(
        self,
        *,
        horizon_sec: float = 12.0 * 3600.0,
        late_sec: float = 3.0 * 3600.0,
        n_estimators: int = 40,
        num_leaves: int = 15,
        learning_rate: float = 0.05,
        seed: int = 42,
    ) -> None:
        """Задаёт параметры окна разметки и гиперпараметры ``LightGBM``."""
        self.horizon_sec = float(horizon_sec)
        self.late_sec = float(late_sec)
        self.n_estimators = int(n_estimators)
        self.num_leaves = int(num_leaves)
        self.learning_rate = float(learning_rate)
        self.seed = int(seed)
        self._model: lgb.LGBMClassifier | None = None
        self._constant_prob: float | None = 0.0

    def fit(
        self,
        train_batches: Mapping[str, TokenBatch],
        train_events: Sequence[ClinicalEventRecord],
        preset: MonitorRegimePreset,
    ) -> None:
        """Обучает LightGBM на выборке клиники A с жёстким цензурированием ``t >= censor_time``."""
        event_map = _group_subject_events(train_events)
        win_pts = max(3, int(round(preset.window_sec / preset.dt_nominal_sec)))
        x_parts: list[np.ndarray] = []
        y_parts: list[np.ndarray] = []

        for sid, tokens in train_batches.items():
            ts, x_num, m_num = _extract_valid_numpy(tokens)
            if ts.shape[0] == 0:
                continue
            summary = event_map.get(sid)
            if summary is not None and summary.censor_time_sec is not None:
                keep = ts < summary.censor_time_sec
                ts, x_num, m_num = ts[keep], x_num[keep], m_num[keep]
            if ts.shape[0] == 0:
                continue
            feats = _build_causal_rolling_features(x_num, m_num, win_pts)
            labels = np.zeros(ts.shape[0], dtype=np.int64)
            if summary is not None and summary.event_time_sec is not None:
                ev_t = summary.event_time_sec
                labels[(ts >= ev_t - self.horizon_sec) & (ts <= ev_t + self.late_sec)] = 1
            x_parts.append(feats)
            y_parts.append(labels)

        if not x_parts:
            self._model = None
            self._constant_prob = 0.0
            return

        x_train = np.concatenate(x_parts, axis=0)
        y_train = np.concatenate(y_parts, axis=0)
        uniq = np.unique(y_train)
        if uniq.size < 2 or x_train.shape[0] < 2:
            self._model = None
            self._constant_prob = float(uniq[0]) if uniq.size == 1 else 0.0
            return

        clf = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            num_leaves=self.num_leaves,
            learning_rate=self.learning_rate,
            random_state=self.seed,
            n_jobs=1,
            min_child_samples=1,
            verbose=-1,
        )
        clf.fit(x_train, y_train)
        self._model = clf
        self._constant_prob = None

    def predict_subject(
        self,
        tokens: TokenBatch,
        subject_id: str,
        preset: MonitorRegimePreset,
    ) -> SubjectEvalTrace:
        """Выдаёт вероятности риска клиники B в едином формате ``SubjectEvalTrace``."""
        ts, x_num, m_num = _extract_valid_numpy(tokens)
        if ts.shape[0] == 0:
            return _empty_trace(subject_id)

        length = ts.shape[0]
        if self._model is None:
            prob_val = 0.0 if self._constant_prob is None else float(self._constant_prob)
            probs = np.full(length, prob_val, dtype=np.float64)
        else:
            win_pts = max(3, int(round(preset.window_sec / preset.dt_nominal_sec)))
            feats = _build_causal_rolling_features(x_num, m_num, win_pts)
            probs = np.asarray(self._model.predict_proba(feats)[:, 1], dtype=np.float64)

        probs_clipped = np.clip(np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0), _PROB_EPS, 1.0 - _PROB_EPS)
        # Логит сохраняет разрешение FROC в хвосте вероятностей около 0.99.
        logits = np.log(probs_clipped / (1.0 - probs_clipped))
        p_vals = np.clip(1.0 - probs, 0.0, 1.0)
        zeros = np.zeros(length, dtype=np.float64)
        return SubjectEvalTrace(
            subject_id=subject_id,
            timestamps=ts,
            scores_tilde_s=logits,
            p_values=p_vals,
            csd_ftle=zeros,
            csd_autocorr=zeros.copy(),
            cal_end_sec=_cal_end_time(ts, preset),
        )
