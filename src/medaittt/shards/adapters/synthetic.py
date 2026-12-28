"""Синтетический генератор многомерного процесса Орнштейна–Уленбека с бифуркацией CSD."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from medaittt.shards.adapters.base import RawSubjectStream, compute_circadian_fourier
from medaittt.shards.schema import NUM_CHANNELS, ClinicalEventRecord


class SyntheticBifurcationAdapter:
    """Генерирует траектории ОУ с циркадной волной, импульсами нагрузки и бифуркацией.

    У первой половины субъектов (``idx < n_subjects // 2``) после калибровочной фазы
    параметр релаксации линейно убывает к ``mu_critical -> 0+``, вызывая классическое
    критическое замедление (рост автокорреляции лага 1 и дисперсии). Вторая половина
    остаётся стационарной и служит негативным контролем.
    """

    def __init__(
        self,
        *,
        n_subjects: int = 20,
        n_tokens: int = 400,
        cal_tokens: int = 120,
        dt_sec: float = 60.0,
        mu_stable: float = 0.8,
        mu_critical: float = 0.02,
        sigma_noise: float = 0.25,
        circadian_amp: float = 0.1,
        impulse_amp: float = 0.35,
        impulse_prob: float = 0.02,
        seed: int = 0,
        dataset_id: str = "synthetic_bifurcation",
        tier: str = "tier0_synthetic",
        is_eval_only: bool = True,
    ) -> None:
        """Инициализирует параметры синтетического ансамбля траекторий.

        Args:
            n_subjects: Общее число генерируемых субъектов (минимум 2).
            n_tokens: Длина траектории каждого субъекта в макро-токенах.
            cal_tokens: Длина стационарной калибровочной фазы до начала сдвига.
            dt_sec: Номинальный шаг времени между макро-токенами в секундах.
            mu_stable: Стационарный коэффициент релаксации на нормированный шаг.
            mu_critical: Конечный коэффициент релаксации перед бифуркацией (> 0).
            sigma_noise: Амплитуда независимых гауссовских инноваций на шаг.
            circadian_amp: Амплитуда аддитивной циркадной волны.
            impulse_amp: Амплитуда редких экзогенных импульсов нагрузки.
            impulse_prob: Вероятность экзогенного импульса на одном шаге.
            seed: Начальное зерно ГСЧ для строгой воспроизводимости.
            dataset_id: Идентификатор датасета в манифесте шарда.
            tier: Метка уровня валидации.
            is_eval_only: Признак использования только для оценки.

        Raises:
            ValueError: Если параметры размерностей или релаксации некорректны.
        """
        if n_subjects < 2:
            raise ValueError(f"Параметр n_subjects должен быть >= 2, получено: {n_subjects}.")
        if cal_tokens < 2 or n_tokens <= cal_tokens + 2:
            raise ValueError(
                f"Ожидались cal_tokens >= 2 и n_tokens > cal_tokens + 2, получено {cal_tokens}, {n_tokens}."
            )
        if not np.isfinite(dt_sec) or dt_sec <= 0.0:
            raise ValueError(f"Параметр dt_sec должен быть положительным, получено: {dt_sec}.")
        if not (0.0 < mu_critical < mu_stable):
            raise ValueError(
                f"Требуется 0 < mu_critical < mu_stable, получено {mu_critical}, {mu_stable}."
            )

        self.dataset_id = dataset_id
        self.tier = tier
        self.is_eval_only = is_eval_only
        self._n_subjects = n_subjects
        self._n_tokens = n_tokens
        self._cal_tokens = cal_tokens
        self._dt_sec = float(dt_sec)
        self._mu_stable = float(mu_stable)
        self._mu_critical = float(mu_critical)
        self._sigma_noise = float(sigma_noise)
        self._circadian_amp = float(circadian_amp)
        self._impulse_amp = float(impulse_amp)
        self._impulse_prob = float(impulse_prob)
        self._seed = int(seed)

    def iter_subjects(self) -> Iterator[tuple[RawSubjectStream, list[ClinicalEventRecord]]]:
        """Генерирует поток субъектов и список бифуркационных событий."""
        n_decompensating = self._n_subjects // 2
        t_sec = np.arange(self._n_tokens, dtype=np.float64) * self._dt_sec
        circadian = compute_circadian_fourier(t_sec).astype(np.float64)
        mu_schedule_deconv = np.full(self._n_tokens, self._mu_stable, dtype=np.float64)
        mu_schedule_deconv[self._cal_tokens :] = np.linspace(
            self._mu_stable,
            self._mu_critical,
            self._n_tokens - self._cal_tokens,
            dtype=np.float64,
        )
        mu_schedule_stable = np.full(self._n_tokens, self._mu_stable, dtype=np.float64)

        for idx in range(self._n_subjects):
            rng = np.random.default_rng(self._seed + idx * 1009)
            is_deconv = idx < n_decompensating
            mu_sched = mu_schedule_deconv if is_deconv else mu_schedule_stable
            phi = np.exp(-mu_sched)

            # Персональное смешивание циркадных гармоник и экзогенного канала нагрузки.
            circ_weights = rng.normal(0.0, self._circadian_amp / np.sqrt(8.0), size=(8, NUM_CHANNELS))
            circ_wave = circadian @ circ_weights

            impulses = (rng.random(self._n_tokens) < self._impulse_prob).astype(np.float64)
            impulses *= rng.uniform(0.5, 1.0, size=self._n_tokens)
            impulse_weights = rng.normal(0.0, self._impulse_amp, size=NUM_CHANNELS)

            noise = rng.normal(0.0, self._sigma_noise, size=(self._n_tokens, NUM_CHANNELS))
            state = np.zeros((self._n_tokens, NUM_CHANNELS), dtype=np.float64)
            state[0] = noise[0] + impulses[0] * impulse_weights
            # Точный шаг дискретного ОУ сохраняет устойчивость и даёт рост AR(1) при mu -> 0+.
            for step in range(1, self._n_tokens):
                state[step] = (
                    phi[step] * state[step - 1]
                    + noise[step]
                    + impulses[step] * impulse_weights
                )

            x_num = (state + circ_wave).astype(np.float32)
            u_extra = np.full((self._n_tokens, 4), np.nan, dtype=np.float32)
            u_extra[:, 0] = impulses.astype(np.float32)
            sqi = np.ones(self._n_tokens, dtype=np.float32)

            sid = f"synth_{idx:04d}"
            stream = RawSubjectStream(
                subject_id=sid,
                t_sec=t_sec.copy(),
                x_num=x_num,
                sqi=sqi,
                u_exo=u_extra,
            )
            events: list[ClinicalEventRecord] = []
            if is_deconv:
                events.append(
                    ClinicalEventRecord(
                        subject_id=sid,
                        event_time_sec=float(t_sec[-1]),
                        event_type="bifurcation_onset",
                        censor_time_sec=None,
                    )
                )
            yield stream, events
