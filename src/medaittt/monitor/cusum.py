"""Конформный CUSUM-детектор со сглаженным хвостом для малых калибровочных выборок."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

_MAD_SCALE: float = 1.4826
_MAD_FLOOR: float = 1e-6
_SMALL_M_THRESHOLD: int = 100
_SMALL_M_SCALE_FLOOR: float = 0.5
_EXP_MIN_ARG: float = -745.0


def _sanitize_scalar_score(value: float) -> float:
    """Приводит скалярный балл CSD к конечному неотрицательному ``float``."""
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    return val if val >= 0.0 else 0.0


class ConformalCusumDetector:
    """Последовательный детектор смены режима с конформной калибровкой p-value.

    Накопленная статистика ``S_t = max(0, S_{t-1} + CSD_t - k_slack)`` нормируется
    относительно медианы и MAD калибровочной траектории ``{S_i^{cal}}_{i=1}^M`` с полом
    знаменателя ``1e-6``. При ``M >= 100`` используется точный ранговый конформный
    ``p_t = (1 + #{S_cal >= S_t}) / (M + 1)``, а при ``M < 100`` — сглаженный
    экспоненциальный хвост превышений над медианой, снимающий потолок ``1 / (M + 1)``.
    """

    def __init__(
        self,
        k_slack: float = 0.5,
        alpha_alarm: float = 0.01,
        k_persist: int = 3,
    ) -> None:
        """Инициализирует гиперпараметры CUSUM-детектора и порог подтверждения.

        Args:
            k_slack: Параметр сноса ``k_slack >= 0`` в рекурсии Пейджа–CUSUM.
            alpha_alarm: Уровень значимости тревоги ``0 < alpha_alarm <= 1``.
            k_persist: Число последовательных окон с ``p_smooth <= alpha_alarm``.

        Raises:
            ValueError: Если хотя бы один гиперпараметр выходит за допустимые границы.
        """
        if (
            isinstance(k_slack, bool)
            or not isinstance(k_slack, (int, float))
            or not math.isfinite(k_slack)
            or k_slack < 0.0
        ):
            raise ValueError(f"Параметр k_slack должен быть конечным и >= 0, получено: {k_slack!r}")
        if (
            isinstance(alpha_alarm, bool)
            or not isinstance(alpha_alarm, (int, float))
            or not math.isfinite(alpha_alarm)
            or not (0.0 < float(alpha_alarm) <= 1.0)
        ):
            raise ValueError(
                f"Параметр alpha_alarm должен лежать в (0, 1], получено: {alpha_alarm!r}"
            )
        if isinstance(k_persist, bool) or not isinstance(k_persist, int) or k_persist < 1:
            raise ValueError(f"Параметр k_persist должен быть int >= 1, получено: {k_persist!r}")

        self.k_slack = float(k_slack)
        self.alpha_alarm = float(alpha_alarm)
        self.k_persist = k_persist

        self._cal_sorted: np.ndarray | None = None
        self._cal_count: int = 0
        self._cal_median: float = 0.0
        self._cal_denom: float = _MAD_FLOOR
        self._tail_scale: float = _SMALL_M_SCALE_FLOOR
        self._s_curr: float = 0.0
        self._persist_count: int = 0

    @property
    def is_calibrated(self) -> bool:
        """Возвращает ``True``, если калибровочная траектория уже загружена."""
        return self._cal_sorted is not None

    def reset(self) -> None:
        """Сбрасывает текущую статистику CUSUM и счётчик персистентности."""
        self._s_curr = 0.0
        self._persist_count = 0

    def fit_calibration(self, cal_csd_scores: Sequence[float]) -> None:
        """Строит калибровочную траекторию ``S_cal`` и параметры хвоста p-value.

        Args:
            cal_csd_scores: Непустая последовательность калибровочных значений ``CSD_i``.

        Raises:
            ValueError: Если последовательность ``cal_csd_scores`` пуста.
        """
        n_scores = len(cal_csd_scores)
        if n_scores == 0:
            raise ValueError("Последовательность cal_csd_scores не должна быть пустой.")

        cal_traj = np.empty(n_scores, dtype=np.float64)
        s_val = 0.0
        for idx, raw_score in enumerate(cal_csd_scores):
            c_val = _sanitize_scalar_score(raw_score)
            s_val = max(0.0, s_val + c_val - self.k_slack)
            cal_traj[idx] = s_val

        median = float(np.median(cal_traj))
        mad = float(np.median(np.abs(cal_traj - median)))
        denom = max(_MAD_SCALE * mad, _MAD_FLOOR)

        # Защитный минимум 0.5 предотвращает ложные тревоги при вырожденной калибровке (MAD == 0).
        excess = cal_traj[cal_traj > median] - median
        mean_excess = float(np.mean(excess)) if excess.size > 0 else 0.0
        tail_scale = max(mean_excess, _MAD_SCALE * mad, _SMALL_M_SCALE_FLOOR)

        self._cal_sorted = np.sort(cal_traj)
        self._cal_count = n_scores
        self._cal_median = median
        self._cal_denom = denom
        self._tail_scale = tail_scale
        self.reset()

    def _compute_p_smooth(self, s_t: float) -> float:
        """Оценивает сглаженный или точный ранговый конформный p-value для ``s_t``."""
        assert self._cal_sorted is not None
        if self._cal_count >= _SMALL_M_THRESHOLD:
            idx_ge = int(np.searchsorted(self._cal_sorted, s_t, side="left"))
            count_ge = self._cal_count - idx_ge
            return float((1 + count_ge) / (self._cal_count + 1))

        if s_t <= self._cal_median:
            return 1.0
        exponent = -(s_t - self._cal_median) / self._tail_scale
        # Отсечение показателя предотвращает NumericalUnderflow/OverflowError при гигантских выбросах.
        if exponent <= _EXP_MIN_ARG:
            return 0.0
        return float(min(1.0, max(0.0, math.exp(exponent))))

    def update(self, csd_t: float) -> tuple[float, float, float, bool]:
        """Обновляет статистику CUSUM по новому индексу ``CSD_t`` и проверяет тревогу.

        Args:
            csd_t: Значение композитного индекса критического замедления на текущем окне.

        Returns:
            Кортеж ``(s_t, tilde_s_t, p_smooth_t, alarm_triggered)``.

        Raises:
            RuntimeError: Если метод вызван до ``fit_calibration``.
        """
        if self._cal_sorted is None:
            raise RuntimeError("ConformalCusumDetector не откалиброван: сначала вызовите fit_calibration().")

        c_val = _sanitize_scalar_score(csd_t)
        s_t = max(0.0, self._s_curr + c_val - self.k_slack)
        if not math.isfinite(s_t):
            s_t = self._s_curr
        self._s_curr = s_t

        tilde_s_t = (s_t - self._cal_median) / self._cal_denom
        if not math.isfinite(tilde_s_t):
            tilde_s_t = 0.0

        p_smooth_t = self._compute_p_smooth(s_t)
        if p_smooth_t <= self.alpha_alarm:
            self._persist_count += 1
        else:
            self._persist_count = 0
        alarm_triggered = self._persist_count >= self.k_persist
        return float(s_t), float(tilde_s_t), float(p_smooth_t), bool(alarm_triggered)
