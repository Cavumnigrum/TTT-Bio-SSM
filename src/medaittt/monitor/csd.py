"""Замкнутый 1-шаговый FD-FTLE и 5 индикаторов детектора CSD."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import kendalltau
import torch
from torch import Tensor

from medaittt.model.backbone import MedAITTTModel
from medaittt.model.ettt import LoRAFastState
from medaittt.monitor.engram import _validate_state_pair

_NORM_EPS: float = 1e-12
_LOG_NORM_FLOOR: float = math.log(_NORM_EPS)
_VAR_FLOOR: float = 1e-12
_LEDOIT_WOLF_SHRINK: float = 1e-3
_SMALL_WINDOW_THRESHOLD: int = 16
_RHO_CLIP_MAX: float = 0.995
_EXP_MIN_ARG: float = -700.0
_KAPPA_MIN: float = 1e-7
_KAPPA_MAX: float = 10.0
_ALPHA_MIN: float = 1e-6
_ALPHA_MAX: float = 1e6
_LOGVAR_MIN: float = -8.0
_LOGVAR_MAX: float = 6.0
_LOG_2PI: float = math.log(2.0 * math.pi)
_MAD_SCALE: float = 1.4826
_MAD_FLOOR: float = 1e-6
_DT_MAX_SEC: float = 1e8


@dataclass(frozen=True)
class CSDWindowMetrics:
    """Пять ортогональных индикаторов критического замедления на одном окне.

    Attributes:
        ftle: Оценка конечно-временного показателя Ляпунова ``lambda_hat_FTLE``.
        log_tau_ssm: Логарифм среднего времени релаксации медленных мод Bio-SSM.
        variance_v: Лог-дисперсия ведущей компоненты остатков ``ln(lambda_max)``.
        autocorr_a: Преобразование ``arctanh(clip(exp(-kappa * dt_0), 0, 0.995))``.
        surprise_e: Гетероскедастический сюрприз (NLL или средний квадрат остатка).
    """

    ftle: float
    log_tau_ssm: float
    variance_v: float
    autocorr_a: float
    surprise_e: float

    def as_array(self) -> np.ndarray:
        """Возвращает 5 индикаторов в фиксированном порядке как массив ``float64``."""
        return np.array(
            [self.ftle, self.log_tau_ssm, self.variance_v, self.autocorr_a, self.surprise_e],
            dtype=np.float64,
        )


def _to_clean_float64(data: np.ndarray | Tensor) -> np.ndarray:
    """Переводит ``Tensor`` или ``ndarray`` в конечный массив NumPy ``float64``."""
    arr = data.detach().cpu().numpy() if isinstance(data, Tensor) else np.asarray(data)
    return np.nan_to_num(arr.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)


def _safe_float(value: float, fallback: float = 0.0) -> float:
    """Возвращает ``float(value)``, заменяя неконечные значения на ``fallback``."""
    val = float(value)
    return val if math.isfinite(val) else fallback


class OneStepFDFTLE:
    """Онлайн-оценка ``lambda_hat_FTLE`` через 1-шаговый замкнутый оператор ``Phi_ref``.

    Поддерживает единичное направление ``v_{k-1}`` строго в FP32, ре-инициализирует
    его при вырождении ``||v_tilde_k||_2 < 1e-12`` и накапливает пару
    ``(ln sigma_hat_k, dt_k)`` для скользящего отношения ``sum(ln sigma_k) / sum(dt_k)``.
    """

    def __init__(
        self,
        eps: float = 1e-3,
        *,
        seed: int = 0,
        max_history: int | None = None,
    ) -> None:
        """Создаёт трекер конечных разностей для ``Phi_ref``.

        Args:
            eps: Шаг конечной разности ``> 0`` (по умолчанию ``1e-3``).
            seed: Начальное зерно детерминированной (ре-)инициализации вектора ``v``.
            max_history: Максимальная длина внутренней истории ``(ln sigma_k, dt_k)``.
                ``None`` сохраняет всю историю (совместимость), ``> 0`` включает кольцевой
                буфер ``deque(maxlen=max_history)``, ``0`` полностью отключает накопление
                (для внешнего кольцевого буфера со строгим ``O(1)`` RAM).
        """
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"Параметр eps должен быть конечным числом > 0, получено: {eps!r}")
        if max_history is not None and (
            isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 0
        ):
            raise ValueError(
                f"Параметр max_history должен быть None или int >= 0, получено: {max_history!r}"
            )
        self.eps = float(eps)
        self.max_history = max_history
        self._seed = int(seed)
        self._reinit_count = 0
        self._v: Tensor | None = None
        if max_history is not None and max_history > 0:
            self._log_sigmas: list[float] | deque[float] = deque(maxlen=max_history)
            self._dts: list[float] | deque[float] = deque(maxlen=max_history)
        else:
            self._log_sigmas = []
            self._dts = []

    @property
    def direction(self) -> Tensor | None:
        """Текущий единичный FP32-вектор направления ``v_k`` (или ``None`` до старта)."""
        return self._v

    def _sample_unit_direction(self, shape: tuple[int, ...], device: torch.device) -> Tensor:
        """Генерирует детерминированный единичный вектор FP32 заданной формы."""
        gen = torch.Generator(device="cpu").manual_seed(self._seed + self._reinit_count * 7919)
        self._reinit_count += 1
        raw = torch.randn(shape, generator=gen, dtype=torch.float32)
        norms = torch.linalg.vector_norm(raw, dim=-1, keepdim=True).clamp_min(_NORM_EPS)
        return (raw / norms).to(device=device, dtype=torch.float32)

    def reset(self) -> None:
        """Сбрасывает накопленную историю и вектор направления."""
        self._v = None
        self._log_sigmas.clear()
        self._dts.clear()

    def step(
        self,
        model: MedAITTTModel,
        flat_h_prev: Tensor,
        prev_x_enc: Tensor,
        u_exo_next: Tensor,
        dt_next: Tensor,
        ref_fast_states: tuple[LoRAFastState, LoRAFastState],
    ) -> float:
        """Выполняет один шаг конечной разности и возвращает ``ln sigma_hat_k``.

        Args:
            model: Модель ``MedAITTTModel``.
            flat_h_prev: Плоский вектор состояний формы ``(B, flat_state_dim)``.
            prev_x_enc: Закэшированный вход предыдущего шага формы ``(B, d_model)``.
            u_exo_next: Экзогенный вектор следующего шага формы ``(B, 12)``.
            dt_next: Шаг времени до следующего состояния формы ``(B,)`` или ``(B, 1)``.
            ref_fast_states: Якорная пара ``LoRAFastState``.

        Returns:
            Конечный ``float`` оценки ``ln sigma_hat_k`` (среднее по батчу при ``B > 1``).
        """
        device = next(model.parameters()).device
        h_f = flat_h_prev.detach().to(device=device, dtype=torch.float32)
        x_f = prev_x_enc.detach().to(device=device, dtype=torch.float32)
        u_f = u_exo_next.detach().to(device=device, dtype=torch.float32)
        dt_f = dt_next.detach().to(device=device, dtype=torch.float32)
        ref_dev = _validate_state_pair(ref_fast_states, "ref_fast_states", device)

        if self._v is None or tuple(self._v.shape) != tuple(h_f.shape) or self._v.device != device:
            self._v = self._sample_unit_direction(tuple(int(d) for d in h_f.shape), device)

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
                h_base = model.closed_loop_step_phi_ref(h_f, x_f, u_f, dt_f, ref_dev)
                h_pert = model.closed_loop_step_phi_ref(h_f + self.eps * self._v, x_f, u_f, dt_f, ref_dev)
                v_tilde = (h_pert - h_base) / self.eps
                norms = torch.linalg.vector_norm(v_tilde, dim=-1)

                v_next = torch.empty_like(v_tilde, dtype=torch.float32)
                log_vals: list[float] = []
                for idx in range(int(norms.shape[0])):
                    norm_val = float(norms[idx].item())
                    # При коллапсе разности ре-инициализируем направление, чтобы не залипать в нуле.
                    if not math.isfinite(norm_val) or norm_val < _NORM_EPS:
                        v_next[idx] = self._sample_unit_direction((int(h_f.shape[1]),), device)
                        log_vals.append(_LOG_NORM_FLOOR)
                    else:
                        v_next[idx] = v_tilde[idx] / norm_val
                        log_vals.append(math.log(norm_val))
                self._v = v_next.detach()
        finally:
            model.train(was_training)

        log_sigma_k = _safe_float(float(np.mean(log_vals)), _LOG_NORM_FLOOR)
        dt_clean = torch.nan_to_num(dt_f, nan=0.0, posinf=_DT_MAX_SEC, neginf=0.0).clamp(0.0, _DT_MAX_SEC)
        dt_val = _safe_float(float(dt_clean.mean().item()), 0.0)
        if self.max_history != 0:
            self._log_sigmas.append(log_sigma_k)
            self._dts.append(dt_val)
        return log_sigma_k

    def estimate_ftle(self, window_len: int | None = None) -> float:
        """Возвращает скользящий ``sum(ln sigma_hat_k) / sum(dt_k)``.

        Raises:
            ValueError: Если внутренняя история отключена (``max_history == 0``)
                или передан некорректный ``window_len``.
        """
        if self.max_history == 0:
            raise ValueError("История FTLE отключена (max_history=0).")
        if not self._log_sigmas:
            return 0.0
        sigmas_all = list(self._log_sigmas)
        dts_all = list(self._dts)
        if window_len is not None:
            if isinstance(window_len, bool) or not isinstance(window_len, int) or window_len <= 0:
                raise ValueError(f"Параметр window_len должен быть None или int > 0, получено: {window_len!r}")
            sigmas = sigmas_all[-window_len:]
            dts = dts_all[-window_len:]
        else:
            sigmas = sigmas_all
            dts = dts_all
        total_dt = float(sum(dts))
        if not math.isfinite(total_dt) or total_dt <= 0.0:
            return 0.0
        return _safe_float(float(sum(sigmas)) / total_dt, 0.0)


def _compute_log_tau_ssm(min_alphas: np.ndarray | Tensor) -> float:
    """Вычисляет ``ln(mean(1 / clip(alpha, 1e-6, 1e6)))`` в ``float64``."""
    arr = _to_clean_float64(min_alphas).reshape(-1)
    if arr.size == 0:
        return 0.0
    alphas_safe = np.clip(arr, _ALPHA_MIN, _ALPHA_MAX)
    mean_tau = float(np.mean(1.0 / alphas_safe))
    return _safe_float(math.log(max(mean_tau, _VAR_FLOOR)), 0.0)


def _compute_surprise(residuals: np.ndarray, pred_logvar: np.ndarray | Tensor | None) -> float:
    """Вычисляет гетероскедастический сюрприз ``E_t`` (или средний квадрат остатка без logvar)."""
    if pred_logvar is None:
        return _safe_float(float(np.mean(np.square(residuals))), 0.0)
    lv_raw = pred_logvar.detach().cpu().numpy() if isinstance(pred_logvar, Tensor) else np.asarray(pred_logvar)
    lv_arr = np.asarray(lv_raw, dtype=np.float64)
    if lv_arr.shape != residuals.shape:
        raise ValueError(
            f"Форма pred_logvar {lv_arr.shape} не совпадает с формой residuals {residuals.shape}"
        )
    lv_clean = np.clip(
        np.nan_to_num(lv_arr, nan=0.0, posinf=_LOGVAR_MAX, neginf=_LOGVAR_MIN),
        _LOGVAR_MIN,
        _LOGVAR_MAX,
    )
    nll = 0.5 * (_LOG_2PI + lv_clean + np.square(residuals) * np.exp(-lv_clean))
    return _safe_float(float(np.mean(nll)), 0.0)


def _estimate_ou_autocorr(u_proj: np.ndarray, dt_arr: np.ndarray, dt_nominal_sec: float) -> float:
    """Оценивает ``kappa_hat > 0`` и возвращает ``arctanh(clip(exp(-kappa * dt_0), 0, 0.995))``."""
    if u_proj.size < 2:
        return 0.0
    u_prev = u_proj[:-1]
    u_curr = u_proj[1:]
    if float(np.dot(u_prev, u_prev)) <= 1e-24 or float(np.max(np.abs(u_proj))) <= 1e-12:
        return 0.0

    dt_step = np.clip(dt_arr[1:], 0.0, _DT_MAX_SEC)
    pos_dts = dt_step[dt_step > 0.0]
    if pos_dts.size == 0:
        return 0.0

    # Учитываем и dt_med, и dt_nominal_sec, чтобы огромный разрыв не сжимал upper на белом шуме.
    dt_med = float(np.median(pos_dts))
    upper = min(_KAPPA_MAX, max(1e-6, 20.0 / dt_med, 20.0 / dt_nominal_sec))

    def _objective(log_kappa: float) -> float:
        kappa = math.exp(log_kappa)
        exponent = np.clip(-kappa * dt_step, _EXP_MIN_ARG, 0.0)
        diff = u_curr - np.exp(exponent) * u_prev
        return float(np.dot(diff, diff))

    # Логарифмическая переменная выравнивает относительную точность от секунд до суток.
    log_upper = math.log(upper)
    res = minimize_scalar(
        _objective,
        bounds=(math.log(_KAPPA_MIN), log_upper),
        method="bounded",
        options={"xatol": 1e-4},
    )
    if res.success:
        # На плоском плато (белый шум с огромными dt) предпочитаем правую границу upper -> rho ~= 0.
        obj_upper = _objective(log_upper)
        if obj_upper <= float(res.fun) + 1e-12 * max(1.0, obj_upper):
            kappa_hat = upper
        else:
            kappa_hat = math.exp(_safe_float(float(res.x), log_upper))
    else:
        kappa_hat = upper
    rho = math.exp(max(-kappa_hat * dt_nominal_sec, _EXP_MIN_ARG))
    rho_clipped = float(np.clip(rho, 0.0, _RHO_CLIP_MAX))
    return _safe_float(math.atanh(rho_clipped), 0.0)


def compute_csd_window_metrics(
    residuals: np.ndarray | Tensor,
    dt_sec: np.ndarray | Tensor,
    ftle: float,
    min_alphas: np.ndarray | Tensor,
    dt_nominal_sec: float,
    pred_logvar: np.ndarray | Tensor | None = None,
) -> CSDWindowMetrics:
    """Вычисляет 5 индикаторов CSD по окну очищенных инноваций строго в ``float64``.

    При ``W_pts < 16`` применяет регуляризацию Ледуа–Вульфа
    ``S_hat + 1e-3 * tr(S_hat) / d * I`` к ведущему собственному значению ковариации.

    Args:
        residuals: Остатки ``r_k = z_k - z_hat_k`` формы ``(W_pts, d)``.
        dt_sec: Шаги времени ``dt_k`` формы ``(W_pts,)``.
        ftle: Оценка ``lambda_hat_FTLE`` для текущего окна.
        min_alphas: Минимальные скорости затухания мод Bio-SSM.
        dt_nominal_sec: Номинальный шаг ``dt_0 > 0`` текущего режима мониторинга.
        pred_logvar: Опциональная лог-дисперсия прогноза формы ``(W_pts, d)``.

    Returns:
        Экземпляр ``CSDWindowMetrics`` с конечными ``float`` полями.
    """
    if (
        isinstance(dt_nominal_sec, bool)
        or not isinstance(dt_nominal_sec, (int, float))
        or not math.isfinite(dt_nominal_sec)
        or dt_nominal_sec <= 0.0
    ):
        raise ValueError(f"Параметр dt_nominal_sec должен быть конечным и > 0, получено: {dt_nominal_sec!r}")

    res_arr = _to_clean_float64(residuals)
    if res_arr.ndim != 2 or res_arr.shape[0] < 1 or res_arr.shape[1] < 1:
        raise ValueError(f"Ожидалась форма residuals (W_pts, d) с W_pts, d >= 1, получено: {res_arr.shape}")
    w_pts, dim = int(res_arr.shape[0]), int(res_arr.shape[1])

    dt_arr = _to_clean_float64(dt_sec).reshape(-1)
    if dt_arr.shape != (w_pts,):
        raise ValueError(f"Ожидалась форма dt_sec ({w_pts},), получено: {dt_arr.shape}")

    if w_pts < 2:
        variance_v = math.log(_VAR_FLOOR)
        autocorr_a = 0.0
    else:
        r_centered = res_arr - np.mean(res_arr, axis=0, keepdims=True)
        # SVD центрированной матрицы даёт те же lambda_max и pc1, что eigh(S_hat), за O(W^2 d).
        _u_svd, s_vals, vt = np.linalg.svd(r_centered, full_matrices=False)
        denom = float(w_pts - 1)
        lam_max = float(s_vals[0] ** 2) / denom
        if w_pts < _SMALL_WINDOW_THRESHOLD:
            trace_avg = float(np.sum(np.square(s_vals))) / (denom * float(dim))
            lam_max += _LEDOIT_WOLF_SHRINK * trace_avg
        variance_v = _safe_float(math.log(max(lam_max, _VAR_FLOOR)), math.log(_VAR_FLOOR))
        u_proj = r_centered @ vt[0]
        autocorr_a = _estimate_ou_autocorr(u_proj, dt_arr, float(dt_nominal_sec))

    return CSDWindowMetrics(
        ftle=_safe_float(ftle, 0.0),
        log_tau_ssm=_compute_log_tau_ssm(min_alphas),
        variance_v=variance_v,
        autocorr_a=autocorr_a,
        surprise_e=_compute_surprise(res_arr, pred_logvar),
    )


def compose_robust_csd_index(
    history: list[CSDWindowMetrics],
    cal_medians: np.ndarray,
    cal_mads: np.ndarray,
    trend_len: int = 8,
    weights: np.ndarray | None = None,
) -> float:
    """Собирает направленный индекс ``CSD_t`` с робастной Z-нормировкой и трендом Кендалла.

    Использует пол знаменателя ``max(1.4826 * mad, 1e-6)`` и заменяет ``NaN`` от
    ``scipy.stats.kendalltau`` на константных рядах на ``0.0``.

    Args:
        history: Хронологический список ``CSDWindowMetrics`` до текущего окна включительно.
        cal_medians: Медианы 5 индикаторов из калибровочного окна формы ``(5,)``.
        cal_mads: MAD 5 индикаторов из калибровочного окна формы ``(5,)``.
        trend_len: Длина хвоста для оценки тренда Кендалла ``>= 1``.
        weights: Необязательные веса 5 индикаторов формы ``(5,)`` (по умолчанию ``1/5``).

    Returns:
        Конечный направленный индекс ``CSD_t >= 0.0``.
    """
    if isinstance(trend_len, bool) or not isinstance(trend_len, int) or trend_len <= 0:
        raise ValueError(f"Параметр trend_len должен быть int > 0, получено: {trend_len!r}")
    med_arr = _to_clean_float64(cal_medians)
    mad_arr = _to_clean_float64(cal_mads)
    if med_arr.shape != (5,) or mad_arr.shape != (5,):
        raise ValueError(
            f"Ожидались формы cal_medians и cal_mads (5,), получено: {med_arr.shape} и {mad_arr.shape}"
        )
    if weights is None:
        w_arr = np.full(5, 0.2, dtype=np.float64)
    else:
        w_arr = _to_clean_float64(weights)
        if w_arr.shape != (5,):
            raise ValueError(f"Ожидалась форма weights (5,), получено: {w_arr.shape}")

    if not history:
        return 0.0

    vals = np.stack([item.as_array() for item in history], axis=0)
    vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
    denom = np.maximum(_MAD_SCALE * np.maximum(mad_arr, 0.0), _MAD_FLOOR)
    z_last = (vals[-1] - med_arr) / denom

    tail = vals[-min(len(vals), trend_len) :]
    time_idx = np.arange(tail.shape[0], dtype=np.float64)
    csd_total = 0.0
    for idx in range(5):
        z_pos = max(0.0, float(z_last[idx]))
        if z_pos == 0.0:
            continue
        series = tail[:, idx]
        if series.size < 2 or float(np.ptp(series)) == 0.0:
            tau = 0.0
        else:
            tau_raw = float(kendalltau(time_idx, series).statistic)
            tau = tau_raw if math.isfinite(tau_raw) else 0.0
        sign_val = 1.0 if tau > 0.0 else (-1.0 if tau < 0.0 else 0.0)
        csd_total += float(w_arr[idx]) * z_pos * (0.5 + 0.5 * sign_val)

    return _safe_float(csd_total, 0.0)
