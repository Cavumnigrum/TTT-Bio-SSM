"""Функции потерь для самообучаемого этапа JEPA + VICReg."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor

_LOG_2PI: float = math.log(2.0 * math.pi)
_LOGVAR_MIN: float = -8.0
_LOGVAR_MAX: float = 6.0
_VICREG_EPS: float = 1e-4


def _validate_nonneg_scalar(name: str, value: float) -> float:
    """Проверяет, что скалярный коэффициент конечен и неотрицателен."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Параметр {name} должен быть числом, получено: {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Параметр {name} должен быть конечным и >= 0, получено: {value!r}")
    return val


def gaussian_jepa_nll(
    z_pred_mean: Tensor,
    z_pred_logvar: Tensor,
    z_target_sg: Tensor,
    mask: Tensor | None = None,
) -> Tensor:
    """Вычисляет диагональный гауссовский NLL в натах на активную координату.

    Целевой тензор отсоединяется от графа внутри функции (stop-gradient), а
    неактивные позиции отфильтровываются до вычисления разности, чтобы исключить
    просачивание ``NaN`` из паддинга в прямой и обратный проходы.

    Args:
        z_pred_mean: Предсказанное среднее формы ``(..., D)``.
        z_pred_logvar: Предсказанная лог-дисперсия той же формы ``(..., D)``.
        z_target_sg: Целевое представление той же формы ``(..., D)``.
        mask: Необязательная булева или неотрицательная вещественная маска формы ``(...,)``.

    Returns:
        Скалярный FP32-тензор среднего NLL в натах на активную координату.

    Raises:
        ValueError: Если формы входов или маски не согласованы.
    """
    if z_pred_mean.ndim < 2:
        raise ValueError(
            f"Ожидался тензор z_pred_mean с ndim >= 2, получено: {tuple(z_pred_mean.shape)}"
        )
    if z_pred_mean.shape != z_pred_logvar.shape or z_pred_mean.shape != z_target_sg.shape:
        raise ValueError(
            "Формы z_pred_mean, z_pred_logvar и z_target_sg должны совпадать: "
            f"{tuple(z_pred_mean.shape)}, {tuple(z_pred_logvar.shape)}, {tuple(z_target_sg.shape)}"
        )

    lead_shape = tuple(int(dim) for dim in z_pred_mean.shape[:-1])
    if mask is not None and tuple(int(dim) for dim in mask.shape) != lead_shape:
        raise ValueError(f"Ожидалась форма mask {lead_shape}, получено: {tuple(mask.shape)}")

    with torch.amp.autocast(device_type=z_pred_mean.device.type, enabled=False):
        mean_f = z_pred_mean.float()
        logvar_f = z_pred_logvar.float().clamp(_LOGVAR_MIN, _LOGVAR_MAX)
        target_f = z_target_sg.detach().float()

        if mask is None:
            diff_sq = (target_f - mean_f).square()
            per_coord = 0.5 * (_LOG_2PI + logvar_f + diff_sq * torch.exp(-logvar_f))
            return per_coord.mean()

        if mask.dtype == torch.bool:
            active = mask
            if not bool(active.any()):
                return (mean_f * 0.0).sum()
            mean_act = mean_f[active]
            logvar_act = logvar_f[active]
            target_act = target_f[active]
            diff_sq = (target_act - mean_act).square()
            per_coord = 0.5 * (_LOG_2PI + logvar_act + diff_sq * torch.exp(-logvar_act))
            return per_coord.mean()

        weights = torch.nan_to_num(mask.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        active = weights > 0.0
        if not bool(active.any()):
            return (mean_f * 0.0).sum()
        w_act = weights[active]
        mean_act = mean_f[active]
        logvar_act = logvar_f[active]
        target_act = target_f[active]
        diff_sq = (target_act - mean_act).square()
        per_token = 0.5 * (_LOG_2PI + logvar_act + diff_sq * torch.exp(-logvar_act)).mean(dim=-1)
        return (per_token * w_act).sum() / w_act.sum()


def vicreg_loss(
    z: Tensor,
    mask: Tensor | None = None,
    std_target: float = 1.0,
    cov_weight: float = 0.04,
) -> Tensor:
    """Вычисляет анти-коллапс регуляризацию VICReg (дисперсионный hinge + ковариация).

    Реализует контракт ``Ruling #3``: сумма среднего штрафа
    ``relu(std_target - sqrt(Var(z_i) + 1e-4))`` и взвешенной внедиагональной
    суммы квадратов выборочной ковариационной матрицы.

    Args:
        z: Тензор представлений формы ``(N, D)`` или ``(B, L, D)``.
        mask: Необязательная маска активных позиций формы ``(N,)`` или ``(B, L)``.
        std_target: Целевое минимальное стандартное отклонение по каждой координате.
        cov_weight: Вес внедиагонального ковариационного члена.

    Returns:
        Скалярный FP32-тензор потери VICReg (``0.0`` при числе активных точек ``< 2``).

    Raises:
        ValueError: Если размерности входа/маски или гиперпараметры некорректны.
    """
    std_tgt = _validate_nonneg_scalar("std_target", std_target)
    cov_w = _validate_nonneg_scalar("cov_weight", cov_weight)
    if z.ndim not in (2, 3):
        raise ValueError(f"Ожидалась форма z (N, D) или (B, L, D), получено: {tuple(z.shape)}")

    lead_shape = tuple(int(dim) for dim in z.shape[:-1])
    d_dim = int(z.shape[-1])
    if d_dim < 1:
        raise ValueError("Размерность признаков D в vicreg_loss должна быть >= 1.")
    if mask is not None and tuple(int(dim) for dim in mask.shape) != lead_shape:
        raise ValueError(f"Ожидалась форма mask {lead_shape}, получено: {tuple(mask.shape)}")

    with torch.amp.autocast(device_type=z.device.type, enabled=False):
        z_flat = z.float().reshape(-1, d_dim)
        if mask is None:
            z_act = z_flat
        else:
            if mask.dtype == torch.bool:
                active = mask.reshape(-1)
            else:
                active = torch.nan_to_num(mask.float(), nan=0.0, posinf=0.0, neginf=0.0).reshape(-1) > 0.0
            z_act = z_flat[active]

        n_act = int(z_act.shape[0])
        if n_act < 2:
            return (z_flat * 0.0).sum()

        z_centered = z_act - z_act.mean(dim=0, keepdim=True)
        var = z_centered.square().mean(dim=0)
        std = torch.sqrt(var + _VICREG_EPS)
        var_loss = F.relu(std_tgt - std).mean()

        if cov_w == 0.0 or d_dim == 1:
            return var_loss

        cov = (z_centered.t() @ z_centered) / float(n_act - 1)
        # Вычитание диагонали исключает выделение промежуточной диагональной матрицы.
        off_diag_sq = cov.square().sum() - cov.diagonal().square().sum()
        cov_loss = off_diag_sq / float(d_dim)
        return var_loss + cov_w * cov_loss
