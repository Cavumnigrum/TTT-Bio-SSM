"""Elastic Gated TTT-MLP с Gradient-SVD Residual Init, аналитическим LoRA backward и вентилем g_gate."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from medaittt.config import ModelConfig
from medaittt.model.frontend import EXO_PHYSICAL_THRESHOLD, compress_physical_fp32
from medaittt.shards.schema import EXO_DIM

_DT_EMB_DIM: int = 8
_DT_FREQS: tuple[float, ...] = (0.25, 0.5, 1.0)
_INV_SQRT2: float = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI: float = 1.0 / math.sqrt(2.0 * math.pi)
_DEFAULT_LN_EPS: float = 1e-5
_NORM_EPS: float = 1e-24
_LORA_NAMES: tuple[str, ...] = ("U1", "V1", "U2", "V2")
_SVD_BUFFER_NAMES: tuple[str, ...] = ("u1_init", "v1_init", "u2_init", "v2_init")
_CSD_RATIO_CUTOFF: float = 38.6


def _require_nonneg_finite(name: str, value: float) -> None:
    """Проверяет, что скалярный гиперпараметр конечен и неотрицателен."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0.0:
        raise ValueError(f"Параметр {name} должен быть конечным неотрицательным числом, получено: {value!r}")


def _require_pos_finite(name: str, value: float) -> None:
    """Проверяет, что скалярный гиперпараметр конечен и строго положителен."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"Параметр {name} должен быть конечным положительным числом, получено: {value!r}")


def _linear_op(x: Tensor, layer: nn.Linear, force_fp32: bool) -> Tensor:
    """Применяет линейный слой, при ``force_fp32=True`` используя FP32-копии весов."""
    if force_fp32:
        bias = None if layer.bias is None else layer.bias.float()
        return F.linear(x.float(), layer.weight.float(), bias)
    return layer(x)


def _layer_norm_op(x: Tensor, layer: nn.LayerNorm, force_fp32: bool) -> Tensor:
    """Применяет LayerNorm, при ``force_fp32=True`` используя FP32-копии параметров."""
    if force_fp32:
        weight = None if layer.weight is None else layer.weight.float()
        bias = None if layer.bias is None else layer.bias.float()
        return F.layer_norm(x.float(), layer.normalized_shape, weight, bias, layer.eps)
    return layer(x)


def _encode_log_dt(dt_next: Tensor) -> Tensor:
    """Кодирует ``ln(dt_next)`` в 8-мерный гладкий признак для проекции ``P_Delta``."""
    dt_clean = torch.nan_to_num(dt_next.float(), nan=1.0, posinf=1e7, neginf=1e-6).clamp_min(1e-6)
    log_dt = torch.log(dt_clean)
    # Сочетание линейного, ограниченного и гармонического базисов покрывает диапазон от мс до суток.
    features: list[Tensor] = [log_dt * 0.1, torch.tanh(log_dt * 0.25)]
    for freq in _DT_FREQS:
        angle = log_dt * freq
        features.append(torch.sin(angle))
        features.append(torch.cos(angle))
    return torch.stack(features, dim=-1)


def _normalize_dt_tensor(dt_next: Tensor, lead_shape: tuple[int, ...]) -> Tensor:
    """Приводит тензор шагов времени ``dt_next`` к ведущей форме ``lead_shape``."""
    if tuple(dt_next.shape) == lead_shape:
        return dt_next
    if tuple(dt_next.shape) == (*lead_shape, 1):
        return dt_next.squeeze(-1)
    raise ValueError(
        f"Ожидалась форма dt_next {lead_shape} или {(*lead_shape, 1)}, получено: {tuple(dt_next.shape)}"
    )


def _validate_lora_shapes(
    u1: Tensor,
    v1: Tensor,
    u2: Tensor,
    v2: Tensor,
    hidden_dim: int,
    d_model: int,
    r_max: int,
) -> None:
    """Проверяет согласованность форм четырёх матриц LoRA с размерностями MLP."""
    expected = {
        "U1": (hidden_dim, r_max),
        "V1": (d_model, r_max),
        "U2": (d_model, r_max),
        "V2": (hidden_dim, r_max),
    }
    actual = {"U1": tuple(u1.shape), "V1": tuple(v1.shape), "U2": tuple(u2.shape), "V2": tuple(v2.shape)}
    for name, exp_shape in expected.items():
        if actual[name] != exp_shape:
            raise ValueError(f"Неверная форма {name}: ожидалось {exp_shape}, получено {actual[name]}")


@dataclass
class LoRAFastState:
    """Контейнер FP32 быстрых весов LoRA и их базовой SVD-инициализации.

    Attributes:
        U1: Текущая матрица ``U1`` формы ``(ttt_mlp_hidden, r_max)``.
        V1: Текущая матрица ``V1`` формы ``(d_model, r_max)``.
        U2: Текущая матрица ``U2`` формы ``(d_model, r_max)``.
        V2: Текущая матрица ``V2`` формы ``(ttt_mlp_hidden, r_max)``.
        U1_init: Стартовый SVD-базис ``U1_init`` той же формы, что ``U1``.
        V1_init: Стартовый SVD-базис ``V1_init`` той же формы, что ``V1``.
        U2_init: Стартовый SVD-базис ``U2_init`` той же формы, что ``U2``.
        V2_init: Стартовый SVD-базис ``V2_init`` той же формы, что ``V2``.
        active_rank: Число активных ведущих столбцов ``0 <= active_rank <= r_max``.
    """

    U1: Tensor
    V1: Tensor
    U2: Tensor
    V2: Tensor
    U1_init: Tensor
    V1_init: Tensor
    U2_init: Tensor
    V2_init: Tensor
    active_rank: int

    def __post_init__(self) -> None:
        """Приводит тензоры к FP32 и валидирует согласованность форм и ``active_rank``."""
        for field_name in (
            "U1",
            "V1",
            "U2",
            "V2",
            "U1_init",
            "V1_init",
            "U2_init",
            "V2_init",
        ):
            tensor: Tensor = getattr(self, field_name)
            if tensor.ndim != 2:
                raise ValueError(f"Тензор {field_name} должен быть двумерным, получено: {tuple(tensor.shape)}")
            if tensor.dtype != torch.float32:
                setattr(self, field_name, tensor.to(dtype=torch.float32))

        hidden_dim, r_max = int(self.U1.shape[0]), int(self.U1.shape[1])
        d_model = int(self.V1.shape[0])
        _validate_lora_shapes(self.U1, self.V1, self.U2, self.V2, hidden_dim, d_model, r_max)
        _validate_lora_shapes(self.U1_init, self.V1_init, self.U2_init, self.V2_init, hidden_dim, d_model, r_max)

        if isinstance(self.active_rank, bool) or not isinstance(self.active_rank, int):
            raise ValueError(f"Параметр active_rank должен быть int, получено: {self.active_rank!r}")
        if not 0 <= self.active_rank <= r_max:
            raise ValueError(
                f"Параметр active_rank должен лежать в [0, {r_max}], получено: {self.active_rank}"
            )

    def delta_norm(self) -> float:
        """Возвращает норму Фробениуса персонального смещения ``||Theta - Theta_init||_F``."""
        with torch.no_grad():
            sq_sum = (
                (self.U1 - self.U1_init).float().square().sum()
                + (self.V1 - self.V1_init).float().square().sum()
                + (self.U2 - self.U2_init).float().square().sum()
                + (self.V2 - self.V2_init).float().square().sum()
            )
            return float(torch.sqrt(sq_sum).item())

    def clone(self) -> LoRAFastState:
        """Создаёт независимую копию состояния, сохраняя граф autograd при его наличии."""
        return LoRAFastState(
            U1=self.U1.clone(),
            V1=self.V1.clone(),
            U2=self.U2.clone(),
            V2=self.V2.clone(),
            U1_init=self.U1_init.clone(),
            V1_init=self.V1_init.clone(),
            U2_init=self.U2_init.clone(),
            V2_init=self.V2_init.clone(),
            active_rank=self.active_rank,
        )


def _check_matching_state(other: LoRAFastState, ref: LoRAFastState, name: str) -> None:
    """Проверяет совместимость форм вспомогательного LoRAFastState (Fisher/ref/grads)."""
    hidden_dim, r_max = int(ref.U1.shape[0]), int(ref.U1.shape[1])
    d_model = int(ref.V1.shape[0])
    try:
        _validate_lora_shapes(other.U1, other.V1, other.U2, other.V2, hidden_dim, d_model, r_max)
    except ValueError as exc:
        raise ValueError(f"Несовместимые формы {name}: {exc}") from exc


def _resolve_ln_params(
    d_model: int,
    device: torch.device,
    ln_weight: Tensor | None,
    ln_bias: Tensor | None,
    ln_eps: float,
) -> tuple[Tensor, Tensor, float]:
    """Возвращает FP32 параметры аффинного LayerNorm с валидацией формы и ``eps``."""
    _require_pos_finite("ln_eps", ln_eps)
    if ln_weight is None:
        gamma = torch.ones(d_model, dtype=torch.float32, device=device)
    else:
        if tuple(ln_weight.shape) != (d_model,):
            raise ValueError(f"Ожидалась форма ln_weight ({d_model},), получено: {tuple(ln_weight.shape)}")
        gamma = ln_weight.float()
    if ln_bias is None:
        beta = torch.zeros(d_model, dtype=torch.float32, device=device)
    else:
        if tuple(ln_bias.shape) != (d_model,):
            raise ValueError(f"Ожидалась форма ln_bias ({d_model},), получено: {tuple(ln_bias.shape)}")
        beta = ln_bias.float()
    return gamma, beta, float(ln_eps)


def _exact_gelu_and_grad(a1: Tensor) -> tuple[Tensor, Tensor]:
    """Вычисляет точную ``GELU(a1)`` (``erf``, как в PyTorch) и её производную ``GELU'(a1)`` в FP32."""
    cdf = 0.5 * (1.0 + torch.erf(a1 * _INV_SQRT2))
    pdf = _INV_SQRT2PI * torch.exp(-0.5 * a1 * a1)
    return a1 * cdf, cdf + a1 * pdf


def _ttt_forward_fp32(
    q: Tensor,
    w1_tilde: Tensor,
    w2_tilde: Tensor,
    state: LoRAFastState,
    gamma: Tensor,
    beta: Tensor,
    ln_eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Выполняет прямой проход ``f_TTT`` строго в FP32 без материализации полных ``U V^T``."""
    q_f = q.float()
    w1_f = w1_tilde.float()
    w2_f = w2_tilde.float()
    u1, v1, u2, v2 = state.U1.float(), state.V1.float(), state.U2.float(), state.V2.float()

    # Факторизованное произведение (Q V1) U1^T даёт O(B r (d+h)) и учитывает весь r_max базис.
    a1 = F.linear(q_f, w1_f) + (q_f @ v1) @ u1.t()
    h1, gelu_deriv = _exact_gelu_and_grad(a1)
    p2 = F.linear(h1, w2_f) + (h1 @ v2) @ u2.t()

    mean = p2.mean(dim=-1, keepdim=True)
    centered = p2 - mean
    # Смещённая дисперсия (unbiased=False) совпадает с torch.nn.functional.layer_norm.
    var = centered.square().mean(dim=-1, keepdim=True)
    inv_std = torch.rsqrt(var + ln_eps)
    p2_hat = centered * inv_std
    f_out = q_f + p2_hat * gamma + beta
    return f_out, a1, h1, gelu_deriv, p2_hat, inv_std


def _compute_ttt_loss_and_grads_fp32(
    q_batch: Tensor,
    target_batch: Tensor,
    w1_tilde: Tensor,
    w2_tilde: Tensor,
    state: LoRAFastState,
    fisher_diag: LoRAFastState | None,
    ref_state: LoRAFastState | None,
    gamma_ewc: float,
    gamma_ref: float,
    ln_weight: Tensor | None,
    ln_bias: Tensor | None,
    ln_eps: float,
) -> tuple[Tensor, tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Общий аналитический расчёт ``inner_loss`` и градиентов активного префикса в FP32.

    Функция не использует ``torch.autograd`` и не делает in-place операций, поэтому
    одновременно работает под ``torch.no_grad()`` (онлайн) и под внешним графом (Этап 2).
    """
    if q_batch.ndim != 2 or target_batch.ndim != 2 or q_batch.shape != target_batch.shape:
        raise ValueError(
            f"Ожидались двумерные q_batch и target_batch одной формы, получено: "
            f"{tuple(q_batch.shape)} и {tuple(target_batch.shape)}"
        )
    batch_size, d_model = int(q_batch.shape[0]), int(q_batch.shape[1])
    if batch_size < 1:
        raise ValueError("Батч q_batch должен содержать хотя бы один элемент.")
    hidden_dim, r_max = int(state.U1.shape[0]), int(state.U1.shape[1])
    if int(state.V1.shape[0]) != d_model:
        raise ValueError(f"Размерность d_model в q_batch ({d_model}) не совпадает с V1 ({state.V1.shape[0]}).")
    if tuple(w1_tilde.shape) != (hidden_dim, d_model) or tuple(w2_tilde.shape) != (d_model, hidden_dim):
        raise ValueError(
            f"Неверные формы базовых матриц: w1={tuple(w1_tilde.shape)}, w2={tuple(w2_tilde.shape)}, "
            f"ожидалось {(hidden_dim, d_model)} и {(d_model, hidden_dim)}"
        )
    _require_nonneg_finite("gamma_ewc", gamma_ewc)
    _require_nonneg_finite("gamma_ref", gamma_ref)
    if fisher_diag is not None:
        _check_matching_state(fisher_diag, state, "fisher_diag")
    if ref_state is not None:
        _check_matching_state(ref_state, state, "ref_state")

    q_f = q_batch.float()
    t_f = target_batch.float()
    w1_f = w1_tilde.float()
    w2_f = w2_tilde.float()
    gamma, beta, eps = _resolve_ln_params(d_model, q_f.device, ln_weight, ln_bias, ln_eps)

    f_out, _a1, h1, gelu_deriv, p2_hat, inv_std = _ttt_forward_fp32(q_f, w1_f, w2_f, state, gamma, beta, eps)
    diff = f_out - t_f
    loss = 0.5 * diff.square().sum() / float(batch_size)

    # Скалярные штрафы EWC и ref считаются по полной матрице для согласованности с эталонным inner_loss.
    if fisher_diag is not None and gamma_ewc != 0.0:
        for name in _LORA_NAMES:
            param = getattr(state, name).float()
            init_val = getattr(state, f"{name}_init").float()
            f_val = getattr(fisher_diag, name).float()
            loss = loss + 0.5 * gamma_ewc * (f_val * (param - init_val).square()).sum()
    if ref_state is not None and gamma_ref != 0.0:
        for name in _LORA_NAMES:
            param = getattr(state, name).float()
            ref_val = getattr(ref_state, name).float()
            loss = loss + 0.5 * gamma_ref * (param - ref_val).square().sum()

    r = state.active_rank
    if r == 0:
        return loss, (
            torch.zeros_like(state.U1, dtype=torch.float32),
            torch.zeros_like(state.V1, dtype=torch.float32),
            torch.zeros_like(state.U2, dtype=torch.float32),
            torch.zeros_like(state.V2, dtype=torch.float32),
        )

    # Якобиан LayerNorm: gamma умножает g ДО усреднений по последнему измерению d.
    g_f = diff / float(batch_size)
    g_tilde = g_f * gamma
    g_mean = g_tilde.mean(dim=-1, keepdim=True)
    g_dot = (g_tilde * p2_hat).mean(dim=-1, keepdim=True)
    g_p2 = inv_std * (g_tilde - g_mean - p2_hat * g_dot)

    u1, v1, u2, v2 = state.U1.float(), state.V1.float(), state.U2.float(), state.V2.float()
    g_u2_act = g_p2.t() @ (h1 @ v2[:, :r])
    g_v2_act = h1.t() @ (g_p2 @ u2[:, :r])

    # Через H1 проходит полный базис (все r_max столбцов), так как хвост ненулевой после SVD-init.
    g_h1 = g_p2 @ w2_f + (g_p2 @ u2) @ v2.t()
    g_a1 = g_h1 * gelu_deriv

    g_u1_act = g_a1.t() @ (q_f @ v1[:, :r])
    g_v1_act = q_f.t() @ (g_a1 @ u1[:, :r])

    active_grads: list[Tensor] = [g_u1_act, g_v1_act, g_u2_act, g_v2_act]
    full_grads: list[Tensor] = []
    for name, g_act in zip(_LORA_NAMES, active_grads):
        param_act = getattr(state, name).float()[:, :r]
        if fisher_diag is not None and gamma_ewc != 0.0:
            init_act = getattr(state, f"{name}_init").float()[:, :r]
            f_act = getattr(fisher_diag, name).float()[:, :r]
            g_act = g_act + gamma_ewc * f_act * (param_act - init_act)
        if ref_state is not None and gamma_ref != 0.0:
            ref_act = getattr(ref_state, name).float()[:, :r]
            g_act = g_act + gamma_ref * (param_act - ref_act)
        if r < r_max:
            zeros_tail = g_act.new_zeros((g_act.shape[0], r_max - r))
            g_full = torch.cat((g_act, zeros_tail), dim=1)
        else:
            g_full = g_act
        full_grads.append(g_full)

    return loss, (full_grads[0], full_grads[1], full_grads[2], full_grads[3])


def analytic_ttt_grad(
    q_batch: Tensor,
    target_batch: Tensor,
    w1_tilde: Tensor,
    w2_tilde: Tensor,
    state: LoRAFastState,
    fisher_diag: LoRAFastState | None,
    ref_state: LoRAFastState | None,
    gamma_ewc: float,
    gamma_ref: float,
    ln_weight: Tensor | None = None,
    ln_bias: Tensor | None = None,
    ln_eps: float = _DEFAULT_LN_EPS,
) -> tuple[float, LoRAFastState]:
    """Вычисляет ``inner_loss`` и аналитические градиенты LoRA строго в FP32 без ``torch.autograd``.

    Столбцы ``active_rank..r_max`` получают строго нулевой градиент.

    Args:
        q_batch: Ключи/запросы батча формы ``(B, d_model)``.
        target_batch: Целевые представления батча формы ``(B, d_model)``.
        w1_tilde: Скомпенсированная базовая матрица слоя 1 формы ``(ttt_mlp_hidden, d_model)``.
        w2_tilde: Скомпенсированная базовая матрица слоя 2 формы ``(d_model, ttt_mlp_hidden)``.
        state: Текущее состояние быстрых весов ``LoRAFastState``.
        fisher_diag: Необязательная диагональ Фишера ``F0`` в форме ``LoRAFastState``.
        ref_state: Необязательный персональный якорь ``Theta_ref`` в форме ``LoRAFastState``.
        gamma_ewc: Коэффициент EWC-регуляризации ``>= 0``.
        gamma_ref: Коэффициент якорения к ``ref_state`` ``>= 0``.
        ln_weight: Необязательный вектор ``gamma`` слоя ``ttt_norm`` формы ``(d_model,)``.
        ln_bias: Необязательный вектор ``beta`` слоя ``ttt_norm`` формы ``(d_model,)``.
        ln_eps: Параметр численной устойчивости ``LayerNorm``.

    Returns:
        Кортеж ``(inner_loss, grads)``, где ``grads`` — FP32 ``LoRAFastState`` с нулевыми ``*_init``.
    """
    with torch.amp.autocast(device_type=q_batch.device.type, enabled=False), torch.no_grad():
        loss_t, (gu1, gv1, gu2, gv2) = _compute_ttt_loss_and_grads_fp32(
            q_batch=q_batch,
            target_batch=target_batch,
            w1_tilde=w1_tilde,
            w2_tilde=w2_tilde,
            state=state,
            fisher_diag=fisher_diag,
            ref_state=ref_state,
            gamma_ewc=gamma_ewc,
            gamma_ref=gamma_ref,
            ln_weight=ln_weight,
            ln_bias=ln_bias,
            ln_eps=ln_eps,
        )
        grads = LoRAFastState(
            U1=gu1,
            V1=gv1,
            U2=gu2,
            V2=gv2,
            U1_init=torch.zeros_like(gu1),
            V1_init=torch.zeros_like(gv1),
            U2_init=torch.zeros_like(gu2),
            V2_init=torch.zeros_like(gv2),
            active_rank=state.active_rank,
        )
        return float(loss_t.item()), grads


def _preconditioned_step_tensors(
    state: LoRAFastState,
    grads: tuple[Tensor, Tensor, Tensor, Tensor],
    fisher_diag: LoRAFastState | None,
    lr: float | Tensor,
    gate_g: float | Tensor,
    beta_fisher: float,
    max_frob_radius: float | None,
) -> LoRAFastState:
    """Выполняет один шаг ``M_ewc`` и проекцию на шар Фробениуса без in-place мутаций."""
    r = state.active_rank
    r_max = int(state.U1.shape[1])
    if r == 0:
        return LoRAFastState(
            U1=state.U1_init.float().clone(),
            V1=state.V1_init.float().clone(),
            U2=state.U2_init.float().clone(),
            V2=state.V2_init.float().clone(),
            U1_init=state.U1_init.float().clone(),
            V1_init=state.V1_init.float().clone(),
            U2_init=state.U2_init.float().clone(),
            V2_init=state.V2_init.float().clone(),
            active_rank=0,
        )

    step_size = lr * gate_g
    delta_acts: list[Tensor] = []
    sq_sum = state.U1.new_zeros((), dtype=torch.float32)

    for name, grad_t in zip(_LORA_NAMES, grads):
        param_t = getattr(state, name).float()
        init_t = getattr(state, f"{name}_init").float()
        delta_act = param_t[:, :r] - init_t[:, :r]
        g_act = grad_t.float()[:, :r]
        if fisher_diag is not None and beta_fisher != 0.0:
            f_act = getattr(fisher_diag, name).float()[:, :r].clamp_min(0.0)
            m_ewc = 1.0 / (1.0 + beta_fisher * f_act)
            step = step_size * m_ewc * g_act
        else:
            step = step_size * g_act
        delta_new = delta_act - step
        delta_acts.append(delta_new)
        sq_sum = sq_sum + delta_new.square().sum()

    if max_frob_radius is not None:
        norm = torch.sqrt(sq_sum + _NORM_EPS)
        scale = torch.clamp(float(max_frob_radius) / norm, max=1.0)
        delta_acts = [delta * scale for delta in delta_acts]

    new_params: list[Tensor] = []
    for name, delta_act in zip(_LORA_NAMES, delta_acts):
        param_t = getattr(state, name).float()
        init_t = getattr(state, f"{name}_init").float()
        updated_act = init_t[:, :r] + delta_act
        if r < r_max:
            # Хвостовые столбцы удерживаются на init-значениях, сохраняя инвариант delta_norm <= R_max.
            new_params.append(torch.cat((updated_act, init_t[:, r:]), dim=1))
        else:
            new_params.append(updated_act)

    return LoRAFastState(
        U1=new_params[0],
        V1=new_params[1],
        U2=new_params[2],
        V2=new_params[3],
        U1_init=state.U1_init.float(),
        V1_init=state.V1_init.float(),
        U2_init=state.U2_init.float(),
        V2_init=state.V2_init.float(),
        active_rank=r,
    )


def apply_preconditioned_lora_step(
    state: LoRAFastState,
    grads: LoRAFastState,
    fisher_diag: LoRAFastState | None,
    lr: float,
    gate_g: float,
    beta_fisher: float,
    max_frob_radius: float,
) -> LoRAFastState:
    """Обновляет быстрые веса LoRA с предобусловливателем Фишера и проекцией ``||Delta||_F <= R_max``.

    Args:
        state: Текущее состояние ``LoRAFastState``.
        grads: Градиенты в контейнере ``LoRAFastState``.
        fisher_diag: Необязательная диагональ Фишера ``F0``.
        lr: Скорость обучения ``>= 0``.
        gate_g: Значение вентиля пластичности ``>= 0``.
        beta_fisher: Сила предобусловливателя ``M_ewc = (1 + beta_F * F0)^{-1}``, ``>= 0``.
        max_frob_radius: Максимальный радиус шара Фробениуса ``R_max > 0``.

    Returns:
        Новое FP32 состояние ``LoRAFastState`` без мутации исходных аргументов.
    """
    _check_matching_state(grads, state, "grads")
    if fisher_diag is not None:
        _check_matching_state(fisher_diag, state, "fisher_diag")
    _require_nonneg_finite("lr", lr)
    _require_nonneg_finite("gate_g", gate_g)
    _require_nonneg_finite("beta_fisher", beta_fisher)
    _require_pos_finite("max_frob_radius", max_frob_radius)

    with torch.amp.autocast(device_type=state.U1.device.type, enabled=False), torch.no_grad():
        return _preconditioned_step_tensors(
            state=state,
            grads=(grads.U1, grads.V1, grads.U2, grads.V2),
            fisher_diag=fisher_diag,
            lr=float(lr),
            gate_g=float(gate_g),
            beta_fisher=float(beta_fisher),
            max_frob_radius=float(max_frob_radius),
        )


def differentiable_inner_adapt(
    q_batch: Tensor,
    target_batch: Tensor,
    w1_tilde: Tensor,
    w2_tilde: Tensor,
    init_state: LoRAFastState,
    n_steps: int,
    lr: float | Tensor,
    fisher_diag: LoRAFastState | None = None,
    ref_state: LoRAFastState | None = None,
    gamma_ewc: float = 0.0,
    gamma_ref: float = 0.0,
    beta_fisher: float = 0.0,
    gate_g: float | Tensor = 1.0,
    max_frob_radius: float | None = None,
    ln_weight: Tensor | None = None,
    ln_bias: Tensor | None = None,
    ln_eps: float = _DEFAULT_LN_EPS,
) -> LoRAFastState:
    """Выполняет ``n_steps`` дифференцируемых аналитических шагов LoRA в FP32 для Этапа 2.

    Использует те же уравнения, что и ``analytic_ttt_grad`` + ``apply_preconditioned_lora_step``,
    сохраняя граф PyTorch для внешнего ``grad-of-grad`` по ``lr``, проекциям ключа и базе MLP.

    Args:
        q_batch: Ключи/запросы батча формы ``(B, d_model)``.
        target_batch: Целевые представления батча формы ``(B, d_model)``.
        w1_tilde: Скомпенсированная матрица слоя 1 формы ``(ttt_mlp_hidden, d_model)``.
        w2_tilde: Скомпенсированная матрица слоя 2 формы ``(d_model, ttt_mlp_hidden)``.
        init_state: Стартовое состояние быстрых весов ``LoRAFastState``.
        n_steps: Число внутренних шагов адаптации ``>= 0``.
        lr: Скорость обучения (скаляр ``float`` или дифференцируемый 0D ``Tensor``).
        fisher_diag: Необязательная диагональ Фишера ``F0``.
        ref_state: Необязательный якорь ``Theta_ref``.
        gamma_ewc: Коэффициент EWC-штрафа ``>= 0``.
        gamma_ref: Коэффициент якорения к ``ref_state`` ``>= 0``.
        beta_fisher: Коэффициент предобусловливателя Фишера ``>= 0``.
        gate_g: Вентиль пластичности (``float`` или ``Tensor``).
        max_frob_radius: Необязательный радиус проекции ``R_max > 0``.
        ln_weight: Необязательный ``weight`` слоя ``ttt_norm``.
        ln_bias: Необязательный ``bias`` слоя ``ttt_norm``.
        ln_eps: Параметр численной устойчивости ``LayerNorm``.

    Returns:
        Адаптированное FP32 состояние ``LoRAFastState`` с сохранённым графом autograd.
    """
    if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 0:
        raise ValueError(f"Параметр n_steps должен быть целым числом >= 0, получено: {n_steps!r}")
    _require_nonneg_finite("beta_fisher", beta_fisher)
    if max_frob_radius is not None:
        _require_pos_finite("max_frob_radius", max_frob_radius)

    if isinstance(lr, (int, float)) and not isinstance(lr, bool):
        _require_nonneg_finite("lr", float(lr))
    if isinstance(gate_g, (int, float)) and not isinstance(gate_g, bool):
        _require_nonneg_finite("gate_g", float(gate_g))

    with torch.amp.autocast(device_type=q_batch.device.type, enabled=False):
        lr_val: float | Tensor = lr.float() if isinstance(lr, Tensor) else float(lr)
        gate_val: float | Tensor = gate_g.float() if isinstance(gate_g, Tensor) else float(gate_g)
        state = init_state.clone()
        for _ in range(n_steps):
            _loss_t, grads = _compute_ttt_loss_and_grads_fp32(
                q_batch=q_batch,
                target_batch=target_batch,
                w1_tilde=w1_tilde,
                w2_tilde=w2_tilde,
                state=state,
                fisher_diag=fisher_diag,
                ref_state=ref_state,
                gamma_ewc=gamma_ewc,
                gamma_ref=gamma_ref,
                ln_weight=ln_weight,
                ln_bias=ln_bias,
                ln_eps=ln_eps,
            )
            state = _preconditioned_step_tensors(
                state=state,
                grads=grads,
                fisher_diag=fisher_diag,
                lr=lr_val,
                gate_g=gate_val,
                beta_fisher=beta_fisher,
                max_frob_radius=max_frob_radius,
            )
        return state


def _stable_sigmoid(x: float) -> float:
    """Численно устойчивая сигмоида без переполнения экспоненты на больших ``|x|``."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 709.0 else 1.0
    if x < -709.0:
        return 0.0
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def compute_plasticity_gate(
    mean_sqi: float,
    z_nll: float,
    prev_csd: float,
    sqi_thresh: float = 0.5,
    kappa_e: float = 1.5,
    z0: float = 1.5,
    theta_csd: float = 1.5,
    sigma_csd: float = 1.0,
) -> float:
    """Вычисляет асимметричный вентиль пластичности ``g_gate`` в диапазоне ``[0, 1]`` (§3.3).

    Замораживает онлайн-адаптацию при низком качестве сигнала (``mean_sqi < sqi_thresh``),
    неконечных метриках, росте ошибки прогноза ``z_nll`` или индекса ``prev_csd``.

    Args:
        mean_sqi: Среднее качество сигнала в батче.
        z_nll: Стандартизованный сюрприз ``z_NLL`` в батче.
        prev_csd: Значение композитного индекса ``CSD_{t-1}``.
        sqi_thresh: Минимальный порог качества сигнала.
        kappa_e: Крутизна сигмоидального подавления по ``z_nll`` (``>= 0``).
        z0: Смещение порога ошибки прогноза.
        theta_csd: Порог начала подавления по ``prev_csd``.
        sigma_csd: Ширина гауссова затухания по ``prev_csd`` (``> 0``).

    Returns:
        Коэффициент пластичности ``g_gate`` в ``[0.0, 1.0]``.
    """
    _require_nonneg_finite("kappa_e", kappa_e)
    _require_pos_finite("sigma_csd", sigma_csd)
    if not (math.isfinite(mean_sqi) and math.isfinite(z_nll) and math.isfinite(prev_csd)):
        return 0.0
    if mean_sqi < sqi_thresh:
        return 0.0

    err_term = _stable_sigmoid(-kappa_e * (z_nll - z0))
    excess = max(0.0, prev_csd - theta_csd)
    ratio = excess / sigma_csd
    # Отсечение до возведения в квадрат исключает OverflowError при экстремальных excess / sigma_csd.
    csd_term = math.exp(-0.5 * ratio * ratio) if ratio < _CSD_RATIO_CUTOFF else 0.0
    return min(1.0, max(0.0, err_term * csd_term))


class ElasticGatedTTTBlock(nn.Module):
    """Слой Elastic Gated TTT-MLP с Gradient-SVD Residual Init и канальным SwiGLU-миксером."""

    def __init__(self, cfg: ModelConfig) -> None:
        """Инициализирует медленные проекции, базовую GELU-MLP, SwiGLU и нулевые буферы базиса.

        Args:
            cfg: Конфигурация модели MedAITTT.
        """
        super().__init__()
        self.d_model = cfg.d_model
        self.ttt_mlp_hidden = cfg.ttt_mlp_hidden
        self.swiglu_hidden = cfg.swiglu_hidden
        self.lora_max_rank = cfg.lora_max_rank

        d = cfg.d_model
        h = cfg.ttt_mlp_hidden
        r = cfg.lora_max_rank

        self.norm_ttt = nn.LayerNorm(d, eps=_DEFAULT_LN_EPS)
        self.p_q = nn.Linear(d, d, bias=False)
        self.p_k = nn.Linear(d, d, bias=False)
        self.p_v = nn.Linear(d, d, bias=False)
        self.p_o = nn.Linear(d, d, bias=False)
        self.p_u = nn.Linear(EXO_DIM, d, bias=False)
        self.p_delta = nn.Linear(_DT_EMB_DIM, d, bias=False)

        self.w1_tilde = nn.Parameter(torch.empty(h, d))
        self.w2_tilde = nn.Parameter(torch.empty(d, h))
        nn.init.normal_(self.w1_tilde, mean=0.0, std=1.0 / math.sqrt(float(d)))
        nn.init.normal_(self.w2_tilde, mean=0.0, std=1.0 / math.sqrt(float(h)))
        self.ttt_norm = nn.LayerNorm(d, eps=_DEFAULT_LN_EPS)

        self.norm_ffn = nn.LayerNorm(d, eps=_DEFAULT_LN_EPS)
        self.swiglu_gate = nn.Linear(d, cfg.swiglu_hidden, bias=False)
        self.swiglu_up = nn.Linear(d, cfg.swiglu_hidden, bias=False)
        self.swiglu_down = nn.Linear(cfg.swiglu_hidden, d, bias=False)

        # Буферы SVD-базиса не входят в slow-оптимизатор и сохраняются в state_dict.
        self.register_buffer("u1_init", torch.zeros(h, r, dtype=torch.float32), persistent=True)
        self.register_buffer("v1_init", torch.zeros(d, r, dtype=torch.float32), persistent=True)
        self.register_buffer("u2_init", torch.zeros(d, r, dtype=torch.float32), persistent=True)
        self.register_buffer("v2_init", torch.zeros(h, r, dtype=torch.float32), persistent=True)

    def _apply(self, fn: Callable[[Tensor], Tensor], recurse: bool = True) -> ElasticGatedTTTBlock:
        """Сохраняет буферы ``u1_init..v2_init`` в FP32 при ``.half()`` / ``.to(dtype=...)``."""
        saved_fp32 = {
            name: self._buffers[name].detach().to(dtype=torch.float32)
            for name in _SVD_BUFFER_NAMES
            if self._buffers.get(name) is not None
        }
        result = super()._apply(fn, recurse=recurse)
        target_device = self.w1_tilde.device
        for name, orig in saved_fp32.items():
            # Переносим только устройство, исключая тихое усечение SVD-базиса до FP16.
            self._buffers[name] = orig.to(device=target_device, dtype=torch.float32)
        return result

    def install_gradient_svd_basis(
        self,
        u1_init: Tensor,
        v1_init: Tensor,
        u2_init: Tensor,
        v2_init: Tensor,
    ) -> None:
        """Устанавливает ненулевой SVD-базис и компенсирует базовые матрицы ``W_tilde``.

        Метод идемпотентен: перед вычитанием нового базиса восстанавливается исходная
        матрица ``W0 = W_tilde + U_old V_old^T``. Требует веса ``w1_tilde/w2_tilde`` в FP32/FP64.

        Args:
            u1_init: Базис ``U1`` формы ``(ttt_mlp_hidden, lora_max_rank)``.
            v1_init: Базис ``V1`` формы ``(d_model, lora_max_rank)``.
            u2_init: Базис ``U2`` формы ``(d_model, lora_max_rank)``.
            v2_init: Базис ``V2`` формы ``(ttt_mlp_hidden, lora_max_rank)``.

        Raises:
            ValueError: Если веса ``w1_tilde`` или ``w2_tilde`` приведены к низкой точности (например, FP16),
                формы не совпадают или базис содержит NaN/Inf.
        """
        if self.w1_tilde.dtype not in (torch.float32, torch.float64) or self.w2_tilde.dtype not in (
            torch.float32,
            torch.float64,
        ):
            raise ValueError(
                "install_gradient_svd_basis требует FP32/FP64 веса w1_tilde и w2_tilde, "
                f"получено: {self.w1_tilde.dtype}, {self.w2_tilde.dtype}"
            )
        _validate_lora_shapes(
            u1_init, v1_init, u2_init, v2_init, self.ttt_mlp_hidden, self.d_model, self.lora_max_rank
        )
        for name, tensor in (
            ("u1_init", u1_init),
            ("v1_init", v1_init),
            ("u2_init", u2_init),
            ("v2_init", v2_init),
        ):
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Базис {name} содержит неконечные значения (NaN/Inf).")

        device = self.w1_tilde.device
        with torch.no_grad():
            new_u1 = u1_init.detach().to(device=device, dtype=torch.float32)
            new_v1 = v1_init.detach().to(device=device, dtype=torch.float32)
            new_u2 = u2_init.detach().to(device=device, dtype=torch.float32)
            new_v2 = v2_init.detach().to(device=device, dtype=torch.float32)

            old_u1 = self.u1_init.to(device=device, dtype=torch.float32)
            old_v1 = self.v1_init.to(device=device, dtype=torch.float32)
            old_u2 = self.u2_init.to(device=device, dtype=torch.float32)
            old_v2 = self.v2_init.to(device=device, dtype=torch.float32)

            # Компенсация гарантирует тождественность forward при нулевом персональном смещении.
            w1_comp = self.w1_tilde.float() + old_u1 @ old_v1.t() - new_u1 @ new_v1.t()
            w2_comp = self.w2_tilde.float() + old_u2 @ old_v2.t() - new_u2 @ new_v2.t()
            self.w1_tilde.copy_(w1_comp.to(dtype=self.w1_tilde.dtype))
            self.w2_tilde.copy_(w2_comp.to(dtype=self.w2_tilde.dtype))

            self.register_buffer("u1_init", new_u1.clone(), persistent=True)
            self.register_buffer("v1_init", new_v1.clone(), persistent=True)
            self.register_buffer("u2_init", new_u2.clone(), persistent=True)
            self.register_buffer("v2_init", new_v2.clone(), persistent=True)

    def init_fast_state(self, active_rank: int | None = None) -> LoRAFastState:
        """Создаёт стартовое FP32 состояние быстрых весов LoRA с нулевым смещением от SVD-базиса.

        Args:
            active_rank: Активный ранг ``0 <= active_rank <= lora_max_rank`` (по умолчанию ``lora_max_rank``).

        Returns:
            Новый экземпляр ``LoRAFastState`` на устройстве блока в ``torch.float32``.
        """
        rank = self.lora_max_rank if active_rank is None else active_rank
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank <= self.lora_max_rank:
            raise ValueError(
                f"Параметр active_rank должен лежать в [0, {self.lora_max_rank}], получено: {rank!r}"
            )
        device = self.w1_tilde.device
        u1_i = self.u1_init.detach().to(device=device, dtype=torch.float32).clone()
        v1_i = self.v1_init.detach().to(device=device, dtype=torch.float32).clone()
        u2_i = self.u2_init.detach().to(device=device, dtype=torch.float32).clone()
        v2_i = self.v2_init.detach().to(device=device, dtype=torch.float32).clone()
        return LoRAFastState(
            U1=u1_i.clone(),
            V1=v1_i.clone(),
            U2=u2_i.clone(),
            V2=v2_i.clone(),
            U1_init=u1_i,
            V1_init=v1_i,
            U2_init=u2_i,
            V2_init=v2_i,
            active_rank=rank,
        )

    def forward_with_state(
        self,
        h_in: Tensor,
        fast_state: LoRAFastState,
        force_fp32: bool = False,
    ) -> Tensor:
        """Выполняет прямой проход блока с заданным состоянием быстрых весов LoRA.

        Быстрая часть ``f_TTT`` всегда вычисляется строго в FP32. При ``force_fp32=True``
        все медленные проекции также идут на FP32-копиях весов вне ``autocast``, что
        сохраняет точность конечно-разностного ``Phi_ref`` при ``eps = 1e-3``.

        Args:
            h_in: Входной тензор формы ``(B, L, d_model)`` или ``(B, d_model)``.
            fast_state: Состояние быстрых весов ``LoRAFastState``.
            force_fp32: Принудительный FP32 расчёт всех проекций и SwiGLU.

        Returns:
            Тензор выхода той же формы, что ``h_in``.
        """
        if h_in.ndim not in (2, 3) or int(h_in.shape[-1]) != self.d_model:
            raise ValueError(
                f"Ожидалась форма h_in (B, d_model) или (B, L, {self.d_model}), получено: {tuple(h_in.shape)}"
            )
        if int(fast_state.V1.shape[0]) != self.d_model or int(fast_state.U1.shape[0]) != self.ttt_mlp_hidden:
            raise ValueError("Формы fast_state не совпадают с размерностями ElasticGatedTTTBlock.")

        if force_fp32:
            with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
                h_f = h_in.float()
                q = _linear_op(_layer_norm_op(h_f, self.norm_ttt, True), self.p_q, True)
                ttt_out, *_rest = _ttt_forward_fp32(
                    q,
                    self.w1_tilde.float(),
                    self.w2_tilde.float(),
                    fast_state,
                    self.ttt_norm.weight.float(),
                    self.ttt_norm.bias.float(),
                    self.ttt_norm.eps,
                )
                h_mid = h_f + _linear_op(ttt_out, self.p_o, True)
                h_ffn = _layer_norm_op(h_mid, self.norm_ffn, True)
                ffn_act = F.silu(_linear_op(h_ffn, self.swiglu_gate, True)) * _linear_op(
                    h_ffn, self.swiglu_up, True
                )
                return h_mid + _linear_op(ffn_act, self.swiglu_down, True)

        h_norm = _layer_norm_op(h_in, self.norm_ttt, False)
        q = _linear_op(h_norm, self.p_q, False)
        with torch.amp.autocast(device_type=h_in.device.type, enabled=False):
            ttt_out_fp32, *_rest = _ttt_forward_fp32(
                q.float(),
                self.w1_tilde.float(),
                self.w2_tilde.float(),
                fast_state,
                self.ttt_norm.weight.float(),
                self.ttt_norm.bias.float(),
                self.ttt_norm.eps,
            )
        ttt_cast = (
            ttt_out_fp32.clamp(-65500.0, 65500.0).to(dtype=q.dtype)
            if q.dtype == torch.float16
            else ttt_out_fp32.to(dtype=q.dtype)
        )
        h_mid = h_in + _linear_op(ttt_cast, self.p_o, False)
        h_ffn = _layer_norm_op(h_mid, self.norm_ffn, False)
        ffn_act = F.silu(_linear_op(h_ffn, self.swiglu_gate, False)) * _linear_op(h_ffn, self.swiglu_up, False)
        return h_mid + _linear_op(ffn_act, self.swiglu_down, False)

    def compute_key_and_target(
        self,
        h_curr: Tensor,
        h_next: Tensor,
        u_exo_next: Tensor,
        dt_next: Tensor,
        force_fp32: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Строит ключ ``k_k`` с учётом ``u_exo_{k+1}``, ``dt_{k+1}`` и цель ``sg(P_V h_{k+1})``.

        Args:
            h_curr: Скрытые состояния текущего шага формы ``(..., d_model)``.
            h_next: Скрытые состояния следующего шага той же формы, что ``h_curr``.
            u_exo_next: Экзогенный вектор следующего шага формы ``(..., 12)``.
            dt_next: Интервал времени до следующего шага формы ``(...)`` или ``(..., 1)``.
            force_fp32: Выполнять проекции строго в FP32 вне ``autocast``.

        Returns:
            Кортеж ``(key, target)`` формы ``(..., d_model)``; ``target`` отсоединена от графа.
        """
        if h_curr.shape != h_next.shape or int(h_curr.shape[-1]) != self.d_model:
            raise ValueError(
                f"Ожидались согласованные формы h_curr/h_next (..., {self.d_model}), "
                f"получено: {tuple(h_curr.shape)} и {tuple(h_next.shape)}"
            )
        lead_shape = tuple(int(dim) for dim in h_curr.shape[:-1])
        if tuple(u_exo_next.shape) != (*lead_shape, EXO_DIM):
            raise ValueError(
                f"Ожидалась форма u_exo_next {(*lead_shape, EXO_DIM)}, получено: {tuple(u_exo_next.shape)}"
            )
        dt_clean = _normalize_dt_tensor(dt_next, lead_shape)
        with torch.amp.autocast(device_type=h_curr.device.type, enabled=False):
            u_clean = compress_physical_fp32(
                torch.nan_to_num(u_exo_next.float(), nan=0.0, posinf=0.0, neginf=0.0),
                EXO_PHYSICAL_THRESHOLD,
            )
            dt_emb = _encode_log_dt(dt_clean)
            if force_fp32:
                h_c_norm = _layer_norm_op(h_curr.float(), self.norm_ttt, True)
                h_n_norm = _layer_norm_op(h_next.float(), self.norm_ttt, True)
                key = (
                    _linear_op(h_c_norm, self.p_k, True)
                    + _linear_op(u_clean, self.p_u, True)
                    + _linear_op(dt_emb, self.p_delta, True)
                )
                target = _linear_op(h_n_norm, self.p_v, True).detach()
                return key, target

        h_c_norm = _layer_norm_op(h_curr, self.norm_ttt, False)
        h_n_norm = _layer_norm_op(h_next, self.norm_ttt, False)
        key = (
            _linear_op(h_c_norm, self.p_k, False)
            + _linear_op(u_clean.to(dtype=h_c_norm.dtype), self.p_u, False)
            + _linear_op(dt_emb.to(dtype=h_c_norm.dtype), self.p_delta, False)
        )
        target = _linear_op(h_n_norm, self.p_v, False).detach()
        return key, target
