"""Вещественный 2x2 ZOH Bio-SSM с параллельным ассоциативным сканом и O(1) шагом."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as _activation_checkpoint

from medaittt.config import ModelConfig
from medaittt.model.frontend import EXO_PHYSICAL_THRESHOLD, compress_physical_fp32
from medaittt.shards.schema import EXO_DIM

_TAYLOR_THRESHOLD: float = 1e-2
_TAYLOR_THRESHOLD_SQ: float = _TAYLOR_THRESHOLD * _TAYLOR_THRESHOLD
_SMALL_ANGLE_LIMIT: float = 0.2
_SSM_TIME_CHUNK: int = 128


def _can_checkpoint(module: nn.Module, *tensors: Tensor) -> bool:
    """Определяет, можно ли безопасно применить gradient checkpointing к модулю."""
    if not torch.is_grad_enabled():
        return False
    if getattr(module, "_disable_activation_checkpointing", False):
        return False
    if any(t.requires_grad for t in tensors):
        return True
    return any(param.requires_grad for param in module.parameters())


def _complex_mul_pair(ar: Tensor, ai: Tensor, br: Tensor, bi: Tensor) -> tuple[Tensor, Tensor]:
    """Перемножает две пары (re, im) за 4 вещественных умножения."""
    return ar * br - ai * bi, ar * bi + ai * br


def _linear_fp32(x: Tensor, layer: nn.Linear) -> Tensor:
    """Применяет линейный слой строго в FP32 без мутации весов модели."""
    bias = None if layer.bias is None else layer.bias.float()
    return F.linear(x, layer.weight.float(), bias)


def _layer_norm_fp32(x: Tensor, layer: nn.LayerNorm) -> Tensor:
    """Применяет LayerNorm строго в FP32 без мутации весов модели."""
    weight = None if layer.weight is None else layer.weight.float()
    bias = None if layer.bias is None else layer.bias.float()
    return F.layer_norm(x, layer.normalized_shape, weight, bias, layer.eps)


def _inverse_softplus(target: Tensor) -> Tensor:
    """Численно устойчивый обратный softplus для положительных целевых значений."""
    safe = target.clamp_min(1e-12)
    return torch.where(safe < 20.0, safe + torch.log(-torch.expm1(-safe)), safe)


def _zoh_taylor_4th(alpha: Tensor, omega: Tensor, dt: Tensor) -> tuple[Tensor, Tensor]:
    """Вычисляет ``(exp(z) - 1) / z * dt`` рядом Тейлора 4-го порядка по схеме Горнера."""
    zr = -alpha * dt
    zi = omega * dt
    pr = (1.0 / 24.0) + zr * (1.0 / 120.0)
    pi = zi * (1.0 / 120.0)
    for coeff in (1.0 / 6.0, 1.0 / 2.0, 1.0):
        pr, pi = _complex_mul_pair(zr, zi, pr, pi)
        pr = pr + coeff
    return dt * pr, dt * pi


def _zoh_qi_small_angle(
    alpha_s: Tensor,
    omega_s: Tensor,
    dt_s: Tensor,
    decay_s: Tensor,
    theta_s: Tensor,
    om_eu: Tensor,
    r2_s: Tensor,
) -> Tensor:
    """Вычисляет ``qi`` при малых ``u`` и ``|theta|`` без сокращения членов порядка ``u * theta``."""
    u = alpha_s * dt_s
    u2 = u * u
    th2 = theta_s * theta_s
    # Точные ряды для (1 - exp(-u) - u) и (theta - sin(theta)) исключают потерю знаков.
    om_eu_minus_u = -u2 * (
        0.5 + u * (-1.0 / 6.0 + u * (1.0 / 24.0 + u * (-1.0 / 120.0 + u / 720.0)))
    )
    th_minus_sin = (theta_s * th2) * (1.0 / 6.0 - th2 * (1.0 / 120.0 - th2 / 5040.0))
    qi_num = (
        theta_s * om_eu_minus_u + u * decay_s * th_minus_sin + u * theta_s * om_eu
    ) / dt_s + 2.0 * omega_s * decay_s * torch.sin(0.5 * theta_s).square()
    return qi_num / r2_s


def zoh_discretize_2x2(
    alpha: Tensor,
    omega: Tensor,
    dt_sec: Tensor,
    B_vec: Tensor,
    G_u: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Выполняет точную ZOH-дискретизацию 2x2 осциллятора строго в FP32.

    Для матрицы ``A = [[-alpha, -omega], [omega, -alpha]]`` вычисляется переход
    ``A_bar = [[a, -b], [b, a]]`` и интегральный вход ``rhs = B_bar * (B_vec + G_u)``.
    При ``dt * sqrt(alpha^2 + omega^2) < 1e-2`` используется ряд Тейлора 4-го порядка.

    Args:
        alpha: Скорость затухания ``>= 0`` формы ``(...)``.
        omega: Угловая частота формы ``(...)``.
        dt_sec: Шаг времени в секундах ``>= 0`` (broadcasting с ``alpha``).
        B_vec: Информационный вход моды формы ``(..., 2)``.
        G_u: Экзогенный вход моды формы ``(..., 2)``.

    Returns:
        Кортеж ``(a, b, rhs)`` в ``torch.float32``: ``a, b`` формы ``(...)``, ``rhs`` формы ``(..., 2)``.

    Raises:
        ValueError: Если последняя размерность ``B_vec`` или ``G_u`` не равна 2.
    """
    if B_vec.shape[-1] != 2 or G_u.shape[-1] != 2:
        raise ValueError(
            f"Входы B_vec и G_u должны иметь последнюю размерность 2, "
            f"получено: {tuple(B_vec.shape)} и {tuple(G_u.shape)}"
        )
    device_type = alpha.device.type
    # Отключаем autocast, чтобы экспоненты и Taylor-переключение всегда шли в FP32.
    with torch.amp.autocast(device_type=device_type, enabled=False):
        alpha_f = torch.nan_to_num(alpha.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        omega_f = torch.nan_to_num(omega.float(), nan=0.0, posinf=0.0, neginf=0.0)
        dt_f = torch.nan_to_num(dt_sec.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        alpha_b, omega_b, dt_b = torch.broadcast_tensors(alpha_f, omega_f, dt_f)

        u_sum = torch.nan_to_num(B_vec.float(), nan=0.0, posinf=0.0, neginf=0.0) + torch.nan_to_num(
            G_u.float(), nan=0.0, posinf=0.0, neginf=0.0
        )

        # Проверка квадрата порога исключает особенность производной sqrt(0) при backward.
        r2 = alpha_b * alpha_b + omega_b * omega_b
        small = (dt_b * dt_b * r2) < _TAYLOR_THRESHOLD_SQ

        decay = torch.exp(-(alpha_b * dt_b))
        theta = omega_b * dt_b
        a = decay * torch.cos(theta)
        b = decay * torch.sin(theta)

        # Подмена аргументов в неактивной ветке исключает 0/0 в градиенте exact-формулы.
        alpha_s = torch.where(small, torch.ones_like(alpha_b), alpha_b)
        omega_s = torch.where(small, torch.zeros_like(omega_b), omega_b)
        dt_s = torch.where(small, torch.ones_like(dt_b), dt_b)
        u_s = alpha_s * dt_s
        theta_s = omega_s * dt_s
        decay_s = torch.exp(-u_s)
        b_s = decay_s * torch.sin(theta_s)
        r2_s = alpha_s * alpha_s + omega_s * omega_s
        om_eu = -torch.expm1(-u_s)
        # Представление 1 - exp(-u)*cos(th) через expm1 и sin^2(th/2) исключает потерю точности.
        one_minus_a = om_eu + 2.0 * decay_s * torch.sin(0.5 * theta_s).square()
        qr_exact = (alpha_s * one_minus_a + omega_s * b_s) / r2_s
        qi_direct = (omega_s * one_minus_a - alpha_s * b_s) / r2_s

        small_ang = (~small) & (u_s < _SMALL_ANGLE_LIMIT) & (theta_s.abs() < _SMALL_ANGLE_LIMIT)
        qi_small = _zoh_qi_small_angle(alpha_s, omega_s, dt_s, decay_s, theta_s, om_eu, r2_s)
        qi_exact = torch.where(small_ang, qi_small, qi_direct)

        qr_taylor, qi_taylor = _zoh_taylor_4th(alpha_b, omega_b, dt_b)
        qr = torch.where(small, qr_taylor, qr_exact)
        qi = torch.where(small, qi_taylor, qi_exact)

        rhs_re, rhs_im = _complex_mul_pair(qr, qi, u_sum[..., 0], u_sum[..., 1])
        rhs = torch.stack((rhs_re, rhs_im), dim=-1)
        return a, b, rhs


def _scan_affine_2x2(a: Tensor, b: Tensor, rhs: Tensor, h0: Tensor | None) -> Tensor:
    """Выполняет скан Hillis-Steele без autograd-графа за ``ceil(log2 L)`` шагов."""
    a_cur = a
    b_cur = b
    rhs_cur = rhs
    seq_len = int(a_cur.shape[1])
    step = 1
    while step < seq_len:
        a_prev, b_prev = a_cur[:, :-step], b_cur[:, :-step]
        a_next, b_next = a_cur[:, step:], b_cur[:, step:]
        r_prev, r_next = rhs_cur[:, :-step], rhs_cur[:, step:]

        a_comb, b_comb = _complex_mul_pair(a_next, b_next, a_prev, b_prev)
        r_re, r_im = _complex_mul_pair(a_next, b_next, r_prev[..., 0], r_prev[..., 1])
        r_comb = torch.stack((r_re + r_next[..., 0], r_im + r_next[..., 1]), dim=-1)

        a_cur = torch.cat((a_cur[:, :step], a_comb), dim=1)
        b_cur = torch.cat((b_cur[:, :step], b_comb), dim=1)
        rhs_cur = torch.cat((rhs_cur[:, :step], r_comb), dim=1)
        step *= 2

    if h0 is None:
        return rhs_cur
    h0_u = h0.unsqueeze(1)
    h_re, h_im = _complex_mul_pair(a_cur, b_cur, h0_u[..., 0], h0_u[..., 1])
    return torch.stack((h_re + rhs_cur[..., 0], h_im + rhs_cur[..., 1]), dim=-1)


class _ParallelScan2x2Fn(torch.autograd.Function):
    """Автоград-функция 2x2 скана с памятью O(L) вместо O(L log L)."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        a: Tensor,
        b: Tensor,
        rhs: Tensor,
        h0: Tensor | None,
    ) -> Tensor:
        """Прямой проход: сохраняет только входы переходов и итоговую траекторию."""
        h_out = _scan_affine_2x2(a, b, rhs, h0)
        has_h0 = h0 is not None
        ctx.has_h0 = has_h0
        h0_saved = h0 if h0 is not None else a.new_empty(0)
        ctx.save_for_backward(a, b, h_out, h0_saved)
        return h_out

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx,
        grad_h: Tensor,
    ) -> tuple[Tensor | None, Tensor | None, Tensor | None, Tensor | None]:
        """Обратный проход: сопряжённый параллельный скан справа налево."""
        a, b, h_out, h0_saved = ctx.saved_tensors
        has_h0 = bool(ctx.has_h0)
        seq_len = int(a.shape[1])
        if seq_len == 0:
            grad_a = a.new_empty(a.shape) if ctx.needs_input_grad[0] else None
            grad_b = b.new_empty(b.shape) if ctx.needs_input_grad[1] else None
            grad_rhs = grad_h.new_empty(grad_h.shape) if ctx.needs_input_grad[2] else None
            grad_h0 = torch.zeros_like(h0_saved) if (has_h0 and ctx.needs_input_grad[3]) else None
            return grad_a, grad_b, grad_rhs, grad_h0

        # Сопряжённая система: g_k = grad_h_k + A_{k+1}^T g_{k+1}, где A^T = (a, -b).
        zero_lead = a.new_zeros((a.shape[0], 1, *a.shape[2:]))
        if seq_len > 1:
            a_rev = torch.cat((zero_lead, torch.flip(a[:, 1:], dims=(1,))), dim=1)
            b_rev = torch.cat((zero_lead, -torch.flip(b[:, 1:], dims=(1,))), dim=1)
        else:
            a_rev = zero_lead
            b_rev = zero_lead
        g_rev = _scan_affine_2x2(a_rev, b_rev, torch.flip(grad_h.contiguous(), dims=(1,)), h0=None)
        g = torch.flip(g_rev, dims=(1,))

        grad_a: Tensor | None = None
        grad_b: Tensor | None = None
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            first_prev = (
                h0_saved.unsqueeze(1)
                if has_h0
                else h_out.new_zeros((h_out.shape[0], 1, *h_out.shape[2:]))
            )
            h_prev = torch.cat((first_prev, h_out[:, :-1]), dim=1) if seq_len > 1 else first_prev
            g_re, g_im = g[..., 0], g[..., 1]
            hp_re, hp_im = h_prev[..., 0], h_prev[..., 1]
            if ctx.needs_input_grad[0]:
                grad_a = g_re * hp_re + g_im * hp_im
            if ctx.needs_input_grad[1]:
                grad_b = -g_re * hp_im + g_im * hp_re

        grad_rhs = g if ctx.needs_input_grad[2] else None
        grad_h0: Tensor | None = None
        if has_h0 and ctx.needs_input_grad[3]:
            h0_re, h0_im = _complex_mul_pair(a[:, 0], -b[:, 0], g[:, 0, ..., 0], g[:, 0, ..., 1])
            grad_h0 = torch.stack((h0_re, h0_im), dim=-1)
        return grad_a, grad_b, grad_rhs, grad_h0


def parallel_scan_2x2(
    a: Tensor,
    b: Tensor,
    rhs: Tensor,
    h0: Tensor | None = None,
) -> Tensor:
    """Выполняет ассоциативный префиксный скан 2x2 систем за ``ceil(log2 L)`` шагов с памятью O(L).

    Внутри ``autocast(float16/bfloat16)`` принудительно работает в ``torch.float32``;
    при явной передаче ``torch.float64`` сохраняет двойную точность (для ``gradcheck``).

    Args:
        a: Косинусная диагональ матрицы перехода формы ``(B, L, ...)``.
        b: Синусная внедиагональная часть матрицы перехода формы ``(B, L, ...)``.
        rhs: Дискретизованный входной сдвиг формы ``(B, L, ..., 2)``.
        h0: Необязательное начальное состояние формы ``(B, ..., 2)``.

    Returns:
        Траектория скрытых состояний формы ``(B, L, ..., 2)``.

    Raises:
        ValueError: Если формы ``a``, ``b``, ``rhs`` или ``h0`` не согласованы.
    """
    if a.ndim < 2 or a.shape != b.shape or rhs.shape[-1] != 2 or rhs.shape[:-1] != a.shape:
        raise ValueError(
            f"Несогласованные формы для скана: a={tuple(a.shape)}, b={tuple(b.shape)}, rhs={tuple(rhs.shape)}"
        )
    if h0 is not None:
        expected_h0 = (a.shape[0], *a.shape[2:], 2)
        if tuple(h0.shape) != expected_h0:
            raise ValueError(f"Ожидалась форма h0 {expected_h0}, получено: {tuple(h0.shape)}")

    has_f64 = (
        a.dtype == torch.float64
        or b.dtype == torch.float64
        or rhs.dtype == torch.float64
        or (h0 is not None and h0.dtype == torch.float64)
    )
    target_dtype = torch.float64 if has_f64 else torch.float32
    device_type = a.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        a_t = a.to(dtype=target_dtype).contiguous()
        b_t = b.to(dtype=target_dtype).contiguous()
        rhs_t = rhs.to(dtype=target_dtype).contiguous()
        h0_t = None if h0 is None else h0.to(dtype=target_dtype).contiguous()
        return _ParallelScan2x2Fn.apply(a_t, b_t, rhs_t, h0_t)


def _normalize_scalar_tensor(values: Tensor, lead_shape: tuple[int, ...], name: str) -> Tensor:
    """Приводит скалярный тензор времени/маски к форме ``lead_shape``."""
    if tuple(values.shape) == lead_shape:
        return values
    if tuple(values.shape) == (*lead_shape, 1):
        return values.squeeze(-1)
    raise ValueError(
        f"Ожидалась форма {name} {lead_shape} или {(*lead_shape, 1)}, получено: {tuple(values.shape)}"
    )


class BioSSMBlock(nn.Module):
    """Непрерывный селективный слой 2x2 Bio-SSM с канально-модовой факторизацией."""

    ALPHA_MIN: float = 1e-6
    TAU_MIN_SEC: float = 30.0
    TAU_MAX_SEC: float = 259200.0

    def __init__(self, cfg: ModelConfig) -> None:
        """Инициализирует проекции и лог-равномерные шкалы времени ``b_alpha``.

        Args:
            cfg: Конфигурация модели MedAITTT.
        """
        super().__init__()
        self.d_model = cfg.d_model
        self.inner_dim = cfg.d_model * cfg.ssm_expand
        self.n_modes = cfg.n_modes

        self.norm = nn.LayerNorm(cfg.d_model)
        self.in_proj = nn.Linear(cfg.d_model, 2 * self.inner_dim)
        self.ch_mod = nn.Linear(cfg.d_model, self.inner_dim)
        self.mode_proj = nn.Linear(cfg.d_model, 6 * self.n_modes)
        # Отсутствие bias гарантирует нулевой экзогенный сдвиг при u_exo = 0 и m_obs = 0.
        self.exo_proj = nn.Linear(EXO_DIM, 2 * self.inner_dim, bias=False)
        self.exo_mode_weight = nn.Parameter(torch.full((self.n_modes, 2), 0.5))

        log_taus = torch.linspace(
            math.log(self.TAU_MIN_SEC),
            math.log(self.TAU_MAX_SEC),
            self.n_modes,
            dtype=torch.float32,
        )
        alpha_init = torch.exp(-log_taus)
        # Фиксированный масштаб мод предотвращает схлопывание селективной omega при alpha -> 0+.
        self.register_buffer("alpha_init", alpha_init.clone(), persistent=False)
        self.b_alpha = nn.Parameter(_inverse_softplus((alpha_init - self.ALPHA_MIN).clamp_min(1e-8)))
        self.b_omega = nn.Parameter(0.1 * alpha_init)

        self.skip_d = nn.Parameter(torch.ones(self.inner_dim))
        self.out_proj = nn.Linear(self.inner_dim, cfg.d_model)

    def _project_inputs(self, x: Tensor, force_fp32: bool = False) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Проецирует вход ``x`` в канальные активации, вентиль, модулятор и модовые параметры."""
        if force_fp32:
            x_norm = _layer_norm_fp32(x.float(), self.norm)
            u_raw, gate_raw = _linear_fp32(x_norm, self.in_proj).chunk(2, dim=-1)
            ch_s = _linear_fp32(x_norm, self.ch_mod)
            mode_raw = _linear_fp32(x_norm, self.mode_proj).view(*x_norm.shape[:-1], self.n_modes, 6)
        else:
            x_norm = self.norm(x)
            u_raw, gate_raw = self.in_proj(x_norm).chunk(2, dim=-1)
            ch_s = self.ch_mod(x_norm)
            mode_raw = self.mode_proj(x_norm).view(*x_norm.shape[:-1], self.n_modes, 6)
        u_act = F.silu(u_raw)
        gate = F.silu(gate_raw)
        return u_act, gate, ch_s, mode_raw

    def _build_ssm_params(
        self,
        u_act: Tensor,
        ch_s: Tensor,
        mode_raw: Tensor,
        m_obs: Tensor,
        u_exo: Tensor,
        force_fp32: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Собирает ``(alpha, omega, B_eff, G_eff, c_re, c_im)`` в FP32."""
        u_f = u_act.float()
        ch_f = ch_s.float()
        mode_f = mode_raw.float()
        raw_alpha, raw_omega, raw_b_re, raw_b_im, raw_c_re, raw_c_im = mode_f.unbind(dim=-1)

        # Ограничение tanh сохраняет стартовые лог-равномерные шкалы b_alpha без взрыва каналов.
        alpha = (
            F.softplus(
                raw_alpha.unsqueeze(-2) + 0.5 * torch.tanh(ch_f).unsqueeze(-1) + self.b_alpha.float()
            )
            + self.ALPHA_MIN
        )
        # Фиксированный масштаб alpha_init не схлопывает частоту при бифуркации Хопфа (alpha -> 0+).
        omega = self.alpha_init.float() * raw_omega.unsqueeze(-2) + self.b_omega.float()

        m_obs_clean = torch.nan_to_num(m_obs.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        u_masked = u_f * m_obs_clean.unsqueeze(-1)
        b_re = u_masked.unsqueeze(-1) * raw_b_re.unsqueeze(-2)
        b_im = u_masked.unsqueeze(-1) * raw_b_im.unsqueeze(-2)
        b_raw = torch.stack((b_re, b_im), dim=-1)

        u_exo_clean = compress_physical_fp32(
            torch.nan_to_num(u_exo.float(), nan=0.0, posinf=0.0, neginf=0.0),
            EXO_PHYSICAL_THRESHOLD,
        )
        # Всегда считаем exo_proj в FP32, чтобы исключить усечение u_exo до half на FP16-весах.
        exo_ch = _linear_fp32(u_exo_clean, self.exo_proj)
        exo_ch = exo_ch.view(*u_exo_clean.shape[:-1], self.inner_dim, 2)
        g_raw = exo_ch.unsqueeze(-2) * self.exo_mode_weight.float()

        # Умножение на alpha нормирует DC-усиление ZOH к O(1) при произвольных tau и dt.
        alpha_scale = alpha.unsqueeze(-1)
        return alpha, omega, alpha_scale * b_raw, alpha_scale * g_raw, raw_c_re, raw_c_im

    def _readout(
        self,
        u_act: Tensor,
        gate: Tensor,
        c_re: Tensor,
        c_im: Tensor,
        h_curr: Tensor,
        force_fp32: bool = False,
    ) -> Tensor:
        """Считывает выход ``y`` из текущего скрытого состояния и входных активаций в FP32."""
        # Произведение (state_out + skip_d * u_act) * gate легко превышает FP16 max; out_proj идёт в FP32.
        with torch.amp.autocast(device_type=u_act.device.type, enabled=False):
            h_f = h_curr.float()
            state_out = (c_re.unsqueeze(-2) * h_f[..., 0] + c_im.unsqueeze(-2) * h_f[..., 1]).sum(dim=-1)
            y_ch = (state_out + self.skip_d.float() * u_act.float()) * gate.float()
            return _linear_fp32(y_ch, self.out_proj)

    def _discretize_slice(
        self,
        u_c: Tensor,
        ch_c: Tensor,
        mode_c: Tensor,
        dt_c: Tensor,
        m_c: Tensor,
        exo_c: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Дискретизирует один временной срез ``(B, C, ...)`` строго в FP32."""
        with torch.amp.autocast(device_type=u_c.device.type, enabled=False):
            alpha, omega, b_eff, g_eff, _c_re, _c_im = self._build_ssm_params(
                u_c, ch_c, mode_c, m_c, exo_c
            )
            dt_bc = dt_c.float().unsqueeze(-1).unsqueeze(-1)
            a, b, rhs = zoh_discretize_2x2(alpha, omega, dt_bc, b_eff, g_eff)
            alpha_min = alpha.amin(dim=(-2, -1))
            return a, b, rhs, alpha_min

    def _discretize_chunked(
        self,
        u_act: Tensor,
        ch_s: Tensor,
        mode_raw: Tensor,
        dt_clean: Tensor,
        m_obs_clean: Tensor,
        u_exo: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Выполняет ZOH-дискретизацию чанками по ``_SSM_TIME_CHUNK``, исключая всплеск VRAM."""
        seq_len = int(u_act.shape[1])
        if seq_len == 0:
            return self._discretize_slice(u_act, ch_s, mode_raw, dt_clean, m_obs_clean, u_exo)
        use_ckpt = _can_checkpoint(self, u_act, ch_s, mode_raw, dt_clean, m_obs_clean, u_exo)
        a_list: list[Tensor] = []
        b_list: list[Tensor] = []
        rhs_list: list[Tensor] = []
        amin_list: list[Tensor] = []
        for start in range(0, seq_len, _SSM_TIME_CHUNK):
            end = start + _SSM_TIME_CHUNK
            args = (
                u_act[:, start:end],
                ch_s[:, start:end],
                mode_raw[:, start:end],
                dt_clean[:, start:end],
                m_obs_clean[:, start:end],
                u_exo[:, start:end],
            )
            if use_ckpt:
                a_c, b_c, rhs_c, amin_c = _activation_checkpoint(
                    self._discretize_slice, *args, use_reentrant=False
                )
            else:
                a_c, b_c, rhs_c, amin_c = self._discretize_slice(*args)
            a_list.append(a_c)
            b_list.append(b_c)
            rhs_list.append(rhs_c)
            amin_list.append(amin_c)
        if len(a_list) == 1:
            return a_list[0], b_list[0], rhs_list[0], amin_list[0]
        return (
            torch.cat(a_list, dim=1),
            torch.cat(b_list, dim=1),
            torch.cat(rhs_list, dim=1),
            torch.cat(amin_list, dim=1),
        )

    def _readout_chunked(
        self,
        u_act: Tensor,
        gate: Tensor,
        c_re: Tensor,
        c_im: Tensor,
        h_seq: Tensor,
    ) -> Tensor:
        """Считывает выход из ``h_seq`` чанками по ``_SSM_TIME_CHUNK`` без удержания ``(B, L, D, M)``."""
        seq_len = int(u_act.shape[1])
        if seq_len == 0:
            return self._readout(u_act, gate, c_re, c_im, h_seq)
        use_ckpt = _can_checkpoint(self, u_act, gate, c_re, c_im, h_seq)
        y_list: list[Tensor] = []
        for start in range(0, seq_len, _SSM_TIME_CHUNK):
            end = start + _SSM_TIME_CHUNK
            args = (
                u_act[:, start:end],
                gate[:, start:end],
                c_re[:, start:end],
                c_im[:, start:end],
                h_seq[:, start:end],
            )
            if use_ckpt:
                y_c = _activation_checkpoint(self._readout, *args, use_reentrant=False)
            else:
                y_c = self._readout(*args)
            y_list.append(y_c)
        return y_list[0] if len(y_list) == 1 else torch.cat(y_list, dim=1)

    def _forward_sequence_impl(
        self,
        x: Tensor,
        dt_clean: Tensor,
        m_obs_clean: Tensor,
        u_exo: Tensor,
        h0: Tensor | None,
        return_h_seq: bool,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Внутренняя реализация параллельного прохода с чанкованием ZOH и readout."""
        u_act, gate, ch_s, mode_raw = self._project_inputs(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            a, b, rhs, alpha_min_seq = self._discretize_chunked(
                u_act, ch_s, mode_raw, dt_clean, m_obs_clean, u_exo
            )
            h_seq = parallel_scan_2x2(a, b, rhs, h0=h0)
            c_re = mode_raw[..., 4].float()
            c_im = mode_raw[..., 5].float()
        y_seq = self._readout_chunked(u_act, gate, c_re, c_im, h_seq)
        h_out = h_seq if (return_h_seq or h_seq.shape[1] == 0) else h_seq[:, -1]
        return y_seq, h_out, alpha_min_seq

    def forward_sequence(
        self,
        x: Tensor,
        dt_sec: Tensor,
        m_obs: Tensor,
        u_exo: Tensor,
        h0: Tensor | None = None,
        return_h_seq: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Прогоняет последовательность через параллельный 2x2 ZOH-скан.

        Args:
            x: Входы слоя формы ``(B, L, d_model)``.
            dt_sec: Интервалы времени формы ``(B, L)`` или ``(B, L, 1)``.
            m_obs: Маска качества наблюдения формы ``(B, L)`` или ``(B, L, 1)``.
            u_exo: Экзогенный контекст формы ``(B, L, 12)``.
            h0: Необязательное начальное состояние формы ``(B, D, M, 2)``.
            return_h_seq: Если ``True``, возвращает всю траекторию ``h_seq``; иначе ``h_last``.

        Returns:
            Кортеж ``(y_seq, h_out, alpha_min_seq)`` с формами ``(B, L, d_model)``,
            ``(B, L, D, M, 2)`` (или ``(B, D, M, 2)`` при ``return_h_seq=False``) и ``(B, L)``.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Ожидалась форма x (B, L, {self.d_model}), получено: {tuple(x.shape)}"
            )
        lead_shape = (int(x.shape[0]), int(x.shape[1]))
        dt_clean = _normalize_scalar_tensor(dt_sec, lead_shape, "dt_sec")
        m_obs_clean = _normalize_scalar_tensor(m_obs, lead_shape, "m_obs")

        # При return_h_seq=False сохраняем на границах слоя только (x, dt, m_obs, u_exo).
        if not return_h_seq and int(x.shape[1]) > 0 and _can_checkpoint(self, x, dt_clean, m_obs_clean, u_exo):
            def _ckpt_fn(x_in: Tensor, dt_in: Tensor, m_in: Tensor, exo_in: Tensor) -> tuple[Tensor, Tensor, Tensor]:
                return self._forward_sequence_impl(x_in, dt_in, m_in, exo_in, h0=h0, return_h_seq=False)

            return _activation_checkpoint(_ckpt_fn, x, dt_clean, m_obs_clean, u_exo, use_reentrant=False)
        return self._forward_sequence_impl(x, dt_clean, m_obs_clean, u_exo, h0=h0, return_h_seq=return_h_seq)

    def step(
        self,
        x_t: Tensor,
        dt_t: Tensor,
        m_obs_t: Tensor,
        u_exo_t: Tensor,
        h_prev: Tensor,
        force_fp32: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Выполняет один рекуррентный шаг ``O(1)``, эквивалентный ``forward_sequence``.

        Args:
            x_t: Вход шага формы ``(B, d_model)``.
            dt_t: Интервал времени формы ``(B,)`` или ``(B, 1)``.
            m_obs_t: Маска качества наблюдения формы ``(B,)`` или ``(B, 1)``.
            u_exo_t: Экзогенный контекст формы ``(B, 12)``.
            h_prev: Предыдущее состояние формы ``(B, D, M, 2)``.
            force_fp32: Если ``True``, выполняет проекции, ZOH-переход и readout на FP32-копиях
                весов вне ``autocast``, сохраняя точность ``Phi_ref`` при ``eps = 1e-3`` на FP16-модели.

        Returns:
            Кортеж ``(y_t, h_curr, alpha_min_t)`` с формами ``(B, d_model)``,
            ``(B, D, M, 2)`` и ``(B,)``.
        """
        if x_t.ndim != 2 or x_t.shape[-1] != self.d_model:
            raise ValueError(
                f"Ожидалась форма x_t (B, {self.d_model}), получено: {tuple(x_t.shape)}"
            )
        lead_shape = (int(x_t.shape[0]),)
        dt_clean = _normalize_scalar_tensor(dt_t, lead_shape, "dt_t")
        m_obs_clean = _normalize_scalar_tensor(m_obs_t, lead_shape, "m_obs_t")
        expected_h = (lead_shape[0], self.inner_dim, self.n_modes, 2)
        if tuple(h_prev.shape) != expected_h:
            raise ValueError(f"Ожидалась форма h_prev {expected_h}, получено: {tuple(h_prev.shape)}")

        if force_fp32:
            with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
                u_act, gate, ch_s, mode_raw = self._project_inputs(x_t, force_fp32=True)
                alpha, omega, b_eff, g_eff, c_re, c_im = self._build_ssm_params(
                    u_act, ch_s, mode_raw, m_obs_clean, u_exo_t, force_fp32=True
                )
                dt_bc = dt_clean.float().unsqueeze(-1).unsqueeze(-1)
                a, b, rhs = zoh_discretize_2x2(alpha, omega, dt_bc, b_eff, g_eff)
                h_prev_f = h_prev.float()
                h_re, h_im = _complex_mul_pair(a, b, h_prev_f[..., 0], h_prev_f[..., 1])
                h_curr = torch.stack((h_re + rhs[..., 0], h_im + rhs[..., 1]), dim=-1)
                alpha_min_t = alpha.amin(dim=(-2, -1))
                y_t = self._readout(u_act, gate, c_re, c_im, h_curr, force_fp32=True)
                return y_t, h_curr, alpha_min_t

        u_act, gate, ch_s, mode_raw = self._project_inputs(x_t)
        with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
            alpha, omega, b_eff, g_eff, c_re, c_im = self._build_ssm_params(
                u_act, ch_s, mode_raw, m_obs_clean, u_exo_t
            )
            dt_bc = dt_clean.float().unsqueeze(-1).unsqueeze(-1)
            a, b, rhs = zoh_discretize_2x2(alpha, omega, dt_bc, b_eff, g_eff)
            h_prev_f = h_prev.float()
            h_re, h_im = _complex_mul_pair(a, b, h_prev_f[..., 0], h_prev_f[..., 1])
            h_curr = torch.stack((h_re + rhs[..., 0], h_im + rhs[..., 1]), dim=-1)
            alpha_min_t = alpha.amin(dim=(-2, -1))
        y_t = self._readout(u_act, gate, c_re, c_im, h_curr)
        return y_t, h_curr, alpha_min_t

    def readout_only(
        self,
        x_t: Tensor,
        h_curr: Tensor,
        force_fp32: bool = False,
    ) -> Tensor:
        """Считывает выход из заданного состояния ``h_curr`` без его обновления.

        Используется в замкнутой петле ``Phi_ref`` для вычисления 1-шагового FD-FTLE.

        Args:
            x_t: Вход шага формы ``(B, d_model)`` (или ``(B, L, d_model)``).
            h_curr: Текущее или возмущённое состояние формы ``(..., D, M, 2)``.
            force_fp32: Если ``True``, выполняет проекции на FP32-копиях весов вне autocast,
                сохраняя чувствительность к возмущениям ``eps = 1e-3`` на FP16-модели.

        Returns:
            Тензор выхода той же ведущей формы, что и ``x_t``.
        """
        if force_fp32:
            with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
                u_act, gate, _ch_s, mode_raw = self._project_inputs(x_t, force_fp32=True)
                c_re = mode_raw[..., 4].float()
                c_im = mode_raw[..., 5].float()
                return self._readout(u_act, gate, c_re, c_im, h_curr, force_fp32=True)

        u_act, gate, _ch_s, mode_raw = self._project_inputs(x_t)
        c_re = mode_raw[..., 4].float()
        c_im = mode_raw[..., 5].float()
        return self._readout(u_act, gate, c_re, c_im, h_curr)
