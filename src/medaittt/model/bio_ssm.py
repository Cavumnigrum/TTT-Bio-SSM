"""Вещественный 2x2 ZOH Bio-SSM с параллельным ассоциативным сканом и O(1) шагом."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from medaittt.config import ModelConfig
from medaittt.shards.schema import EXO_DIM

_TAYLOR_THRESHOLD: float = 1e-4
_TAYLOR_THRESHOLD_SQ: float = _TAYLOR_THRESHOLD * _TAYLOR_THRESHOLD


def _complex_mul_pair(ar: Tensor, ai: Tensor, br: Tensor, bi: Tensor) -> tuple[Tensor, Tensor]:
    """Перемножает две пары (re, im) за 4 вещественных умножения."""
    return ar * br - ai * bi, ar * bi + ai * br


def _inverse_softplus(target: Tensor) -> Tensor:
    """Численно устойчивый обратный softplus для положительных целевых значений."""
    safe = target.clamp_min(1e-12)
    return torch.where(safe < 20.0, safe + torch.log(-torch.expm1(-safe)), safe)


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
    При ``dt * sqrt(alpha^2 + omega^2) < 1e-4`` используется ряд Тейлора 2-го порядка.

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
        dt2 = dt_b * dt_b
        small = (dt2 * r2) < _TAYLOR_THRESHOLD_SQ

        decay = torch.exp(-(alpha_b * dt_b))
        theta = omega_b * dt_b
        a = decay * torch.cos(theta)
        b = decay * torch.sin(theta)

        # Подмена аргументов в неактивной ветке исключает 0/0 в градиенте exact-формулы.
        alpha_s = torch.where(small, torch.ones_like(alpha_b), alpha_b)
        omega_s = torch.where(small, torch.zeros_like(omega_b), omega_b)
        dt_s = torch.where(small, torch.zeros_like(dt_b), dt_b)
        decay_s = torch.exp(-(alpha_s * dt_s))
        theta_s = omega_s * dt_s
        b_s = decay_s * torch.sin(theta_s)
        r2_s = alpha_s * alpha_s + omega_s * omega_s
        # Представление 1 - exp(-a*dt)*cos(th) через expm1 и sin^2(th/2) исключает потерю точности.
        one_minus_a = -torch.expm1(-(alpha_s * dt_s)) + 2.0 * decay_s * torch.sin(0.5 * theta_s).square()
        qr_exact = (alpha_s * one_minus_a + omega_s * b_s) / r2_s
        qi_exact = (omega_s * one_minus_a - alpha_s * b_s) / r2_s

        # Ряд Тейлора 2-го порядка для интеграла (exp(lambda * dt) - 1) / lambda.
        dt3 = dt2 * dt_b
        qr_taylor = dt_b - 0.5 * alpha_b * dt2 + (1.0 / 6.0) * (alpha_b * alpha_b - omega_b * omega_b) * dt3
        qi_taylor = 0.5 * omega_b * dt2 - (1.0 / 3.0) * alpha_b * omega_b * dt3

        qr = torch.where(small, qr_taylor, qr_exact)
        qi = torch.where(small, qi_taylor, qi_exact)

        rhs_re, rhs_im = _complex_mul_pair(qr, qi, u_sum[..., 0], u_sum[..., 1])
        rhs = torch.stack((rhs_re, rhs_im), dim=-1)
        return a, b, rhs


def parallel_scan_2x2(
    a: Tensor,
    b: Tensor,
    rhs: Tensor,
    h0: Tensor | None = None,
) -> Tensor:
    """Выполняет ассоциативный префиксный скан 2x2 систем за ``ceil(log2 L)`` шагов в FP32.

    Args:
        a: Косинусная диагональ матрицы перехода формы ``(B, L, ...)``.
        b: Синусная внедиагональная часть матрицы перехода формы ``(B, L, ...)``.
        rhs: Дискретизованный входной сдвиг формы ``(B, L, ..., 2)``.
        h0: Необязательное начальное состояние формы ``(B, ..., 2)``.

    Returns:
        Траектория скрытых состояний формы ``(B, L, ..., 2)`` в ``torch.float32``.

    Raises:
        ValueError: Если формы ``a``, ``b``, ``rhs`` или ``h0`` не согласованы.
    """
    if a.ndim < 2 or a.shape != b.shape or rhs.shape[-1] != 2 or rhs.shape[:-1] != a.shape:
        raise ValueError(
            f"Несогласованные формы для скана: a={tuple(a.shape)}, b={tuple(b.shape)}, rhs={tuple(rhs.shape)}"
        )
    device_type = a.device.type
    with torch.amp.autocast(device_type=device_type, enabled=False):
        a_cur = a.float()
        b_cur = b.float()
        rhs_cur = rhs.float()

        seq_len = int(a_cur.shape[1])
        step = 1
        # Скан Hillis-Steele работает out-of-place и сохраняет |a^2 + b^2| <= 1 без делений.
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
        expected_h0 = (a_cur.shape[0], *a_cur.shape[2:], 2)
        if tuple(h0.shape) != expected_h0:
            raise ValueError(f"Ожидалась форма h0 {expected_h0}, получено: {tuple(h0.shape)}")
        h0_u = h0.float().unsqueeze(1)
        h_re, h_im = _complex_mul_pair(a_cur, b_cur, h0_u[..., 0], h0_u[..., 1])
        return torch.stack((h_re + rhs_cur[..., 0], h_im + rhs_cur[..., 1]), dim=-1)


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
        self.b_alpha = nn.Parameter(_inverse_softplus((alpha_init - self.ALPHA_MIN).clamp_min(1e-8)))
        self.b_omega = nn.Parameter(0.1 * alpha_init)

        self.skip_d = nn.Parameter(torch.ones(self.inner_dim))
        self.out_proj = nn.Linear(self.inner_dim, cfg.d_model)

    def _project_inputs(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Проецирует вход ``x`` в канальные активации, вентиль, модулятор и модовые параметры."""
        x_norm = self.norm(x)
        u_raw, gate_raw = self.in_proj(x_norm).chunk(2, dim=-1)
        u_act = F.silu(u_raw)
        gate = F.silu(gate_raw)
        ch_s = self.ch_mod(x_norm)
        mode_raw = self.mode_proj(x_norm).view(*x_norm.shape[:-1], self.n_modes, 6)
        return u_act, gate, ch_s, mode_raw

    def _build_ssm_params(
        self,
        u_act: Tensor,
        ch_s: Tensor,
        mode_raw: Tensor,
        m_obs: Tensor,
        u_exo: Tensor,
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
        # Масштабирование частоты на alpha задаёт добротность O(1) и убирает фазовый алиасинг при больших dt.
        omega = alpha * raw_omega.unsqueeze(-2) + self.b_omega.float()

        m_obs_clean = torch.nan_to_num(m_obs.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)
        u_masked = u_f * m_obs_clean.unsqueeze(-1)
        b_re = u_masked.unsqueeze(-1) * raw_b_re.unsqueeze(-2)
        b_im = u_masked.unsqueeze(-1) * raw_b_im.unsqueeze(-2)
        b_raw = torch.stack((b_re, b_im), dim=-1)

        u_exo_clean = torch.nan_to_num(u_exo.float(), nan=0.0, posinf=0.0, neginf=0.0)
        exo_ch = self.exo_proj(u_exo_clean.to(dtype=self.exo_proj.weight.dtype)).float()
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
    ) -> Tensor:
        """Считывает выход ``y`` из текущего скрытого состояния и входных активаций."""
        h_f = h_curr.float()
        state_out = (c_re.unsqueeze(-2) * h_f[..., 0] + c_im.unsqueeze(-2) * h_f[..., 1]).sum(dim=-1)
        y_ch = (state_out + self.skip_d.float() * u_act.float()) * gate.float()
        return self.out_proj(y_ch.to(dtype=self.out_proj.weight.dtype))

    def forward_sequence(
        self,
        x: Tensor,
        dt_sec: Tensor,
        m_obs: Tensor,
        u_exo: Tensor,
        h0: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Прогоняет последовательность через параллельный 2x2 ZOH-скан.

        Args:
            x: Входы слоя формы ``(B, L, d_model)``.
            dt_sec: Интервалы времени формы ``(B, L)`` или ``(B, L, 1)``.
            m_obs: Маска качества наблюдения формы ``(B, L)`` или ``(B, L, 1)``.
            u_exo: Экзогенный контекст формы ``(B, L, 12)``.
            h0: Необязательное начальное состояние формы ``(B, D, M, 2)``.

        Returns:
            Кортеж ``(y_seq, h_seq, alpha_min_seq)`` с формами ``(B, L, d_model)``,
            ``(B, L, D, M, 2)`` и ``(B, L)``.
        """
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(
                f"Ожидалась форма x (B, L, {self.d_model}), получено: {tuple(x.shape)}"
            )
        lead_shape = (int(x.shape[0]), int(x.shape[1]))
        dt_clean = _normalize_scalar_tensor(dt_sec, lead_shape, "dt_sec")
        m_obs_clean = _normalize_scalar_tensor(m_obs, lead_shape, "m_obs")

        u_act, gate, ch_s, mode_raw = self._project_inputs(x)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            alpha, omega, b_eff, g_eff, c_re, c_im = self._build_ssm_params(
                u_act, ch_s, mode_raw, m_obs_clean, u_exo
            )
            dt_bc = dt_clean.float().unsqueeze(-1).unsqueeze(-1)
            a, b, rhs = zoh_discretize_2x2(alpha, omega, dt_bc, b_eff, g_eff)
            h_seq = parallel_scan_2x2(a, b, rhs, h0=h0)
            alpha_min_seq = alpha.amin(dim=(-2, -1))
        y_seq = self._readout(u_act, gate, c_re, c_im, h_seq)
        return y_seq, h_seq, alpha_min_seq

    def step(
        self,
        x_t: Tensor,
        dt_t: Tensor,
        m_obs_t: Tensor,
        u_exo_t: Tensor,
        h_prev: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Выполняет один рекуррентный шаг ``O(1)``, эквивалентный ``forward_sequence``.

        Args:
            x_t: Вход шага формы ``(B, d_model)``.
            dt_t: Интервал времени формы ``(B,)`` или ``(B, 1)``.
            m_obs_t: Маска качества наблюдения формы ``(B,)`` или ``(B, 1)``.
            u_exo_t: Экзогенный контекст формы ``(B, 12)``.
            h_prev: Предыдущее состояние формы ``(B, D, M, 2)``.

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

    def readout_only(self, x_t: Tensor, h_curr: Tensor) -> Tensor:
        """Считывает выход из заданного состояния ``h_curr`` без его обновления.

        Используется в замкнутой петле ``Phi_ref`` для вычисления 1-шагового FD-FTLE.

        Args:
            x_t: Вход шага формы ``(B, d_model)`` (или ``(B, L, d_model)``).
            h_curr: Текущее или возмущённое состояние формы ``(..., D, M, 2)``.

        Returns:
            Тензор выхода той же ведущей формы, что и ``x_t``.
        """
        u_act, gate, _ch_s, mode_raw = self._project_inputs(x_t)
        c_re = mode_raw[..., 4].float()
        c_im = mode_raw[..., 5].float()
        return self._readout(u_act, gate, c_re, c_im, h_curr)
