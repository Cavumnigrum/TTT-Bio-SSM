"""Общая многогоризонтная голова прогнозирования MultiHorizonJEPAHead."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from medaittt.config import ModelConfig
from medaittt.shards.schema import EXO_DIM

_HORIZON_EMB_DIM: int = 64
_DT_EMB_DIM: int = 16
_HIDDEN_DIM: int = 512
_DT_FREQS: tuple[float, ...] = (0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0)
_LOGVAR_MIN: float = -8.0
_LOGVAR_MAX: float = 6.0
_LOGVAR_MID: float = 0.5 * (_LOGVAR_MIN + _LOGVAR_MAX)
_LOGVAR_HALF: float = 0.5 * (_LOGVAR_MAX - _LOGVAR_MIN)


def _encode_log_dt_16(dt_horizon_sec: Tensor) -> Tensor:
    """Кодирует ``ln(dt_horizon_sec)`` в 16-мерный гладкий признак без обучаемых весов."""
    dt_clean = torch.nan_to_num(dt_horizon_sec.float(), nan=1.0, posinf=1e8, neginf=1e-6).clamp_min(1e-6)
    log_dt = torch.log(dt_clean)
    # Сочетание линейного, tanh-сжатого и 7 гармонических членов покрывает шкалы от секунд до месяцев.
    features: list[Tensor] = [log_dt * 0.1, torch.tanh(log_dt * 0.25)]
    for freq in _DT_FREQS:
        angle = log_dt * freq
        features.append(torch.sin(angle))
        features.append(torch.cos(angle))
    return torch.stack(features, dim=-1)


def _soft_clamp_logvar(raw_logvar: Tensor) -> Tensor:
    """Мягко ограничивает лог-дисперсию в ``[-8.0, 6.0]`` с единичной производной около центра."""
    bounded = _LOGVAR_MID + _LOGVAR_HALF * torch.tanh((raw_logvar - _LOGVAR_MID) / _LOGVAR_HALF)
    # Страховочный clamp гарантирует точные границы при насыщении tanh до +/-1 в FP32/FP16.
    return bounded.clamp(_LOGVAR_MIN, _LOGVAR_MAX)


def _normalize_dt_horizon(dt_horizon_sec: Tensor, lead_shape: tuple[int, ...]) -> Tensor:
    """Приводит тензор горизонта ``dt_horizon_sec`` к ведущей форме ``lead_shape``."""
    if tuple(dt_horizon_sec.shape) == lead_shape:
        return dt_horizon_sec
    if tuple(dt_horizon_sec.shape) == (*lead_shape, 1):
        return dt_horizon_sec.squeeze(-1)
    raise ValueError(
        f"Ожидалась форма dt_horizon_sec {lead_shape} или {(*lead_shape, 1)}, "
        f"получено: {tuple(dt_horizon_sec.shape)}"
    )


class MultiHorizonJEPAHead(nn.Module):
    """Условный по индексу горизонта общий ствол прогнозирования ``(z_mean, z_logvar)``.

    Реализует Ruling #2: единый MLP с эмбеддингом горизонта удерживает полный бюджет
    ``base_12m`` около 12.04M (slow) / 12.11M (total).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        """Инициализирует общий ствол JEPA-головы по ``ModelConfig``.

        Args:
            cfg: Конфигурация модели MedAITTT.
        """
        super().__init__()
        self.d_model = cfg.d_model
        self.num_horizons = len(cfg.jepa_horizons)
        self.jepa_horizons = cfg.jepa_horizons

        self.horizon_emb = nn.Embedding(self.num_horizons, _HORIZON_EMB_DIM)
        in_dim = cfg.d_model + EXO_DIM + _DT_EMB_DIM + _HORIZON_EMB_DIM
        self.fc1 = nn.Linear(in_dim, _HIDDEN_DIM)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(_HIDDEN_DIM, 2 * cfg.d_model)

    def _validate_inputs(
        self,
        h_top: Tensor,
        u_exo_future: Tensor,
        dt_horizon_sec: Tensor,
        horizon_idx: int,
    ) -> Tensor:
        """Проверяет формы тензоров и диапазон ``horizon_idx``, возвращая ``dt`` формы ``lead_shape``."""
        if isinstance(horizon_idx, bool) or not isinstance(horizon_idx, int):
            raise ValueError(
                f"Параметр horizon_idx должен быть целым числом, получено: {horizon_idx!r}"
            )
        if not 0 <= horizon_idx < self.num_horizons:
            raise ValueError(
                f"Параметр horizon_idx должен лежать в [0, {self.num_horizons - 1}], получено: {horizon_idx}"
            )
        if h_top.ndim < 2 or int(h_top.shape[-1]) != self.d_model:
            raise ValueError(
                f"Ожидалась форма h_top (..., {self.d_model}) с ndim >= 2, получено: {tuple(h_top.shape)}"
            )
        lead_shape = tuple(int(dim) for dim in h_top.shape[:-1])
        if tuple(u_exo_future.shape) != (*lead_shape, EXO_DIM):
            raise ValueError(
                f"Ожидалась форма u_exo_future {(*lead_shape, EXO_DIM)}, "
                f"получено: {tuple(u_exo_future.shape)}"
            )
        return _normalize_dt_horizon(dt_horizon_sec, lead_shape)

    def forward(
        self,
        h_top: Tensor,
        u_exo_future: Tensor,
        dt_horizon_sec: Tensor,
        horizon_idx: int,
        force_fp32: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """Предсказывает среднее и мягко ограниченную лог-дисперсию цели ``z_{k+h}``.

        Args:
            h_top: Выход верхнего слоя формы ``(..., d_model)`` (обычно ``(B, d_model)`` или ``(B, L, d_model)``).
            u_exo_future: Экзогенный контекст целевого момента формы ``(..., 12)``.
            dt_horizon_sec: Суммарный шаг времени горизонта формы ``(...)`` или ``(..., 1)``.
            horizon_idx: Индекс горизонта в ``cfg.jepa_horizons`` (``0 <= horizon_idx < len``).
            force_fp32: При ``True`` вычисляет весь ствол на FP32-копиях весов вне ``autocast``,
                сохраняя чувствительность к малым возмущениям ``eps = 1e-3`` в ``Phi_ref``.

        Returns:
            Кортеж ``(z_mean, z_logvar)`` той же формы, что ``h_top``, где ``z_logvar in [-8.0, 6.0]``.
        """
        dt_norm = self._validate_inputs(h_top, u_exo_future, dt_horizon_sec, horizon_idx)
        lead_shape = tuple(int(dim) for dim in h_top.shape[:-1])
        u_clean = torch.nan_to_num(u_exo_future, nan=0.0, posinf=0.0, neginf=0.0)
        dt_emb = _encode_log_dt_16(dt_norm)

        if force_fp32:
            with torch.amp.autocast(device_type=h_top.device.type, enabled=False):
                h_emb_vec = self.horizon_emb.weight[horizon_idx].float()
                h_emb = h_emb_vec.view(*((1,) * len(lead_shape)), _HORIZON_EMB_DIM).expand(
                    *lead_shape, _HORIZON_EMB_DIM
                )
                features = torch.cat((h_top.float(), u_clean.float(), dt_emb, h_emb), dim=-1)
                hidden = self.act(F.linear(features, self.fc1.weight.float(), self.fc1.bias.float()))
                out = F.linear(hidden, self.fc2.weight.float(), self.fc2.bias.float())
                z_mean, raw_logvar = out.chunk(2, dim=-1)
                return z_mean, _soft_clamp_logvar(raw_logvar)

        target_dtype = h_top.dtype
        idx_tensor = torch.tensor(horizon_idx, dtype=torch.long, device=h_top.device)
        h_emb_vec = self.horizon_emb(idx_tensor).to(dtype=target_dtype)
        h_emb = h_emb_vec.view(*((1,) * len(lead_shape)), _HORIZON_EMB_DIM).expand(
            *lead_shape, _HORIZON_EMB_DIM
        )
        features = torch.cat(
            (h_top, u_clean.to(dtype=target_dtype), dt_emb.to(dtype=target_dtype), h_emb),
            dim=-1,
        )
        hidden = self.act(self.fc1(features))
        out = self.fc2(hidden)
        z_mean, raw_logvar = out.chunk(2, dim=-1)
        return z_mean, _soft_clamp_logvar(raw_logvar)
