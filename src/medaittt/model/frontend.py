"""Двухветвевой мульти-частотный Front-End с безопасной очисткой масок."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint as _activation_checkpoint

from medaittt.config import ModelConfig
from medaittt.shards.schema import (
    EXO_DIM,
    EXO_MASK_DIM,
    NUM_CHANNELS,
    TokenBatch,
    WAVE_CHANNELS,
    WAVE_SAMPLES,
)

_NUM_BRANCH_IN_DIM: int = NUM_CHANNELS * 3 + 1 + EXO_DIM + EXO_MASK_DIM
_WAVE_ENCODE_CHUNK: int = 256
NUM_PHYSICAL_THRESHOLD: float = 10.0
EXO_PHYSICAL_THRESHOLD: float = 2.0
# Соответствие групп m_exo каналам u_exo: 0..7 циркадные (группа 0), 8 (1), 9 (2), 10..11 (3).
_EXO_GROUP_INDEX: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 3)


def compress_physical_fp32(x: Tensor, threshold: float) -> Tensor:
    """Сохраняет тождественность при ``|x| <= threshold`` и C1-гладко сжимает хвост логарифмом.

    В точке ``|x| = threshold`` значение равно ``threshold``, а производная равна ``1.0``,
    поэтому нормированные признаки, циркадные гармоники ``[-1, 1]`` и маскированные нули
    не искажаются, тогда как сырые физические счётчики (например, ``70858`` шагов)
    отображаются в безопасный для ``float16`` диапазон ``~23``.

    Args:
        x: Входной FP32-тензор после санитизации ``NaN/Inf``.
        threshold: Порог линейного ядра (``> 0``).

    Returns:
        Сжатый FP32-тензор той же формы, что ``x``.
    """
    ax = x.abs()
    # clamp_min(1.0) удерживает неактивную ветку log() безопасной для обратного прохода.
    compressed = torch.sign(x) * (threshold + threshold * torch.log((ax / threshold).clamp_min(1.0)))
    return torch.where(ax <= threshold, x, compressed)


def _sanitize_mask(mask: Tensor) -> Tensor:
    """Очищает маску наблюдаемости от NaN/Inf и ограничивает её диапазоном [0, 1]."""
    return torch.nan_to_num(mask, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)


def _masked_sanitize(values: Tensor, mask: Tensor) -> Tensor:
    """Очищает NaN/Inf до применения маски, чтобы исключить утечку NaN в forward и backward."""
    clean = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    return torch.where(mask > 0.0, clean, torch.zeros_like(clean))


def _choose_num_groups(channels: int, target: int = 8) -> int:
    """Выбирает число групп GroupNorm, гарантированно делящее число каналов."""
    return max(1, math.gcd(channels, target))


class _DepthwiseSeparableConv1d(nn.Module):
    """Depthwise Separable 1D-свёртка с GroupNorm (инвариантна к размеру батча) и SiLU."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 2) -> None:
        """Инициализирует слой разделяемой 1D-свёртки.

        Args:
            in_channels: Число входных каналов.
            out_channels: Число выходных каналов.
            kernel_size: Нечётный размер ядра свёртки.
            stride: Шаг свёртки по временной оси волны.
        """
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.norm = nn.GroupNorm(_choose_num_groups(out_channels), out_channels)
        self.act = nn.SiLU()

    def forward(self, x: Tensor) -> Tensor:
        """Применяет depthwise + pointwise свёртку, GroupNorm и SiLU."""
        return self.act(self.norm(self.pointwise(self.depthwise(x))))


class DualPathFrontEnd(nn.Module):
    """Модальностно-инвариантный Front-End, объединяющий волны 32 Гц и макро-токены."""

    def __init__(self, cfg: ModelConfig) -> None:
        """Создаёт волновую, нумерическую и объединяющую ветки по ``ModelConfig``.

        Args:
            cfg: Конфигурация модели MedAITTT.

        Raises:
            ValueError: Если ``cfg.d_model`` не является чётным числом >= 2.
        """
        super().__init__()
        if cfg.d_model < 2 or cfg.d_model % 2 != 0:
            raise ValueError(
                f"Параметр d_model должен быть чётным числом >= 2, получено: {cfg.d_model}"
            )
        self.d_model = cfg.d_model
        branch_dim = cfg.d_model // 2
        self.branch_dim = branch_dim

        wave_c1 = max(8, cfg.d_model // 4)
        wave_c2 = branch_dim
        wave_c3 = cfg.d_model
        # GroupNorm вместо BatchNorm сохраняет побитовую согласованность forward и encode_step при B=1.
        self.wave_encoder = nn.Sequential(
            _DepthwiseSeparableConv1d(WAVE_CHANNELS, wave_c1, kernel_size=7, stride=2),
            _DepthwiseSeparableConv1d(wave_c1, wave_c2, kernel_size=5, stride=2),
            _DepthwiseSeparableConv1d(wave_c2, wave_c3, kernel_size=5, stride=2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.wave_proj = nn.Linear(wave_c3, branch_dim)
        self.wave_norm = nn.LayerNorm(branch_dim)
        self.e_no_wave = nn.Parameter(torch.zeros(branch_dim))
        nn.init.normal_(self.e_no_wave, mean=0.0, std=0.02)

        self.num_encoder = nn.Sequential(
            nn.Linear(_NUM_BRANCH_IN_DIM, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, branch_dim),
            nn.SiLU(),
            nn.Linear(branch_dim, branch_dim),
            nn.LayerNorm(branch_dim),
        )

        self.fusion = nn.Sequential(
            nn.LayerNorm(cfg.d_model),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.LayerNorm(cfg.d_model),
        )
        self.register_buffer(
            "_exo_group_index",
            torch.tensor(_EXO_GROUP_INDEX, dtype=torch.long),
            persistent=False,
        )

    def _normalize_seq_batch(
        self, batch: TokenBatch
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Приводит поля TokenBatch к батчированным формам (B, L, ...)."""
        ndim = batch.x_num.ndim
        if ndim == 2:
            x_num = batch.x_num.unsqueeze(0)
            m_num = batch.m_num.unsqueeze(0)
            delta_num = batch.delta_num.unsqueeze(0)
            sqi = batch.sqi.unsqueeze(0)
            u_exo = batch.u_exo.unsqueeze(0)
            m_exo = batch.m_exo.unsqueeze(0)
            x_wave = batch.x_wave.unsqueeze(0)
            m_wave = batch.m_wave.unsqueeze(0)
        elif ndim == 3:
            x_num = batch.x_num
            m_num = batch.m_num
            delta_num = batch.delta_num
            sqi = batch.sqi
            u_exo = batch.u_exo
            m_exo = batch.m_exo
            x_wave = batch.x_wave
            m_wave = batch.m_wave
        else:
            raise ValueError(
                f"Ожидалась форма x_num (L, {NUM_CHANNELS}) или (B, L, {NUM_CHANNELS}), "
                f"получено: {tuple(batch.x_num.shape)}"
            )
        batch_size, seq_len, n_ch = x_num.shape
        if n_ch != NUM_CHANNELS:
            raise ValueError(f"Ожидалось {NUM_CHANNELS} нумерических каналов, получено: {n_ch}")
        if u_exo.shape != (batch_size, seq_len, EXO_DIM) or m_exo.shape != (
            batch_size,
            seq_len,
            EXO_MASK_DIM,
        ):
            raise ValueError("Несогласованные формы экзогенных тензоров u_exo/m_exo.")
        if x_wave.shape != (batch_size, seq_len, WAVE_CHANNELS, WAVE_SAMPLES) or m_wave.shape != (
            batch_size,
            seq_len,
        ):
            raise ValueError("Несогласованные формы волновых тензоров x_wave/m_wave.")
        return x_num, m_num, delta_num, sqi, u_exo, m_exo, x_wave, m_wave

    def _normalize_step_batch(self, step_batch: TokenBatch) -> TokenBatch:
        """Приводит шаговый TokenBatch (...,), (B, ...) или (B, 1, ...) к форме (B, 1, ...)."""
        ndim = step_batch.x_num.ndim
        if ndim == 1:
            return TokenBatch(
                t_sec=step_batch.t_sec.view(1, 1),
                dt_sec=step_batch.dt_sec.view(1, 1),
                x_num=step_batch.x_num.view(1, 1, -1),
                m_num=step_batch.m_num.view(1, 1, -1),
                delta_num=step_batch.delta_num.view(1, 1, -1),
                sqi=step_batch.sqi.view(1, 1),
                u_exo=step_batch.u_exo.view(1, 1, -1),
                m_exo=step_batch.m_exo.view(1, 1, -1),
                x_wave=step_batch.x_wave.view(1, 1, WAVE_CHANNELS, WAVE_SAMPLES),
                m_wave=step_batch.m_wave.view(1, 1),
                valid_mask=step_batch.valid_mask.view(1, 1),
            )
        if ndim == 2:
            return TokenBatch(
                t_sec=step_batch.t_sec.unsqueeze(1),
                dt_sec=step_batch.dt_sec.unsqueeze(1),
                x_num=step_batch.x_num.unsqueeze(1),
                m_num=step_batch.m_num.unsqueeze(1),
                delta_num=step_batch.delta_num.unsqueeze(1),
                sqi=step_batch.sqi.unsqueeze(1),
                u_exo=step_batch.u_exo.unsqueeze(1),
                m_exo=step_batch.m_exo.unsqueeze(1),
                x_wave=step_batch.x_wave.unsqueeze(1),
                m_wave=step_batch.m_wave.unsqueeze(1),
                valid_mask=step_batch.valid_mask.unsqueeze(1),
            )
        if ndim == 3 and step_batch.x_num.shape[1] == 1:
            return step_batch
        raise ValueError(
            "Ожидалась шаговая форма x_num (8,), (B, 8) или (B, 1, 8), "
            f"получено: {tuple(step_batch.x_num.shape)}"
        )

    def _encode_numeric(
        self,
        x_num: Tensor,
        m_num: Tensor,
        delta_num: Tensor,
        sqi: Tensor,
        u_exo: Tensor,
        m_exo: Tensor,
    ) -> Tensor:
        """Очищает и C1-гладко сжимает нумерическую и экзогенную ветки строго в FP32."""
        # Линейное ядро сохраняет нормированные входы и нули; лог-хвост исключает переполнение FP16.
        with torch.amp.autocast(device_type=x_num.device.type, enabled=False):
            m_num_clean = _sanitize_mask(m_num.float())
            x_num_clean = compress_physical_fp32(
                _masked_sanitize(x_num.float(), m_num_clean), NUM_PHYSICAL_THRESHOLD
            )
            delta_clean = torch.nan_to_num(delta_num.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
            log_delta = torch.log1p(delta_clean / 60.0)
            sqi_clean = _sanitize_mask(sqi.float()).unsqueeze(-1)
            m_exo_clean = _sanitize_mask(m_exo.float())
            exo_ch_mask = m_exo_clean.index_select(dim=-1, index=self._exo_group_index)
            u_exo_clean = compress_physical_fp32(
                _masked_sanitize(u_exo.float(), exo_ch_mask), EXO_PHYSICAL_THRESHOLD
            )
            num_features = torch.cat(
                (x_num_clean, m_num_clean, log_delta, sqi_clean, u_exo_clean, m_exo_clean),
                dim=-1,
            )
        return self.num_encoder(num_features.to(dtype=self.num_encoder[0].weight.dtype))

    def _encode_wave_chunk(self, wave_chunk: Tensor) -> Tensor:
        """Кодирует один чанк волновых окон (GroupNorm не зависит от размера батча)."""
        return self.wave_encoder(wave_chunk).squeeze(-1)

    def _encode_flat_waves_chunked(self, flat_waves: Tensor) -> Tensor:
        """Прогоняет волны чанками по ``_WAVE_ENCODE_CHUNK`` с опциональным checkpointing."""
        total = int(flat_waves.shape[0])
        if total == 0:
            return self._encode_wave_chunk(flat_waves)
        use_ckpt = (
            torch.is_grad_enabled()
            and not getattr(self, "_disable_activation_checkpointing", False)
            and (
                flat_waves.requires_grad
                or any(param.requires_grad for param in self.wave_encoder.parameters())
            )
        )
        chunks: list[Tensor] = []
        for start in range(0, total, _WAVE_ENCODE_CHUNK):
            chunk = flat_waves[start : start + _WAVE_ENCODE_CHUNK]
            if use_ckpt:
                encoded_chunk = _activation_checkpoint(
                    self._encode_wave_chunk, chunk, use_reentrant=False
                )
            else:
                encoded_chunk = self._encode_wave_chunk(chunk)
            chunks.append(encoded_chunk)
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)

    def _encode_waves(
        self,
        x_wave: Tensor,
        m_wave: Tensor,
        modality_dropout_p: float,
    ) -> Tensor:
        """Очищает и кодирует волны 32 Гц, подставляя e_no_wave при отсутствии или dropout."""
        batch_size, seq_len = m_wave.shape
        m_wave_clean = _sanitize_mask(m_wave)
        wave_mask_4d = m_wave_clean.unsqueeze(-1).unsqueeze(-1)
        x_wave_clean = _masked_sanitize(x_wave, wave_mask_4d)

        flat_waves = x_wave_clean.reshape(batch_size * seq_len, WAVE_CHANNELS, WAVE_SAMPLES)
        # Безусловный вызов wave_encoder сохраняет присутствие градиентов при DDP без лишних поисков.
        encoded = self._encode_flat_waves_chunked(flat_waves)
        wave_feat = self.wave_norm(self.wave_proj(encoded)).view(batch_size, seq_len, self.branch_dim)

        has_wave = m_wave_clean > 0.5
        if self.training and modality_dropout_p > 0.0:
            drop_mask = torch.rand(has_wave.shape, device=has_wave.device) < modality_dropout_p
            use_wave = has_wave & (~drop_mask)
        else:
            use_wave = has_wave

        fallback = self.e_no_wave.to(dtype=wave_feat.dtype).view(1, 1, self.branch_dim)
        return torch.where(use_wave.unsqueeze(-1), wave_feat, fallback)

    def forward(self, batch: TokenBatch, modality_dropout_p: float = 0.0) -> Tensor:
        """Кодирует окно макро-токенов и волн в тензор формы ``(B, L, d_model)``.

        Args:
            batch: Пакет наблюдений ``TokenBatch`` с формами ``(L, ...)`` или ``(B, L, ...)``.
            modality_dropout_p: Вероятность отбрасывания волновой ветки в режиме ``train``.

        Returns:
            Тензор скрытых входов формы ``(B, L, d_model)``.

        Raises:
            ValueError: Если ``modality_dropout_p`` вне ``[0, 1]`` или формы несогласованы.
        """
        if not 0.0 <= modality_dropout_p <= 1.0:
            raise ValueError(
                f"Параметр modality_dropout_p должен лежать в [0, 1], получено: {modality_dropout_p}"
            )
        x_num, m_num, delta_num, sqi, u_exo, m_exo, x_wave, m_wave = self._normalize_seq_batch(batch)
        wave_feat = self._encode_waves(x_wave, m_wave, modality_dropout_p=modality_dropout_p)
        num_feat = self._encode_numeric(x_num, m_num, delta_num, sqi, u_exo, m_exo)
        return self.fusion(torch.cat((wave_feat, num_feat), dim=-1))

    def encode_step(self, step_batch: TokenBatch) -> Tensor:
        """Кодирует один временной шаг онлайн-мониторинга в тензор формы ``(B, d_model)``.

        Args:
            step_batch: Одношаговый ``TokenBatch`` с формами ``(...)``, ``(B, ...)`` или ``(B, 1, ...)``.

        Returns:
            Тензор представления шага формы ``(B, d_model)``.
        """
        normalized = self._normalize_step_batch(step_batch)
        return self.forward(normalized, modality_dropout_p=0.0)[:, 0, :]
