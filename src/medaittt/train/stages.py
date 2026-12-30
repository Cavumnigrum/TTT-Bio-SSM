"""Трёхэтапный тренер (JEPA+Aux-TTT / Bilevel / Gradient-SVD+Fisher+Engram) и раннер сессии."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel as DDP

from medaittt.model.backbone import MedAITTTModel, SequenceForwardOutput
from medaittt.model.ettt import (
    LoRAFastState,
    _ttt_forward_fp32,
    analytic_ttt_grad,
    apply_preconditioned_lora_step,
    differentiable_inner_adapt,
)
from medaittt.shards.schema import TokenBatch
from medaittt.train.losses import gaussian_jepa_nll, vicreg_loss
from medaittt.train.sampler import DeterministicShardSampler, stack_token_batches

_ENGRAM_RANKS: tuple[int, ...] = (1, 2, 4, 8, 16)
_ENGRAM_FLOOR_BITS: float = 1.0 / (2.0 * math.log(2.0))
_FISHER_EPS: float = 1e-8
_LOG_2PI: float = math.log(2.0 * math.pi)
_LOG_2: float = math.log(2.0)
_LOGVAR_MIN: float = -8.0
_LOGVAR_MAX: float = 6.0
_CHECKPOINT_FILENAME: str = "checkpoint.pt"
_SESSION_FILENAME: str = "session.json"
_METRICS_FILENAME: str = "metrics.jsonl"
_TOKEN_BATCH_FIELDS: tuple[str, ...] = (
    "t_sec",
    "dt_sec",
    "x_num",
    "m_num",
    "delta_num",
    "sqi",
    "u_exo",
    "m_exo",
    "x_wave",
    "m_wave",
    "valid_mask",
)


class CheckpointFingerprintMismatchError(RuntimeError):
    """Исключение при попытке резюма чекпоинта с несовпадающим отпечатком конфигурации."""


@dataclass(frozen=True)
class LayerSVDBasis:
    """Gradient-SVD базис и упорядоченные сингулярные числа одного слоя E-TTT."""

    u1_init: Tensor
    v1_init: Tensor
    u2_init: Tensor
    v2_init: Tensor
    s1: Tensor
    s2: Tensor


@dataclass
class Stage3Artifacts:
    """Артефакты калибровки Этапа 3 для онлайн-монитора и оценки забывания FLR.

    Attributes:
        svd_bases: Кортеж из двух ``LayerSVDBasis`` для ``ETTT-2`` и ``ETTT-5``.
        fisher_diags: Кортеж диагоналей Фишера ``F0`` в полях ``U1, V1, U2, V2``
            (поля ``*_init`` содержат нулевые заглушки той же формы).
        engram_kappa_bits: Таблица откалиброванных бит/параметр для рангов ``{1, 2, 4, 8, 16}``.
        anchor_segments: Чистый валидационный буфер ``TokenBatch`` для расчёта ``FLR``.
        config_fingerprint: SHA-256 отпечаток ``ModelConfig``.
        n_segments: Число валидационных сегментов, использованных в калибровке.
    """

    svd_bases: tuple[LayerSVDBasis, LayerSVDBasis]
    fisher_diags: tuple[LoRAFastState, LoRAFastState]
    engram_kappa_bits: dict[int, float]
    anchor_segments: TokenBatch
    config_fingerprint: str
    n_segments: int


@dataclass(frozen=True)
class Stage1StepMetrics:
    """Сводка потерь одного шага Этапа 1."""

    total_loss: float
    jepa_loss: float
    vicreg_loss: float
    aux_loss: float
    lr: float


@dataclass(frozen=True)
class Stage2StepMetrics:
    """Сводка одного шага двухуровневого мета-обучения Этапа 2."""

    eval_nll: float
    eta_cal_mean: float
    lr: float


@dataclass(frozen=True)
class TrainSessionConfig:
    """Параметры управляемой сессии ``TimeBudgetSessionRunner``."""

    stage: int = 1
    run_seed: int = 42
    total_steps: int = 100
    batch_size: int = 4
    seq_len: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    max_hours: float = 10.75
    checkpoint_every: int = 10
    mask_channel_prob: float = 0.3
    modality_dropout_p: float = 0.5
    lambda_vic: float = 1.0
    lambda_aux: float = 0.5
    cal_len: int = 128
    eval_len: int = 128
    gap_steps: int = 12
    k_inner: int = 3
    beta_fisher: float = 0.0
    gamma_ewc: float = 0.0
    max_frob_radius: float | None = 1.0
    init_eta_cal: float = 0.05
    log_every: int = 0
    max_consecutive_nonfinite: int = 20

    def __post_init__(self) -> None:
        """Проверяет допустимость гиперпараметров сессии обучения."""
        if self.stage not in (1, 2):
            raise ValueError(f"Параметр stage должен быть 1 или 2, получено: {self.stage!r}")
        for name in (
            "total_steps",
            "batch_size",
            "seq_len",
            "checkpoint_every",
            "cal_len",
            "eval_len",
            "max_consecutive_nonfinite",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
                raise ValueError(f"Параметр {name} должен быть int > 0, получено: {val!r}")
        for name in ("gap_steps", "k_inner", "log_every"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"Параметр {name} должен быть int >= 0, получено: {val!r}")
        for name in ("lr", "grad_clip_norm", "max_hours", "init_eta_cal"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"Параметр {name} должен быть конечным и > 0, получено: {val!r}")
        for name in ("weight_decay", "lambda_vic", "lambda_aux", "beta_fisher", "gamma_ewc"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Параметр {name} должен быть конечным и >= 0, получено: {val!r}")
        for name in ("mask_channel_prob", "modality_dropout_p"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not 0.0 <= float(val) <= 1.0:
                raise ValueError(f"Параметр {name} должен лежать в [0.0, 1.0], получено: {val!r}")
        if self.max_frob_radius is not None and (
            not math.isfinite(self.max_frob_radius) or self.max_frob_radius <= 0.0
        ):
            raise ValueError(
                f"Параметр max_frob_radius должен быть None или конечным > 0, получено: {self.max_frob_radius!r}"
            )


def _batch_to_device(batch: TokenBatch, device: torch.device) -> TokenBatch:
    """Переносит все тензоры ``TokenBatch`` на заданное устройство."""
    return TokenBatch(**{name: getattr(batch, name).to(device=device) for name in _TOKEN_BATCH_FIELDS})


def _batch_to_dict(batch: TokenBatch) -> dict[str, Tensor]:
    """Сериализует ``TokenBatch`` в словарь CPU-тензоров для ``weights_only=True``."""
    return {name: getattr(batch, name).detach().cpu().contiguous() for name in _TOKEN_BATCH_FIELDS}


def _dict_to_batch(data: dict[str, Tensor], device: torch.device) -> TokenBatch:
    """Восстанавливает ``TokenBatch`` из словаря тензоров."""
    return TokenBatch(**{name: data[name].to(device=device) for name in _TOKEN_BATCH_FIELDS})


def _inv_softplus(value: float) -> float:
    """Вычисляет обратный softplus для инициализации ``log_eta_cal``."""
    val = max(float(value), 1e-6)
    return val if val > 20.0 else math.log(math.expm1(val))


def _resolve_device(model: nn.Module, device: torch.device | None) -> torch.device:
    """Определяет устройство выполнения по явному аргументу или параметрам модели."""
    return next(model.parameters()).device if device is None else device


def _compute_horizon_dt(dt_sec: Tensor, horizon: int) -> Tensor:
    """Суммирует интервалы времени ``dt_sec[:, k+1..k+h]`` без потери точности от ``t_sec``."""
    seq_len = int(dt_sec.shape[1])
    dt_clean = torch.nan_to_num(dt_sec.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    total = dt_clean[:, 1 : seq_len - horizon + 1].clone()
    for offset in range(2, horizon + 1):
        total = total + dt_clean[:, offset : seq_len - horizon + offset]
    return total


def _compute_multih_jepa_loss(
    model: MedAITTTModel,
    batch: TokenBatch,
    out: SequenceForwardOutput,
) -> Tensor:
    """Считает средний многогоризонтный гауссовский NLL головы JEPA."""
    seq_len = int(batch.valid_mask.shape[1])
    losses: list[Tensor] = []
    for horizon_idx, horizon in enumerate(model.cfg.jepa_horizons):
        if seq_len <= horizon:
            continue
        pair_mask = batch.valid_mask[:, :-horizon] & batch.valid_mask[:, horizon:]
        dt_horizon = _compute_horizon_dt(batch.dt_sec, horizon)
        z_mean, z_logvar = model.jepa_head(
            out.h_top[:, :-horizon],
            batch.u_exo[:, horizon:],
            dt_horizon,
            horizon_idx=horizon_idx,
        )
        z_target_sg = out.x_enc[:, horizon:].detach()
        losses.append(gaussian_jepa_nll(z_mean, z_logvar, z_target_sg, pair_mask))
    if not losses:
        return (out.h_top.float() * 0.0).sum()
    return torch.stack(losses).mean()


def _compute_aux_ttt_loss(
    model: MedAITTTModel,
    batch: TokenBatch,
    out: SequenceForwardOutput,
    fast_states: tuple[LoRAFastState, LoRAFastState],
) -> Tensor:
    """Считает ``Aux-TTT`` MSE и ``VICReg`` по ``P_V h`` с маской ``valid_mask[:, :-1] & [:, 1:]``."""
    pair_mask = batch.valid_mask[:, :-1] & batch.valid_mask[:, 1:]
    device = batch.valid_mask.device
    layer_losses: list[Tensor] = []
    for block, pair, state in zip(model.ettt_layers, out.ettt_aux_pairs, fast_states):
        key, target_sg = block.compute_key_and_target(*pair)
        # Повторная проекция без detach необходима, чтобы VICReg обновлял P_V против коллапса.
        target_for_vicreg = block.p_v(block.norm_ttt(pair.h_next))
        vic_term = vicreg_loss(target_for_vicreg, pair_mask)

        if bool(pair_mask.any()):
            key_act = key[pair_mask]
            target_act = target_sg[pair_mask].float()
            with torch.amp.autocast(device_type=device.type, enabled=False):
                f_out, *_rest = _ttt_forward_fp32(
                    key_act.float(),
                    block.w1_tilde.float(),
                    block.w2_tilde.float(),
                    state,
                    block.ttt_norm.weight.float(),
                    block.ttt_norm.bias.float(),
                    block.ttt_norm.eps,
                )
                mse_term = (f_out - target_act).square().mean()
        else:
            mse_term = (key.float() * 0.0).sum()
        layer_losses.append(mse_term + vic_term)
    return torch.stack(layer_losses).sum()


def _compute_grad_norm(params_to_clip: list[Tensor]) -> float:
    """Вычисляет глобальную L2-норму градиентов в FP32 без модификации тензоров."""
    grads = [param.grad.detach().float() for param in params_to_clip if param.grad is not None]
    if not grads:
        return 0.0
    norms = torch.stack([torch.linalg.vector_norm(g) for g in grads])
    return float(torch.linalg.vector_norm(norms).item())


def _backward_clip_step(
    loss: Tensor,
    optimizer: torch.optim.Optimizer,
    params_to_clip: list[Tensor],
    scaler: torch.amp.GradScaler | None,
    grad_clip_norm: float,
) -> tuple[float, bool]:
    """Выполняет backward, клиппинг и шаг оптимизатора; возвращает ``(grad_norm, step_applied)``."""
    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        if grad_clip_norm > 0.0:
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=grad_clip_norm).item()
            )
        else:
            grad_norm = _compute_grad_norm(params_to_clip)
        scale_before = float(scaler.get_scale())
        scaler.step(optimizer)
        scaler.update()
        # Пол 1.0 предотвращает деградацию динамического масштаба AMP до нуля на серии выбросов.
        if float(scaler.get_scale()) < 1.0:
            scaler.update(1.0)
        step_applied = math.isfinite(grad_norm) and (float(scaler.get_scale()) >= scale_before)
        return grad_norm, step_applied

    loss.backward()
    if grad_clip_norm > 0.0:
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(params_to_clip, max_norm=grad_clip_norm).item()
        )
    else:
        grad_norm = _compute_grad_norm(params_to_clip)
    if not math.isfinite(grad_norm):
        optimizer.zero_grad(set_to_none=True)
        return grad_norm, False
    optimizer.step()
    return grad_norm, True


def _format_duration(seconds: float) -> str:
    """Форматирует длительность в компактный вид ``XhYYm`` / ``XmYYs`` / ``Xs``."""
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m"
    if minutes > 0:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


def compute_wsd_lr(
    global_step: int,
    total_steps: int,
    base_lr: float,
    warmup_ratio: float = 0.05,
    decay_ratio: float = 0.2,
    min_lr_ratio: float = 0.1,
) -> float:
    """Вычисляет скорость обучения по stateless-расписанию Warmup-Stable-Decay."""
    if total_steps <= 0:
        raise ValueError(f"Параметр total_steps должен быть > 0, получено: {total_steps}")
    step = min(max(global_step, 0), total_steps - 1)
    warmup_steps = max(1, int(round(total_steps * warmup_ratio))) if total_steps > 2 else 0
    decay_steps = max(1, int(round(total_steps * decay_ratio))) if total_steps > 2 else 0
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    decay_start = total_steps - decay_steps
    if decay_steps > 0 and step >= decay_start:
        progress = float(step - decay_start) / float(max(decay_steps - 1, 1))
        ratio = 1.0 - progress * (1.0 - min_lr_ratio)
        return base_lr * ratio
    return base_lr


def build_stage2_optimizer(
    model: MedAITTTModel,
    log_eta_cal: nn.Parameter,
    lr: float = 1e-4,
    weight_decay: float = 1e-2,
) -> torch.optim.AdamW:
    """Создаёт оптимизатор Этапа 2 с дифференциальным LR (``0.1×`` для верхних слоёв)."""
    upper_params = list(model.ssm_layers[2:].parameters()) + list(model.jepa_head.parameters())
    param_groups = [
        {"params": [log_eta_cal], "lr": lr, "weight_decay": 0.0, "lr_scale": 1.0},
        {"params": list(model.ettt_layers.parameters()), "lr": lr, "weight_decay": weight_decay, "lr_scale": 1.0},
        {"params": upper_params, "lr": lr * 0.1, "weight_decay": weight_decay, "lr_scale": 0.1},
    ]
    return torch.optim.AdamW(param_groups)


def _ensure_nonzero_residual_basis(model: MedAITTTModel, scale: float = 1e-2) -> None:
    """Устанавливает скомпенсированный ортогональный базис, если буферы SVD ещё нулевые.

    Предотвращает вырождение градиента ``grad_V == 0`` при запуске Этапа 2 до Этапа 3;
    последующий вызов ``install_gradient_svd_basis`` на Этапе 3 идемпотентно замещает его.
    """
    for layer_idx, block in enumerate(model.ettt_layers):
        is_zero = (
            float(block.u1_init.abs().max().item()) == 0.0
            and float(block.v1_init.abs().max().item()) == 0.0
            and float(block.u2_init.abs().max().item()) == 0.0
            and float(block.v2_init.abs().max().item()) == 0.0
        )
        if not is_zero:
            continue
        gen = torch.Generator(device="cpu").manual_seed(17003 + layer_idx * 97)
        h = block.ttt_mlp_hidden
        d = block.d_model
        r = block.lora_max_rank
        q_u1, _ = torch.linalg.qr(torch.randn((h, r), generator=gen, dtype=torch.float32), mode="reduced")
        q_v1, _ = torch.linalg.qr(torch.randn((d, r), generator=gen, dtype=torch.float32), mode="reduced")
        q_u2, _ = torch.linalg.qr(torch.randn((d, r), generator=gen, dtype=torch.float32), mode="reduced")
        q_v2, _ = torch.linalg.qr(torch.randn((h, r), generator=gen, dtype=torch.float32), mode="reduced")
        block.install_gradient_svd_basis(q_u1 * scale, q_v1 * scale, q_u2 * scale, q_v2 * scale)


def run_stage1_step(
    model: MedAITTTModel,
    batch: TokenBatch,
    optimizer: torch.optim.Optimizer,
    *,
    scaler: torch.amp.GradScaler | None = None,
    modality_dropout_p: float = 0.5,
    lambda_vic: float = 1.0,
    lambda_aux: float = 0.5,
    grad_clip_norm: float = 1.0,
    device: torch.device | None = None,
) -> Stage1StepMetrics:
    """Выполняет один шаг Этапа 1 (``JEPA-NLL + VICReg + Aux-TTT``).

    На CUDA с переданным ``scaler`` включает ``FP16 autocast``, на CPU работает в чистом FP32.

    Args:
        model: Модель ``MedAITTTModel``.
        batch: Батч макро-токенов ``TokenBatch``.
        optimizer: Оптимизатор медленных весов.
        scaler: Опциональный ``GradScaler`` для ``FP16`` на CUDA.
        modality_dropout_p: Вероятность отбрасывания волновой ветки.
        lambda_vic: Коэффициент потерь ``VICReg(x_enc) + VICReg(h_top)``.
        lambda_aux: Коэффициент вспомогательных потерь ``Aux-TTT``.
        grad_clip_norm: Предельная норма градиента (``<= 0`` отключает отсечение).
        device: Целевое устройство выполнения.

    Returns:
        Структура ``Stage1StepMetrics`` с компонентами потерь и текущей скоростью обучения.
    """
    target_device = _resolve_device(model, device)
    batch_dev = _batch_to_device(batch, target_device)
    model.train()
    # Очистка и модели, и оптимизатора исключает накопление устаревших .grad вне param_groups.
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    use_amp = target_device.type == "cuda" and scaler is not None

    with torch.amp.autocast(device_type=target_device.type, dtype=torch.float16, enabled=use_amp):
        fast_states = model.init_fast_states()
        out = model.forward_sequence(batch_dev, fast_states=fast_states, modality_dropout_p=modality_dropout_p)
        jepa_loss = _compute_multih_jepa_loss(model, batch_dev, out)
        vic_loss = vicreg_loss(out.x_enc, batch_dev.valid_mask) + vicreg_loss(out.h_top, batch_dev.valid_mask)
        aux_loss = _compute_aux_ttt_loss(model, batch_dev, out, fast_states)
        total_loss = jepa_loss + float(lambda_vic) * vic_loss + float(lambda_aux) * aux_loss

    params_to_clip = [
        param for group in optimizer.param_groups for param in group["params"] if param.requires_grad
    ]
    _backward_clip_step(total_loss, optimizer, params_to_clip, scaler if use_amp else None, grad_clip_norm)
    cur_lr = float(optimizer.param_groups[0]["lr"])
    return Stage1StepMetrics(
        total_loss=float(total_loss.detach().item()),
        jepa_loss=float(jepa_loss.detach().item()),
        vicreg_loss=float(vic_loss.detach().item()),
        aux_loss=float(aux_loss.detach().item()),
        lr=cur_lr,
    )


def run_stage2_bilevel_step(
    model: MedAITTTModel,
    cal_batch: TokenBatch,
    eval_batch: TokenBatch,
    optimizer: torch.optim.Optimizer,
    log_eta_cal: nn.Parameter,
    *,
    k_inner: int = 3,
    scaler: torch.amp.GradScaler | None = None,
    fisher_diags: tuple[LoRAFastState, LoRAFastState] | None = None,
    beta_fisher: float = 0.0,
    gamma_ewc: float = 0.0,
    max_frob_radius: float | None = 1.0,
    grad_clip_norm: float = 1.0,
    device: torch.device | None = None,
) -> Stage2StepMetrics:
    """Выполняет один двухуровневый шаг Этапа 2 с ``k_inner`` дифференцируемыми шагами LoRA.

    Args:
        model: Модель ``MedAITTTModel``.
        cal_batch: Калибровочный батч ``T_cal``.
        eval_batch: Оценочный батч ``T_eval`` после защитного зазора ``gap_steps``.
        optimizer: Внешний оптимизатор (например, из ``build_stage2_optimizer``).
        log_eta_cal: Обучаемые лог-параметры шагов ``eta_cal`` формы ``(2,)`` или ``()``.
        k_inner: Число внутренних аналитических шагов адаптации на ``T_cal``.
        scaler: Опциональный ``GradScaler`` для ``FP16`` на CUDA.
        fisher_diags: Опциональные диагонали Фишера ``F0`` для обоих слоёв E-TTT.
        beta_fisher: Сила предобусловливателя Фишера.
        gamma_ewc: Коэффициент квадратичного EWC-штрафа.
        max_frob_radius: Радиус шара Фробениуса ``R_max`` (или ``None``).
        grad_clip_norm: Предельная норма градиента.
        device: Целевое устройство выполнения.

    Returns:
        Структура ``Stage2StepMetrics`` с внешним NLL и средним ``eta_cal``.
    """
    target_device = _resolve_device(model, device)
    cal_dev = _batch_to_device(cal_batch, target_device)
    eval_dev = _batch_to_device(eval_batch, target_device)
    _ensure_nonzero_residual_basis(model)

    model.train()
    # На Этапе 2 frontend и ssm_layers[:2] вне оптимизатора — сбрасываем .grad всей модели,
    # иначе старые градиенты накапливаются и искажают clip_grad_norm_.
    model.zero_grad(set_to_none=True)
    optimizer.zero_grad(set_to_none=True)
    use_amp = target_device.type == "cuda" and scaler is not None

    eta_raw = F.softplus(log_eta_cal.to(device=target_device).float()).clamp(1e-6, 1.0)
    eta_pair = (eta_raw, eta_raw) if eta_raw.ndim == 0 else (eta_raw[0], eta_raw[1])
    cal_pair_mask = cal_dev.valid_mask[:, :-1] & cal_dev.valid_mask[:, 1:]

    with torch.amp.autocast(device_type=target_device.type, dtype=torch.float16, enabled=use_amp):
        init_states = model.init_fast_states()
        cal_out = model.forward_sequence(cal_dev, fast_states=init_states, modality_dropout_p=0.0)
        adapted_list: list[LoRAFastState] = []
        for idx, (block, pair, init_s) in enumerate(
            zip(model.ettt_layers, cal_out.ettt_aux_pairs, init_states)
        ):
            if bool(cal_pair_mask.any()):
                key_cal, target_cal = block.compute_key_and_target(*pair)
                f_diag = (
                    None
                    if fisher_diags is None
                    else _lora_state_to_device(fisher_diags[idx], target_device)
                )
                adapted = differentiable_inner_adapt(
                    q_batch=key_cal[cal_pair_mask],
                    target_batch=target_cal[cal_pair_mask],
                    w1_tilde=block.w1_tilde,
                    w2_tilde=block.w2_tilde,
                    init_state=init_s,
                    n_steps=k_inner,
                    lr=eta_pair[idx],
                    fisher_diag=f_diag,
                    gamma_ewc=gamma_ewc,
                    beta_fisher=beta_fisher,
                    gate_g=1.0,
                    max_frob_radius=max_frob_radius,
                    ln_weight=block.ttt_norm.weight,
                    ln_bias=block.ttt_norm.bias,
                    ln_eps=block.ttt_norm.eps,
                )
            else:
                adapted = init_s
            adapted_list.append(adapted)

        eval_out = model.forward_sequence(
            eval_dev,
            fast_states=(adapted_list[0], adapted_list[1]),
            modality_dropout_p=0.0,
        )
        eval_nll = _compute_multih_jepa_loss(model, eval_dev, eval_out)

    params_to_clip = [
        param for group in optimizer.param_groups for param in group["params"] if param.requires_grad
    ]
    _backward_clip_step(eval_nll, optimizer, params_to_clip, scaler if use_amp else None, grad_clip_norm)
    eta_mean = float(0.5 * (eta_pair[0].detach() + eta_pair[1].detach()).item())
    return Stage2StepMetrics(
        eval_nll=float(eval_nll.detach().item()),
        eta_cal_mean=eta_mean,
        lr=float(optimizer.param_groups[0]["lr"]),
    )


def _canonicalize_columns(eigvecs: Tensor) -> Tensor:
    """Канонизирует знак каждого столбца: элемент с наибольшим модулем ``>= 0``."""
    if eigvecs.numel() == 0:
        return eigvecs
    max_idx = eigvecs.abs().argmax(dim=0)
    col_idx = torch.arange(eigvecs.shape[1], device=eigvecs.device)
    lead_vals = eigvecs[max_idx, col_idx]
    signs = torch.where(lead_vals < 0, -torch.ones_like(lead_vals), torch.ones_like(lead_vals))
    return eigvecs * signs.unsqueeze(0)


def _compute_cov_svd_pair(
    cov_l: Tensor,
    cov_r: Tensor,
    rank: int,
    basis_scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Извлекает top-``r`` ортонормированных направлений из ковариаций ``E[g g^T]`` и ``E[g^T g]``.

    Использует симметричные операторы второго момента в FP64 вместо ``svd(E[g])``:
    противоположно направленные градиенты ``±g`` не гасят друг друга при накоплении,
    а память остаётся ``O(1)`` по числу сегментов (спека §5.3).
    """
    h_dim, d_dim = int(cov_l.shape[0]), int(cov_r.shape[0])
    if cov_l.shape != (h_dim, h_dim) or cov_r.shape != (d_dim, d_dim):
        raise ValueError(
            f"Некорректные формы ковариаций: cov_l={tuple(cov_l.shape)}, cov_r={tuple(cov_r.shape)}."
        )
    if rank > min(h_dim, d_dim):
        raise ValueError(
            f"Ранг SVD ({rank}) превышает min(h, d) = {min(h_dim, d_dim)} "
            f"для ковариаций ({h_dim}, {h_dim}) и ({d_dim}, {d_dim})."
        )
    sym_l = 0.5 * (cov_l + cov_l.t())
    sym_r = 0.5 * (cov_r + cov_r.t())
    evals_l_all, evecs_l_all = torch.linalg.eigh(sym_l)
    evals_r_all, evecs_r_all = torch.linalg.eigh(sym_r)
    evals_l = evals_l_all.flip(0)[:rank].clamp_min(0.0)
    evals_r = evals_r_all.flip(0)[:rank].clamp_min(0.0)
    u_ortho = _canonicalize_columns(evecs_l_all.flip(1)[:, :rank])
    v_ortho = _canonicalize_columns(evecs_r_all.flip(1)[:, :rank])
    sv = torch.sqrt((0.5 * (evals_l + evals_r)).clamp_min(0.0)).to(dtype=torch.float32)
    return (
        (u_ortho * basis_scale).to(dtype=torch.float32),
        (v_ortho * basis_scale).to(dtype=torch.float32),
        sv,
    )


def _accumulate_gradient_svd_bases(
    model: MedAITTTModel,
    sampler: DeterministicShardSampler,
    n_segments: int,
    seed: int,
    basis_scale: float,
    max_anchor_segments: int,
    target_device: torch.device,
) -> tuple[tuple[LayerSVDBasis, LayerSVDBasis], TokenBatch]:
    """Оценивает Gradient-SVD базисы через ковариации ``E[g g^T]`` / ``E[g^T g]`` в FP64."""
    grad_stats: list[dict[str, Tensor]] = []
    for block in model.ettt_layers:
        h, d = block.ttt_mlp_hidden, block.d_model
        grad_stats.append(
            {
                "cov_l1": torch.zeros((h, h), dtype=torch.float64, device=target_device),
                "cov_r1": torch.zeros((d, d), dtype=torch.float64, device=target_device),
                "cov_l2": torch.zeros((d, d), dtype=torch.float64, device=target_device),
                "cov_r2": torch.zeros((h, h), dtype=torch.float64, device=target_device),
            }
        )

    init_states = model.init_fast_states()
    anchor_list: list[TokenBatch] = []
    valid_seg_count = 0

    for seg_idx in range(n_segments):
        seg_cpu = sampler.sample_stage1_batch(
            run_seed=seed,
            global_step=seg_idx,
            batch_size=1,
            mask_channel_prob=0.0,
        )
        seg_dev = _batch_to_device(seg_cpu, target_device)
        pair_mask = seg_dev.valid_mask[:, :-1] & seg_dev.valid_mask[:, 1:]
        if not bool(pair_mask.any()):
            continue

        if len(anchor_list) < max_anchor_segments:
            anchor_list.append(
                TokenBatch(**{name: getattr(seg_cpu, name)[0] for name in _TOKEN_BATCH_FIELDS})
            )

        with torch.no_grad():
            out = model.forward_sequence(seg_dev, fast_states=init_states, modality_dropout_p=0.0)
        valid_seg_count += 1

        for idx, (block, pair, state) in enumerate(zip(model.ettt_layers, out.ettt_aux_pairs, init_states)):
            with torch.no_grad():
                key_full, target_full = block.compute_key_and_target(*pair, force_fp32=True)
                key_act = key_full[pair_mask].float()
                target_act = target_full[pair_mask].float()
            w1_req = block.w1_tilde.detach().float().requires_grad_(True)
            w2_req = block.w2_tilde.detach().float().requires_grad_(True)
            with torch.enable_grad():
                f_out, *_rest = _ttt_forward_fp32(
                    key_act,
                    w1_req,
                    w2_req,
                    state,
                    block.ttt_norm.weight.detach().float(),
                    block.ttt_norm.bias.detach().float(),
                    block.ttt_norm.eps,
                )
                loss = 0.5 * (f_out - target_act).square().sum() / float(key_act.shape[0])
                g_w1, g_w2 = torch.autograd.grad(loss, (w1_req, w2_req))

            stats = grad_stats[idx]
            g1_64 = g_w1.detach().to(dtype=torch.float64)
            g2_64 = g_w2.detach().to(dtype=torch.float64)
            # addmm_ накапливает второй момент in-place без лишних аллокаций g @ g^T.
            stats["cov_l1"].addmm_(g1_64, g1_64.t())
            stats["cov_r1"].addmm_(g1_64.t(), g1_64)
            stats["cov_l2"].addmm_(g2_64, g2_64.t())
            stats["cov_r2"].addmm_(g2_64.t(), g2_64)

    if valid_seg_count == 0:
        raise ValueError(
            "Калибровка Этапа 3 (SVD) невозможна: ни один из сегментов не содержит непустой pair_mask."
        )

    denom = float(valid_seg_count)
    bases: list[LayerSVDBasis] = []
    for block, stats in zip(model.ettt_layers, grad_stats):
        rank = block.lora_max_rank
        u1_i, v1_i, s1 = _compute_cov_svd_pair(
            stats["cov_l1"] / denom, stats["cov_r1"] / denom, rank, basis_scale
        )
        u2_i, v2_i, s2 = _compute_cov_svd_pair(
            stats["cov_l2"] / denom, stats["cov_r2"] / denom, rank, basis_scale
        )
        block.install_gradient_svd_basis(u1_i, v1_i, u2_i, v2_i)
        bases.append(
            LayerSVDBasis(
                u1_init=u1_i.detach().cpu(),
                v1_init=v1_i.detach().cpu(),
                u2_init=u2_i.detach().cpu(),
                v2_init=v2_i.detach().cpu(),
                s1=s1.detach().cpu(),
                s2=s2.detach().cpu(),
            )
        )
    return (bases[0], bases[1]), stack_token_batches(anchor_list)


def _compute_fisher_diags(
    model: MedAITTTModel,
    sampler: DeterministicShardSampler,
    n_segments: int,
    seed: int,
    target_device: torch.device,
) -> tuple[LoRAFastState, LoRAFastState]:
    """Считает строго положительную диагональ Фишера ``F0 = E[g^2] + 1e-8`` после установки SVD."""
    init_states = model.init_fast_states()
    accum: list[dict[str, Tensor]] = []
    for state in init_states:
        accum.append(
            {
                name: torch.zeros_like(getattr(state, name), dtype=torch.float64, device=target_device)
                for name in ("U1", "V1", "U2", "V2")
            }
        )

    valid_seg_count = 0
    for seg_idx in range(n_segments):
        seg_cpu = sampler.sample_stage1_batch(
            run_seed=seed,
            global_step=seg_idx,
            batch_size=1,
            mask_channel_prob=0.0,
        )
        seg_dev = _batch_to_device(seg_cpu, target_device)
        pair_mask = seg_dev.valid_mask[:, :-1] & seg_dev.valid_mask[:, 1:]
        if not bool(pair_mask.any()):
            continue

        with torch.no_grad():
            out = model.forward_sequence(seg_dev, fast_states=init_states, modality_dropout_p=0.0)
            valid_seg_count += 1
            for idx, (block, pair, state) in enumerate(zip(model.ettt_layers, out.ettt_aux_pairs, init_states)):
                key_full, target_full = block.compute_key_and_target(*pair, force_fp32=True)
                _loss, grads = analytic_ttt_grad(
                    q_batch=key_full[pair_mask],
                    target_batch=target_full[pair_mask],
                    w1_tilde=block.w1_tilde,
                    w2_tilde=block.w2_tilde,
                    state=state,
                    fisher_diag=None,
                    ref_state=None,
                    gamma_ewc=0.0,
                    gamma_ref=0.0,
                    ln_weight=block.ttt_norm.weight,
                    ln_bias=block.ttt_norm.bias,
                    ln_eps=block.ttt_norm.eps,
                )
                for name in ("U1", "V1", "U2", "V2"):
                    accum[idx][name].add_(getattr(grads, name).to(dtype=torch.float64).square())

    if valid_seg_count == 0:
        raise ValueError(
            "Калибровка Этапа 3 (Fisher) невозможна: ни один из сегментов не содержит непустой pair_mask."
        )

    denom = float(valid_seg_count)
    fisher_list: list[LoRAFastState] = []
    for idx, acc in enumerate(accum):
        vals = {
            name: (acc[name] / denom).to(dtype=torch.float32).clamp_min(0.0) + _FISHER_EPS
            for name in ("U1", "V1", "U2", "V2")
        }
        fisher_list.append(
            LoRAFastState(
                U1=vals["U1"].cpu(),
                V1=vals["V1"].cpu(),
                U2=vals["U2"].cpu(),
                V2=vals["V2"].cpu(),
                U1_init=torch.zeros_like(vals["U1"], device="cpu"),
                V1_init=torch.zeros_like(vals["V1"], device="cpu"),
                U2_init=torch.zeros_like(vals["U2"], device="cpu"),
                V2_init=torch.zeros_like(vals["V2"], device="cpu"),
                active_rank=model.ettt_layers[idx].lora_max_rank,
            )
        )
    return fisher_list[0], fisher_list[1]


def _token_nll_sum_nats(
    model: MedAITTTModel,
    seg_dev: TokenBatch,
    out: SequenceForwardOutput,
    start_idx: int,
    end_idx: int,
) -> Tensor:
    """Считает суммарный гауссовский NLL (в натах на токен) для горизонта ``h=1`` на срезе."""
    horizon = model.cfg.jepa_horizons[0]
    if end_idx - start_idx <= horizon:
        return torch.zeros((0,), dtype=torch.float32, device=seg_dev.valid_mask.device)
    s_end = end_idx - horizon
    dt_slice = _compute_horizon_dt(seg_dev.dt_sec[:, start_idx:end_idx], horizon)
    z_mean, z_logvar = model.jepa_head(
        out.h_top[:, start_idx:s_end],
        seg_dev.u_exo[:, start_idx + horizon : end_idx],
        dt_slice,
        horizon_idx=0,
        force_fp32=True,
    )
    logvar_f = z_logvar.float().clamp(_LOGVAR_MIN, _LOGVAR_MAX)
    target_f = out.x_enc[:, start_idx + horizon : end_idx].detach().float()
    diff_sq = (target_f - z_mean.float()).square()
    # Сумма по всем координатам даёт совместный дифференциальный NLL токена для формулы Engram.
    return 0.5 * (_LOG_2PI + logvar_f + diff_sq * torch.exp(-logvar_f)).sum(dim=-1).squeeze(0)


def _lora_state_to_device(state: LoRAFastState, device: torch.device) -> LoRAFastState:
    """Создаёт копию ``LoRAFastState`` на указанном устройстве без мутации исходного объекта."""
    return LoRAFastState(
        U1=state.U1.to(device),
        V1=state.V1.to(device),
        U2=state.U2.to(device),
        V2=state.V2.to(device),
        U1_init=state.U1_init.to(device),
        V1_init=state.V1_init.to(device),
        U2_init=state.U2_init.to(device),
        V2_init=state.V2_init.to(device),
        active_rank=state.active_rank,
    )


def _probe_engram_segment(
    model: MedAITTTModel,
    seg_dev: TokenBatch,
    fisher_dev: tuple[LoRAFastState, LoRAFastState],
    rank: int,
    probe_steps: int,
    probe_lr: float,
) -> float | None:
    """Измеряет эмпирический прирост бит/параметр на одном сегменте (75% fit / 25% holdout)."""
    horizon = model.cfg.jepa_horizons[0]
    n_valid = int(seg_dev.valid_mask[0].sum().item())
    n_fit = (3 * n_valid) // 4
    if n_valid < 8 or n_fit < 4 or (n_valid - n_fit) <= horizon:
        return None

    states_r = model.init_fast_states(active_rank=rank)
    out_base = model.forward_sequence(seg_dev, fast_states=states_r, modality_dropout_p=0.0)
    nll_base = _token_nll_sum_nats(model, seg_dev, out_base, n_fit, n_valid)
    n_hold = int(nll_base.numel())
    if n_hold == 0:
        return None

    adapted: list[LoRAFastState] = []
    for idx, (block, pair, init_s) in enumerate(
        zip(model.ettt_layers, out_base.ettt_aux_pairs, states_r)
    ):
        key_full, target_full = block.compute_key_and_target(*pair, force_fp32=True)
        q_fit = key_full[0, : n_fit - 1]
        t_fit = target_full[0, : n_fit - 1]
        cur_s = init_s
        for _ in range(probe_steps):
            _loss, grads = analytic_ttt_grad(
                q_batch=q_fit,
                target_batch=t_fit,
                w1_tilde=block.w1_tilde,
                w2_tilde=block.w2_tilde,
                state=cur_s,
                fisher_diag=fisher_dev[idx],
                ref_state=None,
                gamma_ewc=0.0,
                gamma_ref=0.0,
                ln_weight=block.ttt_norm.weight,
                ln_bias=block.ttt_norm.bias,
                ln_eps=block.ttt_norm.eps,
            )
            cur_s = apply_preconditioned_lora_step(
                state=cur_s,
                grads=grads,
                fisher_diag=fisher_dev[idx],
                lr=probe_lr,
                gate_g=1.0,
                beta_fisher=1.0,
                max_frob_radius=1.0,
            )
        adapted.append(cur_s)

    out_adapt = model.forward_sequence(
        seg_dev, fast_states=(adapted[0], adapted[1]), modality_dropout_p=0.0
    )
    nll_adapt = _token_nll_sum_nats(model, seg_dev, out_adapt, n_fit, n_valid)
    # Суммирование до обрезки в нуль исключает смещение вверх из-за шумовых колебаний по токенам.
    gain_nats = float(torch.clamp_min((nll_base - nll_adapt).sum(), 0.0).item())
    delta_bits = (float(n_valid) / (float(n_hold) * _LOG_2)) * gain_nats
    param_count = 2 * 2 * (model.cfg.ttt_mlp_hidden + model.cfg.d_model) * rank
    return delta_bits / float(param_count)


def _calibrate_engram_kappa_bits(
    model: MedAITTTModel,
    sampler: DeterministicShardSampler,
    fisher_diags: tuple[LoRAFastState, LoRAFastState],
    n_segments: int,
    seed: int,
    probe_steps: int,
    probe_lr: float,
    max_segments: int,
    target_device: torch.device,
) -> dict[int, float]:
    """Калибрует 95-й перцентиль бит/параметр ``engram_kappa_bits`` для ``{1, 2, 4, 8, 16}``."""
    fisher_dev = (
        _lora_state_to_device(fisher_diags[0], target_device),
        _lora_state_to_device(fisher_diags[1], target_device),
    )
    n_probe = min(n_segments, max_segments)
    result: dict[int, float] = {}
    for rank in _ENGRAM_RANKS:
        if rank > model.cfg.lora_max_rank:
            result[rank] = _ENGRAM_FLOOR_BITS
            continue

        samples: list[float] = []
        with torch.no_grad():
            for seg_idx in range(n_probe):
                seg_cpu = sampler.sample_stage1_batch(
                    run_seed=seed, global_step=seg_idx, batch_size=1, mask_channel_prob=0.0
                )
                sample = _probe_engram_segment(
                    model=model,
                    seg_dev=_batch_to_device(seg_cpu, target_device),
                    fisher_dev=fisher_dev,
                    rank=rank,
                    probe_steps=probe_steps,
                    probe_lr=probe_lr,
                )
                if sample is not None:
                    samples.append(sample)

        emp = float(np.percentile(samples, 95)) if samples else _ENGRAM_FLOOR_BITS
        if not math.isfinite(emp):
            emp = _ENGRAM_FLOOR_BITS
        result[rank] = max(_ENGRAM_FLOOR_BITS, emp)
    return result


def run_stage3_calibration(
    model: MedAITTTModel,
    sampler: DeterministicShardSampler,
    n_segments: int,
    *,
    seed: int = 0,
    engram_probe_steps: int = 3,
    engram_probe_lr: float = 0.05,
    max_anchor_segments: int = 256,
    engram_max_segments: int = 256,
    basis_scale: float = 1e-2,
    device: torch.device | None = None,
) -> Stage3Artifacts:
    """Выполняет Этап 3: Gradient-SVD базис, диагональ Фишера ``F0`` и таблицу Engram.

    Все вычисления выполняются строго в FP32/FP64 вне ``autocast``. Базис устанавливается
    непосредственно в ``model.ettt_layers`` через ``install_gradient_svd_basis``.

    Args:
        model: Модель ``MedAITTTModel`` с FP32/FP64 весами.
        sampler: Детерминированный сэмплер сплита ``pretrain_val``.
        n_segments: Число валидационных сегментов для проходов SVD и Фишера.
        seed: Зерно детерминированной выборки сегментов.
        engram_probe_steps: Число пробных внутренних шагов при калибровке Engram.
        engram_probe_lr: Скорость пробной адаптации Engram.
        max_anchor_segments: Максимальный размер буфера ``anchor_segments`` для ``FLR``.
        engram_max_segments: Предельное число сегментов для прогона оценки ``engram_kappa_bits``.
        basis_scale: Норма столбцов устанавливаемого SVD-базиса.
        device: Целевое устройство расчётов.

    Returns:
        Полный контейнер ``Stage3Artifacts``.
    """
    if isinstance(n_segments, bool) or not isinstance(n_segments, int) or n_segments <= 0:
        raise ValueError(f"Параметр n_segments должен быть int > 0, получено: {n_segments!r}")
    if max_anchor_segments <= 0 or engram_max_segments <= 0:
        raise ValueError("Параметры max_anchor_segments и engram_max_segments должны быть > 0.")

    target_device = _resolve_device(model, device)
    was_training = model.training
    model.eval()
    try:
        with torch.amp.autocast(device_type=target_device.type, enabled=False):
            svd_bases, anchor_segments = _accumulate_gradient_svd_bases(
                model=model,
                sampler=sampler,
                n_segments=n_segments,
                seed=seed,
                basis_scale=basis_scale,
                max_anchor_segments=max_anchor_segments,
                target_device=target_device,
            )
            fisher_diags = _compute_fisher_diags(
                model=model,
                sampler=sampler,
                n_segments=n_segments,
                seed=seed,
                target_device=target_device,
            )
            engram_kappa = _calibrate_engram_kappa_bits(
                model=model,
                sampler=sampler,
                fisher_diags=fisher_diags,
                n_segments=n_segments,
                seed=seed,
                probe_steps=engram_probe_steps,
                probe_lr=engram_probe_lr,
                max_segments=engram_max_segments,
                target_device=target_device,
            )
    finally:
        model.train(was_training)

    return Stage3Artifacts(
        svd_bases=svd_bases,
        fisher_diags=fisher_diags,
        engram_kappa_bits=engram_kappa,
        anchor_segments=anchor_segments,
        config_fingerprint=model.cfg.fingerprint(),
        n_segments=n_segments,
    )


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> None:
    """Атомарно записывает PyTorch-чекпоинт через ``.tmp`` + ``fsync`` + ``os.replace``."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    try:
        with tmp_path.open("wb") as file_obj:
            torch.save(payload, file_obj)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        # Не оставляем битый .tmp на диске при сбое записи или прерывании сессии.
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(payload: dict[str, Any], target_path: Path) -> None:
    """Атомарно записывает JSON строго в UTF-8 без BOM."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as file_obj:
            file_obj.write(text)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _serialize_lora_state(state: LoRAFastState) -> dict[str, Any]:
    """Сериализует ``LoRAFastState`` в словарь CPU-тензоров и int."""
    return {
        "U1": state.U1.detach().cpu(),
        "V1": state.V1.detach().cpu(),
        "U2": state.U2.detach().cpu(),
        "V2": state.V2.detach().cpu(),
        "U1_init": state.U1_init.detach().cpu(),
        "V1_init": state.V1_init.detach().cpu(),
        "U2_init": state.U2_init.detach().cpu(),
        "V2_init": state.V2_init.detach().cpu(),
        "active_rank": int(state.active_rank),
    }


def _deserialize_lora_state(data: dict[str, Any], device: torch.device) -> LoRAFastState:
    """Восстанавливает ``LoRAFastState`` из словаря."""
    return LoRAFastState(
        U1=data["U1"].to(device=device),
        V1=data["V1"].to(device=device),
        U2=data["U2"].to(device=device),
        V2=data["V2"].to(device=device),
        U1_init=data["U1_init"].to(device=device),
        V1_init=data["V1_init"].to(device=device),
        U2_init=data["U2_init"].to(device=device),
        V2_init=data["V2_init"].to(device=device),
        active_rank=int(data["active_rank"]),
    )


def save_stage3_artifacts(artifacts: Stage3Artifacts, path: Path) -> None:
    """Атомарно сохраняет ``Stage3Artifacts`` в безопасном формате для ``weights_only=True``.

    Args:
        artifacts: Артефакты калибровки Этапа 3.
        path: Целевой путь файла (например, ``stage3_artifacts.pt``).
    """
    payload: dict[str, Any] = {
        "format_version": 1,
        "config_fingerprint": artifacts.config_fingerprint,
        "n_segments": int(artifacts.n_segments),
        "svd_bases": [
            {
                "u1_init": basis.u1_init.detach().cpu(),
                "v1_init": basis.v1_init.detach().cpu(),
                "u2_init": basis.u2_init.detach().cpu(),
                "v2_init": basis.v2_init.detach().cpu(),
                "s1": basis.s1.detach().cpu(),
                "s2": basis.s2.detach().cpu(),
            }
            for basis in artifacts.svd_bases
        ],
        "fisher_diags": [_serialize_lora_state(state) for state in artifacts.fisher_diags],
        "engram_kappa_bits": {str(rank): float(val) for rank, val in artifacts.engram_kappa_bits.items()},
        "anchor_segments": _batch_to_dict(artifacts.anchor_segments),
    }
    _atomic_torch_save(payload, Path(path))


def load_stage3_artifacts(
    path: Path,
    map_location: str | torch.device = "cpu",
    *,
    expected_fingerprint: str | None = None,
) -> Stage3Artifacts:
    """Загружает ``Stage3Artifacts`` с ``weights_only=True`` и опциональной сверкой отпечатка.

    Args:
        path: Путь к файлу артефактов.
        map_location: Целевое устройство для тензоров.
        expected_fingerprint: Необязательный ожидаемый ``ModelConfig.fingerprint()``.

    Returns:
        Восстановленный объект ``Stage3Artifacts``.

    Raises:
        CheckpointFingerprintMismatchError: Если отпечаток конфигурации не совпадает.
    """
    target_device = torch.device(map_location)
    payload = torch.load(Path(path), map_location=target_device, weights_only=True)
    if int(payload.get("format_version", -1)) != 1:
        raise ValueError(
            f"Неподдерживаемая версия формата Stage3Artifacts: {payload.get('format_version')!r}"
        )
    cfg_fp = str(payload["config_fingerprint"])
    if expected_fingerprint is not None and cfg_fp != expected_fingerprint:
        raise CheckpointFingerprintMismatchError(
            f"Несовпадение config_fingerprint в артефактах Этапа 3: {cfg_fp} != {expected_fingerprint}"
        )
    bases = tuple(
        LayerSVDBasis(
            u1_init=item["u1_init"].to(target_device),
            v1_init=item["v1_init"].to(target_device),
            u2_init=item["u2_init"].to(target_device),
            v2_init=item["v2_init"].to(target_device),
            s1=item["s1"].to(target_device),
            s2=item["s2"].to(target_device),
        )
        for item in payload["svd_bases"]
    )
    fisher_diags = tuple(_deserialize_lora_state(item, target_device) for item in payload["fisher_diags"])
    if len(bases) != 2 or len(fisher_diags) != 2:
        raise ValueError(
            f"Ожидается ровно 2 слоя E-TTT в Stage3Artifacts, получено: "
            f"svd_bases={len(bases)}, fisher_diags={len(fisher_diags)}."
        )
    engram_kappa = {int(rank): float(val) for rank, val in payload["engram_kappa_bits"].items()}
    anchor = _dict_to_batch(payload["anchor_segments"], target_device)
    return Stage3Artifacts(
        svd_bases=(bases[0], bases[1]),
        fisher_diags=(fisher_diags[0], fisher_diags[1]),
        engram_kappa_bits=engram_kappa,
        anchor_segments=anchor,
        config_fingerprint=cfg_fp,
        n_segments=int(payload["n_segments"]),
    )


def _capture_rng_states() -> dict[str, Any]:
    """Снимает состояния RNG PyTorch CPU/CUDA и NumPy в формате для ``weights_only=True``."""
    np_algo, np_keys, np_pos, np_has_gauss, np_cached = np.random.get_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    return {
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [state.clone() for state in cuda_states] if cuda_states is not None else None,
        "numpy": (
            str(np_algo),
            torch.from_numpy(np.asarray(np_keys, dtype=np.int64).copy()),
            int(np_pos),
            int(np_has_gauss),
            float(np_cached),
        ),
    }


def _restore_rng_states(rng_states: dict[str, Any]) -> None:
    """Восстанавливает состояния RNG PyTorch CPU/CUDA и NumPy."""
    torch.set_rng_state(rng_states["torch_cpu"].to(dtype=torch.uint8, device="cpu"))
    cuda_states = rng_states.get("torch_cuda")
    if cuda_states is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.to(dtype=torch.uint8, device="cpu") for state in cuda_states])
    np_algo, np_keys_t, np_pos, np_has_gauss, np_cached = rng_states["numpy"]
    np_keys = np_keys_t.cpu().numpy().astype(np.uint32)
    np.random.set_state((str(np_algo), np_keys, int(np_pos), int(np_has_gauss), float(np_cached)))


def _compute_session_fingerprint(model_fingerprint: str, cfg: TrainSessionConfig) -> str:
    """Вычисляет общий SHA-256 отпечаток модели и параметров сессии для защиты резюма."""
    payload = {
        "model_config_fingerprint": model_fingerprint,
        "stage": cfg.stage,
        "run_seed": cfg.run_seed,
        "total_steps": cfg.total_steps,
        "batch_size": cfg.batch_size,
        "seq_len": cfg.seq_len,
        "cal_len": cfg.cal_len,
        "eval_len": cfg.eval_len,
        "gap_steps": cfg.gap_steps,
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "grad_clip_norm": float(cfg.grad_clip_norm),
        "k_inner": cfg.k_inner,
        "lambda_vic": float(cfg.lambda_vic),
        "lambda_aux": float(cfg.lambda_aux),
        "mask_channel_prob": float(cfg.mask_channel_prob),
        "modality_dropout_p": float(cfg.modality_dropout_p),
        "beta_fisher": float(cfg.beta_fisher),
        "gamma_ewc": float(cfg.gamma_ewc),
        "max_frob_radius": None if cfg.max_frob_radius is None else float(cfg.max_frob_radius),
        "init_eta_cal": float(cfg.init_eta_cal),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _configure_stage2_requires_grad(model: MedAITTTModel) -> None:
    """Отключает ``requires_grad`` у параметров, не участвующих во внешнем шаге Этапа 2."""
    for param in model.frontend.parameters():
        param.requires_grad_(False)
    for layer in model.ssm_layers[:2]:
        for param in layer.parameters():
            param.requires_grad_(False)
    for block in model.ettt_layers:
        # p_v используется только под .detach() внутри compute_key_and_target.
        for param in block.p_v.parameters():
            param.requires_grad_(False)


class _DDPStepModule(nn.Module):
    """Объединяет прямой проход Этапа 1 и полный двухуровневый шаг Этапа 2 для DDP."""

    def __init__(self, model: MedAITTTModel, log_eta_cal: nn.Parameter) -> None:
        super().__init__()
        self.model = model
        self.log_eta_cal = log_eta_cal

    def forward(
        self,
        stage: int,
        *,
        batch_dev: TokenBatch | None = None,
        modality_dropout_p: float = 0.5,
        lambda_vic: float = 1.0,
        lambda_aux: float = 0.5,
        cal_dev: TokenBatch | None = None,
        eval_dev: TokenBatch | None = None,
        k_inner: int = 3,
        fisher_diags: tuple[LoRAFastState, LoRAFastState] | None = None,
        beta_fisher: float = 0.0,
        gamma_ewc: float = 0.0,
        max_frob_radius: float | None = 1.0,
        use_amp: bool = False,
    ) -> tuple[Tensor, ...]:
        device_type = self.log_eta_cal.device.type
        if stage == 1:
            assert batch_dev is not None
            with torch.amp.autocast(device_type=device_type, dtype=torch.float16, enabled=use_amp):
                fast_states = self.model.init_fast_states()
                out = self.model.forward_sequence(
                    batch_dev, fast_states=fast_states, modality_dropout_p=modality_dropout_p
                )
                jepa_loss = _compute_multih_jepa_loss(self.model, batch_dev, out)
                vic_loss = vicreg_loss(out.x_enc, batch_dev.valid_mask) + vicreg_loss(
                    out.h_top, batch_dev.valid_mask
                )
                aux_loss = _compute_aux_ttt_loss(self.model, batch_dev, out, fast_states)
                total_loss = jepa_loss + float(lambda_vic) * vic_loss + float(lambda_aux) * aux_loss
            return total_loss, jepa_loss.detach(), vic_loss.detach(), aux_loss.detach()

        assert cal_dev is not None and eval_dev is not None
        target_device = self.log_eta_cal.device
        eta_raw = F.softplus(self.log_eta_cal.float()).clamp(1e-6, 1.0)
        eta_pair = (eta_raw, eta_raw) if eta_raw.ndim == 0 else (eta_raw[0], eta_raw[1])
        cal_pair_mask = cal_dev.valid_mask[:, :-1] & cal_dev.valid_mask[:, 1:]
        with torch.amp.autocast(device_type=device_type, dtype=torch.float16, enabled=use_amp):
            init_states = self.model.init_fast_states()
            cal_out = self.model.forward_sequence(cal_dev, fast_states=init_states, modality_dropout_p=0.0)
            adapted_list: list[LoRAFastState] = []
            for idx, (block, pair, init_s) in enumerate(
                zip(self.model.ettt_layers, cal_out.ettt_aux_pairs, init_states)
            ):
                if bool(cal_pair_mask.any()):
                    key_cal, target_cal = block.compute_key_and_target(*pair)
                    f_diag = (
                        None
                        if fisher_diags is None
                        else _lora_state_to_device(fisher_diags[idx], target_device)
                    )
                    adapted = differentiable_inner_adapt(
                        q_batch=key_cal[cal_pair_mask],
                        target_batch=target_cal[cal_pair_mask],
                        w1_tilde=block.w1_tilde,
                        w2_tilde=block.w2_tilde,
                        init_state=init_s,
                        n_steps=k_inner,
                        lr=eta_pair[idx],
                        fisher_diag=f_diag,
                        gamma_ewc=gamma_ewc,
                        beta_fisher=beta_fisher,
                        gate_g=1.0,
                        max_frob_radius=max_frob_radius,
                        ln_weight=block.ttt_norm.weight,
                        ln_bias=block.ttt_norm.bias,
                        ln_eps=block.ttt_norm.eps,
                    )
                else:
                    adapted = init_s
                adapted_list.append(adapted)
            eval_out = self.model.forward_sequence(
                eval_dev,
                fast_states=(adapted_list[0], adapted_list[1]),
                modality_dropout_p=0.0,
            )
            eval_nll = _compute_multih_jepa_loss(self.model, eval_dev, eval_out)
        eta_mean = 0.5 * (eta_pair[0].detach() + eta_pair[1].detach())
        return eval_nll, eta_mean


class TimeBudgetSessionRunner:
    """Управляет обучением до ``max_hours`` с атомарным сохранением и строгой сверкой резюма."""

    def __init__(
        self,
        model: MedAITTTModel,
        sampler: DeterministicShardSampler,
        config: TrainSessionConfig,
        work_dir: Path,
        *,
        device: torch.device | None = None,
        fisher_diags: tuple[LoRAFastState, LoRAFastState] | None = None,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        """Инициализирует сессию обучения Этапа 1 или Этапа 2 (single-process или DDP).

        Args:
            model: Модель ``MedAITTTModel``.
            sampler: Детерминированный сэмплер шардов.
            config: Параметры сессии ``TrainSessionConfig``.
            work_dir: Директория для ``checkpoint.pt``, ``session.json`` и ``metrics.jsonl``.
            device: Целевое устройство выполнения.
            fisher_diags: Опциональные диагонали Фишера для Этапа 2.
            rank: Индекс процесса DDP (``0`` для главного или одиночного процесса).
            world_size: Число процессов DDP (``>= 1``).
        """
        if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 1:
            raise ValueError(f"Параметр world_size должен быть int >= 1, получено: {world_size!r}")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < world_size:
            raise ValueError(f"Параметр rank должен лежать в [0, {world_size}), получено: {rank!r}")
        if config.batch_size % world_size != 0:
            raise ValueError(
                f"batch_size ({config.batch_size}) должен нацело делиться на world_size ({world_size})."
            )

        self.model = model
        self.sampler = sampler
        self.config = config
        self.work_dir = Path(work_dir)
        self.device = _resolve_device(model, device)
        self.rank = rank
        self.world_size = world_size
        self.is_distributed = world_size > 1
        self.is_main_process = rank == 0
        self.fisher_diags: tuple[LoRAFastState, LoRAFastState] | None = (
            None
            if fisher_diags is None
            else (
                _lora_state_to_device(fisher_diags[0], self.device),
                _lora_state_to_device(fisher_diags[1], self.device),
            )
        )

        self.model_config_fingerprint = model.cfg.fingerprint()
        self.config_fingerprint = _compute_session_fingerprint(self.model_config_fingerprint, config)
        self.log_eta_cal = nn.Parameter(
            torch.full((2,), _inv_softplus(config.init_eta_cal), dtype=torch.float32, device=self.device)
        )
        if config.stage == 1:
            # На Этапе 1 log_eta_cal не участвует в лоссе, отключаем grad ради чистого DDP без find_unused_parameters.
            self.log_eta_cal.requires_grad_(False)
            self.optimizer: torch.optim.AdamW = torch.optim.AdamW(
                [{"params": list(model.parameters()), "lr": config.lr, "weight_decay": config.weight_decay, "lr_scale": 1.0}]
            )
        else:
            _ensure_nonzero_residual_basis(model)
            _configure_stage2_requires_grad(model)
            self.optimizer = build_stage2_optimizer(
                model, self.log_eta_cal, lr=config.lr, weight_decay=config.weight_decay
            )
        self.use_amp = self.device.type == "cuda"
        self.scaler: torch.amp.GradScaler | None = (
            torch.amp.GradScaler("cuda", init_scale=16384.0, growth_interval=500, enabled=True)
            if self.use_amp
            else None
        )
        self._step_module = _DDPStepModule(self.model, self.log_eta_cal)
        if self.is_distributed:
            device_ids = [self.device.index] if self.device.type == "cuda" else None
            self.ddp_module: DDP | None = DDP(
                self._step_module,
                device_ids=device_ids,
                find_unused_parameters=(config.stage == 2),
            )
        else:
            self.ddp_module = None
        self.global_step: int = 0
        self.last_loss: float | None = None
        self.skipped_steps: int = 0
        self._consecutive_nonfinite: int = 0
        self._ema_loss: float | None = None

    def _sync_all_finite(self, *tensors: Tensor) -> bool:
        """Проверяет конечность тензоров на всех рангах до ``backward()`` во избежание deadlock."""
        local_bad = 0 if all(bool(torch.isfinite(t).all().item()) for t in tensors) else 1
        if not self.is_distributed:
            return local_bad == 0
        flag = torch.tensor([local_bad], dtype=torch.int64, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return int(flag.item()) == 0

    def _record_step_outcome(
        self,
        *,
        step_applied: bool,
        forward_finite: bool,
        loss_value: float | None,
    ) -> None:
        """Обновляет счётчики пропусков, EMA и защитный ``last_loss`` с проверкой предохранителя."""
        if not forward_finite:
            self.skipped_steps += 1
            self._consecutive_nonfinite += 1
            if self.is_main_process:
                print(
                    f"[WARN] step={self.global_step} non-finite forward loss skipped "
                    f"(consecutive={self._consecutive_nonfinite}/{self.config.max_consecutive_nonfinite}, "
                    f"total_skipped={self.skipped_steps})",
                    flush=True,
                )
        elif not step_applied:
            self.skipped_steps += 1
            self._consecutive_nonfinite += 1
            if loss_value is not None and math.isfinite(loss_value):
                self.last_loss = loss_value
            if self.is_main_process:
                print(
                    f"[WARN] step={self.global_step} non-finite/overflow grad skipped "
                    f"(consecutive={self._consecutive_nonfinite}/{self.config.max_consecutive_nonfinite}, "
                    f"total_skipped={self.skipped_steps})",
                    flush=True,
                )
        else:
            self._consecutive_nonfinite = 0
            if loss_value is not None and math.isfinite(loss_value):
                self.last_loss = loss_value
                self._ema_loss = (
                    loss_value
                    if self._ema_loss is None
                    else (0.95 * self._ema_loss + 0.05 * loss_value)
                )

        if self._consecutive_nonfinite >= self.config.max_consecutive_nonfinite:
            raise RuntimeError(
                f"Остановка обучения: {self._consecutive_nonfinite} подряд non-finite шагов "
                f"(лимит max_consecutive_nonfinite={self.config.max_consecutive_nonfinite}). "
                "Последний валидный checkpoint.pt не перезаписан."
            )

    def _log_live_step(
        self,
        record: dict[str, Any],
        elapsed_sec: float,
        steps_in_session: int,
    ) -> None:
        """Печатает компактную строку живого мониторинга в ``stdout`` (только ``rank 0``)."""
        if not self.is_main_process or self.config.log_every <= 0:
            return
        step_num = int(record["global_step"]) + 1
        total = self.config.total_steps
        pct = 100.0 * float(step_num) / float(max(total, 1))
        step_rate = float(steps_in_session) / max(elapsed_sec, 1e-6)
        tokens_per_step = self.config.batch_size * (
            self.config.seq_len
            if self.config.stage == 1
            else (self.config.cal_len + self.config.eval_len)
        )
        tok_s = step_rate * float(tokens_per_step)
        eta_sec = float(max(total - step_num, 0)) / max(step_rate, 1e-9)
        mem_str = (
            f" mem={torch.cuda.max_memory_allocated(self.device) / (1024.0**3):.2f}G |"
            if self.device.type == "cuda"
            else ""
        )
        gnorm = record.get("grad_norm")
        gnorm_str = "nan" if gnorm is None or not math.isfinite(float(gnorm)) else f"{float(gnorm):.2f}"
        scale_val = record.get("amp_scale")
        scale_str = f" scale={int(round(float(scale_val)))}" if scale_val is not None else ""
        ema_str = "n/a" if self._ema_loss is None else f"{self._ema_loss:.4f}"
        loss_raw = record.get("loss")
        loss_str = "SKIP" if loss_raw is None else f"{float(loss_raw):.4f}"
        lr_val = float(record.get("lr", 0.0))
        if self.config.stage == 1:
            jepa = record.get("jepa_loss")
            vic = record.get("vicreg_loss")
            aux = record.get("aux_loss")
            comp = (
                f"jepa={float(jepa):.4f} vic={float(vic):.4f} aux={float(aux):.4f}"
                if jepa is not None and vic is not None and aux is not None
                else "skipped=non_finite"
            )
            head = f"loss={loss_str} (ema={ema_str})"
        else:
            eta_cal = record.get("eta_cal_mean")
            comp = f"eta_cal={float(eta_cal):.4f}" if eta_cal is not None else "skipped=non_finite"
            head = f"eval_nll={loss_str} (ema={ema_str})"
        print(
            f"[stage={self.config.stage} | step {step_num:5d}/{total} ({pct:5.1f}%)] "
            f"{head} | {comp} | gnorm={gnorm_str}{scale_str} lr={lr_val:.2e} | "
            f"{tok_s:.0f} tok/s |{mem_str} skip={self.skipped_steps} | "
            f"elapsed={_format_duration(elapsed_sec)} eta={_format_duration(eta_sec)}",
            flush=True,
        )

    def _barrier(self) -> None:
        """Синхронизирует процессы DDP, если обучение распределённое."""
        if self.is_distributed:
            dist.barrier()

    def _sync_should_stop(self, flag: bool) -> bool:
        """Транслирует решение ``rank 0`` о завершении сессии по таймеру на все ранги."""
        if not self.is_distributed:
            return flag
        tensor = torch.tensor([1 if flag else 0], dtype=torch.int64, device=self.device)
        dist.broadcast(tensor, src=0)
        return bool(tensor.item())

    def _sync_metrics(self, values: list[float]) -> list[float]:
        """Усредняет скалярные метрики по всем процессам DDP."""
        if not self.is_distributed:
            return values
        dtype = torch.float64 if self.device.type == "cpu" else torch.float32
        tensor = torch.tensor(values, dtype=dtype, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        tensor.div_(float(self.world_size))
        return [float(item) for item in tensor.tolist()]

    @property
    def checkpoint_path(self) -> Path:
        """Путь к атомарному файлу чекпоинта."""
        return self.work_dir / _CHECKPOINT_FILENAME

    @property
    def session_path(self) -> Path:
        """Путь к сводному мета-файлу ``session.json``."""
        return self.work_dir / _SESSION_FILENAME

    @property
    def metrics_path(self) -> Path:
        """Путь к журналу шагов ``metrics.jsonl``."""
        return self.work_dir / _METRICS_FILENAME

    @property
    def eta_cal(self) -> Tensor:
        """Текущие положительные скорости внутренней калибровки ``eta_cal``."""
        return F.softplus(self.log_eta_cal.detach().float()).clamp(1e-6, 1.0)

    def _validate_checkpoint(self, ckpt: dict[str, Any]) -> None:
        """Жёстко сверяет отпечаток модели и ключевые поля сессии до любого шага оптимизатора."""
        ckpt_model_fp = str(ckpt.get("model_config_fingerprint", ""))
        ckpt_cfg_fp = str(ckpt.get("config_fingerprint", ""))
        raw_ts = ckpt.get("total_steps")
        ckpt_total_steps = -1 if raw_ts is None or isinstance(raw_ts, bool) else int(raw_ts)
        if (
            ckpt_model_fp != self.model_config_fingerprint
            or ckpt_total_steps != self.config.total_steps
            or ckpt_cfg_fp != self.config_fingerprint
        ):
            raise CheckpointFingerprintMismatchError(
                "Отказ резюма: несовпадение отпечатка чекпоинта "
                f"(model={ckpt_model_fp[:12]} vs {self.model_config_fingerprint[:12]}, "
                f"total_steps={ckpt_total_steps} vs {self.config.total_steps}, "
                f"session={ckpt_cfg_fp[:12]} vs {self.config_fingerprint[:12]})."
            )

    def load_checkpoint(self) -> None:
        """Загружает чекпоинт, сверяет ``config_fingerprint`` и восстанавливает все RNG."""
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        self._validate_checkpoint(ckpt)
        self.model.load_state_dict(ckpt["model_state_dict"])
        with torch.no_grad():
            self.log_eta_cal.copy_(ckpt["log_eta_cal"].to(device=self.device, dtype=torch.float32))
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if self.scaler is not None and ckpt.get("scaler_state_dict") is not None:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.global_step = int(ckpt["global_step"])
        self.last_loss = None if ckpt.get("last_loss") is None else float(ckpt["last_loss"])
        _restore_rng_states(ckpt["rng_states"])
        if self.is_distributed and self.rank > 0:
            # Сдвигаем RNG на ненулевых рангах для независимых масок modality_dropout после резюма.
            torch.manual_seed(int(self.config.run_seed) + int(self.global_step) * 9973 + int(self.rank) * 100003)
        if self.is_main_process:
            self._truncate_metrics_before(self.global_step)
        self._barrier()

    def _build_session_summary(self, status: str, elapsed_sec: float) -> dict[str, Any]:
        """Формирует сводный словарь ``session.json``."""
        return {
            "status": status,
            "stage": int(self.config.stage),
            "global_step": int(self.global_step),
            "total_steps": int(self.config.total_steps),
            "run_seed": int(self.config.run_seed),
            "config_fingerprint": self.config_fingerprint,
            "model_config_fingerprint": self.model_config_fingerprint,
            "elapsed_sec": float(elapsed_sec),
            "max_hours": float(self.config.max_hours),
            "last_loss": self.last_loss,
            "device": str(self.device),
            "amp_enabled": self.use_amp,
            "world_size": int(self.world_size),
            "skipped_steps": int(self.skipped_steps),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    def save_checkpoint(self, status: str, elapsed_sec: float) -> dict[str, Any]:
        """Атомарно сохраняет чекпоинт и ``session.json`` в UTF-8 без BOM (только на ``rank 0``)."""
        summary = self._build_session_summary(status, elapsed_sec)
        if self.is_main_process:
            ckpt_payload: dict[str, Any] = {
                "format_version": 1,
                "config_fingerprint": self.config_fingerprint,
                "model_config_fingerprint": self.model_config_fingerprint,
                "total_steps": int(self.config.total_steps),
                "stage": int(self.config.stage),
                "run_seed": int(self.config.run_seed),
                "global_step": int(self.global_step),
                "last_loss": self.last_loss,
                "model_state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                "log_eta_cal": self.log_eta_cal.detach().cpu(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
                "rng_states": _capture_rng_states(),
            }
            _atomic_torch_save(ckpt_payload, self.checkpoint_path)
            _atomic_write_json(summary, self.session_path)
        self._barrier()
        return summary

    def _truncate_metrics_before(self, start_step: int) -> None:
        """Атомарно усекает ``metrics.jsonl`` до записей с ``global_step < start_step``.

        Исключает дубли строк и оборванный хвост JSON после аварийной остановки
        между записью метрики и сохранением следующего чекпоинта.
        """
        if not self.metrics_path.exists():
            return
        raw_lines = self.metrics_path.read_text(encoding="utf-8").splitlines()
        kept_lines: list[str] = []
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            step_val = record.get("global_step")
            if isinstance(step_val, int) and not isinstance(step_val, bool) and step_val < start_step:
                kept_lines.append(stripped)
        if kept_lines == raw_lines:
            return
        tmp_path = self.metrics_path.with_name(f"{self.metrics_path.name}.tmp")
        content = ("\n".join(kept_lines) + "\n") if kept_lines else ""
        with tmp_path.open("w", encoding="utf-8", newline="\n") as file_obj:
            file_obj.write(content)
            file_obj.flush()
            os.fsync(file_obj.fileno())
        os.replace(tmp_path, self.metrics_path)

    def _append_metrics(self, record: dict[str, Any]) -> None:
        """Дописывает строку JSON-метрик в ``metrics.jsonl`` в UTF-8 без BOM."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        with self.metrics_path.open("a", encoding="utf-8", newline="\n") as file_obj:
            file_obj.write(json.dumps(record, ensure_ascii=False) + "\n")
            file_obj.flush()

    def _execute_one_step(self) -> dict[str, Any]:
        """Выполняет один шаг текущего этапа с stateless-расписанием скорости обучения."""
        step_lr = compute_wsd_lr(self.global_step, self.config.total_steps, self.config.lr)
        for group in self.optimizer.param_groups:
            group["lr"] = step_lr * float(group.get("lr_scale", 1.0))

        self.model.train()
        self.model.zero_grad(set_to_none=True)
        self.optimizer.zero_grad(set_to_none=True)
        params_to_clip = [
            param for group in self.optimizer.param_groups for param in group["params"] if param.requires_grad
        ]
        active_scaler = self.scaler if self.use_amp else None
        amp_scale_val: float | None = float(active_scaler.get_scale()) if active_scaler is not None else None
        callable_mod: nn.Module = self._step_module if self.ddp_module is None else self.ddp_module
        cur_lr = float(self.optimizer.param_groups[0]["lr"])

        if self.config.stage == 1:
            batch = self.sampler.sample_stage1_batch(
                run_seed=self.config.run_seed,
                global_step=self.global_step,
                batch_size=self.config.batch_size,
                mask_channel_prob=self.config.mask_channel_prob,
                rank=self.rank,
                world_size=self.world_size,
            )
            batch_dev = _batch_to_device(batch, self.device)
            total_loss, jepa_loss, vic_loss, aux_loss = callable_mod(
                1,
                batch_dev=batch_dev,
                modality_dropout_p=self.config.modality_dropout_p,
                lambda_vic=self.config.lambda_vic,
                lambda_aux=self.config.lambda_aux,
                use_amp=self.use_amp,
            )
            if not self._sync_all_finite(total_loss, jepa_loss, vic_loss, aux_loss):
                self.model.zero_grad(set_to_none=True)
                self.optimizer.zero_grad(set_to_none=True)
                self._record_step_outcome(step_applied=False, forward_finite=False, loss_value=None)
                return {
                    "stage": 1,
                    "global_step": self.global_step,
                    "loss": None,
                    "jepa_loss": None,
                    "vicreg_loss": None,
                    "aux_loss": None,
                    "grad_norm": None,
                    "amp_scale": amp_scale_val,
                    "skipped": True,
                    "lr": cur_lr,
                }
            grad_norm, step_applied = _backward_clip_step(
                total_loss, self.optimizer, params_to_clip, active_scaler, self.config.grad_clip_norm
            )
            avg_total, avg_jepa, avg_vic, avg_aux = self._sync_metrics(
                [
                    float(total_loss.detach().item()),
                    float(jepa_loss.item()),
                    float(vic_loss.item()),
                    float(aux_loss.item()),
                ]
            )
            self._record_step_outcome(
                step_applied=step_applied, forward_finite=True, loss_value=avg_total
            )
            return {
                "stage": 1,
                "global_step": self.global_step,
                "loss": avg_total,
                "jepa_loss": avg_jepa,
                "vicreg_loss": avg_vic,
                "aux_loss": avg_aux,
                "grad_norm": grad_norm if math.isfinite(grad_norm) else None,
                "amp_scale": float(active_scaler.get_scale()) if active_scaler is not None else None,
                "skipped": not step_applied,
                "lr": cur_lr,
            }

        cal_batch, eval_batch = self.sampler.sample_stage2_bilevel_batch(
            run_seed=self.config.run_seed,
            global_step=self.global_step,
            batch_size=self.config.batch_size,
            cal_len=self.config.cal_len,
            eval_len=self.config.eval_len,
            gap_steps=self.config.gap_steps,
            rank=self.rank,
            world_size=self.world_size,
        )
        cal_dev = _batch_to_device(cal_batch, self.device)
        eval_dev = _batch_to_device(eval_batch, self.device)
        eval_nll, eta_mean = callable_mod(
            2,
            cal_dev=cal_dev,
            eval_dev=eval_dev,
            k_inner=self.config.k_inner,
            fisher_diags=self.fisher_diags,
            beta_fisher=self.config.beta_fisher,
            gamma_ewc=self.config.gamma_ewc,
            max_frob_radius=self.config.max_frob_radius,
            use_amp=self.use_amp,
        )
        if not self._sync_all_finite(eval_nll, eta_mean):
            self.model.zero_grad(set_to_none=True)
            self.optimizer.zero_grad(set_to_none=True)
            self._record_step_outcome(step_applied=False, forward_finite=False, loss_value=None)
            return {
                "stage": 2,
                "global_step": self.global_step,
                "loss": None,
                "eval_nll": None,
                "eta_cal_mean": None,
                "grad_norm": None,
                "amp_scale": amp_scale_val,
                "skipped": True,
                "lr": cur_lr,
            }
        grad_norm, step_applied = _backward_clip_step(
            eval_nll, self.optimizer, params_to_clip, active_scaler, self.config.grad_clip_norm
        )
        avg_nll, avg_eta = self._sync_metrics(
            [float(eval_nll.detach().item()), float(eta_mean.item())]
        )
        self._record_step_outcome(
            step_applied=step_applied, forward_finite=True, loss_value=avg_nll
        )
        return {
            "stage": 2,
            "global_step": self.global_step,
            "loss": avg_nll,
            "eval_nll": avg_nll,
            "eta_cal_mean": avg_eta,
            "grad_norm": grad_norm if math.isfinite(grad_norm) else None,
            "amp_scale": float(active_scaler.get_scale()) if active_scaler is not None else None,
            "skipped": not step_applied,
            "lr": cur_lr,
        }

    def run(self, max_steps: int | None = None) -> dict[str, Any]:
        """Запускает или продолжает обучение до ``total_steps``, ``max_steps`` или ``max_hours``."""
        if max_steps is not None and (isinstance(max_steps, bool) or max_steps <= 0):
            raise ValueError(f"Параметр max_steps должен быть None или > 0, получено: {max_steps!r}")

        if self.checkpoint_path.exists():
            self.load_checkpoint()

        if self.is_main_process and self.config.log_every > 0:
            print(
                f"[MedAITTT] start stage={self.config.stage} steps={self.global_step}/{self.config.total_steps} "
                f"world_size={self.world_size} batch={self.config.batch_size} seq_len={self.config.seq_len} "
                f"device={self.device} amp={self.use_amp} log_every={self.config.log_every}",
                flush=True,
            )

        start_time = time.monotonic()
        budget_sec = float(self.config.max_hours) * 3600.0
        steps_in_session = 0

        while self.global_step < self.config.total_steps:
            if max_steps is not None and steps_in_session >= max_steps:
                return self.save_checkpoint("paused", time.monotonic() - start_time)
            elapsed = time.monotonic() - start_time
            # Синхронизация таймера исключает расхождение рангов и зависание на barrier/all_reduce.
            if self._sync_should_stop(elapsed >= budget_sec):
                return self.save_checkpoint("time_budget_reached", elapsed)

            record = self._execute_one_step()
            if self.is_main_process:
                self._append_metrics(record)
            self.global_step += 1
            steps_in_session += 1
            if (
                self.is_main_process
                and self.config.log_every > 0
                and (
                    steps_in_session == 1
                    or self.global_step % self.config.log_every == 0
                    or self.global_step == self.config.total_steps
                )
            ):
                self._log_live_step(record, time.monotonic() - start_time, steps_in_session)
            if (
                self.global_step % self.config.checkpoint_every == 0
                and self._consecutive_nonfinite == 0
            ):
                saved_elapsed = time.monotonic() - start_time
                self.save_checkpoint("running", saved_elapsed)
                if self.is_main_process and self.config.log_every > 0:
                    loss_lbl = "none" if self.last_loss is None else f"{self.last_loss:.4f}"
                    print(
                        f"[ckpt] saved step={self.global_step}/{self.config.total_steps} "
                        f"loss={loss_lbl} skipped={self.skipped_steps} elapsed={_format_duration(saved_elapsed)}",
                        flush=True,
                    )

        return self.save_checkpoint("completed", time.monotonic() - start_time)
