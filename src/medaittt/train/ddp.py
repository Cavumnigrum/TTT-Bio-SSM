"""Многопроцессный DDP-запускатель сессий обучения MedAITTT (NCCL на CUDA, Gloo на CPU)."""

from __future__ import annotations

import json
import os
import socket
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from medaittt.config import ModelConfig
from medaittt.model.backbone import MedAITTTModel
from medaittt.shards.io import TokenShardReader
from medaittt.train.sampler import DeterministicShardSampler
from medaittt.train.stages import (
    CheckpointFingerprintMismatchError,
    TimeBudgetSessionRunner,
    TrainSessionConfig,
    load_stage3_artifacts,
)


def _find_free_local_port() -> int:
    """Резервирует и освобождает свободный локальный TCP-порт для rendezvous DDP."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _build_model_config(preset: str) -> ModelConfig:
    """Создаёт ``ModelConfig`` по имени пресета."""
    if preset == "tiny":
        return ModelConfig.tiny()
    if preset == "base_12m":
        return ModelConfig.base_12m()
    raise ValueError(f"Неизвестный пресет модели: {preset!r}. Допустимы: ('tiny', 'base_12m').")


def resolve_ddp_world_size(
    nproc_spec: str | int,
    batch_size: int,
    use_cpu: bool,
) -> int:
    """Вычисляет число параллельных процессов DDP с проверкой делимости ``batch_size``.

    Args:
        nproc_spec: Строка ``"auto"`` либо положительное целое число процессов (``"2"``, ``2``).
        batch_size: Глобальный размер батча (должен делиться на ``world_size``).
        use_cpu: Если ``True``, автовыбор возвращает ``1``, а явное значение работает на ``gloo``.

    Returns:
        Число процессов ``world_size >= 1``.

    Raises:
        ValueError: Если значение ``nproc_spec`` некорректно, не делит ``batch_size``
            или превышает число доступных CUDA-устройств.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size должен быть int > 0, получено: {batch_size!r}")
    if isinstance(nproc_spec, bool):
        raise ValueError(f"nproc не должен быть bool: {nproc_spec!r}")

    spec = str(nproc_spec).strip().lower()
    if spec == "auto":
        if use_cpu or not torch.cuda.is_available():
            return 1
        gpu_count = int(torch.cuda.device_count())
        if gpu_count <= 1:
            return 1
        # Выбираем наибольший делитель batch_size <= gpu_count, чтобы не падать на некратных батчах.
        for candidate in range(gpu_count, 0, -1):
            if batch_size % candidate == 0:
                return candidate
        return 1

    try:
        world_size = int(spec)
    except ValueError as exc:
        raise ValueError(f"Ожидалось 'auto' или целое число >= 1 для --nproc, получено: {nproc_spec!r}") from exc
    if world_size < 1:
        raise ValueError(f"Параметр --nproc должен быть >= 1, получено: {world_size}")
    if batch_size % world_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) должен нацело делиться на world_size ({world_size})."
        )
    if world_size > 1 and not use_cpu:
        if not torch.cuda.is_available():
            raise ValueError("Запрошен многопроцессный CUDA DDP, но CUDA недоступна.")
        gpu_count = int(torch.cuda.device_count())
        if world_size > gpu_count:
            raise ValueError(
                f"Запрошено {world_size} GPU-процессов DDP, но доступно устройств CUDA: {gpu_count}."
            )
    return world_size


def _resolve_backend(backend: str, use_cpu: bool) -> str:
    """Выбирает бэкенд ``torch.distributed`` (``nccl`` на CUDA, ``gloo`` на CPU)."""
    spec = backend.strip().lower()
    if spec == "auto":
        return "gloo" if (use_cpu or not torch.cuda.is_available()) else "nccl"
    if spec not in ("nccl", "gloo"):
        raise ValueError(f"Неподдерживаемый backend DDP: {backend!r}. Допустимы: ('auto', 'nccl', 'gloo').")
    if spec == "nccl" and (use_cpu or not torch.cuda.is_available()):
        raise ValueError("Backend 'nccl' требует CUDA (несовместим с use_cpu=True).")
    return spec


def _init_process_group_compat(init_kwargs: dict[str, Any]) -> None:
    """Инициализирует процесс-группу DDP с откатом ``use_libuv=0`` для сборок без ``libuv``."""
    try:
        dist.init_process_group(**init_kwargs)
    except RuntimeError as exc:
        method = str(init_kwargs.get("init_method", ""))
        if "libuv" not in str(exc).lower() or "?" in method:
            raise
        # Windows-сборки PyTorch без libuv требуют явного отключения use_libuv; на PyTorch >= 2.16 эта ветка не вызывается.
        retry_kwargs = dict(init_kwargs)
        if method == "env://":
            os.environ["USE_LIBUV"] = "0"
        else:
            retry_kwargs["init_method"] = f"{method}?use_libuv=0"
        dist.init_process_group(**retry_kwargs)


def _ddp_worker(
    local_rank: int,
    payload: dict[str, Any],
) -> None:
    """Точка входа одного процесса DDP (совместима с ``mp.spawn`` и ``torchrun``)."""
    rank = int(payload["rank_override"]) if payload["rank_override"] is not None else local_rank
    world_size = int(payload["world_size"])
    use_cpu = bool(payload["use_cpu"])
    backend = str(payload["backend"])
    init_method = str(payload["init_method"])

    if not use_cpu and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cpu")

    if backend == "gloo" and sys.platform == "win32" and init_method.startswith("tcp://127.0.0.1:"):
        # На Windows с VPN/TAP-адаптерами gloo без явного loopback-интерфейса зависает при сборке кольца.
        os.environ.setdefault("GLOO_SOCKET_IFNAME", "Loopback Pseudo-Interface 1")

    init_kwargs: dict[str, Any] = {
        "backend": backend,
        "init_method": init_method,
        "rank": rank,
        "world_size": world_size,
    }
    if backend == "nccl" and device.type == "cuda":
        # Явный device_id устраняет UserWarning в barrier() на много-GPU хостах.
        init_kwargs["device_id"] = device
    _init_process_group_compat(init_kwargs)
    readers: list[TokenShardReader] = []
    try:
        session_cfg = TrainSessionConfig(**payload["session_cfg"])
        torch.manual_seed(session_cfg.run_seed)
        cfg = _build_model_config(str(payload["preset"]))
        model = MedAITTTModel(cfg)
        if rank > 0:
            # После общей инициализации весов разводим RNG для независимого modality_dropout по рангам.
            torch.manual_seed(int(session_cfg.run_seed) + rank * 100003)

        init_from = payload["init_from"]
        if init_from is not None:
            init_ckpt = torch.load(Path(str(init_from)), map_location="cpu", weights_only=True)
            if str(init_ckpt.get("model_config_fingerprint", "")) != cfg.fingerprint():
                raise CheckpointFingerprintMismatchError(
                    "Несовпадение отпечатка в --init-from чекпоинте."
                )
            model.load_state_dict(init_ckpt["model_state_dict"])

        fisher_diags = None
        fisher_from = payload["fisher_from"]
        if fisher_from is not None:
            stage3 = load_stage3_artifacts(
                Path(str(fisher_from)),
                map_location="cpu",
                expected_fingerprint=cfg.fingerprint(),
            )
            fisher_diags = stage3.fisher_diags
            for block, basis in zip(model.ettt_layers, stage3.svd_bases):
                block.install_gradient_svd_basis(
                    basis.u1_init, basis.v1_init, basis.u2_init, basis.v2_init
                )
            if rank == 0 and session_cfg.beta_fisher == 0.0 and session_cfg.gamma_ewc == 0.0:
                print(
                    "Предупреждение: указан --fisher-from, но beta_fisher=0.0 и gamma_ewc=0.0; "
                    "диагональ Фишера не будет влиять на шаги адаптации.",
                    file=sys.stderr,
                )

        readers = [TokenShardReader(Path(str(p))) for p in payload["shard_dirs"]]
        sampler = DeterministicShardSampler(
            readers,
            split=str(payload["split"]),
            seq_len=session_cfg.seq_len,
        )
        model.to(device)
        runner = TimeBudgetSessionRunner(
            model=model,
            sampler=sampler,
            config=session_cfg,
            work_dir=Path(str(payload["work_dir"])),
            device=device,
            fisher_diags=fisher_diags,
            rank=rank,
            world_size=world_size,
        )
        runner.run(max_steps=payload["max_steps"])
    finally:
        for reader in readers:
            reader.close()
        if dist.is_initialized():
            dist.destroy_process_group()


def run_ddp_train_session(
    *,
    preset: str,
    shard_dirs: Sequence[Path | str],
    split: str,
    session_cfg: TrainSessionConfig,
    work_dir: Path | str,
    world_size: int,
    backend: str = "auto",
    use_cpu: bool = False,
    max_steps: int | None = None,
    init_from: Path | str | None = None,
    fisher_from: Path | str | None = None,
) -> dict[str, Any]:
    """Запускает многопроцессную DDP-сессию через ``torchrun`` или ``mp.spawn``.

    Args:
        preset: Пресет архитектуры (``"tiny"`` или ``"base_12m"``).
        shard_dirs: Последовательность каталогов шардов ShardFormat v1.
        split: Имя сплита для ``DeterministicShardSampler``.
        session_cfg: Конфигурация сессии ``TrainSessionConfig``.
        work_dir: Каталог для ``checkpoint.pt``, ``session.json`` и ``metrics.jsonl``.
        world_size: Число процессов DDP (``>= 2``).
        backend: Бэкенд распределённого обучения (``"auto"``, ``"nccl"`` или ``"gloo"``).
        use_cpu: Принудительный режим CPU (``gloo``).
        max_steps: Необязательное ограничение шагов в текущей сессии.
        init_from: Опциональный путь к чекпоинту Этапа 1 для старта Этапа 2.
        fisher_from: Опциональный путь к артефактам Этапа 3.

    Returns:
        Словарь ``session.json``, записанный процессом ``rank 0``.
    """
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 2:
        raise ValueError(f"run_ddp_train_session требует world_size >= 2, получено: {world_size!r}")
    if session_cfg.batch_size % world_size != 0:
        raise ValueError(
            f"batch_size ({session_cfg.batch_size}) должен нацело делиться на world_size ({world_size})."
        )
    eff_backend = _resolve_backend(backend, use_cpu)
    work_path = Path(work_dir)
    base_payload: dict[str, Any] = {
        "preset": str(preset),
        "shard_dirs": [str(Path(p)) for p in shard_dirs],
        "split": str(split),
        "session_cfg": asdict(session_cfg),
        "work_dir": str(work_path),
        "world_size": int(world_size),
        "backend": eff_backend,
        "use_cpu": bool(use_cpu),
        "max_steps": max_steps,
        "init_from": None if init_from is None else str(Path(init_from)),
        "fisher_from": None if fisher_from is None else str(Path(fisher_from)),
        "init_method": "",
        "rank_override": None,
    }

    env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if env_world_size > 1:
        env_rank = int(os.environ["RANK"])
        env_local_rank = int(os.environ.get("LOCAL_RANK", str(env_rank)))
        base_payload["world_size"] = env_world_size
        base_payload["init_method"] = "env://"
        base_payload["rank_override"] = env_rank
        _ddp_worker(env_local_rank, base_payload)
    else:
        port = _find_free_local_port()
        base_payload["init_method"] = f"tcp://127.0.0.1:{port}"
        mp.spawn(_ddp_worker, args=(base_payload,), nprocs=world_size, join=True)

    session_path = work_path / "session.json"
    return json.loads(session_path.read_text(encoding="utf-8"))
