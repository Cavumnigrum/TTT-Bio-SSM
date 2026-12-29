"""Чистый детерминированный сэмплер окон строго поверх TokenShardReader."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import torch

from medaittt.shards.io import TokenShardReader
from medaittt.shards.schema import NUM_CHANNELS, SubjectEntry, TokenBatch


def _require_positive_int(name: str, value: int) -> None:
    """Проверяет, что целочисленный параметр строго положителен."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Параметр {name} должен быть целым числом > 0, получено: {value!r}")


def _require_nonneg_int(name: str, value: int) -> None:
    """Проверяет, что целочисленный параметр неотрицателен."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"Параметр {name} должен быть целым числом >= 0, получено: {value!r}")


def _validate_rank_slice(batch_size: int, rank: int, world_size: int) -> tuple[int, int]:
    """Валидирует параметры шардинга глобального батча и возвращает диапазон ``[lo, hi)``."""
    _require_positive_int("world_size", world_size)
    if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < world_size:
        raise ValueError(f"Параметр rank должен лежать в [0, {world_size}), получено: {rank!r}")
    if batch_size % world_size != 0:
        raise ValueError(
            f"batch_size ({batch_size}) должен нацело делиться на world_size ({world_size})."
        )
    local_bs = batch_size // world_size
    lo = rank * local_bs
    return lo, lo + local_bs


def _derive_seed(run_seed: int, stage_tag: str, global_step: int) -> int:
    """Детерминированно преобразует ``(run_seed, stage_tag, global_step)`` в 64-битное зерно."""
    if isinstance(run_seed, bool) or not isinstance(run_seed, int):
        raise ValueError(f"Параметр run_seed должен быть int, получено: {run_seed!r}")
    _require_nonneg_int("global_step", global_step)
    payload = f"{run_seed}:{stage_tag}:{global_step}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def stack_token_batches(batches: list[TokenBatch]) -> TokenBatch:
    """Объединяет список односегментных ``TokenBatch`` вдоль батчевой оси 0.

    Args:
        batches: Непустой список объектов ``TokenBatch`` одинаковой длины окна.

    Returns:
        Единый батчированный ``TokenBatch`` с ведущим измерением ``(len(batches), ...)``.

    Raises:
        ValueError: Если список ``batches`` пуст.
    """
    if not batches:
        raise ValueError("Нельзя объединить пустой список TokenBatch.")
    return TokenBatch(
        t_sec=torch.stack([item.t_sec for item in batches], dim=0),
        dt_sec=torch.stack([item.dt_sec for item in batches], dim=0),
        x_num=torch.stack([item.x_num for item in batches], dim=0),
        m_num=torch.stack([item.m_num for item in batches], dim=0),
        delta_num=torch.stack([item.delta_num for item in batches], dim=0),
        sqi=torch.stack([item.sqi for item in batches], dim=0),
        u_exo=torch.stack([item.u_exo for item in batches], dim=0),
        m_exo=torch.stack([item.m_exo for item in batches], dim=0),
        x_wave=torch.stack([item.x_wave for item in batches], dim=0),
        m_wave=torch.stack([item.m_wave for item in batches], dim=0),
        valid_mask=torch.stack([item.valid_mask for item in batches], dim=0),
    )


def _apply_channel_mask(
    batch: TokenBatch,
    rng: np.random.Generator,
    mask_channel_prob: float,
) -> TokenBatch:
    """Случайно маскирует нумерические каналы на валидных шагах локальным генератором."""
    if mask_channel_prob == 0.0:
        return batch
    seq_len = int(batch.x_num.shape[0])
    valid_np = batch.valid_mask.numpy()
    drop_np = (rng.random((seq_len, NUM_CHANNELS)) < mask_channel_prob) & valid_np[:, None]
    if not np.any(drop_np):
        return batch
    drop_mask = torch.from_numpy(drop_np)
    return TokenBatch(
        t_sec=batch.t_sec,
        dt_sec=batch.dt_sec,
        x_num=batch.x_num.masked_fill(drop_mask, 0.0),
        m_num=batch.m_num.masked_fill(drop_mask, 0.0),
        delta_num=batch.delta_num,
        sqi=batch.sqi,
        u_exo=batch.u_exo,
        m_exo=batch.m_exo,
        x_wave=batch.x_wave,
        m_wave=batch.m_wave,
        valid_mask=batch.valid_mask,
    )


class DeterministicShardSampler:
    """Детерминированный stateless-сэмплер сегментов поверх ``TokenShardReader``.

    Каждый батч является чистой функцией от ``(run_seed, global_step)`` и не зависит от
    порядка вызовов или состояния глобальных ГСЧ NumPy/PyTorch. Класс работает только с
    физиологическими бинарными шардами и не имеет доступа к клиническим аннотациям.
    """

    def __init__(
        self,
        readers: list[TokenShardReader],
        split: str,
        seq_len: int,
    ) -> None:
        """Собирает канонический индекс субъектов заданного сплита по всем ридерам.

        Args:
            readers: Непустой список открытых объектов ``TokenShardReader``.
            split: Имя сплита (например, ``"pretrain_train"`` или ``"pretrain_val"``).
            seq_len: Длина окна макро-токенов для Этапа 1.

        Raises:
            ValueError: Если список ридеров пуст, некорректны параметры или сплит пуст.
        """
        if not readers:
            raise ValueError("Список readers не должен быть пустым.")
        if not isinstance(split, str) or not split.strip():
            raise ValueError(f"Имя сплита должно быть непустой строкой, получено: {split!r}")
        _require_positive_int("seq_len", seq_len)

        subjects: list[tuple[int, SubjectEntry]] = []
        for reader_idx, reader in enumerate(readers):
            for entry in reader.list_subjects(split):
                subjects.append((reader_idx, entry))
        if not subjects:
            raise ValueError(f"В переданных шардах не найдено ни одного субъекта для сплита {split!r}.")

        # Каноническая сортировка устраняет зависимость от порядка записей в манифестах.
        subjects.sort(key=lambda item: (item[0], item[1].dataset_id, item[1].subject_id))
        self.readers: tuple[TokenShardReader, ...] = tuple(readers)
        self.split: str = split
        self.seq_len: int = seq_len
        self._subjects: tuple[tuple[int, SubjectEntry], ...] = tuple(subjects)

    def sample_stage1_batch(
        self,
        run_seed: int,
        global_step: int,
        batch_size: int,
        mask_channel_prob: float = 0.3,
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> TokenBatch:
        """Сэмплирует воспроизводимый батч Этапа 1 без мутации внутреннего или глобального RNG.

        При ``world_size > 1`` прокручивает ГСЧ для всего глобального батча, но читает с диска
        только срез текущего ``rank``, сохраняя побитовую эквивалентность однопроцессному запуску.

        Args:
            run_seed: Зерно эксперимента.
            global_step: Глобальный номер шага обучения (``>= 0``).
            batch_size: Глобальное число сегментов в батче (``>= 1``, кратно ``world_size``).
            mask_channel_prob: Вероятность случайного маскирования канала в ``[0.0, 1.0]``.
            rank: Индекс текущего процесса DDP (``0 <= rank < world_size``).
            world_size: Число процессов DDP (``>= 1``).

        Returns:
            Батчированный ``TokenBatch`` с формами ``(batch_size // world_size, seq_len, ...)``.

        Raises:
            ValueError: Если параметры батча, DDP-среза или вероятности маскирования некорректны.
        """
        _require_positive_int("batch_size", batch_size)
        lo, hi = _validate_rank_slice(batch_size, rank, world_size)
        if (
            isinstance(mask_channel_prob, bool)
            or not isinstance(mask_channel_prob, (int, float))
            or not math.isfinite(mask_channel_prob)
            or not 0.0 <= float(mask_channel_prob) <= 1.0
        ):
            raise ValueError(
                f"Параметр mask_channel_prob должен лежать в [0.0, 1.0], получено: {mask_channel_prob!r}"
            )

        rng = np.random.default_rng(_derive_seed(run_seed, "stage1", global_step))
        prob = float(mask_channel_prob)
        items: list[TokenBatch] = []
        n_subjects = len(self._subjects)
        for idx in range(batch_size):
            reader_idx, entry = self._subjects[int(rng.integers(0, n_subjects))]
            max_start = entry.n_tokens - self.seq_len
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            if lo <= idx < hi:
                window = self.readers[reader_idx].read_window(entry.subject_idx, start, self.seq_len)
                items.append(_apply_channel_mask(window, rng, prob))
            elif prob != 0.0:
                # Холостая выборка сохраняет идентичный поток ГСЧ для последующих рангов.
                rng.random((self.seq_len, NUM_CHANNELS))
        return stack_token_batches(items)

    def sample_stage2_bilevel_batch(
        self,
        run_seed: int,
        global_step: int,
        batch_size: int,
        cal_len: int,
        eval_len: int,
        gap_steps: int = 12,
        *,
        rank: int = 0,
        world_size: int = 1,
    ) -> tuple[TokenBatch, TokenBatch]:
        """Сэмплирует хронологические пары ``(cal_batch, eval_batch)`` с защитным зазором.

        Отбирает исключительно субъектов с длиной траектории не менее
        ``cal_len + gap_steps + eval_len``.

        Args:
            run_seed: Зерно эксперимента.
            global_step: Глобальный номер шага мета-обучения (``>= 0``).
            batch_size: Глобальное число пар в батче (``>= 1``, кратно ``world_size``).
            cal_len: Длина калибровочного сегмента ``T_cal`` в макро-токенах.
            eval_len: Длина оценочного сегмента ``T_eval`` в макро-токенах.
            gap_steps: Число пропускаемых токенов между ``T_cal`` и ``T_eval``.
            rank: Индекс текущего процесса DDP (``0 <= rank < world_size``).
            world_size: Число процессов DDP (``>= 1``).

        Returns:
            Кортеж ``(cal_batch, eval_batch)`` локального среза размера ``batch_size // world_size``.

        Raises:
            ValueError: Если нет ни одного субъекта достаточной длины или параметры некорректны.
        """
        _require_positive_int("batch_size", batch_size)
        lo, hi = _validate_rank_slice(batch_size, rank, world_size)
        _require_positive_int("cal_len", cal_len)
        _require_positive_int("eval_len", eval_len)
        _require_nonneg_int("gap_steps", gap_steps)

        total_len = cal_len + gap_steps + eval_len
        eligible = [item for item in self._subjects if item[1].n_tokens >= total_len]
        if not eligible:
            raise ValueError(
                f"Нет субъектов в сплите {self.split!r} с длиной >= {total_len} "
                f"(cal_len={cal_len}, gap_steps={gap_steps}, eval_len={eval_len})."
            )

        rng = np.random.default_rng(_derive_seed(run_seed, "stage2", global_step))
        cal_items: list[TokenBatch] = []
        eval_items: list[TokenBatch] = []
        n_eligible = len(eligible)
        for idx in range(batch_size):
            reader_idx, entry = eligible[int(rng.integers(0, n_eligible))]
            max_start = entry.n_tokens - total_len
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            if lo <= idx < hi:
                reader = self.readers[reader_idx]
                cal_items.append(reader.read_window(entry.subject_idx, start, cal_len))
                eval_items.append(
                    reader.read_window(entry.subject_idx, start + cal_len + gap_steps, eval_len)
                )
        return stack_token_batches(cal_items), stack_token_batches(eval_items)
