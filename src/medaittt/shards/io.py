"""Потоковая запись и O(1) memory-mapped чтение шардов ShardFormat v1."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import BinaryIO

import numpy as np
import torch

from medaittt.shards.schema import (
    EXO_DIM,
    EXO_MASK_DIM,
    NO_WAVE_OFFSET,
    NUM_CHANNELS,
    SHARD_FORMAT_VERSION,
    TOKEN_DTYPE,
    WAVE_CHANNELS,
    WAVE_DTYPE,
    WAVE_SAMPLES,
    SubjectEntry,
    TokenBatch,
    assign_subject_split,
)

_MANIFEST_NAME = "manifest.json"
_TOKENS_NAME = "tokens.bin"
_WAVES_NAME = "waves.fp16.bin"


def _validate_tokens_dtype(dtype: np.dtype) -> None:
    """Проверяет имена, формы и скалярные типы всех субполей на соответствие TOKEN_DTYPE."""
    if (
        dtype.names != TOKEN_DTYPE.names
        or dtype.fields is None
        or TOKEN_DTYPE.fields is None
        or TOKEN_DTYPE.names is None
    ):
        raise ValueError("Ожидался одномерный структурированный массив со схемой TOKEN_DTYPE.")

    for field_name in TOKEN_DTYPE.names:
        actual_field = dtype.fields[field_name][0]
        expected_field = TOKEN_DTYPE.fields[field_name][0]
        if actual_field.shape != expected_field.shape:
            raise ValueError(
                f"Неверная форма субполя {field_name}: {actual_field.shape} != {expected_field.shape}."
            )
        actual_base = actual_field.subdtype[0] if actual_field.subdtype is not None else actual_field
        expected_base = (
            expected_field.subdtype[0] if expected_field.subdtype is not None else expected_field
        )
        if actual_base.newbyteorder("<") != expected_base:
            raise ValueError(
                f"Неверный тип субполя {field_name}: {actual_base} != {expected_base}."
            )


class TokenShardWriter:
    """Потоковый писатель бинарного шарда макро-токенов и опциональных волн.

    Файл ``waves.fp16.bin`` создаётся лениво только при наличии хотя бы одного
    волнового окна, поэтому чисто нумерические шарды не содержат пустых файлов волн.
    """

    def __init__(
        self,
        shard_dir: Path,
        *,
        dataset_id: str | None = None,
        val_ratio: float = 0.15,
        schema_version: int = SHARD_FORMAT_VERSION,
    ) -> None:
        """Инициализирует писатель шарда в указанной директории.

        Args:
            shard_dir: Директория для записи ``manifest.json``, ``tokens.bin`` и волн.
            dataset_id: Идентификатор датасета по умолчанию для добавляемых субъектов.
            val_ratio: Доля валидационного сплита для детерминированного разбиения.
            schema_version: Версия контракта шардов (поддерживается только 1).

        Raises:
            ValueError: Если версия схемы не поддерживается или val_ratio вне [0.0, 1.0].
        """
        if schema_version != SHARD_FORMAT_VERSION:
            raise ValueError(
                f"Неподдерживаемая версия схемы шарда: {schema_version}, ожидается {SHARD_FORMAT_VERSION}."
            )
        if isinstance(val_ratio, bool) or not 0.0 <= val_ratio <= 1.0:
            raise ValueError(f"Параметр val_ratio должен лежать в [0.0, 1.0], получено: {val_ratio!r}")

        self._shard_dir = Path(shard_dir)
        self._shard_dir.mkdir(parents=True, exist_ok=True)
        self._dataset_id = dataset_id
        self._val_ratio = val_ratio
        self._schema_version = schema_version

        self._tokens_tmp_path = self._shard_dir / f"{_TOKENS_NAME}.tmp"
        self._waves_tmp_path = self._shard_dir / f"{_WAVES_NAME}.tmp"
        self._manifest_tmp_path = self._shard_dir / f"{_MANIFEST_NAME}.tmp"
        # Пишем во временные файлы, чтобы обрыв (например, Ctrl+C) не повредил готовый шард.
        self._tokens_file: BinaryIO | None = self._tokens_tmp_path.open("wb")
        self._waves_file: BinaryIO | None = None
        self._subjects: list[SubjectEntry] = []
        self._seen_keys: set[tuple[str, str]] = set()
        self._token_count = 0
        self._wave_count = 0
        self._finalized = False

    def __enter__(self) -> TokenShardWriter:
        """Возвращает писатель для использования в контекстном менеджере."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Закрывает открытые файловые дескрипторы при выходе из контекста."""
        self.close()

    def _prepare_waves(
        self,
        tokens_arr: np.ndarray,
        waves: np.ndarray | None,
        wave_indices: np.ndarray | None,
    ) -> np.ndarray | None:
        """Нормализует волновой массив и проставляет смещения wave_offset в токенах."""
        n_tokens = len(tokens_arr)
        if waves is None:
            if wave_indices is not None:
                raise ValueError("Нельзя передавать wave_indices, если waves=None.")
            tokens_arr["wave_offset"] = NO_WAVE_OFFSET
            return None

        waves_arr = np.asarray(waves, dtype=WAVE_DTYPE)
        if waves_arr.ndim != 3 or waves_arr.shape[1:] != (WAVE_CHANNELS, WAVE_SAMPLES):
            raise ValueError(
                f"Ожидалась форма waves (K, {WAVE_CHANNELS}, {WAVE_SAMPLES}), получено: {waves_arr.shape}"
            )
        k_waves = int(waves_arr.shape[0])
        if k_waves == 0:
            if wave_indices is not None and len(wave_indices) != 0:
                raise ValueError("Длина wave_indices не совпадает с нулевым числом волновых окон.")
            tokens_arr["wave_offset"] = NO_WAVE_OFFSET
            return None

        if wave_indices is not None:
            idx = np.asarray(wave_indices)
            if idx.ndim != 1 or not np.issubdtype(idx.dtype, np.integer):
                raise ValueError("Параметр wave_indices должен быть одномерным целочисленным массивом.")
            if len(idx) != k_waves:
                raise ValueError(
                    f"Длина wave_indices ({len(idx)}) не совпадает с числом волн ({k_waves})."
                )
            if np.any(idx < 0) or np.any(idx >= n_tokens):
                raise ValueError(f"Индексы wave_indices выходят за границы [0, {n_tokens}).")
            if len(np.unique(idx)) != k_waves:
                raise ValueError("Массив wave_indices содержит дублирующиеся индексы.")
            tokens_arr["wave_offset"] = NO_WAVE_OFFSET
            tokens_arr["wave_offset"][idx] = np.arange(
                self._wave_count, self._wave_count + k_waves, dtype=np.int64
            )
            return np.ascontiguousarray(waves_arr)

        if k_waves == n_tokens:
            tokens_arr["wave_offset"] = np.arange(
                self._wave_count, self._wave_count + n_tokens, dtype=np.int64
            )
            return np.ascontiguousarray(waves_arr)

        present_mask = tokens_arr["wave_offset"] >= 0
        local_offsets = tokens_arr["wave_offset"][present_mask]
        if len(local_offsets) == 0:
            raise ValueError(
                "Неоднозначное соответствие волн при k_waves < n_tokens: "
                "укажите wave_indices или локальные смещения wave_offset в [0, k_waves)."
            )
        if len(local_offsets) != k_waves:
            raise ValueError(
                f"Число волновых окон ({k_waves}) должно совпадать с n_tokens ({n_tokens}) "
                f"или числом wave_offset >= 0 ({len(local_offsets)})."
            )
        if np.any(local_offsets >= k_waves) or len(np.unique(local_offsets)) != k_waves:
            raise ValueError(
                f"Локальные смещения wave_offset должны быть уникальными и лежать в [0, {k_waves})."
            )
        tokens_arr["wave_offset"][present_mask] = self._wave_count + local_offsets
        return np.ascontiguousarray(waves_arr)

    def append_subject(
        self,
        subject_id: str,
        tokens: np.ndarray,
        waves: np.ndarray | None = None,
        *,
        dataset_id: str | None = None,
        split: str | None = None,
        wave_indices: np.ndarray | None = None,
    ) -> SubjectEntry:
        """Добавляет токены и опциональные волны одного субъекта в бинарный шард.

        Args:
            subject_id: Уникальный идентификатор субъекта внутри датасета.
            tokens: Одномерный структурированный массив типа ``TOKEN_DTYPE``.
            waves: Опциональный массив волновых окон формы (K, 4, 320).
            dataset_id: Переопределение идентификатора датасета для этого субъекта.
            split: Необязательное явное имя сплита вместо вычисления по хешу.
            wave_indices: Индексы токенов для разреженной записи волн.

        Returns:
            Зарегистрированная запись ``SubjectEntry``.

        Raises:
            RuntimeError: Если писатель уже финализирован или закрыт.
            ValueError: Если входы некорректны или субъект уже добавлен.
        """
        if self._finalized or self._tokens_file is None:
            raise RuntimeError("Нельзя добавлять субъектов после finalize() или close().")

        eff_dataset_id = self._dataset_id if dataset_id is None else dataset_id
        if not eff_dataset_id or not subject_id:
            raise ValueError("Параметры dataset_id и subject_id должны быть непустыми строками.")
        key = (eff_dataset_id, subject_id)
        if key in self._seen_keys:
            raise ValueError(f"Субъект уже записан в шард: {eff_dataset_id}:{subject_id}")

        raw_tokens = np.asarray(tokens)
        if raw_tokens.ndim != 1:
            raise ValueError("Ожидался одномерный структурированный массив со схемой TOKEN_DTYPE.")
        _validate_tokens_dtype(raw_tokens.dtype)
        n_tokens = int(raw_tokens.shape[0])
        if n_tokens <= 0:
            raise ValueError("Траектория субъекта должна содержать хотя бы один макро-токен.")

        tokens_arr = np.ascontiguousarray(raw_tokens.astype(TOKEN_DTYPE, copy=True))
        waves_arr = self._prepare_waves(tokens_arr, waves, wave_indices)

        self._tokens_file.write(tokens_arr.tobytes())
        has_waves = waves_arr is not None
        if waves_arr is not None:
            if self._waves_file is None:
                self._waves_file = self._waves_tmp_path.open("wb")
            self._waves_file.write(waves_arr.tobytes())
            self._wave_count += int(waves_arr.shape[0])

        eff_split = (
            assign_subject_split(eff_dataset_id, subject_id, val_ratio=self._val_ratio)
            if split is None
            else split
        )
        entry = SubjectEntry(
            subject_idx=len(self._subjects),
            dataset_id=eff_dataset_id,
            subject_id=subject_id,
            split=eff_split,
            token_offset=self._token_count,
            n_tokens=n_tokens,
            has_waves=has_waves,
        )
        self._subjects.append(entry)
        self._seen_keys.add(key)
        self._token_count += n_tokens
        return entry

    def _close_handles(self) -> None:
        """Сбрасывает буферы на диск и закрывает открытые временные файловые дескрипторы."""
        for attr_name in ("_tokens_file", "_waves_file"):
            handle: BinaryIO | None = getattr(self, attr_name)
            if handle is not None:
                try:
                    handle.flush()
                    os.fsync(handle.fileno())
                finally:
                    handle.close()
                    setattr(self, attr_name, None)

    def finalize(self) -> Path:
        """Синхронизирует временные файлы и атомарно заменяет шард с ``manifest.json`` без BOM.

        Returns:
            Путь к записанному файлу ``manifest.json``.

        Raises:
            RuntimeError: Если шард уже был финализирован.
            ValueError: Если в шард не добавлен ни один субъект.
        """
        if self._finalized:
            raise RuntimeError("Метод finalize() уже был вызван для этого шарда.")
        if not self._subjects:
            raise ValueError("Нельзя финализировать пустой шард без субъектов.")

        self._close_handles()
        manifest = {
            "schema_version": self._schema_version,
            "dataset_id": self._dataset_id if self._dataset_id is not None else "mixed",
            "token_dtype_itemsize": int(TOKEN_DTYPE.itemsize),
            "total_tokens": int(self._token_count),
            "total_waves": int(self._wave_count),
            "has_waves": self._wave_count > 0,
            "subjects": [asdict(subj) for subj in self._subjects],
        }
        manifest_path = self._shard_dir / _MANIFEST_NAME
        with self._manifest_tmp_path.open("w", encoding="utf-8", newline="\n") as mf:
            mf.write(json.dumps(manifest, indent=2, ensure_ascii=False))
            mf.flush()
            os.fsync(mf.fileno())

        os.replace(self._tokens_tmp_path, self._shard_dir / _TOKENS_NAME)
        waves_path = self._shard_dir / _WAVES_NAME
        if self._wave_count > 0:
            os.replace(self._waves_tmp_path, waves_path)
        else:
            # При перекомпиляции без волн удаляем старый файл, чтобы не оставлять висячие данные.
            self._waves_tmp_path.unlink(missing_ok=True)
            waves_path.unlink(missing_ok=True)
        os.replace(self._manifest_tmp_path, manifest_path)
        self._finalized = True
        return manifest_path

    def close(self) -> None:
        """Закрывает открытые дескрипторы и удаляет незавершённые временные файлы."""
        self._close_handles()
        if not self._finalized:
            self._tokens_tmp_path.unlink(missing_ok=True)
            self._waves_tmp_path.unlink(missing_ok=True)
            self._manifest_tmp_path.unlink(missing_ok=True)


class TokenShardReader:
    """Читатель шарда ShardFormat v1 с O(1) memory-mapped доступом к токенам и волнам.

    Класс работает исключительно с бинарным представлением физиологических сигналов
    и манифестом субъектов без доступа к внешним клиническим аннотациям.
    """

    def __init__(self, shard_dir: Path) -> None:
        """Открывает шард в режиме только для чтения через ``np.memmap``.

        Args:
            shard_dir: Директория шарда с ``manifest.json`` и ``tokens.bin``.

        Raises:
            ValueError: Если версия схемы, размеры файлов или манифест невалидны.
            FileNotFoundError: Если обязательные файлы шарда отсутствуют.
        """
        self._shard_dir = Path(shard_dir)
        self._tokens_mmap: np.memmap | None = None
        self._waves_mmap: np.memmap | None = None
        manifest_path = self._shard_dir / _MANIFEST_NAME
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        schema_version = int(manifest["schema_version"])
        if schema_version != SHARD_FORMAT_VERSION:
            raise ValueError(
                f"Неподдерживаемая версия схемы шарда: {schema_version}, ожидается {SHARD_FORMAT_VERSION}."
            )
        itemsize = int(manifest["token_dtype_itemsize"])
        if itemsize != TOKEN_DTYPE.itemsize:
            raise ValueError(
                f"Размер записи токена ({itemsize}) не совпадает с TOKEN_DTYPE ({TOKEN_DTYPE.itemsize})."
            )

        self._total_tokens = int(manifest["total_tokens"])
        self._total_waves = int(manifest["total_waves"])
        if self._total_tokens <= 0:
            raise ValueError("Шард не содержит токенов (total_tokens <= 0).")
        if self._total_waves < 0:
            raise ValueError(f"Некорректное число волн в манифесте (total_waves={self._total_waves}).")

        tokens_path = self._shard_dir / _TOKENS_NAME
        expected_tokens_bytes = self._total_tokens * TOKEN_DTYPE.itemsize
        actual_tokens_bytes = tokens_path.stat().st_size
        if actual_tokens_bytes != expected_tokens_bytes:
            raise ValueError(
                f"Некорректный размер {_TOKENS_NAME}: {actual_tokens_bytes} != {expected_tokens_bytes}."
            )
        self._tokens_mmap = np.memmap(
            tokens_path,
            dtype=TOKEN_DTYPE,
            mode="r",
            shape=(self._total_tokens,),
        )

        # После открытия tokens.bin любые ошибки обязаны закрыть mmap во избежание утечки handle на Windows.
        try:
            if self._total_waves > 0:
                waves_path = self._shard_dir / _WAVES_NAME
                expected_waves_bytes = (
                    self._total_waves * WAVE_CHANNELS * WAVE_SAMPLES * WAVE_DTYPE.itemsize
                )
                actual_waves_bytes = waves_path.stat().st_size
                if actual_waves_bytes != expected_waves_bytes:
                    raise ValueError(
                        f"Некорректный размер {_WAVES_NAME}: {actual_waves_bytes} != {expected_waves_bytes}."
                    )
                self._waves_mmap = np.memmap(
                    waves_path,
                    dtype=WAVE_DTYPE,
                    mode="r",
                    shape=(self._total_waves, WAVE_CHANNELS, WAVE_SAMPLES),
                )

            self._subjects: list[SubjectEntry] = []
            for item in manifest["subjects"]:
                entry = SubjectEntry(
                    subject_idx=int(item["subject_idx"]),
                    dataset_id=str(item["dataset_id"]),
                    subject_id=str(item["subject_id"]),
                    split=str(item["split"]),
                    token_offset=int(item["token_offset"]),
                    n_tokens=int(item["n_tokens"]),
                    has_waves=bool(item["has_waves"]),
                )
                if (
                    entry.token_offset < 0
                    or entry.n_tokens <= 0
                    or entry.token_offset + entry.n_tokens > self._total_tokens
                ):
                    raise ValueError(
                        f"Некорректные границы субъекта {entry.subject_id}: "
                        f"offset={entry.token_offset}, n_tokens={entry.n_tokens}, total={self._total_tokens}."
                    )
                self._subjects.append(entry)
        except Exception:
            self.close()
            raise

    def __enter__(self) -> TokenShardReader:
        """Возвращает читатель для использования в контекстном менеджере."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Освобождает memory-mapped отображения при выходе из контекста."""
        self.close()

    def list_subjects(self, split: str | None = None) -> list[SubjectEntry]:
        """Возвращает список субъектов шарда, опционально отфильтрованный по сплиту.

        Args:
            split: Имя сплита для фильтрации или ``None`` для получения всех субъектов.

        Returns:
            Список объектов ``SubjectEntry``.
        """
        if split is None:
            return list(self._subjects)
        return [subj for subj in self._subjects if subj.split == split]

    def read_window(self, subject_idx: int, start: int, length: int) -> TokenBatch:
        """Читает окно фиксированной длины для субъекта с нулевым паддингом хвоста.

        Args:
            subject_idx: Индекс субъекта в манифесте.
            start: Начальное смещение внутри траектории субъекта (неотрицательное).
            length: Требуемая длина окна в макро-токенах (строго положительная).

        Returns:
            Объект ``TokenBatch`` с PyTorch-тензорами; позиции за границей субъекта
            заполнены нулями и помечены ``valid_mask == False``.

        Raises:
            RuntimeError: Если читатель уже закрыт.
            IndexError: Если ``subject_idx`` выходит за диапазон субъектов.
            ValueError: Если ``start < 0``, ``length <= 0`` или повреждены ссылки на волны.
        """
        if self._tokens_mmap is None:
            raise RuntimeError("Читатель шарда уже закрыт.")
        if subject_idx < 0 or subject_idx >= len(self._subjects):
            raise IndexError(
                f"Индекс субъекта {subject_idx} вне диапазона [0, {len(self._subjects)})."
            )
        if start < 0 or length <= 0:
            raise ValueError(
                f"Ожидались start >= 0 и length > 0, получено start={start}, length={length}."
            )

        t_sec = np.zeros(length, dtype=np.float64)
        dt_sec = np.zeros(length, dtype=np.float32)
        x_num = np.zeros((length, NUM_CHANNELS), dtype=np.float32)
        m_num = np.zeros((length, NUM_CHANNELS), dtype=np.float32)
        delta_num = np.zeros((length, NUM_CHANNELS), dtype=np.float32)
        sqi = np.zeros(length, dtype=np.float32)
        u_exo = np.zeros((length, EXO_DIM), dtype=np.float32)
        m_exo = np.zeros((length, EXO_MASK_DIM), dtype=np.float32)
        x_wave = np.zeros((length, WAVE_CHANNELS, WAVE_SAMPLES), dtype=np.float32)
        m_wave = np.zeros(length, dtype=np.float32)
        valid_mask = np.zeros(length, dtype=bool)

        subj = self._subjects[subject_idx]
        actual_len = max(0, min(length, subj.n_tokens - start))
        if actual_len > 0:
            abs_start = subj.token_offset + start
            rec = self._tokens_mmap[abs_start : abs_start + actual_len]
            t_sec[:actual_len] = rec["t_sec"]
            dt_sec[:actual_len] = rec["dt_sec"]
            x_num[:actual_len] = rec["x_num"]
            m_num[:actual_len] = rec["m_num"]
            delta_num[:actual_len] = rec["delta_num"]
            sqi[:actual_len] = rec["sqi"]
            u_exo[:actual_len] = rec["u_exo"]
            m_exo[:actual_len] = rec["m_exo"]
            valid_mask[:actual_len] = True

            offsets = rec["wave_offset"]
            wave_present = offsets >= 0
            if np.any(wave_present):
                if self._waves_mmap is None:
                    raise ValueError(
                        "В токенах найдены ссылки wave_offset >= 0, но файл волн отсутствует."
                    )
                local_pos = np.flatnonzero(wave_present)
                file_pos = offsets[wave_present]
                if np.any(file_pos >= self._total_waves):
                    raise ValueError("Индекс wave_offset выходит за пределы файла волн.")
                x_wave[local_pos] = self._waves_mmap[file_pos].astype(np.float32)
                m_wave[local_pos] = 1.0

        return TokenBatch(
            t_sec=torch.from_numpy(t_sec),
            dt_sec=torch.from_numpy(dt_sec),
            x_num=torch.from_numpy(x_num),
            m_num=torch.from_numpy(m_num),
            delta_num=torch.from_numpy(delta_num),
            sqi=torch.from_numpy(sqi),
            u_exo=torch.from_numpy(u_exo),
            m_exo=torch.from_numpy(m_exo),
            x_wave=torch.from_numpy(x_wave),
            m_wave=torch.from_numpy(m_wave),
            valid_mask=torch.from_numpy(valid_mask),
        )

    def close(self) -> None:
        """Закрывает нижележащие memory-mapped отображения (критично для Windows)."""
        if self._tokens_mmap is not None:
            mmap_obj = getattr(self._tokens_mmap, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            self._tokens_mmap = None
        if self._waves_mmap is not None:
            mmap_obj = getattr(self._waves_mmap, "_mmap", None)
            if mmap_obj is not None:
                mmap_obj.close()
            self._waves_mmap = None
