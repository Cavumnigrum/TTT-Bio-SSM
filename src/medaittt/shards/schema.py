"""Схема бинарного контракта ShardFormat v1 и отдельные утилиты событий Parquet."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

SHARD_FORMAT_VERSION: int = 1
NUM_CHANNELS: int = 8
EXO_DIM: int = 12
EXO_MASK_DIM: int = 4
WAVE_CHANNELS: int = 4
WAVE_SAMPLES: int = 320
NO_WAVE_OFFSET: int = -1

# Явный little-endian обеспечивает побитовую совместимость шардов между платформами.
TOKEN_DTYPE: np.dtype = np.dtype(
    [
        ("t_sec", "<f8"),
        ("dt_sec", "<f4"),
        ("x_num", "<f4", (NUM_CHANNELS,)),
        ("m_num", "<f4", (NUM_CHANNELS,)),
        ("delta_num", "<f4", (NUM_CHANNELS,)),
        ("sqi", "<f4"),
        ("u_exo", "<f4", (EXO_DIM,)),
        ("m_exo", "<f4", (EXO_MASK_DIM,)),
        ("wave_offset", "<i8"),
    ],
    align=False,
)

WAVE_DTYPE: np.dtype = np.dtype("<f2")

EVENTS_ARROW_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("subject_id", pa.string(), nullable=False),
        pa.field("event_time_sec", pa.float64(), nullable=False),
        pa.field("event_type", pa.string(), nullable=False),
        pa.field("censor_time_sec", pa.float64(), nullable=True),
    ]
)

_REQUIRED_EVENT_COLUMNS: tuple[str, ...] = (
    "subject_id",
    "event_time_sec",
    "event_type",
    "censor_time_sec",
)


@dataclass(frozen=True)
class TokenBatch:
    """Окно макро-токенов и опциональных волновых сегментов в виде PyTorch-тензоров.

    Attributes:
        t_sec: Временные метки токенов в секундах, float64 формы (L,).
        dt_sec: Интервалы времени между соседними токенами в секундах, float32 формы (L,).
        x_num: Нормированные нумерические каналы, float32 формы (L, 8).
        m_num: Маски наблюдаемости нумерических каналов, float32 формы (L, 8).
        delta_num: Время с последнего валидного измерения по каналам, float32 формы (L, 8).
        sqi: Интегральный индекс качества сигнала, float32 формы (L,).
        u_exo: Экзогенный вектор управления/контекста, float32 формы (L, 12).
        m_exo: Маска наблюдаемости экзогенных групп, float32 формы (L, 4).
        x_wave: Волновые окна 32 Гц, float32 формы (L, 4, 320).
        m_wave: Маска наличия волнового окна (1.0/0.0), float32 формы (L,).
        valid_mask: Булева маска непаддинговых позиций окна, bool формы (L,).
    """

    t_sec: torch.Tensor
    dt_sec: torch.Tensor
    x_num: torch.Tensor
    m_num: torch.Tensor
    delta_num: torch.Tensor
    sqi: torch.Tensor
    u_exo: torch.Tensor
    m_exo: torch.Tensor
    x_wave: torch.Tensor
    m_wave: torch.Tensor
    valid_mask: torch.Tensor


@dataclass(frozen=True)
class SubjectEntry:
    """Метаданные одного субъекта внутри manifest.json шарда.

    Attributes:
        subject_idx: Индекс субъекта в шарде (с нуля).
        dataset_id: Идентификатор исходного датасета.
        subject_id: Идентификатор субъекта внутри датасета.
        split: Присвоенный сплит выборки (например, pretrain_train или pretrain_val).
        token_offset: Начальное смещение (в строках) в tokens.bin.
        n_tokens: Число макро-токенов субъекта.
        has_waves: Признак наличия хотя бы одного волнового окна у субъекта.
    """

    subject_idx: int
    dataset_id: str
    subject_id: str
    split: str
    token_offset: int
    n_tokens: int
    has_waves: bool


@dataclass(frozen=True)
class ClinicalEventRecord:
    """Запись клинического события для изолированного файла оценки.

    Attributes:
        subject_id: Идентификатор субъекта.
        event_time_sec: Момент наступления целевого события в секундах.
        event_type: Тип события (например, sepsis_onset, hypotension).
        censor_time_sec: Необязательная метка цензурирования после вмешательства.
    """

    subject_id: str
    event_time_sec: float
    event_type: str
    censor_time_sec: float | None = None


def assign_subject_split(
    dataset_id: str,
    subject_id: str,
    val_ratio: float = 0.15,
) -> Literal["pretrain_train", "pretrain_val"]:
    """Детерминированно назначает субъекту сплит по SHA-256(dataset_id:subject_id).

    Args:
        dataset_id: Непустой идентификатор датасета.
        subject_id: Непустой идентификатор субъекта.
        val_ratio: Доля субъектов, попадающих в pretrain_val (в диапазоне [0.0, 1.0]).

    Returns:
        Строка ``"pretrain_train"`` или ``"pretrain_val"``.

    Raises:
        ValueError: Если идентификаторы пусты или val_ratio выходит за [0.0, 1.0].
    """
    if not dataset_id or not subject_id:
        raise ValueError("Параметры dataset_id и subject_id должны быть непустыми строками.")
    if isinstance(val_ratio, bool) or not 0.0 <= val_ratio <= 1.0:
        raise ValueError(f"Параметр val_ratio должен лежать в [0.0, 1.0], получено: {val_ratio!r}")

    digest = hashlib.sha256(f"{dataset_id}:{subject_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], byteorder="big") / float(1 << 64)
    return "pretrain_val" if bucket < val_ratio else "pretrain_train"


def write_events_parquet(path: Path, events: list[ClinicalEventRecord]) -> None:
    """Записывает список клинических событий в Parquet со строгой схемой.

    Args:
        path: Целевой путь к Parquet-файлу.
        events: Список записей клинических событий.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "subject_id": pa.array([ev.subject_id for ev in events], type=pa.string()),
            "event_time_sec": pa.array([float(ev.event_time_sec) for ev in events], type=pa.float64()),
            "event_type": pa.array([ev.event_type for ev in events], type=pa.string()),
            "censor_time_sec": pa.array(
                [None if ev.censor_time_sec is None else float(ev.censor_time_sec) for ev in events],
                type=pa.float64(),
            ),
        },
        schema=EVENTS_ARROW_SCHEMA,
    )
    pq.write_table(table, target)


def read_events_parquet(path: Path) -> list[ClinicalEventRecord]:
    """Читает клинические события из Parquet-файла и валидирует обязательные колонки.

    Args:
        path: Путь к Parquet-файлу событий.

    Returns:
        Список объектов ``ClinicalEventRecord``.

    Raises:
        ValueError: Если в файле отсутствуют обязательные колонки или не-nullable поля содержат None.
    """
    table = pq.read_table(Path(path))
    missing = [col for col in _REQUIRED_EVENT_COLUMNS if col not in table.column_names]
    if missing:
        raise ValueError(f"В файле событий отсутствуют обязательные колонки: {missing}")

    subject_ids = table.column("subject_id").to_pylist()
    event_times = table.column("event_time_sec").to_pylist()
    event_types = table.column("event_type").to_pylist()
    censor_times = table.column("censor_time_sec").to_pylist()

    records: list[ClinicalEventRecord] = []
    for idx, (sid, ev_time, ev_type, c_time) in enumerate(
        zip(subject_ids, event_times, event_types, censor_times)
    ):
        if sid is None or ev_time is None or ev_type is None:
            raise ValueError(f"Недопустимое значение None в обязательном поле строки {idx}.")
        records.append(
            ClinicalEventRecord(
                subject_id=str(sid),
                event_time_sec=float(ev_time),
                event_type=str(ev_type),
                censor_time_sec=None if c_time is None else float(c_time),
            )
        )
    return records
