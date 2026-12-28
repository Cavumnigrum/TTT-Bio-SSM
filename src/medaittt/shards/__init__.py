"""Публичный интерфейс пакета работы с шардами ShardFormat v1."""

from __future__ import annotations

from medaittt.shards.io import TokenShardReader, TokenShardWriter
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
    ClinicalEventRecord,
    SubjectEntry,
    TokenBatch,
    assign_subject_split,
    read_events_parquet,
    write_events_parquet,
)

__all__ = [
    "ClinicalEventRecord",
    "EXO_DIM",
    "EXO_MASK_DIM",
    "NO_WAVE_OFFSET",
    "NUM_CHANNELS",
    "SHARD_FORMAT_VERSION",
    "SubjectEntry",
    "TOKEN_DTYPE",
    "TokenBatch",
    "TokenShardReader",
    "TokenShardWriter",
    "WAVE_CHANNELS",
    "WAVE_DTYPE",
    "WAVE_SAMPLES",
    "assign_subject_split",
    "read_events_parquet",
    "write_events_parquet",
]
