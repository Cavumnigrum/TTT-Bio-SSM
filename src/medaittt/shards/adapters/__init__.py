"""Публичный интерфейс адаптеров датасетов Tier 0–3E и синтетической бифуркации."""

from __future__ import annotations

from medaittt.shards.adapters.base import (
    DatasetAdapter,
    HemodynamicsExporter,
    RawSubjectStream,
    compile_adapter_to_shard,
    compute_circadian_fourier,
    compute_delta_num,
    resample_stream_to_tokens,
    resample_waveform_window,
)
from medaittt.shards.adapters.clinical import (
    AuricleAdapter,
    CinC2019Adapter,
    VitalDBAdapter,
)
from medaittt.shards.adapters.synthetic import SyntheticBifurcationAdapter
from medaittt.shards.adapters.wearables import (
    BigIdeasGlycemicAdapter,
    MIMICWaveformStreamAdapter,
    MySeizureGaugeAdapter,
    PerHeartAdapter,
    StanfordCovidAdapter,
    TolifeCopdAdapter,
    WearablePretrainAdapter,
    WichersCSDAdapter,
)

__all__ = [
    "AuricleAdapter",
    "BigIdeasGlycemicAdapter",
    "CinC2019Adapter",
    "DatasetAdapter",
    "HemodynamicsExporter",
    "MIMICWaveformStreamAdapter",
    "MySeizureGaugeAdapter",
    "PerHeartAdapter",
    "RawSubjectStream",
    "StanfordCovidAdapter",
    "SyntheticBifurcationAdapter",
    "TolifeCopdAdapter",
    "VitalDBAdapter",
    "WearablePretrainAdapter",
    "WichersCSDAdapter",
    "compile_adapter_to_shard",
    "compute_circadian_fourier",
    "compute_delta_num",
    "resample_stream_to_tokens",
    "resample_waveform_window",
]
