"""Публичный интерфейс подпакета оценки MedAITTT (изолированный доступ к меткам)."""

from __future__ import annotations

from medaittt.eval.baselines import (
    HR_CHANNEL_INDEX,
    NEWS2_CHANNEL_MAPS,
    News2Baseline,
    NightSignalBaseline,
    RHR_CHANNEL_INDEX,
    SchefferClassicalCSDBaseline,
    SupervisedOutOfDomainBaseline,
    resolve_channel_index,
)
from medaittt.eval.benchmark import BenchmarkSuiteRunner, run_auricle_linear_probe
from medaittt.eval.metrics import (
    CohortBenchmarkMetrics,
    SubjectEvalTrace,
    compute_cinc2019_utility_score,
    evaluate_cohort_traces,
)

__all__ = [
    "BenchmarkSuiteRunner",
    "CohortBenchmarkMetrics",
    "HR_CHANNEL_INDEX",
    "NEWS2_CHANNEL_MAPS",
    "News2Baseline",
    "NightSignalBaseline",
    "RHR_CHANNEL_INDEX",
    "SchefferClassicalCSDBaseline",
    "SubjectEvalTrace",
    "SupervisedOutOfDomainBaseline",
    "compute_cinc2019_utility_score",
    "evaluate_cohort_traces",
    "resolve_channel_index",
    "run_auricle_linear_probe",
]
