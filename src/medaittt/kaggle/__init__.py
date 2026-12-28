"""Пакет генерации артефактов Kaggle Ping-Pong и оркестратора Autopilot."""

from __future__ import annotations

from medaittt.kaggle.autopilot import (
    FILE_PATTERN_LIGHTWEIGHT,
    AutopilotOrchestrator,
    AutopilotState,
    AutopilotStepResult,
    QuotaPolicy,
)
from medaittt.kaggle.generator import (
    UTF8_BOM,
    KagglePackageGenerator,
    assert_no_utf8_bom,
    update_kernel_max_hours,
    wait_for_dataset_file_size,
    write_json_utf8_no_bom,
    write_text_utf8_no_bom,
)

__all__ = [
    "AutopilotOrchestrator",
    "AutopilotState",
    "AutopilotStepResult",
    "FILE_PATTERN_LIGHTWEIGHT",
    "KagglePackageGenerator",
    "QuotaPolicy",
    "UTF8_BOM",
    "assert_no_utf8_bom",
    "update_kernel_max_hours",
    "wait_for_dataset_file_size",
    "write_json_utf8_no_bom",
    "write_text_utf8_no_bom",
]
