"""Публичный API подпакета обучения MedAITTT (Этапы 1–3 и атомарный раннер)."""

from medaittt.train.ddp import resolve_ddp_world_size, run_ddp_train_session
from medaittt.train.losses import gaussian_jepa_nll, vicreg_loss
from medaittt.train.sampler import DeterministicShardSampler, stack_token_batches
from medaittt.train.stages import (
    CheckpointFingerprintMismatchError,
    LayerSVDBasis,
    Stage1StepMetrics,
    Stage2StepMetrics,
    Stage3Artifacts,
    TimeBudgetSessionRunner,
    TrainSessionConfig,
    build_stage2_optimizer,
    compute_wsd_lr,
    load_stage3_artifacts,
    run_stage1_step,
    run_stage2_bilevel_step,
    run_stage3_calibration,
    save_stage3_artifacts,
)

__all__ = [
    "CheckpointFingerprintMismatchError",
    "DeterministicShardSampler",
    "LayerSVDBasis",
    "Stage1StepMetrics",
    "Stage2StepMetrics",
    "Stage3Artifacts",
    "TimeBudgetSessionRunner",
    "TrainSessionConfig",
    "build_stage2_optimizer",
    "compute_wsd_lr",
    "gaussian_jepa_nll",
    "load_stage3_artifacts",
    "resolve_ddp_world_size",
    "run_ddp_train_session",
    "run_stage1_step",
    "run_stage2_bilevel_step",
    "run_stage3_calibration",
    "save_stage3_artifacts",
    "stack_token_batches",
    "vicreg_loss",
]
