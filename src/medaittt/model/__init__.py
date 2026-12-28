"""Публичный API нейросетевого ядра MedAITTT (Front-End, Bio-SSM, E-TTT, JEPA, Backbone)."""

from medaittt.model.backbone import (
    ETTTAuxPair,
    MedAITTTModel,
    RecurrentCarry,
    SequenceForwardOutput,
    StepOutput,
)
from medaittt.model.bio_ssm import BioSSMBlock, parallel_scan_2x2, zoh_discretize_2x2
from medaittt.model.ettt import (
    ElasticGatedTTTBlock,
    LoRAFastState,
    analytic_ttt_grad,
    apply_preconditioned_lora_step,
    compute_plasticity_gate,
    differentiable_inner_adapt,
)
from medaittt.model.frontend import DualPathFrontEnd
from medaittt.model.jepa_head import MultiHorizonJEPAHead

__all__ = [
    "BioSSMBlock",
    "DualPathFrontEnd",
    "ETTTAuxPair",
    "ElasticGatedTTTBlock",
    "LoRAFastState",
    "MedAITTTModel",
    "MultiHorizonJEPAHead",
    "RecurrentCarry",
    "SequenceForwardOutput",
    "StepOutput",
    "analytic_ttt_grad",
    "apply_preconditioned_lora_step",
    "compute_plasticity_gate",
    "differentiable_inner_adapt",
    "parallel_scan_2x2",
    "zoh_discretize_2x2",
]
