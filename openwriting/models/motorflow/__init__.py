"""Route A — MotorFlow: Structure-anchored MotorVAE + Rectified Flow DiT."""

from openwriting.models.motorflow.aesthetic import (
    DEFAULT_TIER_A_WEIGHT,
    DEFAULT_TIER_B_WEIGHT,
    DEFAULT_TIER_S_WEIGHT,
    AestheticTierSampler,
    AestheticTierStats,
    compute_stroke_jerk_loss,
    compute_stroke_jerk_numpy,
    normalize_tier_label,
)
from openwriting.models.motorflow.colab_data import (
    ManifestTrainingCorpus,
    TrainingExample,
    build_graph_for_motor_ir,
    build_smoke_manifest_corpus,
    synthesize_writer_posterior_for_sample,
)
from openwriting.models.motorflow.flow_dit import FlowDiT, FlowDiTConfig
from openwriting.models.motorflow.model import (
    MotorFlowBiometricBridge,
    MotorFlowConfig,
    MotorFlowModel,
)
from openwriting.models.motorflow.motor_vae import (
    SEGMENT_FEAT_DIM,
    MotorVAE,
    MotorVAEConfig,
    pack_segment_features,
)
from openwriting.models.motorflow.sampler import (
    build_time_schedule,
    enforce_physical_dynamics,
    project_curve_to_anchors,
    project_motor_ir_constraints,
    sample_rectified_flow_ode,
)
from openwriting.models.motorflow.train import (
    MotorFlowTrainConfig,
    VRAMProfiler,
    load_checkpoint,
    save_checkpoint,
    train_motorflow,
)

__all__ = [
    "AestheticTierSampler",
    "AestheticTierStats",
    "DEFAULT_TIER_A_WEIGHT",
    "DEFAULT_TIER_B_WEIGHT",
    "DEFAULT_TIER_S_WEIGHT",
    "FlowDiT",
    "FlowDiTConfig",
    "ManifestTrainingCorpus",
    "MotorFlowBiometricBridge",
    "MotorFlowConfig",
    "MotorFlowModel",
    "MotorFlowTrainConfig",
    "MotorVAE",
    "MotorVAEConfig",
    "SEGMENT_FEAT_DIM",
    "TrainingExample",
    "VRAMProfiler",
    "build_graph_for_motor_ir",
    "build_smoke_manifest_corpus",
    "build_time_schedule",
    "compute_stroke_jerk_loss",
    "compute_stroke_jerk_numpy",
    "enforce_physical_dynamics",
    "load_checkpoint",
    "normalize_tier_label",
    "pack_segment_features",
    "project_curve_to_anchors",
    "project_motor_ir_constraints",
    "sample_rectified_flow_ode",
    "save_checkpoint",
    "synthesize_writer_posterior_for_sample",
    "train_motorflow",
]
