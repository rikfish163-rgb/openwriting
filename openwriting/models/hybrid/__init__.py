"""Route C+A Consensus Architecture — MotorHybrid (MotorField + Constrained Residual Flow)."""

from openwriting.models.hybrid.diffink_adapter import (
    DiffInkAdapterReport,
    DiffInkCheckpointInfo,
    inspect_diffink_directory,
    try_load_diffink_priors,
)
from openwriting.models.hybrid.model import MotorHybridConfig, MotorHybridModel
from openwriting.models.hybrid.residual_flow import (
    BASE_CTX_DIM,
    RESIDUAL_DIM,
    ResidualFlowConfig,
    ResidualFlowDiT,
    apply_bounded_c0_residual,
    apply_bounded_c0_residual_torch,
    build_base_segment_context,
    compute_segment_safety_and_scale,
    extract_bounded_target_residual,
    split_segments_into_chunks,
)

__all__ = [
    "BASE_CTX_DIM",
    "DiffInkAdapterReport",
    "DiffInkCheckpointInfo",
    "MotorHybridConfig",
    "MotorHybridModel",
    "RESIDUAL_DIM",
    "ResidualFlowConfig",
    "ResidualFlowDiT",
    "apply_bounded_c0_residual",
    "apply_bounded_c0_residual_torch",
    "build_base_segment_context",
    "compute_segment_safety_and_scale",
    "extract_bounded_target_residual",
    "inspect_diffink_directory",
    "split_segments_into_chunks",
    "try_load_diffink_priors",
]
