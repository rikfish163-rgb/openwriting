"""Leakage-free 6-Gate PoC benchmark harness & independent style judge for OpenWriting-v2."""

from .independent_judge import (
    IndependentStyleJudge,
    JudgeCalibrationReport,
    JudgeConfig,
    calibrate_judge_on_real_writers,
    train_independent_judge,
)
from .metrics import repeated_character_diversity
from .poc_gates import (
    SixGateReport,
    canonicalize_affine_for_gate3,
    eval_gate1_content_integrity,
    eval_gate2_writer_swap,
    eval_gate3_post_affine_swap,
    eval_gate4_directional_alignment,
    eval_gate5_content_leakage_and_diversity,
    writer_clustered_bootstrap_ci,
)

__all__ = [
    "JudgeConfig",
    "IndependentStyleJudge",
    "JudgeCalibrationReport",
    "train_independent_judge",
    "calibrate_judge_on_real_writers",
    "canonicalize_affine_for_gate3",
    "writer_clustered_bootstrap_ci",
    "eval_gate1_content_integrity",
    "eval_gate2_writer_swap",
    "eval_gate3_post_affine_swap",
    "eval_gate4_directional_alignment",
    "eval_gate5_content_leakage_and_diversity",
    "SixGateReport",
    "repeated_character_diversity",
]
