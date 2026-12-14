"""OpenWriting casual offline handwriting enrollment package."""

from __future__ import annotations

from openwriting.enrollment.adapt import (
    AdaptationConfig,
    AdaptationReport,
    LoRAAdapterGroup,
    LoRALinearHook,
    adapt_writer,
    split_reference_batch,
)
from openwriting.enrollment.material_estimator import (
    MATERIAL_PARAM_DIM,
    NUM_PEN_TYPES,
    PEN_TYPES,
    DisentanglementLoss,
    DisentanglementLossOutput,
    MaterialEstimator,
    linear_to_srgb,
    material_posterior_distance,
    srgb_to_linear,
)
from openwriting.enrollment.motor_dictionary import (
    CONSTRAINT_STYLE_DIM,
    GESTURE_DIM,
    GLOBAL_DIM,
    NUM_GESTURE_FAMILIES,
    RHYTHM_DIM,
    MotorDictionary,
    gaussian_kl_divergence,
    writer_posterior_kl,
)
from openwriting.enrollment.pipeline import EnrollmentPipeline, adapt, encode
from openwriting.enrollment.preprocess import (
    LINE_FEATURE_DIM,
    MAX_LINES,
    MAX_PATCHES,
    PATCH_SIZE,
    ReferencePreprocessor,
    SegmentationMaps,
    SoftSegmentationNet,
    classical_soft_segment,
    compute_soft_skeleton,
    estimate_soft_background,
    extract_reference_batch,
    load_image_tensor,
    rectify_document,
)
from openwriting.enrollment.reference_encoder import (
    REFERENCE_ENCODER_PRESETS,
    DirectionalHighFreqBranch,
    GestureProposalExtractor,
    MaskedTransformerBlock,
    PatchGeometryBackbone,
    ReferenceEncoder,
    ReferenceEncoderConfig,
    apply_drop_segment,
)

__all__ = [
    # Primary public API
    "EnrollmentPipeline",
    "encode",
    "adapt",
    # Preprocessing
    "PATCH_SIZE",
    "MAX_PATCHES",
    "MAX_LINES",
    "LINE_FEATURE_DIM",
    "SegmentationMaps",
    "SoftSegmentationNet",
    "ReferencePreprocessor",
    "load_image_tensor",
    "estimate_soft_background",
    "rectify_document",
    "compute_soft_skeleton",
    "classical_soft_segment",
    "extract_reference_batch",
    # Motor dictionary & reference encoder
    "NUM_GESTURE_FAMILIES",
    "GESTURE_DIM",
    "GLOBAL_DIM",
    "RHYTHM_DIM",
    "CONSTRAINT_STYLE_DIM",
    "MotorDictionary",
    "gaussian_kl_divergence",
    "writer_posterior_kl",
    "ReferenceEncoderConfig",
    "REFERENCE_ENCODER_PRESETS",
    "DirectionalHighFreqBranch",
    "apply_drop_segment",
    "PatchGeometryBackbone",
    "MaskedTransformerBlock",
    "GestureProposalExtractor",
    "ReferenceEncoder",
    # Material estimation & disentanglement
    "PEN_TYPES",
    "NUM_PEN_TYPES",
    "MATERIAL_PARAM_DIM",
    "srgb_to_linear",
    "linear_to_srgb",
    "MaterialEstimator",
    "DisentanglementLossOutput",
    "DisentanglementLoss",
    "material_posterior_distance",
    # Constrained TTA
    "AdaptationConfig",
    "AdaptationReport",
    "LoRALinearHook",
    "LoRAAdapterGroup",
    "split_reference_batch",
    "adapt_writer",
]
