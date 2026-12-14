"""Route C — MotorField primary handwriting generator."""

from openwriting.models.motorfield.boundary_ligature import (
    BoundaryLigatureConfig,
    BoundaryLigatureModule,
    BoundaryPair,
    BoundaryPrediction,
    extract_target_boundary_supervision,
    find_eligible_prose_boundaries,
)
from openwriting.models.motorfield.deformation_field import (
    BiometricStyleBridge,
    DeformationFieldConfig,
    DeformationOutput,
    HierarchicalDeformationField,
)
from openwriting.models.motorfield.dynamics_head import (
    DynamicsHeadConfig,
    KinematicDynamicsHead,
    compute_bezier_kinematic_geometry,
)
from openwriting.models.motorfield.model import MotorFieldConfig, MotorFieldModel
from openwriting.models.motorfield.train import (
    MotorFieldTrainer,
    TrainConfig,
    capture_rng_state,
    make_synthetic_training_batch,
    restore_rng_state,
)
from openwriting.models.motorfield.variant_selector import (
    VariantSelector,
    VariantSelectorConfig,
    extract_variant_geometry_features,
)

__all__ = [
    "BiometricStyleBridge",
    "BoundaryLigatureConfig",
    "BoundaryLigatureModule",
    "BoundaryPair",
    "BoundaryPrediction",
    "DeformationFieldConfig",
    "DeformationOutput",
    "DynamicsHeadConfig",
    "HierarchicalDeformationField",
    "KinematicDynamicsHead",
    "MotorFieldConfig",
    "MotorFieldModel",
    "MotorFieldTrainer",
    "TrainConfig",
    "VariantSelector",
    "VariantSelectorConfig",
    "capture_rng_state",
    "compute_bezier_kinematic_geometry",
    "extract_target_boundary_supervision",
    "extract_variant_geometry_features",
    "find_eligible_prose_boundaries",
    "make_synthetic_training_batch",
    "restore_rng_state",
]
