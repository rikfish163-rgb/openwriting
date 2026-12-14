"""Independent verification, biometric LLR scoring, and provenance tracking."""

from __future__ import annotations

from openwriting.verification.provenance import (
    GENUINE_PROVENANCE_TAGS,
    SYNTHETIC_PROVENANCE_TAGS,
    ProvenanceLedger,
    ProvenanceRecord,
    compute_array_fingerprint,
    compute_file_sha256,
    compute_object_sha256,
    verify_genuine_only,
)

__all__ = [
    "GENUINE_PROVENANCE_TAGS",
    "SYNTHETIC_PROVENANCE_TAGS",
    "ProvenanceRecord",
    "ProvenanceLedger",
    "compute_file_sha256",
    "compute_array_fingerprint",
    "compute_object_sha256",
    "verify_genuine_only",
]

try:
    from openwriting.verification.writer_verifier import (
        LLRResult,
        PLDACalibratedLLRScorer,
        SubCenterArcFace,
        SupConLoss,
        VerifierConfig,
        WriterVerifier,
        build_verifier_inputs_from_motor_ir,
        extract_rhythm_features_from_image,
        extract_rhythm_features_from_motor_ir,
    )

    __all__ += [
        "VerifierConfig",
        "SubCenterArcFace",
        "SupConLoss",
        "PLDACalibratedLLRScorer",
        "LLRResult",
        "WriterVerifier",
        "extract_rhythm_features_from_motor_ir",
        "extract_rhythm_features_from_image",
        "build_verifier_inputs_from_motor_ir",
    ]
except ImportError:  # pragma: no cover - PyTorch not installed in lightweight env
    pass
