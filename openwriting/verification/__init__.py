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

    from openwriting.verification.human_critic import (
        FORENSIC_FEATURE_NAMES,
        LINE_STRIP_H,
        LINE_STRIP_W,
        EvalDetectorConfig,
        EvalHumanDetector,
        HumanCriticConfig,
        HumanVsAICritic,
        extract_human_forensics,
        extract_human_forensics_dict,
        load_eval_human_detector,
        load_human_critic,
        make_causal_neat_counterfactual,
        normalize_image_to_ink_strip,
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
        "LINE_STRIP_H",
        "LINE_STRIP_W",
        "FORENSIC_FEATURE_NAMES",
        "HumanCriticConfig",
        "HumanVsAICritic",
        "EvalDetectorConfig",
        "EvalHumanDetector",
        "normalize_image_to_ink_strip",
        "extract_human_forensics",
        "extract_human_forensics_dict",
        "make_causal_neat_counterfactual",
        "load_human_critic",
        "load_eval_human_detector",
    ]
except ImportError:  # pragma: no cover - PyTorch not installed in lightweight env
    pass
