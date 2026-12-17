"""OpenWriting-v2 InkFlow: Content-Normalized Visual Style Memory + RDFM Ink-Field Generator."""

from .baselines import AffineBiometricBaseline, NearestNeighborRetrievalBaseline
from .flow_matching import (
    FlowLossBreakdown,
    RDFMConfig,
    compute_pairwise_flow_loss,
    compute_single_flow_loss,
    gaussian_blur_2d,
)
from .generator import InkFlowConfig, InkFlowModel, InkFlowUNet
from .inference import (
    EnrolledInkFlowStyle,
    InkFlowSynthesizer,
    render_document_graph_with_inkflow,
)
from .line_generator import (
    CanonicalSequenceCollator,
    ElasticInkFlowLineModel,
    ElasticLineConfig,
    ElasticLineUNet,
    LineContentPack,
    compute_line_pairwise_flow_loss,
    compute_line_single_flow_loss,
    sample_elastic_line_ode,
)
from .lora_tta import (
    LoRATTAConfig,
    LoRATTAResult,
    run_inkflow_lora_tta,
    temporary_lora_adapter,
)
from .reference_encoder import ContentNormalizedStyleEncoder, StyleEncoderConfig
from .sampler import measure_time_sensitivity, sample_ink_ode

__all__ = [
    "StyleEncoderConfig",
    "ContentNormalizedStyleEncoder",
    "InkFlowConfig",
    "InkFlowUNet",
    "InkFlowModel",
    "ElasticLineConfig",
    "ElasticLineUNet",
    "ElasticInkFlowLineModel",
    "CanonicalSequenceCollator",
    "LineContentPack",
    "compute_line_single_flow_loss",
    "compute_line_pairwise_flow_loss",
    "sample_elastic_line_ode",
    "LoRATTAConfig",
    "LoRATTAResult",
    "run_inkflow_lora_tta",
    "temporary_lora_adapter",
    "EnrolledInkFlowStyle",
    "InkFlowSynthesizer",
    "render_document_graph_with_inkflow",
    "RDFMConfig",
    "FlowLossBreakdown",
    "compute_pairwise_flow_loss",
    "compute_single_flow_loss",
    "gaussian_blur_2d",
    "sample_ink_ode",
    "measure_time_sensitivity",
    "AffineBiometricBaseline",
    "NearestNeighborRetrievalBaseline",
]
