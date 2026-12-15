"""Public enrollment pipeline API: ``encode(reference)`` and ``adapt(reference, writer, ...)``.

Provides both the stateful ``EnrollmentPipeline`` module (configurable across
``tiny``, ``small``, and ``full`` ~27M presets) and the exact top-level functional
entry points required by Frozen Contract v1.0:
- ``encode(reference) -> (WriterPosterior, MaterialPosterior)``
- ``adapt(reference, writer, budget_seconds=15, ...) -> WriterPosterior``
"""

from __future__ import annotations

import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from openwriting.contracts import MaterialPosterior, ReferenceBatch, WriterPosterior
from openwriting.enrollment.adapt import (
    AdaptationConfig,
    AdaptationReport,
    LoRAAdapterGroup,
    adapt_writer,
    adapt_writer_closed_loop,
    adapt_writer_posterior,
    load_profile,
    save_profile,
)
from openwriting.enrollment.material_estimator import MaterialEstimator
from openwriting.enrollment.motor_dictionary import MotorDictionary
from openwriting.enrollment.preprocess import ImageLike, ReferencePreprocessor
from openwriting.enrollment.reference_encoder import ReferenceEncoder, ReferenceEncoderConfig
from openwriting.enrollment.sufficiency import (
    UploadSufficiencyReport,
    evaluate_upload_sufficiency,
    fit_sufficiency_calibration,
    merge_reference_batches,
)


@contextmanager
def _deterministic_seed(seed: Optional[int]) -> Iterator[None]:
    """Temporarily seed Python, NumPy, and PyTorch RNGs for reproducible enrollment."""
    if seed is None:
        yield
        return
    py_state = random.getstate()
    np_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        random.seed(int(seed))
        np.random.seed(int(seed) % (2**32))
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class EnrollmentPipeline(nn.Module):
    """Complete casual offline handwriting enrollment pipeline."""

    def __init__(
        self,
        preset: str = "tiny",
        *,
        encoder_config: Optional[ReferenceEncoderConfig] = None,
        segmentation_mode: str = "hybrid",
        material_hidden_dim: int = 64,
        include_skeleton: bool = True,
        rectify: bool = True,
        global_only: bool = False,
        gradient_checkpointing: bool = False,
        drop_segment_prob: float = 0.0,
        drop_segment_max_blocks: int = 3,
        drop_patch_prob: float = 0.0,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()
        self.preset = preset
        self.global_only = bool(global_only)
        self.preprocessor = ReferencePreprocessor(
            segmentation_mode=segmentation_mode,
            include_skeleton=include_skeleton,
            rectify=rectify,
        )
        self.motor_dictionary = MotorDictionary()
        self.reference_encoder = ReferenceEncoder(
            preset=preset,
            config=encoder_config,
            motor_dictionary=self.motor_dictionary,
            global_only=global_only,
            gradient_checkpointing=gradient_checkpointing,
            drop_segment_prob=drop_segment_prob,
            drop_segment_max_blocks=drop_segment_max_blocks,
            drop_patch_prob=drop_patch_prob,
        )
        self.material_estimator = MaterialEstimator(hidden_dim=material_hidden_dim)
        if device is not None:
            self.to(torch.device(device))

    def preprocess(
        self,
        reference: Union[ReferenceBatch, ImageLike],
        *,
        quad_xy: Optional[torch.Tensor] = None,
        content_ids: Optional[Sequence[Sequence[int]]] = None,
        content_confs: Optional[Sequence[Sequence[float]]] = None,
        manual_boxes: Optional[Sequence[Sequence[Tuple[float, float, float, float]]]] = None,
    ) -> ReferenceBatch:
        """Rectify, softly segment, and extract a padded ``ReferenceBatch``."""
        return self.preprocessor(
            reference,
            quad_xy=quad_xy,
            content_ids=content_ids,
            content_confs=content_confs,
            manual_boxes=manual_boxes,
        )

    def encode(
        self,
        reference: Union[ReferenceBatch, ImageLike],
        *,
        seed: Optional[int] = 42,
        quad_xy: Optional[torch.Tensor] = None,
        content_ids: Optional[Sequence[Sequence[int]]] = None,
        content_confs: Optional[Sequence[Sequence[float]]] = None,
        manual_boxes: Optional[Sequence[Sequence[Tuple[float, float, float, float]]]] = None,
    ) -> Tuple[WriterPosterior, MaterialPosterior]:
        """Encode a reference image or ``ReferenceBatch`` into ``(WriterPosterior, MaterialPosterior)``."""
        with _deterministic_seed(seed):
            ref_batch = self.preprocess(
                reference,
                quad_xy=quad_xy,
                content_ids=content_ids,
                content_confs=content_confs,
                manual_boxes=manual_boxes,
            )
            writer = self.reference_encoder(ref_batch)
            assert isinstance(writer, WriterPosterior)
            material = self.material_estimator(ref_batch)
            return writer, material

    def adapt(
        self,
        reference: Union[ReferenceBatch, ImageLike],
        writer: WriterPosterior,
        *,
        budget_seconds: float = 15.0,
        generator: Any = None,
        renderer: Any = None,
        loss_fn: Optional[Callable[[WriterPosterior, ReferenceBatch], torch.Tensor]] = None,
        config: Optional[AdaptationConfig] = None,
        seed: int = 42,
        enable_lora: Optional[bool] = None,
        lora_rank: Optional[int] = None,
        verbose: Optional[bool] = None,
        return_details: bool = False,
    ) -> WriterPosterior | Tuple[WriterPosterior, AdaptationReport, Optional[LoRAAdapterGroup]]:
        """Run constrained latent TTA on ``writer`` given ``reference`` within ``budget_seconds``."""
        with _deterministic_seed(seed):
            ref_batch = self.preprocess(reference)
        return adapt_writer(
            ref_batch,
            writer,
            budget_seconds=budget_seconds,
            generator=generator,
            renderer=renderer,
            reference_encoder=self.reference_encoder,
            loss_fn=loss_fn,
            config=config,
            seed=seed,
            enable_lora=enable_lora,
            lora_rank=lora_rank,
            verbose=verbose,
            return_details=return_details,
        )

    def save_profile(
        self,
        path: Union[str, Path],
        writer: WriterPosterior,
        material: Optional[MaterialPosterior] = None,
        *,
        extra_metadata: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        """Save a reusable ``< 50 KB`` personal ``.owprofile.pt`` profile."""
        return save_profile(path, writer, material, extra_metadata=extra_metadata)

    def load_profile(
        self,
        path: Union[str, Path],
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> Tuple[WriterPosterior, Optional[MaterialPosterior]]:
        """Load a personal ``.owprofile.pt`` profile onto this pipeline's device."""
        target_dev = device if device is not None else next(self.parameters()).device
        return load_profile(path, device=target_dev)

    def assess_sufficiency(
        self,
        images: Union[ReferenceBatch, ImageLike, Sequence[ImageLike]],
        *,
        posterior: Optional[WriterPosterior] = None,
        calibration_path: Optional[Union[str, Path]] = None,
        seed: Optional[int] = 42,
    ) -> UploadSufficiencyReport:
        """Assess upload sufficiency & forecast expected similarity for one or more user photos."""
        with _deterministic_seed(seed):
            if isinstance(images, ReferenceBatch):
                ref_batch = images
            elif isinstance(images, (list, tuple)):
                if not images:
                    raise ValueError("assess_sufficiency received an empty sequence of images.")
                per_photo = [self.preprocess(img) for img in images]
                ref_batch = merge_reference_batches(per_photo)
            else:
                ref_batch = self.preprocess(images)

            if posterior is None:
                with torch.no_grad():
                    writer_post = self.reference_encoder(ref_batch)
                assert isinstance(writer_post, WriterPosterior)
            else:
                writer_post = posterior

        return evaluate_upload_sufficiency(
            ref_batch,
            writer_post,
            calibration_path=calibration_path,
            motor_dictionary=self.motor_dictionary,
        )

    def forward(
        self,
        reference: Union[ReferenceBatch, ImageLike],
    ) -> Tuple[WriterPosterior, MaterialPosterior]:
        return self.encode(reference, seed=None)


_DEFAULT_PIPELINES: Dict[Tuple[str, int, str], EnrollmentPipeline] = {}


def _get_default_pipeline(
    preset: str = "tiny",
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
) -> EnrollmentPipeline:
    dev_str = str(torch.device(device)) if device is not None else "cpu"
    key = (preset, int(seed), dev_str)
    pipe = _DEFAULT_PIPELINES.get(key)
    if pipe is None:
        with _deterministic_seed(seed):
            pipe = EnrollmentPipeline(preset=preset, device=dev_str)
            pipe.eval()
        _DEFAULT_PIPELINES[key] = pipe
    return pipe


def encode(
    reference: Union[ReferenceBatch, ImageLike],
    *,
    pipeline: Optional[EnrollmentPipeline] = None,
    preset: str = "tiny",
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    quad_xy: Optional[torch.Tensor] = None,
    content_ids: Optional[Sequence[Sequence[int]]] = None,
    content_confs: Optional[Sequence[Sequence[float]]] = None,
    manual_boxes: Optional[Sequence[Sequence[Tuple[float, float, float, float]]]] = None,
) -> Tuple[WriterPosterior, MaterialPosterior]:
    """Top-level Frozen Contract API: ``encode(reference) -> (WriterPosterior, MaterialPosterior)``."""
    pipe = pipeline if pipeline is not None else _get_default_pipeline(preset=preset, seed=seed, device=device)
    was_training = pipe.training
    if pipeline is None:
        pipe.eval()
    try:
        with torch.no_grad() if not was_training else _noop_ctx():
            return pipe.encode(
                reference,
                seed=seed,
                quad_xy=quad_xy,
                content_ids=content_ids,
                content_confs=content_confs,
                manual_boxes=manual_boxes,
            )
    finally:
        if pipeline is None and was_training:
            pipe.train()


def adapt(
    reference: Union[ReferenceBatch, ImageLike],
    writer: WriterPosterior,
    budget_seconds: float = 15.0,
    *,
    generator: Any = None,
    renderer: Any = None,
    pipeline: Optional[EnrollmentPipeline] = None,
    preset: str = "tiny",
    seed: int = 42,
    device: Optional[Union[str, torch.device]] = None,
    loss_fn: Optional[Callable[[WriterPosterior, ReferenceBatch], torch.Tensor]] = None,
    config: Optional[AdaptationConfig] = None,
    enable_lora: Optional[bool] = None,
    lora_rank: Optional[int] = None,
    verbose: Optional[bool] = None,
    return_details: bool = False,
) -> WriterPosterior | Tuple[WriterPosterior, AdaptationReport, Optional[LoRAAdapterGroup]]:
    """Top-level Frozen Contract API: ``adapt(reference, writer, budget_seconds=15, ...) -> WriterPosterior``."""
    pipe = pipeline if pipeline is not None else _get_default_pipeline(preset=preset, seed=seed, device=device)
    return pipe.adapt(
        reference,
        writer,
        budget_seconds=budget_seconds,
        generator=generator,
        renderer=renderer,
        loss_fn=loss_fn,
        config=config,
        seed=seed,
        enable_lora=enable_lora,
        lora_rank=lora_rank,
        verbose=verbose,
        return_details=return_details,
    )


@contextmanager
def _noop_ctx() -> Iterator[None]:
    yield


__all__ = [
    "EnrollmentPipeline",
    "encode",
    "adapt",
    "adapt_writer_closed_loop",
    "adapt_writer_posterior",
    "save_profile",
    "load_profile",
    "UploadSufficiencyReport",
    "evaluate_upload_sufficiency",
    "fit_sufficiency_calibration",
]
