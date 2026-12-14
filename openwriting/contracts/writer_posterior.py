"""Frozen Contract v1.0: Enrollment and Material posterior dataclasses.

Supports both PyTorch tensors (preserving autograd graphs without detaching)
and NumPy arrays seamlessly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping, Optional, TypeVar, Union

import numpy as np

try:
    import torch

    HAS_TORCH = True
except ImportError:  # pragma: no cover - environment without torch
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

CONTRACT_VERSION = "1.0"

ArrayLike = Union[np.ndarray, "torch.Tensor"]
_T = TypeVar("_T")

# Frozen v1.0 dimensional constants
MAX_REFERENCE_PATCHES = 64
MAX_REFERENCE_LINES = 16
PATCH_SIZE = 96
LINE_FEATURE_DIM = 128

NUM_GESTURE_FAMILIES = 96
GESTURE_DIM = 32
WRITER_GLOBAL_DIM = 256
RHYTHM_DIM = 32
CONSTRAINT_STYLE_DIM = 32

NUM_PEN_TYPES = 4
MATERIAL_PARAM_DIM = 24


class PenType(IntEnum):
    """Fixed channel order for MaterialPosterior.pen_logits[B, 4]."""

    GEL = 0
    BALLPOINT = 1
    FOUNTAIN = 2
    PENCIL = 3


PEN_TYPE_NAMES: tuple[str, ...] = ("gel", "ballpoint", "fountain", "pencil")


def _is_torch_tensor(value: Any) -> bool:
    return HAS_TORCH and isinstance(value, torch.Tensor)


def _as_numpy(value: Any, dtype: np.dtype | None = None) -> np.ndarray:
    if _is_torch_tensor(value):
        arr = value.detach().cpu().numpy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(value, dtype=dtype)


def _as_torch(value: Any, torch_dtype: Any, device: Any = None) -> "torch.Tensor":
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for .to_torch() but is not installed.")
    if isinstance(value, torch.Tensor):
        out = value.to(dtype=torch_dtype) if value.dtype != torch_dtype else value
        return out.to(device=device) if device is not None else out
    t = torch.as_tensor(np.ascontiguousarray(value), dtype=torch_dtype)
    return t.to(device=device) if device is not None else t


def _coerce_preserve_backend(
    value: Any,
    np_dtype: np.dtype,
    torch_dtype_name: str,
    field_name: str,
) -> ArrayLike:
    """Coerce an array/tensor to the expected dtype without breaking torch autograd."""
    if _is_torch_tensor(value):
        target_dtype = getattr(torch, torch_dtype_name)
        if torch_dtype_name in {"float32", "float16", "bfloat16"}:
            if not value.is_floating_point():
                return value.to(dtype=target_dtype)
            return value
        if value.dtype != target_dtype:
            return value.to(dtype=target_dtype)
        return value
    return np.asarray(value, dtype=np_dtype)


def _check_shape(arr: ArrayLike, expected: tuple[int | None, ...], name: str) -> None:
    shape = tuple(int(d) for d in arr.shape)
    if len(shape) != len(expected):
        raise ValueError(f"{name} expected rank {len(expected)} shape {expected}, got {shape}")
    for got, exp in zip(shape, expected):
        if exp is not None and got != exp:
            raise ValueError(f"{name} expected shape {expected}, got {shape}")


def _detach_value(value: Optional[ArrayLike]) -> Optional[ArrayLike]:
    if value is None:
        return None
    if _is_torch_tensor(value):
        return value.detach()
    return np.array(value, copy=True)


def _clone_value(value: Optional[ArrayLike]) -> Optional[ArrayLike]:
    if value is None:
        return None
    if _is_torch_tensor(value):
        return value.clone()
    return np.array(value, copy=True)


def _move_value(value: Optional[ArrayLike], device: Any) -> Optional[ArrayLike]:
    if value is None:
        return None
    if _is_torch_tensor(value):
        return value.to(device=device)
    if HAS_TORCH:
        return torch.as_tensor(np.ascontiguousarray(value), device=device)
    raise RuntimeError("PyTorch is required to move tensors to a device.")


def _arrays_equal(a: Optional[ArrayLike], b: Optional[ArrayLike], atol: float = 0.0) -> bool:
    if a is None or b is None:
        return a is None and b is None
    na = _as_numpy(a)
    nb = _as_numpy(b)
    if na.shape != nb.shape:
        return False
    if np.issubdtype(na.dtype, np.floating) or np.issubdtype(nb.dtype, np.floating):
        if atol > 0.0:
            return bool(np.allclose(na, nb, atol=atol, rtol=0.0, equal_nan=True))
        return bool(np.array_equal(na, nb, equal_nan=True))
    return bool(np.array_equal(na, nb))


def _resolve_as_torch(as_torch: bool | None, backend_hint: str | None) -> bool:
    if as_torch is not None:
        if as_torch and not HAS_TORCH:
            raise RuntimeError("as_torch=True requested, but PyTorch is not installed.")
        return as_torch
    if backend_hint == "torch" and HAS_TORCH:
        return True
    if backend_hint == "numpy":
        return False
    return HAS_TORCH


@dataclass
class ReferenceBatch:
    """Frozen Contract v1.0 padded casual enrollment reference batch.

    Shapes:
      rgb: [B, N, 3, 96, 96]
      handwriting: [B, N, 1, 96, 96]
      occlusion: [B, N, 1, 96, 96]
      valid: bool[B, N]
      box_xyxy: [B, N, 4]
      line_id: int32[B, N]
      content_id: int32[B, N]  (-1 when unknown)
      content_conf: [B, N]
      skeleton: Optional[B, N, 1, 96, 96]
      line_features: [B, L, 128]
      line_valid: bool[B, L]
    Constraints: N <= 64, L <= 16.
    """

    rgb: ArrayLike
    handwriting: ArrayLike
    occlusion: ArrayLike
    valid: ArrayLike
    box_xyxy: ArrayLike
    line_id: ArrayLike
    content_id: ArrayLike
    content_conf: ArrayLike
    skeleton: Optional[ArrayLike] = None
    line_features: Optional[ArrayLike] = None
    line_valid: Optional[ArrayLike] = None

    def __post_init__(self) -> None:
        if self.line_features is None or self.line_valid is None:
            raise ValueError("ReferenceBatch requires line_features and line_valid.")

        self.rgb = _coerce_preserve_backend(self.rgb, np.dtype(np.float32), "float32", "rgb")
        self.handwriting = _coerce_preserve_backend(
            self.handwriting, np.dtype(np.float32), "float32", "handwriting"
        )
        self.occlusion = _coerce_preserve_backend(
            self.occlusion, np.dtype(np.float32), "float32", "occlusion"
        )
        self.valid = _coerce_preserve_backend(self.valid, np.dtype(np.bool_), "bool", "valid")
        self.box_xyxy = _coerce_preserve_backend(
            self.box_xyxy, np.dtype(np.float32), "float32", "box_xyxy"
        )
        self.line_id = _coerce_preserve_backend(
            self.line_id, np.dtype(np.int32), "int32", "line_id"
        )
        self.content_id = _coerce_preserve_backend(
            self.content_id, np.dtype(np.int32), "int32", "content_id"
        )
        self.content_conf = _coerce_preserve_backend(
            self.content_conf, np.dtype(np.float32), "float32", "content_conf"
        )
        if self.skeleton is not None:
            self.skeleton = _coerce_preserve_backend(
                self.skeleton, np.dtype(np.float32), "float32", "skeleton"
            )
        self.line_features = _coerce_preserve_backend(
            self.line_features, np.dtype(np.float32), "float32", "line_features"
        )
        self.line_valid = _coerce_preserve_backend(
            self.line_valid, np.dtype(np.bool_), "bool", "line_valid"
        )

        _check_shape(self.rgb, (None, None, 3, PATCH_SIZE, PATCH_SIZE), "ReferenceBatch.rgb")
        b, n = int(self.rgb.shape[0]), int(self.rgb.shape[1])
        if n > MAX_REFERENCE_PATCHES:
            raise ValueError(
                f"ReferenceBatch N={n} exceeds maximum {MAX_REFERENCE_PATCHES}"
            )

        _check_shape(self.handwriting, (b, n, 1, PATCH_SIZE, PATCH_SIZE), "ReferenceBatch.handwriting")
        _check_shape(self.occlusion, (b, n, 1, PATCH_SIZE, PATCH_SIZE), "ReferenceBatch.occlusion")
        _check_shape(self.valid, (b, n), "ReferenceBatch.valid")
        _check_shape(self.box_xyxy, (b, n, 4), "ReferenceBatch.box_xyxy")
        _check_shape(self.line_id, (b, n), "ReferenceBatch.line_id")
        _check_shape(self.content_id, (b, n), "ReferenceBatch.content_id")
        _check_shape(self.content_conf, (b, n), "ReferenceBatch.content_conf")
        if self.skeleton is not None:
            _check_shape(self.skeleton, (b, n, 1, PATCH_SIZE, PATCH_SIZE), "ReferenceBatch.skeleton")

        _check_shape(self.line_features, (b, None, LINE_FEATURE_DIM), "ReferenceBatch.line_features")
        num_lines = int(self.line_features.shape[1])
        if num_lines > MAX_REFERENCE_LINES:
            raise ValueError(
                f"ReferenceBatch L={num_lines} exceeds maximum {MAX_REFERENCE_LINES}"
            )
        _check_shape(self.line_valid, (b, num_lines), "ReferenceBatch.line_valid")

    @property
    def batch_size(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def num_patches(self) -> int:
        return int(self.rgb.shape[1])

    @property
    def num_lines(self) -> int:
        assert self.line_features is not None
        return int(self.line_features.shape[1])

    @property
    def is_torch(self) -> bool:
        return _is_torch_tensor(self.rgb)

    def to_numpy(self) -> "ReferenceBatch":
        return ReferenceBatch(
            rgb=_as_numpy(self.rgb, np.dtype(np.float32)),
            handwriting=_as_numpy(self.handwriting, np.dtype(np.float32)),
            occlusion=_as_numpy(self.occlusion, np.dtype(np.float32)),
            valid=_as_numpy(self.valid, np.dtype(np.bool_)),
            box_xyxy=_as_numpy(self.box_xyxy, np.dtype(np.float32)),
            line_id=_as_numpy(self.line_id, np.dtype(np.int32)),
            content_id=_as_numpy(self.content_id, np.dtype(np.int32)),
            content_conf=_as_numpy(self.content_conf, np.dtype(np.float32)),
            skeleton=None if self.skeleton is None else _as_numpy(self.skeleton, np.dtype(np.float32)),
            line_features=_as_numpy(self.line_features, np.dtype(np.float32)),
            line_valid=_as_numpy(self.line_valid, np.dtype(np.bool_)),
        )

    def to_torch(self, device: Any = None) -> "ReferenceBatch":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for ReferenceBatch.to_torch().")
        return ReferenceBatch(
            rgb=_as_torch(self.rgb, torch.float32, device),
            handwriting=_as_torch(self.handwriting, torch.float32, device),
            occlusion=_as_torch(self.occlusion, torch.float32, device),
            valid=_as_torch(self.valid, torch.bool, device),
            box_xyxy=_as_torch(self.box_xyxy, torch.float32, device),
            line_id=_as_torch(self.line_id, torch.int32, device),
            content_id=_as_torch(self.content_id, torch.int32, device),
            content_conf=_as_torch(self.content_conf, torch.float32, device),
            skeleton=None if self.skeleton is None else _as_torch(self.skeleton, torch.float32, device),
            line_features=_as_torch(self.line_features, torch.float32, device),
            line_valid=_as_torch(self.line_valid, torch.bool, device),
        )

    def to(self, device: Any) -> "ReferenceBatch":
        return self.to_torch(device=device)

    def detach(self) -> "ReferenceBatch":
        return ReferenceBatch(
            rgb=_detach_value(self.rgb),  # type: ignore[arg-type]
            handwriting=_detach_value(self.handwriting),  # type: ignore[arg-type]
            occlusion=_detach_value(self.occlusion),  # type: ignore[arg-type]
            valid=_detach_value(self.valid),  # type: ignore[arg-type]
            box_xyxy=_detach_value(self.box_xyxy),  # type: ignore[arg-type]
            line_id=_detach_value(self.line_id),  # type: ignore[arg-type]
            content_id=_detach_value(self.content_id),  # type: ignore[arg-type]
            content_conf=_detach_value(self.content_conf),  # type: ignore[arg-type]
            skeleton=_detach_value(self.skeleton),
            line_features=_detach_value(self.line_features),
            line_valid=_detach_value(self.line_valid),
        )


@dataclass
class GestureEvidence:
    """Frozen Contract v1.0 per-gesture probabilistic evidence extracted from references.

    Shapes:
      family_prob: [B, M, 96]
      mean: [B, M, 32]
      logvar: [B, M, 32]
      reliability: [B, M]
      patch_id: int32[B, M]
      valid: bool[B, M]
    """

    family_prob: ArrayLike
    mean: ArrayLike
    logvar: ArrayLike
    reliability: ArrayLike
    patch_id: ArrayLike
    valid: ArrayLike

    def __post_init__(self) -> None:
        self.family_prob = _coerce_preserve_backend(
            self.family_prob, np.dtype(np.float32), "float32", "family_prob"
        )
        self.mean = _coerce_preserve_backend(self.mean, np.dtype(np.float32), "float32", "mean")
        self.logvar = _coerce_preserve_backend(
            self.logvar, np.dtype(np.float32), "float32", "logvar"
        )
        self.reliability = _coerce_preserve_backend(
            self.reliability, np.dtype(np.float32), "float32", "reliability"
        )
        self.patch_id = _coerce_preserve_backend(
            self.patch_id, np.dtype(np.int32), "int32", "patch_id"
        )
        self.valid = _coerce_preserve_backend(self.valid, np.dtype(np.bool_), "bool", "valid")

        _check_shape(
            self.family_prob,
            (None, None, NUM_GESTURE_FAMILIES),
            "GestureEvidence.family_prob",
        )
        b, m = int(self.family_prob.shape[0]), int(self.family_prob.shape[1])
        _check_shape(self.mean, (b, m, GESTURE_DIM), "GestureEvidence.mean")
        _check_shape(self.logvar, (b, m, GESTURE_DIM), "GestureEvidence.logvar")
        _check_shape(self.reliability, (b, m), "GestureEvidence.reliability")
        _check_shape(self.patch_id, (b, m), "GestureEvidence.patch_id")
        _check_shape(self.valid, (b, m), "GestureEvidence.valid")

    @property
    def batch_size(self) -> int:
        return int(self.family_prob.shape[0])

    @property
    def num_gestures(self) -> int:
        return int(self.family_prob.shape[1])

    @property
    def is_torch(self) -> bool:
        return _is_torch_tensor(self.family_prob)

    def to_numpy(self) -> "GestureEvidence":
        return GestureEvidence(
            family_prob=_as_numpy(self.family_prob, np.dtype(np.float32)),
            mean=_as_numpy(self.mean, np.dtype(np.float32)),
            logvar=_as_numpy(self.logvar, np.dtype(np.float32)),
            reliability=_as_numpy(self.reliability, np.dtype(np.float32)),
            patch_id=_as_numpy(self.patch_id, np.dtype(np.int32)),
            valid=_as_numpy(self.valid, np.dtype(np.bool_)),
        )

    def to_torch(self, device: Any = None) -> "GestureEvidence":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for GestureEvidence.to_torch().")
        return GestureEvidence(
            family_prob=_as_torch(self.family_prob, torch.float32, device),
            mean=_as_torch(self.mean, torch.float32, device),
            logvar=_as_torch(self.logvar, torch.float32, device),
            reliability=_as_torch(self.reliability, torch.float32, device),
            patch_id=_as_torch(self.patch_id, torch.int32, device),
            valid=_as_torch(self.valid, torch.bool, device),
        )

    def to(self, device: Any) -> "GestureEvidence":
        return self.to_torch(device=device)

    def detach(self) -> "GestureEvidence":
        return GestureEvidence(
            family_prob=_detach_value(self.family_prob),  # type: ignore[arg-type]
            mean=_detach_value(self.mean),  # type: ignore[arg-type]
            logvar=_detach_value(self.logvar),  # type: ignore[arg-type]
            reliability=_detach_value(self.reliability),  # type: ignore[arg-type]
            patch_id=_detach_value(self.patch_id),  # type: ignore[arg-type]
            valid=_detach_value(self.valid),  # type: ignore[arg-type]
        )


_WRITER_FIELDS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("global_mean", (WRITER_GLOBAL_DIM,)),
    ("global_logvar", (WRITER_GLOBAL_DIM,)),
    ("gesture_mean", (NUM_GESTURE_FAMILIES, GESTURE_DIM)),
    ("gesture_logvar", (NUM_GESTURE_FAMILIES, GESTURE_DIM)),
    ("gesture_evidence", (NUM_GESTURE_FAMILIES,)),
    ("rhythm", (RHYTHM_DIM,)),
    ("constraint_style", (CONSTRAINT_STYLE_DIM,)),
    ("quality", (1,)),
)


@dataclass
class WriterPosterior:
    """Frozen Contract v1.0 Probabilistic Personal Motor Dictionary posterior.

    Shapes:
      global_mean: [B, 256]
      global_logvar: [B, 256]
      gesture_mean: [B, 96, 32]
      gesture_logvar: [B, 96, 32]
      gesture_evidence: [B, 96]
      rhythm: [B, 32]
      constraint_style: [B, 32]
      quality: [B, 1]
    """

    global_mean: ArrayLike
    global_logvar: ArrayLike
    gesture_mean: ArrayLike
    gesture_logvar: ArrayLike
    gesture_evidence: ArrayLike
    rhythm: ArrayLike
    constraint_style: ArrayLike
    quality: ArrayLike
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.global_mean = _coerce_preserve_backend(
            self.global_mean, np.dtype(np.float32), "float32", "global_mean"
        )
        _check_shape(self.global_mean, (None, WRITER_GLOBAL_DIM), "WriterPosterior.global_mean")
        b = int(self.global_mean.shape[0])

        for attr, trailing in _WRITER_FIELDS:
            val = _coerce_preserve_backend(
                getattr(self, attr), np.dtype(np.float32), "float32", attr
            )
            _check_shape(val, (b, *trailing), f"WriterPosterior.{attr}")
            setattr(self, attr, val)

        self.metadata = dict(self.metadata) if self.metadata is not None else {}

    @property
    def batch_size(self) -> int:
        return int(self.global_mean.shape[0])

    @property
    def is_torch(self) -> bool:
        return _is_torch_tensor(self.global_mean)

    def to_numpy(self) -> "WriterPosterior":
        return WriterPosterior(
            **{attr: _as_numpy(getattr(self, attr), np.dtype(np.float32)) for attr, _ in _WRITER_FIELDS},
            metadata=dict(self.metadata),
        )

    def to_torch(self, device: Any = None) -> "WriterPosterior":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for WriterPosterior.to_torch().")
        return WriterPosterior(
            **{attr: _as_torch(getattr(self, attr), torch.float32, device) for attr, _ in _WRITER_FIELDS},
            metadata=dict(self.metadata),
        )

    def to(self, device: Any) -> "WriterPosterior":
        return self.to_torch(device=device)

    def detach(self) -> "WriterPosterior":
        return WriterPosterior(
            **{attr: _detach_value(getattr(self, attr)) for attr, _ in _WRITER_FIELDS},  # type: ignore[arg-type]
            metadata=dict(self.metadata),
        )

    def clone(self) -> "WriterPosterior":
        return WriterPosterior(
            **{attr: _clone_value(getattr(self, attr)) for attr, _ in _WRITER_FIELDS},  # type: ignore[arg-type]
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize WriterPosterior preserving all mean/logvar/evidence uncertainty."""
        out: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "backend": "torch" if self.is_torch else "numpy",
            "metadata": dict(self.metadata),
        }
        for attr, _ in _WRITER_FIELDS:
            out[attr] = _as_numpy(getattr(self, attr), np.dtype(np.float32)).tolist()
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        as_torch: bool | None = None,
    ) -> "WriterPosterior":
        use_torch = _resolve_as_torch(as_torch, data.get("backend"))
        kwargs: dict[str, Any] = {}
        for attr, _ in _WRITER_FIELDS:
            arr = np.asarray(data[attr], dtype=np.float32)
            kwargs[attr] = _as_torch(arr, torch.float32) if use_torch else arr
        kwargs["metadata"] = dict(data.get("metadata", {}))
        return cls(**kwargs)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, payload: str, *, as_torch: bool | None = None) -> "WriterPosterior":
        return cls.from_dict(json.loads(payload), as_torch=as_torch)

    def save_json(self, path: str | Path, indent: int | None = 2) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=indent), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path, *, as_torch: bool | None = None) -> "WriterPosterior":
        return cls.from_json(Path(path).read_text(encoding="utf-8"), as_torch=as_torch)

    def save_npz(self, path: str | Path, compressed: bool = True) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            attr: _as_numpy(getattr(self, attr), np.dtype(np.float32)) for attr, _ in _WRITER_FIELDS
        }
        arrays["backend"] = np.array("torch" if self.is_torch else "numpy", dtype=np.str_)
        arrays["metadata_json"] = np.array(
            json.dumps(self.metadata, ensure_ascii=False), dtype=np.str_
        )
        saver = np.savez_compressed if compressed else np.savez
        with target.open("wb") as fh:
            saver(fh, **arrays)
        return target

    @classmethod
    def load_npz(cls, path: str | Path, *, as_torch: bool | None = None) -> "WriterPosterior":
        with np.load(Path(path), allow_pickle=False) as archive:
            backend_hint = str(archive["backend"].item()) if "backend" in archive else None
            use_torch = _resolve_as_torch(as_torch, backend_hint)
            metadata = (
                json.loads(str(archive["metadata_json"].item()))
                if "metadata_json" in archive
                else {}
            )
            kwargs: dict[str, Any] = {}
            for attr, _ in _WRITER_FIELDS:
                arr = np.asarray(archive[attr], dtype=np.float32)
                kwargs[attr] = _as_torch(arr, torch.float32) if use_torch else arr
        return cls(**kwargs, metadata=metadata)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix.lower() == ".json":
            return self.save_json(target)
        return self.save_npz(target)

    @classmethod
    def load(cls, path: str | Path, *, as_torch: bool | None = None) -> "WriterPosterior":
        target = Path(path)
        if target.suffix.lower() == ".json":
            return cls.load_json(target, as_torch=as_torch)
        return cls.load_npz(target, as_torch=as_torch)

    def equals(self, other: "WriterPosterior", atol: float = 0.0) -> bool:
        if not isinstance(other, WriterPosterior) or self.metadata != other.metadata:
            return False
        return all(
            _arrays_equal(getattr(self, attr), getattr(other, attr), atol=atol)
            for attr, _ in _WRITER_FIELDS
        )


_MATERIAL_FIELDS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("pen_logits", (NUM_PEN_TYPES,)),
    ("ink_rgb_linear", (3,)),
    ("params", (MATERIAL_PARAM_DIM,)),
    ("logvar", (MATERIAL_PARAM_DIM,)),
)


@dataclass
class MaterialPosterior:
    """Frozen Contract v1.0 pen & ink material posterior.

    Shapes:
      pen_logits: [B, 4]  (gel, ballpoint, fountain, pencil)
      ink_rgb_linear: [B, 3]
      params: [B, 24]
      logvar: [B, 24]
    """

    pen_logits: ArrayLike
    ink_rgb_linear: ArrayLike
    params: ArrayLike
    logvar: ArrayLike
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.pen_logits = _coerce_preserve_backend(
            self.pen_logits, np.dtype(np.float32), "float32", "pen_logits"
        )
        _check_shape(self.pen_logits, (None, NUM_PEN_TYPES), "MaterialPosterior.pen_logits")
        b = int(self.pen_logits.shape[0])

        for attr, trailing in _MATERIAL_FIELDS:
            val = _coerce_preserve_backend(
                getattr(self, attr), np.dtype(np.float32), "float32", attr
            )
            _check_shape(val, (b, *trailing), f"MaterialPosterior.{attr}")
            setattr(self, attr, val)

        self.metadata = dict(self.metadata) if self.metadata is not None else {}

    @property
    def batch_size(self) -> int:
        return int(self.pen_logits.shape[0])

    @property
    def is_torch(self) -> bool:
        return _is_torch_tensor(self.pen_logits)

    @property
    def pen_probs(self) -> ArrayLike:
        """Softmax probabilities over (gel, ballpoint, fountain, pencil)."""
        if _is_torch_tensor(self.pen_logits):
            return torch.softmax(self.pen_logits, dim=-1)
        logits = _as_numpy(self.pen_logits, np.dtype(np.float32))
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        exps = np.exp(shifted)
        return (exps / np.sum(exps, axis=-1, keepdims=True)).astype(np.float32)

    @property
    def dominant_pen_types(self) -> list[PenType]:
        logits = _as_numpy(self.pen_logits, np.dtype(np.float32))
        return [PenType(int(idx)) for idx in np.argmax(logits, axis=-1)]

    def to_numpy(self) -> "MaterialPosterior":
        return MaterialPosterior(
            **{attr: _as_numpy(getattr(self, attr), np.dtype(np.float32)) for attr, _ in _MATERIAL_FIELDS},
            metadata=dict(self.metadata),
        )

    def to_torch(self, device: Any = None) -> "MaterialPosterior":
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for MaterialPosterior.to_torch().")
        return MaterialPosterior(
            **{attr: _as_torch(getattr(self, attr), torch.float32, device) for attr, _ in _MATERIAL_FIELDS},
            metadata=dict(self.metadata),
        )

    def to(self, device: Any) -> "MaterialPosterior":
        return self.to_torch(device=device)

    def detach(self) -> "MaterialPosterior":
        return MaterialPosterior(
            **{attr: _detach_value(getattr(self, attr)) for attr, _ in _MATERIAL_FIELDS},  # type: ignore[arg-type]
            metadata=dict(self.metadata),
        )

    def clone(self) -> "MaterialPosterior":
        return MaterialPosterior(
            **{attr: _clone_value(getattr(self, attr)) for attr, _ in _MATERIAL_FIELDS},  # type: ignore[arg-type]
            metadata=dict(self.metadata),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "backend": "torch" if self.is_torch else "numpy",
            "metadata": dict(self.metadata),
        }
        for attr, _ in _MATERIAL_FIELDS:
            out[attr] = _as_numpy(getattr(self, attr), np.dtype(np.float32)).tolist()
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        as_torch: bool | None = None,
    ) -> "MaterialPosterior":
        use_torch = _resolve_as_torch(as_torch, data.get("backend"))
        kwargs: dict[str, Any] = {}
        for attr, _ in _MATERIAL_FIELDS:
            arr = np.asarray(data[attr], dtype=np.float32)
            kwargs[attr] = _as_torch(arr, torch.float32) if use_torch else arr
        kwargs["metadata"] = dict(data.get("metadata", {}))
        return cls(**kwargs)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, payload: str, *, as_torch: bool | None = None) -> "MaterialPosterior":
        return cls.from_dict(json.loads(payload), as_torch=as_torch)

    def save_json(self, path: str | Path, indent: int | None = 2) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=indent), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path, *, as_torch: bool | None = None) -> "MaterialPosterior":
        return cls.from_json(Path(path).read_text(encoding="utf-8"), as_torch=as_torch)

    def save_npz(self, path: str | Path, compressed: bool = True) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {
            attr: _as_numpy(getattr(self, attr), np.dtype(np.float32)) for attr, _ in _MATERIAL_FIELDS
        }
        arrays["backend"] = np.array("torch" if self.is_torch else "numpy", dtype=np.str_)
        arrays["metadata_json"] = np.array(
            json.dumps(self.metadata, ensure_ascii=False), dtype=np.str_
        )
        saver = np.savez_compressed if compressed else np.savez
        with target.open("wb") as fh:
            saver(fh, **arrays)
        return target

    @classmethod
    def load_npz(cls, path: str | Path, *, as_torch: bool | None = None) -> "MaterialPosterior":
        with np.load(Path(path), allow_pickle=False) as archive:
            backend_hint = str(archive["backend"].item()) if "backend" in archive else None
            use_torch = _resolve_as_torch(as_torch, backend_hint)
            metadata = (
                json.loads(str(archive["metadata_json"].item()))
                if "metadata_json" in archive
                else {}
            )
            kwargs: dict[str, Any] = {}
            for attr, _ in _MATERIAL_FIELDS:
                arr = np.asarray(archive[attr], dtype=np.float32)
                kwargs[attr] = _as_torch(arr, torch.float32) if use_torch else arr
        return cls(**kwargs, metadata=metadata)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix.lower() == ".json":
            return self.save_json(target)
        return self.save_npz(target)

    @classmethod
    def load(cls, path: str | Path, *, as_torch: bool | None = None) -> "MaterialPosterior":
        target = Path(path)
        if target.suffix.lower() == ".json":
            return cls.load_json(target, as_torch=as_torch)
        return cls.load_npz(target, as_torch=as_torch)

    def equals(self, other: "MaterialPosterior", atol: float = 0.0) -> bool:
        if not isinstance(other, MaterialPosterior) or self.metadata != other.metadata:
            return False
        return all(
            _arrays_equal(getattr(self, attr), getattr(other, attr), atol=atol)
            for attr, _ in _MATERIAL_FIELDS
        )
