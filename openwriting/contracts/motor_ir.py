"""Frozen Contract v1.0: MotorIR and Observation/Operation enums.

Coordinate convention: millimeters (mm), top-left origin (0, 0), +Y downward.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CONTRACT_VERSION = "1.0"


class Observation(IntEnum):
    """Observation provenance for each physical MotorIR channel."""

    UNAVAILABLE = 0
    MEASURED = 1
    INFERRED = 2
    GENERATED = 3


class Operation(IntEnum):
    """Atomic motor segment operation types."""

    CONTACT = 0
    DRAW = 1
    LIFT = 2
    AIR_MOVE = 3
    DOT = 4
    RETRACE = 5
    CROSS_OUT = 6


class ChannelIndex(IntEnum):
    """Fixed channel order for observation[S, 7] and confidence[S, 7]."""

    GEOMETRY = 0
    DURATION = 1
    TIME_WARP = 2
    PRESSURE = 3
    TILT_X = 4
    TILT_Y = 5
    NIB_ANGLE = 6


CHANNEL_NAMES: tuple[str, ...] = (
    "geometry",
    "duration",
    "time_warp",
    "pressure",
    "tilt_x",
    "tilt_y",
    "nib_angle",
)
NUM_CHANNELS = len(CHANNEL_NAMES)

CONTACT_OPERATIONS: frozenset[int] = frozenset(
    {
        int(Operation.CONTACT),
        int(Operation.DRAW),
        int(Operation.DOT),
        int(Operation.RETRACE),
        int(Operation.CROSS_OUT),
    }
)
PEN_UP_OPERATIONS: frozenset[int] = frozenset(
    {
        int(Operation.LIFT),
        int(Operation.AIR_MOVE),
    }
)
STROKE_DRAW_OPERATIONS: frozenset[int] = frozenset(
    {
        int(Operation.DRAW),
        int(Operation.RETRACE),
        int(Operation.CROSS_OUT),
    }
)

_MOTOR_ARRAY_SPECS: tuple[tuple[str, np.dtype, tuple[int, ...]], ...] = (
    ("node_id", np.dtype(np.int32), ()),
    ("stroke_id", np.dtype(np.int32), ()),
    ("operation", np.dtype(np.uint8), ()),
    ("bezier_mm", np.dtype(np.float32), (4, 2)),
    ("duration_ms", np.dtype(np.float32), ()),
    ("time_warp", np.dtype(np.float32), (4,)),
    ("pressure", np.dtype(np.float32), (4,)),
    ("tilt_xy", np.dtype(np.float32), (4, 2)),
    ("nib_angle", np.dtype(np.float32), (4,)),
    ("observation", np.dtype(np.uint8), (NUM_CHANNELS,)),
    ("confidence", np.dtype(np.float32), (NUM_CHANNELS,)),
)


def _to_numpy(value: Any, dtype: np.dtype) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def default_motor_metadata(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return a canonical MotorIR metadata dictionary with required keys."""
    meta: dict[str, Any] = {
        "coordinate_unit": "mm",
        "coordinate_origin": "top_left_y_down",
        "source_provenance": "unknown",
        "device_calibration": {},
        "seed": None,
        "contract_version": CONTRACT_VERSION,
    }
    if overrides:
        meta.update(dict(overrides))
    return meta


@dataclass
class MotorIR:
    """Frozen Contract v1.0 Motor Intermediate Representation.

    All coordinates are in millimeters (mm) with top-left origin and +Y downward.
    Every array has leading dimension S (number of motor segments).
    """

    node_id: np.ndarray
    stroke_id: np.ndarray
    operation: np.ndarray
    bezier_mm: np.ndarray
    duration_ms: np.ndarray
    time_warp: np.ndarray
    pressure: np.ndarray
    tilt_xy: np.ndarray
    nib_angle: np.ndarray
    observation: np.ndarray
    confidence: np.ndarray
    metadata: dict[str, Any] = field(default_factory=default_motor_metadata)

    def __post_init__(self) -> None:
        self.node_id = _to_numpy(self.node_id, np.dtype(np.int32))
        if self.node_id.ndim != 1:
            raise ValueError(f"node_id must have shape [S], got {self.node_id.shape}")
        num_seg = int(self.node_id.shape[0])

        for attr, dtype, trailing in _MOTOR_ARRAY_SPECS:
            arr = _to_numpy(getattr(self, attr), dtype)
            expected_shape = (num_seg, *trailing)
            if arr.shape != expected_shape:
                raise ValueError(
                    f"MotorIR.{attr} expected shape {expected_shape}, got {arr.shape}"
                )
            setattr(self, attr, arr)

        if not isinstance(self.metadata, dict):
            self.metadata = dict(self.metadata)
        self.metadata = default_motor_metadata(self.metadata)

    def __len__(self) -> int:
        return int(self.node_id.shape[0])

    @property
    def num_segments(self) -> int:
        return int(self.node_id.shape[0])

    def is_contact_mask(self) -> np.ndarray:
        """Boolean mask [S] identifying pen-down / contact operations."""
        return np.isin(self.operation, list(CONTACT_OPERATIONS))

    def is_pen_up_mask(self) -> np.ndarray:
        """Boolean mask [S] identifying LIFT and AIR_MOVE operations."""
        return np.isin(self.operation, list(PEN_UP_OPERATIONS))

    def channel_mask(
        self,
        channel: int | str | ChannelIndex,
        status: Observation = Observation.MEASURED,
    ) -> np.ndarray:
        """Boolean mask [S] where the given channel has the requested Observation."""
        if isinstance(channel, str):
            try:
                ch_idx = CHANNEL_NAMES.index(channel)
            except ValueError as exc:
                raise ValueError(
                    f"Unknown MotorIR channel {channel!r}; expected one of {CHANNEL_NAMES}"
                ) from exc
        else:
            ch_idx = int(channel)
        return self.observation[:, ch_idx] == int(status)

    @classmethod
    def empty(cls, metadata: Mapping[str, Any] | None = None) -> "MotorIR":
        """Construct a valid empty (S=0) MotorIR."""
        return cls(
            node_id=np.zeros((0,), dtype=np.int32),
            stroke_id=np.zeros((0,), dtype=np.int32),
            operation=np.zeros((0,), dtype=np.uint8),
            bezier_mm=np.zeros((0, 4, 2), dtype=np.float32),
            duration_ms=np.zeros((0,), dtype=np.float32),
            time_warp=np.zeros((0, 4), dtype=np.float32),
            pressure=np.zeros((0, 4), dtype=np.float32),
            tilt_xy=np.zeros((0, 4, 2), dtype=np.float32),
            nib_angle=np.zeros((0, 4), dtype=np.float32),
            observation=np.zeros((0, NUM_CHANNELS), dtype=np.uint8),
            confidence=np.zeros((0, NUM_CHANNELS), dtype=np.float32),
            metadata=default_motor_metadata(metadata),
        )

    @classmethod
    def concat(
        cls,
        items: Sequence["MotorIR"],
        metadata: Mapping[str, Any] | None = None,
        reindex_strokes: bool = False,
    ) -> "MotorIR":
        """Concatenate multiple MotorIR instances along the segment axis."""
        if not items:
            return cls.empty(metadata=metadata)
        if reindex_strokes:
            stroke_chunks: list[np.ndarray] = []
            offset = 0
            for item in items:
                if len(item) == 0:
                    stroke_chunks.append(item.stroke_id)
                    continue
                min_sid = int(item.stroke_id.min())
                shifted = item.stroke_id - min_sid + offset
                stroke_chunks.append(shifted.astype(np.int32))
                offset = int(shifted.max()) + 1
            stroke_id = np.concatenate(stroke_chunks, axis=0)
        else:
            stroke_id = np.concatenate([m.stroke_id for m in items], axis=0)

        merged_meta = default_motor_metadata(items[0].metadata)
        if metadata:
            merged_meta.update(dict(metadata))

        return cls(
            node_id=np.concatenate([m.node_id for m in items], axis=0),
            stroke_id=stroke_id,
            operation=np.concatenate([m.operation for m in items], axis=0),
            bezier_mm=np.concatenate([m.bezier_mm for m in items], axis=0),
            duration_ms=np.concatenate([m.duration_ms for m in items], axis=0),
            time_warp=np.concatenate([m.time_warp for m in items], axis=0),
            pressure=np.concatenate([m.pressure for m in items], axis=0),
            tilt_xy=np.concatenate([m.tilt_xy for m in items], axis=0),
            nib_angle=np.concatenate([m.nib_angle for m in items], axis=0),
            observation=np.concatenate([m.observation for m in items], axis=0),
            confidence=np.concatenate([m.confidence for m in items], axis=0),
            metadata=merged_meta,
        )

    def to_torch(self, device: Any = None) -> dict[str, Any]:
        """Convert array fields to PyTorch tensors (requires torch)."""
        import torch

        out: dict[str, Any] = {}
        for attr, _, _ in _MOTOR_ARRAY_SPECS:
            t = torch.from_numpy(np.ascontiguousarray(getattr(self, attr)))
            if device is not None:
                t = t.to(device)
            out[attr] = t
        return out

    def to_dict(self) -> dict[str, Any]:
        """Convert MotorIR to a JSON-serializable dictionary."""
        data: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "num_segments": self.num_segments,
            "metadata": self.metadata,
        }
        for attr, _, _ in _MOTOR_ARRAY_SPECS:
            data[attr] = getattr(self, attr).tolist()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MotorIR":
        """Reconstruct MotorIR from a dictionary produced by to_dict()."""
        num_seg = len(data["node_id"])
        kwargs: dict[str, Any] = {}
        for attr, dtype, trailing in _MOTOR_ARRAY_SPECS:
            raw = data[attr]
            arr = np.asarray(raw, dtype=dtype)
            if num_seg == 0:
                arr = arr.reshape((0, *trailing))
            kwargs[attr] = arr
        kwargs["metadata"] = dict(data.get("metadata", {}))
        return cls(**kwargs)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> "MotorIR":
        return cls.from_dict(json.loads(payload))

    def save_json(self, path: str | Path, indent: int | None = 2) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=indent), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "MotorIR":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def save_npz(self, path: str | Path, compressed: bool = True) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {attr: getattr(self, attr) for attr, _, _ in _MOTOR_ARRAY_SPECS}
        arrays["metadata_json"] = np.array(
            json.dumps(self.metadata, ensure_ascii=False), dtype=np.str_
        )
        saver = np.savez_compressed if compressed else np.savez
        with target.open("wb") as fh:
            saver(fh, **arrays)
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> "MotorIR":
        with np.load(Path(path), allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata_json"].item()))
            kwargs = {attr: archive[attr] for attr, _, _ in _MOTOR_ARRAY_SPECS}
        return cls(**kwargs, metadata=metadata)

    def save(self, path: str | Path) -> Path:
        """Save to .npz or .json based on file extension."""
        target = Path(path)
        if target.suffix.lower() == ".json":
            return self.save_json(target)
        return self.save_npz(target)

    @classmethod
    def load(cls, path: str | Path) -> "MotorIR":
        """Load from .npz or .json based on file extension."""
        target = Path(path)
        if target.suffix.lower() == ".json":
            return cls.load_json(target)
        return cls.load_npz(target)

    def serialized_bytes(self, compressed: bool = True) -> int:
        """Measure exact serialized byte size (including all channels & metadata)."""
        buf = io.BytesIO()
        arrays: dict[str, Any] = {attr: getattr(self, attr) for attr, _, _ in _MOTOR_ARRAY_SPECS}
        arrays["metadata_json"] = np.array(
            json.dumps(self.metadata, ensure_ascii=False), dtype=np.str_
        )
        saver = np.savez_compressed if compressed else np.savez
        saver(buf, **arrays)
        return buf.tell()

    def equals(self, other: "MotorIR", atol: float = 0.0) -> bool:
        """Check exact or tolerance-bounded structural & numeric equality."""
        if not isinstance(other, MotorIR):
            return False
        if self.metadata != other.metadata:
            return False
        for attr, dtype, _ in _MOTOR_ARRAY_SPECS:
            a = getattr(self, attr)
            b = getattr(other, attr)
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            if np.issubdtype(dtype, np.floating) and atol > 0.0:
                if not np.allclose(a, b, atol=atol, rtol=0.0, equal_nan=True):
                    return False
            else:
                if not np.array_equal(a, b, equal_nan=np.issubdtype(dtype, np.floating)):
                    return False
        return True
