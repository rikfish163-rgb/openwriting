"""Frozen Contract v1.0: DocumentGraph schema and builder.

Coordinate convention: millimeters (mm), top-left origin (0, 0), +Y downward.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CONTRACT_VERSION = "1.0"


class NodeType(IntEnum):
    """Frozen Contract v1.0 semantic node types for structured documents."""

    PAGE = 0
    REGION = 1
    LINE = 2
    GLYPH = 3
    RADICAL = 4
    FORMULA = 5
    FRACTION = 6
    ROOT = 7
    SUPERSCRIPT = 8
    SUBSCRIPT = 9
    MATRIX = 10
    TABLE = 11
    CELL = 12
    RULE = 13
    PLOT = 14
    AXIS = 15
    TICK = 16
    CURVE = 17
    MARKER = 18
    LABEL = 19
    ANNOTATION = 20
    CORRECTION = 21


class EdgeType(IntEnum):
    """Frozen Contract v1.0 typed edges between DocumentGraph nodes."""

    NEXT = 0
    CONTAINS = 1
    ABOVE = 2
    BELOW = 3
    ALIGNED_WITH = 4
    NUMERATOR_OF = 5
    DENOMINATOR_OF = 6
    SCRIPT_OF = 7
    CONNECTED_TO = 8
    ANCHORED_TO = 9


class ConstraintFlag(IntFlag):
    """Bitflags packed into DocumentGraph.constraints (uint32[N])."""

    NONE = 0
    MANDATORY = 1 << 0
    LOCK_BOX = 1 << 1
    LOCK_ANCHOR = 1 << 2
    PRESERVE_NUMERIC = 1 << 3
    PRESERVE_MATH_RELATIONS = 1 << 4
    TEMPLATE_LOCKED = 1 << 5
    ALLOW_CORRECTION = 1 << 6
    ALIGN_BASELINE = 1 << 7
    CONSTRAINED_CURVE = 1 << 8
    HANDWRITTEN = 1 << 9


LEAF_HANDWRITTEN_NODE_TYPES: frozenset[int] = frozenset(
    {
        int(NodeType.GLYPH),
        int(NodeType.CURVE),
        int(NodeType.MARKER),
        int(NodeType.LABEL),
    }
)


def identity_transform() -> np.ndarray:
    """Return a float32[2, 3] 2D identity affine transform."""
    return np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)


def default_graph_metadata(overrides: Mapping[str, Any] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "coordinate_unit": "mm",
        "coordinate_origin": "top_left_y_down",
        "contract_version": CONTRACT_VERSION,
    }
    if overrides:
        meta.update(dict(overrides))
    return meta


def _to_numpy(value: Any, dtype: np.dtype) -> np.ndarray:
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


_NODE_ARRAY_SPECS: tuple[tuple[str, np.dtype, tuple[int, ...]], ...] = (
    ("node_type", np.dtype(np.int16), ()),
    ("content_id", np.dtype(np.int32), ()),
    ("parent_id", np.dtype(np.int32), ()),
    ("box_xyxy_mm", np.dtype(np.float32), (4,)),
    ("anchor_mm", np.dtype(np.float32), (2,)),
    ("local_transform", np.dtype(np.float32), (2, 3)),
    ("constraints", np.dtype(np.uint32), ()),
)


@dataclass
class DocumentGraph:
    """Frozen Contract v1.0 spatial/semantic graph for a structured document.

    Coordinates are in millimeters (mm), top-left origin, +Y downward.
    """

    node_type: np.ndarray
    content_id: np.ndarray
    parent_id: np.ndarray
    box_xyxy_mm: np.ndarray
    anchor_mm: np.ndarray
    local_transform: np.ndarray
    constraints: np.ndarray
    edge_index: np.ndarray
    edge_type: np.ndarray
    content_table: list[str]
    payload: list[dict[str, Any]]
    metadata: dict[str, Any] = field(default_factory=default_graph_metadata)

    def __post_init__(self) -> None:
        self.node_type = _to_numpy(self.node_type, np.dtype(np.int16))
        if self.node_type.ndim != 1:
            raise ValueError(
                f"DocumentGraph.node_type must have shape [N], got {self.node_type.shape}"
            )
        num_nodes = int(self.node_type.shape[0])

        for attr, dtype, trailing in _NODE_ARRAY_SPECS:
            arr = _to_numpy(getattr(self, attr), dtype)
            expected = (num_nodes, *trailing)
            if arr.shape != expected:
                raise ValueError(
                    f"DocumentGraph.{attr} expected shape {expected}, got {arr.shape}"
                )
            setattr(self, attr, arr)

        self.edge_index = _to_numpy(self.edge_index, np.dtype(np.int32))
        if self.edge_index.size == 0 and self.edge_index.shape in {(0,), (2, 0)}:
            self.edge_index = self.edge_index.reshape((2, 0))
        if self.edge_index.ndim != 2 or self.edge_index.shape[0] != 2:
            raise ValueError(
                f"DocumentGraph.edge_index must have shape [2, E], got {self.edge_index.shape}"
            )
        num_edges = int(self.edge_index.shape[1])

        self.edge_type = _to_numpy(self.edge_type, np.dtype(np.int16))
        if self.edge_type.shape != (num_edges,):
            raise ValueError(
                f"DocumentGraph.edge_type expected shape ({num_edges},), got {self.edge_type.shape}"
            )

        self.content_table = [str(s) for s in self.content_table]
        self.payload = [dict(p) if p is not None else {} for p in self.payload]
        if len(self.payload) != num_nodes:
            raise ValueError(
                f"DocumentGraph.payload length ({len(self.payload)}) must equal N ({num_nodes})"
            )

        self.metadata = default_graph_metadata(self.metadata)

    def __len__(self) -> int:
        return int(self.node_type.shape[0])

    @property
    def num_nodes(self) -> int:
        return int(self.node_type.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def content_of(self, node_idx: int) -> str:
        """Return text content string for node_idx, or '' if content_id < 0."""
        cid = int(self.content_id[node_idx])
        if cid < 0 or cid >= len(self.content_table):
            return ""
        return self.content_table[cid]

    def children_of(self, node_idx: int) -> list[int]:
        """Return all child node indices whose parent_id == node_idx."""
        return np.flatnonzero(self.parent_id == int(node_idx)).astype(int).tolist()

    def nodes_of_type(self, node_type: NodeType | int) -> np.ndarray:
        """Return int32 indices of nodes with the specified NodeType."""
        return np.flatnonzero(self.node_type == int(node_type)).astype(np.int32)

    def edges_of_type(self, edge_type: EdgeType | int) -> np.ndarray:
        """Return int32[2, K] (src, dst) pairs for edges of the specified EdgeType."""
        mask = self.edge_type == int(edge_type)
        return self.edge_index[:, mask]

    def has_flag(self, node_idx: int, flag: ConstraintFlag) -> bool:
        return bool(int(self.constraints[node_idx]) & int(flag))

    def mandatory_node_indices(self) -> np.ndarray:
        """Return node indices that must be realized by a handwriting generator."""
        template_locked = (self.constraints & np.uint32(ConstraintFlag.TEMPLATE_LOCKED)) != 0
        explicit_mandatory = (self.constraints & np.uint32(ConstraintFlag.MANDATORY)) != 0
        if np.any(explicit_mandatory):
            return np.flatnonzero(explicit_mandatory & ~template_locked).astype(np.int32)
        leaf_mask = np.isin(self.node_type, list(LEAF_HANDWRITTEN_NODE_TYPES))
        return np.flatnonzero(leaf_mask & ~template_locked).astype(np.int32)

    def to_torch(self, device: Any = None) -> dict[str, Any]:
        """Convert array fields to PyTorch tensors (requires torch)."""
        import torch

        out: dict[str, Any] = {}
        for attr, _, _ in _NODE_ARRAY_SPECS:
            t = torch.from_numpy(np.ascontiguousarray(getattr(self, attr)))
            if device is not None:
                t = t.to(device)
            out[attr] = t
        for attr in ("edge_index", "edge_type"):
            t = torch.from_numpy(np.ascontiguousarray(getattr(self, attr)))
            if device is not None:
                t = t.to(device)
            out[attr] = t
        out["content_table"] = list(self.content_table)
        out["payload"] = [dict(p) for p in self.payload]
        out["metadata"] = dict(self.metadata)
        return out

    def to_dict(self) -> dict[str, Any]:
        """Convert DocumentGraph to a JSON-serializable dictionary."""
        data: dict[str, Any] = {
            "contract_version": CONTRACT_VERSION,
            "num_nodes": self.num_nodes,
            "num_edges": self.num_edges,
            "content_table": list(self.content_table),
            "payload": self.payload,
            "metadata": self.metadata,
        }
        for attr, _, _ in _NODE_ARRAY_SPECS:
            data[attr] = getattr(self, attr).tolist()
        data["edge_index"] = self.edge_index.tolist()
        data["edge_type"] = self.edge_type.tolist()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DocumentGraph":
        """Reconstruct DocumentGraph from a dictionary produced by to_dict()."""
        num_nodes = len(data["node_type"])
        kwargs: dict[str, Any] = {}
        for attr, dtype, trailing in _NODE_ARRAY_SPECS:
            arr = np.asarray(data[attr], dtype=dtype)
            if num_nodes == 0:
                arr = arr.reshape((0, *trailing))
            kwargs[attr] = arr

        raw_ei = np.asarray(data["edge_index"], dtype=np.int32)
        if raw_ei.size == 0:
            raw_ei = raw_ei.reshape((2, 0))
        kwargs["edge_index"] = raw_ei
        kwargs["edge_type"] = np.asarray(data["edge_type"], dtype=np.int16)
        kwargs["content_table"] = [str(x) for x in data["content_table"]]
        kwargs["payload"] = [dict(p) for p in data["payload"]]
        kwargs["metadata"] = dict(data.get("metadata", {}))
        return cls(**kwargs)

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_json(cls, payload: str) -> "DocumentGraph":
        return cls.from_dict(json.loads(payload))

    def save_json(self, path: str | Path, indent: int | None = 2) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json(indent=indent), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "DocumentGraph":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    def save_npz(self, path: str | Path, compressed: bool = True) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {attr: getattr(self, attr) for attr, _, _ in _NODE_ARRAY_SPECS}
        arrays["edge_index"] = self.edge_index
        arrays["edge_type"] = self.edge_type
        arrays["content_table_json"] = np.array(
            json.dumps(self.content_table, ensure_ascii=False), dtype=np.str_
        )
        arrays["payload_json"] = np.array(
            json.dumps(self.payload, ensure_ascii=False), dtype=np.str_
        )
        arrays["metadata_json"] = np.array(
            json.dumps(self.metadata, ensure_ascii=False), dtype=np.str_
        )
        saver = np.savez_compressed if compressed else np.savez
        with target.open("wb") as fh:
            saver(fh, **arrays)
        return target

    @classmethod
    def load_npz(cls, path: str | Path) -> "DocumentGraph":
        with np.load(Path(path), allow_pickle=False) as archive:
            kwargs: dict[str, Any] = {attr: archive[attr] for attr, _, _ in _NODE_ARRAY_SPECS}
            kwargs["edge_index"] = archive["edge_index"]
            kwargs["edge_type"] = archive["edge_type"]
            kwargs["content_table"] = json.loads(str(archive["content_table_json"].item()))
            kwargs["payload"] = json.loads(str(archive["payload_json"].item()))
            kwargs["metadata"] = json.loads(str(archive["metadata_json"].item()))
        return cls(**kwargs)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        if target.suffix.lower() == ".json":
            return self.save_json(target)
        return self.save_npz(target)

    @classmethod
    def load(cls, path: str | Path) -> "DocumentGraph":
        target = Path(path)
        if target.suffix.lower() == ".json":
            return cls.load_json(target)
        return cls.load_npz(target)

    def equals(self, other: "DocumentGraph", atol: float = 0.0) -> bool:
        if not isinstance(other, DocumentGraph):
            return False
        if (
            self.content_table != other.content_table
            or self.payload != other.payload
            or self.metadata != other.metadata
        ):
            return False
        for attr, dtype, _ in _NODE_ARRAY_SPECS:
            a = getattr(self, attr)
            b = getattr(other, attr)
            if a.shape != b.shape or a.dtype != b.dtype:
                return False
            if np.issubdtype(dtype, np.floating) and atol > 0.0:
                if not np.allclose(a, b, atol=atol, rtol=0.0, equal_nan=True):
                    return False
            elif not np.array_equal(a, b, equal_nan=np.issubdtype(dtype, np.floating)):
                return False
        if not np.array_equal(self.edge_index, other.edge_index):
            return False
        if not np.array_equal(self.edge_type, other.edge_type):
            return False
        return True


class DocumentGraphBuilder:
    """Ergonomic builder for constructing verified DocumentGraph instances."""

    def __init__(self, metadata: Mapping[str, Any] | None = None) -> None:
        self._node_types: list[int] = []
        self._content_ids: list[int] = []
        self._parent_ids: list[int] = []
        self._boxes: list[list[float]] = []
        self._anchors: list[list[float]] = []
        self._transforms: list[np.ndarray] = []
        self._constraints: list[int] = []
        self._payloads: list[dict[str, Any]] = []
        self._edges_src: list[int] = []
        self._edges_dst: list[int] = []
        self._edge_types: list[int] = []
        self._content_table: list[str] = []
        self._content_index: dict[str, int] = {}
        self._metadata = default_graph_metadata(metadata)

    def intern_content(self, text: str | None) -> int:
        if text is None:
            return -1
        if text in self._content_index:
            return self._content_index[text]
        idx = len(self._content_table)
        self._content_table.append(text)
        self._content_index[text] = idx
        return idx

    def add_node(
        self,
        node_type: NodeType,
        box_xyxy_mm: Sequence[float],
        *,
        parent_id: int = -1,
        content: str | None = None,
        anchor_mm: Sequence[float] | None = None,
        local_transform: np.ndarray | None = None,
        constraints: ConstraintFlag | int = ConstraintFlag.NONE,
        payload: Mapping[str, Any] | None = None,
        add_contains_edge: bool = True,
    ) -> int:
        node_idx = len(self._node_types)
        x0, y0, x1, y1 = (float(box_xyxy_mm[0]), float(box_xyxy_mm[1]), float(box_xyxy_mm[2]), float(box_xyxy_mm[3]))
        if anchor_mm is None:
            anchor = [0.5 * (x0 + x1), 0.5 * (y0 + y1)]
        else:
            anchor = [float(anchor_mm[0]), float(anchor_mm[1])]

        self._node_types.append(int(node_type))
        self._content_ids.append(self.intern_content(content))
        self._parent_ids.append(int(parent_id))
        self._boxes.append([x0, y0, x1, y1])
        self._anchors.append(anchor)
        self._transforms.append(
            identity_transform()
            if local_transform is None
            else np.asarray(local_transform, dtype=np.float32)
        )
        self._constraints.append(int(constraints))
        self._payloads.append(dict(payload) if payload is not None else {})

        if add_contains_edge and parent_id >= 0:
            self.add_edge(parent_id, node_idx, EdgeType.CONTAINS)
        return node_idx

    def add_edge(self, src: int, dst: int, edge_type: EdgeType) -> None:
        self._edges_src.append(int(src))
        self._edges_dst.append(int(dst))
        self._edge_types.append(int(edge_type))

    def set_box(self, node_idx: int, box_xyxy_mm: Sequence[float]) -> None:
        self._boxes[node_idx] = [float(v) for v in box_xyxy_mm]

    def set_anchor(self, node_idx: int, anchor_mm: Sequence[float]) -> None:
        self._anchors[node_idx] = [float(anchor_mm[0]), float(anchor_mm[1])]

    def update_payload(self, node_idx: int, updates: Mapping[str, Any]) -> None:
        self._payloads[node_idx].update(dict(updates))

    def add_constraints(self, node_idx: int, flags: ConstraintFlag | int) -> None:
        self._constraints[node_idx] |= int(flags)

    def build(self) -> DocumentGraph:
        n = len(self._node_types)
        e = len(self._edge_types)
        if n == 0:
            return DocumentGraph(
                node_type=np.zeros((0,), dtype=np.int16),
                content_id=np.zeros((0,), dtype=np.int32),
                parent_id=np.zeros((0,), dtype=np.int32),
                box_xyxy_mm=np.zeros((0, 4), dtype=np.float32),
                anchor_mm=np.zeros((0, 2), dtype=np.float32),
                local_transform=np.zeros((0, 2, 3), dtype=np.float32),
                constraints=np.zeros((0,), dtype=np.uint32),
                edge_index=np.zeros((2, 0), dtype=np.int32),
                edge_type=np.zeros((0,), dtype=np.int16),
                content_table=[],
                payload=[],
                metadata=self._metadata,
            )

        edge_index = (
            np.array([self._edges_src, self._edges_dst], dtype=np.int32)
            if e > 0
            else np.zeros((2, 0), dtype=np.int32)
        )
        return DocumentGraph(
            node_type=np.asarray(self._node_types, dtype=np.int16),
            content_id=np.asarray(self._content_ids, dtype=np.int32),
            parent_id=np.asarray(self._parent_ids, dtype=np.int32),
            box_xyxy_mm=np.asarray(self._boxes, dtype=np.float32),
            anchor_mm=np.asarray(self._anchors, dtype=np.float32),
            local_transform=np.stack(self._transforms, axis=0).astype(np.float32),
            constraints=np.asarray(self._constraints, dtype=np.uint32),
            edge_index=edge_index,
            edge_type=np.asarray(self._edge_types, dtype=np.int16),
            content_table=list(self._content_table),
            payload=[dict(p) for p in self._payloads],
            metadata=dict(self._metadata),
        )
