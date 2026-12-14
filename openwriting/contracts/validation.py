"""Frozen Contract v1.0 structural & physical validator (all 9 invariants)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraph,
    EdgeType,
    NodeType,
)
from openwriting.contracts.motor_ir import (
    CONTACT_OPERATIONS,
    CONTRACT_VERSION,
    PEN_UP_OPERATIONS,
    STROKE_DRAW_OPERATIONS,
    MotorIR,
    Observation,
    Operation,
)
from openwriting.contracts.writer_posterior import WriterPosterior, _as_numpy

DEFAULT_PLOT_ANCHOR_TOL_TICKS = 0.05
_MAX_VALID_OPERATION = max(int(op) for op in Operation)
_MAX_VALID_OBSERVATION = max(int(obs) for obs in Observation)
_MAX_VALID_NODE_TYPE = max(int(nt) for nt in NodeType)
_MAX_VALID_EDGE_TYPE = max(int(et) for et in EdgeType)


@dataclass
class InvariantResult:
    """Result of evaluating one Frozen Contract v1.0 invariant."""

    name: str
    passed: bool
    message: str
    details: dict[str, Any] = field(default_factory=dict)
    violations: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "message": self.message,
            "details": self.details,
            "violations": self.violations,
        }


@dataclass
class ValidationReport:
    """Machine-readable report returned by validate()."""

    passed: bool
    invariants: list[InvariantResult]
    metrics: dict[str, Any] = field(default_factory=dict)
    contract_version: str = CONTRACT_VERSION

    def failed_invariants(self) -> list[InvariantResult]:
        return [inv for inv in self.invariants if not inv.passed]

    def get(self, name: str) -> InvariantResult | None:
        for inv in self.invariants:
            if inv.name == name:
                return inv
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "passed": bool(self.passed),
            "metrics": self.metrics,
            "invariants": [inv.to_dict() for inv in self.invariants],
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    def summary(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        n_ok = sum(1 for inv in self.invariants if inv.passed)
        failed = ", ".join(inv.name for inv in self.failed_invariants())
        suffix = f" (failed: {failed})" if failed else ""
        return f"ValidationReport[{status}]: {n_ok}/{len(self.invariants)} invariants passed{suffix}"


def _eval_cubic_bezier(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Evaluate cubic Bézier segments ctrl[K, 4, 2] at parameters t[T] -> [K, T, 2]."""
    u = 1.0 - t
    b0 = (u**3)[None, :, None]
    b1 = (3.0 * (u**2) * t)[None, :, None]
    b2 = (3.0 * u * (t**2))[None, :, None]
    b3 = (t**3)[None, :, None]
    return (
        b0 * ctrl[:, 0:1, :]
        + b1 * ctrl[:, 1:2, :]
        + b2 * ctrl[:, 2:3, :]
        + b3 * ctrl[:, 3:4, :]
    )


def _min_distance_point_to_beziers(point_xy: np.ndarray, beziers: np.ndarray) -> float:
    """Compute accurate Euclidean minimum distance from point_xy[2] to cubic Bézier segments[K,4,2]."""
    if beziers.shape[0] == 0:
        return float("inf")
    t_coarse = np.linspace(0.0, 1.0, 65, dtype=np.float64)
    pts = _eval_cubic_bezier(beziers.astype(np.float64), t_coarse)  # [K, 65, 2]
    diff = pts - point_xy.astype(np.float64)[None, None, :]
    dists_sq = np.sum(diff * diff, axis=-1)  # [K, 65]
    best_flat = int(np.argmin(dists_sq))
    k_idx, t_idx = divmod(best_flat, t_coarse.shape[0])

    # Local 2-stage refinement around best t for sub-1e-10 precision
    t_center = float(t_coarse[t_idx])
    step = 1.0 / 64.0
    seg = beziers[k_idx : k_idx + 1].astype(np.float64)
    best_dist_sq = float(dists_sq[k_idx, t_idx])
    for _ in range(4):
        lo = max(0.0, t_center - step)
        hi = min(1.0, t_center + step)
        t_local = np.linspace(lo, hi, 33, dtype=np.float64)
        p_local = _eval_cubic_bezier(seg, t_local)[0]
        d_local = np.sum((p_local - point_xy.astype(np.float64)[None, :]) ** 2, axis=-1)
        idx = int(np.argmin(d_local))
        if float(d_local[idx]) < best_dist_sq:
            best_dist_sq = float(d_local[idx])
            t_center = float(t_local[idx])
        step = (hi - lo) / 16.0
    return float(np.sqrt(max(best_dist_sq, 0.0)))


def _build_children_map(graph: DocumentGraph) -> dict[int, list[int]]:
    children: dict[int, list[int]] = {i: [] for i in range(graph.num_nodes)}
    for i in range(graph.num_nodes):
        p = int(graph.parent_id[i])
        if 0 <= p < graph.num_nodes:
            children[p].append(i)
    return children


def _subtree_nodes(root: int, children_map: dict[int, list[int]]) -> list[int]:
    out: list[int] = []
    stack = [root]
    visited: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        out.append(cur)
        stack.extend(children_map.get(cur, ()))
    return out


def _subtree_motor_box(
    root: int,
    children_map: dict[int, list[int]],
    contact_by_node: dict[int, list[int]],
    bezier_mm: np.ndarray,
) -> np.ndarray | None:
    seg_indices: list[int] = []
    for nid in _subtree_nodes(root, children_map):
        seg_indices.extend(contact_by_node.get(nid, ()))
    if not seg_indices:
        return None
    ctrl = bezier_mm[np.asarray(seg_indices, dtype=np.int32)]
    t_eval = np.linspace(0.0, 1.0, 17, dtype=np.float32)
    pts = _eval_cubic_bezier(ctrl, t_eval).reshape(-1, 2)
    if not np.all(np.isfinite(pts)):
        return None
    return np.array(
        [pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()],
        dtype=np.float32,
    )


def _infer_plot_tick_spacing(graph: DocumentGraph, plot_node_id: int) -> float:
    """Resolve tick spacing in mm for a PLOT node from payload or TICK children."""
    payload = graph.payload[plot_node_id] if 0 <= plot_node_id < graph.num_nodes else {}
    if "tick_spacing_mm" in payload and float(payload["tick_spacing_mm"]) > 0:
        return float(payload["tick_spacing_mm"])
    if "tick_spacing_x_mm" in payload and "tick_spacing_y_mm" in payload:
        return float(min(float(payload["tick_spacing_x_mm"]), float(payload["tick_spacing_y_mm"])))

    # Fallback: measure spacing between sibling TICK anchors under this plot
    children_map = _build_children_map(graph)
    ticks = [
        nid
        for nid in _subtree_nodes(plot_node_id, children_map)
        if int(graph.node_type[nid]) == int(NodeType.TICK)
    ]
    spacings: list[float] = []
    for axis_dim in (0, 1):
        coords = sorted({round(float(graph.anchor_mm[tid, axis_dim]), 4) for tid in ticks})
        diffs = [coords[i + 1] - coords[i] for i in range(len(coords) - 1) if coords[i + 1] - coords[i] > 1e-3]
        if diffs:
            spacings.append(float(np.median(diffs)))
    if spacings:
        return float(min(spacings))
    return 10.0


def _find_ancestor_of_type(
    graph: DocumentGraph, node_idx: int, target_type: NodeType
) -> int | None:
    cur = int(node_idx)
    seen: set[int] = set()
    while 0 <= cur < graph.num_nodes and cur not in seen:
        seen.add(cur)
        if int(graph.node_type[cur]) == int(target_type):
            return cur
        cur = int(graph.parent_id[cur])
    return None


def _check_invariant_1_mandatory_realization(
    graph: DocumentGraph,
    motor_ir: MotorIR | None,
    contact_by_node: dict[int, list[int]],
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "mandatory_semantic_node_realization"
    mandatory = graph.mandatory_node_indices()
    if motor_ir is None:
        return (
            InvariantResult(
                name=name,
                passed=True,
                message=f"Graph declares {len(mandatory)} mandatory semantic nodes (MotorIR not supplied).",
                details={"mandatory_count": int(len(mandatory)), "skipped_no_motor_ir": True},
            ),
            {"mandatory_count": int(len(mandatory)), "realization_rate": None},
        )

    violations: list[dict[str, Any]] = []
    # Check all MotorIR node_ids reference valid nodes in DocumentGraph
    if motor_ir.num_segments > 0:
        bad_refs = np.flatnonzero(
            (motor_ir.node_id < 0) | (motor_ir.node_id >= graph.num_nodes)
        )
        for seg_idx in bad_refs.tolist():
            violations.append(
                {
                    "type": "invalid_node_id",
                    "segment_index": int(seg_idx),
                    "node_id": int(motor_ir.node_id[seg_idx]),
                    "num_nodes": graph.num_nodes,
                }
            )

    realized = 0
    for nid in mandatory.tolist():
        if contact_by_node.get(nid):
            realized += 1
        else:
            violations.append(
                {
                    "type": "missing_mandatory_node",
                    "node_id": int(nid),
                    "node_type": NodeType(int(graph.node_type[nid])).name
                    if 0 <= int(graph.node_type[nid]) <= _MAX_VALID_NODE_TYPE
                    else int(graph.node_type[nid]),
                    "content": graph.content_of(nid),
                }
            )

    rate = 1.0 if len(mandatory) == 0 else realized / float(len(mandatory))
    passed = len(violations) == 0
    msg = (
        f"Realized {realized}/{len(mandatory)} mandatory semantic nodes."
        if passed
        else f"Mandatory realization failed: {len(violations)} violation(s) ({realized}/{len(mandatory)} realized)."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={"mandatory_count": int(len(mandatory)), "realized_count": realized},
            violations=violations,
        ),
        {"mandatory_count": int(len(mandatory)), "realization_rate": rate},
    )


def _check_invariant_2_valid_contact_geometry(
    graph: DocumentGraph | None,
    motor_ir: MotorIR | None,
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "valid_contact_geometry"
    violations: list[dict[str, Any]] = []
    nan_count = 0
    invalid_segment_count = 0

    if graph is not None:
        for arr_name, arr in (
            ("box_xyxy_mm", graph.box_xyxy_mm),
            ("anchor_mm", graph.anchor_mm),
            ("local_transform", graph.local_transform),
        ):
            bad = int(np.sum(~np.isfinite(arr)))
            if bad > 0:
                nan_count += bad
                violations.append({"type": "non_finite_graph_array", "field": arr_name, "count": bad})

        # Valid enum ranges and boxes
        for nid in range(graph.num_nodes):
            nt = int(graph.node_type[nid])
            if nt < 0 or nt > _MAX_VALID_NODE_TYPE:
                violations.append({"type": "invalid_node_type", "node_id": nid, "value": nt})
            pid = int(graph.parent_id[nid])
            if pid < -1 or pid >= graph.num_nodes or pid == nid:
                violations.append({"type": "invalid_parent_id", "node_id": nid, "parent_id": pid})
            x0, y0, x1, y1 = graph.box_xyxy_mm[nid]
            if np.all(np.isfinite([x0, y0, x1, y1])) and (x1 < x0 - 1e-6 or y1 < y0 - 1e-6):
                violations.append(
                    {
                        "type": "inverted_box",
                        "node_id": nid,
                        "box_xyxy_mm": [float(x0), float(y0), float(x1), float(y1)],
                    }
                )

        for eidx in range(graph.num_edges):
            src, dst = int(graph.edge_index[0, eidx]), int(graph.edge_index[1, eidx])
            et = int(graph.edge_type[eidx])
            if not (0 <= src < graph.num_nodes and 0 <= dst < graph.num_nodes):
                violations.append({"type": "invalid_edge_endpoint", "edge_index": eidx, "src": src, "dst": dst})
            if et < 0 or et > _MAX_VALID_EDGE_TYPE:
                violations.append({"type": "invalid_edge_type", "edge_index": eidx, "edge_type": et})

    if motor_ir is not None and motor_ir.num_segments > 0:
        for arr_name in (
            "bezier_mm",
            "duration_ms",
            "time_warp",
            "pressure",
            "tilt_xy",
            "nib_angle",
            "confidence",
        ):
            arr = getattr(motor_ir, arr_name)
            bad_mask = ~np.isfinite(arr)
            bad = int(np.sum(bad_mask))
            if bad > 0:
                nan_count += bad
                violations.append({"type": "non_finite_motor_array", "field": arr_name, "count": bad})

        invalid_seg_set: set[int] = set()
        for s in range(motor_ir.num_segments):
            op = int(motor_ir.operation[s])
            if op < 0 or op > _MAX_VALID_OPERATION:
                invalid_seg_set.add(s)
                violations.append({"type": "invalid_operation", "segment_index": s, "operation": op})
                continue

            if np.any(motor_ir.observation[s] > _MAX_VALID_OBSERVATION):
                invalid_seg_set.add(s)
                violations.append(
                    {
                        "type": "invalid_observation_enum",
                        "segment_index": s,
                        "observation": motor_ir.observation[s].tolist(),
                    }
                )

            conf = motor_ir.confidence[s]
            if np.all(np.isfinite(conf)) and (np.any(conf < -1e-6) or np.any(conf > 1.0 + 1e-6)):
                invalid_seg_set.add(s)
                violations.append(
                    {"type": "confidence_out_of_bounds", "segment_index": s, "confidence": conf.tolist()}
                )

            tw = motor_ir.time_warp[s]
            if np.all(np.isfinite(tw)):
                if np.any(np.diff(tw) < -1e-6) or float(tw[0]) < -1e-6 or float(tw[-1]) > 1.0 + 1e-6:
                    invalid_seg_set.add(s)
                    violations.append(
                        {"type": "non_monotonic_time_warp", "segment_index": s, "time_warp": tw.tolist()}
                    )

            ctrl = motor_ir.bezier_mm[s]
            if not np.all(np.isfinite(ctrl)):
                invalid_seg_set.add(s)
                continue

            if op in STROKE_DRAW_OPERATIONS:
                poly_len = float(np.sum(np.linalg.norm(np.diff(ctrl, axis=0), axis=-1)))
                if poly_len <= 1e-6:
                    invalid_seg_set.add(s)
                    violations.append(
                        {
                            "type": "degenerate_draw_segment",
                            "segment_index": s,
                            "operation": Operation(op).name,
                            "control_polygon_mm": poly_len,
                        }
                    )

        invalid_segment_count = len(invalid_seg_set)

    passed = len(violations) == 0
    msg = (
        "All graph boxes/edges and motor Bézier/channel geometry are valid and finite."
        if passed
        else f"Geometry validation failed with {len(violations)} violation(s)."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={"nan_count": nan_count, "invalid_segment_count": invalid_segment_count},
            violations=violations,
        ),
        {"nan_count": nan_count, "invalid_segment_count": invalid_segment_count},
    )


def _check_invariant_3_positive_duration(
    motor_ir: MotorIR | None,
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "positive_duration"
    if motor_ir is None:
        return (
            InvariantResult(
                name=name,
                passed=True,
                message="MotorIR not supplied; skipped duration check.",
                details={"skipped_no_motor_ir": True},
            ),
            {"negative_duration_count": 0},
        )
    bad = np.flatnonzero(~np.isfinite(motor_ir.duration_ms) | (motor_ir.duration_ms <= 0.0))
    violations = [
        {"segment_index": int(s), "duration_ms": float(motor_ir.duration_ms[s])}
        for s in bad.tolist()
    ]
    passed = len(violations) == 0
    msg = (
        f"All {motor_ir.num_segments} segments have strictly positive duration_ms."
        if passed
        else f"{len(violations)} segment(s) have non-positive or non-finite duration_ms."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={"non_positive_count": len(violations)},
            violations=violations,
        ),
        {"negative_duration_count": len(violations)},
    )


def _check_invariant_4_bounded_pressure(
    motor_ir: MotorIR | None,
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "bounded_pressure"
    if motor_ir is None:
        return (
            InvariantResult(
                name=name,
                passed=True,
                message="MotorIR not supplied; skipped pressure bounds check.",
                details={"skipped_no_motor_ir": True},
            ),
            {"out_of_bounds_pressure_count": 0},
        )
    p = motor_ir.pressure
    bad_mask = ~np.isfinite(p) | (p < 0.0) | (p > 1.0)
    bad_segs = np.flatnonzero(np.any(bad_mask, axis=1))
    violations = [
        {
            "segment_index": int(s),
            "min_pressure": float(np.nanmin(p[s])),
            "max_pressure": float(np.nanmax(p[s])),
        }
        for s in bad_segs.tolist()
    ]
    passed = len(violations) == 0
    msg = (
        f"All {motor_ir.num_segments} segments have pressure bounded in [0, 1]."
        if passed
        else f"{len(violations)} segment(s) have pressure outside [0, 1] or non-finite."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={"out_of_bounds_count": len(violations)},
            violations=violations,
        ),
        {"out_of_bounds_pressure_count": len(violations)},
    )


def _check_invariant_5_pen_up_zero_ink(
    motor_ir: MotorIR | None,
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "pen_up_zero_ink"
    if motor_ir is None:
        return (
            InvariantResult(
                name=name,
                passed=True,
                message="MotorIR not supplied; skipped pen-up zero-ink check.",
                details={"skipped_no_motor_ir": True},
            ),
            {"pen_up_nonzero_pressure_count": 0},
        )
    pen_up_indices = np.flatnonzero(motor_ir.is_pen_up_mask())
    violations: list[dict[str, Any]] = []
    for s in pen_up_indices.tolist():
        max_p = float(np.max(np.abs(motor_ir.pressure[s])))
        if not np.isfinite(max_p) or max_p > 1e-6:
            violations.append(
                {
                    "segment_index": int(s),
                    "operation": Operation(int(motor_ir.operation[s])).name,
                    "max_pressure": max_p,
                }
            )
    passed = len(violations) == 0
    msg = (
        f"All {len(pen_up_indices)} pen-up segment(s) have zero pressure/ink."
        if passed
        else f"{len(violations)} pen-up segment(s) carry non-zero pressure."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={"pen_up_segments": int(len(pen_up_indices)), "violation_count": len(violations)},
            violations=violations,
        ),
        {"pen_up_nonzero_pressure_count": len(violations)},
    )


def _check_invariant_6_plot_anchor_tolerance(
    graph: DocumentGraph,
    motor_ir: MotorIR | None,
    contact_by_node: dict[int, list[int]],
    tol_ticks: float,
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "plot_anchor_tolerance"
    violations: list[dict[str, Any]] = []
    max_err_ticks = 0.0
    checked_anchors = 0

    anchored_edges = graph.edges_of_type(EdgeType.ANCHORED_TO)
    anchors_by_src: dict[int, list[np.ndarray]] = {}
    for k in range(anchored_edges.shape[1]):
        src, dst = int(anchored_edges[0, k]), int(anchored_edges[1, k])
        if int(graph.node_type[src]) in {int(NodeType.CURVE), int(NodeType.MARKER)}:
            anchors_by_src.setdefault(src, []).append(graph.anchor_mm[dst].astype(np.float64))

    plot_curve_or_marker_nodes = [
        i
        for i in range(graph.num_nodes)
        if int(graph.node_type[i]) in {int(NodeType.CURVE), int(NodeType.MARKER)}
    ]

    for nid in plot_curve_or_marker_nodes:
        nt = int(graph.node_type[nid])
        payload = graph.payload[nid]
        plot_parent = _find_ancestor_of_type(graph, nid, NodeType.PLOT)
        if "tick_spacing_mm" in payload and float(payload["tick_spacing_mm"]) > 0:
            tick_mm = float(payload["tick_spacing_mm"])
        elif plot_parent is not None:
            tick_mm = _infer_plot_tick_spacing(graph, plot_parent)
        else:
            tick_mm = 10.0

        target_anchors: list[np.ndarray] = []
        if "anchors_mm" in payload and payload["anchors_mm"]:
            for pt in payload["anchors_mm"]:
                target_anchors.append(np.asarray(pt, dtype=np.float64))
        elif nid in anchors_by_src:
            target_anchors.extend(anchors_by_src[nid])
        elif nt == int(NodeType.MARKER):
            target_anchors.append(graph.anchor_mm[nid].astype(np.float64))

        if not target_anchors:
            continue

        if motor_ir is None:
            # Graph-level check for pre-computed projected curve points if present
            if nt == int(NodeType.CURVE) and "points_mm" in payload and payload["points_mm"]:
                pts = np.asarray(payload["points_mm"], dtype=np.float64)
                for a_idx, anc in enumerate(target_anchors):
                    checked_anchors += 1
                    dist_mm = float(np.min(np.linalg.norm(pts - anc[None, :], axis=-1)))
                    err_ticks = dist_mm / tick_mm
                    max_err_ticks = max(max_err_ticks, err_ticks)
                    if err_ticks > tol_ticks:
                        violations.append(
                            {
                                "node_id": nid,
                                "anchor_index": a_idx,
                                "error_mm": dist_mm,
                                "error_ticks": err_ticks,
                                "tolerance_ticks": tol_ticks,
                            }
                        )
            continue

        seg_ids = contact_by_node.get(nid, [])
        if not seg_ids:
            # Missing realization is already flagged by invariant 1, but also flag anchor miss.
            for a_idx in range(len(target_anchors)):
                checked_anchors += 1
                max_err_ticks = float("inf")
                violations.append(
                    {
                        "node_id": nid,
                        "anchor_index": a_idx,
                        "reason": "no_contact_segments",
                        "tolerance_ticks": tol_ticks,
                    }
                )
            continue

        beziers = motor_ir.bezier_mm[np.asarray(seg_ids, dtype=np.int32)]
        # Also compute stroke centroid for MARKER nodes (e.g., hollow circle centered at anchor)
        t_eval = np.linspace(0.0, 1.0, 17, dtype=np.float64)
        sample_pts = _eval_cubic_bezier(beziers.astype(np.float64), t_eval).reshape(-1, 2)
        centroid = np.mean(sample_pts, axis=0) if sample_pts.size > 0 else None

        for a_idx, anc in enumerate(target_anchors):
            checked_anchors += 1
            dist_mm = _min_distance_point_to_beziers(anc, beziers)
            if nt == int(NodeType.MARKER) and centroid is not None and np.all(np.isfinite(centroid)):
                dist_mm = min(dist_mm, float(np.linalg.norm(centroid - anc)))
            err_ticks = dist_mm / tick_mm
            max_err_ticks = max(max_err_ticks, err_ticks)
            if not np.isfinite(err_ticks) or err_ticks > tol_ticks:
                violations.append(
                    {
                        "node_id": nid,
                        "node_type": NodeType(nt).name,
                        "anchor_index": a_idx,
                        "anchor_mm": anc.tolist(),
                        "error_mm": dist_mm,
                        "error_ticks": err_ticks,
                        "tick_spacing_mm": tick_mm,
                        "tolerance_ticks": tol_ticks,
                    }
                )

    passed = len(violations) == 0
    msg = (
        f"All {checked_anchors} plot anchor(s) within {tol_ticks} tick (max={max_err_ticks:.6g} tick)."
        if passed
        else f"Plot anchor tolerance violated on {len(violations)} anchor(s) (max={max_err_ticks:.6g} > {tol_ticks} tick)."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={
                "checked_anchors": checked_anchors,
                "max_error_ticks": max_err_ticks,
                "tolerance_ticks": tol_ticks,
            },
            violations=violations,
        ),
        {"max_plot_anchor_error_ticks": max_err_ticks},
    )


def _check_invariant_7_math_relations_intact(
    graph: DocumentGraph,
    motor_ir: MotorIR | None,
    children_map: dict[int, list[int]],
    contact_by_node: dict[int, list[int]],
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "math_relations_intact"
    violations: list[dict[str, Any]] = []
    checked_relations = 0

    def node_box(nid: int) -> np.ndarray:
        if motor_ir is not None:
            mbox = _subtree_motor_box(nid, children_map, contact_by_node, motor_ir.bezier_mm)
            if mbox is not None:
                return mbox
        return graph.box_xyxy_mm[nid]

    def center_xy(box: np.ndarray) -> tuple[float, float]:
        return (0.5 * float(box[0] + box[2]), 0.5 * float(box[1] + box[3]))

    # 1. Check FRACTION numerator/denominator/rule spatial ordering
    num_edges = graph.edges_of_type(EdgeType.NUMERATOR_OF)
    den_edges = graph.edges_of_type(EdgeType.DENOMINATOR_OF)
    nums_by_frac: dict[int, list[int]] = {}
    dens_by_frac: dict[int, list[int]] = {}
    for k in range(num_edges.shape[1]):
        nums_by_frac.setdefault(int(num_edges[1, k]), []).append(int(num_edges[0, k]))
    for k in range(den_edges.shape[1]):
        dens_by_frac.setdefault(int(den_edges[1, k]), []).append(int(den_edges[0, k]))

    for frac_id in graph.nodes_of_type(NodeType.FRACTION).tolist():
        nums = nums_by_frac.get(frac_id, [])
        dens = dens_by_frac.get(frac_id, [])
        if not nums or not dens:
            violations.append(
                {
                    "type": "incomplete_fraction",
                    "fraction_node_id": frac_id,
                    "numerators": nums,
                    "denominators": dens,
                }
            )
            continue
        rules = [
            cid
            for cid in children_map.get(frac_id, [])
            if int(graph.node_type[cid]) == int(NodeType.RULE)
        ]
        for n_id in nums:
            for d_id in dens:
                checked_relations += 1
                _, ny = center_xy(node_box(n_id))
                _, dy = center_xy(node_box(d_id))
                if not (ny < dy):
                    violations.append(
                        {
                            "type": "fraction_vertical_order",
                            "fraction_node_id": frac_id,
                            "numerator_id": n_id,
                            "denominator_id": d_id,
                            "numerator_cy": ny,
                            "denominator_cy": dy,
                        }
                    )
                for r_id in rules:
                    _, ry = center_xy(node_box(r_id))
                    if not (ny < ry < dy):
                        violations.append(
                            {
                                "type": "fraction_rule_order",
                                "fraction_node_id": frac_id,
                                "numerator_cy": ny,
                                "rule_cy": ry,
                                "denominator_cy": dy,
                            }
                        )

    # 2. Check ABOVE / BELOW typed edges
    for et, expect_above in ((EdgeType.ABOVE, True), (EdgeType.BELOW, False)):
        edges = graph.edges_of_type(et)
        for k in range(edges.shape[1]):
            a, b = int(edges[0, k]), int(edges[1, k])
            checked_relations += 1
            _, ay = center_xy(node_box(a))
            _, by = center_xy(node_box(b))
            ok = (ay < by) if expect_above else (ay > by)
            if not ok:
                violations.append(
                    {
                        "type": f"invalid_{et.name.lower()}_relation",
                        "src": a,
                        "dst": b,
                        "src_cy": ay,
                        "dst_cy": by,
                    }
                )

    # 3. Check SCRIPT_OF (SUPERSCRIPT above base, SUBSCRIPT below base)
    script_edges = graph.edges_of_type(EdgeType.SCRIPT_OF)
    for k in range(script_edges.shape[1]):
        script_id, base_id = int(script_edges[0, k]), int(script_edges[1, k])
        s_type = int(graph.node_type[script_id])
        checked_relations += 1
        s_box = node_box(script_id)
        b_box = node_box(base_id)
        sx, sy = center_xy(s_box)
        _, by = center_xy(b_box)
        if s_type == int(NodeType.SUPERSCRIPT):
            if not (sy < by and sx >= float(b_box[0])):
                violations.append(
                    {
                        "type": "invalid_superscript_position",
                        "script_id": script_id,
                        "base_id": base_id,
                        "script_center": [sx, sy],
                        "base_cy": by,
                    }
                )
        elif s_type == int(NodeType.SUBSCRIPT):
            if not (sy > by and sx >= float(b_box[0])):
                violations.append(
                    {
                        "type": "invalid_subscript_position",
                        "script_id": script_id,
                        "base_id": base_id,
                        "script_center": [sx, sy],
                        "base_cy": by,
                    }
                )

    passed = len(violations) == 0
    msg = (
        f"All {checked_relations} math spatial relation(s) intact."
        if passed
        else f"Math relation check failed with {len(violations)} violation(s)."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={"checked_relations": checked_relations},
            violations=violations,
        ),
        {"math_relations_checked": checked_relations},
    )


def _check_invariant_8_template_content_preserved(
    graph: DocumentGraph,
    motor_ir: MotorIR | None,
    children_map: dict[int, list[int]],
    contact_by_node: dict[int, list[int]],
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "template_content_preserved"
    violations: list[dict[str, Any]] = []
    missing_numeric = 0
    total_table_cells_checked = 0
    assigned_table_cells = 0

    for nid in range(graph.num_nodes):
        flags = int(graph.constraints[nid])
        payload = graph.payload[nid]
        content = graph.content_of(nid)

        # Printed / template-locked content preservation
        if flags & int(ConstraintFlag.TEMPLATE_LOCKED):
            expected = payload.get("expected_content")
            if expected is not None and content != str(expected):
                violations.append(
                    {
                        "type": "template_content_mutated",
                        "node_id": nid,
                        "expected": str(expected),
                        "actual": content,
                    }
                )
            if motor_ir is not None and not (flags & int(ConstraintFlag.HANDWRITTEN)):
                seg_ids = contact_by_node.get(nid, [])
                # Allow CROSS_OUT only if explicitly covered by invariant 9; disallow arbitrary drawing on locked template nodes
                non_cross = [
                    s for s in seg_ids if int(motor_ir.operation[s]) != int(Operation.CROSS_OUT)
                ]
                if non_cross:
                    violations.append(
                        {
                            "type": "template_locked_node_overwritten",
                            "node_id": nid,
                            "segment_count": len(non_cross),
                        }
                    )

        # Source numeric value preservation
        if flags & int(ConstraintFlag.PRESERVE_NUMERIC):
            expected_num = payload.get("expected_numeric", payload.get("expected_content"))
            if not content.strip():
                missing_numeric += 1
                violations.append({"type": "empty_numeric_node", "node_id": nid})
            elif expected_num is not None and content != str(expected_num):
                missing_numeric += 1
                violations.append(
                    {
                        "type": "substituted_numeric_value",
                        "node_id": nid,
                        "expected": str(expected_num),
                        "actual": content,
                    }
                )
            if motor_ir is not None and not (flags & int(ConstraintFlag.TEMPLATE_LOCKED)):
                mbox = _subtree_motor_box(nid, children_map, contact_by_node, motor_ir.bezier_mm)
                if mbox is None:
                    missing_numeric += 1
                    violations.append({"type": "unrealized_numeric_node", "node_id": nid, "content": content})

        # Table cell box containment check when MotorIR is present
        if (
            motor_ir is not None
            and int(graph.node_type[nid]) == int(NodeType.CELL)
            and not (flags & int(ConstraintFlag.TEMPLATE_LOCKED))
        ):
            mbox = _subtree_motor_box(nid, children_map, contact_by_node, motor_ir.bezier_mm)
            has_handwritten_child = any(
                not (int(graph.constraints[cid]) & int(ConstraintFlag.TEMPLATE_LOCKED))
                and (int(graph.constraints[cid]) & int(ConstraintFlag.MANDATORY))
                for cid in _subtree_nodes(nid, children_map)
            )
            if mbox is not None or has_handwritten_child:
                total_table_cells_checked += 1
                if mbox is None:
                    violations.append({"type": "empty_handwritten_table_cell", "cell_node_id": nid})
                else:
                    cx = 0.5 * float(mbox[0] + mbox[2])
                    cy = 0.5 * float(mbox[1] + mbox[3])
                    x0, y0, x1, y1 = [float(v) for v in graph.box_xyxy_mm[nid]]
                    margin = 0.5
                    if (x0 - margin) <= cx <= (x1 + margin) and (y0 - margin) <= cy <= (y1 + margin):
                        assigned_table_cells += 1
                    else:
                        violations.append(
                            {
                                "type": "table_cell_misassigned",
                                "cell_node_id": nid,
                                "motor_centroid_mm": [cx, cy],
                                "cell_box_xyxy_mm": [x0, y0, x1, y1],
                            }
                        )

    cell_rate = (
        1.0
        if total_table_cells_checked == 0
        else assigned_table_cells / float(total_table_cells_checked)
    )
    passed = len(violations) == 0
    msg = (
        "Template content, source numeric values, and table cell assignments preserved."
        if passed
        else f"Template/content preservation failed with {len(violations)} violation(s)."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={
                "missing_or_substituted_numeric": missing_numeric,
                "table_cells_checked": total_table_cells_checked,
                "table_cell_assignment_rate": cell_rate,
            },
            violations=violations,
        ),
        {
            "missing_numeric_count": missing_numeric,
            "table_cell_assignment_rate": cell_rate,
        },
    )


def _check_invariant_9_explicit_correction_annotations(
    graph: DocumentGraph,
    motor_ir: MotorIR | None,
) -> tuple[InvariantResult, dict[str, Any]]:
    name = "explicit_correction_annotations"
    violations: list[dict[str, Any]] = []

    correction_nodes = set(graph.nodes_of_type(NodeType.CORRECTION).tolist())
    targeted_by_correction: set[int] = set()

    anchored_edges = graph.edges_of_type(EdgeType.ANCHORED_TO)
    anchored_targets_by_src: dict[int, list[int]] = {}
    for k in range(anchored_edges.shape[1]):
        src, dst = int(anchored_edges[0, k]), int(anchored_edges[1, k])
        anchored_targets_by_src.setdefault(src, []).append(dst)

    for cid in sorted(correction_nodes):
        payload = graph.payload[cid]
        ctype = payload.get("correction_type")
        target_id = payload.get("target_node_id")
        edge_targets = anchored_targets_by_src.get(cid, [])

        if not ctype or not isinstance(ctype, str):
            violations.append(
                {
                    "type": "missing_correction_type",
                    "node_id": cid,
                    "payload": payload,
                }
            )
        has_valid_target = False
        if target_id is not None and isinstance(target_id, int) and 0 <= target_id < graph.num_nodes:
            targeted_by_correction.add(target_id)
            has_valid_target = True
        for tid in edge_targets:
            if 0 <= tid < graph.num_nodes:
                targeted_by_correction.add(tid)
                has_valid_target = True
        if not has_valid_target:
            violations.append(
                {
                    "type": "correction_without_valid_target",
                    "node_id": cid,
                    "target_node_id": target_id,
                }
            )

    cross_out_segments = 0
    if motor_ir is not None and motor_ir.num_segments > 0:
        cross_indices = np.flatnonzero(motor_ir.operation == int(Operation.CROSS_OUT))
        cross_out_segments = int(len(cross_indices))
        for s in cross_indices.tolist():
            nid = int(motor_ir.node_id[s])
            if nid not in correction_nodes and nid not in targeted_by_correction:
                violations.append(
                    {
                        "type": "unannotated_cross_out_segment",
                        "segment_index": int(s),
                        "node_id": nid,
                    }
                )

    passed = len(violations) == 0
    msg = (
        f"All {len(correction_nodes)} correction node(s) and {cross_out_segments} cross-out segment(s) are explicitly annotated."
        if passed
        else f"Correction annotation check failed with {len(violations)} violation(s)."
    )
    return (
        InvariantResult(
            name=name,
            passed=passed,
            message=msg,
            details={
                "correction_node_count": len(correction_nodes),
                "cross_out_segment_count": cross_out_segments,
            },
            violations=violations,
        ),
        {
            "correction_node_count": len(correction_nodes),
            "cross_out_segment_count": cross_out_segments,
        },
    )


def validate(
    graph: DocumentGraph,
    motor_ir: MotorIR | None = None,
    *,
    plot_anchor_tol_ticks: float = DEFAULT_PLOT_ANCHOR_TOL_TICKS,
) -> ValidationReport:
    """Validate all 9 Frozen Contract v1.0 invariants and return a ValidationReport."""
    children_map = _build_children_map(graph)
    contact_by_node: dict[int, list[int]] = {}
    if motor_ir is not None and motor_ir.num_segments > 0:
        contact_mask = motor_ir.is_contact_mask()
        for seg_idx in np.flatnonzero(contact_mask).tolist():
            nid = int(motor_ir.node_id[seg_idx])
            contact_by_node.setdefault(nid, []).append(int(seg_idx))

    results: list[InvariantResult] = []
    metrics: dict[str, Any] = {}

    checks = [
        _check_invariant_1_mandatory_realization(graph, motor_ir, contact_by_node),
        _check_invariant_2_valid_contact_geometry(graph, motor_ir),
        _check_invariant_3_positive_duration(motor_ir),
        _check_invariant_4_bounded_pressure(motor_ir),
        _check_invariant_5_pen_up_zero_ink(motor_ir),
        _check_invariant_6_plot_anchor_tolerance(graph, motor_ir, contact_by_node, plot_anchor_tol_ticks),
        _check_invariant_7_math_relations_intact(graph, motor_ir, children_map, contact_by_node),
        _check_invariant_8_template_content_preserved(graph, motor_ir, children_map, contact_by_node),
        _check_invariant_9_explicit_correction_annotations(graph, motor_ir),
    ]
    for inv_res, m in checks:
        results.append(inv_res)
        metrics.update(m)

    all_passed = all(r.passed for r in results)
    return ValidationReport(passed=all_passed, invariants=results, metrics=metrics)


def validate_document_graph(
    graph: DocumentGraph,
    *,
    plot_anchor_tol_ticks: float = DEFAULT_PLOT_ANCHOR_TOL_TICKS,
) -> ValidationReport:
    """Validate a DocumentGraph prior to motor realization."""
    return validate(graph, motor_ir=None, plot_anchor_tol_ticks=plot_anchor_tol_ticks)


def validate_motor_ir(motor_ir: MotorIR) -> ValidationReport:
    """Validate standalone MotorIR physical invariants (geometry, duration, pressure, pen-up)."""
    results: list[InvariantResult] = []
    metrics: dict[str, Any] = {}
    for inv_res, m in (
        _check_invariant_2_valid_contact_geometry(None, motor_ir),
        _check_invariant_3_positive_duration(motor_ir),
        _check_invariant_4_bounded_pressure(motor_ir),
        _check_invariant_5_pen_up_zero_ink(motor_ir),
    ):
        results.append(inv_res)
        metrics.update(m)
    return ValidationReport(
        passed=all(r.passed for r in results),
        invariants=results,
        metrics=metrics,
    )


def validate_writer_posterior(writer: WriterPosterior) -> ValidationReport:
    """Check numerical sanity & non-negativity of a WriterPosterior."""
    violations: list[dict[str, Any]] = []
    for attr in (
        "global_mean",
        "global_logvar",
        "gesture_mean",
        "gesture_logvar",
        "gesture_evidence",
        "rhythm",
        "constraint_style",
        "quality",
    ):
        arr = _as_numpy(getattr(writer, attr), np.dtype(np.float32))
        if not np.all(np.isfinite(arr)):
            violations.append({"type": "non_finite", "field": attr})
    ev = _as_numpy(writer.gesture_evidence, np.dtype(np.float32))
    if np.any(ev < -1e-6):
        violations.append({"type": "negative_gesture_evidence", "min": float(ev.min())})
    passed = len(violations) == 0
    return ValidationReport(
        passed=passed,
        invariants=[
            InvariantResult(
                name="writer_posterior_numerical_validity",
                passed=passed,
                message="WriterPosterior is finite with non-negative gesture_evidence."
                if passed
                else f"WriterPosterior has {len(violations)} numerical issue(s).",
                violations=violations,
            )
        ],
        metrics={"batch_size": writer.batch_size},
    )
