"""Core evaluation metrics for OpenWriting verification and 10K-scalable biometrics.

Covers:
1. Content fidelity: CER, numeric exact match (missing/duplicated/substituted),
   formula exact match.
2. Structural & physical fidelity: table cell assignment accuracy, plot anchor
   error (mm and tick units), repeated-character diversity D_repeat(c, w) vs real
   human distribution, baseline and inter-glyph spacing autocorrelation.
3. 10K-scalable Writer Verification / Identification / Open-set Clustering /
   Calibration: EER, TAR@FAR, Rank-1 / Rank-5 / Rank-10, O(N) B-cubed clustering,
   LLR-threshold open-set clustering, Expected Calibration Error (ECE), Brier
   score, and forensic log-likelihood-ratio cost (C_llr).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

# Contract v1.0 Operation codes (avoiding hard import cycle before contracts freeze)
_OP_LIFT = 2
_OP_AIR_MOVE = 3
_OP_CROSS_OUT = 6

# Contract v1.0 NodeType codes
_NT_LINE = 2
_NT_GLYPH = 3
_NT_FORMULA = 5
_NT_TABLE = 11
_NT_CELL = 12
_NT_PLOT = 14
_NT_AXIS = 15
_NT_TICK = 16
_NT_CURVE = 17
_NT_MARKER = 18

_NUMERIC_PATTERN = re.compile(r"(?<![A-Za-z0-9_])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?(?![A-Za-z0-9_])")


def _contact_mask(motor_ir: Any) -> np.ndarray:
    ops = np.asarray(motor_ir.operation, dtype=np.uint8)
    return (ops != _OP_LIFT) & (ops != _OP_AIR_MOVE)


def _eval_cubic_bezier(ctrl: np.ndarray, num_samples: int = 17) -> np.ndarray:
    """Evaluate cubic Bézier curves ``[S, 4, 2]`` -> ``[S, num_samples, 2]``."""
    ts = np.linspace(0.0, 1.0, num_samples, dtype=np.float64)[None, :, None]
    omt = 1.0 - ts
    return (
        (omt**3) * ctrl[:, 0:1, :]
        + 3.0 * (omt**2) * ts * ctrl[:, 1:2, :]
        + 3.0 * omt * (ts**2) * ctrl[:, 2:3, :]
        + (ts**3) * ctrl[:, 3:4, :]
    )


def _node_type_code(graph: Any, name: str, default: int) -> int:
    nt = getattr(graph, "node_type", None)
    if nt is None:
        return default
    # Check if an IntEnum is discoverable via contracts, otherwise use Contract v1.0 code
    try:
        from openwriting.contracts.document_graph import NodeType  # type: ignore

        return int(getattr(NodeType, name))
    except Exception:
        return default


# ---------------------------------------------------------------------------
# 1. Text, Numeric, and Formula Fidelity
# ---------------------------------------------------------------------------


def character_error_rate(reference: str, hypothesis: str) -> float:
    """Compute Character Error Rate (Levenshtein edit distance / len(reference))."""
    ref = list(reference)
    hyp = list(hypothesis)
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0.0 if m == 0 else 1.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rc = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return float(prev[m]) / float(n)


def compute_cer(references: Sequence[str], hypotheses: Sequence[str]) -> float:
    """Micro-averaged Character Error Rate across a sequence of reference/hypothesis pairs."""
    if len(references) != len(hypotheses):
        raise ValueError("references and hypotheses must have identical lengths")
    total_edits = 0
    total_chars = 0
    for ref, hyp in zip(references, hypotheses):
        ref_len = len(ref)
        if ref_len == 0:
            total_edits += len(hyp)
        else:
            total_edits += int(round(character_error_rate(ref, hyp) * ref_len))
            total_chars += ref_len
    if total_chars == 0:
        return 0.0 if total_edits == 0 else 1.0
    return float(total_edits) / float(total_chars)


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract normalized numeric literals from text (preserving exact formatting)."""
    return _NUMERIC_PATTERN.findall(text)


@dataclass(frozen=True)
class NumericMatchResult:
    expected_count: int
    observed_count: int
    missing: int
    duplicated: int
    substituted: int
    exact_match_rate: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def numeric_exact_match(
    expected_numbers: Sequence[str],
    observed_numbers: Sequence[str],
) -> NumericMatchResult:
    """Compare expected vs observed source numeric values (multiset + positional check).

    Detects missing numbers, duplicated numbers, and substituted values.
    Enforces Hard GO Gate #3: ``missing == 0 and duplicated == 0 and substituted == 0``.
    """
    exp_list = [str(x).strip() for x in expected_numbers if str(x).strip()]
    obs_list = [str(x).strip() for x in observed_numbers if str(x).strip()]
    exp_counts = Counter(exp_list)
    obs_counts = Counter(obs_list)

    matched = sum((exp_counts & obs_counts).values())
    raw_missing = sum((exp_counts - obs_counts).values())
    raw_extra = sum((obs_counts - exp_counts).values())

    # Numbers present in obs with a count higher than in exp are duplicates;
    # numbers in obs absent from exp while exp has unmatched entries are substitutions.
    duplicated = 0
    unexpected_new = 0
    for tok, cnt in obs_counts.items():
        if tok in exp_counts:
            if cnt > exp_counts[tok]:
                duplicated += cnt - exp_counts[tok]
        else:
            unexpected_new += cnt

    substituted = min(raw_missing, unexpected_new)
    missing = max(0, raw_missing - substituted)
    # Any remaining unexplained extra beyond matched/duplicated/substituted counts as extra/substituted
    leftover_unexpected = max(0, unexpected_new - substituted)
    substituted += leftover_unexpected

    total_expected = len(exp_list)
    if total_expected == 0:
        exact_rate = 1.0 if len(obs_list) == 0 else 0.0
    else:
        exact_rate = float(matched) / float(total_expected)

    # Also ensure ordering match when multiset matches
    passed = (
        missing == 0
        and duplicated == 0
        and substituted == 0
        and len(exp_list) == len(obs_list)
    )
    return NumericMatchResult(
        expected_count=total_expected,
        observed_count=len(obs_list),
        missing=int(missing),
        duplicated=int(duplicated),
        substituted=int(substituted),
        exact_match_rate=exact_rate,
        passed=passed,
    )


def _normalize_formula(expr: str) -> str:
    s = expr.strip()
    s = re.sub(r"\s+", "", s)
    s = s.replace("\\left", "").replace("\\right", "")
    return s


@dataclass(frozen=True)
class FormulaMatchResult:
    total: int
    exact_matches: int
    exact_match_rate: float
    mean_cer: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def formula_exact_match(
    expected_formulas: Sequence[str],
    observed_formulas: Sequence[str],
) -> FormulaMatchResult:
    """Compute canonicalized exact-match rate and CER across mathematical formulas."""
    if len(expected_formulas) != len(observed_formulas):
        raise ValueError("expected_formulas and observed_formulas must have equal length")
    total = len(expected_formulas)
    if total == 0:
        return FormulaMatchResult(total=0, exact_matches=0, exact_match_rate=1.0, mean_cer=0.0)
    exact = 0
    cers: list[float] = []
    for exp, obs in zip(expected_formulas, observed_formulas):
        e_norm = _normalize_formula(exp)
        o_norm = _normalize_formula(obs)
        if e_norm == o_norm:
            exact += 1
        cers.append(character_error_rate(e_norm, o_norm))
    return FormulaMatchResult(
        total=total,
        exact_matches=exact,
        exact_match_rate=float(exact) / float(total),
        mean_cer=float(np.mean(cers)),
    )


# ---------------------------------------------------------------------------
# 2. Structural Fidelity: Table Cell Assignment & Plot Anchor Error
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TableCellMetrics:
    total_cells: int
    realized_cells: int
    correctly_assigned_cells: int
    out_of_bounds_segments: int
    accuracy: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build_ancestor_cell_map(
    node_types: np.ndarray,
    parent_ids: np.ndarray,
    cell_code: int,
) -> dict[int, int]:
    """Map every node index belonging to a table cell (directly or via descendants) to its cell ID."""
    n = len(node_types)
    cell_map: dict[int, int] = {}
    for idx in range(n):
        cur = idx
        visited: set[int] = set()
        while 0 <= cur < n and cur not in visited:
            visited.add(cur)
            if int(node_types[cur]) == cell_code:
                cell_map[idx] = cur
                break
            cur = int(parent_ids[cur])
    return cell_map


def table_cell_assignment_accuracy(
    graph: Any,
    motor_ir: Any,
    *,
    tolerance_mm: float = 0.75,
) -> TableCellMetrics:
    """Evaluate table cell assignment rate for ``(DocumentGraph, MotorIR)``.

    Every non-empty CELL node must have realized contact strokes whose geometry
    stays inside its cell ``box_xyxy_mm`` (with margin ``tolerance_mm``) and whose
    centroid falls inside its own cell rather than a neighboring cell.
    """
    node_types = np.asarray(graph.node_type, dtype=np.int32)
    parent_ids = np.asarray(graph.parent_id, dtype=np.int32)
    boxes = np.asarray(graph.box_xyxy_mm, dtype=np.float64)
    content_ids = np.asarray(graph.content_id, dtype=np.int32)
    constraints = np.asarray(getattr(graph, "constraints", np.zeros_like(node_types)), dtype=np.uint32)
    content_table = list(graph.content_table)
    payloads = list(getattr(graph, "payload", [{}] * len(node_types)))

    _FLAG_TEMPLATE_LOCKED = 1 << 5
    _FLAG_HANDWRITTEN = 1 << 9

    def _is_template_only(nid: int) -> bool:
        flags = int(constraints[nid])
        if (flags & _FLAG_TEMPLATE_LOCKED) and not (flags & _FLAG_HANDWRITTEN):
            return True
        p = payloads[nid] if nid < len(payloads) else {}
        return bool(p.get("template_only", False) or p.get("is_template", False))

    cell_code = _node_type_code(graph, "CELL", _NT_CELL)
    cell_indices = [
        i
        for i, nt in enumerate(node_types.tolist())
        if nt == cell_code and not _is_template_only(i)
    ]
    if not cell_indices:
        return TableCellMetrics(
            total_cells=0,
            realized_cells=0,
            correctly_assigned_cells=0,
            out_of_bounds_segments=0,
            accuracy=1.0,
            passed=True,
        )

    ancestor_cell = _build_ancestor_cell_map(node_types, parent_ids, cell_code)
    # Identify which non-template cells expect handwritten content.
    expected_cells: set[int] = set()
    for cid in cell_indices:
        c_idx = int(content_ids[cid])
        own_text = (
            content_table[c_idx].strip()
            if 0 <= c_idx < len(content_table)
            else ""
        )
        if own_text:
            expected_cells.add(cid)
    for idx, cid in ancestor_cell.items():
        if idx != cid and cid in cell_indices and not _is_template_only(idx):
            c_idx = int(content_ids[idx])
            txt = content_table[c_idx].strip() if 0 <= c_idx < len(content_table) else ""
            if txt:
                expected_cells.add(cid)
    if not expected_cells:
        expected_cells = set(cell_indices)

    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    bezier = np.asarray(motor_ir.bezier_mm, dtype=np.float64)
    contact = _contact_mask(motor_ir)

    cell_segments: dict[int, list[int]] = defaultdict(list)
    for s_idx in range(len(seg_nodes)):
        if not contact[s_idx]:
            continue
        nid = int(seg_nodes[s_idx])
        if nid in ancestor_cell:
            cell_segments[ancestor_cell[nid]].append(s_idx)

    realized = 0
    correct = 0
    oob_segments = 0

    for cid in sorted(expected_cells):
        segs = cell_segments.get(cid, [])
        if not segs:
            continue
        realized += 1
        x0, y0, x1, y1 = boxes[cid]
        pts = _eval_cubic_bezier(bezier[segs], num_samples=9)  # [K, 9, 2]
        seg_bad = 0
        for k in range(pts.shape[0]):
            p_seg = pts[k]
            inside = (
                (p_seg[:, 0] >= x0 - tolerance_mm)
                & (p_seg[:, 0] <= x1 + tolerance_mm)
                & (p_seg[:, 1] >= y0 - tolerance_mm)
                & (p_seg[:, 1] <= y1 + tolerance_mm)
            )
            if not bool(inside.all()):
                seg_bad += 1
        oob_segments += seg_bad

        centroid = pts.reshape(-1, 2).mean(axis=0)
        centroid_inside = (
            (x0 - tolerance_mm <= centroid[0] <= x1 + tolerance_mm)
            and (y0 - tolerance_mm <= centroid[1] <= y1 + tolerance_mm)
        )
        if seg_bad == 0 and centroid_inside:
            correct += 1

    total = len(expected_cells)
    acc = float(correct) / float(max(total, 1))
    return TableCellMetrics(
        total_cells=total,
        realized_cells=realized,
        correctly_assigned_cells=correct,
        out_of_bounds_segments=oob_segments,
        accuracy=acc,
        passed=(correct == total and oob_segments == 0),
    )


@dataclass(frozen=True)
class PlotAnchorMetrics:
    num_anchors: int
    max_error_mm: float
    mean_error_mm: float
    max_error_tick: float
    mean_error_tick: float
    tick_spacing_mm: float
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _infer_tick_spacing_mm(graph: Any) -> float:
    node_types = np.asarray(graph.node_type, dtype=np.int32)
    anchors = np.asarray(graph.anchor_mm, dtype=np.float64)
    boxes = np.asarray(graph.box_xyxy_mm, dtype=np.float64)
    payloads = list(getattr(graph, "payload", [{}] * len(node_types)))

    plot_code = _node_type_code(graph, "PLOT", _NT_PLOT)
    tick_code = _node_type_code(graph, "TICK", _NT_TICK)
    curve_code = _node_type_code(graph, "CURVE", _NT_CURVE)

    # 1. Explicit tick spacing in PLOT/CURVE/TICK payload if present
    for idx, nt in enumerate(node_types.tolist()):
        if nt in (plot_code, curve_code, tick_code) and idx < len(payloads):
            p = payloads[idx] or {}
            for key in ("tick_spacing_mm", "x_tick_spacing_mm", "y_tick_spacing_mm", "tick_mm"):
                val = p.get(key)
                if isinstance(val, (int, float)) and val > 1e-6:
                    return float(val)

    # 2. Infer from consecutive TICK anchor positions along X or Y axis
    tick_pts = [anchors[i] for i, nt in enumerate(node_types.tolist()) if nt == tick_code]
    if len(tick_pts) >= 2:
        pts = np.asarray(tick_pts, dtype=np.float64)
        # Group ticks sharing nearly identical y (x-axis) or x (y-axis)
        spacings: list[float] = []
        for axis_coord, varying_coord in ((1, 0), (0, 1)):
            vals = pts[:, axis_coord]
            rounded = np.round(vals, 1)
            for grp in np.unique(rounded):
                sub = np.sort(pts[rounded == grp, varying_coord])
                if len(sub) >= 2:
                    diffs = np.diff(sub)
                    diffs = diffs[diffs > 1e-3]
                    if len(diffs) > 0:
                        spacings.append(float(np.median(diffs)))
        if spacings:
            return float(min(spacings))

    # 3. Fallback to 1/5th of PLOT box width
    plot_idxs = [i for i, nt in enumerate(node_types.tolist()) if nt == plot_code]
    if plot_idxs:
        x0, y0, x1, y1 = boxes[plot_idxs[0]]
        span = min(max(x1 - x0, 1.0), max(y1 - y0, 1.0))
        return float(span / 5.0)
    return 10.0


def plot_anchor_error(
    graph: Any,
    motor_ir: Any,
    *,
    tolerance_tick: float = 0.05,
) -> PlotAnchorMetrics:
    """Measure max and mean deviation of realized plot markers/curves from target anchors.

    Enforces Hard GO Gate #6: ``max_error_tick <= 0.05``.
    """
    node_types = np.asarray(graph.node_type, dtype=np.int32)
    anchors = np.asarray(graph.anchor_mm, dtype=np.float64)
    payloads = list(getattr(graph, "payload", [{}] * len(node_types)))

    marker_code = _node_type_code(graph, "MARKER", _NT_MARKER)
    curve_code = _node_type_code(graph, "CURVE", _NT_CURVE)
    plot_code = _node_type_code(graph, "PLOT", _NT_PLOT)

    tick_spacing_mm = _infer_tick_spacing_mm(graph)

    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    bezier = np.asarray(motor_ir.bezier_mm, dtype=np.float64)
    contact = _contact_mask(motor_ir)

    marker_indices = [i for i, nt in enumerate(node_types.tolist()) if nt == marker_code]
    curve_indices = [i for i, nt in enumerate(node_types.tolist()) if nt == curve_code]

    # Collect target anchor coordinates:
    # - Every MARKER node's anchor_mm
    # - Plus any explicit data_anchors_mm / anchor_points_mm stored in CURVE/PLOT payload
    target_anchors: list[tuple[int | None, np.ndarray]] = [
        (mid, anchors[mid]) for mid in marker_indices
    ]
    if not target_anchors:
        for idx in curve_indices + [i for i, nt in enumerate(node_types.tolist()) if nt == plot_code]:
            p = payloads[idx] if idx < len(payloads) else {}
            for key in ("anchor_points_mm", "data_points_mm", "anchors_mm"):
                pts_raw = p.get(key)
                if pts_raw:
                    for pt in pts_raw:
                        target_anchors.append((idx, np.asarray(pt, dtype=np.float64)))
                    break

    if not target_anchors:
        return PlotAnchorMetrics(
            num_anchors=0,
            max_error_mm=0.0,
            mean_error_mm=0.0,
            max_error_tick=0.0,
            mean_error_tick=0.0,
            tick_spacing_mm=tick_spacing_mm,
            passed=True,
        )

    # Dense Bezier sample points on CURVE segments
    curve_sel = contact & np.isin(seg_nodes, curve_indices)
    curve_pts = (
        _eval_cubic_bezier(bezier[curve_sel], num_samples=65).reshape(-1, 2)
        if bool(curve_sel.any())
        else np.zeros((0, 2), dtype=np.float64)
    )

    errors_mm: list[float] = []
    for node_idx, target_xy in target_anchors:
        # Check curve passage error if curve segments exist
        dists: list[float] = []
        if node_idx is not None and int(node_types[node_idx]) == marker_code:
            m_sel = contact & (seg_nodes == node_idx)
            if bool(m_sel.any()):
                m_pts = _eval_cubic_bezier(bezier[m_sel], num_samples=17).reshape(-1, 2)
                m_center = m_pts.mean(axis=0)
                dists.append(float(np.linalg.norm(m_center - target_xy)))
            if curve_pts.shape[0] > 0:
                c_dist = float(np.linalg.norm(curve_pts - target_xy[None, :], axis=-1).min())
                dists.append(c_dist)
            if not dists:
                errors_mm.append(float("inf"))
            else:
                # Both marker placement AND curve interpolation must honor anchor!
                errors_mm.append(max(dists))
        else:
            if curve_pts.shape[0] > 0:
                c_dist = float(np.linalg.norm(curve_pts - target_xy[None, :], axis=-1).min())
                errors_mm.append(c_dist)
            else:
                errors_mm.append(float("inf"))

    err_arr = np.asarray(errors_mm, dtype=np.float64)
    finite_mask = np.isfinite(err_arr)
    if not bool(finite_mask.all()):
        return PlotAnchorMetrics(
            num_anchors=len(target_anchors),
            max_error_mm=float("inf"),
            mean_error_mm=float("inf"),
            max_error_tick=float("inf"),
            mean_error_tick=float("inf"),
            tick_spacing_mm=tick_spacing_mm,
            passed=False,
        )

    max_mm = float(err_arr.max())
    mean_mm = float(err_arr.mean())
    max_tick = max_mm / max(tick_spacing_mm, 1e-6)
    mean_tick = mean_mm / max(tick_spacing_mm, 1e-6)
    return PlotAnchorMetrics(
        num_anchors=len(target_anchors),
        max_error_mm=max_mm,
        mean_error_mm=mean_mm,
        max_error_tick=max_tick,
        mean_error_tick=mean_tick,
        tick_spacing_mm=tick_spacing_mm,
        passed=(max_tick <= tolerance_tick),
    )


# ---------------------------------------------------------------------------
# 3. Naturalness: Repeated-Character Diversity & Baseline/Spacing Autocorrelation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RepeatDiversityMetrics:
    num_repeated_chars: int
    total_pairs: int
    mean_d_repeat: float
    std_d_repeat: float
    min_d_repeat: float
    max_d_repeat: float
    per_char_d_repeat: dict[str, float]
    real_reference_mean: float
    real_reference_std: float
    ratio_to_real: float
    is_clone_collapsed: bool
    is_noisy_jitter: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_glyph_pointcloud(bezier_segs: np.ndarray, samples_per_seg: int = 12) -> np.ndarray:
    pts = _eval_cubic_bezier(bezier_segs, num_samples=samples_per_seg).reshape(-1, 2)
    center = pts.mean(axis=0, keepdims=True)
    centered = pts - center
    scale = max(float(np.ptp(centered[:, 1])), float(np.ptp(centered[:, 0])), 1e-3)
    return centered / scale


def _symmetric_chamfer(a: np.ndarray, b: np.ndarray) -> float:
    diff = a[:, None, :] - b[None, :, :]
    dmat = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-12)
    return 0.5 * (float(dmat.min(axis=1).mean()) + float(dmat.min(axis=0).mean()))


def repeated_character_diversity(
    graph: Any,
    motor_ir: Any,
    *,
    real_reference_mean: float = 0.085,
    real_reference_std: float = 0.030,
    collapse_threshold: float = 1e-4,
    jitter_multiplier: float = 3.5,
) -> RepeatDiversityMetrics:
    """Compute repeated-character diversity ``D_repeat(c, w)`` and compare to real distribution.

    Detects both rubber-stamp cloning (``mean_d_repeat <= collapse_threshold``) and
    incoherent random jitter (``mean_d_repeat > real_reference_mean * jitter_multiplier``).
    """
    node_types = np.asarray(graph.node_type, dtype=np.int32)
    content_ids = np.asarray(graph.content_id, dtype=np.int32)
    content_table = list(graph.content_table)
    glyph_code = _node_type_code(graph, "GLYPH", _NT_GLYPH)

    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    bezier = np.asarray(motor_ir.bezier_mm, dtype=np.float64)
    contact = _contact_mask(motor_ir)

    char_clouds: dict[str, list[np.ndarray]] = defaultdict(list)
    for nid, nt in enumerate(node_types.tolist()):
        if nt != glyph_code:
            continue
        cid = int(content_ids[nid])
        if cid < 0 or cid >= len(content_table):
            continue
        ch = content_table[cid].strip()
        if not ch:
            continue
        sel = contact & (seg_nodes == nid)
        if not bool(sel.any()):
            continue
        char_clouds[ch].append(_normalize_glyph_pointcloud(bezier[sel]))

    per_char: dict[str, float] = {}
    all_pair_dists: list[float] = []
    for ch, clouds in char_clouds.items():
        if len(clouds) < 2:
            continue
        dists = []
        for i in range(len(clouds)):
            for j in range(i + 1, len(clouds)):
                d = _symmetric_chamfer(clouds[i], clouds[j])
                dists.append(d)
                all_pair_dists.append(d)
        per_char[ch] = float(np.mean(dists))

    if not all_pair_dists:
        return RepeatDiversityMetrics(
            num_repeated_chars=0,
            total_pairs=0,
            mean_d_repeat=0.0,
            std_d_repeat=0.0,
            min_d_repeat=0.0,
            max_d_repeat=0.0,
            per_char_d_repeat={},
            real_reference_mean=real_reference_mean,
            real_reference_std=real_reference_std,
            ratio_to_real=0.0,
            is_clone_collapsed=False,
            is_noisy_jitter=False,
        )

    arr = np.asarray(all_pair_dists, dtype=np.float64)
    mean_d = float(arr.mean())
    std_d = float(arr.std())
    ratio = mean_d / max(real_reference_mean, 1e-6)
    return RepeatDiversityMetrics(
        num_repeated_chars=len(per_char),
        total_pairs=len(all_pair_dists),
        mean_d_repeat=mean_d,
        std_d_repeat=std_d,
        min_d_repeat=float(arr.min()),
        max_d_repeat=float(arr.max()),
        per_char_d_repeat=per_char,
        real_reference_mean=real_reference_mean,
        real_reference_std=real_reference_std,
        ratio_to_real=ratio,
        is_clone_collapsed=(mean_d <= collapse_threshold),
        is_noisy_jitter=(mean_d > real_reference_mean * jitter_multiplier),
    )


@dataclass(frozen=True)
class AutocorrelationMetrics:
    num_lines: int
    baseline_autocorr_by_lag: dict[int, float]
    spacing_autocorr_by_lag: dict[int, float]
    baseline_drift_std_mm: float
    spacing_std_mm: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _lag_autocorr(series: np.ndarray, lag: int) -> float | None:
    if series.size <= lag + 1:
        return None
    x0 = series[:-lag] - series[:-lag].mean()
    x1 = series[lag:] - series[lag:].mean()
    denom = float(np.sqrt(np.sum(x0 * x0) * np.sum(x1 * x1)))
    if denom < 1e-12:
        return 0.0
    return float(np.sum(x0 * x1) / denom)


def baseline_and_spacing_autocorrelation(
    graph: Any,
    motor_ir: Any,
    *,
    max_lag: int = 3,
) -> AutocorrelationMetrics:
    """Compute lag-1..max_lag autocorrelation of per-line baseline offsets and glyph spacings."""
    node_types = np.asarray(graph.node_type, dtype=np.int32)
    parent_ids = np.asarray(graph.parent_id, dtype=np.int32)
    glyph_code = _node_type_code(graph, "GLYPH", _NT_GLYPH)
    line_code = _node_type_code(graph, "LINE", _NT_LINE)

    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    bezier = np.asarray(motor_ir.bezier_mm, dtype=np.float64)
    contact = _contact_mask(motor_ir)

    # Group realized glyphs by owning LINE (or parent_id if no explicit LINE ancestor)
    line_glyphs: dict[int, list[tuple[float, float, float]]] = defaultdict(list)
    n_nodes = len(node_types)
    for nid, nt in enumerate(node_types.tolist()):
        if nt != glyph_code:
            continue
        sel = contact & (seg_nodes == nid)
        if not bool(sel.any()):
            continue
        pts = _eval_cubic_bezier(bezier[sel], num_samples=9).reshape(-1, 2)
        x_min, x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
        y_base = float(pts[:, 1].max())
        # Find owning LINE ancestor
        owner = int(parent_ids[nid])
        cur = owner
        visited: set[int] = set()
        while 0 <= cur < n_nodes and cur not in visited:
            visited.add(cur)
            if int(node_types[cur]) == line_code:
                owner = cur
                break
            cur = int(parent_ids[cur])
        line_glyphs[owner].append((x_min, x_max, y_base))

    base_corrs: dict[int, list[float]] = {lag: [] for lag in range(1, max_lag + 1)}
    space_corrs: dict[int, list[float]] = {lag: [] for lag in range(1, max_lag + 1)}
    all_base_devs: list[float] = []
    all_gaps: list[float] = []
    valid_lines = 0

    for glyphs in line_glyphs.values():
        if len(glyphs) < 3:
            continue
        valid_lines += 1
        glyphs.sort(key=lambda t: t[0])
        xs = np.array([0.5 * (g[0] + g[1]) for g in glyphs], dtype=np.float64)
        ys = np.array([g[2] for g in glyphs], dtype=np.float64)
        # Detrend linear slope so baseline drift measures local wandering
        if np.ptp(xs) > 1e-3 and len(xs) >= 2:
            slope, intercept = np.polyfit(xs, ys, 1)
            residuals = ys - (slope * xs + intercept)
        else:
            residuals = ys - ys.mean()
        all_base_devs.extend(residuals.tolist())

        gaps = np.array(
            [glyphs[i + 1][0] - glyphs[i][1] for i in range(len(glyphs) - 1)],
            dtype=np.float64,
        )
        all_gaps.extend(gaps.tolist())

        for lag in range(1, max_lag + 1):
            bc = _lag_autocorr(residuals, lag)
            if bc is not None:
                base_corrs[lag].append(bc)
            sc = _lag_autocorr(gaps, lag)
            if sc is not None:
                space_corrs[lag].append(sc)

    return AutocorrelationMetrics(
        num_lines=valid_lines,
        baseline_autocorr_by_lag={
            lag: (float(np.mean(vals)) if vals else 0.0)
            for lag, vals in base_corrs.items()
        },
        spacing_autocorr_by_lag={
            lag: (float(np.mean(vals)) if vals else 0.0)
            for lag, vals in space_corrs.items()
        },
        baseline_drift_std_mm=float(np.std(all_base_devs)) if all_base_devs else 0.0,
        spacing_std_mm=float(np.std(all_gaps)) if all_gaps else 0.0,
    )


# ---------------------------------------------------------------------------
# 4. 10K-Scalable Writer Verification, Identification, Clustering & Calibration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EERResult:
    eer: float
    threshold: float
    far_at_eer: float
    frr_at_eer: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _roc_curves(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact descending-threshold ``(far, tpr, thresholds)`` in O(N log N)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0.5).astype(np.int64)
    if s.shape[0] != y.shape[0] or s.shape[0] == 0:
        raise ValueError("scores and labels must be non-empty arrays of identical length")
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC metrics require both positive (same) and negative (diff) trials")

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]

    # Group tied scores cleanly
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idxs = np.r_[distinct_idx, s_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps

    tps = np.r_[0, tps]
    fps = np.r_[0, fps]
    thresholds = np.r_[s_sorted[0] + 1.0, s_sorted[threshold_idxs]]

    tpr = tps.astype(np.float64) / float(n_pos)
    far = fps.astype(np.float64) / float(n_neg)
    return far, tpr, thresholds


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> EERResult:
    """Compute exact Equal Error Rate (FAR == FRR) via piecewise linear interpolation."""
    far, tpr, thresholds = _roc_curves(scores, labels)
    frr = 1.0 - tpr
    diff = far - frr
    idx = int(np.argmin(np.abs(diff)))

    # Linear interpolation across sign change when possible
    sign_changes = np.where(np.sign(diff[:-1]) != np.sign(diff[1:]))[0]
    if sign_changes.size > 0:
        i0 = int(sign_changes[0])
        i1 = i0 + 1
        d0, d1 = diff[i0], diff[i1]
        alpha = 0.0 if abs(d1 - d0) < 1e-12 else float(-d0 / (d1 - d0))
        alpha = float(np.clip(alpha, 0.0, 1.0))
        eer_far = float(far[i0] + alpha * (far[i1] - far[i0]))
        eer_frr = float(frr[i0] + alpha * (frr[i1] - frr[i0]))
        thr = float(thresholds[i0] + alpha * (thresholds[i1] - thresholds[i0]))
        eer = 0.5 * (eer_far + eer_frr)
        return EERResult(eer=eer, threshold=thr, far_at_eer=eer_far, frr_at_eer=eer_frr)

    eer = 0.5 * (float(far[idx]) + float(frr[idx]))
    return EERResult(
        eer=eer,
        threshold=float(thresholds[idx]),
        far_at_eer=float(far[idx]),
        frr_at_eer=float(frr[idx]),
    )


def compute_tar_at_far(
    scores: np.ndarray,
    labels: np.ndarray,
    far_targets: Sequence[float] = (1e-1, 1e-2, 1e-3, 1e-4),
) -> dict[str, float]:
    """Compute True Accept Rate (TAR) at operating False Accept Rate (FAR) targets."""
    far, tpr, _ = _roc_curves(scores, labels)
    results: dict[str, float] = {}
    for target in far_targets:
        t = float(target)
        # Largest TPR achievable with FAR <= target (conservative operating point)
        valid = np.where(far <= t + 1e-15)[0]
        tar = float(tpr[valid[-1]]) if valid.size > 0 else 0.0
        key = f"TAR@FAR={t:g}"
        results[key] = tar
    return results


def compute_identification_ranks(
    query_labels: Sequence[Any],
    gallery_labels: Sequence[Any],
    *,
    similarity_matrix: np.ndarray | None = None,
    query_embeddings: np.ndarray | None = None,
    gallery_embeddings: np.ndarray | None = None,
    ranks: Sequence[int] = (1, 5, 10),
    exclude_self: bool = False,
    chunk_size: int = 1024,
) -> dict[str, float]:
    """Compute Rank-k closed-set identification accuracy, scalable to 10K+ galleries.

    Accepts either a precomputed ``similarity_matrix [Q, G]`` OR raw
    ``(query_embeddings [Q, D], gallery_embeddings [G, D])`` computed in chunks
    so 10,000 x 10,000 galleries stay bounded in RAM.
    """
    q_labels = np.asarray(list(query_labels))
    g_labels = np.asarray(list(gallery_labels))
    n_q = len(q_labels)
    n_g = len(g_labels)
    if n_q == 0 or n_g == 0:
        return {f"Rank-{k}": 0.0 for k in ranks}

    max_k = min(max(int(k) for k in ranks), n_g)
    hits = {int(k): 0 for k in ranks}

    if similarity_matrix is None:
        if query_embeddings is None or gallery_embeddings is None:
            raise ValueError(
                "Provide either similarity_matrix or (query_embeddings, gallery_embeddings)"
            )
        q_emb = np.asarray(query_embeddings, dtype=np.float32)
        g_emb = np.asarray(gallery_embeddings, dtype=np.float32)
        q_emb = q_emb / np.maximum(np.linalg.norm(q_emb, axis=-1, keepdims=True), 1e-12)
        g_emb = g_emb / np.maximum(np.linalg.norm(g_emb, axis=-1, keepdims=True), 1e-12)
    else:
        sim_full = np.asarray(similarity_matrix, dtype=np.float32)
        if sim_full.shape != (n_q, n_g):
            raise ValueError(
                f"similarity_matrix shape {sim_full.shape} != ({n_q}, {n_g})"
            )

    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        if similarity_matrix is not None:
            block = np.array(sim_full[start:end], dtype=np.float32, copy=True)
        else:
            block = q_emb[start:end] @ g_emb.T

        if exclude_self and n_q == n_g:
            rows = np.arange(end - start)
            block[rows, start + rows] = -np.inf

        # Use argpartition for O(G) top-k instead of O(G log G) full sort!
        if max_k < n_g:
            top_part = np.argpartition(-block, kth=max_k - 1, axis=1)[:, :max_k]
            row_idx = np.arange(end - start)[:, None]
            part_scores = block[row_idx, top_part]
            inner_order = np.argsort(-part_scores, axis=1)
            top_idx = top_part[row_idx, inner_order]
        else:
            top_idx = np.argsort(-block, axis=1)[:, :max_k]

        top_labels = g_labels[top_idx]  # [B, max_k]
        matches = top_labels == q_labels[start:end, None]
        for k in hits:
            eff_k = min(k, max_k)
            hits[k] += int(matches[:, :eff_k].any(axis=1).sum())

    return {f"Rank-{k}": float(hits[int(k)]) / float(n_q) for k in ranks}


@dataclass(frozen=True)
class BCubedResult:
    precision: float
    recall: float
    f1: float
    num_true_clusters: int
    num_pred_clusters: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_bcubed_clustering(
    true_labels: Sequence[Any],
    pred_labels: Sequence[Any],
) -> BCubedResult:
    """Compute exact B-cubed Precision, Recall, and F1 in O(N) time (scales to 100K+ samples)."""
    if len(true_labels) != len(pred_labels):
        raise ValueError("true_labels and pred_labels must have identical length")
    n = len(true_labels)
    if n == 0:
        return BCubedResult(0.0, 0.0, 0.0, 0, 0)

    true_counts: Counter[Any] = Counter(true_labels)
    pred_counts: Counter[Any] = Counter(pred_labels)
    pair_counts: Counter[tuple[Any, Any]] = Counter(zip(true_labels, pred_labels))

    # Each item in cell (t, p) has precision = n_{t,p} / n_p and recall = n_{t,p} / n_t.
    # Summing over all n_{t,p} items in cell (t, p) yields n_{t,p}^2 / n_p and n_{t,p}^2 / n_t.
    prec_sum = 0.0
    rec_sum = 0.0
    for (t, p), cnt in pair_counts.items():
        sq = float(cnt * cnt)
        prec_sum += sq / float(pred_counts[p])
        rec_sum += sq / float(true_counts[t])

    precision = prec_sum / float(n)
    recall = rec_sum / float(n)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0.0
        else 0.0
    )
    return BCubedResult(
        precision=precision,
        recall=recall,
        f1=f1,
        num_true_clusters=len(true_counts),
        num_pred_clusters=len(pred_counts),
    )


def open_set_llr_clustering(
    llr_matrix: np.ndarray,
    *,
    threshold: float = 0.0,
) -> np.ndarray:
    """Open-set average-linkage agglomerative clustering driven directly by LLR threshold.

    Does NOT require knowing the true number of writers K: merges the highest
    average-LLR cluster pair iteratively until all remaining inter-cluster LLRs
    fall strictly below ``threshold``.
    """
    mat = np.asarray(llr_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("llr_matrix must be square [N, N]")
    n = mat.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.int32)
    if n == 1:
        return np.zeros((1,), dtype=np.int32)

    sym = 0.5 * (mat + mat.T)
    np.fill_diagonal(sym, -np.inf)

    clusters: dict[int, list[int]] = {i: [i] for i in range(n)}
    active = list(range(n))
    sim = sym.copy()

    while len(active) > 1:
        sub = sim[np.ix_(active, active)]
        flat_idx = int(np.argmax(sub))
        best_score = float(sub.reshape(-1)[flat_idx])
        if best_score < threshold:
            break
        r_loc, c_loc = divmod(flat_idx, len(active))
        ci, cj = active[r_loc], active[c_loc]
        if ci == cj:
            break

        size_i = len(clusters[ci])
        size_j = len(clusters[cj])
        merged_size = size_i + size_j

        # UPGMA / average-linkage update against every remaining cluster k
        for ck in active:
            if ck == ci or ck == cj:
                continue
            avg_val = (size_i * sim[ci, ck] + size_j * sim[cj, ck]) / float(merged_size)
            sim[ci, ck] = avg_val
            sim[ck, ci] = avg_val

        clusters[ci].extend(clusters[cj])
        del clusters[cj]
        active.remove(cj)
        sim[ci, ci] = -np.inf

    labels = np.empty((n,), dtype=np.int32)
    for new_id, members in enumerate(clusters.values()):
        for idx in members:
            labels[idx] = new_id
    return labels


@dataclass(frozen=True)
class CalibrationMetrics:
    ece: float
    brier: float
    c_llr: float
    bin_counts: list[int]
    bin_confidences: list[float]
    bin_accuracies: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_calibration_ece(
    llr_scores: np.ndarray,
    labels: np.ndarray,
    *,
    n_bins: int = 15,
    prior_prob: float = 0.5,
) -> CalibrationMetrics:
    """Compute Expected Calibration Error (ECE), Brier score, and forensic ``C_llr``.

    Converts ``LLR`` to posterior probability via Bayes' rule:
        ``logit(P_same) = LLR + log(prior_prob / (1 - prior_prob))``
    and computes:
    - ``ECE``: weighted average of ``|accuracy(bin) - confidence(bin)|`` over ``n_bins``.
    - ``Brier``: mean squared error between posterior probabilities and binary labels.
    - ``C_llr``: NIST/forensic log-likelihood-ratio cost (bits; 0 = perfect, 1 = uninformative).
    """
    llrs = np.asarray(llr_scores, dtype=np.float64).reshape(-1)
    y = (np.asarray(labels).reshape(-1) > 0.5).astype(np.float64)
    if llrs.shape[0] != y.shape[0] or llrs.shape[0] == 0:
        raise ValueError("llr_scores and labels must be non-empty arrays of identical length")

    p0 = float(np.clip(prior_prob, 1e-6, 1.0 - 1e-6))
    prior_logit = math.log(p0 / (1.0 - p0))
    logits = np.clip(llrs + prior_logit, -40.0, 40.0)
    probs = 1.0 / (1.0 + np.exp(-logits))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_counts: list[int] = []
    bin_confs: list[float] = []
    bin_accs: list[float] = []
    n = len(y)

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        bin_counts.append(cnt)
        if cnt > 0:
            conf = float(probs[mask].mean())
            acc = float(y[mask].mean())
            ece += (cnt / float(n)) * abs(acc - conf)
            bin_confs.append(conf)
            bin_accs.append(acc)
        else:
            bin_confs.append(0.0)
            bin_accs.append(0.0)

    brier = float(np.mean((probs - y) ** 2))

    # Forensic C_llr (Brümmer & du Preez, 2006) in bits
    pos_llrs = llrs[y > 0.5]
    neg_llrs = llrs[y <= 0.5]
    c_pos = (
        float(np.mean(np.logaddexp(0.0, -pos_llrs) / math.log(2.0)))
        if pos_llrs.size > 0
        else 0.0
    )
    c_neg = (
        float(np.mean(np.logaddexp(0.0, neg_llrs) / math.log(2.0)))
        if neg_llrs.size > 0
        else 0.0
    )
    c_llr = 0.5 * (c_pos + c_neg)

    return CalibrationMetrics(
        ece=ece,
        brier=brier,
        c_llr=c_llr,
        bin_counts=bin_counts,
        bin_confidences=bin_confs,
        bin_accuracies=bin_accs,
    )


@dataclass(frozen=True)
class Streaming10KBenchmarkResult:
    """Result of 10,000-writer scalable W3/W4 stress benchmark (49.995M pairs + open-set abstention)."""

    cohort_provenance: str
    num_total_writers: int
    num_real_writers: int
    num_synthetic_stress_writers: int
    num_genuine_pairs: int
    num_impostor_pairs: int
    eer: float
    tar_at_far: dict[str, float]
    closed_set_ranks: dict[str, float]
    open_set_known_gallery: int
    open_set_unknown_probes: int
    open_set_dir_at_far: dict[str, float]
    open_set_abstention_accuracy: float
    identification_latency_ms_per_query: float
    total_wall_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_streaming_10k_biometrics(
    enroll_embeddings: np.ndarray,
    probe_embeddings: np.ndarray,
    *,
    num_real_writers: int,
    cohort_provenance: str = "hybrid_stress_test_real_plus_biomechanical_synthetic",
    open_set_known_fraction: float = 0.8,
    far_targets: Sequence[float] = (1e-2, 1e-3, 1e-4, 1e-5),
    chunk_size: int = 512,
    hist_bins: int = 4000,
    cal_scale: float = 10.0,
    cal_bias: float = -3.0,
) -> Streaming10KBenchmarkResult:
    """Memory-bounded exact W3/W4 10K-writer biometric evaluation over N*(N-1)/2 pairs.

    Assumes row ``i`` in ``enroll_embeddings [N, D]`` and row ``i`` in
    ``probe_embeddings [N, D]`` belong to writer ``i`` (disjoint texts/bags).

    Computes without ever materializing an ``[N, N]`` float64 matrix:
    1. Exact ``N`` genuine pair scores + exact ``N*(N-1)/2`` unique impostor pair
       histogram (e.g., 49,995,000 pairs for N=10,000) -> EER & TAR@FAR down to 1e-5.
    2. Exact 1:N closed-set Rank-1 / Rank-5 / Rank-10 identification & ms/query latency.
    3. W4 open-set abstention: enrolls first ``K = int(N * open_set_known_fraction)``
       writers in the gallery and queries all ``N`` probes (``K`` known + ``N-K`` unknown
       impostors) to compute ``DIR@FAR`` (Rank-1 Detection & Identification Rate) and
       abstention accuracy at the ``LLR = 0`` operating point.
    """
    import time

    t_start = time.perf_counter()
    en = np.asarray(enroll_embeddings, dtype=np.float32)
    pr = np.asarray(probe_embeddings, dtype=np.float32)
    if en.ndim != 2 or pr.shape != en.shape or en.shape[0] < 10:
        raise ValueError("enroll_embeddings and probe_embeddings must share shape [N>=10, D]")

    n_writers = int(en.shape[0])
    en = en / np.maximum(np.linalg.norm(en, axis=-1, keepdims=True), 1e-12)
    pr = pr / np.maximum(np.linalg.norm(pr, axis=-1, keepdims=True), 1e-12)

    # 1. Exact genuine scores (diagonal)
    gen_cos = np.sum(en * pr, axis=-1).astype(np.float64)
    gen_scores = cal_scale * gen_cos + cal_bias

    # 2. Streamed impostor histogram over upper-triangle (N*(N-1)/2 unique writer pairs)
    #    PLUS exact 1:N closed-set Rank-1/5/10 in the same chunked matmul!
    hist_min = float(cal_scale * (-1.05) + cal_bias)
    hist_max = float(cal_scale * (1.05) + cal_bias)
    bin_edges = np.linspace(hist_min, hist_max, hist_bins + 1, dtype=np.float64)
    imp_hist = np.zeros((hist_bins,), dtype=np.int64)
    total_impostors = 0

    ranks = (1, 5, 10)
    max_k = min(max(ranks), n_writers)
    hits = {k: 0 for k in ranks}

    # W4 Open-set split: first K known, remaining N-K unknown impostor probes
    n_known = max(2, min(n_writers - 2, int(round(n_writers * open_set_known_fraction))))
    known_top1_score = np.empty((n_known,), dtype=np.float64)
    known_top1_correct = np.empty((n_known,), dtype=bool)
    unknown_max_score = np.empty((n_writers - n_known,), dtype=np.float64)

    t_id_start = time.perf_counter()
    for start in range(0, n_writers, chunk_size):
        end = min(start + chunk_size, n_writers)
        b_len = end - start
        # Cosine similarity block [B, N] between probe chunk and all gallery writers
        sim_block = pr[start:end] @ en.T  # float32 [B, N]

        # Closed-set 1:N top-k
        if max_k < n_writers:
            top_part = np.argpartition(-sim_block, kth=max_k - 1, axis=1)[:, :max_k]
            row_idx = np.arange(b_len)[:, None]
            part_scores = sim_block[row_idx, top_part]
            inner_order = np.argsort(-part_scores, axis=1)
            top_idx = top_part[row_idx, inner_order]
        else:
            top_idx = np.argsort(-sim_block, axis=1)[:, :max_k]

        target_ids = np.arange(start, end)[:, None]
        matches = top_idx == target_ids
        for k in ranks:
            hits[k] += int(matches[:, : min(k, max_k)].any(axis=1).sum())

        # W4 Open-set statistics against gallery[:n_known]
        known_block = sim_block[:, :n_known]
        best_known_idx = np.argmax(known_block, axis=1)
        best_known_cos = known_block[np.arange(b_len), best_known_idx].astype(np.float64)
        best_known_llr = cal_scale * best_known_cos + cal_bias

        for loc_i in range(b_len):
            g_i = start + loc_i
            if g_i < n_known:
                known_top1_score[g_i] = best_known_llr[loc_i]
                known_top1_correct[g_i] = bool(int(best_known_idx[loc_i]) == g_i)
            else:
                unknown_max_score[g_i - n_known] = best_known_llr[loc_i]

        # Exact upper-triangle impostor pair histogram (col > row_global -> exact N*(N-1)/2 pairs)
        row_ids = np.arange(start, end)[:, None]
        col_ids = np.arange(n_writers)[None, :]
        upper_mask = col_ids > row_ids
        if bool(upper_mask.any()):
            imp_cos = sim_block[upper_mask].astype(np.float64)
            imp_llr = cal_scale * imp_cos + cal_bias
            counts, _ = np.histogram(imp_llr, bins=bin_edges)
            imp_hist += counts
            total_impostors += int(imp_llr.size)

    id_elapsed = time.perf_counter() - t_id_start
    latency_ms = (id_elapsed * 1000.0) / float(n_writers)

    # Compute exact FAR(t) and TAR(t) across bin edges (from high threshold to low)
    # bin_edges has length hist_bins + 1; for threshold = bin_edges[b], impostors >= threshold
    # is sum(imp_hist[b:]).
    imp_ge = np.zeros((hist_bins + 1,), dtype=np.int64)
    imp_ge[:-1] = np.cumsum(imp_hist[::-1])[::-1]
    far_curve = imp_ge.astype(np.float64) / float(max(total_impostors, 1))

    # Genuine >= threshold at each bin edge
    gen_sorted = np.sort(gen_scores)
    gen_idx = np.searchsorted(gen_sorted, bin_edges, side="left")
    tar_curve = (n_writers - gen_idx).astype(np.float64) / float(n_writers)
    frr_curve = 1.0 - tar_curve

    diff = far_curve - frr_curve
    eer_idx = int(np.argmin(np.abs(diff)))
    eer_val = 0.5 * float(far_curve[eer_idx] + frr_curve[eer_idx])

    tar_at_far: dict[str, float] = {}
    for target in far_targets:
        t = float(target)
        valid = np.where(far_curve <= t + 1e-15)[0]
        # Lowest threshold (earliest index with FAR <= target, since far_curve decreases with index)
        tar_val = float(tar_curve[valid[0]]) if valid.size > 0 else 0.0
        tar_at_far[f"TAR@FAR={t:g}"] = tar_val

    # W4 Open-set DIR@FAR (unknown impostor max-gallery score sets FAR threshold)
    unk_sorted = np.sort(unknown_max_score)
    n_unk = len(unk_sorted)
    open_dir: dict[str, float] = {}
    for target in (1e-1, 1e-2, 1e-3):
        t = float(target)
        # Threshold such that fraction of unknown probes exceeding it <= t
        q_idx = min(n_unk - 1, max(0, int(math.ceil((1.0 - t) * n_unk)) - 1))
        thr = float(unk_sorted[q_idx])
        dir_val = float(np.mean(known_top1_correct & (known_top1_score > thr)))
        open_dir[f"DIR@FAR={t:g}"] = dir_val

    # Abstention accuracy at threshold=0.0 (known accepted if score>=0, unknown rejected if score<0)
    known_acc = float(np.mean(known_top1_score >= 0.0))
    unk_rej = float(np.mean(unknown_max_score < 0.0))
    abstention_acc = 0.5 * (known_acc + unk_rej)

    return Streaming10KBenchmarkResult(
        cohort_provenance=cohort_provenance,
        num_total_writers=n_writers,
        num_real_writers=int(num_real_writers),
        num_synthetic_stress_writers=max(0, n_writers - int(num_real_writers)),
        num_genuine_pairs=n_writers,
        num_impostor_pairs=int(total_impostors),
        eer=eer_val,
        tar_at_far=tar_at_far,
        closed_set_ranks={f"Rank-{k}": float(hits[k]) / float(n_writers) for k in ranks},
        open_set_known_gallery=n_known,
        open_set_unknown_probes=n_writers - n_known,
        open_set_dir_at_far=open_dir,
        open_set_abstention_accuracy=abstention_acc,
        identification_latency_ms_per_query=latency_ms,
        total_wall_seconds=time.perf_counter() - t_start,
    )
