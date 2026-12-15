"""Structural Variant Stroke Bank V_c = {G_{c,1}, ..., G_{c,K}}.

Provides multi-variant cubic Bézier stroke prototypes in normalized [0, 1]^2
glyph coordinates (top-left origin, +Y down) AND procedural mm-space strokes
for scientific tables, math structures, plots, and explicit cross-out
corrections.

Supports:
1. Built-in legible multi-stroke prototypes for Chinese lab-report vocabulary,
   common CJK characters, deterministic structural CJK fallback, digits 0-9,
   Latin a-z / A-Z, punctuation, Greek & math symbols.
2. External MakeMeAHanzi (`graphics.txt` JSONL) ingestion.
3. External aligned real-trajectory cluster registration per character.
4. Procedural table rules, fraction bars, radical signs, plot axes/ticks/
   markers/constrained data curves, and explicit CROSS_OUT correction strokes.
5. Automatic mapping of every stroke to one of the 96 gesture families in the
   Personal Motor Dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from openwriting.contracts.motor_ir import Operation
from openwriting.contracts.writer_posterior import NUM_GESTURE_FAMILIES

OP_CONTACT = int(Operation.CONTACT)
OP_DRAW = int(Operation.DRAW)
OP_LIFT = int(Operation.LIFT)
OP_AIR_MOVE = int(Operation.AIR_MOVE)
OP_DOT = int(Operation.DOT)
OP_RETRACE = int(Operation.RETRACE)
OP_CROSS_OUT = int(Operation.CROSS_OUT)


@dataclass
class StrokePrototype:
    """Single structural variant G_{c,k} for a glyph or structural node."""

    bezier: np.ndarray  # float32 [S, 4, 2] in [0, 1]^2 (or mm if is_mm_space=True)
    operation: np.ndarray  # uint8 [S]
    stroke_id: np.ndarray  # int32 [S]
    component_id: np.ndarray  # int32 [S]
    gesture_family: np.ndarray  # int32 [S] in [0, 95]
    variant_id: int = 0
    is_mm_space: bool = False
    anchor_indices: List[Tuple[int, int, Tuple[float, float]]] = field(default_factory=list)
    cursiveness_score: float = 0.0
    aesthetic_quality: float = 1.0


def _line_to_bezier(p0: Tuple[float, float], p1: Tuple[float, float]) -> np.ndarray:
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    return np.stack([a, a + (b - a) / 3.0, a + 2.0 * (b - a) / 3.0, b], axis=0)


def _quad_to_cubic(
    p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]
) -> np.ndarray:
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    c = np.array(p2, dtype=np.float32)
    c1 = a + (2.0 / 3.0) * (b - a)
    c2 = c + (2.0 / 3.0) * (b - c)
    return np.stack([a, c1, c2, c], axis=0)


def _centripetal_catmull_rom_beziers(
    pts: np.ndarray,
    *,
    closed: bool = False,
    tighten_endpoints: bool = False,
) -> List[np.ndarray]:
    """Fit smooth cusp-free centripetal Catmull-Rom (alpha=0.5) cubic Bézier segments through `pts`.

    Centripetal parameterization eliminates overshoots and artificial loops on uneven knot spacing
    while achieving exact C1 tangent continuity across every interior knot.
    """
    arr = np.asarray(pts, dtype=np.float32)
    m = len(arr)
    if m < 2:
        p = arr[0] if m == 1 else np.array([0.5, 0.5], dtype=np.float32)
        return [_line_to_bezier((float(p[0]), float(p[1])), (float(p[0]) + 0.03, float(p[1]) + 0.015))]
    if m == 2:
        return [_line_to_bezier(tuple(arr[0]), tuple(arr[1]))]
    if m == 3 and not closed:
        return [_quad_to_cubic(tuple(arr[0]), tuple(arr[1]), tuple(arr[2]))]

    segs: List[np.ndarray] = []
    n_segs = (m - 1) if not closed else m
    for i in range(n_segs):
        if closed:
            p0 = arr[(i - 1) % m]
            p1 = arr[i % m]
            p2 = arr[(i + 1) % m]
            p3 = arr[(i + 2) % m]
        else:
            p1 = arr[i]
            p2 = arr[i + 1]
            # Extrapolate smooth natural virtual endpoints (phantom reflection) at open stroke ends
            p0 = arr[i - 1] if i > 0 else (2.0 * p1 - p2)
            p3 = arr[i + 2] if (i + 2) < m else (2.0 * p2 - p1)

        d01 = max(float(np.linalg.norm(p1 - p0)), 1e-4)
        d12 = max(float(np.linalg.norm(p2 - p1)), 1e-4)
        d23 = max(float(np.linalg.norm(p3 - p2)), 1e-4)

        # Centripetal chord-root knot intervals (alpha = 0.5)
        t01 = math.sqrt(d01)
        t12 = math.sqrt(d12)
        t23 = math.sqrt(d23)

        # Exact C1 Catmull-Rom derivatives at p1 and p2 converted to cubic Bézier handles
        m1 = (
            (p1 - p0) / t01 - (p2 - p0) / (t01 + t12) + (p2 - p1) / t12
        ) * t12
        m2 = (
            (p2 - p1) / t12 - (p3 - p1) / (t12 + t23) + (p3 - p2) / t23
        ) * t12

        h1 = m1 / 3.0
        h2 = m2 / 3.0
        if tighten_endpoints and not closed:
            if i == 0:
                h1 = h1 * 0.85
            if i == n_segs - 1:
                h2 = h2 * 0.85

        max_handle = max(0.44 * d12, 1e-4)
        h1_norm = float(np.linalg.norm(h1))
        if h1_norm > max_handle:
            h1 = h1 * (max_handle / h1_norm)
        h2_norm = float(np.linalg.norm(h2))
        if h2_norm > max_handle:
            h2 = h2 * (max_handle / h2_norm)

        c1 = p1 + h1
        c2 = p2 - h2
        segs.append(np.stack([p1, c1, c2, p2], axis=0).astype(np.float32))
    return segs


def _polyline_to_beziers(
    pts: Sequence[Tuple[float, float]],
    *,
    corner_angle_deg: float = 48.0,
) -> List[np.ndarray]:
    """Convert a 2D polyline into smooth, corner-preserving centripetal Catmull-Rom cubic Béziers.

    Detects genuine calligraphic corners (turning angle > `corner_angle_deg`, default 48 deg,
    e.g. 横折, 竖提, 竖勾, 撇点, 2, 4, 7, Δ) and preserves them crisply while fitting smooth C1
    curves across all interior arcs and closed loops (never diamond/polygonal ovals!).
    """
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 2:
        p = arr[0] if len(arr) == 1 else np.array([0.5, 0.5], dtype=np.float32)
        return [_line_to_bezier((float(p[0]), float(p[1])), (float(p[0]) + 0.03, float(p[1]) + 0.015))]
    if len(arr) == 2:
        return [_line_to_bezier(tuple(arr[0]), tuple(arr[1]))]

    # Check if this polyline represents a smooth closed oval/loop (start ~= end with consistent winding)
    n = len(arr)
    if n >= 5 and float(np.linalg.norm(arr[-1] - arr[0])) <= 0.12:
        ring = arr[:-1] if float(np.linalg.norm(arr[-1] - arr[0])) < 1e-3 else arr
        if len(ring) >= 4:
            cross_signs = []
            max_turn = 0.0
            for i in range(len(ring)):
                v1 = ring[i] - ring[(i - 1) % len(ring)]
                v2 = ring[(i + 1) % len(ring)] - ring[i]
                l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if l1 > 1e-4 and l2 > 1e-4:
                    cross_z = float(v1[0] * v2[1] - v1[1] * v2[0])
                    if abs(cross_z) > 1e-5:
                        cross_signs.append(1 if cross_z > 0 else -1)
                    cos_a = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
                    max_turn = max(max_turn, math.degrees(math.acos(cos_a)))
            if len(cross_signs) >= 4 and abs(sum(cross_signs)) == len(cross_signs) and max_turn < 115.0:
                return _centripetal_catmull_rom_beziers(ring, closed=True)

    # Detect genuine calligraphic corners where turn angle exceeds corner_angle_deg (~48 deg)
    cos_thresh = math.cos(math.radians(float(corner_angle_deg)))
    corner_indices: List[int] = [0]
    for i in range(1, n - 1):
        v1 = arr[i] - arr[i - 1]
        v2 = arr[i + 1] - arr[i]
        l1 = float(np.linalg.norm(v1))
        l2 = float(np.linalg.norm(v2))
        if l1 < 1e-5 or l2 < 1e-5:
            continue
        cos_ang = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
        if cos_ang < cos_thresh:
            corner_indices.append(i)
    corner_indices.append(n - 1)

    segs: List[np.ndarray] = []
    for c_idx in range(len(corner_indices) - 1):
        sub = arr[corner_indices[c_idx] : corner_indices[c_idx + 1] + 1]
        m = len(sub)
        if m < 2:
            continue
        has_corner = (c_idx > 0) or (c_idx + 1 < len(corner_indices) - 1)
        segs.extend(
            _centripetal_catmull_rom_beziers(sub, closed=False, tighten_endpoints=has_corner)
        )
    return segs if segs else [_line_to_bezier(tuple(arr[0]), tuple(arr[-1]))]


def _refit_stroke_chain_bspline(
    stroke_beziers: np.ndarray,
    *,
    corner_angle_deg: float = 48.0,
) -> List[np.ndarray]:
    """Corner-preserving smooth cubic B-spline / Catmull-Rom refitter for a single stroke `[M, 4, 2]`.

    Eliminates piecewise-linear polygonal kinks (MakeMeAHanzi chords, coarse MathWriting loops)
    and high-frequency Wacom digitizer tremor while preserving genuine calligraphic corners
    (`> 48°`, e.g. 横折, 竖提, 竖勾, 撇点) crisply.
    """
    bez = np.asarray(stroke_beziers, dtype=np.float32)
    m_seg = len(bez)
    if m_seg == 0:
        return []

    # Sample dense points along existing cubic Bézier segments (preserving exact endpoints)
    t = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    u = 1.0 - t
    basis = np.stack([u**3, 3.0 * u**2 * t, 3.0 * u * t**2, t**3], axis=-1)  # [5, 4]
    sampled = np.einsum("tc,scd->std", basis, bez)  # [M, 5, 2]
    pts_list = [sampled[0]]
    for i in range(1, m_seg):
        if float(np.linalg.norm(sampled[i, 0] - sampled[i - 1, -1])) < 0.02:
            pts_list.append(sampled[i, 1:])
        else:
            pts_list.append(sampled[i])
    dense = np.concatenate(pts_list, axis=0)  # [K, 2]

    # Deduplicate micro-steps (< 0.004)
    dedup = [dense[0]]
    for pt in dense[1:]:
        if float(np.linalg.norm(pt - dedup[-1])) > 0.004:
            dedup.append(pt)
    if float(np.linalg.norm(dense[-1] - dedup[-1])) > 1e-5:
        dedup.append(dense[-1])
    xy = np.stack(dedup, axis=0)
    if len(xy) < 2:
        return [bez[0].copy()]

    span = xy.max(axis=0) - xy.min(axis=0)
    if float(max(span[0], span[1])) < 0.08:
        return [s.copy() for s in bez]

    # Check if this stroke is a smooth closed loop (e.g. coarse 4–6 chord `0`, `o`, `6` bowl;
    # real handwritten loops often leave a ~20-25% closure gap at the top!)
    closed_gap = float(np.linalg.norm(xy[-1] - xy[0]))
    total_arc = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=-1)))
    if m_seg >= 3 and total_arc >= 0.45 and closed_gap <= 0.28 * max(float(span.max()), 0.35):
        coarse_ring = np.array([bez[i, 0] for i in range(m_seg)], dtype=np.float32)
        if len(coarse_ring) >= 3:
            signs = []
            for i in range(len(coarse_ring)):
                v1 = coarse_ring[i] - coarse_ring[(i - 1) % len(coarse_ring)]
                v2 = coarse_ring[(i + 1) % len(coarse_ring)] - coarse_ring[i]
                cz = float(v1[0] * v2[1] - v1[1] * v2[0])
                if abs(cz) > 1e-4:
                    signs.append(1 if cz > 0 else -1)
            if len(signs) >= 3 and abs(sum(signs)) == len(signs):
                n_ring = max(6, min(8, len(coarse_ring) * 2))
                ring_dense = xy[:-1] if closed_gap < 0.02 else xy
                if len(ring_dense) >= 6:
                    sm_ring = (
                        0.25 * np.roll(ring_dense, 1, axis=0)
                        + 0.50 * ring_dense
                        + 0.25 * np.roll(ring_dense, -1, axis=0)
                    )
                    sm_ring = (
                        0.22 * np.roll(sm_ring, 1, axis=0)
                        + 0.56 * sm_ring
                        + 0.22 * np.roll(sm_ring, -1, axis=0)
                    )
                    idx = np.linspace(0, len(sm_ring), n_ring, endpoint=False).astype(np.int64)
                    knots = np.clip(sm_ring[idx], 0.03, 0.97)
                    return _centripetal_catmull_rom_beziers(knots, closed=True)

    # Detect genuine calligraphic corners (> corner_angle_deg) using scale-adaptive local chords
    arc_cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=-1))])
    win = max(0.055, min(0.11, 0.14 * total_arc))
    cos_thresh = math.cos(math.radians(float(corner_angle_deg)))
    raw_corners: List[Tuple[int, float]] = []
    for i in range(1, len(xy) - 1):
        j_back = int(np.searchsorted(arc_cum, max(0.0, arc_cum[i] - win), side="left"))
        j_back = min(j_back, i - 1)
        j_fwd = int(np.searchsorted(arc_cum, min(total_arc, arc_cum[i] + win), side="right")) - 1
        j_fwd = max(min(j_fwd, len(xy) - 1), i + 1)
        v1 = xy[i] - xy[j_back]
        v2 = xy[j_fwd] - xy[i]
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 < 0.025 or l2 < 0.025:
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
        if cos_a < cos_thresh:
            raw_corners.append((i, cos_a))

    # Non-maximum suppression on nearby corner candidates (keep sharpest turn within ~win arc)
    corner_indices: List[int] = [0]
    if raw_corners:
        cluster: List[Tuple[int, float]] = [raw_corners[0]]
        for item in raw_corners[1:]:
            if arc_cum[item[0]] - arc_cum[cluster[-1][0]] <= max(0.075, win):
                cluster.append(item)
            else:
                best_i = min(cluster, key=lambda c: c[1])[0]
                if best_i > corner_indices[-1] and best_i < len(xy) - 1:
                    corner_indices.append(best_i)
                cluster = [item]
        best_i = min(cluster, key=lambda c: c[1])[0]
        if best_i > corner_indices[-1] and best_i < len(xy) - 1:
            corner_indices.append(best_i)
    corner_indices.append(len(xy) - 1)

    # Smooth each corner-free sub-chain and refit centripetal Catmull-Rom cubic Béziers
    out_segs: List[np.ndarray] = []
    for c_idx in range(len(corner_indices) - 1):
        sub = xy[corner_indices[c_idx] : corner_indices[c_idx + 1] + 1].copy()
        if len(sub) < 2:
            continue
        if len(sub) >= 5:
            for _ in range(2):
                sm = sub.copy()
                sm[1:-1] = 0.22 * sub[:-2] + 0.56 * sub[1:-1] + 0.22 * sub[2:]
                sub = sm
        knots_list = _simplify_polyline_dp(sub, eps=0.015, max_knots=5)
        knots_arr = np.clip(np.asarray(knots_list, dtype=np.float32), 0.03, 0.97)
        has_corner = (c_idx > 0) or (c_idx + 1 < len(corner_indices) - 1)
        out_segs.extend(
            _centripetal_catmull_rom_beziers(knots_arr, closed=False, tighten_endpoints=has_corner)
        )
    return out_segs if out_segs else [s.copy() for s in bez]


def _apply_chinese_calligraphic_aesthetics(proto: StrokePrototype, char: str) -> StrokePrototype:
    """Add subtle, natural Chinese calligraphic rhythm to canonical k=0 CJK skeletons.

    Replaces ruler-straight font geometry with:
    - Natural `扛肩` (~3.2° upward-right horizontal tilt)
    - Gentle organic `拱形` arch on long horizontals/verticals/diagonals
    - Subtle radical cohesion pulling outlier floating components gently toward center
    """
    if not char or len(char) != 1 or not ("\u4e00" <= char <= "\u9fff"):
        return proto
    if proto.is_mm_space or len(proto.bezier) == 0:
        return proto

    bez = proto.bezier.copy()
    sid = proto.stroke_id
    uniq_sids = np.unique(sid)

    # 1. Gentle radical cohesion: pull strokes whose centroids sit far apart subtly toward center
    pts_all = bez.reshape(-1, 2)
    g_cx = float(pts_all[:, 0].mean())
    g_cy = float(pts_all[:, 1].mean())
    for s_val in uniq_sids.tolist():
        s_idx = np.flatnonzero(sid == s_val)
        if len(s_idx) == 0:
            continue
        s_pts = bez[s_idx].reshape(-1, 2)
        scx = float(s_pts[:, 0].mean())
        scy = float(s_pts[:, 1].mean())
        dist_c = math.hypot(scx - g_cx, scy - g_cy)
        if dist_c > 0.24:
            pull = 0.055 * (dist_c - 0.24) / max(dist_c, 1e-4)
            bez[s_idx, :, 0] -= pull * (scx - g_cx)
            bez[s_idx, :, 1] -= pull * (scy - g_cy)

    # 2. Natural Chinese `扛肩` (3.2° upward-right lift) + subtle `拱形` calligraphic arc bow
    kangjian_slope = math.tan(math.radians(3.2))
    for s_val in uniq_sids.tolist():
        s_idx = np.flatnonzero(sid == s_val)
        if len(s_idx) == 0:
            continue
        p_start = bez[s_idx[0], 0]
        p_end = bez[s_idx[-1], 3]
        chord = p_end - p_start
        dx, dy = float(chord[0]), float(chord[1])
        chord_len = math.hypot(dx, dy)
        if chord_len < 0.14:
            continue

        # Horizontal-dominant stroke (横 / 提): gentle upward-right 扛肩 + slight arch
        if abs(dx) > 2.2 * abs(dy) and dx > 0.0:
            cx_st = 0.5 * (float(p_start[0]) + float(p_end[0]))
            bez[s_idx, :, 1] -= kangjian_slope * (bez[s_idx, :, 0] - cx_st)
            if len(s_idx) == 1 and chord_len >= 0.22:
                arch = min(0.016, 0.022 * chord_len)
                bez[s_idx[0], 1, 1] -= arch
                bez[s_idx[0], 2, 1] -= arch * 0.85
        # Vertical-dominant stroke (竖): very subtle natural organic slight bow (never ruler-stiff)
        elif abs(dy) > 2.6 * abs(dx) and dy > 0.0 and len(s_idx) == 1 and chord_len >= 0.28:
            mid_x = 0.5 * (float(p_start[0]) + float(p_end[0]))
            bow_sign = -1.0 if mid_x < 0.45 else 1.0
            bow = bow_sign * min(0.012, 0.016 * chord_len)
            bez[s_idx[0], 1, 0] += bow * 0.7
            bez[s_idx[0], 2, 0] += bow
        # Sweeping left/right diagonal (撇 / 捺): gentle outward calligraphic sweep
        elif len(s_idx) == 1 and chord_len >= 0.24 and dy > 0.10 and abs(dx) > 0.08:
            unit = chord / max(chord_len, 1e-4)
            perp = np.array([-unit[1], unit[0]], dtype=np.float32)
            bow_dir = -1.0 if dx < 0.0 else 1.0
            bow = bow_dir * min(0.024, 0.045 * chord_len)
            bez[s_idx[0], 1] += (0.55 * bow) * perp
            bez[s_idx[0], 2] += (0.85 * bow) * perp

    bez = np.clip(bez, 0.03, 0.97).astype(np.float32)
    gf = np.array([classify_gesture_family(bez[i]) for i in range(len(bez))], dtype=np.int32)
    return StrokePrototype(
        bezier=bez,
        operation=proto.operation.copy(),
        stroke_id=proto.stroke_id.copy(),
        component_id=proto.component_id.copy(),
        gesture_family=gf,
        variant_id=proto.variant_id,
        is_mm_space=False,
        anchor_indices=list(proto.anchor_indices),
        cursiveness_score=proto.cursiveness_score,
        aesthetic_quality=proto.aesthetic_quality,
    )


def refit_prototype_smooth_calligraphic(
    proto: StrokePrototype,
    *,
    char: Optional[str] = None,
    corner_angle_deg: float = 48.0,
) -> StrokePrototype:
    """Apply corner-preserving B-spline/Catmull-Rom smoothing to every stroke in a StrokePrototype.

    Compatible with existing `stroke_bank_real.npz` caches on-the-fly (no `.npz` rebuild required).
    """
    if proto.is_mm_space or len(proto.bezier) == 0:
        return proto
    if char is not None and char in _CURATED_ONLY_SYMBOLS:
        return proto

    bez = proto.bezier
    sid = proto.stroke_id
    op = proto.operation
    cid = proto.component_id
    uniq_sids = np.unique(sid)

    new_bez: List[np.ndarray] = []
    new_op: List[int] = []
    new_sid: List[int] = []
    new_cid: List[int] = []
    new_gf: List[int] = []

    out_s = 0
    for s_val in uniq_sids.tolist():
        s_idx = np.flatnonzero(sid == s_val)
        if len(s_idx) == 0:
            continue
        s_bez = bez[s_idx]
        s_op0 = int(op[s_idx[0]])
        s_cid0 = int(cid[s_idx[0]])
        if s_op0 == OP_DOT or (len(s_idx) == 1 and float(np.linalg.norm(s_bez[0, 3] - s_bez[0, 0])) < 0.09):
            refit_segs = [s.copy() for s in s_bez]
        else:
            refit_segs = _refit_stroke_chain_bspline(s_bez, corner_angle_deg=corner_angle_deg)
        for seg in refit_segs:
            seg_c = np.clip(seg, 0.03, 0.97).astype(np.float32)
            new_bez.append(seg_c)
            new_op.append(s_op0)
            new_sid.append(out_s)
            new_cid.append(s_cid0)
            new_gf.append(classify_gesture_family(seg_c))
        out_s += 1

    if not new_bez:
        return proto
    return StrokePrototype(
        bezier=np.stack(new_bez, axis=0).astype(np.float32),
        operation=np.asarray(new_op, dtype=np.uint8),
        stroke_id=np.asarray(new_sid, dtype=np.int32),
        component_id=np.asarray(new_cid, dtype=np.int32),
        gesture_family=np.asarray(new_gf, dtype=np.int32),
        variant_id=proto.variant_id,
        is_mm_space=False,
        anchor_indices=list(proto.anchor_indices),
        cursiveness_score=proto.cursiveness_score,
        aesthetic_quality=proto.aesthetic_quality,
    )


def _simplify_polyline_dp(
    pts: np.ndarray,
    eps: float = 0.016,
    max_knots: int = 7,
) -> List[Tuple[float, float]]:
    """Corner-preserving Ramer-Douglas-Peucker polyline simplification."""
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
        return []
    xy = arr[:, :2]
    # Deduplicate consecutive identical points
    dedup = [xy[0]]
    for pt in xy[1:]:
        if float(np.linalg.norm(pt - dedup[-1])) > 1e-5:
            dedup.append(pt)
    xy = np.stack(dedup, axis=0)
    if len(xy) == 1:
        x, y = float(xy[0, 0]), float(xy[0, 1])
        return [(x, y), (x + 0.025, y + 0.01)]
    if len(xy) <= 2:
        return [(float(p[0]), float(p[1])) for p in xy]

    def _dp_mask(points: np.ndarray, tol: float) -> np.ndarray:
        n_pts = len(points)
        keep = np.zeros((n_pts,), dtype=bool)
        keep[0] = True
        keep[-1] = True
        stack: List[Tuple[int, int]] = [(0, n_pts - 1)]
        while stack:
            lo, hi = stack.pop()
            if hi <= lo + 1:
                continue
            a = points[lo]
            b = points[hi]
            ab = b - a
            ab_len2 = float(np.dot(ab, ab))
            sub = points[lo + 1 : hi]
            if ab_len2 < 1e-10:
                dists = np.linalg.norm(sub - a[None, :], axis=-1)
            else:
                t = np.clip(((sub - a[None, :]) @ ab) / ab_len2, 0.0, 1.0)
                proj = a[None, :] + t[:, None] * ab[None, :]
                dists = np.linalg.norm(sub - proj, axis=-1)
            best_rel = int(np.argmax(dists))
            if float(dists[best_rel]) > tol:
                mid = lo + 1 + best_rel
                keep[mid] = True
                stack.append((lo, mid))
                stack.append((mid, hi))
        return keep

    cur_eps = float(eps)
    keep = _dp_mask(xy, cur_eps)
    for _ in range(8):
        if int(keep.sum()) <= max_knots:
            break
        cur_eps *= 1.45
        keep = _dp_mask(xy, cur_eps)

    simplified = xy[keep]
    if len(simplified) > max_knots:
        idx = np.linspace(0, len(simplified) - 1, max_knots, dtype=np.int64)
        simplified = simplified[idx]
    return [(float(p[0]), float(p[1])) for p in simplified]


def _arc_beziers(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    start_deg: float,
    end_deg: float,
    n_segs: int = 4,
) -> List[np.ndarray]:
    angles = np.linspace(math.radians(start_deg), math.radians(end_deg), n_segs + 1)
    segs: List[np.ndarray] = []
    for i in range(n_segs):
        a0, a1 = float(angles[i]), float(angles[i + 1])
        da = a1 - a0
        alpha = (4.0 / 3.0) * math.tan(da / 4.0)
        p0 = np.array([cx + rx * math.cos(a0), cy + ry * math.sin(a0)], dtype=np.float32)
        p3 = np.array([cx + rx * math.cos(a1), cy + ry * math.sin(a1)], dtype=np.float32)
        t0 = np.array([-rx * math.sin(a0), ry * math.cos(a0)], dtype=np.float32)
        t1 = np.array([-rx * math.sin(a1), ry * math.cos(a1)], dtype=np.float32)
        segs.append(np.stack([p0, p0 + alpha * t0, p3 - alpha * t1, p3], axis=0))
    return segs


def classify_gesture_family(bezier: np.ndarray) -> int:
    """Map a single cubic Bézier segment [4, 2] into one of 96 gesture families.

    Combines quantized primary direction (8 bins), curvature sign/magnitude
    (3 bins), relative length (2 bins), and vertical zone (2 bins):
    8 * 3 * 2 * 2 = 96 families.
    """
    p0, p1, p2, p3 = bezier[0], bezier[1], bezier[2], bezier[3]
    chord = p3 - p0
    length = float(np.linalg.norm(chord))
    if length < 1e-4:
        return 0
    angle = math.atan2(float(chord[1]), float(chord[0]))  # [-pi, pi]
    dir_bin = int(((angle + math.pi) / (2.0 * math.pi)) * 8.0) % 8

    # Signed deviation of interior control points from chord
    unit = chord / length
    normal = np.array([-unit[1], unit[0]], dtype=np.float32)
    mid_dev = float(0.5 * (np.dot(p1 - p0, normal) + np.dot(p2 - p0, normal))) / (length + 1e-3)
    if mid_dev < -0.10:
        curv_bin = 0
    elif mid_dev > 0.10:
        curv_bin = 2
    else:
        curv_bin = 1

    len_bin = 1 if length > 0.35 else 0
    zone_bin = 1 if float(0.5 * (p0[1] + p3[1])) > 0.5 else 0
    fid = ((dir_bin * 3 + curv_bin) * 2 + len_bin) * 2 + zone_bin
    return int(fid % NUM_GESTURE_FAMILIES)


def _pack_strokes(
    stroke_list: Sequence[Tuple[List[np.ndarray], int, int]],
    variant_id: int = 0,
    is_mm_space: bool = False,
    anchor_indices: Optional[List[Tuple[int, int, Tuple[float, float]]]] = None,
) -> StrokePrototype:
    """Pack a list of (segments, op, component_id) into a StrokePrototype."""
    all_bez: List[np.ndarray] = []
    all_op: List[int] = []
    all_sid: List[int] = []
    all_cid: List[int] = []
    all_gf: List[int] = []

    for s_idx, (segs, op, comp_id) in enumerate(stroke_list):
        for seg in segs:
            seg32 = np.asarray(seg, dtype=np.float32).reshape(4, 2)
            all_bez.append(seg32)
            all_op.append(op)
            all_sid.append(s_idx)
            all_cid.append(comp_id)
            all_gf.append(classify_gesture_family(seg32))

    if not all_bez:
        fallback = _line_to_bezier((0.2, 0.5), (0.8, 0.5))
        all_bez = [fallback]
        all_op = [OP_DRAW]
        all_sid = [0]
        all_cid = [0]
        all_gf = [classify_gesture_family(fallback)]

    return StrokePrototype(
        bezier=np.stack(all_bez, axis=0).astype(np.float32),
        operation=np.asarray(all_op, dtype=np.uint8),
        stroke_id=np.asarray(all_sid, dtype=np.int32),
        component_id=np.asarray(all_cid, dtype=np.int32),
        gesture_family=np.asarray(all_gf, dtype=np.int32),
        variant_id=variant_id,
        is_mm_space=is_mm_space,
        anchor_indices=list(anchor_indices or []),
    )


def _build_builtin_glyph_strokes() -> Dict[str, List[List[Tuple[float, float]]]]:
    """Canonical multi-stroke polylines in [0, 1]^2 for ASCII, digits, Greek, math, and key CJK."""
    g: Dict[str, List[List[Tuple[float, float]]]] = {}

    # Digits 0-9 (clean unambiguous handwritten proportions with horizontal breathing room)
    g["0"] = [[(0.50, 0.14), (0.26, 0.24), (0.20, 0.52), (0.28, 0.80), (0.50, 0.88), (0.74, 0.78), (0.80, 0.48), (0.72, 0.20), (0.50, 0.14)]]
    g["1"] = [[(0.36, 0.26), (0.52, 0.14), (0.52, 0.88)]]
    g["2"] = [[(0.24, 0.30), (0.38, 0.14), (0.64, 0.14), (0.76, 0.28), (0.66, 0.48), (0.22, 0.86), (0.80, 0.86)]]
    g["3"] = [[(0.24, 0.24), (0.48, 0.14), (0.74, 0.24), (0.66, 0.42), (0.44, 0.48), (0.70, 0.54), (0.78, 0.72), (0.56, 0.88), (0.22, 0.80)]]
    g["4"] = [[(0.64, 0.14), (0.20, 0.62), (0.82, 0.62)], [(0.64, 0.14), (0.64, 0.88)]]
    g["5"] = [[(0.28, 0.16), (0.24, 0.46), (0.54, 0.44), (0.76, 0.60), (0.72, 0.80), (0.48, 0.88), (0.22, 0.80)], [(0.28, 0.16), (0.76, 0.16)]]
    g["6"] = [[(0.70, 0.16), (0.44, 0.20), (0.24, 0.48), (0.24, 0.74), (0.48, 0.88), (0.74, 0.76), (0.72, 0.54), (0.48, 0.48), (0.24, 0.60)]]
    g["7"] = [[(0.22, 0.16), (0.78, 0.16), (0.42, 0.88)]]
    g["8"] = [[(0.50, 0.48), (0.28, 0.34), (0.32, 0.16), (0.68, 0.16), (0.72, 0.34), (0.50, 0.48), (0.24, 0.66), (0.32, 0.88), (0.68, 0.88), (0.76, 0.66), (0.50, 0.48)]]
    g["9"] = [[(0.74, 0.32), (0.58, 0.14), (0.32, 0.18), (0.24, 0.38), (0.44, 0.52), (0.72, 0.42), (0.74, 0.32), (0.64, 0.70), (0.44, 0.88)]]

    # Common lowercase & uppercase Latin + physics symbols
    g["a"] = [[(0.70, 0.44), (0.48, 0.36), (0.24, 0.52), (0.26, 0.80), (0.52, 0.88), (0.72, 0.70)], [(0.72, 0.40), (0.72, 0.88)]]
    g["b"] = [[(0.24, 0.12), (0.24, 0.88)], [(0.24, 0.52), (0.54, 0.40), (0.76, 0.58), (0.68, 0.84), (0.36, 0.88), (0.24, 0.78)]]
    g["c"] = [[(0.74, 0.44), (0.48, 0.36), (0.24, 0.56), (0.28, 0.82), (0.54, 0.88), (0.76, 0.78)]]
    g["d"] = [[(0.72, 0.48), (0.44, 0.38), (0.22, 0.58), (0.28, 0.84), (0.56, 0.88), (0.72, 0.74)], [(0.72, 0.12), (0.72, 0.88)]]
    g["e"] = [[(0.24, 0.62), (0.76, 0.60), (0.70, 0.40), (0.42, 0.38), (0.22, 0.58), (0.28, 0.84), (0.58, 0.88), (0.76, 0.80)]]
    g["f"] = [[(0.72, 0.16), (0.52, 0.12), (0.42, 0.28), (0.42, 0.88)], [(0.24, 0.46), (0.68, 0.46)]]
    g["g"] = [[(0.72, 0.44), (0.46, 0.36), (0.24, 0.54), (0.30, 0.78), (0.58, 0.80), (0.72, 0.64)], [(0.72, 0.40), (0.72, 0.90), (0.50, 0.96), (0.26, 0.92)]]
    g["h"] = [[(0.24, 0.12), (0.24, 0.88)], [(0.24, 0.56), (0.46, 0.40), (0.72, 0.48), (0.74, 0.88)]]
    g["i"] = [[(0.50, 0.42), (0.50, 0.88)], [(0.50, 0.195), (0.465, 0.215), (0.50, 0.235), (0.535, 0.215), (0.50, 0.195)]]
    g["j"] = [[(0.56, 0.42), (0.56, 0.88), (0.42, 0.96), (0.26, 0.90)], [(0.56, 0.195), (0.525, 0.215), (0.56, 0.235), (0.595, 0.215), (0.56, 0.195)]]
    g["k"] = [[(0.24, 0.12), (0.24, 0.88)], [(0.74, 0.40), (0.26, 0.64)], [(0.42, 0.56), (0.76, 0.88)]]
    g["l"] = [[(0.48, 0.12), (0.48, 0.86), (0.60, 0.88)]]
    g["m"] = [[(0.14, 0.42), (0.14, 0.88)], [(0.14, 0.54), (0.34, 0.40), (0.50, 0.52), (0.50, 0.88)], [(0.50, 0.54), (0.70, 0.40), (0.86, 0.52), (0.86, 0.88)]]
    g["n"] = [[(0.24, 0.42), (0.24, 0.88)], [(0.24, 0.54), (0.48, 0.40), (0.74, 0.50), (0.76, 0.88)]]
    g["o"] = [[(0.50, 0.38), (0.24, 0.50), (0.24, 0.78), (0.50, 0.88), (0.76, 0.78), (0.76, 0.50), (0.50, 0.38)]]
    g["p"] = [[(0.24, 0.40), (0.24, 0.96)], [(0.24, 0.50), (0.54, 0.38), (0.76, 0.54), (0.70, 0.80), (0.36, 0.84), (0.24, 0.76)]]
    g["q"] = [[(0.74, 0.48), (0.48, 0.38), (0.24, 0.54), (0.30, 0.80), (0.60, 0.82), (0.74, 0.72)], [(0.74, 0.40), (0.74, 0.96)]]
    g["r"] = [[(0.28, 0.42), (0.28, 0.88)], [(0.28, 0.56), (0.50, 0.40), (0.74, 0.44)]]
    g["s"] = [[(0.74, 0.44), (0.50, 0.36), (0.26, 0.46), (0.34, 0.60), (0.66, 0.66), (0.74, 0.80), (0.48, 0.88), (0.24, 0.82)]]
    g["t"] = [[(0.46, 0.16), (0.46, 0.82), (0.60, 0.88), (0.74, 0.84)], [(0.26, 0.42), (0.70, 0.42)]]
    g["u"] = [[(0.24, 0.42), (0.26, 0.78), (0.46, 0.88), (0.70, 0.74)], [(0.72, 0.42), (0.74, 0.88)]]
    g["v"] = [[(0.22, 0.42), (0.50, 0.88), (0.78, 0.42)]]
    g["w"] = [[(0.14, 0.42), (0.32, 0.88), (0.50, 0.56), (0.68, 0.88), (0.86, 0.42)]]
    g["x"] = [[(0.22, 0.42), (0.78, 0.88)], [(0.78, 0.42), (0.22, 0.88)]]
    g["y"] = [[(0.22, 0.42), (0.50, 0.78)], [(0.78, 0.42), (0.36, 0.96)]]
    g["z"] = [[(0.22, 0.44), (0.76, 0.44), (0.22, 0.88), (0.78, 0.88)]]

    # Complete uppercase Latin A-Z
    g["A"] = [[(0.50, 0.12), (0.18, 0.88)], [(0.50, 0.12), (0.82, 0.88)], [(0.30, 0.62), (0.70, 0.62)]]
    g["B"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.64, 0.16), (0.72, 0.34), (0.56, 0.48), (0.24, 0.48), (0.68, 0.54), (0.78, 0.72), (0.60, 0.88), (0.24, 0.88)]]
    g["C"] = [[(0.78, 0.24), (0.50, 0.12), (0.22, 0.34), (0.20, 0.66), (0.46, 0.88), (0.78, 0.78)]]
    g["D"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.62, 0.18), (0.80, 0.50), (0.62, 0.84), (0.24, 0.88)]]
    g["E"] = [[(0.26, 0.14), (0.26, 0.88)], [(0.26, 0.14), (0.76, 0.14)], [(0.26, 0.50), (0.66, 0.50)], [(0.26, 0.88), (0.78, 0.88)]]
    g["F"] = [[(0.26, 0.14), (0.26, 0.88)], [(0.26, 0.14), (0.76, 0.14)], [(0.26, 0.50), (0.66, 0.50)]]
    g["G"] = [[(0.76, 0.24), (0.48, 0.12), (0.22, 0.36), (0.24, 0.72), (0.52, 0.88), (0.78, 0.76), (0.78, 0.54), (0.52, 0.54)]]
    g["H"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.76, 0.14), (0.76, 0.88)], [(0.24, 0.50), (0.76, 0.50)]]
    g["I"] = [[(0.34, 0.14), (0.66, 0.14)], [(0.50, 0.14), (0.50, 0.88)], [(0.34, 0.88), (0.66, 0.88)]]
    g["J"] = [[(0.30, 0.16), (0.74, 0.16)], [(0.58, 0.16), (0.58, 0.74), (0.42, 0.88), (0.24, 0.80)]]
    g["K"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.76, 0.14), (0.26, 0.54)], [(0.42, 0.44), (0.78, 0.88)]]
    g["L"] = [[(0.26, 0.14), (0.26, 0.88), (0.78, 0.88)]]
    g["M"] = [[(0.16, 0.88), (0.20, 0.14), (0.50, 0.62), (0.80, 0.14), (0.84, 0.88)]]
    g["N"] = [[(0.22, 0.88), (0.22, 0.14), (0.78, 0.88), (0.78, 0.14)]]
    g["O"] = g["0"]
    g["P"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.68, 0.18), (0.76, 0.38), (0.60, 0.54), (0.24, 0.54)]]
    g["Q"] = [[(0.50, 0.14), (0.22, 0.28), (0.20, 0.60), (0.38, 0.86), (0.66, 0.84), (0.80, 0.56), (0.74, 0.24), (0.50, 0.14)], [(0.56, 0.66), (0.84, 0.92)]]
    g["R"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.68, 0.18), (0.74, 0.38), (0.56, 0.52), (0.24, 0.52)], [(0.48, 0.52), (0.78, 0.88)]]
    g["S"] = [[(0.74, 0.24), (0.48, 0.12), (0.24, 0.26), (0.34, 0.46), (0.68, 0.56), (0.76, 0.76), (0.48, 0.88), (0.22, 0.78)]]
    g["T"] = [[(0.18, 0.16), (0.82, 0.16)], [(0.50, 0.16), (0.50, 0.88)]]
    g["U"] = [[(0.22, 0.14), (0.24, 0.74), (0.50, 0.88), (0.76, 0.74), (0.78, 0.14)]]
    g["V"] = [[(0.20, 0.14), (0.50, 0.88), (0.80, 0.14)]]
    g["W"] = [[(0.14, 0.14), (0.32, 0.88), (0.50, 0.42), (0.68, 0.88), (0.86, 0.14)]]
    g["X"] = [[(0.20, 0.14), (0.80, 0.88)], [(0.80, 0.14), (0.20, 0.88)]]
    g["Y"] = [[(0.20, 0.14), (0.50, 0.52)], [(0.80, 0.14), (0.50, 0.52), (0.50, 0.88)]]
    g["Z"] = [[(0.20, 0.16), (0.80, 0.16), (0.20, 0.88), (0.80, 0.88)]]

    # Punctuation, operators, Greek & math symbols (natural proportional footprints!)
    # Decimal point `.` is a crisp round tiny dot centered at (0.48, 0.86) (radius ~0.04, NEVER a tall `/`)
    g["."] = [[(0.48, 0.840), (0.438, 0.860), (0.48, 0.880), (0.522, 0.860), (0.48, 0.840)]]
    g[","] = [[(0.52, 0.76), (0.49, 0.84), (0.41, 0.92)]]
    g[":"] = [
        [(0.48, 0.340), (0.440, 0.360), (0.48, 0.380), (0.520, 0.360), (0.48, 0.340)],
        [(0.48, 0.760), (0.440, 0.780), (0.48, 0.800), (0.520, 0.780), (0.48, 0.760)],
    ]
    g["："] = g[":"]
    g["；"] = [
        [(0.48, 0.340), (0.440, 0.360), (0.48, 0.380), (0.520, 0.360), (0.48, 0.340)],
        [(0.52, 0.75), (0.48, 0.84), (0.40, 0.92)],
    ]
    g[";"] = g["；"]
    g["，"] = [[(0.44, 0.64), (0.40, 0.78), (0.28, 0.92)]]
    g["、"] = [[(0.28, 0.66), (0.46, 0.84)]]
    g["。"] = [
        [
            (
                round(0.30 + 0.145 * math.cos(math.radians(-110.0 + 30.0 * k)), 4),
                round(0.78 + 0.140 * math.sin(math.radians(-110.0 + 30.0 * k)), 4),
            )
            for k in range(13)
        ]
    ]
    g["!"] = [[(0.50, 0.14), (0.50, 0.68)], [(0.50, 0.825), (0.460, 0.845), (0.50, 0.865), (0.540, 0.845), (0.50, 0.825)]]
    g["！"] = g["!"]
    g["?"] = [[(0.30, 0.28), (0.44, 0.14), (0.68, 0.20), (0.68, 0.38), (0.50, 0.52), (0.50, 0.68)], [(0.50, 0.825), (0.460, 0.845), (0.50, 0.865), (0.540, 0.845), (0.50, 0.825)]]
    g["？"] = g["?"]
    g["'"] = [[(0.50, 0.16), (0.46, 0.34)]]
    g["’"] = g["'"]
    g["‘"] = [[(0.46, 0.16), (0.50, 0.34)]]
    g['"'] = [[(0.38, 0.16), (0.36, 0.34)], [(0.60, 0.16), (0.58, 0.34)]]
    g["“"] = [[(0.40, 0.16), (0.34, 0.34)], [(0.62, 0.16), (0.56, 0.34)]]
    g["”"] = [[(0.36, 0.16), (0.42, 0.34)], [(0.58, 0.16), (0.64, 0.34)]]
    g["|"] = [[(0.50, 0.12), (0.50, 0.90)]]
    g["%"] = [[(0.76, 0.16), (0.24, 0.86)], [(0.30, 0.20), (0.20, 0.28), (0.30, 0.36), (0.40, 0.28), (0.30, 0.20)], [(0.70, 0.66), (0.60, 0.74), (0.70, 0.82), (0.80, 0.74), (0.70, 0.66)]]
    g["("] = [[(0.64, 0.12), (0.38, 0.38), (0.38, 0.64), (0.64, 0.90)]]
    g[")"] = [[(0.36, 0.12), (0.62, 0.38), (0.62, 0.64), (0.36, 0.90)]]
    g["（"] = g["("]
    g["）"] = g[")"]
    g["["] = [[(0.66, 0.12), (0.34, 0.12), (0.34, 0.88), (0.66, 0.88)]]
    g["]"] = [[(0.34, 0.12), (0.66, 0.12), (0.66, 0.88), (0.34, 0.88)]]
    g["+"] = [[(0.20, 0.52), (0.80, 0.52)], [(0.50, 0.22), (0.50, 0.82)]]
    g["-"] = [[(0.20, 0.52), (0.80, 0.52)]]
    g["−"] = g["-"]
    g["="] = [[(0.18, 0.40), (0.82, 0.40)], [(0.18, 0.64), (0.82, 0.64)]]
    g["/"] = [[(0.74, 0.12), (0.26, 0.90)]]
    g["×"] = [[(0.24, 0.26), (0.76, 0.78)], [(0.76, 0.26), (0.24, 0.78)]]
    g["÷"] = [[(0.20, 0.52), (0.80, 0.52)], [(0.46, 0.29), (0.54, 0.30)], [(0.46, 0.75), (0.54, 0.76)]]
    g["±"] = [[(0.22, 0.42), (0.78, 0.42)], [(0.50, 0.18), (0.50, 0.66)], [(0.22, 0.80), (0.78, 0.80)]]
    g["≠"] = [[(0.18, 0.40), (0.82, 0.40)], [(0.18, 0.64), (0.82, 0.64)], [(0.68, 0.20), (0.32, 0.84)]]
    g["→"] = [[(0.16, 0.52), (0.84, 0.52)], [(0.64, 0.34), (0.84, 0.52), (0.64, 0.70)]]
    g["Δ"] = [[(0.50, 0.14), (0.16, 0.86), (0.84, 0.86), (0.50, 0.14)]]
    g["Σ"] = [[(0.80, 0.16), (0.20, 0.16), (0.54, 0.52), (0.20, 0.86), (0.80, 0.86)]]
    g["Π"] = [[(0.18, 0.18), (0.82, 0.18)], [(0.32, 0.18), (0.32, 0.86)], [(0.68, 0.18), (0.68, 0.86)]]
    g["δ"] = [[(0.64, 0.22), (0.40, 0.14), (0.34, 0.30), (0.64, 0.52), (0.70, 0.76), (0.46, 0.88), (0.24, 0.74), (0.34, 0.50), (0.56, 0.46)]]
    g["α"] = [[(0.76, 0.42), (0.52, 0.76), (0.26, 0.82), (0.18, 0.62), (0.34, 0.40), (0.56, 0.52), (0.76, 0.86)]]
    g["β"] = [[(0.28, 0.92), (0.34, 0.18), (0.62, 0.14), (0.68, 0.34), (0.42, 0.48), (0.72, 0.58), (0.72, 0.80), (0.44, 0.86), (0.32, 0.78)]]
    g["θ"] = [[(0.50, 0.14), (0.24, 0.34), (0.22, 0.72), (0.48, 0.88), (0.76, 0.68), (0.76, 0.30), (0.50, 0.14)], [(0.26, 0.50), (0.74, 0.50)]]
    g["π"] = [[(0.18, 0.38), (0.82, 0.38)], [(0.36, 0.38), (0.32, 0.86)], [(0.64, 0.38), (0.66, 0.82), (0.76, 0.86)]]
    g["μ"] = [[(0.26, 0.38), (0.20, 0.95)], [(0.25, 0.56), (0.36, 0.78), (0.56, 0.78), (0.68, 0.58)], [(0.70, 0.38), (0.68, 0.78), (0.82, 0.82)]]
    g["Ω"] = [[(0.14, 0.86), (0.36, 0.86)], [(0.36, 0.86), (0.22, 0.60), (0.24, 0.28), (0.50, 0.14), (0.76, 0.28), (0.78, 0.60), (0.64, 0.86)], [(0.64, 0.86), (0.86, 0.86)]]
    g["ω"] = [[(0.16, 0.42), (0.24, 0.84), (0.48, 0.72), (0.50, 0.50), (0.54, 0.76), (0.76, 0.84), (0.84, 0.42)]]
    g["γ"] = [[(0.20, 0.38), (0.50, 0.76)], [(0.80, 0.38), (0.50, 0.76), (0.44, 0.94)]]
    g["λ"] = [[(0.24, 0.16), (0.42, 0.20), (0.76, 0.88)], [(0.52, 0.48), (0.22, 0.88)]]
    g["σ"] = [[(0.84, 0.38), (0.44, 0.38), (0.22, 0.54), (0.24, 0.80), (0.50, 0.86), (0.70, 0.72), (0.66, 0.44), (0.44, 0.38)]]
    g["τ"] = [[(0.18, 0.38), (0.82, 0.38)], [(0.50, 0.38), (0.48, 0.84), (0.64, 0.88)]]
    g["ρ"] = [[(0.26, 0.94), (0.30, 0.54), (0.44, 0.36), (0.68, 0.40), (0.74, 0.60), (0.56, 0.76), (0.30, 0.68)]]
    g["φ"] = [[(0.50, 0.16), (0.46, 0.94)], [(0.42, 0.36), (0.22, 0.54), (0.36, 0.78), (0.68, 0.72), (0.76, 0.48), (0.56, 0.36)]]
    g["ε"] = [[(0.74, 0.40), (0.46, 0.34), (0.26, 0.46), (0.38, 0.58), (0.58, 0.58), (0.34, 0.62), (0.24, 0.78), (0.48, 0.88), (0.76, 0.80)]]
    g["≤"] = [[(0.78, 0.20), (0.22, 0.46), (0.78, 0.70)], [(0.22, 0.84), (0.78, 0.84)]]
    g["≥"] = [[(0.22, 0.20), (0.78, 0.46), (0.22, 0.70)], [(0.22, 0.84), (0.78, 0.84)]]
    g["≈"] = [[(0.16, 0.42), (0.36, 0.32), (0.64, 0.50), (0.84, 0.40)], [(0.16, 0.66), (0.36, 0.56), (0.64, 0.74), (0.84, 0.64)]]
    g["∞"] = [[(0.50, 0.52), (0.28, 0.34), (0.14, 0.52), (0.28, 0.70), (0.50, 0.52), (0.72, 0.34), (0.86, 0.52), (0.72, 0.70), (0.50, 0.52)]]
    g["·"] = [[(0.50, 0.495), (0.462, 0.515), (0.50, 0.535), (0.538, 0.515), (0.50, 0.495)]]
    g["°"] = [[(0.50, 0.16), (0.40, 0.24), (0.50, 0.32), (0.60, 0.24), (0.50, 0.16)]]
    g["√"] = [[(0.10, 0.56), (0.24, 0.52), (0.38, 0.88), (0.62, 0.14), (0.94, 0.14)]]
    g["∑"] = g["Σ"]
    g["∫"] = [[(0.68, 0.14), (0.54, 0.16), (0.48, 0.50), (0.42, 0.86), (0.28, 0.88)]]

    # Key Chinese characters for the physics lab report vertical slice
    # ("实验名称：匀加速直线运动测量距离时间表数据结果分析速度误差图坐标轴单位秒米")
    g["实"] = [
        [(0.48, 0.10), (0.54, 0.22)],
        [(0.22, 0.24), (0.18, 0.40)],
        [(0.22, 0.24), (0.82, 0.24), (0.76, 0.38)],
        [(0.32, 0.36), (0.44, 0.44)],
        [(0.28, 0.48), (0.40, 0.56)],
        [(0.18, 0.64), (0.84, 0.62)],
        [(0.52, 0.32), (0.48, 0.66), (0.20, 0.90)],
        [(0.54, 0.68), (0.82, 0.90)],
    ]
    g["验"] = [
        [(0.16, 0.22), (0.40, 0.22), (0.36, 0.54)],
        [(0.22, 0.24), (0.18, 0.56), (0.42, 0.54), (0.38, 0.86), (0.28, 0.82)],
        [(0.12, 0.72), (0.44, 0.66)],
        [(0.66, 0.16), (0.48, 0.50)],
        [(0.66, 0.16), (0.88, 0.48)],
        [(0.54, 0.56), (0.60, 0.74)],
        [(0.78, 0.54), (0.72, 0.78)],
        [(0.46, 0.86), (0.90, 0.86)],
    ]
    g["名"] = [
        [(0.46, 0.12), (0.24, 0.42)],
        [(0.42, 0.24), (0.72, 0.22), (0.54, 0.50), (0.18, 0.68)],
        [(0.34, 0.36), (0.48, 0.46)],
        [(0.34, 0.62), (0.34, 0.90)],
        [(0.34, 0.62), (0.78, 0.62), (0.74, 0.88)],
        [(0.36, 0.88), (0.76, 0.88)],
    ]
    g["称"] = [
        [(0.42, 0.16), (0.18, 0.26)],
        [(0.14, 0.44), (0.46, 0.42)],
        [(0.30, 0.24), (0.30, 0.90)],
        [(0.30, 0.44), (0.14, 0.74)],
        [(0.32, 0.52), (0.44, 0.64)],
        [(0.64, 0.14), (0.50, 0.46)],
        [(0.58, 0.34), (0.86, 0.34), (0.78, 0.48)],
        [(0.68, 0.36), (0.68, 0.90), (0.58, 0.82)],
        [(0.54, 0.58), (0.46, 0.78)],
        [(0.78, 0.58), (0.88, 0.78)],
    ]
    g["匀"] = [
        [(0.38, 0.12), (0.18, 0.44)],
        [(0.34, 0.28), (0.82, 0.26), (0.78, 0.86), (0.64, 0.82)],
        [(0.38, 0.46), (0.52, 0.56)],
        [(0.30, 0.74), (0.60, 0.62)],
    ]
    g["加"] = [
        [(0.14, 0.36), (0.46, 0.34), (0.42, 0.86), (0.32, 0.80)],
        [(0.32, 0.16), (0.28, 0.56), (0.14, 0.86)],
        [(0.56, 0.32), (0.56, 0.84)],
        [(0.56, 0.32), (0.86, 0.32), (0.84, 0.82)],
        [(0.58, 0.82), (0.84, 0.82)],
    ]
    g["速"] = [
        [(0.38, 0.24), (0.86, 0.24)],
        [(0.42, 0.36), (0.42, 0.56)],
        [(0.42, 0.36), (0.82, 0.36), (0.80, 0.54)],
        [(0.44, 0.54), (0.80, 0.54)],
        [(0.62, 0.12), (0.62, 0.78)],
        [(0.60, 0.54), (0.38, 0.74)],
        [(0.64, 0.56), (0.84, 0.74)],
        [(0.16, 0.24), (0.26, 0.34)],
        [(0.12, 0.50), (0.26, 0.50), (0.22, 0.76)],
        [(0.12, 0.80), (0.34, 0.84), (0.90, 0.88)],
    ]
    g["直"] = [
        [(0.18, 0.20), (0.84, 0.20)],
        [(0.50, 0.10), (0.48, 0.32)],
        [(0.30, 0.32), (0.30, 0.84)],
        [(0.30, 0.32), (0.72, 0.32), (0.72, 0.84)],
        [(0.32, 0.48), (0.70, 0.48)],
        [(0.32, 0.64), (0.70, 0.64)],
        [(0.14, 0.86), (0.88, 0.86)],
    ]
    g["线"] = [
        [(0.28, 0.16), (0.14, 0.44), (0.34, 0.44)],
        [(0.36, 0.32), (0.16, 0.64), (0.36, 0.62)],
        [(0.12, 0.82), (0.38, 0.74)],
        [(0.46, 0.38), (0.84, 0.34)],
        [(0.46, 0.56), (0.88, 0.50)],
        [(0.58, 0.14), (0.66, 0.62), (0.86, 0.88), (0.90, 0.78)],
        [(0.82, 0.60), (0.48, 0.84)],
        [(0.74, 0.18), (0.84, 0.26)],
    ]
    g["运"] = [
        [(0.42, 0.24), (0.82, 0.24)],
        [(0.36, 0.44), (0.88, 0.44)],
        [(0.58, 0.44), (0.42, 0.70), (0.80, 0.66)],
        [(0.72, 0.56), (0.84, 0.74)],
        [(0.16, 0.24), (0.26, 0.34)],
        [(0.12, 0.52), (0.26, 0.52), (0.22, 0.76)],
        [(0.12, 0.80), (0.36, 0.86), (0.90, 0.88)],
    ]
    g["动"] = [
        [(0.18, 0.28), (0.46, 0.28)],
        [(0.12, 0.48), (0.50, 0.46)],
        [(0.30, 0.48), (0.16, 0.78), (0.46, 0.72)],
        [(0.40, 0.62), (0.48, 0.78)],
        [(0.54, 0.40), (0.86, 0.38), (0.82, 0.86), (0.70, 0.80)],
        [(0.70, 0.16), (0.66, 0.58), (0.48, 0.88)],
    ]
    g["测"] = [
        [(0.14, 0.20), (0.22, 0.28)],
        [(0.10, 0.46), (0.20, 0.54)],
        [(0.12, 0.82), (0.22, 0.64)],
        [(0.32, 0.20), (0.32, 0.68)],
        [(0.32, 0.20), (0.58, 0.20), (0.58, 0.68)],
        [(0.45, 0.32), (0.43, 0.66), (0.30, 0.86)],
        [(0.48, 0.72), (0.58, 0.84)],
        [(0.72, 0.24), (0.72, 0.68)],
        [(0.86, 0.14), (0.86, 0.88), (0.76, 0.82)],
    ]
    g["量"] = [
        [(0.28, 0.14), (0.28, 0.38)],
        [(0.28, 0.14), (0.74, 0.14), (0.72, 0.38)],
        [(0.30, 0.26), (0.72, 0.26)],
        [(0.30, 0.38), (0.72, 0.38)],
        [(0.14, 0.48), (0.88, 0.48)],
        [(0.26, 0.56), (0.26, 0.74)],
        [(0.26, 0.56), (0.76, 0.56), (0.74, 0.74)],
        [(0.28, 0.65), (0.74, 0.65)],
        [(0.28, 0.74), (0.74, 0.74)],
        [(0.50, 0.56), (0.50, 0.88)],
        [(0.16, 0.88), (0.86, 0.88)],
    ]
    g["距"] = [
        [(0.16, 0.20), (0.16, 0.44)],
        [(0.16, 0.20), (0.40, 0.20), (0.38, 0.44)],
        [(0.18, 0.44), (0.38, 0.44)],
        [(0.28, 0.44), (0.28, 0.78)],
        [(0.28, 0.58), (0.42, 0.58)],
        [(0.16, 0.56), (0.16, 0.82)],
        [(0.12, 0.84), (0.44, 0.74)],
        [(0.52, 0.22), (0.88, 0.22)],
        [(0.52, 0.22), (0.52, 0.86)],
        [(0.52, 0.46), (0.82, 0.46), (0.82, 0.66)],
        [(0.52, 0.66), (0.82, 0.66)],
        [(0.52, 0.86), (0.88, 0.86)],
    ]
    g["离"] = [
        [(0.48, 0.10), (0.52, 0.18)],
        [(0.16, 0.22), (0.86, 0.22)],
        [(0.26, 0.30), (0.26, 0.50), (0.76, 0.50)],
        [(0.76, 0.30), (0.76, 0.50)],
        [(0.36, 0.30), (0.64, 0.46)],
        [(0.64, 0.30), (0.36, 0.46)],
        [(0.20, 0.60), (0.20, 0.90)],
        [(0.20, 0.60), (0.82, 0.60), (0.80, 0.90), (0.70, 0.84)],
        [(0.50, 0.52), (0.40, 0.78), (0.66, 0.74)],
        [(0.60, 0.66), (0.68, 0.82)],
    ]
    g["时"] = [
        [(0.16, 0.22), (0.16, 0.78)],
        [(0.16, 0.22), (0.38, 0.22), (0.38, 0.78)],
        [(0.18, 0.48), (0.36, 0.48)],
        [(0.18, 0.76), (0.36, 0.76)],
        [(0.46, 0.40), (0.88, 0.40)],
        [(0.74, 0.14), (0.74, 0.88), (0.62, 0.82)],
        [(0.52, 0.54), (0.62, 0.66)],
    ]
    g["间"] = [
        [(0.22, 0.14), (0.30, 0.24)],
        [(0.18, 0.30), (0.18, 0.90)],
        [(0.42, 0.20), (0.84, 0.20), (0.84, 0.90), (0.74, 0.84)],
        [(0.36, 0.42), (0.36, 0.78)],
        [(0.36, 0.42), (0.66, 0.42), (0.66, 0.78)],
        [(0.38, 0.58), (0.64, 0.58)],
        [(0.38, 0.76), (0.64, 0.76)],
    ]
    g["度"] = [
        [(0.48, 0.10), (0.54, 0.18)],
        [(0.22, 0.22), (0.86, 0.22)],
        [(0.24, 0.22), (0.20, 0.62), (0.12, 0.88)],
        [(0.30, 0.40), (0.84, 0.40)],
        [(0.44, 0.28), (0.44, 0.54)],
        [(0.68, 0.28), (0.68, 0.54)],
        [(0.44, 0.52), (0.68, 0.52)],
        [(0.36, 0.62), (0.74, 0.62), (0.56, 0.78), (0.28, 0.90)],
        [(0.40, 0.66), (0.84, 0.90)],
    ]
    g["数"] = [
        [(0.16, 0.18), (0.24, 0.28)],
        [(0.46, 0.18), (0.38, 0.28)],
        [(0.14, 0.36), (0.50, 0.36)],
        [(0.32, 0.14), (0.32, 0.54)],
        [(0.30, 0.36), (0.14, 0.54)],
        [(0.34, 0.40), (0.48, 0.50)],
        [(0.32, 0.56), (0.22, 0.74), (0.48, 0.84)],
        [(0.42, 0.60), (0.32, 0.80), (0.14, 0.88)],
        [(0.12, 0.68), (0.50, 0.64)],
        [(0.66, 0.16), (0.54, 0.48)],
        [(0.62, 0.36), (0.88, 0.36)],
        [(0.80, 0.38), (0.68, 0.72), (0.52, 0.88)],
        [(0.58, 0.48), (0.88, 0.88)],
    ]
    g["据"] = [
        [(0.12, 0.36), (0.38, 0.36)],
        [(0.26, 0.14), (0.26, 0.88), (0.16, 0.82)],
        [(0.12, 0.62), (0.38, 0.52)],
        [(0.46, 0.18), (0.84, 0.18), (0.82, 0.34)],
        [(0.46, 0.34), (0.82, 0.34)],
        [(0.46, 0.18), (0.44, 0.62), (0.36, 0.88)],
        [(0.48, 0.52), (0.88, 0.52)],
        [(0.68, 0.38), (0.68, 0.68)],
        [(0.52, 0.68), (0.52, 0.88)],
        [(0.52, 0.68), (0.84, 0.68), (0.82, 0.88)],
        [(0.54, 0.86), (0.82, 0.86)],
    ]
    g["表"] = [
        [(0.20, 0.24), (0.82, 0.24)],
        [(0.50, 0.12), (0.50, 0.50)],
        [(0.24, 0.38), (0.76, 0.38)],
        [(0.14, 0.52), (0.88, 0.52)],
        [(0.48, 0.52), (0.16, 0.78)],
        [(0.38, 0.64), (0.38, 0.88), (0.56, 0.78)],
        [(0.78, 0.58), (0.62, 0.70)],
        [(0.54, 0.62), (0.88, 0.88)],
    ]
    g["次"] = [
        [(0.18, 0.24), (0.30, 0.34)],
        [(0.16, 0.76), (0.32, 0.54)],
        [(0.52, 0.14), (0.38, 0.46)],
        [(0.48, 0.32), (0.86, 0.32), (0.78, 0.48)],
        [(0.60, 0.42), (0.56, 0.70), (0.34, 0.90)],
        [(0.60, 0.58), (0.88, 0.90)],
    ]
    g["序"] = [
        [(0.48, 0.10), (0.54, 0.18)],
        [(0.22, 0.22), (0.86, 0.22)],
        [(0.24, 0.22), (0.20, 0.62), (0.12, 0.88)],
        [(0.36, 0.34), (0.76, 0.34), (0.56, 0.48)],
        [(0.50, 0.44), (0.62, 0.54)],
        [(0.30, 0.58), (0.84, 0.58), (0.76, 0.70)],
        [(0.58, 0.58), (0.58, 0.90), (0.46, 0.82)],
    ]
    g["图"] = [
        [(0.18, 0.16), (0.18, 0.88)],
        [(0.18, 0.16), (0.84, 0.16), (0.84, 0.88)],
        [(0.46, 0.24), (0.30, 0.48)],
        [(0.44, 0.32), (0.68, 0.32), (0.50, 0.56), (0.28, 0.66)],
        [(0.38, 0.42), (0.74, 0.66)],
        [(0.46, 0.66), (0.56, 0.72)],
        [(0.44, 0.76), (0.58, 0.82)],
        [(0.18, 0.86), (0.84, 0.86)],
    ]
    g["坐"] = [
        [(0.32, 0.20), (0.16, 0.54)],
        [(0.28, 0.38), (0.42, 0.52)],
        [(0.72, 0.20), (0.56, 0.54)],
        [(0.68, 0.38), (0.84, 0.54)],
        [(0.50, 0.14), (0.50, 0.84)],
        [(0.26, 0.66), (0.74, 0.66)],
        [(0.14, 0.86), (0.88, 0.86)],
    ]
    g["标"] = [
        [(0.14, 0.36), (0.42, 0.36)],
        [(0.28, 0.14), (0.28, 0.88)],
        [(0.28, 0.38), (0.14, 0.70)],
        [(0.30, 0.48), (0.42, 0.60)],
        [(0.52, 0.24), (0.84, 0.24)],
        [(0.46, 0.46), (0.90, 0.46)],
        [(0.68, 0.46), (0.68, 0.88), (0.58, 0.82)],
        [(0.54, 0.60), (0.46, 0.78)],
        [(0.78, 0.60), (0.88, 0.78)],
    ]
    g["轴"] = [
        [(0.14, 0.30), (0.42, 0.30)],
        [(0.24, 0.16), (0.14, 0.58), (0.40, 0.56)],
        [(0.28, 0.36), (0.28, 0.88)],
        [(0.12, 0.74), (0.42, 0.66)],
        [(0.50, 0.34), (0.50, 0.86)],
        [(0.50, 0.34), (0.86, 0.34), (0.86, 0.86)],
        [(0.68, 0.14), (0.68, 0.84)],
        [(0.52, 0.58), (0.84, 0.58)],
        [(0.52, 0.84), (0.84, 0.84)],
    ]
    g["结"] = [
        [(0.28, 0.16), (0.14, 0.44), (0.34, 0.44)],
        [(0.36, 0.32), (0.16, 0.64), (0.36, 0.62)],
        [(0.12, 0.82), (0.38, 0.74)],
        [(0.46, 0.34), (0.88, 0.34)],
        [(0.66, 0.14), (0.66, 0.52)],
        [(0.50, 0.52), (0.84, 0.52)],
        [(0.50, 0.64), (0.50, 0.88)],
        [(0.50, 0.64), (0.84, 0.64), (0.82, 0.88)],
        [(0.52, 0.86), (0.82, 0.86)],
    ]
    g["果"] = [
        [(0.24, 0.16), (0.24, 0.48)],
        [(0.24, 0.16), (0.76, 0.16), (0.76, 0.48)],
        [(0.26, 0.32), (0.74, 0.32)],
        [(0.26, 0.46), (0.74, 0.46)],
        [(0.14, 0.60), (0.86, 0.60)],
        [(0.50, 0.18), (0.50, 0.90)],
        [(0.48, 0.60), (0.16, 0.86)],
        [(0.52, 0.60), (0.86, 0.86)],
    ]
    g["秒"] = [
        [(0.42, 0.16), (0.18, 0.26)],
        [(0.14, 0.44), (0.46, 0.44)],
        [(0.30, 0.24), (0.30, 0.90)],
        [(0.30, 0.46), (0.14, 0.74)],
        [(0.32, 0.52), (0.44, 0.64)],
        [(0.68, 0.16), (0.68, 0.62)],
        [(0.56, 0.34), (0.48, 0.56)],
        [(0.78, 0.34), (0.88, 0.52)],
        [(0.84, 0.52), (0.66, 0.78), (0.44, 0.90)],
    ]
    g["米"] = [
        [(0.24, 0.22), (0.34, 0.36)],
        [(0.76, 0.22), (0.66, 0.36)],
        [(0.16, 0.50), (0.86, 0.50)],
        [(0.50, 0.14), (0.50, 0.90)],
        [(0.48, 0.50), (0.16, 0.82)],
        [(0.52, 0.50), (0.86, 0.82)],
    ]
    g["一"] = [[(0.16, 0.52), (0.84, 0.52)]]
    g["二"] = [[(0.24, 0.34), (0.76, 0.34)], [(0.16, 0.74), (0.84, 0.74)]]
    g["三"] = [[(0.24, 0.24), (0.76, 0.24)], [(0.28, 0.52), (0.72, 0.52)], [(0.16, 0.80), (0.84, 0.80)]]
    g["十"] = [[(0.16, 0.46), (0.84, 0.46)], [(0.50, 0.16), (0.50, 0.86)]]
    g["的"] = [
        [(0.30, 0.14), (0.24, 0.28)],
        [(0.16, 0.30), (0.16, 0.82)],
        [(0.16, 0.30), (0.42, 0.30), (0.42, 0.82)],
        [(0.18, 0.54), (0.40, 0.54)],
        [(0.18, 0.80), (0.40, 0.80)],
        [(0.60, 0.16), (0.48, 0.48)],
        [(0.56, 0.34), (0.86, 0.34), (0.82, 0.86), (0.68, 0.82)],
        [(0.56, 0.52), (0.66, 0.64)],
    ]
    g["误"] = [
        [(0.20, 0.16), (0.28, 0.26)],
        [(0.12, 0.42), (0.30, 0.40), (0.28, 0.80), (0.38, 0.70)],
        [(0.48, 0.18), (0.48, 0.40)],
        [(0.48, 0.18), (0.80, 0.18), (0.78, 0.40)],
        [(0.50, 0.38), (0.78, 0.38)],
        [(0.44, 0.52), (0.84, 0.52)],
        [(0.38, 0.66), (0.88, 0.66)],
        [(0.58, 0.68), (0.40, 0.88)],
        [(0.70, 0.68), (0.86, 0.88)],
    ]
    g["差"] = [
        [(0.34, 0.12), (0.42, 0.22)],
        [(0.68, 0.12), (0.60, 0.22)],
        [(0.24, 0.26), (0.78, 0.26)],
        [(0.28, 0.38), (0.74, 0.38)],
        [(0.18, 0.50), (0.84, 0.50)],
        [(0.50, 0.26), (0.50, 0.50)],
        [(0.42, 0.52), (0.16, 0.88)],
        [(0.38, 0.66), (0.78, 0.66)],
        [(0.58, 0.66), (0.58, 0.86)],
        [(0.30, 0.88), (0.86, 0.88)],
    ]
    return g


def _deterministic_cjk_fallback(ch: str) -> List[List[Tuple[float, float]]]:
    """Generate a deterministic, balanced multi-stroke CJK-style character for any unseen Unicode char."""
    cp = ord(ch)
    rng = np.random.default_rng(cp * 1315423911 & 0xFFFFFFFF)
    layout = cp % 3  # 0: left-right, 1: top-bottom, 2: unified frame
    strokes: List[List[Tuple[float, float]]] = []
    if layout == 0:
        # Left radical (vertical + cross strokes)
        strokes.append([(0.16, 0.28), (0.40, 0.26)])
        strokes.append([(0.28, 0.16), (0.28, 0.86)])
        strokes.append([(0.14, 0.64), (0.42, 0.56)])
        # Right component
        x0, x1 = 0.48, 0.86
        strokes.append([(x0, 0.22), (x1, 0.22)])
        strokes.append([(x0 + 0.04, 0.44), (x1 - 0.02, 0.44)])
        strokes.append([(0.5 * (x0 + x1), 0.22), (0.5 * (x0 + x1), 0.84)])
        if rng.random() > 0.35:
            strokes.append([(x0, 0.84), (x1, 0.84)])
        else:
            strokes.append([(0.66, 0.48), (0.48, 0.84)])
            strokes.append([(0.68, 0.50), (0.88, 0.84)])
    elif layout == 1:
        # Top cap
        strokes.append([(0.20, 0.22), (0.80, 0.22)])
        strokes.append([(0.34, 0.12), (0.34, 0.34)])
        strokes.append([(0.66, 0.12), (0.66, 0.34)])
        # Bottom body
        strokes.append([(0.24, 0.44), (0.24, 0.84)])
        strokes.append([(0.24, 0.44), (0.76, 0.44), (0.76, 0.84)])
        strokes.append([(0.26, 0.64), (0.74, 0.64)])
        strokes.append([(0.26, 0.84), (0.74, 0.84)])
    else:
        # Enclosure / cross structure
        strokes.append([(0.18, 0.22), (0.82, 0.22)])
        strokes.append([(0.50, 0.12), (0.50, 0.88)])
        strokes.append([(0.26, 0.44), (0.74, 0.44)])
        strokes.append([(0.50, 0.44), (0.20, 0.84)])
        strokes.append([(0.50, 0.44), (0.82, 0.84)])
    # Subtle codepoint-unique stroke modulation so distinct unseen chars stay distinct
    dx = float((rng.random() - 0.5) * 0.06)
    dy = float((rng.random() - 0.5) * 0.06)
    out: List[List[Tuple[float, float]]] = []
    for s in strokes:
        out.append([(float(np.clip(x + dx, 0.08, 0.92)), float(np.clip(y + dy, 0.08, 0.92))) for x, y in s])
    return out


# Small/flat punctuation target footprints [x0, y0, x1, y1] inside [0, 1]^2
# so tiny punctuation is NEVER stretched to fill the full glyph em-box.
_SMALL_PUNCT_TARGET_BOXES: Dict[str, Tuple[float, float, float, float]] = {
    ".": (0.44, 0.82, 0.52, 0.90),
    "·": (0.46, 0.48, 0.54, 0.56),
    "°": (0.38, 0.14, 0.62, 0.34),
    "。": (0.20, 0.72, 0.40, 0.90),
    ",": (0.40, 0.74, 0.56, 0.94),
    "，": (0.28, 0.72, 0.46, 0.92),
    "、": (0.28, 0.72, 0.48, 0.88),
    ":": (0.42, 0.34, 0.58, 0.86),
    "：": (0.42, 0.34, 0.58, 0.86),
    ";": (0.38, 0.34, 0.58, 0.92),
    "；": (0.38, 0.34, 0.58, 0.92),
    "-": (0.18, 0.46, 0.82, 0.58),
    "−": (0.18, 0.46, 0.82, 0.58),
    "=": (0.18, 0.36, 0.82, 0.68),
    "≈": (0.16, 0.34, 0.84, 0.70),
    "'": (0.42, 0.14, 0.56, 0.36),
    "’": (0.42, 0.14, 0.56, 0.36),
    "‘": (0.42, 0.14, 0.56, 0.36),
    '"': (0.30, 0.14, 0.70, 0.36),
    "“": (0.28, 0.14, 0.68, 0.36),
    "”": (0.28, 0.14, 0.68, 0.36),
}

_TINY_PUNCT_CHARS: frozenset[str] = frozenset(".,。，、：；:;·°'\"“”‘’")
_NARROW_CHARS: frozenset[str] = frozenset("1liI|!！()[]（）")

# Punctuation & math operators ALWAYS use crisp curated prototypes so noisy
# MathWriting/CASIA dot taps NEVER stretch into tall `/` or giant `J`/`|`.
_CURATED_ONLY_SYMBOLS: frozenset[str] = frozenset(
    ".,。，、：；:;-−=≈+×÷±/()（）[]'\"“”‘’·°≤≥≠→!?！？%|"
)

# Digits, Latin letters, and Greek symbols require strict fidelity against
# curated canonical shapes so numeric tables & equations stay 100% unambiguous.
_CURATED_PRIORITY_SYMBOLS: frozenset[str] = frozenset(
    "0123456789"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "ΔΣΠδαβγθπμΩωλστρεφ"
)


_SMOOTH_CURATED_GLYPHS: frozenset[str] = frozenset("0235689OacdegosμπΩ")


def _transform_bezier_variant(
    segs: Sequence[np.ndarray],
    variant_id: int,
) -> List[np.ndarray]:
    """Apply subtle natural hand-drawn variation (slant/width/tilt) to smooth cubic Bézier segments."""
    v = int(variant_id) % 4
    out: List[np.ndarray] = []
    for s in segs:
        b = np.asarray(s, dtype=np.float32).copy()
        dx = b[:, 0] - 0.5
        dy = b[:, 1] - 0.5
        if v == 1:
            b[:, 0] = 0.5 + 0.98 * dx - 0.055 * dy
            b[:, 1] = 0.5 + 1.00 * dy
        elif v == 2:
            b[:, 0] = 0.5 + 0.92 * dx
            b[:, 1] = 0.5 + 0.97 * dy
        elif v == 3:
            b[:, 0] = 0.5 + 1.05 * dx + 0.025 * dy
            b[:, 1] = 0.5 + 0.98 * dy - 0.015 * dx
        out.append(np.clip(b, 0.04, 0.96).astype(np.float32))
    return out


def _build_smooth_curated_glyph(
    char: str,
    variant_id: int,
) -> Optional[List[Tuple[List[np.ndarray], int, int]]]:
    """Build silky-smooth multi-arc cubic Béziers for curved digits, Latin, & Greek glyphs.

    Eliminates polygonal/diamond `0`, `6`, `8`, `9` and angular `2/3/5/a/d/e/g/s/μ/π/Ω` completely.
    """
    v = int(variant_id) % 4
    strokes: Optional[List[Tuple[List[np.ndarray], int, int]]] = None

    if char in ("0", "O"):
        segs = _arc_beziers(0.50, 0.50, 0.27, 0.36, -95.0, 265.0, n_segs=6)
        strokes = [(segs, OP_DRAW, 0)]
    elif char == "2":
        top_arc = _arc_beziers(0.49, 0.31, 0.25, 0.17, -162.0, 22.0, n_segs=3)
        p_arch_end = top_arc[-1][3]
        diag = np.array(
            [p_arch_end, [0.68, 0.52], [0.42, 0.68], [0.22, 0.86]],
            dtype=np.float32,
        )
        base = np.array([[0.22, 0.86], [0.42, 0.85], [0.62, 0.86], [0.80, 0.85]], dtype=np.float32)
        strokes = [(top_arc + [diag, base], OP_DRAW, 0)]
    elif char == "3":
        upper = _arc_beziers(0.46, 0.31, 0.25, 0.17, -148.0, 88.0, n_segs=3)
        lower = _arc_beziers(0.47, 0.68, 0.28, 0.20, -90.0, 152.0, n_segs=3)
        lower[0][0] = upper[-1][3]
        strokes = [(upper + lower, OP_DRAW, 0)]
    elif char == "5":
        stem = np.array([[0.30, 0.16], [0.29, 0.26], [0.27, 0.36], [0.26, 0.46]], dtype=np.float32)
        belly = _arc_beziers(0.47, 0.66, 0.27, 0.21, -125.0, 150.0, n_segs=4)
        belly[0][0] = stem[3]
        bar = np.array([[0.30, 0.16], [0.46, 0.155], [0.62, 0.155], [0.76, 0.15]], dtype=np.float32)
        strokes = [([stem] + belly, OP_DRAW, 0), ([bar], OP_DRAW, 1)]
    elif char == "6":
        spine = np.array([[0.68, 0.14], [0.40, 0.18], [0.22, 0.42], [0.23, 0.66]], dtype=np.float32)
        bowl = _arc_beziers(0.49, 0.67, 0.26, 0.20, 180.0, -180.0, n_segs=4)
        bowl[0][0] = spine[3]
        strokes = [([spine] + bowl, OP_DRAW, 0)]
    elif char == "8":
        c_mid = np.array([0.50, 0.48], dtype=np.float32)
        top_left = np.array([c_mid, [0.26, 0.40], [0.24, 0.15], [0.50, 0.14]], dtype=np.float32)
        top_right = np.array([[0.50, 0.14], [0.76, 0.15], [0.74, 0.40], c_mid], dtype=np.float32)
        bot_left = np.array([c_mid, [0.22, 0.56], [0.20, 0.87], [0.50, 0.88]], dtype=np.float32)
        bot_right = np.array([[0.50, 0.88], [0.80, 0.87], [0.78, 0.56], c_mid], dtype=np.float32)
        strokes = [([top_left, top_right, bot_left, bot_right], OP_DRAW, 0)]
    elif char == "9":
        loop = _arc_beziers(0.49, 0.33, 0.24, 0.19, 5.0, -355.0, n_segs=4)
        p_join = loop[-1][3]
        tail = np.array([p_join, [0.74, 0.54], [0.64, 0.76], [0.44, 0.88]], dtype=np.float32)
        strokes = [(loop + [tail], OP_DRAW, 0)]
    elif char == "o":
        segs = _arc_beziers(0.50, 0.63, 0.26, 0.25, -95.0, 265.0, n_segs=6)
        strokes = [(segs, OP_DRAW, 0)]
    elif char == "c":
        segs = _arc_beziers(0.52, 0.63, 0.26, 0.25, -40.0, -315.0, n_segs=4)
        strokes = [(segs, OP_DRAW, 0)]
    elif char == "a":
        bowl = _arc_beziers(0.48, 0.64, 0.24, 0.24, -35.0, -325.0, n_segs=4)
        stem = np.array([[0.72, 0.42], [0.71, 0.58], [0.71, 0.76], [0.76, 0.87]], dtype=np.float32)
        strokes = [(bowl, OP_DRAW, 0), ([stem], OP_DRAW, 1)]
    elif char == "d":
        bowl = _arc_beziers(0.48, 0.64, 0.24, 0.24, -30.0, -330.0, n_segs=4)
        stem = np.array([[0.72, 0.14], [0.72, 0.40], [0.72, 0.70], [0.75, 0.88]], dtype=np.float32)
        strokes = [(bowl, OP_DRAW, 0), ([stem], OP_DRAW, 1)]
    elif char == "e":
        bar = np.array([[0.24, 0.61], [0.42, 0.61], [0.60, 0.60], [0.75, 0.58]], dtype=np.float32)
        arch = _arc_beziers(0.50, 0.63, 0.25, 0.25, -10.0, -320.0, n_segs=4)
        arch[0][0] = bar[3]
        strokes = [([bar] + arch, OP_DRAW, 0)]
    elif char == "g":
        bowl = _arc_beziers(0.48, 0.58, 0.24, 0.21, -30.0, -330.0, n_segs=4)
        hook = np.array([[0.72, 0.40], [0.73, 0.72], [0.70, 0.96], [0.46, 0.95]], dtype=np.float32)
        tail = np.array([[0.46, 0.95], [0.36, 0.95], [0.28, 0.93], [0.24, 0.88]], dtype=np.float32)
        strokes = [(bowl, OP_DRAW, 0), ([hook, tail], OP_DRAW, 1)]
    elif char == "s":
        s_top = np.array([[0.72, 0.44], [0.56, 0.34], [0.24, 0.38], [0.28, 0.54]], dtype=np.float32)
        s_mid = np.array([[0.28, 0.54], [0.32, 0.64], [0.72, 0.62], [0.72, 0.76]], dtype=np.float32)
        s_bot = np.array([[0.72, 0.76], [0.72, 0.89], [0.40, 0.91], [0.24, 0.82]], dtype=np.float32)
        strokes = [([s_top, s_mid, s_bot], OP_DRAW, 0)]
    elif char == "μ":
        st0 = np.array([[0.28, 0.38], [0.26, 0.58], [0.23, 0.78], [0.18, 0.95]], dtype=np.float32)
        st1 = np.array([[0.26, 0.54], [0.28, 0.82], [0.56, 0.84], [0.69, 0.58]], dtype=np.float32)
        st2 = np.array([[0.70, 0.38], [0.68, 0.62], [0.68, 0.80], [0.83, 0.81]], dtype=np.float32)
        strokes = [([st0], OP_DRAW, 0), ([st1], OP_DRAW, 1), ([st2], OP_DRAW, 2)]
    elif char == "π":
        top = np.array([[0.18, 0.40], [0.38, 0.35], [0.62, 0.35], [0.82, 0.38]], dtype=np.float32)
        leg_l = np.array([[0.36, 0.38], [0.36, 0.58], [0.34, 0.76], [0.29, 0.87]], dtype=np.float32)
        leg_r = np.array([[0.64, 0.38], [0.63, 0.62], [0.64, 0.84], [0.78, 0.85]], dtype=np.float32)
        strokes = [([top], OP_DRAW, 0), ([leg_l], OP_DRAW, 1), ([leg_r], OP_DRAW, 2)]
    elif char == "Ω":
        foot_l = np.array([[0.14, 0.86], [0.22, 0.86], [0.29, 0.86], [0.36, 0.85]], dtype=np.float32)
        arch = _arc_beziers(0.50, 0.48, 0.28, 0.33, 128.0, 412.0, n_segs=6)
        arch[0][0] = foot_l[3]
        foot_r = np.array([arch[-1][3], [0.71, 0.86], [0.78, 0.86], [0.86, 0.86]], dtype=np.float32)
        strokes = [([foot_l], OP_DRAW, 0), (arch, OP_DRAW, 1), ([foot_r], OP_DRAW, 2)]

    if strokes is None:
        return None
    return [(_transform_bezier_variant(segs, v), op, cid) for segs, op, cid in strokes]


def _apply_structural_variant(
    base_polylines: Sequence[Sequence[Tuple[float, float]]],
    variant_id: int,
    *,
    char: Optional[str] = None,
) -> List[Tuple[List[np.ndarray], int, int]]:
    """Construct clean structural variant k in {0, 1, 2, 3} from canonical polylines.

    Preserves natural baseline footprints for tiny punctuation (`.` never bends
    into a `v` or floats off baseline) and narrow proportions for `1, l, i, |`.
    """
    n_strokes = len(base_polylines)
    is_tiny_punct = char is not None and char in _TINY_PUNCT_CHARS
    is_narrow = char is not None and char in _NARROW_CHARS

    # Smooth 8-segment hand-drawn curved cubic Bézier circle/oval for Chinese period `。`
    # (small ~0.28–0.32 box footprint at bottom-left, zero 4-chord diamond corners!).
    if char == "。":
        period_variants = (
            (0.300, 0.780, 0.145, 0.140, -110.0, 250.0),  # k=0: canonical smooth closed circle (0.29 x 0.28)
            (0.308, 0.775, 0.150, 0.138, -102.0, 248.0),  # k=1: natural slight open-top oval (0.30 x 0.28)
            (0.294, 0.785, 0.140, 0.145, -118.0, 240.0),  # k=2: crisp round bottom-left loop (0.28 x 0.29)
            (0.305, 0.780, 0.155, 0.142, -96.0, 256.0),   # k=3: relaxed hand-drawn oval (0.31 x 0.28)
        )
        cx, cy, rx, ry, s_deg, e_deg = period_variants[int(variant_id) % len(period_variants)]
        segs = _arc_beziers(cx, cy, rx, ry, s_deg, e_deg, n_segs=8)
        segs = [np.clip(s, 0.03, 0.97).astype(np.float32) for s in segs]
        return [(segs, OP_DRAW, 2)]

    # Smooth multi-arc cubic Bézier prototypes for curved digits, Latin, and Greek symbols
    if char is not None and char in _SMOOTH_CURATED_GLYPHS:
        smooth_curated = _build_smooth_curated_glyph(char, variant_id)
        if smooth_curated is not None:
            return smooth_curated

    # Compute overall centroid for tiny punctuation so scaling/jitter stays anchored in place
    if is_tiny_punct and base_polylines:
        all_p = np.concatenate([np.asarray(p, dtype=np.float32) for p in base_polylines if len(p) > 0], axis=0)
        punct_center = all_p.mean(axis=0) if len(all_p) > 0 else np.array([0.5, 0.85], dtype=np.float32)
    else:
        punct_center = np.array([0.5, 0.5], dtype=np.float32)

    packed: List[Tuple[List[np.ndarray], int, int]] = []
    for idx, poly in enumerate(base_polylines):
        arr = np.asarray(poly, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2:
            continue
        mean_x = float(arr[:, 0].mean())
        mean_y = float(arr[:, 1].mean())
        comp_id = (0 if mean_x < 0.5 else 1) + (0 if mean_y < 0.5 else 2)

        pts = arr.copy()
        chord = pts[-1] - pts[0]
        chord_len = float(np.linalg.norm(chord))

        if is_tiny_punct:
            # Ultra-conservative local micro-variation around punctuation's own footprint
            if variant_id == 1:
                pts = punct_center + 1.04 * (pts - punct_center) + np.array([0.006, -0.004], dtype=np.float32)
            elif variant_id == 2:
                pts = punct_center + 0.94 * (pts - punct_center) + np.array([-0.005, 0.004], dtype=np.float32)
            elif variant_id == 3:
                pts = punct_center + 1.02 * (pts - punct_center) + np.array([0.004, 0.006], dtype=np.float32)
        else:
            slant_gain = 0.035 if is_narrow else 0.055
            if variant_id == 1:
                # Flowing / slightly forward-slanted with chord-proportional gentle arch
                pts[:, 0] = pts[:, 0] - slant_gain * (pts[:, 1] - 0.5)
                if len(pts) == 2 and chord_len >= 0.16:
                    unit = chord / max(chord_len, 1e-4)
                    perp = np.array([-unit[1], unit[0]], dtype=np.float32)
                    mid = 0.5 * (pts[0] + pts[1]) + (0.025 * chord_len) * perp
                    pts = np.stack([pts[0], mid, pts[1]], axis=0)
                if idx == n_strokes - 1 and chord_len >= 0.22 and not is_narrow:
                    pts[-1] = pts[-1] + np.array([0.015, -0.010], dtype=np.float32)
            elif variant_id == 2:
                # Compact / brisk: slightly narrower, tighter stance
                sx = 0.94 if is_narrow else 0.91
                pts[:, 0] = 0.5 + sx * (pts[:, 0] - 0.5)
                pts[:, 1] = 0.5 + 0.95 * (pts[:, 1] - 0.5)
            elif variant_id == 3:
                # Broad / expressive: subtle width & gentle tilt, chord-proportional bowing
                dx = pts[:, 0] - 0.5
                dy = pts[:, 1] - 0.5
                sx = 1.02 if is_narrow else 1.05
                pts[:, 0] = 0.5 + sx * dx + 0.028 * dy
                pts[:, 1] = 0.5 - 0.020 * dx + 0.98 * dy
                if len(pts) == 2 and chord_len >= 0.16:
                    unit = chord / max(chord_len, 1e-4)
                    perp = np.array([-unit[1], unit[0]], dtype=np.float32)
                    mid = 0.5 * (pts[0] + pts[1]) - (0.022 * chord_len) * perp
                    pts = np.stack([pts[0], mid, pts[1]], axis=0)

        pts = np.clip(pts, 0.03, 0.97)
        segs = _polyline_to_beziers([tuple(p) for p in pts])
        final_chord = float(np.linalg.norm(pts[-1] - pts[0]))
        span_xy = pts.max(axis=0) - pts.min(axis=0)
        max_dim = float(max(span_xy[0], span_xy[1]))
        is_tiny_dot = (len(segs) == 1 and final_chord < 0.095) or (max_dim < 0.10)
        op = OP_DOT if is_tiny_dot else OP_DRAW
        packed.append((segs, op, comp_id))
    return packed


LATEX_SYMBOL_TO_UNICODE: Dict[str, str] = {
    r"\Delta": "Δ",
    r"\Sigma": "Σ",
    r"\Pi": "Π",
    r"\delta": "δ",
    r"\pi": "π",
    r"\mu": "μ",
    r"\Omega": "Ω",
    r"\omega": "ω",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\theta": "θ",
    r"\lambda": "λ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\rho": "ρ",
    r"\phi": "φ",
    r"\epsilon": "ε",
    r"\sum": "∑",
    r"\int": "∫",
    r"\sqrt": "√",
    r"\times": "×",
    r"\cdot": "·",
    r"\div": "÷",
    r"\pm": "±",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\neq": "≠",
    r"\to": "→",
    r"\rightarrow": "→",
    r"\approx": "≈",
    r"\infty": "∞",
    r"\circ": "°",
    "-": "-",
    "+": "+",
    "=": "=",
    "/": "/",
    "(": "(",
    ")": ")",
    "[": "[",
    "]": "]",
    ".": ".",
    ",": ",",
    ":": ":",
    ";": ";",
}


def normalize_math_symbol_label(label: str) -> Optional[str]:
    """Map a MathWriting InkML label to a single canonical symbol key, or None if multi-token expr."""
    s = label.strip()
    if not s:
        return None
    # Strip enclosing braces if single token wrapped like {\Delta} or {x}
    while len(s) >= 2 and s[0] == "{" and s[-1] == "}":
        inner = s[1:-1].strip()
        if "{" in inner or "}" in inner:
            break
        s = inner
    if s in LATEX_SYMBOL_TO_UNICODE:
        return LATEX_SYMBOL_TO_UNICODE[s]
    if len(s) == 1 and not s.isspace():
        return s
    # Support common single-command LaTeX forms like "\Delta" with trailing space
    parts = s.split()
    if len(parts) == 1 and parts[0] in LATEX_SYMBOL_TO_UNICODE:
        return LATEX_SYMBOL_TO_UNICODE[parts[0]]
    return None


def _resample_stroke_polyline(pts: np.ndarray, max_knots: int = 7) -> List[Tuple[float, float]]:
    """Corner-preserving simplification of a normalized polyline to <= `max_knots` crisp knots."""
    return _simplify_polyline_dp(pts, eps=0.016, max_knots=max_knots)


def _clean_and_split_raw_strokes(raw_strokes: Sequence[np.ndarray]) -> List[np.ndarray]:
    """Clean raw 2D strokes and split any anomalous pen-up teleport jumps inside a stroke.

    Guarantees that missed pen-up transitions in raw tablet streams (e.g. CASIA-OLHWDB 2.x
    DiffInk `.h5` or MathWriting InkML) NEVER become stray `DRAW` chords crossing a glyph.
    """
    valid: List[np.ndarray] = []
    for st in raw_strokes:
        arr = np.asarray(st, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
            continue
        xy = arr[:, :2]
        if not np.all(np.isfinite(xy)):
            continue
        valid.append(xy)
    if not valid:
        return []

    all_pts = np.concatenate(valid, axis=0)
    span = all_pts.max(axis=0) - all_pts.min(axis=0)
    char_span = float(max(span[0], span[1], 1e-4))

    cleaned: List[np.ndarray] = []
    for xy in valid:
        if len(xy) < 5:
            cleaned.append(xy)
            continue
        steps = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
        pos_steps = steps[steps > 1e-5]
        if len(pos_steps) < 3:
            cleaned.append(xy)
            continue
        med_step = float(np.median(pos_steps))
        # A genuine teleport jump is both huge relative to character size AND huge vs typical sampling step
        jump_thresh = max(0.45 * char_span, 5.5 * med_step)
        jumps = np.flatnonzero(steps > jump_thresh)
        if len(jumps) == 0:
            cleaned.append(xy)
            continue
        start = 0
        for j in jumps.tolist():
            sub = xy[start : j + 1]
            if len(sub) >= 2:
                cleaned.append(sub)
            start = j + 1
        tail = xy[start:]
        if len(tail) >= 2:
            cleaned.append(tail)
    return cleaned


def _extract_diffink_char_strokes(sub_seq: np.ndarray) -> List[np.ndarray]:
    """Extract top-left (+Y down) strokes from a DiffInk 5D character slice.

    Verifies exact pen-state breaks across `[x, y, p_draw, p_stroke_end, p_char_end]`,
    auto-detects whether stroke-end flags mark the last point of a stroke (standard)
    or first point of the next stroke, flips Y (+Y up -> +Y down), and splits any
    remaining pen-up jumps so ZERO stray chords can cross a character.
    """
    arr = np.asarray(sub_seq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 4 or len(arr) == 0:
        return []
    if not np.all(np.isfinite(arr[:, :2])):
        return []

    # Flip Y (+Y up in DiffInk HDF5 -> top-left +Y down in OpenWriting)
    xy = np.stack([arr[:, 0], -arr[:, 1]], axis=1)
    n = len(xy)
    if n == 1:
        return [xy]

    span = xy.max(axis=0) - xy.min(axis=0)
    char_span = float(max(span[0], span[1], 1e-4))
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    pos_steps = steps[steps > 1e-5]
    med_step = float(np.median(pos_steps)) if len(pos_steps) > 0 else (0.05 * char_span)

    is_stroke_end = arr[:, 3] > 0.5
    if arr.shape[1] >= 5:
        is_stroke_end = is_stroke_end | (arr[:, 4] > 0.5)
    # Also treat explicit pen-up state (p_draw < 0.5 with neither end flag set) as break
    is_pen_up = (arr[:, 2] < 0.5) & (~is_stroke_end)

    strokes: List[np.ndarray] = []
    start = 0
    for i in range(n):
        if is_pen_up[i]:
            if i > start:
                strokes.append(xy[start:i])
            start = i + 1
            continue
        if is_stroke_end[i]:
            # Verify whether a huge jump occurred right BEFORE i (start-of-next-stroke convention)
            # instead of AFTER i (standard end-of-stroke convention)
            jump_before = float(steps[i - 1]) if i > 0 else 0.0
            jump_after = float(steps[i]) if i < n - 1 else 0.0
            if (
                i > start
                and i < n - 1
                and jump_before > max(0.35 * char_span, 3.5 * med_step)
                and jump_after < 0.45 * jump_before
            ):
                strokes.append(xy[start:i])
                start = i
            else:
                strokes.append(xy[start : i + 1])
                start = i + 1
    if start < n:
        strokes.append(xy[start:n])

    return _clean_and_split_raw_strokes(strokes)


def _normalize_raw_strokes_to_prototype(
    raw_strokes: Sequence[np.ndarray],
    *,
    variant_id: int = 0,
    max_knots_per_stroke: int = 7,
    char: Optional[str] = None,
) -> Optional[StrokePrototype]:
    """Convert raw 2D strokes (top-left +Y down) into a normalized StrokePrototype.

    - Preserves true aspect ratio via uniform scaling by `max(w, h)`.
    - NEVER stretches tiny/flat punctuation (`.`, `。`, `，`, `、`, `：`, `；`, `-`, `=`, `'`, `"`)
      to fill `[0, 1]^2`; maps them into their natural proportional footprint near baseline.
    - Splits anomalous pen-up teleport jumps before Bézier fitting.
    """
    valid = _clean_and_split_raw_strokes(raw_strokes)
    if not valid:
        return None
    all_pts = np.concatenate(valid, axis=0)
    if not np.all(np.isfinite(all_pts)):
        return None
    xy_min = all_pts.min(axis=0)
    xy_max = all_pts.max(axis=0)
    span = xy_max - xy_min

    if char is not None and char in _SMALL_PUNCT_TARGET_BOXES:
        tx0, ty0, tx1, ty1 = _SMALL_PUNCT_TARGET_BOXES[char]
        tw = max(tx1 - tx0, 1e-4)
        th = max(ty1 - ty0, 1e-4)
        cx = 0.5 * (tx0 + tx1)
        cy = 0.5 * (ty0 + ty1)
        sx = tw / float(span[0]) if float(span[0]) > 1e-4 else float("inf")
        sy = th / float(span[1]) if float(span[1]) > 1e-4 else float("inf")
        min_s = min(sx, sy)
        scale = float(min_s) if math.isfinite(min_s) else 0.0
        offset_x = cx - 0.5 * float(span[0]) * scale
        offset_y = cy - 0.5 * float(span[1]) * scale
    else:
        max_span = float(max(span[0], span[1], 1e-4))
        target_span = 0.78 if (char is not None and char in _NARROW_CHARS) else 0.84
        scale = target_span / max_span
        offset_x = 0.5 - 0.5 * float(span[0]) * scale
        offset_y = 0.5 - 0.5 * float(span[1]) * scale

    packed: List[Tuple[List[np.ndarray], int, int]] = []
    for st in valid:
        norm = np.empty_like(st, dtype=np.float32)
        norm[:, 0] = np.clip((st[:, 0] - xy_min[0]) * scale + offset_x, 0.03, 0.97)
        norm[:, 1] = np.clip((st[:, 1] - xy_min[1]) * scale + offset_y, 0.03, 0.97)
        knots = _resample_stroke_polyline(norm, max_knots=max_knots_per_stroke)
        if len(knots) < 2:
            continue
        segs = _polyline_to_beziers(knots)
        k_arr = np.asarray(knots, dtype=np.float32)
        mean_x, mean_y = float(k_arr[:, 0].mean()), float(k_arr[:, 1].mean())
        comp_id = (0 if mean_x < 0.5 else 1) + (0 if mean_y < 0.5 else 2)
        chord_len = float(np.linalg.norm(k_arr[-1] - k_arr[0]))
        op = OP_DOT if (len(segs) == 1 and chord_len < 0.095) else OP_DRAW
        packed.append((segs, op, comp_id))
    if not packed:
        return None
    return _pack_strokes(packed, variant_id=variant_id, is_mm_space=False)


def _sample_prototype_points_np(proto: StrokePrototype, samples_per_seg: int = 5) -> np.ndarray:
    """Sample 2D points `[M, 2]` along all segments of a StrokePrototype in `[0, 1]^2`."""
    bez = proto.bezier
    if len(bez) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    t = np.linspace(0.0, 1.0, samples_per_seg, dtype=np.float32)
    u = 1.0 - t
    basis = np.stack([u**3, 3.0 * u**2 * t, 3.0 * u * t**2, t**3], axis=-1)  # [T, 4]
    pts = np.einsum("tc,scd->std", basis, bez).reshape(-1, 2)
    return pts


def _prototype_chamfer_np(proto_a: StrokePrototype, proto_b: StrokePrototype) -> float:
    """Symmetric Chamfer distance between two normalized StrokePrototypes in `[0, 1]^2`."""
    pa = _sample_prototype_points_np(proto_a, samples_per_seg=5)
    pb = _sample_prototype_points_np(proto_b, samples_per_seg=5)
    if len(pa) == 0 or len(pb) == 0:
        return 1.0
    diff = pa[:, None, :] - pb[None, :, :]
    d = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-8)
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def _stroke_count_bounds_for_canonical(canon_strokes: int) -> Tuple[int, int]:
    """Sensible allowed real human stroke count range around canonical stroke count."""
    if canon_strokes <= 1:
        return (1, 2)
    if canon_strokes <= 3:
        return (max(1, canon_strokes - 1), canon_strokes + 2)
    if canon_strokes <= 5:
        return (max(2, int(math.floor(0.50 * canon_strokes))), int(math.ceil(1.35 * canon_strokes)) + 1)
    # Complex multi-stroke Hanzi (6+ strokes): reject degenerate 1-2 stroke cursive scribbles
    return (max(3, int(math.floor(0.55 * canon_strokes))), int(math.ceil(1.35 * canon_strokes)) + 1)


def _prototype_cluster_signature(proto: StrokePrototype) -> np.ndarray:
    """Compact 32-dim descriptor for real human structural variant medoid clustering."""
    bez = proto.bezier  # [S, 4, 2]
    pts = bez.reshape(-1, 2)
    p0 = bez[:, 0, :]
    p3 = bez[:, 3, :]
    chords = p3 - p0
    lengths = np.linalg.norm(chords, axis=-1)
    mid_bend = np.linalg.norm(0.5 * (bez[:, 1, :] + bez[:, 2, :]) - 0.5 * (p0 + p3), axis=-1)
    n_strokes = int(proto.stroke_id.max()) + 1 if len(proto.stroke_id) > 0 else 1
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(mx - mn, 1e-4)
    mean_xy = pts.mean(axis=0)
    dx, dy = pts[:, 0] - mean_xy[0], pts[:, 1] - mean_xy[1]
    slant = float(np.mean(dx * dy))

    # 16 coarse direction/zone histogram bins from gesture_family
    hist16 = np.zeros((16,), dtype=np.float32)
    n_s = max(len(proto.gesture_family), 1)
    for gf in proto.gesture_family:
        hist16[(int(gf) // 6) % 16] += 1.0 / float(n_s)

    stats = np.array(
        [
            math.log1p(n_strokes) * 0.8,
            math.log1p(len(bez)) * 0.5,
            float(span[0] / span[1]),
            float(mean_xy[0]),
            float(mean_xy[1]),
            float(pts[:, 0].std()),
            float(pts[:, 1].std()),
            slant * 4.0,
            float(lengths.mean()),
            float(lengths.std()),
            float(mid_bend.mean()) * 3.0,
            float(chords[:, 0].mean()),
            float(chords[:, 1].mean()),
            float(p0[0, 0]),
            float(p0[0, 1]),
            float(p3[-1, 0]),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(np.concatenate([stats, hist16], axis=0), 0.0)


def _select_k_medoids(protos: Sequence[StrokePrototype], k: int) -> List[StrokePrototype]:
    """Deterministically select up to `k` clean, diverse real human exemplar medoids.

    Trims the wild outlier tail (top 30% farthest samples when `n >= 6`) BEFORE
    picking diverse medoids, so corrupted scribbles or mislabeled samples are NEVER
    selected as structural variants 1..k-1.
    """
    n = len(protos)
    if n == 0 or k <= 0:
        return []
    if n <= k:
        out: List[StrokePrototype] = []
        for v_id, p in enumerate(protos):
            out.append(
                StrokePrototype(
                    bezier=p.bezier.copy(),
                    operation=p.operation.copy(),
                    stroke_id=p.stroke_id.copy(),
                    component_id=p.component_id.copy(),
                    gesture_family=p.gesture_family.copy(),
                    variant_id=v_id,
                    is_mm_space=False,
                )
            )
        return out

    feats = np.stack([_prototype_cluster_signature(p) for p in protos], axis=0)  # [N, 32]
    std = np.maximum(feats.std(axis=0, keepdims=True), 1e-3)
    z = (feats - feats.mean(axis=0, keepdims=True)) / std
    sq = np.sum(z * z, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (z @ z.T), 0.0)

    # Trim extreme outlier tail when population is large enough (keep cleanest 70% core)
    if n >= 6:
        med_dists = np.median(dist2, axis=1)
        keep_n = max(k + 1, int(math.ceil(0.70 * n)))
        inlier_idx = np.argsort(med_dists)[:keep_n]
    else:
        inlier_idx = np.arange(n, dtype=np.int64)

    sub_dist2 = dist2[np.ix_(inlier_idx, inlier_idx)]
    m_in = len(inlier_idx)

    # Seed 0: exact global medoid within clean inlier core
    medoids: List[int] = [int(np.argmin(sub_dist2.sum(axis=1)))]
    # Remaining k-1 seeds: diverse farthest-point sampling strictly inside the clean inlier core
    while len(medoids) < min(k, m_in):
        min_d = sub_dist2[:, medoids].min(axis=1)
        min_d[medoids] = -1.0
        nxt = int(np.argmax(min_d))
        if min_d[nxt] < 0.0:
            break
        medoids.append(nxt)

    # 2 steps of PAM/k-medoids refinement inside clean inlier core
    for _ in range(2):
        assign = np.argmin(sub_dist2[:, medoids], axis=1)
        new_medoids: List[int] = []
        for c_idx in range(len(medoids)):
            members = np.flatnonzero(assign == c_idx)
            if len(members) == 0:
                new_medoids.append(medoids[c_idx])
            else:
                sub = sub_dist2[np.ix_(members, members)]
                best_local = int(np.argmin(sub.sum(axis=1)))
                new_medoids.append(int(members[best_local]))
        medoids = new_medoids

    # Order clusters by decreasing membership count so variant 0 is the most common clean style
    assign = np.argmin(sub_dist2[:, medoids], axis=1)
    counts = [int(np.sum(assign == c)) for c in range(len(medoids))]
    order = sorted(range(len(medoids)), key=lambda c: (-counts[c], medoids[c]))

    selected: List[StrokePrototype] = []
    seen_orig: set[int] = set()
    for c_idx in order:
        # Skip singleton outlier clusters when we have plenty of samples
        if m_in >= 2 * k and counts[c_idx] < 2 and len(selected) >= 1:
            continue
        orig_idx = int(inlier_idx[medoids[c_idx]])
        if orig_idx in seen_orig:
            continue
        seen_orig.add(orig_idx)
        p = protos[orig_idx]
        selected.append(
            StrokePrototype(
                bezier=p.bezier.copy(),
                operation=p.operation.copy(),
                stroke_id=p.stroke_id.copy(),
                component_id=p.component_id.copy(),
                gesture_family=p.gesture_family.copy(),
                variant_id=len(selected),
                is_mm_space=False,
            )
        )
    return selected


def _prototype_geom_complexity(proto: StrokePrototype) -> Tuple[int, float, float, float, float]:
    """Return `(n_strokes, segs_per_stroke, turn_total, tortuosity, overlap_density)` for cursiveness scoring."""
    bez = proto.bezier
    n_seg = int(bez.shape[0])
    if n_seg == 0:
        return 1, 1.0, 0.0, 0.0, 0.0

    sid = proto.stroke_id
    uniq_sids = np.unique(sid)
    n_strokes = max(len(uniq_sids), 1)
    segs_per_stroke = float(n_seg) / float(n_strokes)

    # Sample 5 points per cubic Bézier segment to measure turning angles, arc length, and stroke bboxes
    t = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    u = 1.0 - t
    basis = np.stack([u**3, 3.0 * u**2 * t, 3.0 * u * t**2, t**3], axis=-1)  # [5, 4]
    pts = np.einsum("mc,scd->smd", basis, bez)  # [S, 5, 2]

    diffs = pts[:, 1:, :] - pts[:, :-1, :]  # [S, 4, 2]
    step_lens = np.linalg.norm(diffs, axis=-1)  # [S, 4]
    seg_arc = step_lens.sum(axis=-1)  # [S]
    seg_chord = np.linalg.norm(bez[:, 3, :] - bez[:, 0, :], axis=-1)
    tort = float(np.mean(np.clip(seg_arc / np.maximum(seg_chord, 0.03) - 1.0, 0.0, 3.0)))

    # Accumulate turning angles along each stroke (both intra-segment and across consecutive segments)
    turn_total = 0.0
    stroke_boxes: List[Tuple[float, float, float, float]] = []
    for s_val in uniq_sids.tolist():
        s_idx = np.flatnonzero(sid == s_val)
        if len(s_idx) == 0:
            continue
        s_pts = pts[s_idx].reshape(-1, 2)
        stroke_boxes.append(
            (
                float(s_pts[:, 0].min()),
                float(s_pts[:, 1].min()),
                float(s_pts[:, 0].max()),
                float(s_pts[:, 1].max()),
            )
        )
        vecs = s_pts[1:] - s_pts[:-1]
        lens = np.linalg.norm(vecs, axis=-1)
        valid_v = vecs[lens > 1e-4]
        if len(valid_v) >= 2:
            v_norm = valid_v / np.linalg.norm(valid_v, axis=-1, keepdims=True)
            dots = np.clip(np.sum(v_norm[:-1] * v_norm[1:], axis=-1), -1.0, 1.0)
            turn_total += float(np.sum(np.arccos(dots)))

    # Pairwise stroke bounding-box overlap / tangle density
    n_b = len(stroke_boxes)
    overlap_sum = 0.0
    pair_cnt = 0
    for i in range(n_b):
        ax0, ay0, ax1, ay1 = stroke_boxes[i]
        area_a = max((ax1 - ax0) * (ay1 - ay0), 1e-4)
        for j in range(i + 1, n_b):
            bx0, by0, bx1, by1 = stroke_boxes[j]
            ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
            iy = max(0.0, min(ay1, by1) - max(ay0, by0))
            if ix > 0.0 and iy > 0.0:
                inter = ix * iy
                area_b = max((bx1 - bx0) * (by1 - by0), 1e-4)
                overlap_sum += inter / min(area_a, area_b)
            pair_cnt += 1
    overlap_density = (overlap_sum / float(pair_cnt)) if pair_cnt > 0 else 0.0
    return n_strokes, segs_per_stroke, turn_total, tort, overlap_density


def compute_prototype_cursiveness(
    proto: StrokePrototype,
    canon_proto: Optional[StrokePrototype] = None,
) -> float:
    """Compute deterministic geometric cursiveness score in `[0.0, 1.0]` (`0.0` = clean canonical).

    Measures three physical signatures of cursive / tangled handwriting:
    1. Stroke-count reduction ratio & chained segments-per-stroke excess vs canonical `k=0`
    2. Total turning-angle / curvature & tortuosity excess vs canonical `k=0`
    3. Stroke bounding overlap / tangle density & Chamfer deviation from canonical `k=0`
    """
    if proto.is_mm_space or len(proto.bezier) == 0:
        return 0.0

    # Exact identity check against canonical prototype -> exact 0.0
    if (
        canon_proto is not None
        and proto.bezier.shape == canon_proto.bezier.shape
        and np.allclose(proto.bezier, canon_proto.bezier, atol=1e-4)
    ):
        return 0.0

    n_st, sps, turn, tort, ov = _prototype_geom_complexity(proto)

    if canon_proto is not None and len(canon_proto.bezier) > 0:
        c_st, c_sps, c_turn, c_tort, c_ov = _prototype_geom_complexity(canon_proto)
        # 1. Stroke-count reduction (merging >= 50% of canonical strokes = full cursive 1.0) & chaining excess
        merge_ratio = float(np.clip((c_st - n_st) / max(0.50 * float(c_st), 1.0), 0.0, 1.0))
        chain_excess = float(np.clip((sps - max(c_sps, 1.15)) / 1.5, 0.0, 1.0))
        # 2. Turning angle & tortuosity excess (cursive loops, hooks, flourishes)
        turn_scale = max(c_turn, float(c_st) * 0.75, 1.2)
        turn_excess = float(np.clip((turn - c_turn) / (1.1 * turn_scale), 0.0, 1.0))
        tort_excess = float(np.clip((tort - c_tort) / 0.45, 0.0, 1.0))
        # 3. Bounding overlap / tangle density & Chamfer drift from canonical
        ov_excess = float(np.clip((ov - c_ov) / 0.40, 0.0, 1.0))
        chamfer = _prototype_chamfer_np(proto, canon_proto)
        dev_score = float(np.clip((chamfer - 0.025) / 0.18, 0.0, 1.0))

        raw = (
            0.30 * merge_ratio
            + 0.18 * chain_excess
            + 0.22 * turn_excess
            + 0.10 * tort_excess
            + 0.10 * ov_excess
            + 0.10 * dev_score
        )
        return float(np.clip(raw, 0.0, 1.0))

    # Fallback when no canonical baseline exists: absolute geometric cursiveness cues
    chain_abs = float(np.clip((sps - 1.5) / 3.5, 0.0, 1.0))
    turn_abs = float(np.clip((turn / max(float(n_st), 1.0) - 1.0) / 3.5, 0.0, 1.0))
    tort_abs = float(np.clip(tort / 0.70, 0.0, 1.0))
    ov_abs = float(np.clip(ov / 0.60, 0.0, 1.0))
    return float(np.clip(0.35 * chain_abs + 0.30 * turn_abs + 0.20 * tort_abs + 0.15 * ov_abs, 0.0, 1.0))


def compute_prototype_aesthetic_quality(
    proto: StrokePrototype,
    canon_proto: Optional[StrokePrototype] = None,
    *,
    char: Optional[str] = None,
) -> float:
    """Compute deterministic per-variant aesthetic quality score in `[0.0, 1.0]` (`1.0` = fluent & balanced).

    Combines four geometric penmanship cues:
    1. **Stroke smoothness**: low medium-angle polygonal kinkiness (`14°–48°`) & low jerk/curvature oscillation
       (preserving genuine calligraphic corners `> 48°` without penalty!).
    2. **Radical & structural cohesion**: penalizes fragmented/disconnected floating strokes, extreme
       bounding-box tangle, or collapsed stroke count vs canonical `k=0`.
    3. **Non-degenerate aspect & proportion**: penalizes squashed/slivered or tiny degenerate boxes
       relative to expected character aspect (respecting naturally narrow chars & tiny punctuation).
    4. **Recognizable canonical fidelity**: bounded Chamfer deviation from canonical skeleton.
    """
    if proto.is_mm_space or len(proto.bezier) == 0:
        return 1.0
    if char is not None and char in _CURATED_ONLY_SYMBOLS:
        return 0.98

    bez = proto.bezier
    sid = proto.stroke_id
    n_seg = len(bez)
    if not np.all(np.isfinite(bez)):
        return 0.0

    # 1. Stroke smoothness: measure interior polygonal kinks (14°..48°), excess sharp corners
    # (penalizing diamond/polygon closed loops & angular curved digits like `0`/`6`/`8`/`9` while
    # preserving 1-2 genuine calligraphic corners >48° on open strokes like 横折/竖勾!), & jerk.
    kink_penalties: List[float] = []
    jerk_penalties: List[float] = []
    sharp_corners_per_stroke: Dict[int, int] = {}
    closed_loop_strokes: set[int] = set()
    is_curved_symbol = char is not None and char in _SMOOTH_CURATED_GLYPHS
    for s_val in np.unique(sid).tolist():
        s_idx = np.flatnonzero(sid == s_val)
        if len(s_idx) >= 3:
            s_pts = bez[s_idx].reshape(-1, 2)
            s_span = float((s_pts.max(axis=0) - s_pts.min(axis=0)).max())
            if s_span > 0.15 and float(np.linalg.norm(bez[s_idx[-1], 3] - bez[s_idx[0], 0])) <= 0.28 * s_span:
                closed_loop_strokes.add(int(s_val))

    for i in range(n_seg):
        p0, p1, p2, p3 = bez[i]
        chord = p3 - p0
        c_len = float(np.linalg.norm(chord))
        if c_len > 0.05:
            d2_a = p2 - 2.0 * p1 + p0
            d2_b = p3 - 2.0 * p2 + p1
            d3 = d2_b - d2_a
            jerk_ratio = float(np.linalg.norm(d3)) / max(c_len, 0.08)
            jerk_penalties.append(float(np.clip((jerk_ratio - 0.85) / 1.8, 0.0, 1.0)))
        s_cur = int(sid[i])
        if i + 1 < n_seg and s_cur == int(sid[i + 1]):
            t_out = bez[i, 3] - bez[i, 2]
            t_in = bez[i + 1, 1] - bez[i + 1, 0]
            l_out = float(np.linalg.norm(t_out))
            l_in = float(np.linalg.norm(t_in))
            if l_out > 1e-4 and l_in > 1e-4:
                cos_a = float(np.clip(np.dot(t_out, t_in) / (l_out * l_in), -1.0, 1.0))
                ang_deg = math.degrees(math.acos(cos_a))
                if s_cur in closed_loop_strokes or (is_curved_symbol and char not in ("2", "3", "5")):
                    # Curved digits & closed loops (`0`, `6`, `8`, `9`, `o`, `s`, `Ω`) must flow smoothly!
                    if ang_deg > 20.0:
                        kink_penalties.append(float(np.clip((ang_deg - 20.0) / 48.0, 0.0, 1.0)))
                    else:
                        kink_penalties.append(0.0)
                elif 14.0 < ang_deg <= 48.0:
                    kink_penalties.append(float(np.clip((ang_deg - 14.0) / 34.0, 0.0, 1.0)))
                elif ang_deg > 48.0:
                    sharp_corners_per_stroke[s_cur] = sharp_corners_per_stroke.get(s_cur, 0) + 1
                    kink_penalties.append(0.0)
                else:
                    kink_penalties.append(0.0)
    excess_corners = sum(max(0, cnt - 2) for cnt in sharp_corners_per_stroke.values())
    corner_bad = float(np.clip(0.22 * float(excess_corners), 0.0, 0.70))
    kink_bad = float(np.mean(kink_penalties)) if kink_penalties else 0.0
    jerk_bad = float(np.mean(jerk_penalties)) if jerk_penalties else 0.0
    smoothness = float(np.clip(1.0 - 0.62 * kink_bad - 0.30 * jerk_bad - 0.35 * corner_bad, 0.0, 1.0))

    # 2. Structural & radical cohesion: stroke-count integrity, nearest-stroke distance, & tangle
    n_st, _, _, _, ov = _prototype_geom_complexity(proto)
    uniq_sids = np.unique(sid)
    stroke_centroids = []
    for s_val in uniq_sids.tolist():
        s_pts = bez[sid == s_val].reshape(-1, 2)
        stroke_centroids.append(s_pts.mean(axis=0))
    frag_bad = 0.0
    if len(stroke_centroids) >= 2:
        sc_arr = np.stack(stroke_centroids, axis=0)
        dmat = np.linalg.norm(sc_arr[:, None, :] - sc_arr[None, :, :], axis=-1)
        np.fill_diagonal(dmat, 1e6)
        max_nn = float(dmat.min(axis=-1).max())
        frag_bad = float(np.clip((max_nn - 0.48) / 0.30, 0.0, 1.0))

    collapse_bad = 0.0
    tangle_bad = float(np.clip((ov - 0.38) / 0.45, 0.0, 1.0))
    if canon_proto is not None and len(canon_proto.bezier) > 0:
        c_st = max(len(np.unique(canon_proto.stroke_id)), 1)
        if c_st >= 3:
            ratio = float(n_st) / float(c_st)
            if ratio < 0.65:
                collapse_bad = float(np.clip((0.65 - ratio) / 0.45, 0.0, 1.0))
            elif ratio > 1.55:
                collapse_bad = float(np.clip((ratio - 1.55) / 0.85, 0.0, 1.0))
        elif c_st == 1 and n_st >= 2 and char is not None and char in _SMOOTH_CURATED_GLYPHS:
            collapse_bad = 0.85
    cohesion = float(np.clip(1.0 - 0.45 * collapse_bad - 0.30 * tangle_bad - 0.25 * frag_bad, 0.0, 1.0))

    # 3. Non-degenerate aspect & balanced footprint utilization
    pts = _sample_prototype_points_np(proto, samples_per_seg=4)
    span = pts.max(axis=0) - pts.min(axis=0)
    w = max(float(span[0]), 1e-4)
    h = max(float(span[1]), 1e-4)
    ar = w / h
    aspect_bad = 0.0
    if char is not None and char in _TINY_PUNCT_CHARS:
        aspect_bad = 0.0
    elif canon_proto is not None and len(canon_proto.bezier) > 0:
        c_pts = _sample_prototype_points_np(canon_proto, samples_per_seg=4)
        c_span = c_pts.max(axis=0) - c_pts.min(axis=0)
        c_ar = max(float(c_span[0]), 0.05) / max(float(c_span[1]), 0.05)
        log_ar_err = abs(math.log(max(ar, 0.08) / max(c_ar, 0.08)))
        aspect_bad = float(np.clip((log_ar_err - 0.24) / 0.65, 0.0, 1.0))
    else:
        if char is None or char not in _NARROW_CHARS:
            if ar < 0.35 or ar > 2.6:
                aspect_bad = 0.70
    size_bad = 0.0
    if char is None or (char not in _TINY_PUNCT_CHARS and char not in _NARROW_CHARS):
        if max(w, h) < 0.42:
            size_bad = float(np.clip((0.42 - max(w, h)) / 0.30, 0.0, 1.0))
    proportion = float(np.clip(1.0 - 0.68 * aspect_bad - 0.32 * size_bad, 0.0, 1.0))

    # 4. Canonical structural fidelity
    fidelity = 0.92
    if canon_proto is not None and len(canon_proto.bezier) > 0:
        if bez.shape == canon_proto.bezier.shape and np.allclose(bez, canon_proto.bezier, atol=1e-4):
            fidelity = 1.0
        else:
            chamfer = _prototype_chamfer_np(proto, canon_proto)
            fidelity = float(np.clip(1.0 - max(0.0, chamfer - 0.04) / 0.16, 0.0, 1.0))

    score = 0.38 * smoothness + 0.24 * cohesion + 0.18 * proportion + 0.20 * fidelity
    return float(np.clip(score, 0.0, 1.0))


class StrokeBank:
    """Population of valid structural variants V_c = {G_{c,1}, ..., G_{c,K}}.

    Supports:
    - Real MakeMeAHanzi `graphics.txt` (9,500+ Chinese characters) + optional `dictionary.txt`
    - Real CASIA-OLHWDB 1.x `.pot` & 2.x DiffInk `.h5` multi-writer human variant clusters
    - Real MathWriting `.tgz` / `.inkml` handwritten math symbols, Greek letters, digits, Latin
    - Fast `.npz` cache save/load & compact offline built-in fallback
    """

    def __init__(self, num_variants: int = 4) -> None:
        self.num_variants = max(1, int(num_variants))
        self._builtin_polylines = _build_builtin_glyph_strokes()
        self._cache: Dict[str, List[StrokePrototype]] = {}
        self._real_clusters: Dict[str, List[StrokePrototype]] = {}
        self._makemeahanzi_chars: set[str] = set()
        self._casia_chars: set[str] = set()
        self._mathwriting_symbols: set[str] = set()
        self._canonical_proto_cache: Dict[str, StrokePrototype] = {}
        self._cursiveness_cache: Dict[str, List[float]] = {}
        self._aesthetic_cache: Dict[str, List[float]] = {}

    def _get_canonical_prototype(self, char: str) -> Optional[StrokePrototype]:
        """Build/cache smooth calligraphic canonical variant-0 prototype from MakeMeAHanzi or built-in."""
        if char in self._canonical_proto_cache:
            return self._canonical_proto_cache[char]
        poly = self._builtin_polylines.get(char)
        if poly is None:
            return None
        packed = _apply_structural_variant(poly, 0, char=char)
        proto = _pack_strokes(packed, variant_id=0, is_mm_space=False)
        if char not in _CURATED_ONLY_SYMBOLS and char not in _SMOOTH_CURATED_GLYPHS:
            proto = refit_prototype_smooth_calligraphic(proto, char=char)
            proto = _apply_chinese_calligraphic_aesthetics(proto, char)
        proto.cursiveness_score = 0.0
        proto.aesthetic_quality = compute_prototype_aesthetic_quality(proto, proto, char=char)
        self._canonical_proto_cache[char] = proto
        return proto

    def _is_clean_real_prototype(
        self,
        char: str,
        proto: StrokePrototype,
        *,
        strict_chamfer: bool = False,
    ) -> bool:
        """Audit a candidate real-data prototype for stroke-count, aspect, and shape sanity."""
        if char in _CURATED_ONLY_SYMBOLS:
            return False
        if proto.bezier.ndim != 3 or len(proto.bezier) == 0:
            return False
        if not np.all(np.isfinite(proto.bezier)):
            return False

        pts = proto.bezier.reshape(-1, 2)
        mn, mx = pts.min(axis=0), pts.max(axis=0)
        span_x = float(mx[0] - mn[0])
        span_y = float(mx[1] - mn[1])
        max_span = max(span_x, span_y)
        if max_span < 0.08:
            return False

        # Reject stray full-box diagonal jump chords (> 1.15 in [0, 1]^2)
        chords = np.linalg.norm(proto.bezier[:, 3] - proto.bezier[:, 0], axis=-1)
        if float(chords.max()) > 1.15:
            return False

        n_strokes = int(proto.stroke_id.max()) + 1 if len(proto.stroke_id) > 0 else 1
        canon_poly = self._builtin_polylines.get(char)
        if canon_poly is not None:
            canon_n = len(canon_poly)
            min_st, max_st = _stroke_count_bounds_for_canonical(canon_n)
            if n_strokes < min_st or n_strokes > max_st:
                return False

            canon_proto = self._get_canonical_prototype(char)
            if canon_proto is not None:
                c_pts = canon_proto.bezier.reshape(-1, 2)
                c_span = c_pts.max(axis=0) - c_pts.min(axis=0)
                c_min_span = float(min(c_span[0], c_span[1]))
                # Reject collapsed line-like distortion if canonical glyph is 2D
                if c_min_span > 0.30 and min(span_x, span_y) < 0.12:
                    return False

                if strict_chamfer:
                    chamfer = _prototype_chamfer_np(proto, canon_proto)
                    thresh = 0.16 if char in _CURATED_PRIORITY_SYMBOLS else 0.24
                    if chamfer > thresh:
                        return False
        return True

    def stats(self) -> Dict[str, int]:
        """Return inventory counts of loaded real datasets & clusters."""
        return {
            "num_variants": self.num_variants,
            "builtin_and_canonical_chars": len(self._builtin_polylines),
            "makemeahanzi_chars": len(self._makemeahanzi_chars),
            "real_cluster_chars": len(self._real_clusters),
            "real_cluster_variants": sum(len(v) for v in self._real_clusters.values()),
            "casia_clustered_chars": len(self._casia_chars),
            "mathwriting_clustered_symbols": len(self._mathwriting_symbols),
        }

    def has_real_variants(self, char: str) -> bool:
        return char in self._real_clusters and len(self._real_clusters[char]) > 0

    def register_real_cluster(
        self,
        char: str,
        prototypes: Sequence[StrokePrototype],
        *,
        source: str = "real",
    ) -> None:
        """Register aligned real-trajectory cluster exemplars for a character."""
        reindexed: List[StrokePrototype] = []
        for idx, proto in enumerate(prototypes[: self.num_variants]):
            reindexed.append(
                StrokePrototype(
                    bezier=proto.bezier.astype(np.float32, copy=False),
                    operation=proto.operation.astype(np.uint8, copy=False),
                    stroke_id=proto.stroke_id.astype(np.int32, copy=False),
                    component_id=proto.component_id.astype(np.int32, copy=False),
                    gesture_family=proto.gesture_family.astype(np.int32, copy=False),
                    variant_id=idx,
                    is_mm_space=False,
                )
            )
        if reindexed:
            self._real_clusters[char] = reindexed
            self._cache.pop(char, None)
            self._cursiveness_cache.pop(char, None)
            self._aesthetic_cache.pop(char, None)
            if source == "casia":
                self._casia_chars.add(char)
            elif source == "mathwriting":
                self._mathwriting_symbols.add(char)

    def load_makemeahanzi(
        self,
        graphics_jsonl_path: str | Path,
        max_chars: Optional[int] = None,
    ) -> int:
        """Load MakeMeAHanzi `graphics.txt` (file or directory) into canonical stroke polylines."""
        path = Path(graphics_jsonl_path)
        if path.is_dir():
            cand = path / "graphics.txt"
            if not cand.exists():
                matches = sorted(path.rglob("graphics.txt"))
                if not matches:
                    raise FileNotFoundError(f"No graphics.txt found under {path}")
                cand = matches[0]
            path = cand

        loaded = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ch = rec.get("character")
                medians = rec.get("medians")
                if not ch or not medians:
                    continue
                polylines: List[List[Tuple[float, float]]] = []
                for med in medians:
                    if len(med) < 2:
                        continue
                    # MakeMeAHanzi y is Cartesian up in [-124, 900]; flip to top-left +Y down
                    # while preserving exact em-square proportions & simplifying dense SVG knots
                    raw_arr = np.asarray(
                        [
                            [
                                float(np.clip(pt[0] / 1024.0, 0.04, 0.96)),
                                float(np.clip((900.0 - pt[1]) / 1024.0, 0.04, 0.96)),
                            ]
                            for pt in med
                        ],
                        dtype=np.float32,
                    )
                    pts = _simplify_polyline_dp(raw_arr, eps=0.018, max_knots=6)
                    if len(pts) >= 2:
                        polylines.append(pts)
                if polylines:
                    self._builtin_polylines[ch] = polylines
                    self._makemeahanzi_chars.add(ch)
                    self._cache.pop(ch, None)
                    self._canonical_proto_cache.pop(ch, None)
                    self._cursiveness_cache.pop(ch, None)
                    self._aesthetic_cache.pop(ch, None)
                    loaded += 1
                    if max_chars is not None and loaded >= max_chars:
                        break
        return loaded

    def load_casia_olhwdb_clusters(
        self,
        source_path: str | Path,
        *,
        max_samples: Optional[int] = None,
        max_per_char: int = 32,
        num_clusters: Optional[int] = None,
        writer_filter: Optional[set[str]] = None,
    ) -> int:
        """Cluster real CASIA-OLHWDB 1.x (.pot) and/or 2.x DiffInk (.h5) trajectories into K variants/char.

        Verifies DiffInk pen-state breaks & +Y-down orientation, skips curated-only punctuation,
        and filters out degenerate 1-stroke or wildly distorted clusters before inlier-trimmed
        k-medoid clustering.
        """
        from openwriting.data.casia_loader import iter_diffink_h5_lines, iter_pot_file

        root = Path(source_path)
        if not root.exists():
            raise FileNotFoundError(f"CASIA source path not found: {root}")

        k_target = int(num_clusters) if num_clusters is not None else self.num_variants
        buckets: Dict[str, List[StrokePrototype]] = {}
        seen_total = 0

        def _ingest_char(ch: str, strokes_xy: Sequence[np.ndarray], wid: Optional[str]) -> bool:
            nonlocal seen_total
            if not ch or len(ch) != 1 or ch.isspace():
                return True
            if ch in _CURATED_ONLY_SYMBOLS:
                return True
            if writer_filter is not None and wid not in writer_filter:
                return True
            bucket = buckets.setdefault(ch, [])
            if len(bucket) >= max_per_char:
                return True
            proto = _normalize_raw_strokes_to_prototype(strokes_xy, variant_id=len(bucket), char=ch)
            if proto is not None and self._is_clean_real_prototype(ch, proto, strict_chamfer=False):
                bucket.append(proto)
                seen_total += 1
            if max_samples is not None and seen_total >= max_samples:
                return False
            return True

        pot_files: List[Path] = []
        h5_files: List[Path] = []
        if root.is_file():
            if root.suffix.lower() == ".pot":
                pot_files = [root]
            elif root.suffix.lower() in (".h5", ".hdf5"):
                h5_files = [root]
        else:
            pot_files = sorted(root.rglob("*.pot"))
            all_h5 = sorted(list(root.rglob("*.h5")) + list(root.rglob("*.hdf5")))
            # Prefer training HDF5s over val.h5 when both exist so cluster bank stays strictly train-only
            train_h5 = [p for p in all_h5 if "train" in p.name.lower()]
            # Prioritize train_original.h5 first if present (real unmodified trajectories)
            train_h5.sort(key=lambda p: (0 if "original" in p.name.lower() else 1, str(p)))
            h5_files = train_h5 if train_h5 else all_h5

        keep_going = True
        for pf in pot_files:
            if not keep_going:
                break
            for sample in iter_pot_file(pf):
                if not _ingest_char(sample.tag, sample.strokes, sample.writer_id):
                    keep_going = False
                    break

        for hf in h5_files:
            if not keep_going:
                break
            try:
                for line in iter_diffink_h5_lines(hf):
                    if writer_filter is not None and line.writer_id not in writer_filter:
                        continue
                    n_chars = min(len(line.text), len(line.char_points_idx))
                    prev = 0
                    for idx in range(n_chars):
                        end = int(line.char_points_idx[idx])
                        if end > prev and end <= len(line.point_seq):
                            xy_list = _extract_diffink_char_strokes(line.point_seq[prev:end])
                            if xy_list:
                                if not _ingest_char(line.text[idx], xy_list, line.writer_id):
                                    keep_going = False
                                    break
                        prev = end
                    if not keep_going:
                        break
            except ImportError:
                break

        clustered_chars = 0
        for ch, protos in buckets.items():
            if not protos:
                continue
            # When plenty of real samples exist alongside a MakeMeAHanzi canonical skeleton,
            # reject wild shape outliers before k-medoid selection
            filtered = protos
            if len(protos) >= 6 and (ch in self._makemeahanzi_chars or ch in _CURATED_PRIORITY_SYMBOLS):
                vetted = [p for p in protos if self._is_clean_real_prototype(ch, p, strict_chamfer=True)]
                if len(vetted) >= 2:
                    filtered = vetted
            medoids = _select_k_medoids(filtered, k_target)
            if medoids:
                self.register_real_cluster(ch, medoids, source="casia")
                clustered_chars += 1
        return clustered_chars

    def load_mathwriting_symbols(
        self,
        source_path: str | Path,
        *,
        max_samples: Optional[int] = None,
        max_per_symbol: int = 32,
        num_clusters: Optional[int] = None,
        split_prefix: Optional[str] = None,
    ) -> int:
        """Cluster real MathWriting (.tgz or .inkml dir/file) single symbols into K variants/symbol.

        Skips curated-only punctuation (so `.` never stretches into `/`), preserves true
        aspect ratios for narrow symbols (`1, l, i`), and filters noisy outliers.
        """
        from openwriting.data.mathwriting_loader import (
            iter_mathwriting_dir,
            iter_mathwriting_tgz,
            parse_inkml_file,
        )

        root = Path(source_path)
        if not root.exists():
            raise FileNotFoundError(f"MathWriting source path not found: {root}")

        k_target = int(num_clusters) if num_clusters is not None else self.num_variants
        buckets: Dict[str, List[StrokePrototype]] = {}
        seen_total = 0

        if root.is_file() and root.name.endswith((".tgz", ".tar.gz")):
            stream = iter_mathwriting_tgz(root, split_prefix=split_prefix)
        elif root.is_file() and root.suffix.lower() == ".inkml":
            stream = iter([parse_inkml_file(root)])
        else:
            # Prefer MathWriting's dedicated `symbols/` directory (6,423 single real symbols) if extracted
            sym_dirs = sorted([d for d in root.rglob("symbols") if d.is_dir()])
            if sym_dirs:
                stream = iter_mathwriting_dir(sym_dirs[0])
            else:
                tgz_candidates = sorted(root.rglob("*.tgz"))
                inkml_candidates = list(root.rglob("*.inkml"))
                if inkml_candidates:
                    stream = iter_mathwriting_dir(root)
                elif tgz_candidates:
                    stream = iter_mathwriting_tgz(tgz_candidates[0], split_prefix=split_prefix or "symbols")
                else:
                    return 0

        for sample in stream:
            sym = normalize_math_symbol_label(sample.normalized_label or sample.label)
            if sym is None or sym in _CURATED_ONLY_SYMBOLS:
                continue
            bucket = buckets.setdefault(sym, [])
            if len(bucket) >= max_per_symbol:
                continue
            xy_list = [tr.xy for tr in sample.traces if len(tr.xy) > 0]
            proto = _normalize_raw_strokes_to_prototype(xy_list, variant_id=len(bucket), char=sym)
            if proto is not None:
                bucket.append(proto)
                seen_total += 1
                if max_samples is not None and seen_total >= max_samples:
                    break

        clustered_syms = 0
        for sym, protos in buckets.items():
            if not protos:
                continue
            filtered = protos
            if len(protos) >= 4 and sym in _CURATED_PRIORITY_SYMBOLS:
                vetted = [p for p in protos if self._is_clean_real_prototype(sym, p, strict_chamfer=True)]
                if len(vetted) >= 1:
                    filtered = vetted
            medoids = _select_k_medoids(filtered, k_target)
            if medoids:
                self.register_real_cluster(sym, medoids, source="mathwriting")
                clustered_syms += 1
        return clustered_syms

    def save_cache(self, path: str | Path) -> Path:
        """Save loaded MakeMeAHanzi canonical polylines + real CASIA/MathWriting clusters to .npz."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Pack all real cluster prototypes into contiguous flat arrays + JSON index (allow_pickle=False)
        cluster_index: Dict[str, List[Dict[str, Any]]] = {}
        all_bez: List[np.ndarray] = []
        all_op: List[np.ndarray] = []
        all_sid: List[np.ndarray] = []
        all_cid: List[np.ndarray] = []
        all_gf: List[np.ndarray] = []
        offset = 0

        for ch, protos in self._real_clusters.items():
            entries = []
            for p in protos:
                n = int(p.bezier.shape[0])
                all_bez.append(p.bezier.astype(np.float32))
                all_op.append(p.operation.astype(np.uint8))
                all_sid.append(p.stroke_id.astype(np.int32))
                all_cid.append(p.component_id.astype(np.int32))
                all_gf.append(p.gesture_family.astype(np.int32))
                entries.append({"start": offset, "end": offset + n, "variant_id": int(p.variant_id)})
                offset += n
            cluster_index[ch] = entries

        mmh_polylines = {
            ch: self._builtin_polylines[ch]
            for ch in self._makemeahanzi_chars
            if ch in self._builtin_polylines
        }
        meta = {
            "num_variants": self.num_variants,
            "casia_chars": sorted(self._casia_chars),
            "mathwriting_symbols": sorted(self._mathwriting_symbols),
            "cluster_index": cluster_index,
        }

        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                bezier=np.concatenate(all_bez, axis=0) if all_bez else np.zeros((0, 4, 2), dtype=np.float32),
                operation=np.concatenate(all_op, axis=0) if all_op else np.zeros((0,), dtype=np.uint8),
                stroke_id=np.concatenate(all_sid, axis=0) if all_sid else np.zeros((0,), dtype=np.int32),
                component_id=np.concatenate(all_cid, axis=0) if all_cid else np.zeros((0,), dtype=np.int32),
                gesture_family=np.concatenate(all_gf, axis=0) if all_gf else np.zeros((0,), dtype=np.int32),
                meta_json=np.array(json.dumps(meta, ensure_ascii=False), dtype=np.str_),
                mmh_json=np.array(json.dumps(mmh_polylines, ensure_ascii=False), dtype=np.str_),
            )
        tmp.replace(target)
        return target

    def load_cache(self, path: str | Path) -> Dict[str, int]:
        """Load cached MakeMeAHanzi polylines + real CASIA/MathWriting clusters from .npz."""
        with np.load(Path(path), allow_pickle=False) as arc:
            meta = json.loads(str(arc["meta_json"].item()))
            mmh = json.loads(str(arc["mmh_json"].item()))
            bezier = arc["bezier"]
            operation = arc["operation"]
            stroke_id = arc["stroke_id"]
            component_id = arc["component_id"]
            gesture_family = arc["gesture_family"]

        for ch, polys in mmh.items():
            simplified_polys: List[List[Tuple[float, float]]] = []
            for st in polys:
                if len(st) < 2:
                    continue
                arr = np.asarray(st, dtype=np.float32)
                s_pts = _simplify_polyline_dp(arr, eps=0.018, max_knots=6) if len(arr) > 6 else [(float(p[0]), float(p[1])) for p in arr]
                if len(s_pts) >= 2:
                    simplified_polys.append(s_pts)
            if simplified_polys:
                self._builtin_polylines[ch] = simplified_polys
                self._makemeahanzi_chars.add(ch)
                self._cache.pop(ch, None)
                self._canonical_proto_cache.pop(ch, None)
                self._cursiveness_cache.pop(ch, None)
                self._aesthetic_cache.pop(ch, None)

        casia_set = set(meta.get("casia_chars", []))
        mw_set = set(meta.get("mathwriting_symbols", []))
        for ch, entries in meta.get("cluster_index", {}).items():
            if ch in _CURATED_ONLY_SYMBOLS:
                continue
            protos: List[StrokePrototype] = []
            for e in entries:
                s, t = int(e["start"]), int(e["end"])
                protos.append(
                    StrokePrototype(
                        bezier=bezier[s:t].astype(np.float32, copy=True),
                        operation=operation[s:t].astype(np.uint8, copy=True),
                        stroke_id=stroke_id[s:t].astype(np.int32, copy=True),
                        component_id=component_id[s:t].astype(np.int32, copy=True),
                        gesture_family=gesture_family[s:t].astype(np.int32, copy=True),
                        variant_id=int(e.get("variant_id", len(protos))),
                        is_mm_space=False,
                    )
                )
            src = "casia" if ch in casia_set else ("mathwriting" if ch in mw_set else "real")
            self.register_real_cluster(ch, protos, source=src)
        return self.stats()

    @classmethod
    def from_real_datasets(
        cls,
        *,
        num_variants: int = 4,
        makemeahanzi_path: Optional[str | Path] = None,
        casia_path: Optional[str | Path] = None,
        mathwriting_path: Optional[str | Path] = None,
        cache_path: Optional[str | Path] = None,
        max_casia_samples: Optional[int] = 60000,
        max_mathwriting_samples: Optional[int] = 20000,
        writer_filter: Optional[set[str]] = None,
        rebuild_cache: bool = False,
    ) -> "StrokeBank":
        """Build or load a StrokeBank backed by real MakeMeAHanzi, CASIA-OLHWDB, and MathWriting data.

        Gracefully falls back to compact built-in prototypes whenever real paths are None or absent.
        """
        bank = cls(num_variants=num_variants)
        if cache_path is not None and Path(cache_path).exists() and not rebuild_cache:
            bank.load_cache(cache_path)
            return bank

        loaded_any = False
        if makemeahanzi_path is not None and Path(makemeahanzi_path).exists():
            bank.load_makemeahanzi(makemeahanzi_path)
            loaded_any = True
        if casia_path is not None and Path(casia_path).exists():
            bank.load_casia_olhwdb_clusters(
                casia_path,
                max_samples=max_casia_samples,
                writer_filter=writer_filter,
            )
            loaded_any = True
        if mathwriting_path is not None and Path(mathwriting_path).exists():
            bank.load_mathwriting_symbols(
                mathwriting_path,
                max_samples=max_mathwriting_samples,
            )
            loaded_any = True

        if loaded_any and cache_path is not None:
            bank.save_cache(cache_path)
        return bank

    def get_variants(self, text: str) -> List[StrokePrototype]:
        """Return K clean, topology-verified structural variants V_c = {G_{c,1}, ..., G_{c,K}}."""
        key = text.strip()
        if not key:
            key = "-"
        if key in self._cache:
            return self._cache[key]

        # If multi-character token (e.g. "1.25" or "Δx" in a single node), tile sub-glyphs horizontally
        if len(key) > 1 and key not in self._builtin_polylines and key not in self._real_clusters:
            return self._compose_multi_char_variants(key)

        base_poly = self._builtin_polylines.get(key)
        if base_poly is None:
            # Handle uppercase fallback to lowercase or vice versa, else CJK/generic deterministic
            if key.lower() in self._builtin_polylines:
                base_poly = self._builtin_polylines[key.lower()]
            elif key.upper() in self._builtin_polylines:
                base_poly = self._builtin_polylines[key.upper()]
            else:
                base_poly = _deterministic_cjk_fallback(key[0])

        variants: List[StrokePrototype] = []
        if key in _CURATED_ONLY_SYMBOLS:
            # Punctuation & math operators ALWAYS come from crisp curated prototypes
            pass
        elif key in _CURATED_PRIORITY_SYMBOLS:
            # Digits, Latin, Greek: guarantee silky-smooth curated canonical prototype in variant 0,
            # refit MathWriting clusters with corner-preserving B-splines, and admit ONLY high-aesthetic
            # variants (rejecting diamond/polygon/broken 2-piece digits like `0`/`6`/`8`!).
            canon_proto = self._get_canonical_prototype(key)
            if canon_proto is None:
                packed0 = _apply_structural_variant(base_poly, 0, char=key)
                canon_proto = _pack_strokes(packed0, variant_id=0, is_mm_space=False)
            variants.append(
                StrokePrototype(
                    bezier=canon_proto.bezier.copy(),
                    operation=canon_proto.operation.copy(),
                    stroke_id=canon_proto.stroke_id.copy(),
                    component_id=canon_proto.component_id.copy(),
                    gesture_family=canon_proto.gesture_family.copy(),
                    variant_id=0,
                    is_mm_space=False,
                    cursiveness_score=0.0,
                    aesthetic_quality=float(canon_proto.aesthetic_quality),
                )
            )
            min_priority_aes = 0.88 if key in _SMOOTH_CURATED_GLYPHS else 0.56
            if key in self._real_clusters:
                for proto in self._real_clusters[key]:
                    if len(variants) >= self.num_variants:
                        break
                    if self._is_clean_real_prototype(key, proto, strict_chamfer=True):
                        smooth_p = refit_prototype_smooth_calligraphic(proto, char=key)
                        aes_p = compute_prototype_aesthetic_quality(smooth_p, canon_proto, char=key)
                        # Curved digits/Greek (`0/6/8/9/o/s/Ω`) must also preserve canonical stroke count
                        st_ok = True
                        if key in _SMOOTH_CURATED_GLYPHS:
                            c_st_n = max(len(np.unique(canon_proto.stroke_id)), 1)
                            p_st_n = max(len(np.unique(smooth_p.stroke_id)), 1)
                            st_ok = (p_st_n == c_st_n)
                        if st_ok and aes_p >= min_priority_aes:
                            smooth_p.variant_id = len(variants)
                            smooth_p.aesthetic_quality = float(aes_p)
                            variants.append(smooth_p)
        elif key in self._real_clusters:
            # Chinese & general characters: vet real CASIA clusters, apply on-the-fly corner-preserving
            # cubic B-spline refitting (100% compatible with existing stroke_bank_real.npz!), compute
            # both geometric cursiveness_score & aesthetic_quality, and sort neat -> cursive.
            use_strict = key in self._makemeahanzi_chars
            canon_proto = self._get_canonical_prototype(key)
            c_st_n = max(len(np.unique(canon_proto.stroke_id)), 1) if canon_proto is not None else 0
            vetted_real: List[Tuple[float, float, StrokePrototype]] = []
            for proto in self._real_clusters[key]:
                if self._is_clean_real_prototype(key, proto, strict_chamfer=use_strict):
                    smooth_p = refit_prototype_smooth_calligraphic(proto, char=key)
                    c_score = compute_prototype_cursiveness(smooth_p, canon_proto)
                    aes_score = compute_prototype_aesthetic_quality(smooth_p, canon_proto, char=key)
                    # Reject messy/collapsed CASIA clusters when canonical exists:
                    # require high aesthetic smoothness/balance (>= 0.72) AND prevent stroke-count collapse
                    # (e.g. 4-stroke '月' collapsing into a 1-stroke 'R' blob).
                    if use_strict and canon_proto is not None:
                        if aes_score < 0.72:
                            continue
                    smooth_p.cursiveness_score = float(c_score)
                    smooth_p.aesthetic_quality = float(aes_score)
                    vetted_real.append((c_score, aes_score, smooth_p))
            vetted_real.sort(key=lambda item: (round(item[0], 3), -item[1]))

            # Always preserve the calligraphic B-spline canonical skeleton as k=0 when present
            # so everyday neat-to-natural writers never fall into scribbly CASIA clusters.
            if use_strict and canon_proto is not None:
                variants.append(
                    StrokePrototype(
                        bezier=canon_proto.bezier.copy(),
                        operation=canon_proto.operation.copy(),
                        stroke_id=canon_proto.stroke_id.copy(),
                        component_id=canon_proto.component_id.copy(),
                        gesture_family=canon_proto.gesture_family.copy(),
                        variant_id=0,
                        is_mm_space=False,
                        cursiveness_score=0.0,
                        aesthetic_quality=float(canon_proto.aesthetic_quality),
                    )
                )

            for c_score, aes_score, proto in vetted_real:
                if len(variants) >= self.num_variants:
                    break
                variants.append(
                    StrokePrototype(
                        bezier=proto.bezier.copy(),
                        operation=proto.operation.copy(),
                        stroke_id=proto.stroke_id.copy(),
                        component_id=proto.component_id.copy(),
                        gesture_family=proto.gesture_family.copy(),
                        variant_id=len(variants),
                        is_mm_space=False,
                        cursiveness_score=float(c_score),
                        aesthetic_quality=float(aes_score),
                    )
                )

        next_struct_id = 0 if not variants else len(variants)
        while len(variants) < self.num_variants:
            v_id = len(variants)
            packed = _apply_structural_variant(base_poly, next_struct_id % 4, char=key)
            vp_new = _pack_strokes(packed, variant_id=v_id, is_mm_space=False)
            if key not in _CURATED_ONLY_SYMBOLS and key not in _SMOOTH_CURATED_GLYPHS:
                vp_new = refit_prototype_smooth_calligraphic(vp_new, char=key)
                if next_struct_id == 0:
                    vp_new = _apply_chinese_calligraphic_aesthetics(vp_new, key)
            variants.append(vp_new)
            next_struct_id += 1

        # Compute & cache deterministic geometric cursiveness_score & aesthetic_quality in [0, 1]
        canon_ref = self._get_canonical_prototype(key)
        if canon_ref is None and variants:
            canon_ref = variants[0]
        scored: List[Tuple[float, float, int, StrokePrototype]] = []
        for idx, vp in enumerate(variants):
            if (
                canon_ref is not None
                and vp.bezier.shape == canon_ref.bezier.shape
                and np.allclose(vp.bezier, canon_ref.bezier, atol=1e-4)
            ):
                sc = 0.0
            else:
                sc = compute_prototype_cursiveness(vp, canon_ref)
                if idx > 0 and key not in self._real_clusters and key not in _CURATED_ONLY_SYMBOLS:
                    sc = max(sc, min(0.85, 0.14 * float(idx)))
            aes = compute_prototype_aesthetic_quality(vp, canon_ref, char=key)
            vp.cursiveness_score = float(sc)
            vp.aesthetic_quality = float(aes)
            scored.append((float(sc), float(aes), idx, vp))

        # Keep every character's variant list ordered neat -> cursive (k=0 cleanest; ties prefer higher aesthetic)
        if key not in _CURATED_ONLY_SYMBOLS:
            scored.sort(key=lambda item: (round(item[0], 4), -item[1], item[2]))
            variants = []
            curs_vec: List[float] = []
            aes_vec: List[float] = []
            for new_idx, (sc, aes, _, vp) in enumerate(scored):
                vp.variant_id = new_idx
                variants.append(vp)
                curs_vec.append(float(sc))
                aes_vec.append(float(aes))
        else:
            curs_vec = [item[0] for item in scored]
            aes_vec = [item[1] for item in scored]

        self._cache[key] = variants
        self._cursiveness_cache[key] = curs_vec
        self._aesthetic_cache[key] = aes_vec
        return variants

    def get_cursiveness_vector(self, ch: str, k: Optional[int] = None) -> List[float]:
        """Return cached per-variant geometric cursiveness scores in `[0.0, 1.0]` for `ch`."""
        key = ch.strip() or "-"
        if key not in self._cursiveness_cache:
            variants = self.get_variants(key)
            if key not in self._cursiveness_cache:
                canon_ref = variants[0] if variants else None
                self._cursiveness_cache[key] = [
                    0.0 if i == 0 else compute_prototype_cursiveness(v, canon_ref)
                    for i, v in enumerate(variants)
                ]
        vec = list(self._cursiveness_cache[key])
        if k is not None:
            k_int = max(0, int(k))
            if len(vec) >= k_int:
                return vec[:k_int]
            pad_val = vec[-1] if vec else 0.0
            vec.extend([pad_val] * (k_int - len(vec)))
        return vec

    def get_variant_cursiveness(self, ch: str, k: int) -> float:
        """Return geometric cursiveness score in `[0.0, 1.0]` for variant `k` of `ch`."""
        vec = self.get_cursiveness_vector(ch)
        if not vec:
            return 0.0
        idx = max(0, min(int(k), len(vec) - 1))
        return float(vec[idx])

    def get_aesthetic_vector(self, ch: str, k: Optional[int] = None) -> List[float]:
        """Return cached per-variant geometric aesthetic quality scores in `[0.0, 1.0]` for `ch`."""
        key = ch.strip() or "-"
        if key not in self._aesthetic_cache:
            variants = self.get_variants(key)
            if key not in self._aesthetic_cache:
                canon_ref = variants[0] if variants else None
                self._aesthetic_cache[key] = [
                    compute_prototype_aesthetic_quality(v, canon_ref, char=key)
                    for v in variants
                ]
        vec = list(self._aesthetic_cache[key])
        if k is not None:
            k_int = max(0, int(k))
            if len(vec) >= k_int:
                return vec[:k_int]
            pad_val = vec[-1] if vec else 1.0
            vec.extend([pad_val] * (k_int - len(vec)))
        return vec

    def get_variant_aesthetic(self, ch: str, k: int) -> float:
        """Return geometric aesthetic quality score in `[0.0, 1.0]` for variant `k` of `ch`."""
        vec = self.get_aesthetic_vector(ch)
        if not vec:
            return 1.0
        idx = max(0, min(int(k), len(vec) - 1))
        return float(vec[idx])

    def _compose_multi_char_variants(self, text: str) -> List[StrokePrototype]:
        chars = [c for c in text if not c.isspace()]
        if not chars:
            return self.get_variants("-")
        n = len(chars)
        per_char_variants = [self.get_variants(c) for c in chars]
        composed: List[StrokePrototype] = []
        for k in range(self.num_variants):
            all_bez: List[np.ndarray] = []
            all_op: List[int] = []
            all_sid: List[int] = []
            all_cid: List[int] = []
            all_gf: List[int] = []
            sid_offset = 0
            for idx, v_list in enumerate(per_char_variants):
                proto = v_list[k % len(v_list)]
                b = proto.bezier.copy()
                b[..., 0] = (idx + b[..., 0]) / float(n)
                all_bez.append(b)
                all_op.extend(proto.operation.tolist())
                all_sid.extend((proto.stroke_id + sid_offset).tolist())
                all_cid.extend([idx] * len(proto.stroke_id))
                all_gf.extend(proto.gesture_family.tolist())
                sid_offset += int(proto.stroke_id.max()) + 1
            composed.append(
                StrokePrototype(
                    bezier=np.concatenate(all_bez, axis=0).astype(np.float32),
                    operation=np.asarray(all_op, dtype=np.uint8),
                    stroke_id=np.asarray(all_sid, dtype=np.int32),
                    component_id=np.asarray(all_cid, dtype=np.int32),
                    gesture_family=np.asarray(all_gf, dtype=np.int32),
                    variant_id=k,
                    is_mm_space=False,
                )
            )
        self._cache[text] = composed
        return composed

    # ---- Procedural structural & scientific strokes (mm-space or normalized) ----

    def make_fraction_bar(self, box_xyxy_mm: np.ndarray) -> StrokePrototype:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        ym = 0.5 * (y1 + y2)
        seg = _line_to_bezier((x1, ym), (x2, ym))
        return _pack_strokes([([seg], OP_DRAW, 0)], is_mm_space=True)

    def make_root_radical(self, box_xyxy_mm: np.ndarray) -> StrokePrototype:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        w = max(x2 - x1, 2.0)
        h = max(y2 - y1, 2.0)
        pts = [
            (x1, y1 + 0.58 * h),
            (x1 + 0.10 * w, y1 + 0.52 * h),
            (x1 + 0.22 * w, y2),
            (x1 + 0.34 * w, y1),
            (x2, y1),
        ]
        segs = _polyline_to_beziers(pts)
        return _pack_strokes([(segs, OP_DRAW, 0)], is_mm_space=True)

    def make_rule_stroke(self, box_xyxy_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> StrokePrototype:
        payload = payload or {}
        if "start_mm" in payload and "end_mm" in payload:
            p0 = tuple(float(v) for v in payload["start_mm"][:2])
            p1 = tuple(float(v) for v in payload["end_mm"][:2])
        else:
            x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
            if abs(x2 - x1) >= abs(y2 - y1):
                ym = 0.5 * (y1 + y2)
                p0, p1 = (x1, ym), (x2, ym)
            else:
                xm = 0.5 * (x1 + x2)
                p0, p1 = (xm, y1), (xm, y2)
        seg = _line_to_bezier(p0, p1)
        return _pack_strokes([([seg], OP_DRAW, 0)], is_mm_space=True)

    def make_axis_stroke(self, box_xyxy_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> StrokePrototype:
        payload = payload or {}
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        if "start_mm" in payload and "end_mm" in payload:
            p0 = np.array(payload["start_mm"][:2], dtype=np.float32)
            p1 = np.array(payload["end_mm"][:2], dtype=np.float32)
        else:
            if abs(x2 - x1) >= abs(y2 - y1):
                ym = 0.5 * (y1 + y2)
                p0 = np.array([x1, ym], dtype=np.float32)
                p1 = np.array([x2, ym], dtype=np.float32)
            else:
                xm = 0.5 * (x1 + x2)
                # Y-axis points upward (-Y in top-left mm coords)
                p0 = np.array([xm, y2], dtype=np.float32)
                p1 = np.array([xm, y1], dtype=np.float32)

        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        unit = vec / max(length, 1e-4)
        perp = np.array([-unit[1], unit[0]], dtype=np.float32)
        arrow_len = min(2.2, 0.12 * max(length, 1.0))
        a1 = p1 - arrow_len * unit + 0.45 * arrow_len * perp
        a2 = p1 - arrow_len * unit - 0.45 * arrow_len * perp

        strokes = [
            ([_line_to_bezier(tuple(p0), tuple(p1))], OP_DRAW, 0),
            ([_line_to_bezier(tuple(a1), tuple(p1)), _line_to_bezier(tuple(p1), tuple(a2))], OP_DRAW, 1),
        ]
        anchors = [(0, 0, (float(p0[0]), float(p0[1]))), (0, 3, (float(p1[0]), float(p1[1])))]
        return _pack_strokes(strokes, is_mm_space=True, anchor_indices=anchors)

    def make_tick_stroke(
        self, box_xyxy_mm: np.ndarray, anchor_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None
    ) -> StrokePrototype:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        ax, ay = float(anchor_mm[0]), float(anchor_mm[1])
        w, h = abs(x2 - x1), abs(y2 - y1)
        if w >= h and w > 0.1:
            p0, p1 = (x1, ay), (x2, ay)
        elif h > 0.1:
            p0, p1 = (ax, y1), (ax, y2)
        else:
            p0, p1 = (ax, ay - 1.0), (ax, ay + 1.0)
        seg = _line_to_bezier(p0, p1)
        anchors = [(0, 0, p0), (0, 3, p1)]
        return _pack_strokes([([seg], OP_DRAW, 0)], is_mm_space=True, anchor_indices=anchors)

    def make_marker_stroke(
        self, box_xyxy_mm: np.ndarray, anchor_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None
    ) -> StrokePrototype:
        payload = payload or {}
        ax, ay = float(anchor_mm[0]), float(anchor_mm[1])
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        r = float(np.clip(0.35 * min(max(x2 - x1, 0.8), max(y2 - y1, 0.8)), 0.45, 1.5))
        style = str(payload.get("marker", "cross")).lower()
        if style in ("circle", "o", "dot"):
            segs = _arc_beziers(ax, ay, r, r, 0.0, 360.0, n_segs=4)
            # Include center anchor reference via centroid projection
            return _pack_strokes([(segs, OP_DRAW, 0)], is_mm_space=True, anchor_indices=[])
        # Default: crisp hand-drawn 'x' centered exactly at (ax, ay)
        s1 = _line_to_bezier((ax - r, ay - r), (ax + r, ay + r))
        s2 = _line_to_bezier((ax + r, ay - r), (ax - r, ay + r))
        return _pack_strokes([([s1], OP_DRAW, 0), ([s2], OP_DRAW, 0)], is_mm_space=True, anchor_indices=[])

    def make_curve_stroke(
        self, box_xyxy_mm: np.ndarray, anchor_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None
    ) -> StrokePrototype:
        """Build piecewise cubic Bézier passing strictly through constrained plot curve points."""
        payload = payload or {}
        raw_pts = None
        for key in ("curve_mm", "points_mm", "sample_points_mm", "anchors_mm", "waypoints_mm"):
            if key in payload and payload[key] is not None and len(payload[key]) >= 2:
                raw_pts = payload[key]
                break
        if raw_pts is None:
            x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
            raw_pts = [(x1, y2), (float(anchor_mm[0]), float(anchor_mm[1])), (x2, y1)]

        pts = [(float(p[0]), float(p[1])) for p in raw_pts]
        # Preserve every explicit anchor point if polyline is very dense (> 24 pts)
        if len(pts) > 24:
            anchors_raw = payload.get("anchors_mm") or []
            keep: set[int] = {0, len(pts) - 1}
            stride = max(1, len(pts) // 16)
            for idx in range(0, len(pts), stride):
                keep.add(idx)
            pts_arr = np.asarray(pts, dtype=np.float64)
            for anc in anchors_raw:
                anc_arr = np.asarray(anc[:2], dtype=np.float64)
                nearest = int(np.argmin(np.linalg.norm(pts_arr - anc_arr[None, :], axis=-1)))
                keep.add(nearest)
                # Snap nearest knot to exact anchor coordinate if within 0.5 mm
                if float(np.linalg.norm(pts_arr[nearest] - anc_arr)) < 0.5:
                    pts[nearest] = (float(anc_arr[0]), float(anc_arr[1]))
            pts = [pts[i] for i in sorted(keep)]

        segs = _polyline_to_beziers(pts)
        # Pin start and end of every segment to exact curve knots so anchor error == 0
        anchor_indices: List[Tuple[int, int, Tuple[float, float]]] = []
        for s_idx in range(len(segs)):
            anchor_indices.append((s_idx, 0, pts[s_idx]))
            anchor_indices.append((s_idx, 3, pts[s_idx + 1]))
        return _pack_strokes([(segs, OP_DRAW, 0)], is_mm_space=True, anchor_indices=anchor_indices)

    def make_cross_out_stroke(
        self, box_xyxy_mm: np.ndarray, style: str = "double_strike"
    ) -> StrokePrototype:
        """Create explicit Operation.CROSS_OUT correction strokes over a target box."""
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        w = max(x2 - x1, 2.0)
        h = max(y2 - y1, 2.0)
        if style == "wave":
            pts = [
                (x1 - 0.05 * w, y1 + 0.55 * h),
                (x1 + 0.25 * w, y1 + 0.30 * h),
                (x1 + 0.50 * w, y1 + 0.70 * h),
                (x1 + 0.75 * w, y1 + 0.32 * h),
                (x2 + 0.05 * w, y1 + 0.52 * h),
            ]
            segs = _polyline_to_beziers(pts)
            return _pack_strokes([(segs, OP_CROSS_OUT, 0)], is_mm_space=True)
        # Double diagonal/horizontal strike-through
        s1 = _line_to_bezier((x1, y1 + 0.35 * h), (x2, y1 + 0.65 * h))
        s2 = _line_to_bezier((x1, y1 + 0.70 * h), (x2, y1 + 0.30 * h))
        return _pack_strokes([([s1], OP_CROSS_OUT, 0), ([s2], OP_CROSS_OUT, 1)], is_mm_space=True)
