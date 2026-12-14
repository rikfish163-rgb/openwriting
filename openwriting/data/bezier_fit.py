"""Piecewise cubic-Bézier geometry + monotonic time-warp trajectory fitting (E01).

Fits piecewise cubic Bézier geometry ``B(s)`` independently of timing, fits
strictly monotonic cubic Bernstein time warps ``t(s)`` with ``0 = w0 < w1 <= w2 < w3 = 1``,
fits optional auxiliary physical channels (pressure, tilt_xy, nib_angle), and
preserves strict per-channel ``Observation`` provenance masks (NEVER fabricating
``Observation.MEASURED`` for unobserved channels).
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from openwriting.contracts.motor_ir import (
    CHANNEL_NAMES,
    ChannelIndex,
    MotorIR,
    Observation,
    Operation,
    default_motor_metadata,
)

CH_GEOMETRY = int(ChannelIndex.GEOMETRY)
CH_DURATION = int(ChannelIndex.DURATION)
CH_TIME_WARP = int(ChannelIndex.TIME_WARP)
CH_PRESSURE = int(ChannelIndex.PRESSURE)
CH_TILT_X = int(ChannelIndex.TILT_X)
CH_TILT_Y = int(ChannelIndex.TILT_Y)
CH_NIB_ANGLE = int(ChannelIndex.NIB_ANGLE)

# 8-point Gauss-Legendre nodes/weights mapped to [0, 1]
_GL_NODES_M11, _GL_WEIGHTS_M11 = np.polynomial.legendre.leggauss(8)
_GL_S = 0.5 * (_GL_NODES_M11 + 1.0)
_GL_W = 0.5 * _GL_WEIGHTS_M11


@dataclass
class RawStroke:
    """Raw single stroke trajectory in physical millimeter coordinates (+Y down).

    Any channel set to ``None`` is unobserved and MUST NOT be tagged ``MEASURED``.
    """

    xy: np.ndarray  # (T, 2) float coordinates in mm (top-left origin, +Y down)
    t_ms: np.ndarray | None = None  # (T,) monotonic timestamps in ms
    pressure: np.ndarray | None = None  # (T,) in [0, 1]
    tilt_xy: np.ndarray | None = None  # (T, 2) radians or normalized tilt
    nib_angle: np.ndarray | None = None  # (T,) radians
    pen_down: bool = True
    node_id: int = 0
    stroke_id: int = 0
    operation: int | None = None
    geometry_obs: int = int(Observation.MEASURED)
    timing_obs: int | None = None
    pressure_obs: int | None = None
    tilt_obs: int | None = None
    nib_angle_obs: int | None = None

    def __post_init__(self) -> None:
        self.xy = np.asarray(self.xy, dtype=np.float64)
        if self.xy.ndim != 2 or self.xy.shape[1] != 2 or self.xy.shape[0] == 0:
            raise ValueError(f"RawStroke.xy must have shape (T>=1, 2), got {self.xy.shape}")
        if not np.all(np.isfinite(self.xy)):
            raise ValueError("RawStroke.xy contains NaN or Inf values")

        n_pts = self.xy.shape[0]
        if self.t_ms is not None:
            self.t_ms = np.asarray(self.t_ms, dtype=np.float64)
            if self.t_ms.shape != (n_pts,) or not np.all(np.isfinite(self.t_ms)):
                raise ValueError(f"RawStroke.t_ms must have finite shape ({n_pts},)")
        if self.pressure is not None:
            self.pressure = np.asarray(self.pressure, dtype=np.float64)
            if self.pressure.shape != (n_pts,) or not np.all(np.isfinite(self.pressure)):
                raise ValueError(f"RawStroke.pressure must have finite shape ({n_pts},)")
        if self.tilt_xy is not None:
            self.tilt_xy = np.asarray(self.tilt_xy, dtype=np.float64)
            if self.tilt_xy.shape != (n_pts, 2) or not np.all(np.isfinite(self.tilt_xy)):
                raise ValueError(f"RawStroke.tilt_xy must have finite shape ({n_pts}, 2)")
        if self.nib_angle is not None:
            self.nib_angle = np.asarray(self.nib_angle, dtype=np.float64)
            if self.nib_angle.shape != (n_pts,) or not np.all(np.isfinite(self.nib_angle)):
                raise ValueError(f"RawStroke.nib_angle must have finite shape ({n_pts},)")

        # Enforce strict no-fabrication invariant for MEASURED tags
        if self.timing_obs == int(Observation.MEASURED) and self.t_ms is None:
            raise ValueError("Cannot mark timing as MEASURED when t_ms is None")
        if self.pressure_obs == int(Observation.MEASURED) and self.pressure is None:
            raise ValueError("Cannot mark pressure as MEASURED when pressure is None")
        if self.tilt_obs == int(Observation.MEASURED) and self.tilt_xy is None:
            raise ValueError("Cannot mark tilt as MEASURED when tilt_xy is None")
        if self.nib_angle_obs == int(Observation.MEASURED) and self.nib_angle is None:
            raise ValueError("Cannot mark nib_angle as MEASURED when nib_angle is None")


@dataclass
class BezierFitConfig:
    """Configuration for piecewise cubic-Bézier + monotonic time-warp fitting."""

    max_error_mm: float = 0.06
    relative_error_tol: float | None = None  # If set, tol = max(min_error_mm, rel * glyph_height)
    min_error_mm: float = 0.015
    corner_angle_deg: float = 50.0
    min_corner_sep_mm: float = 0.25
    max_segments_per_stroke: int = 24
    dot_threshold_mm: float = 0.12
    max_reparam_iters: int = 4
    emit_air_moves: bool = True
    infer_missing_kinematics: bool = False
    nominal_speed_mm_per_ms: float = 0.06
    air_speed_mm_per_ms: float = 0.15
    min_duration_ms: float = 5.0
    time_warp_eps: float = 1e-3
    default_pressure: float = 0.5


@dataclass
class FittedBezierPiece:
    """Single fitted cubic Bézier piece aligned to original raw point indices."""

    ctrl_mm: np.ndarray  # (4, 2) float64
    start_idx: int
    end_idx: int  # inclusive index in deduplicated array
    raw_start_idx: int
    raw_end_idx: int  # inclusive index in original raw array
    u_params: np.ndarray  # (K,) in [0, 1]
    arc_length_mm: float
    max_err_mm: float
    is_dot: bool = False


@dataclass
class E01Metrics:
    """Quantitative E01 representation metrics (geometry, timing, exact bytes)."""

    num_strokes: int
    num_draw_segments: int
    num_total_segments: int
    num_raw_points: int
    glyph_height_mm: float
    median_geom_err_mm: float
    p95_geom_err_mm: float
    max_geom_err_mm: float
    mean_geom_err_mm: float
    median_geom_err_norm: float
    p95_geom_err_norm: float
    max_geom_err_norm: float
    median_timing_err_norm: float | None
    p95_timing_err_norm: float | None
    raw_payload_bytes: int
    motor_ir_all_channels_bytes: int
    motor_ir_geom_time_bytes: int
    raw_npz_bytes: int
    motor_ir_npz_bytes: int
    compression_ratio_all_channels: float
    compression_ratio_geom_time: float
    compression_ratio_npz: float
    segments_per_stroke: float
    points_per_segment: float
    fabricated_measured_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_strokes": self.num_strokes,
            "num_draw_segments": self.num_draw_segments,
            "num_total_segments": self.num_total_segments,
            "num_raw_points": self.num_raw_points,
            "glyph_height_mm": self.glyph_height_mm,
            "median_geom_err_mm": self.median_geom_err_mm,
            "p95_geom_err_mm": self.p95_geom_err_mm,
            "max_geom_err_mm": self.max_geom_err_mm,
            "mean_geom_err_mm": self.mean_geom_err_mm,
            "median_geom_err_norm": self.median_geom_err_norm,
            "p95_geom_err_norm": self.p95_geom_err_norm,
            "max_geom_err_norm": self.max_geom_err_norm,
            "median_timing_err_norm": self.median_timing_err_norm,
            "p95_timing_err_norm": self.p95_timing_err_norm,
            "raw_payload_bytes": self.raw_payload_bytes,
            "motor_ir_all_channels_bytes": self.motor_ir_all_channels_bytes,
            "motor_ir_geom_time_bytes": self.motor_ir_geom_time_bytes,
            "raw_npz_bytes": self.raw_npz_bytes,
            "motor_ir_npz_bytes": self.motor_ir_npz_bytes,
            "compression_ratio_all_channels": self.compression_ratio_all_channels,
            "compression_ratio_geom_time": self.compression_ratio_geom_time,
            "compression_ratio_npz": self.compression_ratio_npz,
            "segments_per_stroke": self.segments_per_stroke,
            "points_per_segment": self.points_per_segment,
            "fabricated_measured_count": self.fabricated_measured_count,
        }


# ---------------------------------------------------------------------------
# Cubic Bézier and Bernstein polynomial utilities
# ---------------------------------------------------------------------------


def bernstein_basis_3(s: np.ndarray) -> np.ndarray:
    """Evaluate cubic Bernstein basis ``[B0, B1, B2, B3]`` at ``s`` -> ``(..., 4)``."""
    s = np.asarray(s, dtype=np.float64)
    om = 1.0 - s
    return np.stack(
        [om * om * om, 3.0 * om * om * s, 3.0 * om * s * s, s * s * s],
        axis=-1,
    )


def eval_cubic_bezier(ctrl: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Evaluate cubic Bézier curve ``ctrl`` of shape ``(4, D)`` or ``(4,)`` at ``s``."""
    ctrl = np.asarray(ctrl, dtype=np.float64)
    basis = bernstein_basis_3(s)
    if ctrl.ndim == 1:
        return basis @ ctrl
    return basis @ ctrl


def eval_cubic_bezier_deriv(ctrl: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Evaluate first derivative ``B'(s)`` for ``ctrl`` of shape ``(4, D)`` or ``(4,)``."""
    ctrl = np.asarray(ctrl, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    om = 1.0 - s
    d0 = 3.0 * om * om
    d1 = 6.0 * om * s
    d2 = 3.0 * s * s
    c01 = ctrl[1] - ctrl[0]
    c12 = ctrl[2] - ctrl[1]
    c23 = ctrl[3] - ctrl[2]
    if ctrl.ndim == 1:
        return d0 * c01 + d1 * c12 + d2 * c23
    return d0[..., None] * c01 + d1[..., None] * c12 + d2[..., None] * c23


def eval_cubic_bezier_second_deriv(ctrl: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Evaluate second derivative ``B''(s)`` for ``ctrl`` of shape ``(4, D)`` or ``(4,)``."""
    ctrl = np.asarray(ctrl, dtype=np.float64)
    s = np.asarray(s, dtype=np.float64)
    om = 1.0 - s
    a = ctrl[2] - 2.0 * ctrl[1] + ctrl[0]
    b = ctrl[3] - 2.0 * ctrl[2] + ctrl[1]
    if ctrl.ndim == 1:
        return 6.0 * om * a + 6.0 * s * b
    return 6.0 * om[..., None] * a + 6.0 * s[..., None] * b


def cubic_bezier_arc_length(ctrl: np.ndarray) -> float:
    """Compute arc length of a 2D cubic Bézier using 8-point Gauss-Legendre quadrature."""
    deriv = eval_cubic_bezier_deriv(ctrl, _GL_S)
    speeds = np.linalg.norm(deriv, axis=-1)
    return float(np.dot(_GL_W, speeds))


def eval_time_warp(time_warp: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Evaluate monotonic cubic Bernstein time warp ``tau(s) in [0, 1]``."""
    return eval_cubic_bezier(np.asarray(time_warp, dtype=np.float64), s)


def eval_time_warp_deriv(time_warp: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Evaluate ``d tau / ds`` for monotonic time warp ``time_warp``."""
    return eval_cubic_bezier_deriv(np.asarray(time_warp, dtype=np.float64), s)


def project_points_to_cubic_bezier(
    ctrl: np.ndarray,
    pts: np.ndarray,
    n_grid: int = 65,
    n_newton: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Project points ``pts (N, 2)`` onto cubic Bézier ``ctrl (4, 2)``.

    Returns ``(s_best, dist_mm)`` each of shape ``(N,)``.
    """
    pts = np.asarray(pts, dtype=np.float64)
    grid_s = np.linspace(0.0, 1.0, n_grid)
    grid_xy = eval_cubic_bezier(ctrl, grid_s)  # (G, 2)
    diff = pts[:, None, :] - grid_xy[None, :, :]  # (N, G, 2)
    dist2 = np.sum(diff * diff, axis=-1)  # (N, G)
    best_idx = np.argmin(dist2, axis=1)
    s = grid_s[best_idx].copy()

    for _ in range(n_newton):
        b = eval_cubic_bezier(ctrl, s)
        d1 = eval_cubic_bezier_deriv(ctrl, s)
        d2 = eval_cubic_bezier_second_deriv(ctrl, s)
        r = b - pts
        num = np.sum(r * d1, axis=-1)
        den = np.sum(d1 * d1, axis=-1) + np.sum(r * d2, axis=-1)
        valid = np.abs(den) > 1e-12
        step = np.zeros_like(s)
        step[valid] = num[valid] / den[valid]
        s_new = np.clip(s - step, 0.0, 1.0)
        # Accept Newton update only where it decreases distance
        old_d2 = np.sum(r * r, axis=-1)
        new_r = eval_cubic_bezier(ctrl, s_new) - pts
        new_d2 = np.sum(new_r * new_r, axis=-1)
        improve = new_d2 < old_d2
        s[improve] = s_new[improve]

    final_r = eval_cubic_bezier(ctrl, s) - pts
    dists = np.linalg.norm(final_r, axis=-1)
    return s, dists


# ---------------------------------------------------------------------------
# Piecewise Cubic Bézier Geometry Fitter (independent of timing)
# ---------------------------------------------------------------------------


def _deduplicate_points(
    xy: np.ndarray, eps: float = 1e-7
) -> tuple[np.ndarray, np.ndarray]:
    """Remove consecutive near-duplicate points, returning ``(dedup_xy, raw_indices)``."""
    if len(xy) <= 1:
        return xy.copy(), np.arange(len(xy), dtype=np.int64)
    diffs = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    keep = np.ones(len(xy), dtype=bool)
    keep[1:] = diffs > eps
    # Always preserve final point if distinct from previous kept
    indices = np.flatnonzero(keep)
    if indices[-1] != len(xy) - 1:
        if np.linalg.norm(xy[-1] - xy[indices[-1]]) > eps:
            indices = np.append(indices, len(xy) - 1)
    return xy[indices], indices


def _chord_length_params(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Cumulative normalized chord length parameters in ``[0, 1]`` and total length."""
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=np.float64), 0.0
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-12:
        return np.linspace(0.0, 1.0, len(pts), dtype=np.float64), 0.0
    u = cum / total
    u[0] = 0.0
    u[-1] = 1.0
    return u, total


def _detect_corners(
    pts: np.ndarray,
    corner_angle_deg: float,
    min_corner_sep_mm: float,
) -> list[int]:
    """Detect sharp G0 corners along polyline using local chord-window tangents."""
    n = len(pts)
    if n < 5:
        return []
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 2.0 * min_corner_sep_mm:
        return []

    win = max(min_corner_sep_mm, 0.02 * total)
    cos_thresh = float(np.cos(np.deg2rad(corner_angle_deg)))
    scores = np.full(n, 2.0, dtype=np.float64)  # lower dot product = sharper turn

    for i in range(1, n - 1):
        if cum[i] < win or (total - cum[i]) < win:
            continue
        # Find point back by ~win and forward by ~win
        j_prev = int(np.searchsorted(cum, cum[i] - win, side="right")) - 1
        j_prev = max(0, min(i - 1, j_prev))
        j_next = int(np.searchsorted(cum, cum[i] + win, side="left"))
        j_next = max(i + 1, min(n - 1, j_next))

        v_in = pts[i] - pts[j_prev]
        v_out = pts[j_next] - pts[i]
        n_in = float(np.linalg.norm(v_in))
        n_out = float(np.linalg.norm(v_out))
        if n_in > 1e-9 and n_out > 1e-9:
            cos_ang = float(np.dot(v_in, v_out) / (n_in * n_out))
            scores[i] = cos_ang

    # Non-maximum suppression within min_corner_sep_mm
    candidates = np.flatnonzero(scores < cos_thresh)
    if len(candidates) == 0:
        return []

    order = candidates[np.argsort(scores[candidates])]
    selected: list[int] = []
    for idx in order:
        if all(abs(cum[idx] - cum[s]) >= min_corner_sep_mm for s in selected):
            selected.append(int(idx))
    selected.sort()
    return selected


def _estimate_endpoint_tangents(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate unit start tangent (forward) and end tangent (backward into curve)."""
    n = len(pts)
    k = min(3, n - 1)
    # Weighted local differences for noise resilience
    t1 = np.zeros(2, dtype=np.float64)
    t2 = np.zeros(2, dtype=np.float64)
    for j in range(1, k + 1):
        w = 1.0 / j
        t1 += w * (pts[j] - pts[0])
        t2 += w * (pts[n - 1 - j] - pts[n - 1])
    n1 = float(np.linalg.norm(t1))
    n2 = float(np.linalg.norm(t2))
    chord = pts[-1] - pts[0]
    chord_n = float(np.linalg.norm(chord))
    if n1 < 1e-12:
        t1 = chord / max(chord_n, 1e-12)
    else:
        t1 /= n1
    if n2 < 1e-12:
        t2 = -chord / max(chord_n, 1e-12)
    else:
        t2 /= n2
    return t1, t2


def _fit_single_cubic_schneider(pts: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Schneider tangent-constrained cubic Bézier least squares fit."""
    p0 = pts[0]
    p3 = pts[-1]
    t1, t2 = _estimate_endpoint_tangents(pts)

    b = bernstein_basis_3(u)  # (N, 4)
    a1 = b[:, 1:2] * t1[None, :]  # (N, 2)
    a2 = b[:, 2:3] * t2[None, :]  # (N, 2)

    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))

    # Residual relative to endpoints
    tmp = (b[:, 0:1] + b[:, 1:2]) * p0[None, :] + (b[:, 2:3] + b[:, 3:4]) * p3[None, :]
    rhs = pts - tmp
    x0 = float(np.sum(rhs * a1))
    x1 = float(np.sum(rhs * a2))

    det = c00 * c11 - c01 * c01
    chord = float(np.linalg.norm(p3 - p0))
    _, arc = _chord_length_params(pts)
    fallback_alpha = max(chord, arc) / 3.0

    if abs(det) < 1e-12:
        alpha1 = fallback_alpha
        alpha2 = fallback_alpha
    else:
        alpha1 = (c11 * x0 - c01 * x1) / det
        alpha2 = (c00 * x1 - c01 * x0) / det

    min_alpha = 1e-6 * max(chord, arc, 1.0)
    max_alpha = 1.75 * max(arc, chord, 1e-6)
    if alpha1 < min_alpha or alpha2 < min_alpha or alpha1 > max_alpha or alpha2 > max_alpha:
        alpha1 = fallback_alpha
        alpha2 = fallback_alpha

    p1 = p0 + alpha1 * t1
    p2 = p3 + alpha2 * t2
    return np.stack([p0, p1, p2, p3], axis=0)


def _fit_single_cubic_least_squares(pts: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Fixed-endpoint least-squares cubic Bézier fit with handle-length safeguard."""
    p0 = pts[0]
    p3 = pts[-1]
    if len(pts) == 2:
        return np.stack([p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3], axis=0)
    if len(pts) == 3:
        # Interpolate middle point smoothly via quadratic elevated to cubic
        u1 = float(np.clip(u[1], 0.1, 0.9))
        q1 = (pts[1] - (1.0 - u1) ** 2 * p0 - u1 * u1 * p3) / (2.0 * u1 * (1.0 - u1))
        p1 = p0 + (2.0 / 3.0) * (q1 - p0)
        p2 = p3 + (2.0 / 3.0) * (q1 - p3)
        return np.stack([p0, p1, p2, p3], axis=0)

    b = bernstein_basis_3(u)  # (N, 4)
    # Solve min || B1(u) P1 + B2(u) P2 - (pts - B0(u) P0 - B3(u) P3) ||^2
    m00 = float(np.dot(b[:, 1], b[:, 1])) + 1e-9
    m01 = float(np.dot(b[:, 1], b[:, 2]))
    m11 = float(np.dot(b[:, 2], b[:, 2])) + 1e-9
    det = m00 * m11 - m01 * m01

    rhs = pts - b[:, 0:1] * p0[None, :] - b[:, 3:4] * p3[None, :]
    r0 = b[:, 1] @ rhs  # (2,)
    r1 = b[:, 2] @ rhs  # (2,)

    _, arc = _chord_length_params(pts)
    max_handle = max(1.8 * arc, 1e-4)

    if det > 1e-12:
        p1 = (m11 * r0 - m01 * r1) / det
        p2 = (m00 * r1 - m01 * r0) / det
        h1 = float(np.linalg.norm(p1 - p0))
        h2 = float(np.linalg.norm(p2 - p3))
        if np.all(np.isfinite(p1)) and np.all(np.isfinite(p2)) and h1 <= max_handle and h2 <= max_handle:
            return np.stack([p0, p1, p2, p3], axis=0)

    return _fit_single_cubic_schneider(pts, u)


def _newton_reparameterize(ctrl: np.ndarray, pts: np.ndarray, u: np.ndarray) -> np.ndarray:
    """One Newton-Raphson parameter refinement step preserving endpoint/monotonicity."""
    b = eval_cubic_bezier(ctrl, u)
    d1 = eval_cubic_bezier_deriv(ctrl, u)
    d2 = eval_cubic_bezier_second_deriv(ctrl, u)
    r = b - pts
    num = np.sum(r * d1, axis=-1)
    den = np.sum(d1 * d1, axis=-1) + np.sum(r * d2, axis=-1)

    u_new = u.copy()
    mask = np.abs(den) > 1e-12
    mask[0] = False
    mask[-1] = False
    u_new[mask] = np.clip(u[mask] - num[mask] / den[mask], 0.0, 1.0)
    u_new[0] = 0.0
    u_new[-1] = 1.0

    # Keep interior parameters strictly non-decreasing without collapsing
    for i in range(1, len(u_new) - 1):
        if u_new[i] < u_new[i - 1]:
            u_new[i] = u_new[i - 1]
    return u_new


def _fit_span_recursive(
    pts: np.ndarray,
    span_start: int,
    span_end: int,
    raw_indices: np.ndarray,
    max_error_mm: float,
    max_segments: int,
    max_reparam_iters: int,
) -> list[FittedBezierPiece]:
    """Recursively fit a corner-free span ``pts[span_start:span_end+1]``."""
    sub = pts[span_start : span_end + 1]
    u, _ = _chord_length_params(sub)

    best_ctrl = _fit_single_cubic_least_squares(sub, u)
    best_u = u
    errs = np.linalg.norm(eval_cubic_bezier(best_ctrl, best_u) - sub, axis=-1)
    best_max_err = float(np.max(errs))
    best_split = int(np.argmax(errs))

    # Refine parameterization via Newton-Raphson when error exceeds tolerance
    if best_max_err > max_error_mm and len(sub) >= 4:
        cur_ctrl = best_ctrl
        cur_u = best_u
        for _ in range(max_reparam_iters):
            next_u = _newton_reparameterize(cur_ctrl, sub, cur_u)
            next_ctrl = _fit_single_cubic_least_squares(sub, next_u)
            next_errs = np.linalg.norm(eval_cubic_bezier(next_ctrl, next_u) - sub, axis=-1)
            next_max = float(np.max(next_errs))
            if next_max + 1e-9 < best_max_err:
                best_max_err = next_max
                best_ctrl = next_ctrl
                best_u = next_u
                best_split = int(np.argmax(next_errs))
                cur_ctrl = next_ctrl
                cur_u = next_u
                if best_max_err <= max_error_mm:
                    break
            else:
                break

    if best_max_err <= max_error_mm or len(sub) <= 3 or max_segments <= 1:
        poly_len = float(np.sum(np.linalg.norm(np.diff(best_ctrl, axis=0), axis=-1)))
        return [
            FittedBezierPiece(
                ctrl_mm=best_ctrl,
                start_idx=span_start,
                end_idx=span_end,
                raw_start_idx=int(raw_indices[span_start]),
                raw_end_idx=int(raw_indices[span_end]),
                u_params=best_u,
                arc_length_mm=cubic_bezier_arc_length(best_ctrl),
                max_err_mm=best_max_err,
                is_dot=(poly_len <= 1e-5),
            )
        ]

    # Split at point of maximum error (away from endpoints)
    local_split = max(1, min(len(sub) - 2, best_split))
    global_split = span_start + local_split
    left_budget = max(1, max_segments // 2)
    right_budget = max(1, max_segments - left_budget)

    left = _fit_span_recursive(
        pts, span_start, global_split, raw_indices, max_error_mm, left_budget, max_reparam_iters
    )
    right = _fit_span_recursive(
        pts, global_split, span_end, raw_indices, max_error_mm, right_budget, max_reparam_iters
    )
    return left + right


def fit_polyline_to_beziers(
    xy: np.ndarray,
    config: BezierFitConfig | None = None,
    *,
    max_error_mm: float | None = None,
) -> list[FittedBezierPiece]:
    """Fit piecewise cubic Bézier geometry ``B(s)`` independently of timing."""
    cfg = config or BezierFitConfig()
    tol = cfg.max_error_mm if max_error_mm is None else max_error_mm

    xy = np.asarray(xy, dtype=np.float64)
    dedup, raw_indices = _deduplicate_points(xy)
    _, total_arc = _chord_length_params(dedup)

    if len(dedup) == 1 or total_arc < cfg.dot_threshold_mm:
        center = np.mean(xy, axis=0)
        # Tiny valid segment for DOT representation
        p0 = dedup[0]
        p3 = dedup[-1] if len(dedup) > 1 else p0
        if np.linalg.norm(p3 - p0) < 1e-6:
            ctrl = np.repeat(center[None, :], 4, axis=0)
        else:
            ctrl = np.stack([p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3], axis=0)
        return [
            FittedBezierPiece(
                ctrl_mm=ctrl,
                start_idx=0,
                end_idx=len(dedup) - 1,
                raw_start_idx=0,
                raw_end_idx=len(xy) - 1,
                u_params=np.linspace(0.0, 1.0, len(dedup)),
                arc_length_mm=cubic_bezier_arc_length(ctrl),
                max_err_mm=float(np.max(np.linalg.norm(xy - center[None, :], axis=-1))),
                is_dot=True,
            )
        ]

    corners = _detect_corners(dedup, cfg.corner_angle_deg, cfg.min_corner_sep_mm)
    boundaries = [0, *corners, len(dedup) - 1]

    pieces: list[FittedBezierPiece] = []
    n_spans = len(boundaries) - 1
    seg_per_span = max(1, cfg.max_segments_per_stroke // max(1, n_spans))
    for i in range(n_spans):
        s_idx = boundaries[i]
        e_idx = boundaries[i + 1]
        if e_idx <= s_idx:
            continue
        span_pieces = _fit_span_recursive(
            dedup,
            s_idx,
            e_idx,
            raw_indices,
            max_error_mm=tol,
            max_segments=max(seg_per_span, 2),
            max_reparam_iters=cfg.max_reparam_iters,
        )
        pieces.extend(span_pieces)

    return pieces


# ---------------------------------------------------------------------------
# Monotonic Time-Warp & Auxiliary Channel Fitting
# ---------------------------------------------------------------------------


def fit_monotonic_time_warp(
    s_params: np.ndarray,
    t_ms: np.ndarray,
    *,
    eps: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Fit strictly monotonic cubic Bernstein time warp ``w = [0, w1, w2, 1]``.

    Solves ``min sum_i (tau(s_i; w1, w2) - tau_i)^2`` over the convex simplex
    ``eps <= w1 <= w2 <= 1 - eps`` in exact closed form, guaranteeing
    ``tau'(s) > 0`` everywhere on ``[0, 1]``.

    Returns ``(time_warp_4, duration_ms)``.
    """
    s = np.clip(np.asarray(s_params, dtype=np.float64), 0.0, 1.0)
    t = np.asarray(t_ms, dtype=np.float64)
    duration = float(t[-1] - t[0])
    if len(s) < 2 or duration <= 1e-9:
        return np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64), max(duration, 0.0)

    tau = np.clip((t - t[0]) / duration, 0.0, 1.0)
    # Enforce non-decreasing empirical target timestamps against sensor jitter
    tau = np.maximum.accumulate(tau)

    b = bernstein_basis_3(s)
    b1 = b[:, 1]
    b2 = b[:, 2]
    y = tau - b[:, 3]  # since w0 = 0 and w3 = 1

    # Quadratic form: 0.5 * [w1, w2]^T (2 A) [w1, w2] - 2 r^T [w1, w2] + const
    a11 = float(np.dot(b1, b1)) + 1e-10
    a12 = float(np.dot(b1, b2))
    a22 = float(np.dot(b2, b2)) + 1e-10
    r1 = float(np.dot(b1, y))
    r2 = float(np.dot(b2, y))

    lo = float(eps)
    hi = float(1.0 - eps)

    def _obj(w1: float, w2: float) -> float:
        res = b1 * w1 + b2 * w2 - y
        return float(np.dot(res, res))

    candidates: list[tuple[float, float]] = [
        (lo, lo),
        (lo, hi),
        (hi, hi),
        (1.0 / 3.0, 2.0 / 3.0),
    ]

    # 1. Unconstrained interior minimum
    det = a11 * a22 - a12 * a12
    if det > 1e-12:
        w1_u = (a22 * r1 - a12 * r2) / det
        w2_u = (a11 * r2 - a12 * r1) / det
        if lo <= w1_u <= w2_u <= hi:
            candidates.append((w1_u, w2_u))

    # 2. Edge w1 = lo -> optimize w2 in [lo, hi]
    w2_e1 = float(np.clip((r2 - a12 * lo) / a22, lo, hi))
    candidates.append((lo, w2_e1))

    # 3. Edge w2 = hi -> optimize w1 in [lo, hi]
    w1_e2 = float(np.clip((r1 - a12 * hi) / a11, lo, hi))
    candidates.append((w1_e2, hi))

    # 4. Edge w1 = w2 = w -> optimize w in [lo, hi]
    denom_diag = a11 + 2.0 * a12 + a22
    if denom_diag > 1e-12:
        w_d = float(np.clip((r1 + r2) / denom_diag, lo, hi))
        candidates.append((w_d, w_d))

    best_w1, best_w2 = min(candidates, key=lambda pair: _obj(pair[0], pair[1]))
    # Ensure strict ordering within numerical bounds
    best_w1 = float(np.clip(best_w1, lo, hi))
    best_w2 = float(np.clip(max(best_w2, best_w1), lo, hi))
    return np.array([0.0, best_w1, best_w2, 1.0], dtype=np.float64), duration


def infer_kinematic_time_warp(
    ctrl_mm: np.ndarray,
    *,
    nominal_speed_mm_per_ms: float = 0.06,
    min_duration_ms: float = 5.0,
    eps: float = 1e-3,
) -> tuple[np.ndarray, float]:
    """Infer prior timing via curvature-slowed two-thirds power law (NEVER MEASURED)."""
    s_grid = np.linspace(0.0, 1.0, 33)
    d1 = eval_cubic_bezier_deriv(ctrl_mm, s_grid)
    d2 = eval_cubic_bezier_second_deriv(ctrl_mm, s_grid)
    speed_geom = np.linalg.norm(d1, axis=-1)
    arc_len = cubic_bezier_arc_length(ctrl_mm)
    if arc_len < 1e-6:
        return np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64), min_duration_ms

    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    kappa = cross / np.maximum(speed_geom ** 3, 1e-6)
    # Slow down at high curvature and smooth start/end bell envelope
    end_env = 0.45 + 0.55 * np.sin(np.pi * s_grid)
    v_phys = nominal_speed_mm_per_ms * end_env / ((1.0 + 0.4 * kappa) ** (1.0 / 3.0))
    v_phys = np.maximum(v_phys, 0.008)

    ds_arc = speed_geom * (s_grid[1] - s_grid[0])
    dt = ds_arc / v_phys
    t_cum = np.concatenate([[0.0], np.cumsum(0.5 * (dt[:-1] + dt[1:]))])
    duration = max(float(t_cum[-1]), min_duration_ms)
    t_scaled = t_cum * (duration / max(float(t_cum[-1]), 1e-9))
    w, _ = fit_monotonic_time_warp(s_grid, t_scaled, eps=eps)
    return w, duration


def fit_channel_bernstein(
    s_params: np.ndarray,
    values: np.ndarray,
    *,
    clip_range: tuple[float, float] | None = None,
    ridge: float = 1e-3,
) -> np.ndarray:
    """Fit 4 cubic Bernstein control values to 1D ``(K,)`` or 2D ``(K, D)`` samples."""
    s = np.clip(np.asarray(s_params, dtype=np.float64), 0.0, 1.0)
    vals = np.asarray(values, dtype=np.float64)
    was_1d = vals.ndim == 1
    if was_1d:
        vals = vals[:, None]

    if len(s) == 1:
        ctrl = np.repeat(vals[0:1], 4, axis=0)
    elif len(s) < 4:
        v0, v1 = vals[0], vals[-1]
        ctrl = np.stack([v0, v0 + (v1 - v0) / 3.0, v0 + 2.0 * (v1 - v0) / 3.0, v1], axis=0)
    else:
        b = bernstein_basis_3(s)  # (K, 4)
        # Smoothness regularizer toward linear endpoint interpolation
        v0, v1 = vals[0], vals[-1]
        prior = np.stack([v0, v0 + (v1 - v0) / 3.0, v0 + 2.0 * (v1 - v0) / 3.0, v1], axis=0)
        ata = b.T @ b + ridge * np.eye(4)
        rhs = b.T @ vals + ridge * prior
        ctrl = np.linalg.solve(ata, rhs)

    if clip_range is not None:
        ctrl = np.clip(ctrl, clip_range[0], clip_range[1])
    return ctrl[:, 0] if was_1d else ctrl


# ---------------------------------------------------------------------------
# Raw Stream Splitting & MotorIR Construction
# ---------------------------------------------------------------------------


def split_raw_trajectory(
    xy: np.ndarray,
    pen: np.ndarray,
    *,
    t_ms: np.ndarray | None = None,
    pressure: np.ndarray | None = None,
    tilt_xy: np.ndarray | None = None,
    nib_angle: np.ndarray | None = None,
    node_id: int = 0,
    start_stroke_id: int = 0,
    include_pen_up: bool = False,
) -> list[RawStroke]:
    """Split a continuous raw ``(x, y, t, pen)`` trajectory into ``RawStroke`` objects.

    ``pen`` is boolean or 0/1 where ``pen > 0`` means pen-down contact.
    """
    xy = np.asarray(xy, dtype=np.float64)
    pen_down = np.asarray(pen) > 0
    if len(xy) != len(pen_down):
        raise ValueError("xy and pen must have equal length")

    strokes: list[RawStroke] = []
    n = len(xy)
    i = 0
    stroke_id = start_stroke_id
    while i < n:
        state = bool(pen_down[i])
        j = i + 1
        while j < n and bool(pen_down[j]) == state:
            j += 1
        if state or include_pen_up:
            strokes.append(
                RawStroke(
                    xy=xy[i:j],
                    t_ms=None if t_ms is None else np.asarray(t_ms, dtype=np.float64)[i:j],
                    pressure=None if pressure is None else np.asarray(pressure, dtype=np.float64)[i:j],
                    tilt_xy=None if tilt_xy is None else np.asarray(tilt_xy, dtype=np.float64)[i:j],
                    nib_angle=None if nib_angle is None else np.asarray(nib_angle, dtype=np.float64)[i:j],
                    pen_down=state,
                    node_id=node_id,
                    stroke_id=stroke_id,
                    geometry_obs=int(Observation.MEASURED),
                    timing_obs=int(Observation.MEASURED) if t_ms is not None else int(Observation.UNAVAILABLE),
                    pressure_obs=int(Observation.MEASURED) if pressure is not None else int(Observation.UNAVAILABLE),
                    tilt_obs=int(Observation.MEASURED) if tilt_xy is not None else int(Observation.UNAVAILABLE),
                    nib_angle_obs=int(Observation.MEASURED) if nib_angle is not None else int(Observation.UNAVAILABLE),
                )
            )
            if state:
                stroke_id += 1
        i = j
    return strokes


def _has_valid_measured_timing(t_slice: np.ndarray | None, declared_obs: int | None) -> bool:
    if t_slice is None or len(t_slice) < 2:
        return False
    if declared_obs is not None and declared_obs != int(Observation.MEASURED):
        return False
    dt = float(t_slice[-1] - t_slice[0])
    return np.isfinite(dt) and dt > 1e-6


def _compute_glyph_height_mm(strokes: Sequence[RawStroke]) -> float:
    all_pts = [s.xy for s in strokes if s.pen_down and len(s.xy) > 0]
    if not all_pts:
        all_pts = [s.xy for s in strokes if len(s.xy) > 0]
    if not all_pts:
        return 10.0
    cat = np.concatenate(all_pts, axis=0)
    span_y = float(np.max(cat[:, 1]) - np.min(cat[:, 1]))
    span_x = float(np.max(cat[:, 0]) - np.min(cat[:, 0]))
    return max(span_y, 0.25 * span_x, 1.0)


def fit_strokes_to_motor_ir(
    strokes: Sequence[RawStroke],
    config: BezierFitConfig | None = None,
    *,
    source_provenance: str = "real_single_writer",
    device_calibration: dict[str, Any] | None = None,
    seed: int = 0,
    extra_metadata: dict[str, Any] | None = None,
) -> MotorIR:
    """Fit a sequence of ``RawStroke`` objects into a Contract v1.0 ``MotorIR``.

    Guarantees:
    - Geometry ``B(s)`` fitted strictly from spatial coordinates (timing-independent).
    - ``time_warp`` strictly monotonic ``0 = w0 < w1 <= w2 < w3 = 1``.
    - ``duration_ms > 0`` for every segment.
    - ``pressure`` bounded in ``[0, 1]`` and strictly ``0.0`` for ``AIR_MOVE``/``LIFT``.
    - ``Observation.MEASURED`` set ONLY when real measured data existed for that channel.
    """
    cfg = config or BezierFitConfig()
    glyph_h = _compute_glyph_height_mm(strokes)
    if cfg.relative_error_tol is not None:
        fit_tol = max(cfg.min_error_mm, cfg.relative_error_tol * glyph_h)
    else:
        fit_tol = cfg.max_error_mm

    node_ids: list[int] = []
    stroke_ids: list[int] = []
    operations: list[int] = []
    beziers: list[np.ndarray] = []
    durations: list[float] = []
    time_warps: list[np.ndarray] = []
    pressures: list[np.ndarray] = []
    tilts: list[np.ndarray] = []
    nib_angles: list[np.ndarray] = []
    observations: list[np.ndarray] = []
    confidences: list[np.ndarray] = []

    prev_end_pt: np.ndarray | None = None
    prev_end_t: float | None = None
    prev_t_measured = False
    prev_node_id = 0

    for s_idx, stroke in enumerate(strokes):
        sid = stroke.stroke_id if stroke.stroke_id is not None else s_idx
        pieces = fit_polyline_to_beziers(stroke.xy, cfg, max_error_mm=fit_tol)

        # Optional AIR_MOVE linking previous pen-down stroke to this stroke
        if (
            cfg.emit_air_moves
            and stroke.pen_down
            and prev_end_pt is not None
            and len(pieces) > 0
        ):
            start_pt = pieces[0].ctrl_mm[0]
            air_ctrl = np.stack(
                [
                    prev_end_pt,
                    prev_end_pt + (start_pt - prev_end_pt) / 3.0,
                    prev_end_pt + 2.0 * (start_pt - prev_end_pt) / 3.0,
                    start_pt,
                ],
                axis=0,
            )
            air_dist = float(np.linalg.norm(start_pt - prev_end_pt))
            cur_t_measured = (
                stroke.t_ms is not None
                and (stroke.timing_obs is None or stroke.timing_obs == int(Observation.MEASURED))
            )
            obs_air = np.full(7, int(Observation.UNAVAILABLE), dtype=np.uint8)
            conf_air = np.zeros(7, dtype=np.float32)
            # Air-move path is synthesized straight connector unless pen-up was measured
            obs_air[CH_GEOMETRY] = int(Observation.INFERRED)
            conf_air[CH_GEOMETRY] = 0.25

            if prev_t_measured and cur_t_measured and prev_end_t is not None and stroke.t_ms is not None:
                gap_ms = float(stroke.t_ms[0] - prev_end_t)
                if np.isfinite(gap_ms) and gap_ms > 1e-3:
                    air_dur = max(gap_ms, cfg.min_duration_ms)
                    obs_air[CH_DURATION] = int(Observation.MEASURED)
                    conf_air[CH_DURATION] = 1.0
                else:
                    air_dur = max(air_dist / cfg.air_speed_mm_per_ms, cfg.min_duration_ms)
                    obs_air[CH_DURATION] = int(Observation.INFERRED if cfg.infer_missing_kinematics else Observation.UNAVAILABLE)
                    conf_air[CH_DURATION] = 0.25 if cfg.infer_missing_kinematics else 0.0
            else:
                air_dur = max(air_dist / cfg.air_speed_mm_per_ms, cfg.min_duration_ms)
                obs_air[CH_DURATION] = int(Observation.INFERRED if cfg.infer_missing_kinematics else Observation.UNAVAILABLE)
                conf_air[CH_DURATION] = 0.25 if cfg.infer_missing_kinematics else 0.0

            node_ids.append(prev_node_id)
            stroke_ids.append(sid)
            operations.append(int(Operation.AIR_MOVE))
            beziers.append(air_ctrl)
            durations.append(air_dur)
            time_warps.append(np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64))
            pressures.append(np.zeros(4, dtype=np.float64))  # Pen-up MUST be 0
            tilts.append(np.zeros((4, 2), dtype=np.float64))
            nib_angles.append(np.zeros(4, dtype=np.float64))
            observations.append(obs_air)
            confidences.append(conf_air)

        for piece in pieces:
            raw_sl = slice(piece.raw_start_idx, piece.raw_end_idx + 1)
            raw_xy_piece = stroke.xy[raw_sl]
            # Project original raw points onto fitted Bézier to align auxiliary channels
            if piece.is_dot or len(raw_xy_piece) <= 1:
                s_piece = np.linspace(0.0, 1.0, len(raw_xy_piece))
            else:
                s_piece, _ = project_points_to_cubic_bezier(piece.ctrl_mm, raw_xy_piece, n_grid=33, n_newton=2)
                s_piece[0] = 0.0
                s_piece[-1] = 1.0
                s_piece = np.maximum.accumulate(s_piece)

            obs = np.full(7, int(Observation.UNAVAILABLE), dtype=np.uint8)
            conf = np.zeros(7, dtype=np.float32)

            # Geometry observation
            obs[CH_GEOMETRY] = int(stroke.geometry_obs)
            conf[CH_GEOMETRY] = 1.0 if stroke.geometry_obs == int(Observation.MEASURED) else 0.5

            # Timing & monotonic time-warp
            t_slice = None if stroke.t_ms is None else stroke.t_ms[raw_sl]
            if _has_valid_measured_timing(t_slice, stroke.timing_obs):
                assert t_slice is not None
                tw, dur_ms = fit_monotonic_time_warp(s_piece, t_slice, eps=cfg.time_warp_eps)
                dur_ms = max(dur_ms, cfg.min_duration_ms)
                obs[CH_DURATION] = int(Observation.MEASURED)
                obs[CH_TIME_WARP] = int(Observation.MEASURED)
                conf[CH_DURATION] = 1.0
                conf[CH_TIME_WARP] = 1.0
            elif cfg.infer_missing_kinematics:
                tw, dur_ms = infer_kinematic_time_warp(
                    piece.ctrl_mm,
                    nominal_speed_mm_per_ms=cfg.nominal_speed_mm_per_ms,
                    min_duration_ms=cfg.min_duration_ms,
                    eps=cfg.time_warp_eps,
                )
                obs[CH_DURATION] = int(Observation.INFERRED)
                obs[CH_TIME_WARP] = int(Observation.INFERRED)
                conf[CH_DURATION] = 0.35
                conf[CH_TIME_WARP] = 0.35
            else:
                tw = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
                dur_ms = max(piece.arc_length_mm / cfg.nominal_speed_mm_per_ms, cfg.min_duration_ms)
                obs[CH_DURATION] = int(Observation.UNAVAILABLE)
                obs[CH_TIME_WARP] = int(Observation.UNAVAILABLE)
                conf[CH_DURATION] = 0.0
                conf[CH_TIME_WARP] = 0.0

            # Determine Operation
            if stroke.operation is not None:
                op = int(stroke.operation)
            elif not stroke.pen_down:
                op = int(Operation.AIR_MOVE)
            elif piece.is_dot:
                op = int(Operation.DOT)
            else:
                op = int(Operation.DRAW)

            # Pressure
            if op in (int(Operation.AIR_MOVE), int(Operation.LIFT)):
                p_ctrl = np.zeros(4, dtype=np.float64)
                obs[CH_PRESSURE] = int(Observation.UNAVAILABLE)
                conf[CH_PRESSURE] = 0.0
            elif stroke.pressure is not None:
                p_ctrl = fit_channel_bernstein(s_piece, stroke.pressure[raw_sl], clip_range=(0.0, 1.0))
                p_obs = int(Observation.MEASURED) if stroke.pressure_obs is None else int(stroke.pressure_obs)
                obs[CH_PRESSURE] = p_obs
                conf[CH_PRESSURE] = 1.0 if p_obs == int(Observation.MEASURED) else 0.5
            else:
                p_ctrl = np.full(4, cfg.default_pressure, dtype=np.float64)
                obs[CH_PRESSURE] = int(Observation.UNAVAILABLE)
                conf[CH_PRESSURE] = 0.0

            # Tilt XY
            if stroke.tilt_xy is not None:
                tilt_ctrl = fit_channel_bernstein(s_piece, stroke.tilt_xy[raw_sl])
                t_obs = int(Observation.MEASURED) if stroke.tilt_obs is None else int(stroke.tilt_obs)
                obs[CH_TILT_X] = t_obs
                obs[CH_TILT_Y] = t_obs
                c_val = 1.0 if t_obs == int(Observation.MEASURED) else 0.5
                conf[CH_TILT_X] = c_val
                conf[CH_TILT_Y] = c_val
            else:
                tilt_ctrl = np.zeros((4, 2), dtype=np.float64)
                obs[CH_TILT_X] = int(Observation.UNAVAILABLE)
                obs[CH_TILT_Y] = int(Observation.UNAVAILABLE)
                conf[CH_TILT_X] = 0.0
                conf[CH_TILT_Y] = 0.0

            # Nib angle
            if stroke.nib_angle is not None:
                nib_ctrl = fit_channel_bernstein(s_piece, stroke.nib_angle[raw_sl])
                n_obs = int(Observation.MEASURED) if stroke.nib_angle_obs is None else int(stroke.nib_angle_obs)
                obs[CH_NIB_ANGLE] = n_obs
                conf[CH_NIB_ANGLE] = 1.0 if n_obs == int(Observation.MEASURED) else 0.5
            else:
                nib_ctrl = np.zeros(4, dtype=np.float64)
                obs[CH_NIB_ANGLE] = int(Observation.UNAVAILABLE)
                conf[CH_NIB_ANGLE] = 0.0

            node_ids.append(int(stroke.node_id))
            stroke_ids.append(int(sid))
            operations.append(op)
            beziers.append(piece.ctrl_mm)
            durations.append(float(dur_ms))
            time_warps.append(tw)
            pressures.append(p_ctrl)
            tilts.append(tilt_ctrl)
            nib_angles.append(nib_ctrl)
            observations.append(obs)
            confidences.append(conf)

        if stroke.pen_down and len(pieces) > 0:
            prev_end_pt = pieces[-1].ctrl_mm[-1]
            prev_node_id = int(stroke.node_id)
            if stroke.t_ms is not None and (
                stroke.timing_obs is None or stroke.timing_obs == int(Observation.MEASURED)
            ):
                prev_end_t = float(stroke.t_ms[-1])
                prev_t_measured = True
            else:
                prev_end_t = None
                prev_t_measured = False

    n_seg = len(beziers)
    meta = default_motor_metadata(
        {
            "coordinate_unit": "mm",
            "source_provenance": source_provenance,
            "device_calibration": device_calibration or {},
            "seed": int(seed),
            **(extra_metadata or {}),
        }
    )

    if n_seg == 0:
        return MotorIR.empty(metadata=meta)

    return MotorIR(
        node_id=np.asarray(node_ids, dtype=np.int32),
        stroke_id=np.asarray(stroke_ids, dtype=np.int32),
        operation=np.asarray(operations, dtype=np.uint8),
        bezier_mm=np.asarray(beziers, dtype=np.float32),
        duration_ms=np.asarray(durations, dtype=np.float32),
        time_warp=np.asarray(time_warps, dtype=np.float32),
        pressure=np.asarray(pressures, dtype=np.float32),
        tilt_xy=np.asarray(tilts, dtype=np.float32),
        nib_angle=np.asarray(nib_angles, dtype=np.float32),
        observation=np.asarray(observations, dtype=np.uint8),
        confidence=np.asarray(confidences, dtype=np.float32),
        metadata=meta,
    )


def fit_raw_trajectory_to_motor_ir(
    xy: np.ndarray,
    pen: np.ndarray,
    *,
    t_ms: np.ndarray | None = None,
    pressure: np.ndarray | None = None,
    tilt_xy: np.ndarray | None = None,
    nib_angle: np.ndarray | None = None,
    node_id: int = 0,
    config: BezierFitConfig | None = None,
    source_provenance: str = "real_single_writer",
    seed: int = 0,
) -> MotorIR:
    """Convenience wrapper from raw ``(x, y, t, pen)`` streams to ``MotorIR``."""
    strokes = split_raw_trajectory(
        xy=xy,
        pen=pen,
        t_ms=t_ms,
        pressure=pressure,
        tilt_xy=tilt_xy,
        nib_angle=nib_angle,
        node_id=node_id,
    )
    return fit_strokes_to_motor_ir(
        strokes,
        config=config,
        source_provenance=source_provenance,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# E01 Quantitative Evaluation & Exact Serialized Byte Compression
# ---------------------------------------------------------------------------


def _serialize_npz_bytes(arrays: dict[str, np.ndarray], *, compressed: bool = True) -> int:
    buf = io.BytesIO()
    if compressed:
        np.savez_compressed(buf, **arrays)
    else:
        np.savez(buf, **arrays)
    return buf.tell()


def motor_ir_exact_byte_sizes(motor_ir: MotorIR) -> tuple[int, int, int]:
    """Compute exact byte counts for MotorIR including ALL channel overhead.

    Returns ``(all_channels_raw_bytes, geom_time_raw_bytes, compressed_npz_bytes)``.
    """
    meta_bytes = json.dumps(motor_ir.metadata, sort_keys=True, ensure_ascii=False).encode("utf-8")
    all_arrays = {
        "node_id": np.asarray(motor_ir.node_id, dtype=np.int32),
        "stroke_id": np.asarray(motor_ir.stroke_id, dtype=np.int32),
        "operation": np.asarray(motor_ir.operation, dtype=np.uint8),
        "bezier_mm": np.asarray(motor_ir.bezier_mm, dtype=np.float32),
        "duration_ms": np.asarray(motor_ir.duration_ms, dtype=np.float32),
        "time_warp": np.asarray(motor_ir.time_warp, dtype=np.float32),
        "pressure": np.asarray(motor_ir.pressure, dtype=np.float32),
        "tilt_xy": np.asarray(motor_ir.tilt_xy, dtype=np.float32),
        "nib_angle": np.asarray(motor_ir.nib_angle, dtype=np.float32),
        "observation": np.asarray(motor_ir.observation, dtype=np.uint8),
        "confidence": np.asarray(motor_ir.confidence, dtype=np.float32),
        "metadata_json": np.frombuffer(meta_bytes, dtype=np.uint8),
    }
    all_raw = sum(arr.nbytes for arr in all_arrays.values())
    geom_time_raw = (
        all_arrays["node_id"].nbytes
        + all_arrays["stroke_id"].nbytes
        + all_arrays["operation"].nbytes
        + all_arrays["bezier_mm"].nbytes
        + all_arrays["duration_ms"].nbytes
        + all_arrays["time_warp"].nbytes
        + all_arrays["observation"].nbytes
    )
    npz_bytes = motor_ir.serialized_bytes(compressed=True)
    return int(all_raw), int(geom_time_raw), int(npz_bytes)


def raw_strokes_exact_byte_sizes(strokes: Sequence[RawStroke]) -> tuple[int, int]:
    """Compute exact raw trajectory byte size (payload sum + compressed .npz)."""
    xy_list, t_list, p_list, tilt_list, nib_list, sid_list, pen_list = [], [], [], [], [], [], []
    has_t = any(s.t_ms is not None for s in strokes)
    has_p = any(s.pressure is not None for s in strokes)
    has_tilt = any(s.tilt_xy is not None for s in strokes)
    has_nib = any(s.nib_angle is not None for s in strokes)

    for idx, s in enumerate(strokes):
        n = len(s.xy)
        xy_list.append(s.xy.astype(np.float32))
        sid_list.append(np.full(n, idx, dtype=np.int32))
        pen_list.append(np.full(n, 1 if s.pen_down else 0, dtype=np.uint8))
        if has_t:
            t_list.append(
                s.t_ms.astype(np.float32) if s.t_ms is not None else np.full(n, np.nan, dtype=np.float32)
            )
        if has_p:
            p_list.append(
                s.pressure.astype(np.float32) if s.pressure is not None else np.full(n, np.nan, dtype=np.float32)
            )
        if has_tilt:
            tilt_list.append(
                s.tilt_xy.astype(np.float32) if s.tilt_xy is not None else np.full((n, 2), np.nan, dtype=np.float32)
            )
        if has_nib:
            nib_list.append(
                s.nib_angle.astype(np.float32) if s.nib_angle is not None else np.full(n, np.nan, dtype=np.float32)
            )

    if not xy_list:
        return 0, 0

    arrays: dict[str, np.ndarray] = {
        "xy": np.concatenate(xy_list, axis=0),
        "stroke_id": np.concatenate(sid_list, axis=0),
        "pen": np.concatenate(pen_list, axis=0),
    }
    if has_t:
        arrays["t_ms"] = np.concatenate(t_list, axis=0)
    if has_p:
        arrays["pressure"] = np.concatenate(p_list, axis=0)
    if has_tilt:
        arrays["tilt_xy"] = np.concatenate(tilt_list, axis=0)
    if has_nib:
        arrays["nib_angle"] = np.concatenate(nib_list, axis=0)

    raw_sum = sum(arr.nbytes for arr in arrays.values())
    npz_bytes = _serialize_npz_bytes(arrays, compressed=True)
    return int(raw_sum), int(npz_bytes)


def audit_observation_provenance(strokes: Sequence[RawStroke], motor_ir: MotorIR) -> int:
    """Count fabricated ``Observation.MEASURED`` flags (MUST always be 0)."""
    stroke_by_id = {
        (s.stroke_id if s.stroke_id is not None else i): s for i, s in enumerate(strokes)
    }
    fabricated = 0
    for seg_i in range(len(motor_ir.operation)):
        op = int(motor_ir.operation[seg_i])
        obs = motor_ir.observation[seg_i]
        sid = int(motor_ir.stroke_id[seg_i])
        stroke = stroke_by_id.get(sid)
        if op in (int(Operation.AIR_MOVE), int(Operation.LIFT)):
            if int(obs[CH_PRESSURE]) == int(Observation.MEASURED):
                fabricated += 1
            if int(obs[CH_TIME_WARP]) == int(Observation.MEASURED):
                fabricated += 1
            continue
        if stroke is None:
            continue
        if int(obs[CH_DURATION]) == int(Observation.MEASURED) and stroke.t_ms is None:
            fabricated += 1
        if int(obs[CH_TIME_WARP]) == int(Observation.MEASURED) and stroke.t_ms is None:
            fabricated += 1
        if int(obs[CH_PRESSURE]) == int(Observation.MEASURED) and stroke.pressure is None:
            fabricated += 1
        if (
            int(obs[CH_TILT_X]) == int(Observation.MEASURED)
            or int(obs[CH_TILT_Y]) == int(Observation.MEASURED)
        ) and stroke.tilt_xy is None:
            fabricated += 1
        if int(obs[CH_NIB_ANGLE]) == int(Observation.MEASURED) and stroke.nib_angle is None:
            fabricated += 1
    return fabricated


def evaluate_e01_fit(
    strokes: Sequence[RawStroke],
    motor_ir: MotorIR,
    *,
    glyph_height_mm: float | None = None,
) -> E01Metrics:
    """Measure E01 geometric error, timing error, and exact byte compression."""
    gh = _compute_glyph_height_mm(strokes) if glyph_height_mm is None else float(glyph_height_mm)
    gh = max(gh, 1e-6)

    draw_ops = {int(Operation.DRAW), int(Operation.DOT), int(Operation.RETRACE), int(Operation.CROSS_OUT)}
    geom_errors: list[np.ndarray] = []
    timing_errors: list[np.ndarray] = []
    num_raw_points = 0

    for i, stroke in enumerate(strokes):
        if not stroke.pen_down:
            continue
        num_raw_points += len(stroke.xy)
        sid = stroke.stroke_id if stroke.stroke_id is not None else i
        seg_mask = (motor_ir.stroke_id == sid) & np.isin(motor_ir.operation, list(draw_ops))
        seg_indices = np.flatnonzero(seg_mask)
        if len(seg_indices) == 0:
            continue

        # Compute min distance from each raw point to any segment of this stroke
        min_dists = np.full(len(stroke.xy), np.inf, dtype=np.float64)
        best_seg_local = np.zeros(len(stroke.xy), dtype=np.int64)
        best_s = np.zeros(len(stroke.xy), dtype=np.float64)

        for local_k, seg_idx in enumerate(seg_indices):
            s_proj, dists = project_points_to_cubic_bezier(
                motor_ir.bezier_mm[seg_idx], stroke.xy, n_grid=49, n_newton=3
            )
            better = dists < min_dists
            min_dists[better] = dists[better]
            best_seg_local[better] = local_k
            best_s[better] = s_proj[better]
        geom_errors.append(min_dists)

        # Timing reconstruction error if timing is MEASURED on all pieces of this stroke
        if (
            stroke.t_ms is not None
            and len(stroke.t_ms) >= 2
            and float(stroke.t_ms[-1] - stroke.t_ms[0]) > 1e-6
            and np.all(motor_ir.observation[seg_indices, CH_TIME_WARP] == int(Observation.MEASURED))
        ):
            total_dur = float(stroke.t_ms[-1] - stroke.t_ms[0])
            seg_durs = motor_ir.duration_ms[seg_indices].astype(np.float64)
            seg_starts = np.concatenate([[0.0], np.cumsum(seg_durs[:-1])])
            t_pred = np.zeros(len(stroke.t_ms), dtype=np.float64)
            for local_k, seg_idx in enumerate(seg_indices):
                pts_k = best_seg_local == local_k
                if np.any(pts_k):
                    tau_k = eval_time_warp(motor_ir.time_warp[seg_idx], best_s[pts_k])
                    t_pred[pts_k] = seg_starts[local_k] + seg_durs[local_k] * tau_k
            t_true = stroke.t_ms - stroke.t_ms[0]
            # Normalize by total stroke duration
            timing_errors.append(np.abs(t_pred - t_true) / max(total_dur, 1e-6))

    all_geom = np.concatenate(geom_errors) if geom_errors else np.zeros(1, dtype=np.float64)
    med_mm = float(np.median(all_geom))
    p95_mm = float(np.percentile(all_geom, 95))
    max_mm = float(np.max(all_geom))
    mean_mm = float(np.mean(all_geom))

    if timing_errors:
        all_t = np.concatenate(timing_errors)
        med_t = float(np.median(all_t))
        p95_t = float(np.percentile(all_t, 95))
    else:
        med_t = None
        p95_t = None

    raw_bytes, raw_npz = raw_strokes_exact_byte_sizes(strokes)
    ir_all_bytes, ir_gt_bytes, ir_npz = motor_ir_exact_byte_sizes(motor_ir)
    num_draw_segs = int(np.sum(np.isin(motor_ir.operation, list(draw_ops))))
    num_total_segs = int(len(motor_ir.operation))
    num_pen_down_strokes = max(1, sum(1 for s in strokes if s.pen_down))

    return E01Metrics(
        num_strokes=sum(1 for s in strokes if s.pen_down),
        num_draw_segments=num_draw_segs,
        num_total_segments=num_total_segs,
        num_raw_points=num_raw_points,
        glyph_height_mm=gh,
        median_geom_err_mm=med_mm,
        p95_geom_err_mm=p95_mm,
        max_geom_err_mm=max_mm,
        mean_geom_err_mm=mean_mm,
        median_geom_err_norm=med_mm / gh,
        p95_geom_err_norm=p95_mm / gh,
        max_geom_err_norm=max_mm / gh,
        median_timing_err_norm=med_t,
        p95_timing_err_norm=p95_t,
        raw_payload_bytes=raw_bytes,
        motor_ir_all_channels_bytes=ir_all_bytes,
        motor_ir_geom_time_bytes=ir_gt_bytes,
        raw_npz_bytes=raw_npz,
        motor_ir_npz_bytes=ir_npz,
        compression_ratio_all_channels=raw_bytes / max(ir_all_bytes, 1),
        compression_ratio_geom_time=raw_bytes / max(ir_gt_bytes, 1),
        compression_ratio_npz=raw_npz / max(ir_npz, 1),
        segments_per_stroke=num_draw_segs / num_pen_down_strokes,
        points_per_segment=num_raw_points / max(num_draw_segs, 1),
        fabricated_measured_count=audit_observation_provenance(strokes, motor_ir),
    )


def evaluate_e01_corpus(
    samples: Sequence[tuple[Sequence[RawStroke], MotorIR, float | None]],
) -> dict[str, Any]:
    """Aggregate E01 metrics across a corpus using median glyph height normalization."""
    if not samples:
        raise ValueError("samples must be non-empty")

    heights = [
        _compute_glyph_height_mm(st) if gh is None else float(gh)
        for st, _, gh in samples
    ]
    median_gh = max(float(np.median(heights)), 1e-6)

    per_sample = [
        evaluate_e01_fit(st, ir, glyph_height_mm=median_gh)
        for st, ir, _ in samples
    ]
    med_geom_errs = [m.median_geom_err_norm for m in per_sample]
    p95_geom_errs = [m.p95_geom_err_norm for m in per_sample]
    t_meds = [m.median_timing_err_norm for m in per_sample if m.median_timing_err_norm is not None]
    t_p95s = [m.p95_timing_err_norm for m in per_sample if m.p95_timing_err_norm is not None]

    total_raw_bytes = sum(m.raw_payload_bytes for m in per_sample)
    total_ir_all_bytes = sum(m.motor_ir_all_channels_bytes for m in per_sample)
    total_ir_gt_bytes = sum(m.motor_ir_geom_time_bytes for m in per_sample)
    total_raw_npz = sum(m.raw_npz_bytes for m in per_sample)
    total_ir_npz = sum(m.motor_ir_npz_bytes for m in per_sample)
    total_fabricated = sum(m.fabricated_measured_count for m in per_sample)

    # Sharded corpus-level .npz comparison (amortizing ZIP/.npy headers as stored in shards/)
    all_raw_strokes = [st for strokes_i, _, _ in samples for st in strokes_i]
    _, sharded_raw_npz = raw_strokes_exact_byte_sizes(all_raw_strokes)
    concat_ir = MotorIR.concat([ir for _, ir, _ in samples], reindex_strokes=True)
    sharded_ir_npz = concat_ir.serialized_bytes(compressed=True)

    corpus_median_geom_err = float(np.median(med_geom_errs))
    corpus_p95_geom_err = float(np.percentile(p95_geom_errs, 95))

    return {
        "num_samples": len(per_sample),
        "median_glyph_height_mm": median_gh,
        "median_geom_err_norm": corpus_median_geom_err,
        "p95_geom_err_norm": corpus_p95_geom_err,
        "median_timing_err_norm": float(np.median(t_meds)) if t_meds else None,
        "p95_timing_err_norm": float(np.percentile(t_p95s, 95)) if t_p95s else None,
        "total_raw_payload_bytes": total_raw_bytes,
        "total_motor_ir_all_channels_bytes": total_ir_all_bytes,
        "total_motor_ir_geom_time_bytes": total_ir_gt_bytes,
        "total_raw_npz_bytes": total_raw_npz,
        "total_motor_ir_npz_bytes": total_ir_npz,
        "sharded_raw_npz_bytes": sharded_raw_npz,
        "sharded_motor_ir_npz_bytes": sharded_ir_npz,
        "compression_ratio_all_channels": total_raw_bytes / max(total_ir_all_bytes, 1),
        "compression_ratio_geom_time": total_raw_bytes / max(total_ir_gt_bytes, 1),
        "compression_ratio_npz_per_sample": total_raw_npz / max(total_ir_npz, 1),
        "compression_ratio_npz_sharded": sharded_raw_npz / max(sharded_ir_npz, 1),
        "mean_segments_per_stroke": float(np.mean([m.segments_per_stroke for m in per_sample])),
        "mean_points_per_segment": float(np.mean([m.points_per_segment for m in per_sample])),
        "fabricated_measured_count": total_fabricated,
        "e01_geom_gate_pass": bool(corpus_median_geom_err < 0.01 and total_fabricated == 0),
    }
