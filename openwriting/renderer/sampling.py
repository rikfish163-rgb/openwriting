"""Differentiable cubic Bézier evaluation, monotonic time-warp kinematics,
arc-length quadrature, and world-space procedural noise for OpenWriting's renderer.

All spatial coordinates are in millimeters (mm), top-left origin, +X right, +Y down.
All operations preserve exact PyTorch autograd gradients when given torch.Tensor inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
from torch import Tensor

from openwriting.contracts.motor_ir import (
    CONTACT_OPERATIONS,
    PEN_UP_OPERATIONS,
    MotorIR,
    Operation,
)

# Operation integer codes frozen by Contract v1.0
OP_CONTACT = int(Operation.CONTACT)
OP_DRAW = int(Operation.DRAW)
OP_LIFT = int(Operation.LIFT)
OP_AIR_MOVE = int(Operation.AIR_MOVE)
OP_DOT = int(Operation.DOT)
OP_RETRACE = int(Operation.RETRACE)
OP_CROSS_OUT = int(Operation.CROSS_OUT)

PEN_UP_OPS = tuple(sorted(PEN_UP_OPERATIONS))
INK_DEPOSIT_OPS = tuple(sorted(CONTACT_OPERATIONS))


def to_tensor(
    x: Any,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Convert numpy/python/torch array to a torch.Tensor without breaking autograd."""
    if isinstance(x, Tensor):
        return x.to(device=device if device is not None else x.device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def is_ink_operation(operation: Tensor) -> Tensor:
    """Return boolean mask [S] that is True ONLY for pen-down ink-depositing operations.

    Strictly False for LIFT (2) and AIR_MOVE (3).
    """
    op_int = operation.to(torch.int64)
    return (op_int != OP_LIFT) & (op_int != OP_AIR_MOVE)


def is_dot_operation(operation: Tensor) -> Tensor:
    """Return boolean mask [S] identifying DOT (4) operations."""
    return operation.to(torch.int64) == OP_DOT


def cubic_bernstein_basis(s: Tensor) -> Tensor:
    """Evaluate cubic Bernstein basis [..., 4] for parameter s in [0, 1]."""
    om = 1.0 - s
    b0 = om * om * om
    b1 = 3.0 * om * om * s
    b2 = 3.0 * om * s * s
    b3 = s * s * s
    return torch.stack((b0, b1, b2, b3), dim=-1)


def eval_cubic_bernstein(controls: Tensor, s: Tensor) -> Tensor:
    """Evaluate 1D or multi-dimensional cubic Bernstein polynomial at s.

    Args:
        controls: [..., 4] or [..., 4, C] control values.
        s: [..., M] or [M] parameter values in [0, 1].

    Returns:
        Evaluated values with shape [..., M] (if controls is [..., 4])
        or [..., M, C] (if controls is [..., 4, C]).
    """
    basis = cubic_bernstein_basis(s)  # [..., M, 4] or [M, 4]
    if controls.ndim == 2:
        # controls: [S, 4], s: [M] or [S, M]
        if basis.ndim == 2:
            return torch.einsum("sk,mk->sm", controls, basis)
        return torch.einsum("sk,smk->sm", controls, basis)
    if controls.ndim == 3:
        # controls: [S, 4, C], s: [M] or [S, M]
        if basis.ndim == 2:
            return torch.einsum("skc,mk->smc", controls, basis)
        return torch.einsum("skc,smk->smc", controls, basis)
    # Generic batched path
    if controls.shape[-1] == 4:
        return torch.einsum("...k,...mk->...m", controls, basis)
    return torch.einsum("...kc,...mk->...mc", controls, basis)


def eval_cubic_bezier(
    bezier_mm: Tensor,
    s: Tensor,
    *,
    eps: float = 1e-8,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Differentiably evaluate cubic Bézier position, derivatives, tangent, normal, and curvature.

    Args:
        bezier_mm: [S, 4, 2] cubic Bézier control points P0, P1, P2, P3 in mm.
        s: [M] or [S, M] evaluation parameter(s) in [0, 1].
        eps: Small positive smoothing constant preventing 0/0 gradients at degenerate strokes.

    Returns:
        pos: [S, M, 2] positions B(s) in mm.
        d1: [S, M, 2] first derivative B'(s) in mm / unit-s.
        d2: [S, M, 2] second derivative B''(s) in mm / unit-s^2.
        speed_s: [S, M] parametric arc-length speed ||B'(s)|| (smooth).
        tangent: [S, M, 2] unit tangent vector T(s).
        normal: [S, M, 2] unit normal vector N(s) = (-T_y, T_x).
        signed_curvature: [S, M] signed curvature kappa(s) in mm^-1.
    """
    if s.ndim == 1:
        s_exp = s.unsqueeze(0)  # [1, M]
    else:
        s_exp = s  # [S, M]

    om = 1.0 - s_exp
    p0 = bezier_mm[:, 0:1, :]  # [S, 1, 2]
    p1 = bezier_mm[:, 1:2, :]
    p2 = bezier_mm[:, 2:3, :]
    p3 = bezier_mm[:, 3:4, :]

    s1 = s_exp.unsqueeze(-1)  # [1 or S, M, 1]
    om1 = om.unsqueeze(-1)

    # B(s)
    pos = (
        (om1 * om1 * om1) * p0
        + (3.0 * om1 * om1 * s1) * p1
        + (3.0 * om1 * s1 * s1) * p2
        + (s1 * s1 * s1) * p3
    )

    # B'(s) = 3[(1-s)^2 (P1-P0) + 2(1-s)s (P2-P1) + s^2 (P3-P2)]
    dp0 = p1 - p0
    dp1 = p2 - p1
    dp2 = p3 - p2
    d1 = 3.0 * ((om1 * om1) * dp0 + (2.0 * om1 * s1) * dp1 + (s1 * s1) * dp2)

    # B''(s) = 6[(1-s)(P2 - 2P1 + P0) + s(P3 - 2P2 + P1)]
    d2 = 6.0 * (om1 * (dp1 - dp0) + s1 * (dp2 - dp1))

    # Smooth ||B'(s)||
    d1_sq = (d1 * d1).sum(dim=-1)  # [S, M]
    speed_s = torch.sqrt(d1_sq + eps * eps)

    tangent = d1 / speed_s.unsqueeze(-1)
    normal = torch.stack((-tangent[..., 1], tangent[..., 0]), dim=-1)

    # Signed curvature: (x' y'' - y' x'') / (||B'||^2 + eps_k^2)^(3/2)
    cross = d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0]
    denom = torch.pow(d1_sq + 1e-6, 1.5)
    signed_curvature = cross / denom

    return pos, d1, d2, speed_s, tangent, normal, signed_curvature


def evaluate_time_warp(
    time_warp: Tensor,
    s: Tensor,
    *,
    eps_smooth: float = 1e-4,
    min_increment: float = 1e-3,
) -> tuple[Tensor, Tensor]:
    """Evaluate strictly monotonic normalized time t(s) in [0, 1] and its derivative dt/ds > 0.

    `time_warp` has shape [S, 4] representing monotone cubic Bernstein knots
    [tau_0, tau_1, tau_2, tau_3] (e.g. [0, 1/3, 2/3, 1] for constant parametric speed).
    To guarantee strict monotonicity even under noisy or unconstrained predictions
    while staying C^inf differentiable:
      1. Take finite differences raw_d = [tau_1-tau_0, tau_2-tau_1, tau_3-tau_2].
      2. Smoothly map raw_d to strictly positive increments via
         d_pos = 0.5 * (raw_d + sqrt(raw_d^2 + eps^2)) + min_increment.
      3. Normalize increments w = d_pos / sum(d_pos), defining exact monotone
         cubic Bernstein knots [0, w0, w0+w1, 1].
    This is exact for identity warp [0, 1/3, 2/3, 1] (yielding t(s)=s, dt/ds=1),
    gracefully falls back to linear warp when time_warp is all zeros, and guarantees
    dt/ds > 0 everywhere.

    Returns:
        t_norm: [S, M] strictly monotonic normalized time in [0, 1].
        dt_ds: [S, M] strictly positive derivative dt/ds.
    """
    if s.ndim == 1:
        s_exp = s.unsqueeze(0)  # [1, M]
    else:
        s_exp = s  # [S, M]

    raw_d = time_warp[:, 1:] - time_warp[:, :-1]  # [S, 3]
    d_pos = 0.5 * (raw_d + torch.sqrt(raw_d * raw_d + eps_smooth * eps_smooth)) + min_increment
    w = d_pos / d_pos.sum(dim=-1, keepdim=True)  # [S, 3], sum == 1

    # Cumulative Bernstein knots: tau = [0, w0, w0+w1, 1]
    zeros = torch.zeros((w.shape[0], 1), dtype=w.dtype, device=w.device)
    ones = torch.ones((w.shape[0], 1), dtype=w.dtype, device=w.device)
    tau = torch.cat((zeros, w[:, 0:1], w[:, 0:1] + w[:, 1:2], ones), dim=-1)  # [S, 4]

    om = 1.0 - s_exp
    # Cubic Bernstein t(s)
    t_norm = (
        (om * om * om) * tau[:, 0:1]
        + (3.0 * om * om * s_exp) * tau[:, 1:2]
        + (3.0 * om * s_exp * s_exp) * tau[:, 2:3]
        + (s_exp * s_exp * s_exp) * tau[:, 3:4]
    )

    # Exact derivative: t'(s) = 3 * [w0 (1-s)^2 + 2 w1 (1-s) s + w2 s^2] > 0
    dt_ds = 3.0 * (
        w[:, 0:1] * (om * om)
        + 2.0 * w[:, 1:2] * (om * s_exp)
        + w[:, 2:3] * (s_exp * s_exp)
    )
    return t_norm, dt_ds


def derive_physical_velocity(
    d1_mm: Tensor,
    speed_s_mm: Tensor,
    duration_ms: Tensor,
    dt_ds: Tensor,
    *,
    min_duration_ms: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Derive exact physical pen-tip velocity v(s) = B'(s) / (T * dt/ds) in mm/s.

    Velocity is ALWAYS derived from geometry B'(s), duration_ms, and monotonic t'(s),
    never supplied independently.

    Returns:
        velocity_vec_mm_s: [S, M, 2] velocity vector in mm/s.
        speed_mm_s: [S, M] scalar speed ||v(s)|| in mm/s.
    """
    # Smooth positive floor on duration_s
    dur_safe_ms = torch.clamp(duration_ms, min=min_duration_ms)
    duration_s = dur_safe_ms.unsqueeze(-1) * 1e-3  # [S, 1]
    dt_phys_ds = duration_s * dt_ds  # [S, M] in seconds per unit s
    velocity_vec = d1_mm / dt_phys_ds.unsqueeze(-1)
    speed_mm_s = speed_s_mm / dt_phys_ds
    return velocity_vec, speed_mm_s


def quadrature_nodes_weights(
    num_samples: int,
    *,
    rule: str = "midpoint",
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor]:
    """Return quadrature nodes s_j in (0, 1) and parametric weights w_j summing to 1.

    Supported rules:
        - "midpoint": composite midpoint rule, O(1/M^2), uniform spacing.
        - "gauss": Gauss-Legendre quadrature mapped to [0, 1], spectral accuracy for smooth curves.
    """
    if num_samples < 1:
        raise ValueError(f"num_samples must be >= 1, got {num_samples}")
    if rule == "midpoint":
        idx = torch.arange(num_samples, dtype=dtype, device=device)
        nodes = (idx + 0.5) / float(num_samples)
        weights = torch.full((num_samples,), 1.0 / float(num_samples), dtype=dtype, device=device)
        return nodes, weights
    if rule == "gauss":
        np_nodes, np_weights = np.polynomial.legendre.leggauss(num_samples)
        nodes = torch.as_tensor(0.5 * (np_nodes + 1.0), dtype=dtype, device=device)
        weights = torch.as_tensor(0.5 * np_weights, dtype=dtype, device=device)
        return nodes, weights
    raise ValueError(f"Unknown quadrature rule: {rule!r}")


def subdivide_bezier_cubic(
    bezier_mm: Tensor,
    t_split: float = 0.5,
) -> tuple[Tensor, Tensor]:
    """Exact de Casteljau subdivision of cubic Bézier control points [S, 4, 2] at t_split.

    Returns (left_bezier, right_bezier), each [S, 4, 2], whose union is geometrically
    identical to the original curve.
    """
    p0, p1, p2, p3 = bezier_mm[:, 0], bezier_mm[:, 1], bezier_mm[:, 2], bezier_mm[:, 3]
    u = 1.0 - t_split
    q0 = u * p0 + t_split * p1
    q1 = u * p1 + t_split * p2
    q2 = u * p2 + t_split * p3
    r0 = u * q0 + t_split * q1
    r1 = u * q1 + t_split * q2
    s0 = u * r0 + t_split * r1

    left = torch.stack((p0, q0, r0, s0), dim=1)
    right = torch.stack((s0, r1, q2, p3), dim=1)
    return left, right


def subdivide_bernstein_1d(controls: Tensor, t_split: float = 0.5) -> tuple[Tensor, Tensor]:
    """Exact de Casteljau subdivision of 1D/ND cubic Bernstein channels [S, 4, ...]."""
    p0, p1, p2, p3 = controls[:, 0], controls[:, 1], controls[:, 2], controls[:, 3]
    u = 1.0 - t_split
    q0 = u * p0 + t_split * p1
    q1 = u * p1 + t_split * p2
    q2 = u * p2 + t_split * p3
    r0 = u * q0 + t_split * q1
    r1 = u * q1 + t_split * q2
    s0 = u * r0 + t_split * r1

    left = torch.stack((p0, q0, r0, s0), dim=1)
    right = torch.stack((s0, r1, q2, p3), dim=1)
    return left, right


@dataclass
class SampledStrokes:
    """Quadrature-sampled physical stroke geometry and kinematics ready for R0/R1/R2."""

    pos_mm: Tensor          # [N, 2] world position in mm
    tangent: Tensor         # [N, 2] unit tangent vector
    normal: Tensor          # [N, 2] unit normal vector
    curvature: Tensor       # [N] smooth unsigned curvature |kappa(s)| in mm^-1
    signed_curvature: Tensor  # [N] signed curvature kappa(s) in mm^-1
    arc_weight_mm: Tensor   # [N] arc-length quadrature weight Delta s_j in mm (0 for pen-up!)
    pressure: Tensor        # [N] pressure in [0, 1]
    velocity_mm_s: Tensor   # [N] physical pen-tip speed ||v(s)|| in mm/s
    velocity_vec_mm_s: Tensor  # [N, 2] physical velocity vector in mm/s
    tilt_xy: Tensor         # [N, 2] pen tilt vector
    nib_angle: Tensor       # [N] nib orientation angle in radians
    stroke_progress: Tensor # [N] stroke-level normalized arc-length u in [0, 1] (resampling-invariant!)
    stroke_length_mm: Tensor  # [N] total physical arc length of parent stroke_id in mm
    segment_index: Tensor   # [N] original segment index in MotorIR
    stroke_id: Tensor       # [N] parent stroke_id
    operation: Tensor       # [N] Operation int code
    is_dot: Tensor          # [N] bool mask for DOT segments
    num_active_segments: int


def _extract_motor_ir_fields(
    motor_ir: Any,
    *,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> dict[str, Tensor]:
    """Extract standard MotorIR fields from a Contract v1.0 MotorIR instance or dict."""
    if isinstance(motor_ir, dict):
        get = lambda k, default=None: motor_ir.get(k, default)
    else:
        get = lambda k, default=None: getattr(motor_ir, k, default)

    bezier_mm = to_tensor(get("bezier_mm"), dtype=dtype, device=device)
    S = bezier_mm.shape[0]

    op_raw = get("operation")
    operation = (
        to_tensor(op_raw, dtype=torch.int64, device=bezier_mm.device)
        if op_raw is not None
        else torch.full((S,), OP_DRAW, dtype=torch.int64, device=bezier_mm.device)
    )

    sid_raw = get("stroke_id")
    stroke_id = (
        to_tensor(sid_raw, dtype=torch.int64, device=bezier_mm.device)
        if sid_raw is not None
        else torch.arange(S, dtype=torch.int64, device=bezier_mm.device)
    )

    dur_raw = get("duration_ms")
    duration_ms = (
        to_tensor(dur_raw, dtype=dtype, device=bezier_mm.device)
        if dur_raw is not None
        else torch.full((S,), 120.0, dtype=dtype, device=bezier_mm.device)
    )

    tw_raw = get("time_warp")
    if tw_raw is not None:
        time_warp = to_tensor(tw_raw, dtype=dtype, device=bezier_mm.device)
    else:
        base_tw = torch.tensor([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=dtype, device=bezier_mm.device)
        time_warp = base_tw.unsqueeze(0).expand(S, 4).clone()

    p_raw = get("pressure")
    pressure = (
        to_tensor(p_raw, dtype=dtype, device=bezier_mm.device)
        if p_raw is not None
        else torch.full((S, 4), 0.55, dtype=dtype, device=bezier_mm.device)
    )

    tilt_raw = get("tilt_xy")
    tilt_xy = (
        to_tensor(tilt_raw, dtype=dtype, device=bezier_mm.device)
        if tilt_raw is not None
        else torch.zeros((S, 4, 2), dtype=dtype, device=bezier_mm.device)
    )

    nib_raw = get("nib_angle")
    nib_angle = (
        to_tensor(nib_raw, dtype=dtype, device=bezier_mm.device)
        if nib_raw is not None
        else torch.full((S, 4), 0.7853981633974483, dtype=dtype, device=bezier_mm.device)  # pi/4
    )

    return {
        "bezier_mm": bezier_mm,
        "operation": operation,
        "stroke_id": stroke_id,
        "duration_ms": duration_ms,
        "time_warp": time_warp,
        "pressure": pressure,
        "tilt_xy": tilt_xy,
        "nib_angle": nib_angle,
    }


def compute_stroke_progress(
    arc_weights: Tensor,
    stroke_id: Tensor,
    active_mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """Compute resampling-invariant stroke-level normalized arc-length progress u in [0, 1].

    Groups consecutive/matching active segments by `stroke_id` so subdividing a Bézier
    segment into 2 sub-segments with the same `stroke_id` yields the EXACT same
    stroke progress u(ell) everywhere along the stroke (no artificial start/stop pooling
    at internal segment joins!).

    Args:
        arc_weights: [S, M] arc-length weights Delta s_{i,j} in mm.
        stroke_id: [S] integer stroke IDs.
        active_mask: [S] boolean mask for ink-depositing segments.

    Returns:
        progress: [S, M] normalized arc-length progress in [0, 1].
        total_len: [S, M] total stroke arc length in mm.
    """
    S, M = arc_weights.shape
    dtype = arc_weights.dtype
    device = arc_weights.device

    progress = torch.full((S, M), 0.5, dtype=dtype, device=device)
    total_len = torch.zeros((S, M), dtype=dtype, device=device)
    if S == 0:
        return progress, total_len

    # Segment lengths and within-segment cumulative midpoints
    seg_lengths = arc_weights.sum(dim=-1)  # [S]
    # Midpoint cumulative arc length within each segment: cumsum - 0.5 * w
    seg_cum = torch.cumsum(arc_weights, dim=-1) - 0.5 * arc_weights  # [S, M]

    # Group by unique active stroke_ids (using detached integer IDs for grouping only;
    # gradient still flows through arc_weights cleanly!)
    active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
    if active_idx.numel() == 0:
        return progress, total_len

    sids_cpu = stroke_id[active_idx].detach().cpu().tolist()
    groups: dict[int, list[int]] = {}
    for pos_in_active, sid in enumerate(sids_cpu):
        seg_i = int(active_idx[pos_in_active].item())
        groups.setdefault(int(sid), []).append(seg_i)

    eps_len = 1e-6
    for seg_indices in groups.values():
        idx_t = torch.tensor(seg_indices, dtype=torch.long, device=device)
        lens = seg_lengths[idx_t]  # [G]
        stroke_total = lens.sum()  # scalar tensor (differentiable!)
        offsets = torch.cumsum(lens, dim=0) - lens  # [G]
        local_arc = offsets.unsqueeze(-1) + seg_cum[idx_t]  # [G, M]
        u = local_arc / (stroke_total + eps_len)
        progress[idx_t] = u
        total_len[idx_t] = stroke_total

    return progress, total_len


def sample_motor_ir(
    motor_ir: Any,
    *,
    samples_per_segment: int | None = None,
    samples_per_mm: float = 10.0,
    min_samples_per_segment: int = 8,
    max_samples_per_segment: int = 128,
    quadrature_rule: str = "midpoint",
    dot_effective_length_mm: float = 0.45,
    bezier_mm_override: Tensor | None = None,
    pressure_override: Tensor | None = None,
    duration_ms_override: Tensor | None = None,
    time_warp_override: Tensor | None = None,
    tilt_xy_override: Tensor | None = None,
    nib_angle_override: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> SampledStrokes:
    """Sample all ink-depositing segments in MotorIR with exact arc-length quadrature weights.

    Pen-up segments (`LIFT` and `AIR_MOVE`) are strictly excluded so they deposit ZERO ink.
    If `samples_per_segment` is None, chooses a uniform per-segment quadrature count based on
    the longest active segment and `samples_per_mm` (clamped to [min, max]) so curves are
    always well-resolved while keeping tensor shapes rectangular and fast.
    """
    fields = _extract_motor_ir_fields(motor_ir, dtype=dtype, device=device)
    bezier_mm = bezier_mm_override if bezier_mm_override is not None else fields["bezier_mm"]
    dtype = bezier_mm.dtype
    device = bezier_mm.device

    operation = fields["operation"].to(device)
    stroke_id = fields["stroke_id"].to(device)
    duration_ms = (
        duration_ms_override.to(device=device, dtype=dtype)
        if duration_ms_override is not None
        else fields["duration_ms"].to(device=device, dtype=dtype)
    )
    time_warp = (
        time_warp_override.to(device=device, dtype=dtype)
        if time_warp_override is not None
        else fields["time_warp"].to(device=device, dtype=dtype)
    )
    pressure = (
        pressure_override.to(device=device, dtype=dtype)
        if pressure_override is not None
        else fields["pressure"].to(device=device, dtype=dtype)
    )
    tilt_xy = (
        tilt_xy_override.to(device=device, dtype=dtype)
        if tilt_xy_override is not None
        else fields["tilt_xy"].to(device=device, dtype=dtype)
    )
    nib_angle = (
        nib_angle_override.to(device=device, dtype=dtype)
        if nib_angle_override is not None
        else fields["nib_angle"].to(device=device, dtype=dtype)
    )

    active_mask = is_ink_operation(operation)
    active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
    num_active = int(active_indices.numel())

    if num_active == 0:
        empty2 = torch.zeros((0, 2), dtype=dtype, device=device)
        empty1 = torch.zeros((0,), dtype=dtype, device=device)
        empty_i = torch.zeros((0,), dtype=torch.int64, device=device)
        empty_b = torch.zeros((0,), dtype=torch.bool, device=device)
        return SampledStrokes(
            pos_mm=empty2,
            tangent=empty2,
            normal=empty2,
            curvature=empty1,
            signed_curvature=empty1,
            arc_weight_mm=empty1,
            pressure=empty1,
            velocity_mm_s=empty1,
            velocity_vec_mm_s=empty2,
            tilt_xy=empty2,
            nib_angle=empty1,
            stroke_progress=empty1,
            stroke_length_mm=empty1,
            segment_index=empty_i,
            stroke_id=empty_i,
            operation=empty_i,
            is_dot=empty_b,
            num_active_segments=0,
        )

    bez_a = bezier_mm[active_indices]
    op_a = operation[active_indices]
    sid_a = stroke_id[active_indices]
    dur_a = duration_ms[active_indices]
    tw_a = time_warp[active_indices]
    p_a = pressure[active_indices]
    tilt_a = tilt_xy[active_indices]
    nib_a = nib_angle[active_indices]
    dot_a = is_dot_operation(op_a)

    # Determine per-segment quadrature sample counts via power-of-2 length bucketing
    # so one long plot curve never forces hundreds of tiny 3mm glyph strokes to use 128 samples!
    if samples_per_segment is not None:
        m_list = [int(samples_per_segment)] * num_active
    else:
        with torch.no_grad():
            chord_poly = (
                torch.linalg.norm(bez_a[:, 1] - bez_a[:, 0], dim=-1)
                + torch.linalg.norm(bez_a[:, 2] - bez_a[:, 1], dim=-1)
                + torch.linalg.norm(bez_a[:, 3] - bez_a[:, 2], dim=-1)
            ).detach().cpu().numpy()
        # Snap each segment's required sample count up to power-of-2 buckets in [min, max]
        m_list = []
        for length_mm in chord_poly:
            req = int(np.ceil(float(length_mm) * samples_per_mm))
            req = max(min_samples_per_segment, min(max_samples_per_segment, req))
            # Round up to next power of 2 (at most 5 buckets: 8, 16, 32, 64, 128)
            bucket = 1 << int(np.ceil(np.log2(max(req, 1))))
            bucket = max(min_samples_per_segment, min(max_samples_per_segment, bucket))
            m_list.append(bucket)

    # Group active segment local indices by quadrature bucket M
    buckets: dict[int, list[int]] = {}
    for local_i, m_val in enumerate(m_list):
        buckets.setdefault(m_val, []).append(local_i)

    # Evaluate each bucket in vectorized form and store per-segment tensors in original order
    per_seg_arc: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_pos: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_tan: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_nrm: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_curv: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_scurv: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_vel: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_vvec: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_p: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_tilt: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_nib: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active

    seg_lengths = torch.zeros((num_active,), dtype=dtype, device=device)

    for M, local_idxs in buckets.items():
        idx_t = torch.tensor(local_idxs, dtype=torch.long, device=device)
        nodes, weights = quadrature_nodes_weights(M, rule=quadrature_rule, dtype=dtype, device=device)
        pos, d1, _d2, speed_s, tangent, normal, signed_curv = eval_cubic_bezier(bez_a[idx_t], nodes)
        curv = torch.sqrt(signed_curv * signed_curv + 1e-8)

        _t_norm, dt_ds = evaluate_time_warp(tw_a[idx_t], nodes)
        vel_vec, speed_mm_s = derive_physical_velocity(d1, speed_s, dur_a[idx_t], dt_ds)

        arc_w = speed_s * weights.unsqueeze(0)  # [B, M]
        dot_b = dot_a[idx_t]
        if bool(dot_b.any().item()):
            dot_w = weights.unsqueeze(0) * dot_effective_length_mm
            arc_w = torch.where(dot_b.unsqueeze(-1), torch.maximum(arc_w, dot_w), arc_w)

        p_s = eval_cubic_bernstein(p_a[idx_t], nodes)
        tilt_s = eval_cubic_bernstein(tilt_a[idx_t], nodes)
        nib_s = eval_cubic_bernstein(nib_a[idx_t], nodes)

        seg_lengths[idx_t] = arc_w.sum(dim=-1)
        for bi, local_i in enumerate(local_idxs):
            per_seg_arc[local_i] = arc_w[bi]
            per_seg_pos[local_i] = pos[bi]
            per_seg_tan[local_i] = tangent[bi]
            per_seg_nrm[local_i] = normal[bi]
            per_seg_curv[local_i] = curv[bi]
            per_seg_scurv[local_i] = signed_curv[bi]
            per_seg_vel[local_i] = speed_mm_s[bi]
            per_seg_vvec[local_i] = vel_vec[bi]
            per_seg_p[local_i] = p_s[bi]
            per_seg_tilt[local_i] = tilt_s[bi]
            per_seg_nib[local_i] = nib_s[bi]

    # Exact stroke-level normalized progress u in [0, 1] across segments sharing stroke_id
    sids_cpu = sid_a.detach().cpu().tolist()
    stroke_groups: dict[int, list[int]] = {}
    for local_i, sid in enumerate(sids_cpu):
        stroke_groups.setdefault(int(sid), []).append(local_i)

    per_seg_prog: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    per_seg_slen: list[Tensor] = [torch.empty(0, dtype=dtype, device=device)] * num_active
    eps_len = 1e-6
    for seg_indices in stroke_groups.values():
        idx_t = torch.tensor(seg_indices, dtype=torch.long, device=device)
        lens = seg_lengths[idx_t]
        stroke_total = lens.sum()
        offsets = torch.cumsum(lens, dim=0) - lens
        for gi, local_i in enumerate(seg_indices):
            aw_i = per_seg_arc[local_i]
            cum_i = torch.cumsum(aw_i, dim=0) - 0.5 * aw_i
            per_seg_prog[local_i] = (offsets[gi] + cum_i) / (stroke_total + eps_len)
            per_seg_slen[local_i] = stroke_total.expand_as(aw_i)

        # Detect genuine multi-segment calligraphic corners (e.g. 横折 / 竖勾) sharing a stroke_id.
        # On smooth C1 de Casteljau splits, t_end == t_start -> turn == 0 -> exact zero perturbation!
        # On sharp bends (> ~28 deg) with touching endpoints (< 0.8 mm), inject a resampling-invariant
        # physical-arc-length corner curvature pulse so R1 deposits authentic 转折顿笔 corner ink.
        if len(seg_indices) >= 2:
            corner_sigma_mm = 0.42
            for gi in range(len(seg_indices) - 1):
                ia = seg_indices[gi]
                ib = seg_indices[gi + 1]
                gap_sq = ((per_seg_pos[ib][0] - per_seg_pos[ia][-1]) ** 2).sum()
                if float(gap_sq.detach().item()) < 0.64:  # < 0.8 mm touching joint
                    t_end = per_seg_tan[ia][-1]
                    t_start = per_seg_tan[ib][0]
                    turn = torch.clamp(1.0 - (t_end * t_start).sum(), min=0.0, max=2.0)
                    excess = torch.clamp(turn - 0.12, min=0.0)
                    if float(excess.detach().item()) > 0.0:
                        corner_amp = 4.2 * (excess * excess) / (excess + 0.15)
                        aw_a = per_seg_arc[ia]
                        cum_a = torch.cumsum(aw_a, dim=0) - 0.5 * aw_a
                        dist_a = torch.clamp(seg_lengths[ia] - cum_a, min=0.0)
                        per_seg_curv[ia] = per_seg_curv[ia] + corner_amp * torch.exp(
                            -((dist_a / corner_sigma_mm) ** 2)
                        )
                        aw_b = per_seg_arc[ib]
                        dist_b = torch.clamp(torch.cumsum(aw_b, dim=0) - 0.5 * aw_b, min=0.0)
                        per_seg_curv[ib] = per_seg_curv[ib] + corner_amp * torch.exp(
                            -((dist_b / corner_sigma_mm) ** 2)
                        )

    m_counts = torch.tensor(m_list, dtype=torch.long, device=device)
    seg_idx_flat = torch.repeat_interleave(active_indices, m_counts)
    sid_flat = torch.repeat_interleave(sid_a, m_counts)
    op_flat = torch.repeat_interleave(op_a, m_counts)
    dot_flat = torch.repeat_interleave(dot_a, m_counts)

    return SampledStrokes(
        pos_mm=torch.cat(per_seg_pos, dim=0),
        tangent=torch.cat(per_seg_tan, dim=0),
        normal=torch.cat(per_seg_nrm, dim=0),
        curvature=torch.cat(per_seg_curv, dim=0),
        signed_curvature=torch.cat(per_seg_scurv, dim=0),
        arc_weight_mm=torch.cat(per_seg_arc, dim=0),
        pressure=torch.cat(per_seg_p, dim=0),
        velocity_mm_s=torch.cat(per_seg_vel, dim=0),
        velocity_vec_mm_s=torch.cat(per_seg_vvec, dim=0),
        tilt_xy=torch.cat(per_seg_tilt, dim=0),
        nib_angle=torch.cat(per_seg_nib, dim=0),
        stroke_progress=torch.cat(per_seg_prog, dim=0),
        stroke_length_mm=torch.cat(per_seg_slen, dim=0),
        segment_index=seg_idx_flat,
        stroke_id=sid_flat,
        operation=op_flat,
        is_dot=dot_flat,
        num_active_segments=num_active,
    )


# ---------------------------------------------------------------------------
# World-space deterministic procedural noise (tile-consistent & resampling-invariant)
# ---------------------------------------------------------------------------

def _hash_2d_lattice(ix: Tensor, iy: Tensor, seed: int, dtype: torch.dtype) -> Tensor:
    """Deterministic lattice hash in [0, 1] using 64-bit integer mixing (no tile seams)."""
    # Use int64 arithmetic so large coordinates never lose precision
    h = (
        ix.to(torch.int64) * 374761393
        + iy.to(torch.int64) * 668265263
        + int(seed) * 1442695041
    )
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    # Mask to 24 bits -> uniform in [0, 1]
    u = (h & 0xFFFFFF).to(dtype) / float(0xFFFFFF)
    return u


def value_noise_2d_mm(
    x_mm: Tensor,
    y_mm: Tensor,
    *,
    frequency_per_mm: float = 4.0,
    seed: int = 42,
) -> Tensor:
    """Smooth C^2 quintic-interpolated world-space 2D value noise in [0, 1].

    Pure function of continuous physical coordinates (x_mm, y_mm), so it is
    100% tile-boundary consistent and 100% invariant to curve resampling.
    """
    dtype = x_mm.dtype
    sx = x_mm * frequency_per_mm
    sy = y_mm * frequency_per_mm

    ix = torch.floor(sx)
    iy = torch.floor(sy)
    fx = sx - ix
    fy = sy - iy

    # Quintic Hermite fade: 6t^5 - 15t^4 + 10t^3 (C^2 smooth!)
    ux = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
    uy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)

    ix_i = ix.to(torch.int64)
    iy_i = iy.to(torch.int64)

    n00 = _hash_2d_lattice(ix_i, iy_i, seed, dtype)
    n10 = _hash_2d_lattice(ix_i + 1, iy_i, seed, dtype)
    n01 = _hash_2d_lattice(ix_i, iy_i + 1, seed, dtype)
    n11 = _hash_2d_lattice(ix_i + 1, iy_i + 1, seed, dtype)

    nx0 = n00 + ux * (n10 - n00)
    nx1 = n01 + ux * (n11 - n01)
    return nx0 + uy * (nx1 - nx0)


def fbm_2d_mm(
    x_mm: Tensor,
    y_mm: Tensor,
    *,
    base_freq_per_mm: float = 2.0,
    octaves: int = 4,
    lacunarity: float = 2.13,
    gain: float = 0.52,
    seed: int = 42,
    anisotropy_xy: tuple[float, float] = (1.0, 1.0),
) -> Tensor:
    """Multi-octave fractional Brownian motion in [0, 1] over physical mm coordinates."""
    ax, ay = anisotropy_xy
    xs = x_mm * ax
    ys = y_mm * ay
    total = torch.zeros_like(x_mm)
    amp = 1.0
    amp_sum = 0.0
    freq = base_freq_per_mm
    for o in range(octaves):
        # Slight per-octave rotation to eliminate axis-aligned grid artifacts
        ang = 0.6180339 * o
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        rx = ca * xs - sa * ys
        ry = sa * xs + ca * ys
        total = total + amp * value_noise_2d_mm(
            rx, ry, frequency_per_mm=freq, seed=seed + o * 9973
        )
        amp_sum += amp
        amp *= gain
        freq *= lacunarity
    return total / max(amp_sum, 1e-8)


def make_tile_grid_mm(
    tile_origin_mm: tuple[float, float],
    tile_size_px: tuple[int, int],
    dpi: float,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> tuple[Tensor, Tensor, float]:
    """Build pixel-center physical coordinate grids (x_mm [H, W], y_mm [H, W]) for a tile.

    Args:
        tile_origin_mm: (x0_mm, y0_mm) top-left corner of the tile in mm.
        tile_size_px: (height_px, width_px) of the tile.
        dpi: Resolution in dots per inch.

    Returns:
        x_mm: [H, W] pixel center X coordinates in mm.
        y_mm: [H, W] pixel center Y coordinates in mm.
        pixel_size_mm: physical size of one pixel in mm (25.4 / dpi).
    """
    H, W = int(tile_size_px[0]), int(tile_size_px[1])
    pixel_size_mm = 25.4 / float(dpi)
    x0, y0 = float(tile_origin_mm[0]), float(tile_origin_mm[1])
    # Compute in float64 before casting so tiled origins match full-page coordinates bit-for-bit
    xs = (x0 + (torch.arange(W, dtype=torch.float64, device=device) + 0.5) * pixel_size_mm).to(dtype)
    ys = (y0 + (torch.arange(H, dtype=torch.float64, device=device) + 0.5) * pixel_size_mm).to(dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return xx, yy, pixel_size_mm


def infer_page_size_mm(motor_ir: Any, default: tuple[float, float] = (210.0, 297.0)) -> tuple[float, float]:
    """Infer physical page size (width_mm, height_mm) from MotorIR metadata or return A4."""
    meta = motor_ir.get("metadata", {}) if isinstance(motor_ir, dict) else getattr(motor_ir, "metadata", {}) or {}
    if isinstance(meta, dict):
        for key in ("page_size_mm", "page_mm"):
            if key in meta and meta[key] is not None:
                val = meta[key]
                if isinstance(val, Sequence) and len(val) == 2:
                    return (float(val[0]), float(val[1]))
        if "page_width_mm" in meta and "page_height_mm" in meta:
            return (float(meta["page_width_mm"]), float(meta["page_height_mm"]))
    return default
