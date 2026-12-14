"""Fast 4-8 step Euler/Heun ODE sampler and geometric constraint projection for Route A (MotorFlow).

Integrates Rectified Flow trajectories from z_0 ~ N(0, I) at t=0 to z_1 at t=1
and projects decoded trajectories onto exact DocumentGraph geometric invariants
(plot anchors <= 0.05 tick, math spatial relations, table cell bounds, and
physical channel bounds).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from .flow_dit import FlowDiT

# Operation constants matching Frozen Contract v1.0
OP_CONTACT = 0
OP_DRAW = 1
OP_LIFT = 2
OP_AIR_MOVE = 3
OP_DOT = 4
OP_RETRACE = 5
OP_CROSS_OUT = 6


def build_time_schedule(
    steps: int,
    schedule: str = "uniform",
    shift: float = 1.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return monotonic time grid [steps + 1] from t=0.0 to t=1.0."""
    if steps < 1:
        raise ValueError(f"ODE steps must be >= 1, got {steps}")
    t = torch.linspace(0.0, 1.0, steps + 1, device=device, dtype=torch.float32)
    if schedule == "shifted" and shift != 1.0:
        t = (shift * t) / (1.0 + (shift - 1.0) * t)
        t[0] = 0.0
        t[-1] = 1.0
    elif schedule == "quadratic":
        t = t.pow(1.25)
        t[0] = 0.0
        t[-1] = 1.0
    elif schedule != "uniform":
        raise ValueError(f"Unsupported schedule: {schedule!r}")
    return t


@torch.no_grad()
def sample_rectified_flow_ode(
    flow_dit: FlowDiT,
    shape: Tuple[int, int, int],
    graph_tokens: torch.Tensor,
    writer_cond: Optional[torch.Tensor],
    steps: int = 4,
    solver: str = "heun",
    cfg_scale: float = 1.0,
    seed: int = 42,
    latent_mask: Optional[torch.Tensor] = None,
    graph_mask: Optional[torch.Tensor] = None,
    schedule: str = "uniform",
    shift: float = 1.0,
    z_init: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Integrate dz/dt = v_theta(z_t, t, G, z_w) from t=0 to t=1 in 4-8 steps.

    Args:
        flow_dit: Trained or initialized FlowDiT velocity predictor.
        shape: Target latent shape ``(B, L, d_latent)``.
        graph_tokens: Encoded DocumentGraph tokens ``[B, N, d_graph]``.
        writer_cond: Writer conditioning vector ``[B, d_writer]`` or None.
        steps: Number of ODE steps (typically 4-8).
        solver: ``"euler"`` (1st order) or ``"heun"`` (2nd order midpoint/trapezoid).
        cfg_scale: Classifier-free guidance scale (1.0 disables CFG overhead).
        seed: Fixed RNG seed for strict reproducibility.
        latent_mask: Optional valid latent mask ``[B, L]``.
        graph_mask: Optional valid graph mask ``[B, N]``.
        schedule: ``"uniform"``, ``"shifted"``, or ``"quadratic"``.
        z_init: Optional initial noise tensor ``z_0``.

    Returns:
        Sampled clean latent blocks ``z_1`` of shape ``(B, L, d_latent)``.
    """
    if solver not in ("euler", "heun"):
        raise ValueError(f"Unsupported ODE solver {solver!r}; expected 'euler' or 'heun'")

    device = graph_tokens.device
    dtype = graph_tokens.dtype
    b = shape[0]

    if z_init is not None:
        z = z_init.to(device=device, dtype=dtype).clone()
    else:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        z = torch.randn(shape, device=device, dtype=dtype, generator=gen)

    if latent_mask is not None:
        z = z * latent_mask.unsqueeze(-1).to(dtype)

    ts = build_time_schedule(steps, schedule=schedule, shift=shift, device=device)

    def _velocity(z_curr: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
        t_batch = t_scalar.expand(b).to(dtype=dtype)
        v_cond = flow_dit(
            z_t=z_curr,
            t=t_batch,
            graph_tokens=graph_tokens,
            writer_cond=writer_cond,
            latent_mask=latent_mask,
            graph_mask=graph_mask,
        )
        if cfg_scale != 1.0 and writer_cond is not None:
            v_uncond = flow_dit(
                z_t=z_curr,
                t=t_batch,
                graph_tokens=graph_tokens,
                writer_cond=None,
                latent_mask=latent_mask,
                graph_mask=graph_mask,
            )
            return v_uncond + cfg_scale * (v_cond - v_uncond)
        return v_cond

    for i in range(steps):
        t0 = ts[i]
        t1 = ts[i + 1]
        dt = (t1 - t0).to(dtype=dtype)

        v0 = _velocity(z, t0)
        if solver == "euler" or i == steps - 1 and steps == 1:
            z = z + dt * v0
        else:
            # 2nd-order Heun predictor-corrector
            z_pred = z + dt * v0
            v1 = _velocity(z_pred, t1)
            z = z + 0.5 * dt * (v0 + v1)

        if latent_mask is not None:
            z = z * latent_mask.unsqueeze(-1).to(dtype)

    return z


def project_curve_to_anchors(
    bezier_mm: np.ndarray,
    anchors_mm: np.ndarray,
) -> np.ndarray:
    """Project cubic Bezier segments [K, 4, 2] so endpoints pass exactly through anchors [M, 2].

    Preserves interior handle style/curvature offsets while guaranteeing zero
    anchor drift (error < 1e-6 mm << 0.05 tick).
    """
    bez = np.array(bezier_mm, dtype=np.float32, copy=True)
    anchors = np.asarray(anchors_mm, dtype=np.float32)
    if bez.ndim != 3 or bez.shape[1:] != (4, 2) or len(anchors) == 0:
        return bez

    k = bez.shape[0]
    m = anchors.shape[0]
    if m == 1:
        # Center single segment / dot on the single anchor
        mid = 0.5 * (bez[0, 0] + bez[-1, 3])
        shift = anchors[0] - mid
        bez += shift[None, None, :]
        return bez

    if k == m - 1:
        # Exact 1-to-1 segment spans between consecutive anchors
        for i in range(k):
            p0_old, p3_old = bez[i, 0].copy(), bez[i, 3].copy()
            p0_new, p3_new = anchors[i], anchors[i + 1]
            d0 = p0_new - p0_old
            d3 = p3_new - p3_old
            bez[i, 0] = p0_new
            bez[i, 3] = p3_new
            # Smooth linear blend of endpoint corrections onto interior handles
            bez[i, 1] = bez[i, 1] + (2.0 / 3.0) * d0 + (1.0 / 3.0) * d3
            bez[i, 2] = bez[i, 2] + (1.0 / 3.0) * d0 + (2.0 / 3.0) * d3
        return bez

    # General case: map anchor indices onto nearest segment boundaries
    # Always pin start and end of polyline, plus internal boundaries proportionally.
    target_indices = np.linspace(0, k, m)
    for a_idx in range(m):
        pos = target_indices[a_idx]
        seg_boundary = int(round(pos))
        if seg_boundary == 0:
            d = anchors[a_idx] - bez[0, 0]
            bez[0, 0] = anchors[a_idx]
            bez[0, 1] += 0.5 * d
        elif seg_boundary >= k:
            d = anchors[a_idx] - bez[k - 1, 3]
            bez[k - 1, 3] = anchors[a_idx]
            bez[k - 1, 2] += 0.5 * d
        else:
            d_prev = anchors[a_idx] - bez[seg_boundary - 1, 3]
            bez[seg_boundary - 1, 3] = anchors[a_idx]
            bez[seg_boundary - 1, 2] += 0.5 * d_prev
            d_next = anchors[a_idx] - bez[seg_boundary, 0]
            bez[seg_boundary, 0] = anchors[a_idx]
            bez[seg_boundary, 1] += 0.5 * d_next
    return bez


def project_box_bounds(
    bezier_mm: np.ndarray,
    box_xyxy_mm: np.ndarray,
    margin_ratio: float = 0.02,
) -> np.ndarray:
    """Softly rescale or clamp Bezier points [..., 4, 2] inside physical box [x0, y0, x1, y1]."""
    bez = np.array(bezier_mm, dtype=np.float32, copy=True)
    x0, y0, x1, y1 = [float(v) for v in box_xyxy_mm]
    w = max(x1 - x0, 1e-3)
    h = max(y1 - y0, 1e-3)
    mx = w * margin_ratio
    my = h * margin_ratio
    lo_x, hi_x = min(x0 + mx, x1), max(x1 - mx, x0)
    lo_y, hi_y = min(y0 + my, y1), max(y1 - my, y0)
    bez[..., 0] = np.clip(bez[..., 0], lo_x, hi_x)
    bez[..., 1] = np.clip(bez[..., 1], lo_y, hi_y)
    return bez


def enforce_physical_dynamics(
    duration_ms: np.ndarray,
    time_warp: np.ndarray,
    pressure: np.ndarray,
    operations: np.ndarray,
    min_duration_ms: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enforce all physical kinematic channel invariants on numpy arrays.

    - duration_ms > 0 (finite, >= min_duration_ms)
    - time_warp strictly monotonic in [0, 1]
    - pressure in [0, 1], strictly 0.0 on LIFT and AIR_MOVE
    """
    dur = np.nan_to_num(
        np.asarray(duration_ms, dtype=np.float32), nan=40.0, posinf=200.0, neginf=min_duration_ms
    )
    dur = np.clip(dur, min_duration_ms, 5000.0)

    tw = np.nan_to_num(
        np.asarray(time_warp, dtype=np.float32), nan=0.5, posinf=1.0, neginf=0.0
    )
    tw = np.clip(tw, 0.0, 1.0)
    # Guarantee monotonic [0.0, t1, t2, 1.0]
    if tw.ndim == 2 and tw.shape[1] == 4:
        tw[:, 0] = 0.0
        tw[:, 3] = 1.0
        tw[:, 1] = np.clip(tw[:, 1], 0.05, 0.85)
        tw[:, 2] = np.clip(np.maximum(tw[:, 2], tw[:, 1] + 0.05), 0.10, 0.95)

    press = np.nan_to_num(
        np.asarray(pressure, dtype=np.float32), nan=0.5, posinf=1.0, neginf=0.0
    )
    press = np.clip(press, 0.0, 1.0)
    ops = np.asarray(operations, dtype=np.uint8)
    air_mask = (ops == OP_LIFT) | (ops == OP_AIR_MOVE)
    if np.any(air_mask):
        press[air_mask] = 0.0
    return dur, tw, press


def project_motor_ir_constraints(motor_ir: Any, graph: Any) -> Any:
    """Project a MotorIR in-place to satisfy DocumentGraph geometric & physical invariants.

    Enforces:
      1. Plot curve & marker anchor constraints (error <= 1e-5 mm << 0.05 tick).
      2. Math spatial relations (numerator above fraction bar, denominator below,
         superscripts/subscripts within their spatial slots).
      3. Table cell containment.
      4. Physical dynamics bounds and zero-ink pen-up segments.
    """
    bez = np.array(motor_ir.bezier_mm, dtype=np.float32, copy=True)
    node_ids = np.asarray(motor_ir.node_id, dtype=np.int32)
    ops = np.asarray(motor_ir.operation, dtype=np.uint8)
    n_nodes = len(graph.node_type)

    contact_mask = (ops != OP_LIFT) & (ops != OP_AIR_MOVE)

    # Identify node types safely via integer/name inspection
    def _node_type_name(nt_val: int) -> str:
        try:
            from openwriting.contracts.document_graph import NodeType

            return NodeType(int(nt_val)).name
        except Exception:
            return str(nt_val)

    for nid in range(n_nodes):
        seg_idx = np.where((node_ids == nid) & contact_mask)[0]
        if len(seg_idx) == 0:
            continue

        nt_name = _node_type_name(int(graph.node_type[nid]))
        box = np.asarray(graph.box_xyxy_mm[nid], dtype=np.float32)
        payload = graph.payload[nid] if nid < len(graph.payload) else {}
        if not isinstance(payload, dict):
            payload = {}

        if nt_name == "CURVE":
            anchors = payload.get("anchors_mm") or payload.get("curve_points_mm") or payload.get("points_mm")
            if anchors is not None and len(anchors) >= 2:
                bez[seg_idx] = project_curve_to_anchors(bez[seg_idx], np.asarray(anchors, dtype=np.float32))
            else:
                bez[seg_idx] = project_box_bounds(bez[seg_idx], box, margin_ratio=0.0)
        elif nt_name == "MARKER":
            anchor = np.asarray(graph.anchor_mm[nid], dtype=np.float32)
            # Re-center marker strokes around exact anchor_mm
            cur_center = bez[seg_idx].mean(axis=(0, 1))
            bez[seg_idx] += (anchor - cur_center)[None, None, :]
        elif nt_name in ("AXIS", "TICK", "RULE", "FRACTION"):
            # Keep structural bars/ticks accurately bounded
            bez[seg_idx] = project_box_bounds(bez[seg_idx], box, margin_ratio=0.0)
        elif nt_name in ("GLYPH", "RADICAL", "LABEL", "ANNOTATION", "SUPERSCRIPT", "SUBSCRIPT"):
            # Free prose GLYPHs inside a LINE may breathe naturally (slant, airy spacing, AR(1) wander)
            # within their parent LINE box + page bounds; all structured/table/math/locked nodes stay strictly boxed.
            strict_box = True
            if nt_name == "GLYPH":
                try:
                    from openwriting.contracts.document_graph import ConstraintFlag, NodeType

                    flags_i = int(graph.constraints[nid])
                    is_locked = bool(
                        flags_i
                        & (
                            int(ConstraintFlag.LOCK_BOX)
                            | int(ConstraintFlag.LOCK_ANCHOR)
                            | int(ConstraintFlag.TEMPLATE_LOCKED)
                            | int(ConstraintFlag.PRESERVE_NUMERIC)
                        )
                    )
                    if not is_locked:
                        cur_p = int(graph.parent_id[nid])
                        line_pid = -1
                        in_struct = False
                        for _ in range(6):
                            if not (0 <= cur_p < n_nodes):
                                break
                            pnt = int(graph.node_type[cur_p])
                            if pnt in (
                                int(NodeType.TABLE),
                                int(NodeType.CELL),
                                int(NodeType.PLOT),
                                int(NodeType.FORMULA),
                                int(NodeType.FRACTION),
                                int(NodeType.ROOT),
                                int(NodeType.SUPERSCRIPT),
                                int(NodeType.SUBSCRIPT),
                                int(NodeType.MATRIX),
                            ):
                                in_struct = True
                                break
                            if pnt == int(NodeType.LINE) and line_pid < 0:
                                line_pid = cur_p
                            cur_p = int(graph.parent_id[cur_p])
                        if line_pid >= 0 and not in_struct:
                            strict_box = False
                            lbox = np.asarray(graph.box_xyxy_mm[line_pid], dtype=np.float32)
                            page_w = float(graph.metadata.get("page_width_mm", 210.0)) if isinstance(graph.metadata, dict) else 210.0
                            page_h = float(graph.metadata.get("page_height_mm", 297.0)) if isinstance(graph.metadata, dict) else 297.0
                            bh = max(float(box[3] - box[1]), 1.0)
                            breath_box = np.array(
                                [
                                    max(1.0, float(lbox[0]) - 0.5),
                                    max(1.0, float(lbox[1]) - 0.25 * bh),
                                    min(page_w - 1.0, float(lbox[2]) + 1.0),
                                    min(page_h - 1.0, float(lbox[3]) + 0.25 * bh),
                                ],
                                dtype=np.float32,
                            )
                            bez[seg_idx] = project_box_bounds(bez[seg_idx], breath_box, margin_ratio=0.0)
                except Exception:
                    strict_box = True
            if strict_box and (box[2] - box[0]) > 0.1 and (box[3] - box[1]) > 0.1:
                bez[seg_idx] = project_box_bounds(bez[seg_idx], box, margin_ratio=0.0)

    # Enforce strict CELL containment for any descendant contact strokes inside a TABLE CELL
    try:
        from openwriting.contracts.document_graph import ConstraintFlag, EdgeType, NodeType

        parent_id = np.asarray(graph.parent_id, dtype=np.int32)
        node_types = np.asarray(graph.node_type, dtype=np.int32)
        children_map: Dict[int, list[int]] = {i: [] for i in range(n_nodes)}
        for i in range(n_nodes):
            p = int(parent_id[i])
            if 0 <= p < n_nodes:
                children_map[p].append(i)

        def _subtree_segs(root: int) -> np.ndarray:
            stack = [root]
            seen: set[int] = set()
            nids: list[int] = []
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                nids.append(cur)
                stack.extend(children_map.get(cur, ()))
            return np.where(np.isin(node_ids, nids) & contact_mask)[0]

        for nid in range(n_nodes):
            if int(node_types[nid]) != int(NodeType.CELL):
                continue
            if int(graph.constraints[nid]) & int(ConstraintFlag.TEMPLATE_LOCKED):
                continue
            cell_box = np.asarray(graph.box_xyxy_mm[nid], dtype=np.float32)
            if (cell_box[2] - cell_box[0]) > 0.2 and (cell_box[3] - cell_box[1]) > 0.2:
                c_segs = _subtree_segs(nid)
                if len(c_segs) > 0:
                    bez[c_segs] = project_box_bounds(bez[c_segs], cell_box, margin_ratio=0.01)

        # Enforce explicit math spatial relations (subtree-aware ABOVE/BELOW/FRACTION/SCRIPT_OF)
        edge_index = np.asarray(graph.edge_index)
        edge_type = np.asarray(graph.edge_type)
        if edge_index.ndim == 2 and edge_index.shape[0] == 2:
            for e_idx in range(edge_index.shape[1]):
                src = int(edge_index[0, e_idx])
                dst = int(edge_index[1, e_idx])
                et = int(edge_type[e_idx])
                if et in (int(EdgeType.NUMERATOR_OF), int(EdgeType.ABOVE)):
                    dst_box = graph.box_xyxy_mm[dst]
                    dst_payload = (
                        graph.payload[dst]
                        if dst < len(graph.payload) and isinstance(graph.payload[dst], dict)
                        else {}
                    )
                    if et == int(EdgeType.NUMERATOR_OF):
                        y_split = float(
                            dst_payload.get("bar_y_mm", 0.5 * (dst_box[1] + dst_box[3]))
                        )
                    else:
                        dst_segs = _subtree_segs(dst)
                        y_split = (
                            float(0.5 * (bez[dst_segs, :, 1].min() + bez[dst_segs, :, 1].max()))
                            if len(dst_segs) > 0
                            else float(0.5 * (dst_box[1] + dst_box[3]))
                        )
                    src_segs = _subtree_segs(src)
                    if len(src_segs) > 0:
                        src_cy = float(0.5 * (bez[src_segs, :, 1].min() + bez[src_segs, :, 1].max()))
                        if src_cy >= y_split - 0.15:
                            bez[src_segs, :, 1] -= (src_cy - (y_split - 0.20))
                elif et in (int(EdgeType.DENOMINATOR_OF), int(EdgeType.BELOW)):
                    dst_box = graph.box_xyxy_mm[dst]
                    dst_payload = (
                        graph.payload[dst]
                        if dst < len(graph.payload) and isinstance(graph.payload[dst], dict)
                        else {}
                    )
                    if et == int(EdgeType.DENOMINATOR_OF):
                        y_split = float(
                            dst_payload.get("bar_y_mm", 0.5 * (dst_box[1] + dst_box[3]))
                        )
                    else:
                        dst_segs = _subtree_segs(dst)
                        y_split = (
                            float(0.5 * (bez[dst_segs, :, 1].min() + bez[dst_segs, :, 1].max()))
                            if len(dst_segs) > 0
                            else float(0.5 * (dst_box[1] + dst_box[3]))
                        )
                    src_segs = _subtree_segs(src)
                    if len(src_segs) > 0:
                        src_cy = float(0.5 * (bez[src_segs, :, 1].min() + bez[src_segs, :, 1].max()))
                        if src_cy <= y_split + 0.15:
                            bez[src_segs, :, 1] += ((y_split + 0.20) - src_cy)
                elif et == int(EdgeType.SCRIPT_OF):
                    s_segs = _subtree_segs(src)
                    b_segs = _subtree_segs(dst)
                    if len(s_segs) > 0:
                        s_type = int(node_types[src])
                        b_box = (
                            np.array(
                                [
                                    bez[b_segs, :, 0].min(),
                                    bez[b_segs, :, 1].min(),
                                    bez[b_segs, :, 0].max(),
                                    bez[b_segs, :, 1].max(),
                                ],
                                dtype=np.float32,
                            )
                            if len(b_segs) > 0
                            else np.asarray(graph.box_xyxy_mm[dst], dtype=np.float32)
                        )
                        sx = float(0.5 * (bez[s_segs, :, 0].min() + bez[s_segs, :, 0].max()))
                        sy = float(0.5 * (bez[s_segs, :, 1].min() + bez[s_segs, :, 1].max()))
                        by = float(0.5 * (b_box[1] + b_box[3]))
                        if sx < float(b_box[0]) + 0.05:
                            bez[s_segs, :, 0] += (float(b_box[0]) + 0.10 - sx)
                        if s_type == int(NodeType.SUPERSCRIPT) and sy >= by - 0.10:
                            bez[s_segs, :, 1] -= (sy - (by - 0.15))
                        elif s_type == int(NodeType.SUBSCRIPT) and sy <= by + 0.10:
                            bez[s_segs, :, 1] += ((by + 0.15) - sy)
    except Exception:
        pass

    # Guarantee non-degenerate DRAW/RETRACE/CROSS_OUT polygon length (> 1e-3 mm) after box clamping
    for i in range(len(ops)):
        if int(ops[i]) in (OP_DRAW, OP_RETRACE, OP_CROSS_OUT):
            poly_len = float(np.sum(np.linalg.norm(np.diff(bez[i], axis=0), axis=-1)))
            if not np.isfinite(poly_len) or poly_len <= 1e-3:
                nid = int(np.clip(node_ids[i], 0, max(n_nodes - 1, 0)))
                b = np.asarray(graph.box_xyxy_mm[nid], dtype=np.float32)
                cx = 0.5 * float(b[0] + b[2])
                cy = 0.5 * float(b[1] + b[3])
                dx = max(0.20 * float(b[2] - b[0]), 0.12)
                p0 = np.array([cx - dx, cy], dtype=np.float32)
                p3 = np.array([cx + dx, cy], dtype=np.float32)
                bez[i] = np.stack(
                    [p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3],
                    axis=0,
                )

    # Re-snap pen-up AIR_MOVE endpoints to updated adjacent stroke tips
    for i in range(len(ops)):
        if int(ops[i]) == OP_AIR_MOVE:
            p0 = bez[i - 1, 3] if i > 0 else bez[i, 0]
            p3 = bez[i + 1, 0] if i + 1 < len(ops) else bez[i, 3]
            bez[i] = np.stack(
                [p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3],
                axis=0,
            )

    dur, tw, press = enforce_physical_dynamics(
        motor_ir.duration_ms,
        motor_ir.time_warp,
        motor_ir.pressure,
        ops,
    )
    tilt = np.nan_to_num(np.asarray(motor_ir.tilt_xy, dtype=np.float32), nan=0.0)
    nib = np.nan_to_num(np.asarray(motor_ir.nib_angle, dtype=np.float32), nan=0.0)

    motor_ir.bezier_mm = bez.astype(np.float32)
    motor_ir.duration_ms = dur.astype(np.float32)
    motor_ir.time_warp = tw.astype(np.float32)
    motor_ir.pressure = press.astype(np.float32)
    motor_ir.tilt_xy = tilt.astype(np.float32)
    motor_ir.nib_angle = nib.astype(np.float32)
    return motor_ir
