"""Deterministic scientific plot compiler with exact linearly constrained GP projection.

Implements exact constrained Gaussian Process curve projection:
    delta* = delta - K_w A^T (A K_w A^T)^{-1} A delta
guaranteeing ||A delta*||_inf <= 1e-12 so handwritten curves pass strictly
through declared data anchors while preserving smooth writer-correlated variation
between anchors.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)


@dataclass
class PlotSpec:
    """Structured specification for a 2D scientific plot."""

    data_points: list[tuple[float, float]]
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    x_ticks: list[float]
    y_ticks: list[float]
    y_errors: list[float] | None = None
    x_errors: list[float] | None = None
    x_label: str = "t (s)"
    y_label: str = "x (m)"
    title: str = "x-t 关系曲线"
    width_mm: float = 120.0
    height_mm: float = 74.0
    axes_template_locked: bool = True
    handwritten_markers: bool = True
    handwritten_curve: bool = True
    handwritten_error_bars: bool = True
    curve_samples: int = 41
    gp_lengthscale: float = 0.22
    gp_amplitude_mm: float = 0.85
    seed: int = 42


@dataclass
class PlotCompileResult:
    """Result returned by compile_plot()."""

    plot_node_id: int
    box_xyxy_mm: tuple[float, float, float, float]
    axis_node_ids: list[int] = field(default_factory=list)
    tick_node_ids: list[int] = field(default_factory=list)
    marker_node_ids: list[int] = field(default_factory=list)
    error_bar_node_ids: list[int] = field(default_factory=list)
    curve_node_id: int = -1
    projected_points_mm: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    anchors_mm: np.ndarray = field(default_factory=lambda: np.zeros((0, 2), dtype=np.float64))
    max_anchor_error_mm: float = 0.0
    max_anchor_error_ticks: float = 0.0
    tick_spacing_mm: float = 10.0


def build_rbf_covariance(
    s: np.ndarray,
    *,
    lengthscale: float = 0.22,
    amplitude: float = 1.0,
    jitter: float = 1e-10,
) -> np.ndarray:
    """Build SPD RBF writer covariance matrix K_w[M, M] in float64."""
    s64 = np.asarray(s, dtype=np.float64).reshape(-1)
    diff = s64[:, None] - s64[None, :]
    k_w = (float(amplitude) ** 2) * np.exp(-0.5 * (diff / float(lengthscale)) ** 2)
    k_w += float(jitter) * np.eye(s64.shape[0], dtype=np.float64)
    return k_w


def project_constrained_gp(
    delta: np.ndarray,
    k_w: np.ndarray,
    a_mat: np.ndarray,
) -> np.ndarray:
    """Project unconstrained perturbation `delta` onto the linear subspace A delta* = 0.

    Computes exact float64 solution:
        delta* = delta - K_w A^T (A K_w A^T)^{-1} A delta

    Parameters
    ----------
    delta:
        Unconstrained curve perturbation of shape [M] or [M, D].
    k_w:
        Symmetric positive definite writer GP covariance [M, M].
    a_mat:
        Full row-rank linear constraint matrix [K, M].

    Returns
    -------
    np.ndarray
        Constrained perturbation delta* with the same shape as delta, satisfying
        max |A delta*| <= 1e-12.
    """
    d64 = np.asarray(delta, dtype=np.float64)
    k64 = np.asarray(k_w, dtype=np.float64)
    a64 = np.asarray(a_mat, dtype=np.float64)

    if a64.ndim != 2 or k64.ndim != 2 or k64.shape[0] != k64.shape[1]:
        raise ValueError("Expected K_w[M, M] and A[K, M].")
    m = k64.shape[0]
    if a64.shape[1] != m or d64.shape[0] != m:
        raise ValueError(
            f"Incompatible shapes: delta={d64.shape}, K_w={k64.shape}, A={a64.shape}"
        )
    if a64.shape[0] == 0:
        return d64.copy()

    k_at = k64 @ a64.T  # [M, K]
    gram = a64 @ k_at  # [K, K], SPD
    rhs = a64 @ d64  # [K] or [K, D]
    dual = np.linalg.solve(gram, rhs)
    delta_star = d64 - k_at @ dual
    return delta_star


def build_constrained_curve_mm(
    anchors_mm: np.ndarray,
    *,
    num_samples: int = 41,
    gp_lengthscale: float = 0.22,
    gp_amplitude_mm: float = 0.85,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate a smooth handwritten curve passing through `anchors_mm[K, 2]` with <=1e-12 error.

    Returns (projected_points_mm[M, 2], anchor_indices[K], max_anchor_error_mm).
    """
    anc = np.asarray(anchors_mm, dtype=np.float64)
    if anc.ndim != 2 or anc.shape[1] != 2 or anc.shape[0] < 2:
        raise ValueError(f"anchors_mm must have shape [K>=2, 2], got {anc.shape}")

    # Parameterize anchors by cumulative chord length in [0, 1]
    seg_lens = np.linalg.norm(np.diff(anc, axis=0), axis=-1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total_len = float(cum[-1])
    if total_len <= 1e-12:
        raise ValueError("Plot anchors are degenerate (zero total chord length).")
    s_anc = cum / total_len

    # Build a dense parameter grid that explicitly contains every anchor parameter s_anc
    s_base = np.linspace(0.0, 1.0, max(int(num_samples), len(anc) * 4), dtype=np.float64)
    s_all = np.unique(np.concatenate([s_base, s_anc]))
    # Ensure exact anchor indices via nearest match (distance == 0.0 because s_anc is in s_all)
    anchor_indices = np.array([int(np.argmin(np.abs(s_all - sa))) for sa in s_anc], dtype=np.int32)
    m = s_all.shape[0]
    k = anc.shape[0]

    # Nominal smooth curve passing strictly through every anchor point
    if k >= 3:
        # PCHIP preserves physical monotonicity and avoids overshoot on physics plots
        interp_x = PchipInterpolator(s_anc, anc[:, 0])
        interp_y = PchipInterpolator(s_anc, anc[:, 1])
        nominal = np.stack([interp_x(s_all), interp_y(s_all)], axis=-1)
    else:
        nominal = np.stack(
            [
                np.interp(s_all, s_anc, anc[:, 0]),
                np.interp(s_all, s_anc, anc[:, 1]),
            ],
            axis=-1,
        )
    # Lock exact anchor coordinates at anchor indices
    nominal[anchor_indices] = anc

    # Sample smooth writer GP perturbation delta ~ N(0, K_w)
    k_w = build_rbf_covariance(
        s_all,
        lengthscale=gp_lengthscale,
        amplitude=max(gp_amplitude_mm, 1e-6),
        jitter=1e-10,
    )
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(k_w)
    z = rng.standard_normal((m, 2))
    delta_raw = chol @ z if gp_amplitude_mm > 0.0 else np.zeros((m, 2), dtype=np.float64)

    # Linear constraint matrix A[K, M] selecting each anchor sample
    a_mat = np.zeros((k, m), dtype=np.float64)
    for row_idx, col_idx in enumerate(anchor_indices.tolist()):
        a_mat[row_idx, col_idx] = 1.0

    delta_star = project_constrained_gp(delta_raw, k_w, a_mat)
    projected = nominal + delta_star

    residual = a_mat @ projected - anc
    max_err_mm = float(np.max(np.linalg.norm(residual, axis=-1)))
    return projected, anchor_indices, max_err_mm


def compile_plot(
    builder: DocumentGraphBuilder,
    parent_id: int,
    spec: PlotSpec,
    x0_mm: float,
    y0_mm: float,
) -> PlotCompileResult:
    """Compile a scientific PlotSpec into PLOT, AXIS, TICK, LABEL, MARKER, and constrained CURVE."""
    x_min, x_max = float(spec.x_range[0]), float(spec.x_range[1])
    y_min, y_max = float(spec.y_range[0]), float(spec.y_range[1])
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("PlotSpec x_range and y_range must have max > min.")

    # Inner plot frame margins inside outer plot box (leaves space for ticks/labels)
    pad_left = 14.0
    pad_right = 8.0
    pad_top = 8.0
    pad_bottom = 13.0

    px0, py0 = x0_mm, y0_mm
    px1, py1 = x0_mm + spec.width_mm, y0_mm + spec.height_mm

    ax_x0 = px0 + pad_left
    ax_x1 = px1 - pad_right
    ax_y0 = py0 + pad_top
    ax_y1 = py1 - pad_bottom  # origin y (bottom of plot, larger Y in +Y-down mm!)
    ax_w = max(ax_x1 - ax_x0, 10.0)
    ax_h = max(ax_y1 - ax_y0, 10.0)

    def data_to_mm(dx: float, dy: float) -> tuple[float, float]:
        u = (dx - x_min) / (x_max - x_min)
        v = (dy - y_min) / (y_max - y_min)
        mx = ax_x0 + u * ax_w
        my = ax_y1 - v * ax_h  # +Y down: larger data y -> smaller mm y
        return mx, my

    # Compute tick spacing in mm
    x_tick_coords = sorted(data_to_mm(tx, y_min)[0] for tx in spec.x_ticks)
    y_tick_coords = sorted(data_to_mm(x_min, ty)[1] for ty in spec.y_ticks)
    x_diffs = [x_tick_coords[i + 1] - x_tick_coords[i] for i in range(len(x_tick_coords) - 1) if x_tick_coords[i + 1] - x_tick_coords[i] > 1e-3]
    y_diffs = [y_tick_coords[i + 1] - y_tick_coords[i] for i in range(len(y_tick_coords) - 1) if y_tick_coords[i + 1] - y_tick_coords[i] > 1e-3]
    tick_x_mm = float(np.median(x_diffs)) if x_diffs else ax_w / 4.0
    tick_y_mm = float(np.median(y_diffs)) if y_diffs else ax_h / 4.0
    tick_spacing_mm = float(min(tick_x_mm, tick_y_mm))

    plot_id = builder.add_node(
        NodeType.PLOT,
        [px0, py0, px1, py1],
        parent_id=parent_id,
        content=spec.title,
        anchor_mm=[ax_x0, ax_y1],
        constraints=ConstraintFlag.LOCK_ANCHOR,
        payload={
            "x_range": [x_min, x_max],
            "y_range": [y_min, y_max],
            "x_label": spec.x_label,
            "y_label": spec.y_label,
            "tick_spacing_mm": tick_spacing_mm,
            "tick_spacing_x_mm": tick_x_mm,
            "tick_spacing_y_mm": tick_y_mm,
            "plot_frame_xyxy_mm": [ax_x0, ax_y0, ax_x1, ax_y1],
        },
    )

    axis_flags = (
        ConstraintFlag.TEMPLATE_LOCKED
        if spec.axes_template_locked
        else (ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN)
    )
    axis_ids: list[int] = []
    # X-axis
    axis_ids.append(
        builder.add_node(
            NodeType.AXIS,
            [ax_x0, ax_y1 - 0.25, ax_x1, ax_y1 + 0.25],
            parent_id=plot_id,
            content="x_axis",
            anchor_mm=[ax_x0, ax_y1],
            constraints=axis_flags,
            payload={"axis": "x", "expected_content": "x_axis"},
        )
    )
    # Y-axis
    axis_ids.append(
        builder.add_node(
            NodeType.AXIS,
            [ax_x0 - 0.25, ax_y0, ax_x0 + 0.25, ax_y1],
            parent_id=plot_id,
            content="y_axis",
            anchor_mm=[ax_x0, ax_y1],
            constraints=axis_flags,
            payload={"axis": "y", "expected_content": "y_axis"},
        )
    )

    # Ticks & tick labels
    tick_ids: list[int] = []
    for tx in spec.x_ticks:
        mx, my = data_to_mm(tx, y_min)
        tid = builder.add_node(
            NodeType.TICK,
            [mx - 0.3, my - 1.2, mx + 0.3, my + 1.2],
            parent_id=plot_id,
            content=f"{tx:g}",
            anchor_mm=[mx, my],
            constraints=axis_flags,
            payload={"axis": "x", "value": float(tx), "expected_content": f"{tx:g}"},
        )
        tick_ids.append(tid)
        builder.add_node(
            NodeType.LABEL,
            [mx - 4.5, my + 1.6, mx + 4.5, my + 6.2],
            parent_id=plot_id,
            content=f"{tx:g}",
            anchor_mm=[mx, my + 3.9],
            constraints=axis_flags,
            payload={"role": "x_tick_label", "expected_content": f"{tx:g}"},
        )

    for ty in spec.y_ticks:
        mx, my = data_to_mm(x_min, ty)
        tid = builder.add_node(
            NodeType.TICK,
            [mx - 1.2, my - 0.3, mx + 1.2, my + 0.3],
            parent_id=plot_id,
            content=f"{ty:g}",
            anchor_mm=[mx, my],
            constraints=axis_flags,
            payload={"axis": "y", "value": float(ty), "expected_content": f"{ty:g}"},
        )
        tick_ids.append(tid)
        builder.add_node(
            NodeType.LABEL,
            [px0 + 0.5, my - 2.3, mx - 2.0, my + 2.3],
            parent_id=plot_id,
            content=f"{ty:g}",
            anchor_mm=[mx - 5.0, my],
            constraints=axis_flags,
            payload={"role": "y_tick_label", "expected_content": f"{ty:g}"},
        )

    # Axis title labels
    builder.add_node(
        NodeType.LABEL,
        [0.5 * (ax_x0 + ax_x1) - 12.0, py1 - 5.5, 0.5 * (ax_x0 + ax_x1) + 12.0, py1 - 0.5],
        parent_id=plot_id,
        content=spec.x_label,
        constraints=axis_flags,
        payload={"role": "x_axis_label", "expected_content": spec.x_label},
    )
    builder.add_node(
        NodeType.LABEL,
        [px0 + 0.5, py0 + 0.5, ax_x0 + 14.0, py0 + 6.0],
        parent_id=plot_id,
        content=spec.y_label,
        constraints=axis_flags,
        payload={"role": "y_axis_label", "expected_content": spec.y_label},
    )

    # Data MARKER nodes
    anchors_mm = np.array([data_to_mm(dx, dy) for dx, dy in spec.data_points], dtype=np.float64)
    marker_flags = ConstraintFlag.LOCK_ANCHOR
    if spec.handwritten_markers:
        marker_flags |= ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN
    else:
        marker_flags |= ConstraintFlag.TEMPLATE_LOCKED

    marker_ids: list[int] = []
    error_bar_ids: list[int] = []
    marker_r = 1.4
    for idx, ((dx, dy), (mx, my)) in enumerate(zip(spec.data_points, anchors_mm.tolist())):
        y_err = float(spec.y_errors[idx]) if (spec.y_errors is not None and idx < len(spec.y_errors)) else 0.0
        x_err = float(spec.x_errors[idx]) if (spec.x_errors is not None and idx < len(spec.x_errors)) else 0.0
        mid = builder.add_node(
            NodeType.MARKER,
            [mx - marker_r, my - marker_r, mx + marker_r, my + marker_r],
            parent_id=plot_id,
            content=f"({dx:g},{dy:g})",
            anchor_mm=[mx, my],
            constraints=marker_flags,
            payload={
                "marker_index": idx,
                "data_xy": [float(dx), float(dy)],
                "y_error": y_err,
                "x_error": x_err,
                "anchors_mm": [[float(mx), float(my)]],
                "tick_spacing_mm": tick_spacing_mm,
            },
        )
        marker_ids.append(mid)

        # Optional vertical / horizontal error bars anchored to marker
        eb_flags = (
            (ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN)
            if spec.handwritten_error_bars
            else ConstraintFlag.TEMPLATE_LOCKED
        )
        if y_err > 0.0:
            _, my_top = data_to_mm(dx, min(y_max, dy + y_err))
            _, my_bot = data_to_mm(dx, max(y_min, dy - y_err))
            # Enforce minimum visible vertical extent (>= 2.2 mm) so strokes stay non-degenerate
            half_h = max(0.5 * abs(my_bot - my_top), 1.4)
            ey0 = max(ax_y0, my - half_h)
            ey1 = min(ax_y1, my + half_h)
            if ey1 - ey0 >= 0.8:
                eb_id = builder.add_node(
                    NodeType.RULE,
                    [mx - 0.35, ey0, mx + 0.35, ey1],
                    parent_id=plot_id,
                    content=f"y_err_{idx}",
                    anchor_mm=[mx, my],
                    constraints=eb_flags,
                    payload={
                        "role": "error_bar",
                        "orientation": "vertical",
                        "y_error": y_err,
                        "marker_index": idx,
                    },
                )
                builder.add_edge(eb_id, mid, EdgeType.ANCHORED_TO)
                error_bar_ids.append(eb_id)

        if x_err > 0.0:
            mx_lo, _ = data_to_mm(max(x_min, dx - x_err), dy)
            mx_hi, _ = data_to_mm(min(x_max, dx + x_err), dy)
            half_w = max(0.5 * abs(mx_hi - mx_lo), 1.4)
            ex0 = max(ax_x0, mx - half_w)
            ex1 = min(ax_x1, mx + half_w)
            if ex1 - ex0 >= 0.8:
                eb_id = builder.add_node(
                    NodeType.RULE,
                    [ex0, my - 0.35, ex1, my + 0.35],
                    parent_id=plot_id,
                    content=f"x_err_{idx}",
                    anchor_mm=[mx, my],
                    constraints=eb_flags,
                    payload={
                        "role": "error_bar",
                        "orientation": "horizontal",
                        "x_error": x_err,
                        "marker_index": idx,
                    },
                )
                builder.add_edge(eb_id, mid, EdgeType.ANCHORED_TO)
                error_bar_ids.append(eb_id)

    # Constrained GP CURVE passing through all anchor points with <= 1e-12 error
    projected_mm, anchor_indices, max_err_mm = build_constrained_curve_mm(
        anchors_mm,
        num_samples=spec.curve_samples,
        gp_lengthscale=spec.gp_lengthscale,
        gp_amplitude_mm=spec.gp_amplitude_mm,
        seed=spec.seed,
    )
    max_err_ticks = max_err_mm / tick_spacing_mm

    c_x0 = float(np.min(projected_mm[:, 0]))
    c_y0 = float(np.min(projected_mm[:, 1]))
    c_x1 = float(np.max(projected_mm[:, 0]))
    c_y1 = float(np.max(projected_mm[:, 1]))
    curve_flags = ConstraintFlag.LOCK_ANCHOR | ConstraintFlag.CONSTRAINED_CURVE
    if spec.handwritten_curve:
        curve_flags |= ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN
    else:
        curve_flags |= ConstraintFlag.TEMPLATE_LOCKED

    curve_id = builder.add_node(
        NodeType.CURVE,
        [c_x0, c_y0, c_x1, c_y1],
        parent_id=plot_id,
        content="gp_constrained_curve",
        anchor_mm=anchors_mm[0].tolist(),
        constraints=curve_flags,
        payload={
            "tick_spacing_mm": tick_spacing_mm,
            "anchors_mm": anchors_mm.tolist(),
            "anchor_indices": anchor_indices.tolist(),
            "points_mm": projected_mm.tolist(),
            "max_anchor_error_mm": max_err_mm,
            "max_anchor_error_ticks": max_err_ticks,
            "gp_lengthscale": spec.gp_lengthscale,
            "gp_amplitude_mm": spec.gp_amplitude_mm,
            "seed": spec.seed,
        },
    )
    for mid in marker_ids:
        builder.add_edge(curve_id, mid, EdgeType.ANCHORED_TO)

    return PlotCompileResult(
        plot_node_id=plot_id,
        box_xyxy_mm=(px0, py0, px1, py1),
        axis_node_ids=axis_ids,
        tick_node_ids=tick_ids,
        marker_node_ids=marker_ids,
        error_bar_node_ids=error_bar_ids,
        curve_node_id=curve_id,
        projected_points_mm=projected_mm,
        anchors_mm=anchors_mm,
        max_anchor_error_mm=max_err_mm,
        max_anchor_error_ticks=max_err_ticks,
        tick_spacing_mm=tick_spacing_mm,
    )
