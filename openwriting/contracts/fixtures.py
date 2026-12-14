"""Deterministic, tiny (<100 KB) typed fixtures for Frozen Contract v1.0.

All downstream modules and unit tests can import these fixtures to exercise
DocumentGraph, MotorIR, ReferenceBatch, GestureEvidence, WriterPosterior,
and MaterialPosterior with guaranteed invariant compliance.
"""

from __future__ import annotations

import numpy as np

from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)
from openwriting.contracts.motor_ir import (
    NUM_CHANNELS,
    MotorIR,
    Observation,
    Operation,
    default_motor_metadata,
)
from openwriting.contracts.writer_posterior import (
    CONSTRAINT_STYLE_DIM,
    GESTURE_DIM,
    HAS_TORCH,
    LINE_FEATURE_DIM,
    MATERIAL_PARAM_DIM,
    NUM_GESTURE_FAMILIES,
    NUM_PEN_TYPES,
    PATCH_SIZE,
    RHYTHM_DIM,
    WRITER_GLOBAL_DIM,
    GestureEvidence,
    MaterialPosterior,
    PenType,
    ReferenceBatch,
    WriterPosterior,
)


def make_sample_document_graph(
    *,
    seed: int = 42,
    include_correction: bool = False,
) -> DocumentGraph:
    """Build a compact, fully valid DocumentGraph covering prose, 2D fraction,
    2x3 table with numeric cells, scientific plot with anchored curve, and optional correction.
    """
    _ = seed
    b = DocumentGraphBuilder(
        metadata={
            "title": "实验名称：匀加速直线运动",
            "page_width_mm": 210.0,
            "page_height_mm": 297.0,
            "source_provenance": "fixture_v1",
        }
    )

    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 297.0], parent_id=-1, content="page_0")

    # 1. Printed header region (template-locked)
    header_region = b.add_node(
        NodeType.REGION,
        [20.0, 15.0, 190.0, 30.0],
        parent_id=page,
        content="header",
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"expected_content": "header", "role": "template_header"},
    )
    b.add_node(
        NodeType.LABEL,
        [20.0, 16.0, 120.0, 28.0],
        parent_id=header_region,
        content="实验名称：匀加速直线运动",
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"expected_content": "实验名称：匀加速直线运动"},
    )

    # 2. Prose line with handwritten glyphs
    prose_region = b.add_node(
        NodeType.REGION, [20.0, 35.0, 190.0, 52.0], parent_id=page, content="prose"
    )
    prose_line = b.add_node(
        NodeType.LINE, [22.0, 37.0, 140.0, 49.0], parent_id=prose_region, content="测量距离"
    )
    prev_glyph: int | None = None
    first_glyph: int | None = None
    for idx, ch in enumerate("测量距离"):
        gx0 = 24.0 + idx * 8.0
        gid = b.add_node(
            NodeType.GLYPH,
            [gx0, 38.0, gx0 + 6.5, 47.0],
            parent_id=prose_line,
            content=ch,
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN | ConstraintFlag.ALIGN_BASELINE,
        )
        if first_glyph is None:
            first_glyph = gid
        if prev_glyph is not None:
            b.add_edge(prev_glyph, gid, EdgeType.NEXT)
        prev_glyph = gid

    # Optional explicit correction node targeting first glyph
    if include_correction and first_glyph is not None:
        corr_id = b.add_node(
            NodeType.CORRECTION,
            [23.5, 37.5, 31.0, 47.5],
            parent_id=prose_line,
            content="cross_out",
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
            payload={
                "correction_type": "cross_out",
                "target_node_id": first_glyph,
                "reason": "synthetic_fixture_demo",
            },
        )
        b.add_edge(corr_id, first_glyph, EdgeType.ANCHORED_TO)

    # 3. 2D Display Math: v = \frac{\Delta x}{\Delta t}
    formula = b.add_node(
        NodeType.FORMULA,
        [25.0, 58.0, 95.0, 82.0],
        parent_id=page,
        content=r"v = \frac{\Delta x}{\Delta t}",
        constraints=ConstraintFlag.PRESERVE_MATH_RELATIONS,
        payload={"latex": r"v = \frac{\Delta x}{\Delta t}"},
    )
    g_v = b.add_node(
        NodeType.GLYPH,
        [27.0, 66.0, 33.0, 74.0],
        parent_id=formula,
        content="v",
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
    )
    g_eq = b.add_node(
        NodeType.GLYPH,
        [36.0, 67.0, 42.0, 73.0],
        parent_id=formula,
        content="=",
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
    )
    b.add_edge(g_v, g_eq, EdgeType.NEXT)

    frac = b.add_node(
        NodeType.FRACTION,
        [46.0, 59.0, 74.0, 81.0],
        parent_id=formula,
        content=r"\frac{\Delta x}{\Delta t}",
        constraints=ConstraintFlag.PRESERVE_MATH_RELATIONS,
    )
    b.add_edge(g_eq, frac, EdgeType.NEXT)
    num = b.add_node(
        NodeType.GLYPH,
        [52.0, 60.0, 68.0, 67.0],
        parent_id=frac,
        content="Δx",
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
    )
    rule = b.add_node(
        NodeType.RULE,
        [47.0, 69.5, 73.0, 70.5],
        parent_id=frac,
        content="—",
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
    )
    den = b.add_node(
        NodeType.GLYPH,
        [52.0, 73.0, 68.0, 80.0],
        parent_id=frac,
        content="Δt",
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
    )
    b.add_edge(num, frac, EdgeType.NUMERATOR_OF)
    b.add_edge(den, frac, EdgeType.DENOMINATOR_OF)
    b.add_edge(num, rule, EdgeType.ABOVE)
    b.add_edge(den, rule, EdgeType.BELOW)

    # 4. 2x3 Table with numeric values
    table = b.add_node(
        NodeType.TABLE,
        [20.0, 92.0, 140.0, 118.0],
        parent_id=page,
        content="data_table",
        payload={"rows": 2, "cols": 3},
    )
    headers = ["t (s)", "x (m)", "v (m/s)"]
    values = ["0.50", "1.25", "2.50"]
    for c_idx in range(3):
        cx0 = 20.0 + c_idx * 40.0
        cx1 = cx0 + 40.0
        # Row 0: printed header cell
        h_cell = b.add_node(
            NodeType.CELL,
            [cx0, 92.0, cx1, 104.0],
            parent_id=table,
            content=headers[c_idx],
            constraints=ConstraintFlag.TEMPLATE_LOCKED | ConstraintFlag.LOCK_BOX,
            payload={"row": 0, "col": c_idx, "expected_content": headers[c_idx]},
        )
        _ = h_cell
        # Row 1: handwritten numeric cell
        v_cell = b.add_node(
            NodeType.CELL,
            [cx0, 104.0, cx1, 118.0],
            parent_id=table,
            content=values[c_idx],
            constraints=ConstraintFlag.LOCK_BOX | ConstraintFlag.PRESERVE_NUMERIC,
            payload={"row": 1, "col": c_idx, "expected_numeric": values[c_idx]},
        )
        b.add_node(
            NodeType.GLYPH,
            [cx0 + 6.0, 107.0, cx1 - 6.0, 115.0],
            parent_id=v_cell,
            content=values[c_idx],
            constraints=(
                ConstraintFlag.MANDATORY
                | ConstraintFlag.HANDWRITTEN
                | ConstraintFlag.LOCK_BOX
                | ConstraintFlag.PRESERVE_NUMERIC
            ),
            payload={"expected_numeric": values[c_idx]},
        )

    # 5. Scientific plot with axes, ticks, markers, and anchored curve
    plot = b.add_node(
        NodeType.PLOT,
        [25.0, 130.0, 145.0, 210.0],
        parent_id=page,
        content="x_vs_t_plot",
        payload={"tick_spacing_mm": 20.0, "x_label": "t (s)", "y_label": "x (m)"},
    )
    b.add_node(
        NodeType.AXIS,
        [35.0, 200.0, 135.0, 200.5],
        parent_id=plot,
        content="x_axis",
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"axis": "x"},
    )
    b.add_node(
        NodeType.AXIS,
        [35.0, 140.0, 35.5, 200.0],
        parent_id=plot,
        content="y_axis",
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"axis": "y"},
    )
    for k in range(1, 5):
        b.add_node(
            NodeType.TICK,
            [35.0 + k * 20.0 - 0.5, 199.0, 35.0 + k * 20.0 + 0.5, 201.5],
            parent_id=plot,
            anchor_mm=[35.0 + k * 20.0, 200.0],
            content=f"{k * 0.25:.2f}",
            constraints=ConstraintFlag.TEMPLATE_LOCKED,
        )

    anchors_mm = [
        [35.0, 200.0],
        [65.0, 185.0],
        [95.0, 165.0],
        [125.0, 142.0],
    ]
    marker_ids: list[int] = []
    for idx, anc in enumerate(anchors_mm):
        mid = b.add_node(
            NodeType.MARKER,
            [anc[0] - 1.5, anc[1] - 1.5, anc[0] + 1.5, anc[1] + 1.5],
            parent_id=plot,
            anchor_mm=anc,
            content=f"p{idx}",
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN | ConstraintFlag.LOCK_ANCHOR,
            payload={"tick_spacing_mm": 20.0, "anchors_mm": [anc]},
        )
        marker_ids.append(mid)

    curve_id = b.add_node(
        NodeType.CURVE,
        [35.0, 142.0, 125.0, 200.0],
        parent_id=plot,
        anchor_mm=anchors_mm[0],
        content="fitted_curve",
        constraints=(
            ConstraintFlag.MANDATORY
            | ConstraintFlag.HANDWRITTEN
            | ConstraintFlag.LOCK_ANCHOR
            | ConstraintFlag.CONSTRAINED_CURVE
        ),
        payload={
            "tick_spacing_mm": 20.0,
            "anchors_mm": anchors_mm,
            "points_mm": anchors_mm,
        },
    )
    for mid in marker_ids:
        b.add_edge(curve_id, mid, EdgeType.ANCHORED_TO)

    return b.build()


def make_sample_motor_ir(
    graph: DocumentGraph | None = None,
    *,
    seed: int = 42,
    include_correction: bool = False,
) -> MotorIR:
    """Synthesize a valid MotorIR realizing every mandatory node of `graph`
    and passing all 9 Frozen Contract v1.0 invariants.
    """
    if graph is None:
        graph = make_sample_document_graph(seed=seed, include_correction=include_correction)

    rng = np.random.default_rng(seed)

    node_ids: list[int] = []
    stroke_ids: list[int] = []
    ops: list[int] = []
    beziers: list[np.ndarray] = []
    durations: list[float] = []
    time_warps: list[np.ndarray] = []
    pressures: list[np.ndarray] = []
    tilts: list[np.ndarray] = []
    nib_angles: list[np.ndarray] = []
    observations: list[np.ndarray] = []
    confidences: list[np.ndarray] = []

    stroke_counter = 0
    last_end: np.ndarray | None = None

    def append_segment(
        nid: int,
        sid: int,
        op: Operation,
        ctrl: np.ndarray,
        dur_ms: float,
        press: np.ndarray,
    ) -> None:
        nonlocal last_end
        node_ids.append(nid)
        stroke_ids.append(sid)
        ops.append(int(op))
        beziers.append(ctrl.astype(np.float32))
        durations.append(float(dur_ms))
        time_warps.append(np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32))
        pressures.append(press.astype(np.float32))
        tilts.append(np.full((4, 2), [0.15, -0.10], dtype=np.float32))
        nib_angles.append(np.full((4,), 0.45, dtype=np.float32))
        observations.append(np.full((NUM_CHANNELS,), int(Observation.GENERATED), dtype=np.uint8))
        confidences.append(np.full((NUM_CHANNELS,), 0.95, dtype=np.float32))
        last_end = ctrl[3].astype(np.float32)

    def add_air_move_if_needed(nid: int, target_start: np.ndarray) -> None:
        nonlocal stroke_counter
        if last_end is None:
            return
        p0 = last_end
        p3 = target_start.astype(np.float32)
        p1 = p0 + (p3 - p0) / 3.0
        p2 = p0 + 2.0 * (p3 - p0) / 3.0
        append_segment(
            nid=nid,
            sid=stroke_counter,
            op=Operation.AIR_MOVE,
            ctrl=np.stack([p0, p1, p2, p3], axis=0),
            dur_ms=45.0,
            press=np.zeros((4,), dtype=np.float32),
        )
        stroke_counter += 1

    mandatory = graph.mandatory_node_indices().tolist()
    for nid in mandatory:
        nt = int(graph.node_type[nid])
        box = graph.box_xyxy_mm[nid]
        x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        if nt == int(NodeType.CURVE):
            payload = graph.payload[nid]
            pts = payload.get("points_mm") or payload.get("anchors_mm")
            if pts and len(pts) >= 2:
                pts_arr = np.asarray(pts, dtype=np.float32)
                add_air_move_if_needed(nid, pts_arr[0])
                sid = stroke_counter
                stroke_counter += 1
                for k in range(len(pts_arr) - 1):
                    p0 = pts_arr[k]
                    p3 = pts_arr[k + 1]
                    p1 = p0 + (p3 - p0) / 3.0
                    p2 = p0 + 2.0 * (p3 - p0) / 3.0
                    append_segment(
                        nid=nid,
                        sid=sid,
                        op=Operation.DRAW,
                        ctrl=np.stack([p0, p1, p2, p3], axis=0),
                        dur_ms=110.0,
                        press=np.array([0.55, 0.65, 0.65, 0.55], dtype=np.float32),
                    )
                continue

        if nt == int(NodeType.MARKER):
            anc = graph.anchor_mm[nid].astype(np.float32)
            r = 1.0
            # Two crossing strokes intersecting exactly at anchor_mm
            for d0, d1 in (
                (np.array([-r, -r], dtype=np.float32), np.array([r, r], dtype=np.float32)),
                (np.array([-r, r], dtype=np.float32), np.array([r, -r], dtype=np.float32)),
            ):
                p0, p3 = anc + d0, anc + d1
                add_air_move_if_needed(nid, p0)
                sid = stroke_counter
                stroke_counter += 1
                ctrl = np.stack([p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3], axis=0)
                append_segment(
                    nid=nid,
                    sid=sid,
                    op=Operation.DRAW,
                    ctrl=ctrl,
                    dur_ms=65.0,
                    press=np.array([0.60, 0.70, 0.70, 0.60], dtype=np.float32),
                )
            continue

        if nt == int(NodeType.CORRECTION):
            p0 = np.array([x0 + 0.3, cy], dtype=np.float32)
            p3 = np.array([x1 - 0.3, cy], dtype=np.float32)
            add_air_move_if_needed(nid, p0)
            sid = stroke_counter
            stroke_counter += 1
            ctrl = np.stack([p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3], axis=0)
            append_segment(
                nid=nid,
                sid=sid,
                op=Operation.CROSS_OUT,
                ctrl=ctrl,
                dur_ms=80.0,
                press=np.array([0.65, 0.75, 0.75, 0.65], dtype=np.float32),
            )
            continue

        # Default stroke inside node box (GLYPH, RULE, LABEL, etc.)
        w = max(x1 - x0, 1.0)
        h = max(y1 - y0, 0.5)
        jitter = rng.uniform(-0.08, 0.08, size=(2,)).astype(np.float32)
        p0 = np.array([x0 + 0.15 * w, cy], dtype=np.float32)
        p3 = np.array([x1 - 0.15 * w, cy], dtype=np.float32)
        p1 = np.array([x0 + 0.40 * w, cy - 0.15 * h], dtype=np.float32) + jitter * 0.2
        p2 = np.array([x0 + 0.65 * w, cy + 0.15 * h], dtype=np.float32) - jitter * 0.2
        add_air_move_if_needed(nid, p0)
        sid = stroke_counter
        stroke_counter += 1
        append_segment(
            nid=nid,
            sid=sid,
            op=Operation.DRAW,
            ctrl=np.stack([p0, p1, p2, p3], axis=0),
            dur_ms=95.0,
            press=np.array([0.50, 0.68, 0.66, 0.52], dtype=np.float32),
        )

    if not node_ids:
        return MotorIR.empty(metadata={"source_provenance": "fixture_v1", "seed": seed})

    return MotorIR(
        node_id=np.asarray(node_ids, dtype=np.int32),
        stroke_id=np.asarray(stroke_ids, dtype=np.int32),
        operation=np.asarray(ops, dtype=np.uint8),
        bezier_mm=np.stack(beziers, axis=0).astype(np.float32),
        duration_ms=np.asarray(durations, dtype=np.float32),
        time_warp=np.stack(time_warps, axis=0).astype(np.float32),
        pressure=np.stack(pressures, axis=0).astype(np.float32),
        tilt_xy=np.stack(tilts, axis=0).astype(np.float32),
        nib_angle=np.stack(nib_angles, axis=0).astype(np.float32),
        observation=np.stack(observations, axis=0).astype(np.uint8),
        confidence=np.stack(confidences, axis=0).astype(np.float32),
        metadata=default_motor_metadata(
            {
                "source_provenance": "fixture_v1",
                "device_calibration": {"stylus": "synthetic_fixture", "dpi": 300},
                "seed": seed,
            }
        ),
    )


def make_sample_reference_batch(
    *,
    batch_size: int = 2,
    num_patches: int = 20,
    num_lines: int = 4,
    include_skeleton: bool = True,
    as_torch: bool | None = None,
    seed: int = 42,
) -> ReferenceBatch:
    """Create a typed synthetic ReferenceBatch with padded patches and unknown content_ids."""
    rng = np.random.default_rng(seed)
    rgb = rng.uniform(0.0, 1.0, size=(batch_size, num_patches, 3, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    handwriting = rng.uniform(0.0, 1.0, size=(batch_size, num_patches, 1, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    occlusion = rng.uniform(0.0, 0.2, size=(batch_size, num_patches, 1, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
    valid = np.ones((batch_size, num_patches), dtype=np.bool_)
    if num_patches >= 4:
        valid[:, -2:] = False

    box_xyxy = np.zeros((batch_size, num_patches, 4), dtype=np.float32)
    for idx in range(num_patches):
        x0 = 10.0 + (idx % 10) * 12.0
        y0 = 10.0 + (idx // 10) * 16.0
        box_xyxy[:, idx] = [x0, y0, x0 + 9.0, y0 + 11.0]

    line_id = np.broadcast_to(
        (np.arange(num_patches, dtype=np.int32) // max(1, num_patches // max(1, num_lines)))[None, :],
        (batch_size, num_patches),
    ).copy()
    line_id = np.clip(line_id, 0, max(0, num_lines - 1))

    content_id = np.full((batch_size, num_patches), -1, dtype=np.int32)
    content_conf = np.zeros((batch_size, num_patches), dtype=np.float32)
    if num_patches >= 5:
        content_id[:, :5] = np.arange(5, dtype=np.int32)[None, :]
        content_conf[:, :5] = 0.9

    skeleton = (
        rng.uniform(0.0, 1.0, size=(batch_size, num_patches, 1, PATCH_SIZE, PATCH_SIZE)).astype(np.float32)
        if include_skeleton
        else None
    )
    line_features = rng.normal(0.0, 0.5, size=(batch_size, num_lines, LINE_FEATURE_DIM)).astype(np.float32)
    line_valid = np.ones((batch_size, num_lines), dtype=np.bool_)

    batch = ReferenceBatch(
        rgb=rgb,
        handwriting=handwriting,
        occlusion=occlusion,
        valid=valid,
        box_xyxy=box_xyxy,
        line_id=line_id,
        content_id=content_id,
        content_conf=content_conf,
        skeleton=skeleton,
        line_features=line_features,
        line_valid=line_valid,
    )
    use_torch = HAS_TORCH if as_torch is None else as_torch
    return batch.to_torch() if use_torch else batch


def make_sample_gesture_evidence(
    *,
    batch_size: int = 2,
    num_gestures: int = 16,
    as_torch: bool | None = None,
    seed: int = 42,
) -> GestureEvidence:
    """Create a typed synthetic GestureEvidence fixture."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0.0, 1.0, size=(batch_size, num_gestures, NUM_GESTURE_FAMILIES)).astype(np.float32)
    logits -= logits.max(axis=-1, keepdims=True)
    family_prob = np.exp(logits)
    family_prob /= family_prob.sum(axis=-1, keepdims=True)

    valid = np.ones((batch_size, num_gestures), dtype=np.bool_)
    if num_gestures >= 4:
        valid[:, -2:] = False

    ev = GestureEvidence(
        family_prob=family_prob.astype(np.float32),
        mean=rng.normal(0.0, 0.5, size=(batch_size, num_gestures, GESTURE_DIM)).astype(np.float32),
        logvar=rng.uniform(-2.0, 0.0, size=(batch_size, num_gestures, GESTURE_DIM)).astype(np.float32),
        reliability=rng.uniform(0.3, 1.0, size=(batch_size, num_gestures)).astype(np.float32),
        patch_id=np.broadcast_to(
            np.arange(num_gestures, dtype=np.int32)[None, :], (batch_size, num_gestures)
        ).copy(),
        valid=valid,
    )
    use_torch = HAS_TORCH if as_torch is None else as_torch
    return ev.to_torch() if use_torch else ev


def make_sample_writer_posterior(
    *,
    batch_size: int = 2,
    as_torch: bool | None = None,
    seed: int = 42,
) -> WriterPosterior:
    """Create a typed synthetic WriterPosterior preserving calibrated uncertainty."""
    rng = np.random.default_rng(seed)
    wp = WriterPosterior(
        global_mean=rng.normal(0.0, 0.5, size=(batch_size, WRITER_GLOBAL_DIM)).astype(np.float32),
        global_logvar=rng.uniform(-2.5, -0.5, size=(batch_size, WRITER_GLOBAL_DIM)).astype(np.float32),
        gesture_mean=rng.normal(0.0, 0.4, size=(batch_size, NUM_GESTURE_FAMILIES, GESTURE_DIM)).astype(np.float32),
        gesture_logvar=rng.uniform(-2.0, 0.0, size=(batch_size, NUM_GESTURE_FAMILIES, GESTURE_DIM)).astype(np.float32),
        gesture_evidence=rng.uniform(0.0, 5.0, size=(batch_size, NUM_GESTURE_FAMILIES)).astype(np.float32),
        rhythm=rng.normal(0.0, 0.3, size=(batch_size, RHYTHM_DIM)).astype(np.float32),
        constraint_style=rng.normal(0.0, 0.3, size=(batch_size, CONSTRAINT_STYLE_DIM)).astype(np.float32),
        quality=rng.uniform(0.6, 0.98, size=(batch_size, 1)).astype(np.float32),
        metadata={"writer_id": f"fixture_writer_{seed}", "source_provenance": "fixture_v1"},
    )
    use_torch = HAS_TORCH if as_torch is None else as_torch
    return wp.to_torch() if use_torch else wp


def make_sample_material_posterior(
    *,
    batch_size: int = 2,
    pen_type: PenType = PenType.GEL,
    ink_rgb_linear: tuple[float, float, float] = (0.04, 0.05, 0.14),
    as_torch: bool | None = None,
    seed: int = 42,
) -> MaterialPosterior:
    """Create a typed synthetic MaterialPosterior for a specified pen & linear RGB ink."""
    rng = np.random.default_rng(seed)
    pen_logits = np.full((batch_size, NUM_PEN_TYPES), -2.0, dtype=np.float32)
    pen_logits[:, int(pen_type)] = 3.0
    ink = np.broadcast_to(
        np.asarray(ink_rgb_linear, dtype=np.float32)[None, :], (batch_size, 3)
    ).copy()
    mp = MaterialPosterior(
        pen_logits=pen_logits,
        ink_rgb_linear=ink,
        params=rng.normal(0.0, 0.25, size=(batch_size, MATERIAL_PARAM_DIM)).astype(np.float32),
        logvar=rng.uniform(-2.5, -0.5, size=(batch_size, MATERIAL_PARAM_DIM)).astype(np.float32),
        metadata={"pen_type": pen_type.name.lower(), "source_provenance": "fixture_v1"},
    )
    use_torch = HAS_TORCH if as_torch is None else as_torch
    return mp.to_torch() if use_torch else mp
