"""Unit tests for OpenWriting Frozen Contract v1.0."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from openwriting.contracts import (
    CHANNEL_NAMES,
    CONTRACT_VERSION,
    HAS_TORCH,
    MAX_REFERENCE_LINES,
    MAX_REFERENCE_PATCHES,
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    GestureEvidence,
    MaterialPosterior,
    MotorIR,
    NodeType,
    Observation,
    Operation,
    PenType,
    ReferenceBatch,
    ValidationReport,
    WriterPosterior,
    make_sample_document_graph,
    make_sample_gesture_evidence,
    make_sample_material_posterior,
    make_sample_motor_ir,
    make_sample_reference_batch,
    make_sample_writer_posterior,
    validate,
    validate_document_graph,
    validate_motor_ir,
    validate_writer_posterior,
)


def test_frozen_enums_and_channels_exact() -> None:
    assert CONTRACT_VERSION == "1.0"

    assert [m.name for m in Observation] == [
        "UNAVAILABLE",
        "MEASURED",
        "INFERRED",
        "GENERATED",
    ]
    assert [int(m) for m in Observation] == [0, 1, 2, 3]

    assert [m.name for m in Operation] == [
        "CONTACT",
        "DRAW",
        "LIFT",
        "AIR_MOVE",
        "DOT",
        "RETRACE",
        "CROSS_OUT",
    ]
    assert [int(m) for m in Operation] == [0, 1, 2, 3, 4, 5, 6]

    assert CHANNEL_NAMES == (
        "geometry",
        "duration",
        "time_warp",
        "pressure",
        "tilt_x",
        "tilt_y",
        "nib_angle",
    )

    assert [m.name for m in NodeType] == [
        "PAGE",
        "REGION",
        "LINE",
        "GLYPH",
        "RADICAL",
        "FORMULA",
        "FRACTION",
        "ROOT",
        "SUPERSCRIPT",
        "SUBSCRIPT",
        "MATRIX",
        "TABLE",
        "CELL",
        "RULE",
        "PLOT",
        "AXIS",
        "TICK",
        "CURVE",
        "MARKER",
        "LABEL",
        "ANNOTATION",
        "CORRECTION",
    ]

    assert [m.name for m in EdgeType] == [
        "NEXT",
        "CONTAINS",
        "ABOVE",
        "BELOW",
        "ALIGNED_WITH",
        "NUMERATOR_OF",
        "DENOMINATOR_OF",
        "SCRIPT_OF",
        "CONNECTED_TO",
        "ANCHORED_TO",
    ]

    assert [m.name for m in PenType] == ["GEL", "BALLPOINT", "FOUNTAIN", "PENCIL"]


def test_motor_ir_dtypes_shapes_and_roundtrip(tmp_path: Path) -> None:
    graph = make_sample_document_graph(seed=7)
    ir = make_sample_motor_ir(graph, seed=7)
    s = ir.num_segments
    assert s > 0
    assert ir.node_id.dtype == np.int32 and ir.node_id.shape == (s,)
    assert ir.stroke_id.dtype == np.int32 and ir.stroke_id.shape == (s,)
    assert ir.operation.dtype == np.uint8 and ir.operation.shape == (s,)
    assert ir.bezier_mm.dtype == np.float32 and ir.bezier_mm.shape == (s, 4, 2)
    assert ir.duration_ms.dtype == np.float32 and ir.duration_ms.shape == (s,)
    assert ir.time_warp.dtype == np.float32 and ir.time_warp.shape == (s, 4)
    assert ir.pressure.dtype == np.float32 and ir.pressure.shape == (s, 4)
    assert ir.tilt_xy.dtype == np.float32 and ir.tilt_xy.shape == (s, 4, 2)
    assert ir.nib_angle.dtype == np.float32 and ir.nib_angle.shape == (s, 4)
    assert ir.observation.dtype == np.uint8 and ir.observation.shape == (s, 7)
    assert ir.confidence.dtype == np.float32 and ir.confidence.shape == (s, 7)
    for key in ("coordinate_unit", "source_provenance", "device_calibration", "seed"):
        assert key in ir.metadata
    assert ir.metadata["coordinate_unit"] == "mm"

    # NPZ exact round-trip
    npz_path = tmp_path / "motor.npz"
    ir.save(npz_path)
    loaded_npz = MotorIR.load(npz_path)
    assert ir.equals(loaded_npz, atol=0.0)

    # JSON round-trip
    json_path = tmp_path / "motor.json"
    ir.save(json_path)
    loaded_json = MotorIR.load(json_path)
    assert ir.equals(loaded_json, atol=1e-6)

    # Empty & concat & channel mask helpers
    empty = MotorIR.empty()
    assert len(empty) == 0
    assert empty.equals(MotorIR.from_json(empty.to_json()))
    combined = MotorIR.concat([ir, ir], reindex_strokes=True)
    assert combined.num_segments == 2 * s
    assert combined.channel_mask("geometry", Observation.GENERATED).all()
    assert ir.serialized_bytes(compressed=True) > 0


def test_document_graph_dtypes_shapes_and_roundtrip(tmp_path: Path) -> None:
    graph = make_sample_document_graph(seed=11, include_correction=True)
    n = graph.num_nodes
    e = graph.num_edges
    assert n > 10 and e > 10
    assert graph.node_type.dtype == np.int16 and graph.node_type.shape == (n,)
    assert graph.content_id.dtype == np.int32 and graph.content_id.shape == (n,)
    assert graph.parent_id.dtype == np.int32 and graph.parent_id.shape == (n,)
    assert graph.box_xyxy_mm.dtype == np.float32 and graph.box_xyxy_mm.shape == (n, 4)
    assert graph.anchor_mm.dtype == np.float32 and graph.anchor_mm.shape == (n, 2)
    assert graph.local_transform.dtype == np.float32 and graph.local_transform.shape == (n, 2, 3)
    assert graph.constraints.dtype == np.uint32 and graph.constraints.shape == (n,)
    assert graph.edge_index.dtype == np.int32 and graph.edge_index.shape == (2, e)
    assert graph.edge_type.dtype == np.int16 and graph.edge_type.shape == (e,)
    assert isinstance(graph.content_table, list)
    assert isinstance(graph.payload, list) and len(graph.payload) == n

    # NPZ exact round-trip
    npz_path = tmp_path / "graph.npz"
    graph.save(npz_path)
    loaded_npz = DocumentGraph.load(npz_path)
    assert graph.equals(loaded_npz, atol=0.0)

    # JSON round-trip
    json_path = tmp_path / "graph.json"
    graph.save(json_path)
    loaded_json = DocumentGraph.load(json_path)
    assert graph.equals(loaded_json, atol=1e-6)


def test_enrollment_and_material_contracts_and_uncertainty_roundtrip(tmp_path: Path) -> None:
    ref = make_sample_reference_batch(batch_size=2, num_patches=20, num_lines=4, as_torch=False)
    assert ref.rgb.shape == (2, 20, 3, 96, 96)
    assert ref.handwriting.shape == (2, 20, 1, 96, 96)
    assert ref.occlusion.shape == (2, 20, 1, 96, 96)
    assert ref.valid.shape == (2, 20) and ref.valid.dtype == np.bool_
    assert ref.box_xyxy.shape == (2, 20, 4)
    assert ref.line_id.shape == (2, 20) and ref.line_id.dtype == np.int32
    assert ref.content_id.shape == (2, 20) and ref.content_id.dtype == np.int32
    assert int(ref.content_id[0, -1]) == -1
    assert ref.content_conf.shape == (2, 20)
    assert ref.skeleton is not None and ref.skeleton.shape == (2, 20, 1, 96, 96)
    assert ref.line_features is not None and ref.line_features.shape == (2, 4, 128)
    assert ref.line_valid is not None and ref.line_valid.shape == (2, 4)

    # Skeleton optional
    ref_no_skel = make_sample_reference_batch(
        batch_size=1, num_patches=8, num_lines=2, include_skeleton=False, as_torch=False
    )
    assert ref_no_skel.skeleton is None

    # Bounds enforcement N <= 64, L <= 16
    with pytest.raises(ValueError, match="exceeds maximum"):
        make_sample_reference_batch(num_patches=MAX_REFERENCE_PATCHES + 1, as_torch=False)
    with pytest.raises(ValueError, match="exceeds maximum"):
        make_sample_reference_batch(num_lines=MAX_REFERENCE_LINES + 1, as_torch=False)

    # GestureEvidence shapes
    ge = make_sample_gesture_evidence(batch_size=2, num_gestures=16, as_torch=False)
    assert ge.family_prob.shape == (2, 16, 96)
    assert ge.mean.shape == (2, 16, 32)
    assert ge.logvar.shape == (2, 16, 32)
    assert ge.reliability.shape == (2, 16)
    assert ge.patch_id.shape == (2, 16) and ge.patch_id.dtype == np.int32
    assert ge.valid.shape == (2, 16) and ge.valid.dtype == np.bool_

    # WriterPosterior serialization preserving uncertainty
    wp = make_sample_writer_posterior(batch_size=2, as_torch=False)
    assert wp.global_mean.shape == (2, 256)
    assert wp.global_logvar.shape == (2, 256)
    assert wp.gesture_mean.shape == (2, 96, 32)
    assert wp.gesture_logvar.shape == (2, 96, 32)
    assert wp.gesture_evidence.shape == (2, 96)
    assert wp.rhythm.shape == (2, 32)
    assert wp.constraint_style.shape == (2, 32)
    assert wp.quality.shape == (2, 1)
    assert validate_writer_posterior(wp).passed

    wp_npz = tmp_path / "writer.npz"
    wp.save(wp_npz)
    wp_loaded_npz = WriterPosterior.load(wp_npz, as_torch=False)
    assert wp.equals(wp_loaded_npz, atol=0.0)
    assert np.array_equal(wp.global_logvar, wp_loaded_npz.global_logvar)
    assert np.array_equal(wp.gesture_logvar, wp_loaded_npz.gesture_logvar)
    assert np.array_equal(wp.gesture_evidence, wp_loaded_npz.gesture_evidence)

    wp_json = tmp_path / "writer.json"
    wp.save(wp_json)
    wp_loaded_json = WriterPosterior.load(wp_json, as_torch=False)
    assert wp.equals(wp_loaded_json, atol=1e-6)

    # MaterialPosterior shapes & round-trip
    mp = make_sample_material_posterior(batch_size=2, pen_type=PenType.FOUNTAIN, as_torch=False)
    assert mp.pen_logits.shape == (2, 4)
    assert mp.ink_rgb_linear.shape == (2, 3)
    assert mp.params.shape == (2, 24)
    assert mp.logvar.shape == (2, 24)
    assert mp.dominant_pen_types == [PenType.FOUNTAIN, PenType.FOUNTAIN]
    assert np.allclose(mp.pen_probs.sum(axis=-1), 1.0, atol=1e-6)

    mp_npz = tmp_path / "material.npz"
    mp.save(mp_npz)
    assert mp.equals(MaterialPosterior.load(mp_npz, as_torch=False), atol=0.0)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in this Python environment")
def test_torch_autograd_preservation() -> None:
    import torch

    wp = make_sample_writer_posterior(batch_size=1, as_torch=True)
    gm = wp.global_mean.clone().detach().requires_grad_(True)
    wp_grad = WriterPosterior(
        global_mean=gm,
        global_logvar=wp.global_logvar,
        gesture_mean=wp.gesture_mean,
        gesture_logvar=wp.gesture_logvar,
        gesture_evidence=wp.gesture_evidence,
        rhythm=wp.rhythm,
        constraint_style=wp.constraint_style,
        quality=wp.quality,
    )
    assert wp_grad.is_torch
    loss = wp_grad.global_mean.pow(2).sum()
    loss.backward()
    assert gm.grad is not None and torch.allclose(gm.grad, 2.0 * gm.detach())


def test_validation_passes_all_9_invariants_on_fixtures() -> None:
    for include_corr in (False, True):
        graph = make_sample_document_graph(seed=42, include_correction=include_corr)
        motor = make_sample_motor_ir(graph, seed=42, include_correction=include_corr)

        assert validate_document_graph(graph).passed
        assert validate_motor_ir(motor).passed

        report = validate(graph, motor)
        assert isinstance(report, ValidationReport)
        assert report.passed, report.to_json()
        assert len(report.invariants) == 9
        assert report.metrics["realization_rate"] == 1.0
        assert report.metrics["max_plot_anchor_error_ticks"] <= 1e-5
        assert report.metrics["table_cell_assignment_rate"] == 1.0
        assert report.metrics["missing_numeric_count"] == 0
        # Machine-readable JSON check
        parsed = json.loads(report.to_json())
        assert parsed["passed"] is True
        assert len(parsed["invariants"]) == 9


def test_validation_invariant_1_mandatory_realization_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    motor = make_sample_motor_ir(graph, seed=42)
    # Remove all segments for one mandatory glyph
    mandatory_glyph = int(graph.nodes_of_type(NodeType.GLYPH)[0])
    keep = motor.node_id != mandatory_glyph
    trimmed = MotorIR(
        node_id=motor.node_id[keep],
        stroke_id=motor.stroke_id[keep],
        operation=motor.operation[keep],
        bezier_mm=motor.bezier_mm[keep],
        duration_ms=motor.duration_ms[keep],
        time_warp=motor.time_warp[keep],
        pressure=motor.pressure[keep],
        tilt_xy=motor.tilt_xy[keep],
        nib_angle=motor.nib_angle[keep],
        observation=motor.observation[keep],
        confidence=motor.confidence[keep],
        metadata=motor.metadata,
    )
    report = validate(graph, trimmed)
    assert not report.passed
    inv1 = report.get("mandatory_semantic_node_realization")
    assert inv1 is not None and not inv1.passed


def test_validation_invariant_2_geometry_nan_and_degenerate_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    motor = make_sample_motor_ir(graph, seed=42)
    draw_idx = int(np.flatnonzero(motor.operation == int(Operation.DRAW))[0])
    motor.bezier_mm[draw_idx, :, :] = motor.bezier_mm[draw_idx, 0:1, :]  # zero length DRAW
    motor.time_warp[draw_idx] = np.array([0.0, 0.8, 0.3, 1.0], dtype=np.float32)  # non-monotonic
    report = validate(graph, motor)
    assert not report.passed
    inv2 = report.get("valid_contact_geometry")
    assert inv2 is not None and not inv2.passed


def test_validation_invariant_3_positive_duration_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    motor = make_sample_motor_ir(graph, seed=42)
    motor.duration_ms[0] = -1.0
    report = validate(graph, motor)
    assert not report.passed
    inv3 = report.get("positive_duration")
    assert inv3 is not None and not inv3.passed


def test_validation_invariant_4_bounded_pressure_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    motor = make_sample_motor_ir(graph, seed=42)
    motor.pressure[0, 1] = 1.25
    report = validate(graph, motor)
    assert not report.passed
    inv4 = report.get("bounded_pressure")
    assert inv4 is not None and not inv4.passed


def test_validation_invariant_5_pen_up_zero_ink_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    motor = make_sample_motor_ir(graph, seed=42)
    air_idx = int(np.flatnonzero(motor.operation == int(Operation.AIR_MOVE))[0])
    motor.pressure[air_idx, :] = 0.2
    report = validate(graph, motor)
    assert not report.passed
    inv5 = report.get("pen_up_zero_ink")
    assert inv5 is not None and not inv5.passed


def test_validation_invariant_6_plot_anchor_tolerance_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    motor = make_sample_motor_ir(graph, seed=42)
    curve_node = int(graph.nodes_of_type(NodeType.CURVE)[0])
    curve_segs = np.flatnonzero(motor.node_id == curve_node)
    # Shift curve by 3.0 mm (= 0.15 ticks > 0.05 tick limit)
    motor.bezier_mm[curve_segs, :, 1] += 3.0
    report = validate(graph, motor)
    assert not report.passed
    inv6 = report.get("plot_anchor_tolerance")
    assert inv6 is not None and not inv6.passed
    assert report.metrics["max_plot_anchor_error_ticks"] > 0.05


def test_validation_invariant_7_math_relations_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    motor = make_sample_motor_ir(graph, seed=42)
    # Push numerator strokes BELOW denominator strokes
    num_edge = graph.edges_of_type(EdgeType.NUMERATOR_OF)
    num_node = int(num_edge[0, 0])
    num_segs = np.flatnonzero((motor.node_id == num_node) & motor.is_contact_mask())
    motor.bezier_mm[num_segs, :, 1] += 30.0
    report = validate(graph, motor)
    assert not report.passed
    inv7 = report.get("math_relations_intact")
    assert inv7 is not None and not inv7.passed


def test_validation_invariant_8_template_and_cell_preservation_failure() -> None:
    graph = make_sample_document_graph(seed=42)
    # 8a: Mutate printed template label content
    locked_labels = [
        i
        for i in graph.nodes_of_type(NodeType.LABEL).tolist()
        if graph.has_flag(i, ConstraintFlag.TEMPLATE_LOCKED)
    ]
    cid = int(graph.content_id[locked_labels[0]])
    graph.content_table[cid] = "MUTATED_TITLE"
    report_a = validate_document_graph(graph)
    assert not report_a.passed
    inv8_a = report_a.get("template_content_preserved")
    assert inv8_a is not None and not inv8_a.passed

    # 8b: Spill a handwritten table cell's strokes outside its cell box
    graph2 = make_sample_document_graph(seed=42)
    motor2 = make_sample_motor_ir(graph2, seed=42)
    num_glyphs = [
        i
        for i in graph2.nodes_of_type(NodeType.GLYPH).tolist()
        if graph2.has_flag(i, ConstraintFlag.PRESERVE_NUMERIC)
    ]
    segs = np.flatnonzero((motor2.node_id == num_glyphs[0]) & motor2.is_contact_mask())
    motor2.bezier_mm[segs, :, 0] += 80.0
    report_b = validate(graph2, motor2)
    assert not report_b.passed
    inv8_b = report_b.get("template_content_preserved")
    assert inv8_b is not None and not inv8_b.passed
    assert report_b.metrics["table_cell_assignment_rate"] < 1.0


def test_validation_invariant_9_explicit_correction_annotations_failure() -> None:
    graph = make_sample_document_graph(seed=42, include_correction=False)
    motor = make_sample_motor_ir(graph, seed=42, include_correction=False)
    # Turn a normal glyph's DRAW into CROSS_OUT without any CORRECTION node
    draw_idx = int(np.flatnonzero(motor.operation == int(Operation.DRAW))[0])
    motor.operation[draw_idx] = int(Operation.CROSS_OUT)
    report = validate(graph, motor)
    assert not report.passed
    inv9 = report.get("explicit_correction_annotations")
    assert inv9 is not None and not inv9.passed

    # Also test a CORRECTION node with missing target
    b = DocumentGraphBuilder()
    page = b.add_node(NodeType.PAGE, [0, 0, 100, 100])
    b.add_node(NodeType.CORRECTION, [10, 10, 20, 20], parent_id=page, payload={})
    bad_graph = b.build()
    report2 = validate_document_graph(bad_graph)
    assert not report2.passed
    inv9_2 = report2.get("explicit_correction_annotations")
    assert inv9_2 is not None and not inv9_2.passed
