"""Unit tests for OpenWriting deterministic document compiler."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from openwriting.compiler import (
    FullPhysicsLabReportSpec,
    MathFraction,
    MathMatrix,
    MathRoot,
    MathScript,
    PhysicsLabReportSpec,
    PlotSpec,
    TableSpec,
    TemplateRegion,
    available_backends,
    build_constrained_curve_mm,
    build_rbf_covariance,
    compile_document,
    compile_full_physics_lab_report,
    compile_math_standalone,
    compile_onto_template,
    compile_physics_lab_report,
    compile_plot,
    compile_table,
    find_cjk_font_path,
    load_cjk_font,
    normalize_illumination,
    parse_math_ast,
    parse_template,
    project_constrained_gp,
    register_layout_backend,
    unregister_layout_backend,
)
from openwriting.contracts import (
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
    make_sample_motor_ir,
    validate,
    validate_document_graph,
)


def test_constrained_gp_projection_exact_sub_1e12() -> None:
    s = np.linspace(0.0, 1.0, 61, dtype=np.float64)
    k_w = build_rbf_covariance(s, lengthscale=0.2, amplitude=1.5, jitter=1e-10)
    rng = np.random.default_rng(123)
    delta = np.linalg.cholesky(k_w) @ rng.standard_normal((61, 2))

    # Test both point-selector constraints and general linear combination constraints
    a_mat = np.zeros((5, 61), dtype=np.float64)
    for r, idx in enumerate([0, 15, 30, 45, 60]):
        a_mat[r, idx] = 1.0
    # Add an interpolated linear constraint row (midpoint between samples 7 and 8)
    a_interp = np.zeros((1, 61), dtype=np.float64)
    a_interp[0, 7] = 0.5
    a_interp[0, 8] = 0.5
    a_full = np.vstack([a_mat, a_interp])

    raw_err = float(np.max(np.linalg.norm(a_full @ delta, axis=-1)))
    assert raw_err > 0.1  # unconstrained GP clearly violates anchors

    delta_star = project_constrained_gp(delta, k_w, a_full)
    proj_err = float(np.max(np.linalg.norm(a_full @ delta_star, axis=-1)))
    assert proj_err <= 1e-12, f"Expected <=1e-12 anchor residual, got {proj_err}"

    # Verify non-trivial smooth perturbation survives between anchors
    free_mask = np.ones(61, dtype=bool)
    free_mask[[0, 7, 8, 15, 30, 45, 60]] = False
    assert float(np.max(np.linalg.norm(delta_star[free_mask], axis=-1))) > 0.02

    # High-level curve builder test
    anchors = np.array([[30.0, 200.0], [60.0, 185.0], [90.0, 160.0], [120.0, 130.0]], dtype=np.float64)
    pts_a, anc_idx_a, err_a = build_constrained_curve_mm(anchors, seed=42)
    pts_b, anc_idx_b, err_b = build_constrained_curve_mm(anchors, seed=42)
    pts_c, _, err_c = build_constrained_curve_mm(anchors, seed=99)

    assert err_a <= 1e-12 and err_b <= 1e-12 and err_c <= 1e-12
    assert np.array_equal(pts_a, pts_b)
    assert np.array_equal(anc_idx_a, anc_idx_b)
    assert not np.allclose(pts_a, pts_c)  # different seed changes inter-anchor shape
    assert np.allclose(pts_a[anc_idx_a], anchors, atol=1e-12)


def test_math_compiler_fraction_scripts_roots_and_matrix() -> None:
    # Vertical-slice display fraction
    g_frac = compile_math_standalone(r"v = \frac{\Delta x}{\Delta t}", display=True)
    assert validate_document_graph(g_frac).passed
    assert len(g_frac.nodes_of_type(NodeType.FRACTION)) == 1
    assert g_frac.edges_of_type(EdgeType.NUMERATOR_OF).shape[1] == 1
    assert g_frac.edges_of_type(EdgeType.DENOMINATOR_OF).shape[1] == 1
    m_frac = make_sample_motor_ir(g_frac, seed=42)
    rep_frac = validate(g_frac, m_frac)
    assert rep_frac.passed, rep_frac.to_json()

    # Complex 2D math AST: subscript, superscript, root, matrix
    complex_expr = r"v_0^2 + \sqrt[3]{2a\Delta x} = \begin{matrix} 1 & 2 \\ 3 & 4 \end{matrix}"
    ast = parse_math_ast(complex_expr)
    assert any(isinstance(n, MathScript) for n in getattr(ast, "items", ()))
    assert any(isinstance(n, MathRoot) for n in getattr(ast, "items", ()))
    assert any(isinstance(n, MathMatrix) for n in getattr(ast, "items", ()))

    g_complex = compile_math_standalone(complex_expr, display=True)
    assert len(g_complex.nodes_of_type(NodeType.SUPERSCRIPT)) == 1
    assert len(g_complex.nodes_of_type(NodeType.SUBSCRIPT)) == 1
    assert len(g_complex.nodes_of_type(NodeType.ROOT)) == 1
    assert len(g_complex.nodes_of_type(NodeType.RADICAL)) == 1
    assert len(g_complex.nodes_of_type(NodeType.MATRIX)) == 1
    assert g_complex.edges_of_type(EdgeType.SCRIPT_OF).shape[1] >= 2

    m_complex = make_sample_motor_ir(g_complex, seed=7)
    rep_complex = validate(g_complex, m_complex)
    assert rep_complex.passed, rep_complex.to_json()


def test_table_compiler_cell_containment_and_numeric_preservation() -> None:
    b = DocumentGraphBuilder()
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 297.0], parent_id=-1, content="page_0")
    spec = TableSpec(
        headers=["t (s)", "x (m)", "v (m/s)"],
        rows=[["0.50", "1.25", "2.50"], ["1.00", "5.00", "5.00"]],
    )
    res = compile_table(b, page, spec, x0_mm=20.0, y0_mm=40.0)
    graph = b.build()

    assert len(res.header_cell_ids) == 3
    assert len(res.data_cell_ids) == 2 and all(len(r) == 3 for r in res.data_cell_ids)
    assert validate_document_graph(graph).passed

    # Verify every handwritten glyph box is strictly inside its parent CELL box
    for row_ids in res.data_cell_ids:
        for cid in row_ids:
            assert graph.has_flag(cid, ConstraintFlag.PRESERVE_NUMERIC)
            cbox = graph.box_xyxy_mm[cid]
            children = graph.children_of(cid)
            assert len(children) > 0
            for gid in children:
                gbox = graph.box_xyxy_mm[gid]
                assert gbox[0] >= cbox[0] and gbox[2] <= cbox[2]
                assert gbox[1] >= cbox[1] and gbox[3] <= cbox[3]

    motor = make_sample_motor_ir(graph, seed=42)
    report = validate(graph, motor)
    assert report.passed, report.to_json()
    assert report.metrics["table_cell_assignment_rate"] == 1.0
    assert report.metrics["missing_numeric_count"] == 0


def test_pdf_and_image_template_parser_fallbacks(tmp_path: Path) -> None:
    backends = available_backends()
    assert isinstance(backends, dict) and backends["PIL"] is True

    # 1. Minimal synthetic A4 PDF (595.28 x 841.89 pt == 210.0 x 297.0 mm)
    pdf_path = tmp_path / "lab_template.pdf"
    pdf_path.write_bytes(
        b"%PDF-1.4\n1 0 obj << /Type /Page /MediaBox [0 0 595.28 841.89] >> endobj\n%%EOF\n"
    )
    pdf_doc = parse_template(pdf_path)
    assert len(pdf_doc.pages) == 1
    assert abs(pdf_doc.pages[0].width_mm - 210.0) < 0.2
    assert abs(pdf_doc.pages[0].height_mm - 297.0) < 0.2
    assert len(pdf_doc.pages[0].regions) >= 2

    # 2. Synthetic template PNG with header band, horizontal rule, and writable whitespace
    img_arr = np.full((600, 420, 3), 255, dtype=np.uint8)
    img_arr[30:55, 40:300, :] = 30  # printed header text band
    img_arr[70:73, 30:390, :] = 20  # thin horizontal ruling line
    img_path = tmp_path / "template.png"
    Image.fromarray(img_arr).save(img_path)

    img_doc = parse_template(img_path, page_width_mm=210.0)
    assert len(img_doc.pages) == 1
    assert abs(img_doc.pages[0].width_mm - 210.0) < 1e-3
    kinds = {r.kind for r in img_doc.pages[0].regions}
    assert "printed_text" in kinds
    assert "rule" in kinds
    assert "writable_area" in kinds


def test_vertical_slice_physics_lab_report_end_to_end(tmp_path: Path) -> None:
    spec = PhysicsLabReportSpec(seed=42, include_correction=False)
    graph = compile_physics_lab_report(spec)
    graph_repeat = compile_physics_lab_report(spec)
    assert graph.equals(graph_repeat, atol=0.0)  # deterministic

    # Verify required vertical-slice elements exist
    joined_table = " ".join(graph.content_table)
    assert "实验名称：匀加速直线运动" in joined_table
    assert "测量距离" in joined_table
    assert "测量时间" in joined_table
    assert r"v = \frac{\Delta x}{\Delta t}" in graph.content_table
    for expected_val in ("0.50", "1.25", "2.50", "1.00", "5.00"):
        assert expected_val in graph.content_table

    # Verify plot GP anchor error <= 1e-12
    curve_ids = graph.nodes_of_type(NodeType.CURVE).tolist()
    assert len(curve_ids) == 1
    curve_payload = graph.payload[curve_ids[0]]
    assert curve_payload["max_anchor_error_mm"] <= 1e-12
    assert curve_payload["max_anchor_error_ticks"] <= 1e-12
    assert len(graph.nodes_of_type(NodeType.MARKER)) == 5
    assert len(graph.nodes_of_type(NodeType.FRACTION)) == 1
    assert len(graph.nodes_of_type(NodeType.TABLE)) == 1
    assert len(graph.nodes_of_type(NodeType.PLOT)) == 1

    # Verify graph round-trip serialization
    npz_path = tmp_path / "physics_report.npz"
    graph.save(npz_path)
    assert graph.equals(DocumentGraph.load(npz_path), atol=0.0)

    # Realize into valid MotorIR and verify ALL 9 contract invariants pass
    motor = make_sample_motor_ir(graph, seed=42)
    report = validate(graph, motor)
    assert report.passed, report.to_json()
    assert report.metrics["realization_rate"] == 1.0
    assert report.metrics["table_cell_assignment_rate"] == 1.0
    assert report.metrics["missing_numeric_count"] == 0
    assert report.metrics["max_plot_anchor_error_ticks"] <= 0.05

    # Test with explicit CORRECTION annotation + replacement text
    spec_corr = PhysicsLabReportSpec(seed=42, include_correction=True, correction_replacement="实")
    graph_corr = compile_physics_lab_report(spec_corr)
    assert len(graph_corr.nodes_of_type(NodeType.CORRECTION)) == 1
    motor_corr = make_sample_motor_ir(graph_corr, seed=42)
    rep_corr = validate(graph_corr, motor_corr)
    assert rep_corr.passed, rep_corr.to_json()
    assert rep_corr.metrics["correction_node_count"] == 1
    assert rep_corr.metrics["cross_out_segment_count"] >= 1


def test_generic_compile_document_with_template_image() -> None:
    template_img = np.full((300, 210, 3), 255, dtype=np.uint8)
    template_img[15:25, 20:190, :] = 30
    graph = compile_document(
        blocks=[
            {"type": "prose", "text": "实验结论：加速度恒定。", "template_locked": False},
            {"type": "inline_math", "prefix": "加速度 ", "latex": r"a = 10.0\text{ m/s}^2"},
            {"type": "math", "latex": r"x = \frac{1}{2} a t^2", "display": True},
            {
                "type": "table",
                "spec": TableSpec(headers=["t", "x"], rows=[["0.50", "1.25"]]),
            },
            {
                "type": "plot",
                "spec": PlotSpec(
                    data_points=[(0.0, 0.0), (0.5, 1.25), (1.0, 5.0)],
                    x_range=(0.0, 1.0),
                    y_range=(0.0, 5.5),
                    x_ticks=[0.0, 0.5, 1.0],
                    y_ticks=[0.0, 2.5, 5.0],
                ),
            },
        ],
        template_source=template_img,
        seed=7,
    )
    motor = make_sample_motor_ir(graph, seed=7)
    report = validate(graph, motor)
    assert report.passed, report.to_json()


def test_full_university_physics_lab_report_compiler() -> None:
    spec = FullPhysicsLabReportSpec(seed=42, include_correction=True, correction_count=2)
    graph = compile_full_physics_lab_report(spec)
    graph2 = compile_full_physics_lab_report(spec)
    assert graph.equals(graph2, atol=0.0)

    # Verify fits cleanly inside A4 (210 x 297 mm)
    assert float(graph.payload[0]["content_bottom_y_mm"]) <= 290.0
    assert float(graph.box_xyxy_mm[:, 3].max()) <= 297.0

    # Count handwritten Chinese characters (>= 200) and verify repeated chars
    handwritten_chars: list[str] = []
    for nid in graph.nodes_of_type(NodeType.GLYPH).tolist():
        if graph.has_flag(nid, ConstraintFlag.HANDWRITTEN) and not graph.has_flag(
            nid, ConstraintFlag.TEMPLATE_LOCKED
        ):
            ch = graph.content_of(nid)
            handwritten_chars.append(ch)
    cjk_chars = [c for c in handwritten_chars if len(c) == 1 and 0x4E00 <= ord(c) <= 0x9FFF]
    assert len(cjk_chars) >= 200, f"Expected >=200 handwritten Chinese chars, got {len(cjk_chars)}"

    for repeated_ch in ("的", "了", "实", "验", "测", "量"):
        cnt = cjk_chars.count(repeated_ch)
        assert cnt >= 2, f"Expected repeated char {repeated_ch!r} >= 2 times, got {cnt}"

    # Verify Greek letters Δ, π, μ, Ω and 2D math structures (fraction, root, sub/superscripts)
    all_symbols = set(handwritten_chars)
    for sym in ("Δ", "π", "μ", "Ω"):
        assert sym in all_symbols, f"Missing Greek symbol {sym!r} in full lab report"
    assert len(graph.nodes_of_type(NodeType.FRACTION)) >= 1
    assert len(graph.nodes_of_type(NodeType.ROOT)) >= 1
    assert len(graph.nodes_of_type(NodeType.SUPERSCRIPT)) >= 1
    assert len(graph.nodes_of_type(NodeType.SUBSCRIPT)) >= 1

    # Verify ruled underlines exist
    underlines = [
        i
        for i in graph.nodes_of_type(NodeType.RULE).tolist()
        if graph.payload[i].get("role") == "answer_underline"
    ]
    assert len(underlines) >= 6

    # Verify 5-row numeric measurement table
    tables = graph.nodes_of_type(NodeType.TABLE).tolist()
    assert len(tables) == 1
    assert graph.payload[tables[0]]["data_rows"] == 5
    assert graph.payload[tables[0]]["cols"] == 5

    # Verify scientific plot with error bars + <= 1e-12 constrained GP anchor error
    error_bars = [
        i
        for i in graph.nodes_of_type(NodeType.RULE).tolist()
        if graph.payload[i].get("role") == "error_bar"
    ]
    assert len(error_bars) >= 4
    curve_id = int(graph.nodes_of_type(NodeType.CURVE)[0])
    assert graph.payload[curve_id]["max_anchor_error_mm"] <= 1e-12
    assert graph.payload[curve_id]["max_anchor_error_ticks"] <= 1e-12

    # Realize & validate all 9 contract invariants (including 2 explicit corrections)
    motor = make_sample_motor_ir(graph, seed=42)
    rep = validate(graph, motor)
    assert rep.passed, rep.to_json()
    assert rep.metrics["realization_rate"] == 1.0
    assert rep.metrics["table_cell_assignment_rate"] == 1.0
    assert rep.metrics["correction_node_count"] == 2
    assert rep.metrics["cross_out_segment_count"] >= 2


def test_custom_blank_png_and_pdf_template_detection_and_overlay(tmp_path: Path) -> None:
    # Build a synthetic blank A4 PNG with printed title, 2 ruled fill lines, and a 3x3 grid table
    img = np.full((594, 420, 3), 255, dtype=np.uint8)
    img[24:44, 30:270, :] = 25  # printed header
    img[92:95, 30:390, :] = 35  # horizontal answer rule 1
    img[132:135, 30:390, :] = 35  # horizontal answer rule 2
    # 3x3 grid table in y=[180..300], x=[40..380]
    for ry in (180, 220, 260, 300):
        img[ry : ry + 3, 40:383, :] = 30
    for cx in (40, 153, 266, 380):
        img[180:303, cx : cx + 3, :] = 30
    png_path = tmp_path / "blank_lab_sheet.png"
    Image.fromarray(img).save(png_path)

    parsed = parse_template(png_path, page_width_mm=210.0)
    kinds = {r.kind for r in parsed.pages[0].regions}
    assert "printed_text" in kinds
    assert "rule" in kinds
    assert "fillable_line" in kinds
    assert "table_area" in kinds
    table_regs = [r for r in parsed.pages[0].regions if r.kind == "table_area"]
    assert table_regs[0].metadata["detected_rows"] == 3
    assert table_regs[0].metadata["detected_cols"] == 3

    graph = compile_onto_template(
        png_path,
        prose_paragraphs=["实验目的：验证空白模板自动检测。", "实验步骤：记录数据并作图。"],
        formulas=[r"v = \frac{\Delta x}{\Delta t}"],
        table=TableSpec(headers=["t", "x", "v"], rows=[["0.50", "1.25", "2.50"], ["1.00", "5.00", "5.00"]]),
        include_correction=True,
        seed=42,
    )
    motor = make_sample_motor_ir(graph, seed=42)
    rep = validate(graph, motor)
    assert rep.passed, rep.to_json()

    # Also test custom blank PDF template overlay
    pdf_path = tmp_path / "blank_form.pdf"
    pdf_path.write_bytes(
        b"%PDF-1.4\n1 0 obj << /Type /Page /MediaBox [0 0 595.28 841.89] >> endobj\n%%EOF\n"
    )
    graph_pdf = compile_onto_template(
        pdf_path,
        prose_paragraphs=["实验结论：误差在允许范围内。"],
        formulas=[r"a = \frac{2\Delta x}{\Delta t^2}"],
        seed=7,
    )
    rep_pdf = validate(graph_pdf, make_sample_motor_ir(graph_pdf, seed=7))
    assert rep_pdf.passed, rep_pdf.to_json()


def test_u6_inline_blank_underlines_splitting(tmp_path: Path) -> None:
    # Simulate a single Chinese lab header line: "姓名：______  学号：______  日期：______"
    # Page width 210 mm at 2 px/mm -> 420 px wide, 300 px tall (150 mm)
    img = np.full((300, 420, 3), 252, dtype=np.uint8)
    # 3 tall label glyph clusters + 3 thin underlines along the same baseline (y=40..54, underline at y=52..54)
    labels = [(24, 52), (144, 172), (264, 292)]
    blanks = [(56, 132), (176, 252), (296, 386)]
    for lx0, lx1 in labels:
        img[40:54, lx0:lx1, :] = 25
    for bx0, bx1 in blanks:
        img[52:54, bx0:bx1, :] = 30

    p = tmp_path / "inline_blanks.png"
    Image.fromarray(img).save(p)
    doc = parse_template(p, page_width_mm=210.0)
    fillables = sorted(
        [r for r in doc.pages[0].regions if r.kind == "fillable_line"],
        key=lambda r: r.box_xyxy_mm[0],
    )
    assert len(fillables) == 3, f"Expected 3 inline blank fields, got {len(fillables)}: {fillables}"
    assert all(r.metadata.get("inline") is True for r in fillables)
    # Verify non-overlapping horizontal separation matching the 3 blanks
    for k, (bx0, bx1) in enumerate(blanks):
        fx0, _, fx1, _ = fillables[k].box_xyxy_mm
        assert abs(fx0 - bx0 * 0.5) < 2.0
        assert abs(fx1 - bx1 * 0.5) < 2.0


def test_u6_three_line_scientific_table_detection(tmp_path: Path) -> None:
    # Chinese three-line scientific table (三线表): 3 aligned horizontal rules, header text, NO vertical lines
    img = np.full((594, 420, 3), 252, dtype=np.uint8)
    # Top thick rule at y=160..163, header text columns at y=168..178, mid thin rule at y=184..186, bottom thick rule at y=260..263
    img[160:163, 40:380, :] = 20
    for cx0, cx1 in ((60, 110), (175, 235), (300, 360)):
        img[168:178, cx0:cx1, :] = 30
    img[184:186, 40:380, :] = 30
    img[260:263, 40:380, :] = 20

    p = tmp_path / "three_line_table.png"
    Image.fromarray(img).save(p)
    doc = parse_template(p, page_width_mm=210.0)
    tables = [r for r in doc.pages[0].regions if r.kind == "table_area"]
    assert len(tables) == 1, f"Expected 1 three-line table, got {tables}"
    tbl = tables[0]
    assert tbl.metadata["table_style"] == "three_line"
    assert tbl.metadata["detected_cols"] == 3
    assert tbl.metadata["top_rule_y_mm"] < tbl.metadata["header_rule_y_mm"] < tbl.metadata["bottom_rule_y_mm"]
    # Three-line rules must not falsely turn into fillable answer lines
    fillables = [r for r in doc.pages[0].regions if r.kind == "fillable_line"]
    assert len(fillables) == 0


def test_u6_shadowed_blank_form_adaptive_illumination(tmp_path: Path) -> None:
    # Photographed blank form with heavy uneven desk shadow: left paper=0.95 -> right shadow paper=0.36
    h, w = 594, 420
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    paper = 0.95 - 0.56 * (xx / float(w)) - 0.04 * (yy / float(h))
    img_f = paper.copy()

    # Draw ink as multiplicative reflectance drop (ink = 0.18 * local paper) across BOTH bright and deeply shadowed zones!
    def draw_ink(y0: int, y1: int, x0: int, x1: int) -> None:
        img_f[y0:y1, x0:x1] *= 0.18

    # Header band spanning bright->shadow
    draw_ink(26, 42, 30, 340)
    # Inline blanks in shadowed right half: label + 2 underlines
    draw_ink(80, 94, 40, 72)
    draw_ink(92, 94, 78, 190)
    draw_ink(80, 94, 210, 244)
    draw_ink(92, 94, 250, 385)  # deeply inside paper=0.38 shadow!
    # L-axis plot spanning across the shadow
    draw_ink(220, 420, 70, 73)    # Y-axis
    draw_ink(418, 421, 70, 370)   # X-axis
    for tx in (130, 190, 250, 310, 360):
        draw_ink(414, 425, tx, tx + 2)

    img_u8 = np.clip(img_f * 255.0, 0, 255).astype(np.uint8)
    rgb = np.stack([img_u8, img_u8, img_u8], axis=-1)
    norm, bg = normalize_illumination(img_f)
    assert float(bg.max() - bg.min()) > 0.35
    assert float(norm[300, 380]) > 0.90  # shadowed blank paper normalized cleanly to ~1.0!

    p = tmp_path / "shadowed_form.png"
    Image.fromarray(rgb).save(p)
    doc = parse_template(p, page_width_mm=210.0)
    kinds = {r.kind for r in doc.pages[0].regions}
    assert "fillable_line" in kinds
    assert "plot_area" in kinds
    fillables = [r for r in doc.pages[0].regions if r.kind == "fillable_line"]
    assert len(fillables) == 2
    plots = [r for r in doc.pages[0].regions if r.kind == "plot_area"]
    assert plots[0].metadata["plot_style"] == "axes_ticks"
    assert len(plots[0].metadata["x_ticks_mm"]) >= 4


def test_u6_plot_area_axes_ticks_and_graph_grid_and_overlay(tmp_path: Path) -> None:
    # 1. Empty uniform 6x6 graph-paper grid -> must be classified as plot_area ("graph_grid"), NOT table_area
    grid_img = np.full((594, 420, 3), 255, dtype=np.uint8)
    for ry in range(160, 401, 40):  # 7 lines = 6 rows (20 mm each -> wait: 20 px = 10 mm)
        grid_img[ry : ry + 2, 60:302, :] = 35
    for cx in range(60, 301, 40):   # 7 lines = 6 cols
        grid_img[160:402, cx : cx + 2, :] = 35
    # wait: 40 px * 0.5 mm/px = 20 mm > 18 mm -> use 24 px = 12 mm uniform graph paper!
    grid_img[:] = 255
    for ry in range(180, 325, 24):  # 7 lines = 6 rows @ 12 mm
        grid_img[ry : ry + 2, 70:264, :] = 40
    for cx in range(70, 263, 24):   # 9 lines = 8 cols @ 12 mm
        grid_img[180:326, cx : cx + 2, :] = 40

    gp = tmp_path / "graph_paper.png"
    Image.fromarray(grid_img).save(gp)
    gdoc = parse_template(gp, page_width_mm=210.0)
    gplots = [r for r in gdoc.pages[0].regions if r.kind == "plot_area"]
    assert len(gplots) == 1
    assert gplots[0].metadata["plot_style"] == "graph_grid"
    assert abs(gplots[0].metadata["tick_spacing_x_mm"] - 12.0) < 0.8
    assert abs(gplots[0].metadata["tick_spacing_y_mm"] - 12.0) < 0.8

    # 2. Overlay a PlotSpec directly onto the detected plot_area and validate all 9 invariants
    overlay_graph = compile_onto_template(
        gp,
        prose_paragraphs=["图1 坐标纸实测曲线"],
        plot=PlotSpec(
            data_points=[(0.0, 0.0), (0.5, 1.25), (1.0, 5.0)],
            x_range=(0.0, 1.0),
            y_range=(0.0, 5.5),
            x_ticks=[0.0, 0.5, 1.0],
            y_ticks=[0.0, 2.5, 5.0],
        ),
        seed=42,
    )
    rep = validate(overlay_graph, make_sample_motor_ir(overlay_graph, seed=42))
    assert rep.passed, rep.to_json()
    assert rep.metrics["max_plot_anchor_error_ticks"] <= 0.05


def test_u6_native_pdf_vectors_and_pluggable_layout_backend(tmp_path: Path) -> None:
    # Minimal valid PDF containing native vector operators (m/l/re):
    # - 2 inline blanks on y_pt=720 (~43 mm from top of A4 841.89 pt)
    # - A three-line scientific table at y_pt=640, 615, 520
    # - An L-axis plot (origin x=100, y=220; X-axis to x=450; Y-axis to y=420) + 3 ticks
    stream = "\n".join(
        [
            "q",
            # 2 inline blanks on same baseline y=720
            "90 720 m 220 720 l S",
            "290 720 m 440 720 l S",
            # Three-line table (top=640, header=615, bottom=520)
            "80 640 m 500 640 l S",
            "80 615 m 500 615 l S",
            "80 520 m 500 520 l S",
            # L-axis plot + ticks
            "100 220 m 450 220 l S",
            "100 220 m 100 420 l S",
            "200 216 m 200 224 l S",
            "300 216 m 300 224 l S",
            "400 216 m 400 224 l S",
            "Q",
        ]
    ).encode("ascii")
    # Build a spec-compliant PDF 1.4 file with /Catalog -> /Pages -> /Page -> /Contents
    # so BOTH native PyMuPDF (`page.get_drawings()`) AND raw vector fallback parse it directly!
    obj1 = b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
    obj2 = b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
    obj3 = b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595.28 841.89] /Contents 4 0 R >>\nendobj\n"
    obj4 = (
        b"4 0 obj\n<< /Length "
        + str(len(stream)).encode("ascii")
        + b" >>\nstream\n"
        + stream
        + b"\nendstream\nendobj\n"
    )
    header = b"%PDF-1.4\n"
    offsets: list[int] = []
    body = bytearray(header)
    for obj in (obj1, obj2, obj3, obj4):
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    xref_lines = [b"xref\n0 5\n0000000000 65535 f \n"] + [
        f"{off:010d} 00000 n \n".encode("ascii") for off in offsets
    ]
    body.extend(b"".join(xref_lines))
    body.extend(
        f"trailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    pdf_path = tmp_path / "vector_lab.pdf"
    pdf_path.write_bytes(bytes(body))

    pdoc = parse_template(pdf_path)
    regs = pdoc.pages[0].regions
    fillables = [r for r in regs if r.kind == "fillable_line"]
    tables = [r for r in regs if r.kind == "table_area"]
    plots = [r for r in regs if r.kind == "plot_area"]
    assert len(fillables) == 2
    assert all(r.metadata.get("inline") is True for r in fillables)
    assert len(tables) == 1 and tables[0].metadata["table_style"] == "three_line"
    assert len(plots) == 1 and plots[0].metadata["plot_style"] == "axes_ticks"
    assert len(plots[0].metadata["x_ticks_mm"]) == 3

    # Pluggable layout backend hook: graceful fallback when doclayout_yolo absent + custom backend hook
    blank = np.full((300, 210, 3), 255, dtype=np.uint8)
    doc_fb = parse_template(blank, page_width_mm=210.0, backend="doclayout")
    assert doc_fb.pages[0].metadata["requested_backend"] == "doclayout"

    def _mock_doclayout(_gray: np.ndarray, w_mm: float, _h_mm: float) -> list[TemplateRegion]:
        return [
            TemplateRegion(
                region_id="mock_doclayout_fig_0",
                kind="plot_area",
                box_xyxy_mm=(30.0, 120.0, w_mm - 30.0, 200.0),
                confidence=0.97,
                metadata={"plot_style": "doclayout_detected"},
            )
        ]

    register_layout_backend("doclayout", _mock_doclayout)
    try:
        doc_custom = parse_template(blank, page_width_mm=210.0, backend="doclayout")
        assert doc_custom.pages[0].metadata["neural_backend_used"] == "doclayout"
        assert any(r.region_id == "mock_doclayout_fig_0" for r in doc_custom.pages[0].regions)
        doc_classical = parse_template(blank, page_width_mm=210.0, backend="classical")
        assert doc_classical.pages[0].metadata["neural_backend_used"] is None
    finally:
        unregister_layout_backend("doclayout")


def test_cjk_font_discovery_student_sizing_margins_and_sqrt_overbar() -> None:
    from PIL import ImageDraw

    # 1. CJK font discovery resolves a real CJK font and renders distinct Chinese glyphs (no tofu boxes)
    font_path = find_cjk_font_path()
    assert font_path is not None and Path(font_path).is_file()
    font = load_cjk_font(28)
    glyph_arrays = []
    for ch in ("实", "验", "测"):
        canvas = Image.new("L", (40, 40), 255)
        ImageDraw.Draw(canvas).text((4, 4), ch, fill=0, font=font)
        arr = np.asarray(canvas)
        assert (arr < 200).sum() > 20, f"CJK glyph {ch!r} rendered empty"
        glyph_arrays.append(arr)
    assert not np.array_equal(glyph_arrays[0], glyph_arrays[1])
    assert not np.array_equal(glyph_arrays[1], glyph_arrays[2])

    # 2. Everyday student Hanzi sizing (6.2–7.2 mm), compact punctuation, AND strict left/right page margins!
    vspec = PhysicsLabReportSpec()
    fspec = FullPhysicsLabReportSpec()
    for name, graph, ml, mr in (
        ("vertical_slice", compile_physics_lab_report(vspec), vspec.page_spec.margin_left_mm, vspec.page_spec.margin_right_mm),
        ("full_lab", compile_full_physics_lab_report(fspec), fspec.page_spec.margin_left_mm, fspec.page_spec.margin_right_mm),
    ):
        page_w = float(graph.metadata["page_width_mm"])
        right_lim = page_w - mr
        assert float(graph.box_xyxy_mm[:, 3].max()) <= 297.0, f"{name} overflowed A4 height"

        hanzi_heights: list[float] = []
        punct_heights: list[float] = []
        for nid in range(graph.num_nodes):
            nt = int(graph.node_type[nid])
            if nt == int(NodeType.PAGE):
                continue
            x0, y0, x1, y1 = [float(v) for v in graph.box_xyxy_mm[nid]]
            # Strict horizontal margin enforcement (allows tiny 0.25mm table border stroke half-width)
            assert x0 >= ml - 0.3, (
                f"{name} node {nid} ({NodeType(nt).name} {graph.content_of(nid)!r}) left overflow: x0={x0:.2f} < {ml:.2f}"
            )
            assert x1 <= right_lim + 0.3, (
                f"{name} node {nid} ({NodeType(nt).name} {graph.content_of(nid)!r}) right overflow: x1={x1:.2f} > {right_lim:.2f}"
            )
            if nt == int(NodeType.GLYPH) and not graph.has_flag(nid, ConstraintFlag.TEMPLATE_LOCKED):
                ch = graph.content_of(nid)
                h = y1 - y0
                if len(ch) == 1 and 0x4E00 <= ord(ch) <= 0x9FFF:
                    hanzi_heights.append(h)
                elif ch in (".", "，", "。"):
                    punct_heights.append(h)

        med_h = float(np.median(hanzi_heights))
        assert 6.2 <= med_h <= 7.2, f"{name} median Hanzi height={med_h:.2f} mm outside [6.2, 7.2]"
        assert len(punct_heights) > 0
        assert max(punct_heights) < 0.45 * med_h

    # 3. Square root connected overbar spanning full radicand width
    g_sqrt = compile_math_standalone(r"v_t = \sqrt{v_0^2 + 2a\Delta x}", display=True)
    roots = g_sqrt.nodes_of_type(NodeType.ROOT).tolist()
    assert len(roots) == 1
    root_id = roots[0]
    radicals = [c for c in g_sqrt.children_of(root_id) if int(g_sqrt.node_type[c]) == int(NodeType.RADICAL)]
    overbars = [
        c
        for c in g_sqrt.children_of(root_id)
        if int(g_sqrt.node_type[c]) == int(NodeType.RULE)
        and g_sqrt.payload[c].get("role") == "radical_overbar"
    ]
    radicands = [
        c
        for c in g_sqrt.children_of(root_id)
        if int(g_sqrt.node_type[c]) == int(NodeType.FORMULA)
        and g_sqrt.payload[c].get("role") == "radicand"
    ]
    assert len(radicals) == 1 and len(overbars) == 1 and len(radicands) == 1
    rad_box = g_sqrt.box_xyxy_mm[radicals[0]]
    bar_box = g_sqrt.box_xyxy_mm[overbars[0]]
    rc_box = g_sqrt.box_xyxy_mm[radicands[0]]
    assert float(bar_box[0]) <= float(rad_box[2]) + 0.1
    assert float(bar_box[2]) >= float(rc_box[2]) - 0.1
    assert float(bar_box[3]) <= float(rc_box[1]) + 0.1
    conn_edges = g_sqrt.edges_of_type(EdgeType.CONNECTED_TO)
    assert any(
        int(conn_edges[0, k]) == radicals[0] and int(conn_edges[1, k]) == overbars[0]
        for k in range(conn_edges.shape[1])
    )
    rep_sqrt = validate(g_sqrt, make_sample_motor_ir(g_sqrt, seed=42))
    assert rep_sqrt.passed, rep_sqrt.to_json()
