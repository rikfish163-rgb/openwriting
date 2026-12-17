"""Top-level vertical-slice and general structured document compiler."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from openwriting.compiler.layout import (
    PageSpec,
    add_correction_annotation,
    layout_text_line,
)
from openwriting.compiler.math_compiler import compile_math
from openwriting.compiler.pdf_parser import attach_template_regions, parse_template
from openwriting.compiler.plot_compiler import PlotSpec, compile_plot
from openwriting.compiler.table_compiler import TableSpec, compile_table
from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)
from openwriting.contracts.validation import validate_document_graph


def default_vertical_slice_table() -> TableSpec:
    """2x3 numeric data table consistent with uniform acceleration x = 5 * t^2."""
    return TableSpec(
        title="实验数据记录表",
        headers=["时间 t (s)", "位移 x (m)", "平均速度 v (m/s)"],
        rows=[
            ["0.50", "1.25", "2.50"],
            ["1.00", "5.00", "5.00"],
        ],
        col_widths_mm=[50.0, 50.0, 56.0],
        header_height_mm=10.0,
        row_height_mm=11.0,
        header_template_locked=True,
        handwritten_rows=True,
        grid_template_locked=True,
        per_char_glyphs=True,
    )


def default_vertical_slice_plot(seed: int = 42) -> PlotSpec:
    """Scientific plot of x(t) = 5*t^2 with constrained GP curve projection."""
    return PlotSpec(
        title="x-t 关系曲线",
        data_points=[
            (0.0, 0.0),
            (0.25, 0.3125),
            (0.50, 1.25),
            (0.75, 2.8125),
            (1.00, 5.00),
        ],
        x_range=(0.0, 1.0),
        y_range=(0.0, 5.5),
        x_ticks=[0.0, 0.25, 0.50, 0.75, 1.00],
        y_ticks=[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        x_label="t (s)",
        y_label="x (m)",
        width_mm=132.0,
        height_mm=78.0,
        axes_template_locked=True,
        handwritten_markers=True,
        handwritten_curve=True,
        curve_samples=49,
        gp_lengthscale=0.22,
        gp_amplitude_mm=0.80,
        seed=seed,
    )


@dataclass
class PhysicsLabReportSpec:
    """Vertical-slice Chinese physics lab report specification."""

    title: str = "实验名称：匀加速直线运动"
    title_template_locked: bool = True
    inline_measurements: list[tuple[str, str]] = field(
        default_factory=lambda: [
            ("测量距离 ", r"\Delta x = 1.25\text{ m}"),
            ("测量时间 ", r"\Delta t = 0.50\text{ s}"),
        ]
    )
    display_formula: str = r"v = \frac{\Delta x}{\Delta t}"
    table: TableSpec = field(default_factory=default_vertical_slice_table)
    plot: PlotSpec = field(default_factory=default_vertical_slice_plot)
    page_spec: PageSpec = field(default_factory=PageSpec)
    include_correction: bool = False
    correction_replacement: str | None = None
    template_source: str | Path | np.ndarray | None = None
    seed: int = 42


def _emit_inline_prose_and_math(
    builder: DocumentGraphBuilder,
    region_id: int,
    prefix_text: str,
    math_expr: str,
    x0_mm: float,
    y0_mm: float,
    spec: PageSpec,
    *,
    max_x1_mm: float | None = None,
) -> tuple[float, list[int]]:
    """Lay out a single line combining Chinese prose prefix + inline math formula,
    strictly respecting `max_x1_mm` right-margin bounds (scaling/wrapping cleanly if needed).
    """
    right_limit = max_x1_mm if max_x1_mm is not None else (spec.width_mm - spec.margin_right_mm)
    avail_line_w = max(20.0, right_limit - x0_mm)

    if not prefix_text.strip():
        line_node = builder.add_node(
            NodeType.LINE,
            [x0_mm, y0_mm, x0_mm + 20.0, y0_mm + spec.line_height_mm],
            parent_id=region_id,
            content=math_expr,
            constraints=ConstraintFlag.HANDWRITTEN | ConstraintFlag.ALIGN_BASELINE,
        )
        math_res = compile_math(
            builder,
            line_node,
            math_expr,
            x0_mm=x0_mm,
            y0_mm=y0_mm + 0.8,
            font_size_mm=spec.glyph_height_mm,
            display=False,
            handwritten=True,
            max_width_mm=avail_line_w,
        )
        builder.set_box(line_node, list(math_res.box_xyxy_mm))
        return math_res.box_xyxy_mm[3] + 2.5, []

    lines = layout_text_line(
        builder,
        region_id,
        prefix_text,
        x0_mm=x0_mm,
        y0_mm=y0_mm,
        max_width_mm=avail_line_w,
        spec=spec,
        handwritten=True,
        template_locked=False,
        role="inline_measurement_prose",
    )
    last_line = lines[-1]
    math_x0 = last_line.box_xyxy_mm[2] + 1.2
    rem_w = max(16.0, right_limit - math_x0)
    math_res = compile_math(
        builder,
        last_line.line_node_id,
        math_expr,
        x0_mm=math_x0,
        y0_mm=last_line.box_xyxy_mm[1] + 0.8,
        font_size_mm=spec.glyph_height_mm,
        display=False,
        handwritten=True,
        max_width_mm=rem_w,
    )
    if last_line.glyph_node_ids:
        builder.add_edge(last_line.glyph_node_ids[-1], math_res.formula_node_id, EdgeType.NEXT)

    # Expand LINE box to include the inline math formula cleanly
    lx0, ly0, _, ly1 = last_line.box_xyxy_mm
    _, my0, mx1, my1 = math_res.box_xyxy_mm
    builder.set_box(last_line.line_node_id, [lx0, min(ly0, my0), min(right_limit, mx1), max(ly1, my1)])
    next_y = max(ly1, my1) + 2.2
    return next_y, last_line.glyph_node_ids


def compile_physics_lab_report(
    spec: PhysicsLabReportSpec | None = None,
) -> DocumentGraph:
    """Compile the vertical-slice Chinese physics lab report into a verified DocumentGraph."""
    spec = spec or PhysicsLabReportSpec()
    page_spec = spec.page_spec

    # Keep plot seed synchronized with report seed if default plot is used
    plot_spec = spec.plot
    if plot_spec.seed != spec.seed:
        plot_spec = PlotSpec(
            data_points=list(plot_spec.data_points),
            x_range=plot_spec.x_range,
            y_range=plot_spec.y_range,
            x_ticks=list(plot_spec.x_ticks),
            y_ticks=list(plot_spec.y_ticks),
            x_label=plot_spec.x_label,
            y_label=plot_spec.y_label,
            title=plot_spec.title,
            width_mm=plot_spec.width_mm,
            height_mm=plot_spec.height_mm,
            axes_template_locked=plot_spec.axes_template_locked,
            handwritten_markers=plot_spec.handwritten_markers,
            handwritten_curve=plot_spec.handwritten_curve,
            curve_samples=plot_spec.curve_samples,
            gp_lengthscale=plot_spec.gp_lengthscale,
            gp_amplitude_mm=plot_spec.gp_amplitude_mm,
            seed=spec.seed,
        )

    page_w = page_spec.width_mm
    page_h = page_spec.height_mm
    template_doc = None
    if spec.template_source is not None:
        template_doc = parse_template(spec.template_source, page_width_mm=page_spec.width_mm)
        if template_doc.pages:
            page_w = template_doc.pages[0].width_mm
            page_h = template_doc.pages[0].height_mm

    builder = DocumentGraphBuilder(
        metadata={
            "title": spec.title,
            "page_width_mm": page_w,
            "page_height_mm": page_h,
            "source_provenance": "report_compiler_v1",
            "seed": spec.seed,
        }
    )

    page_id = builder.add_node(
        NodeType.PAGE,
        [0.0, 0.0, page_w, page_h],
        parent_id=-1,
        content="page_0",
        payload={"width_mm": page_w, "height_mm": page_h},
    )

    if template_doc is not None and template_doc.pages:
        attach_template_regions(builder, page_id, template_doc.pages[0])

    margin_l = min(page_spec.margin_left_mm, 0.12 * page_w)
    margin_r = min(page_spec.margin_right_mm, 0.12 * page_w)
    x0 = margin_l
    cursor_y = min(page_spec.margin_top_mm, 0.10 * page_h)
    content_w = max(20.0, page_w - margin_l - margin_r)

    # 1. Title Region: "实验名称：匀加速直线运动"
    title_region_flags = (
        ConstraintFlag.TEMPLATE_LOCKED
        if spec.title_template_locked
        else ConstraintFlag.HANDWRITTEN
    )
    title_region = builder.add_node(
        NodeType.REGION,
        [x0, cursor_y, x0 + content_w, cursor_y + 13.0],
        parent_id=page_id,
        content=spec.title,
        constraints=title_region_flags,
        payload={"role": "title", "expected_content": spec.title},
    )
    title_lines = layout_text_line(
        builder,
        title_region,
        spec.title,
        x0_mm=x0,
        y0_mm=cursor_y,
        max_width_mm=content_w,
        spec=page_spec,
        font_scale=1.15,
        handwritten=not spec.title_template_locked,
        template_locked=spec.title_template_locked,
        preserve_numeric=False,
        role="title",
    )
    cursor_y = title_lines[-1].box_xyxy_mm[3] + page_spec.paragraph_gap_mm
    builder.set_box(title_region, [x0, page_spec.margin_top_mm, x0 + content_w, title_lines[-1].box_xyxy_mm[3]])

    # 2. Inline measurements prose + math:
    #    "测量距离 Δx = 1.25 m", "测量时间 Δt = 0.50 s"
    meas_start_y = cursor_y
    meas_region = builder.add_node(
        NodeType.REGION,
        [x0, meas_start_y, x0 + content_w, meas_start_y + 26.0],
        parent_id=page_id,
        content="measurements",
        payload={"role": "measurements"},
    )
    first_prose_glyph: int | None = None
    for prefix_text, math_expr in spec.inline_measurements:
        cursor_y, glyph_ids = _emit_inline_prose_and_math(
            builder, meas_region, prefix_text, math_expr, x0, cursor_y, page_spec
        )
        if first_prose_glyph is None and glyph_ids:
            first_prose_glyph = glyph_ids[0]
    builder.set_box(meas_region, [x0, meas_start_y, x0 + content_w, cursor_y])

    if spec.include_correction and first_prose_glyph is not None:
        add_correction_annotation(
            builder,
            first_prose_glyph,
            correction_type="cross_out",
            reason="vertical_slice_correction_demo",
            replacement_text=spec.correction_replacement,
            spec=page_spec,
        )

    cursor_y += page_spec.paragraph_gap_mm

    # 3. Display formula: v = \frac{\Delta x}{\Delta t}
    formula_region = builder.add_node(
        NodeType.REGION,
        [x0, cursor_y, x0 + content_w, cursor_y + 26.0],
        parent_id=page_id,
        content="display_formula",
        payload={"role": "display_formula"},
    )
    formula_res = compile_math(
        builder,
        formula_region,
        spec.display_formula,
        x0_mm=x0,
        y0_mm=cursor_y,
        font_size_mm=7.0,
        display=True,
        handwritten=True,
        center_width_mm=content_w,
    )
    builder.set_box(
        formula_region,
        [x0, cursor_y, x0 + content_w, formula_res.box_xyxy_mm[3]],
    )
    cursor_y = formula_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm + 2.0

    # 4. 2x3 numeric data table
    table_res = compile_table(
        builder,
        page_id,
        spec.table,
        x0_mm=x0 + 6.0,
        y0_mm=cursor_y,
        max_width_mm=content_w - 12.0,
        page_spec=page_spec,
    )
    cursor_y = table_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm + 4.0

    # 5. Constrained scientific plot (axes, ticks, markers, GP-projected curve <= 1e-12 error)
    plot_x0 = x0 + max(0.0, 0.5 * (content_w - plot_spec.width_mm))
    plot_res = compile_plot(
        builder,
        page_id,
        plot_spec,
        x0_mm=plot_x0,
        y0_mm=cursor_y,
    )
    builder.update_payload(
        page_id,
        {
            "compiled_plot_max_anchor_error_mm": plot_res.max_anchor_error_mm,
            "compiled_plot_max_anchor_error_ticks": plot_res.max_anchor_error_ticks,
        },
    )

    graph = builder.build()
    report = validate_document_graph(graph)
    if not report.passed:
        raise RuntimeError(f"Compiled physics lab report failed validation: {report.to_json()}")
    return graph


def compile_document(
    blocks: Sequence[Mapping[str, Any]],
    *,
    page_spec: PageSpec | None = None,
    template_source: str | Path | np.ndarray | None = None,
    seed: int = 42,
) -> DocumentGraph:
    """Compile a generic list of structured document blocks into a verified DocumentGraph.

    Supported block types:
      - {"type": "prose", "text": ..., "template_locked": False}
      - {"type": "inline_math", "prefix": ..., "latex": ...}
      - {"type": "math", "latex": ..., "display": True}
      - {"type": "table", "spec": TableSpec | dict}
      - {"type": "plot", "spec": PlotSpec | dict}
      - {"type": "correction", "target_node_id": int, "correction_type": "cross_out", "replacement_text": None}
    """
    page_spec = page_spec or PageSpec()
    page_w, page_h = page_spec.width_mm, page_spec.height_mm
    template_doc = None
    if template_source is not None:
        template_doc = parse_template(template_source, page_width_mm=page_spec.width_mm)
        if template_doc.pages:
            page_w = template_doc.pages[0].width_mm
            page_h = template_doc.pages[0].height_mm

    builder = DocumentGraphBuilder(
        metadata={
            "page_width_mm": page_w,
            "page_height_mm": page_h,
            "source_provenance": "document_compiler_v1",
            "seed": seed,
        }
    )
    page_id = builder.add_node(NodeType.PAGE, [0.0, 0.0, page_w, page_h], parent_id=-1, content="page_0")
    if template_doc is not None and template_doc.pages:
        attach_template_regions(builder, page_id, template_doc.pages[0])

    margin_l = min(page_spec.margin_left_mm, 0.12 * page_w)
    margin_r = min(page_spec.margin_right_mm, 0.12 * page_w)
    x0 = margin_l
    cursor_y = min(page_spec.margin_top_mm, 0.10 * page_h)
    content_w = max(20.0, page_w - margin_l - margin_r)

    for blk_idx, blk in enumerate(blocks):
        btype = str(blk["type"])
        if btype == "prose":
            locked = bool(blk.get("template_locked", False))
            region_id = builder.add_node(
                NodeType.REGION,
                [x0, cursor_y, x0 + content_w, cursor_y + page_spec.line_height_mm],
                parent_id=page_id,
                content=f"prose_{blk_idx}",
                constraints=ConstraintFlag.TEMPLATE_LOCKED if locked else ConstraintFlag.NONE,
            )
            lines = layout_text_line(
                builder,
                region_id,
                str(blk["text"]),
                x0_mm=x0,
                y0_mm=cursor_y,
                max_width_mm=content_w,
                spec=page_spec,
                handwritten=not locked,
                template_locked=locked,
            )
            end_y = lines[-1].box_xyxy_mm[3] if lines else cursor_y + page_spec.line_height_mm
            builder.set_box(region_id, [x0, cursor_y, x0 + content_w, end_y])
            cursor_y = end_y + page_spec.paragraph_gap_mm

        elif btype == "inline_math":
            region_id = builder.add_node(
                NodeType.REGION,
                [x0, cursor_y, x0 + content_w, cursor_y + page_spec.line_height_mm],
                parent_id=page_id,
                content=f"inline_math_{blk_idx}",
            )
            next_y, _ = _emit_inline_prose_and_math(
                builder, region_id, str(blk.get("prefix", "")), str(blk["latex"]), x0, cursor_y, page_spec
            )
            builder.set_box(region_id, [x0, cursor_y, x0 + content_w, next_y])
            cursor_y = next_y + page_spec.paragraph_gap_mm

        elif btype == "math":
            res = compile_math(
                builder,
                page_id,
                str(blk["latex"]),
                x0_mm=x0,
                y0_mm=cursor_y,
                font_size_mm=float(blk.get("font_size_mm", 7.0)),
                display=bool(blk.get("display", True)),
                center_width_mm=content_w if blk.get("display", True) else None,
            )
            cursor_y = res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm

        elif btype == "table":
            raw_spec = blk["spec"]
            tspec = raw_spec if isinstance(raw_spec, TableSpec) else TableSpec(**raw_spec)
            res = compile_table(builder, page_id, tspec, x0_mm=x0, y0_mm=cursor_y, max_width_mm=content_w, page_spec=page_spec)
            cursor_y = res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm

        elif btype == "plot":
            raw_spec = blk["spec"]
            pspec = raw_spec if isinstance(raw_spec, PlotSpec) else PlotSpec(**raw_spec)
            res = compile_plot(builder, page_id, pspec, x0_mm=x0, y0_mm=cursor_y)
            cursor_y = res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm

        elif btype == "correction":
            add_correction_annotation(
                builder,
                int(blk["target_node_id"]),
                correction_type=str(blk.get("correction_type", "cross_out")),
                reason=str(blk.get("reason", "explicit_block")),
                replacement_text=blk.get("replacement_text"),
                spec=page_spec,
            )
        else:
            raise ValueError(f"Unsupported document block type: {btype!r}")

    graph = builder.build()
    report = validate_document_graph(graph)
    if not report.passed:
        raise RuntimeError(f"Compiled document failed validation: {report.to_json()}")
    return graph


def default_full_lab_table() -> TableSpec:
    """5-row university physics measurement table (x = 2*t^2, a = 4.0 m/s^2)."""
    return TableSpec(
        title="表1 气垫导轨匀加速直线运动测量数据",
        headers=["序号", "时间 t (s)", "位移 x (m)", "瞬时速度 v (m/s)", "误差 δx (m)"],
        rows=[
            ["1", "0.20", "0.08", "0.80", "0.01"],
            ["2", "0.40", "0.32", "1.60", "0.02"],
            ["3", "0.60", "0.72", "2.40", "0.02"],
            ["4", "0.80", "1.28", "3.20", "0.03"],
            ["5", "1.00", "2.00", "4.00", "0.03"],
        ],
        col_widths_mm=[20.0, 38.0, 38.0, 44.0, 36.0],
        header_height_mm=7.2,
        row_height_mm=7.6,
        header_template_locked=True,
        handwritten_rows=True,
        grid_template_locked=True,
        per_char_glyphs=True,
    )


def default_full_lab_plot(seed: int = 42) -> PlotSpec:
    """Scientific x-t plot with error bars, data markers, and constrained GP curve."""
    return PlotSpec(
        title="图1 位移-时间关系曲线 (x-t)",
        data_points=[
            (0.00, 0.00),
            (0.20, 0.08),
            (0.40, 0.32),
            (0.60, 0.72),
            (0.80, 1.28),
            (1.00, 2.00),
        ],
        y_errors=[0.00, 0.04, 0.06, 0.06, 0.08, 0.08],
        x_range=(0.0, 1.05),
        y_range=(0.0, 2.25),
        x_ticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        y_ticks=[0.0, 0.5, 1.0, 1.5, 2.0],
        x_label="t (s)",
        y_label="x (m)",
        width_mm=140.0,
        height_mm=56.0,
        axes_template_locked=True,
        handwritten_markers=True,
        handwritten_curve=True,
        handwritten_error_bars=True,
        curve_samples=55,
        gp_lengthscale=0.20,
        gp_amplitude_mm=0.72,
        seed=seed,
    )


@dataclass
class FullPhysicsLabReportSpec:
    """Full-page Chinese university physics lab report specification (200+ Chinese chars
    at legible 6.2–7.2 mm everyday student handwriting height on A4 lined paper).
    """

    title: str = "大学物理实验报告：匀加速直线运动测量"
    title_template_locked: bool = True
    purpose_text: str = (
        "掌握气垫导轨与光电门测量物体运动规律的实验方法，验证了匀加速直线运动的速度与位移关系，学习实验数据的误差分析。"
    )
    principle_text: str = (
        "当滑块在倾斜气垫导轨上由静止释放时，空气膜减小了滑块与导轨间的摩擦阻力，实验测得的加速度恒定，满足如下公式："
    )
    principle_params_prefix: str = "实测环境参数："
    principle_params_math: str = r"\mu = 0.002,\; R = 10.0\,\Omega,\; \pi \approx 3.1416,\; \Delta t = 0.20\text{ s}"
    display_formula: str = r"a = \frac{2\Delta x}{\Delta t^2},\quad v_t = \sqrt{v_0^2 + 2a\Delta x}"
    procedure_text: str = (
        "调节气垫导轨水平后垫高一端形成倾角，开启气源多次释放滑块，记录了五个位置的遮光时间与位移测量值，重复测量取平均。"
    )
    analysis_text: str = (
        "实验测得的位移与时间平方呈良好线性关系，计算得到了加速度均值与理论值吻合。误差主要源于光电门延迟与导轨倾角偏差。"
    )
    table: TableSpec = field(default_factory=default_full_lab_table)
    plot: PlotSpec = field(default_factory=default_full_lab_plot)
    page_spec: PageSpec = field(
        default_factory=lambda: PageSpec(
            width_mm=210.0,
            height_mm=297.0,
            margin_left_mm=14.0,
            margin_right_mm=14.0,
            margin_top_mm=11.0,
            margin_bottom_mm=10.0,
            line_height_mm=8.4,
            paragraph_gap_mm=2.0,
            cjk_advance_mm=6.2,
            ascii_advance_mm=3.4,
            space_advance_mm=2.0,
            glyph_height_mm=6.5,
        )
    )
    draw_underlines: bool = True
    include_correction: bool = False
    correction_count: int = 1
    correction_replacement: str | None = None
    template_source: str | Path | np.ndarray | None = None
    seed: int = 42


def _emit_ruled_section(
    builder: DocumentGraphBuilder,
    page_id: int,
    heading: str,
    body_text: str,
    x0: float,
    y0: float,
    content_w: float,
    page_spec: PageSpec,
    *,
    draw_underlines: bool = True,
    role: str = "lab_section",
) -> tuple[float, list[int]]:
    """Emit a printed section heading + handwritten multi-line prose with ruled underlines."""
    h_region = builder.add_node(
        NodeType.REGION,
        [x0, y0, x0 + content_w, y0 + 5.6],
        parent_id=page_id,
        content=heading,
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"role": "section_heading", "expected_content": heading},
    )
    h_lines = layout_text_line(
        builder,
        h_region,
        heading,
        x0_mm=x0,
        y0_mm=y0,
        max_width_mm=content_w,
        spec=page_spec,
        font_scale=0.64,
        handwritten=False,
        template_locked=True,
        preserve_numeric=False,
        role="section_heading",
    )
    body_y0 = h_lines[-1].box_xyxy_mm[3] + 0.6
    builder.set_box(h_region, [x0, y0, x0 + content_w, h_lines[-1].box_xyxy_mm[3]])

    b_region = builder.add_node(
        NodeType.REGION,
        [x0, body_y0, x0 + content_w, body_y0 + 12.0],
        parent_id=page_id,
        content=role,
        payload={"role": role},
    )
    lines = layout_text_line(
        builder,
        b_region,
        body_text,
        x0_mm=x0 + 1.5,
        y0_mm=body_y0,
        max_width_mm=content_w - 3.0,
        spec=page_spec,
        font_scale=1.0,
        handwritten=True,
        template_locked=False,
        preserve_numeric=True,
        role=role,
    )
    all_glyphs: list[int] = []
    for l_idx, lr in enumerate(lines):
        all_glyphs.extend(lr.glyph_node_ids)
        if draw_underlines:
            uy = lr.baseline_y_mm + 0.9
            builder.add_node(
                NodeType.RULE,
                [x0, uy - 0.15, x0 + content_w, uy + 0.15],
                parent_id=b_region,
                content=f"{role}_underline_{l_idx}",
                constraints=ConstraintFlag.TEMPLATE_LOCKED,
                payload={"role": "answer_underline", "orientation": "horizontal"},
            )
    end_y = lines[-1].box_xyxy_mm[3] if lines else body_y0 + page_spec.line_height_mm
    builder.set_box(b_region, [x0, body_y0, x0 + content_w, end_y])
    return end_y + page_spec.paragraph_gap_mm, all_glyphs


def compile_full_physics_lab_report(
    spec: FullPhysicsLabReportSpec | None = None,
) -> DocumentGraph:
    """Compile a full-page university physics lab report (200+ Chinese chars,
    inline/display math with fractions/roots/scripts/Greek letters, 5-row numeric
    table, and constrained GP plot with error bars) into a verified DocumentGraph.
    """
    spec = spec or FullPhysicsLabReportSpec()
    page_spec = spec.page_spec

    plot_spec = spec.plot
    if plot_spec.seed != spec.seed:
        plot_spec = PlotSpec(
            data_points=list(plot_spec.data_points),
            x_range=plot_spec.x_range,
            y_range=plot_spec.y_range,
            x_ticks=list(plot_spec.x_ticks),
            y_ticks=list(plot_spec.y_ticks),
            y_errors=list(plot_spec.y_errors) if plot_spec.y_errors is not None else None,
            x_errors=list(plot_spec.x_errors) if plot_spec.x_errors is not None else None,
            x_label=plot_spec.x_label,
            y_label=plot_spec.y_label,
            title=plot_spec.title,
            width_mm=plot_spec.width_mm,
            height_mm=plot_spec.height_mm,
            axes_template_locked=plot_spec.axes_template_locked,
            handwritten_markers=plot_spec.handwritten_markers,
            handwritten_curve=plot_spec.handwritten_curve,
            handwritten_error_bars=plot_spec.handwritten_error_bars,
            curve_samples=plot_spec.curve_samples,
            gp_lengthscale=plot_spec.gp_lengthscale,
            gp_amplitude_mm=plot_spec.gp_amplitude_mm,
            seed=spec.seed,
        )

    page_w, page_h = page_spec.width_mm, page_spec.height_mm
    template_doc = None
    if spec.template_source is not None:
        template_doc = parse_template(spec.template_source, page_width_mm=page_spec.width_mm)
        if template_doc.pages:
            page_w = template_doc.pages[0].width_mm
            page_h = template_doc.pages[0].height_mm

    builder = DocumentGraphBuilder(
        metadata={
            "title": spec.title,
            "page_width_mm": page_w,
            "page_height_mm": page_h,
            "source_provenance": "full_physics_lab_report_v2",
            "seed": spec.seed,
        }
    )
    page_id = builder.add_node(
        NodeType.PAGE,
        [0.0, 0.0, page_w, page_h],
        parent_id=-1,
        content="page_0",
        payload={"width_mm": page_w, "height_mm": page_h, "report_kind": "full_physics_lab"},
    )
    if template_doc is not None and template_doc.pages:
        attach_template_regions(builder, page_id, template_doc.pages[0])

    margin_l = min(page_spec.margin_left_mm, 0.12 * page_w)
    margin_r = min(page_spec.margin_right_mm, 0.12 * page_w)
    x0 = margin_l
    cursor_y = min(page_spec.margin_top_mm, 0.10 * page_h)
    content_w = max(20.0, page_w - margin_l - margin_r)

    # 1. Title header
    title_flags = (
        ConstraintFlag.TEMPLATE_LOCKED
        if spec.title_template_locked
        else ConstraintFlag.HANDWRITTEN
    )
    title_region = builder.add_node(
        NodeType.REGION,
        [x0, cursor_y, x0 + content_w, cursor_y + 9.0],
        parent_id=page_id,
        content=spec.title,
        constraints=title_flags,
        payload={"role": "title", "expected_content": spec.title},
    )
    title_lines = layout_text_line(
        builder,
        title_region,
        spec.title,
        x0_mm=x0,
        y0_mm=cursor_y,
        max_width_mm=content_w,
        spec=page_spec,
        font_scale=0.88,
        handwritten=not spec.title_template_locked,
        template_locked=spec.title_template_locked,
        preserve_numeric=False,
        role="title",
    )
    title_end = title_lines[-1].box_xyxy_mm[3]
    builder.set_box(title_region, [x0, cursor_y, x0 + content_w, title_end])
    cursor_y = title_end + 1.8

    all_prose_glyphs: list[int] = []

    # 2. Section I: 实验目的
    cursor_y, g1 = _emit_ruled_section(
        builder,
        page_id,
        "一、实验目的",
        spec.purpose_text,
        x0,
        cursor_y,
        content_w,
        page_spec,
        draw_underlines=spec.draw_underlines,
        role="purpose",
    )
    all_prose_glyphs.extend(g1)

    # 3. Section II: 实验原理 + inline Greek parameters + display equation
    cursor_y, g2 = _emit_ruled_section(
        builder,
        page_id,
        "二、实验原理",
        spec.principle_text,
        x0,
        cursor_y,
        content_w,
        page_spec,
        draw_underlines=spec.draw_underlines,
        role="principle",
    )
    all_prose_glyphs.extend(g2)

    # Inline math with Greek letters Δ, π, μ, Ω (strictly clamped within [x0, x0 + content_w])
    params_region = builder.add_node(
        NodeType.REGION,
        [x0, cursor_y, x0 + content_w, cursor_y + 8.0],
        parent_id=page_id,
        content="principle_params",
        payload={"role": "inline_params"},
    )
    next_y, g_params = _emit_inline_prose_and_math(
        builder,
        params_region,
        spec.principle_params_prefix,
        spec.principle_params_math,
        x0 + 1.5,
        cursor_y,
        page_spec,
        max_x1_mm=x0 + content_w - 1.5,
    )
    all_prose_glyphs.extend(g_params)
    builder.set_box(params_region, [x0, cursor_y, x0 + content_w, next_y])
    cursor_y = next_y + 1.0

    # Display formula: fraction + root + sub/superscripts
    formula_region = builder.add_node(
        NodeType.REGION,
        [x0, cursor_y, x0 + content_w, cursor_y + 18.0],
        parent_id=page_id,
        content="display_formula",
        payload={"role": "display_formula"},
    )
    f_res = compile_math(
        builder,
        formula_region,
        spec.display_formula,
        x0_mm=x0,
        y0_mm=cursor_y,
        font_size_mm=6.2,
        display=True,
        handwritten=True,
        center_width_mm=content_w,
        max_width_mm=content_w - 2.0,
    )
    builder.set_box(formula_region, [x0, cursor_y, x0 + content_w, f_res.box_xyxy_mm[3]])
    cursor_y = f_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm

    # 4. Section III: 实验步骤
    cursor_y, g3 = _emit_ruled_section(
        builder,
        page_id,
        "三、实验步骤",
        spec.procedure_text,
        x0,
        cursor_y,
        content_w,
        page_spec,
        draw_underlines=spec.draw_underlines,
        role="procedure",
    )
    all_prose_glyphs.extend(g3)

    # 5. Section IV: 5-row numeric measurement table
    t_heading = builder.add_node(
        NodeType.REGION,
        [x0, cursor_y, x0 + content_w, cursor_y + 5.5],
        parent_id=page_id,
        content="四、实验数据记录表",
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"role": "section_heading", "expected_content": "四、实验数据记录表"},
    )
    th_lines = layout_text_line(
        builder,
        t_heading,
        "四、实验数据记录表",
        x0_mm=x0,
        y0_mm=cursor_y,
        max_width_mm=content_w,
        spec=page_spec,
        font_scale=0.64,
        handwritten=False,
        template_locked=True,
        preserve_numeric=False,
        role="section_heading",
    )
    cursor_y = th_lines[-1].box_xyxy_mm[3] + 0.8
    builder.set_box(t_heading, [x0, th_lines[0].box_xyxy_mm[1], x0 + content_w, th_lines[-1].box_xyxy_mm[3]])

    t_res = compile_table(
        builder,
        page_id,
        spec.table,
        x0_mm=x0 + 3.0,
        y0_mm=cursor_y,
        max_width_mm=content_w - 6.0,
        page_spec=page_spec,
    )
    cursor_y = t_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm + 1.0

    # 6. Section V: Constrained scientific plot with error bars
    plot_x0 = x0 + max(0.0, 0.5 * (content_w - plot_spec.width_mm))
    p_res = compile_plot(
        builder,
        page_id,
        plot_spec,
        x0_mm=plot_x0,
        y0_mm=cursor_y,
    )
    cursor_y = p_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm + 1.0

    # 7. Section VI: 数据分析与误差分析
    cursor_y, g4 = _emit_ruled_section(
        builder,
        page_id,
        "五、数据分析与误差分析",
        spec.analysis_text,
        x0,
        cursor_y,
        content_w,
        page_spec,
        draw_underlines=spec.draw_underlines,
        role="error_analysis",
    )
    all_prose_glyphs.extend(g4)

    # Optional explicit correction annotations (deterministic placement)
    if spec.include_correction and all_prose_glyphs:
        n_corr = max(1, min(int(spec.correction_count), len(all_prose_glyphs)))
        rng = np.random.default_rng(spec.seed)
        chosen_indices = rng.choice(len(all_prose_glyphs), size=n_corr, replace=False)
        for idx in sorted(int(i) for i in chosen_indices.tolist()):
            add_correction_annotation(
                builder,
                all_prose_glyphs[idx],
                correction_type="cross_out",
                reason="full_lab_report_revision",
                replacement_text=spec.correction_replacement,
                spec=page_spec,
            )

    builder.update_payload(
        page_id,
        {
            "compiled_plot_max_anchor_error_mm": p_res.max_anchor_error_mm,
            "compiled_plot_max_anchor_error_ticks": p_res.max_anchor_error_ticks,
            "handwritten_prose_glyph_count": len(all_prose_glyphs),
            "content_bottom_y_mm": cursor_y,
        },
    )

    graph = builder.build()
    report = validate_document_graph(graph)
    if not report.passed:
        raise RuntimeError(f"Compiled full physics lab report failed validation: {report.to_json()}")
    return graph


def compile_onto_template(
    template_source: str | Path | np.ndarray,
    *,
    prose_paragraphs: Sequence[str] = (),
    formulas: Sequence[str] = (),
    table: TableSpec | None = None,
    plot: PlotSpec | None = None,
    page_spec: PageSpec | None = None,
    include_correction: bool = False,
    seed: int = 42,
) -> DocumentGraph:
    """Compile user text/math/table/plot onto ANY uploaded PDF or PNG blank template
    using automatic detected fillable lines, table areas, and writable regions.
    """
    page_spec = page_spec or PageSpec()
    template_doc = parse_template(template_source, page_width_mm=page_spec.width_mm)
    page_info = template_doc.pages[0]
    page_w, page_h = page_info.width_mm, page_info.height_mm

    builder = DocumentGraphBuilder(
        metadata={
            "title": "Custom Template Document",
            "page_width_mm": page_w,
            "page_height_mm": page_h,
            "source_provenance": f"template_overlay:{template_doc.parser_backend}",
            "seed": seed,
        }
    )
    page_id = builder.add_node(
        NodeType.PAGE,
        [0.0, 0.0, page_w, page_h],
        parent_id=-1,
        content="page_0",
        payload={
            "width_mm": page_w,
            "height_mm": page_h,
            "parser_backend": template_doc.parser_backend,
            "detected_regions": len(page_info.regions),
        },
    )
    attach_template_regions(builder, page_id, page_info)

    fillable_lines = sorted(
        [r for r in page_info.regions if r.kind == "fillable_line"],
        key=lambda r: r.box_xyxy_mm[1],
    )
    table_areas = sorted(
        [r for r in page_info.regions if r.kind == "table_area"],
        key=lambda r: r.box_xyxy_mm[1],
    )
    plot_areas = sorted(
        [r for r in page_info.regions if r.kind == "plot_area"],
        key=lambda r: r.box_xyxy_mm[1],
    )
    writable_areas = sorted(
        [r for r in page_info.regions if r.kind == "writable_area"],
        key=lambda r: r.box_xyxy_mm[1],
    )

    margin_l = min(page_spec.margin_left_mm, 0.12 * page_w)
    margin_r = min(page_spec.margin_right_mm, 0.12 * page_w)
    default_x0 = margin_l
    default_w = max(20.0, page_w - margin_l - margin_r)

    if writable_areas:
        cursor_y = max(min(page_spec.margin_top_mm, 0.10 * page_h), writable_areas[0].box_xyxy_mm[1] + 2.0)
    else:
        cursor_y = min(page_spec.margin_top_mm, 0.10 * page_h) + 18.0

    placed_glyphs: list[int] = []
    used_fillable_idx = 0
    margin_b = min(page_spec.margin_bottom_mm, 0.08 * page_h)
    max_y_mm = max(cursor_y + page_spec.line_height_mm, page_h - margin_b)

    input_char_count = sum(
        sum(1 for ch in p.strip() if not ch.isspace()) for p in prose_paragraphs if p.strip()
    )
    overflow_prose: list[str] = []
    overflow_formulas: list[str] = []

    # Place prose onto detected fillable lines first, then writable areas, strictly <= max_y_mm
    for p_idx, para in enumerate(prose_paragraphs):
        clean_para = para.strip()
        if not clean_para:
            continue
        if used_fillable_idx < len(fillable_lines):
            fl = fillable_lines[used_fillable_idx]
            used_fillable_idx += 1
            fx0, fy0, fx1, fy1 = fl.box_xyxy_mm
            slot_max_y = min(max_y_mm, max(fy1, fy0 + page_spec.line_height_mm * 0.88))
            if fy0 + page_spec.line_height_mm * 0.88 > max_y_mm + 1e-6:
                overflow_prose.append(clean_para)
                continue
            r_id = builder.add_node(
                NodeType.REGION,
                [fx0, fy0, fx1, min(fy1, slot_max_y)],
                parent_id=page_id,
                content=f"template_fill_{p_idx}",
                payload={"role": "template_fillable_prose", "source_region": fl.region_id},
            )
            para_ov: list[str] = []
            lines = layout_text_line(
                builder,
                r_id,
                clean_para,
                x0_mm=fx0 + 1.0,
                y0_mm=fy0,
                max_width_mm=max(16.0, fx1 - fx0 - 2.0),
                spec=page_spec,
                font_scale=0.88,
                handwritten=True,
                template_locked=False,
                role="template_fillable_prose",
                max_y_mm=slot_max_y,
                overflow_out=para_ov,
            )
            overflow_prose.extend(para_ov)
            for lr in lines:
                placed_glyphs.extend(lr.glyph_node_ids)
            end_y = lines[-1].box_xyxy_mm[3] if lines else min(fy1, slot_max_y)
            builder.set_box(r_id, [fx0, fy0, fx1, end_y])
            cursor_y = max(cursor_y, end_y + 2.5)
        else:
            if cursor_y + page_spec.line_height_mm > max_y_mm + 1e-6:
                overflow_prose.append(clean_para)
                continue
            r_id = builder.add_node(
                NodeType.REGION,
                [default_x0, cursor_y, default_x0 + default_w, min(max_y_mm, cursor_y + page_spec.line_height_mm)],
                parent_id=page_id,
                content=f"template_prose_{p_idx}",
            )
            para_ov = []
            lines = layout_text_line(
                builder,
                r_id,
                clean_para,
                x0_mm=default_x0,
                y0_mm=cursor_y,
                max_width_mm=default_w,
                spec=page_spec,
                handwritten=True,
                template_locked=False,
                role="template_prose",
                max_y_mm=max_y_mm,
                overflow_out=para_ov,
            )
            overflow_prose.extend(para_ov)
            for lr in lines:
                placed_glyphs.extend(lr.glyph_node_ids)
            end_y = lines[-1].box_xyxy_mm[3] if lines else cursor_y + page_spec.line_height_mm
            builder.set_box(r_id, [default_x0, cursor_y, default_x0 + default_w, end_y])
            cursor_y = end_y + page_spec.paragraph_gap_mm

    # Place math formulas (respecting page bottom boundary max_y_mm; never overflow silently)
    min_formula_h = 12.0
    for f_expr in formulas:
        clean_f = f_expr.strip()
        if not clean_f:
            continue
        if cursor_y + min_formula_h > max_y_mm + 1e-6:
            overflow_formulas.append(clean_f)
            continue
        f_res = compile_math(
            builder,
            page_id,
            clean_f,
            x0_mm=default_x0,
            y0_mm=cursor_y,
            font_size_mm=6.2,
            display=True,
            handwritten=True,
            center_width_mm=default_w,
        )
        cursor_y = f_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm

    placed_char_count = len(placed_glyphs)
    overflow_char_count = sum(
        sum(1 for ch in seg if not ch.isspace()) for seg in overflow_prose
    )
    overflow_summary = {
        "input_char_count": int(input_char_count),
        "placed_char_count": int(placed_char_count),
        "overflow_char_count": int(overflow_char_count),
        "overflow_prose": list(overflow_prose),
        "overflow_formulas": list(overflow_formulas),
        "has_overflow": bool(overflow_char_count > 0 or overflow_formulas),
        "max_y_mm": float(max_y_mm),
    }
    builder.update_payload(page_id, {"layout_overflow": overflow_summary})

    # Place table into detected table_area if available, else flow position
    if table is not None:
        if table_areas:
            ta = table_areas[0]
            tx0, ty0, tx1, ty1 = ta.box_xyxy_mm
            t_w = max(24.0, tx1 - tx0)
            t_spec = TableSpec(
                headers=list(table.headers),
                rows=[list(r) for r in table.rows],
                col_widths_mm=table.col_widths_mm,
                header_height_mm=table.header_height_mm,
                row_height_mm=table.row_height_mm,
                header_template_locked=table.header_template_locked,
                handwritten_rows=table.handwritten_rows,
                grid_template_locked=True,
                per_char_glyphs=table.per_char_glyphs,
                title=table.title,
            )
            t_res = compile_table(
                builder, page_id, t_spec, x0_mm=tx0, y0_mm=ty0, max_width_mm=t_w, page_spec=page_spec
            )
            cursor_y = max(cursor_y, t_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm)
        else:
            t_res = compile_table(
                builder,
                page_id,
                table,
                x0_mm=default_x0,
                y0_mm=cursor_y,
                max_width_mm=default_w,
                page_spec=page_spec,
            )
            cursor_y = t_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm

    # Place plot into detected plot_area if available, else remaining writable area
    if plot is not None:
        if plot_areas:
            pa = plot_areas[0]
            px0, py0, px1, py1 = pa.box_xyxy_mm
            fitted_plot = PlotSpec(
                data_points=list(plot.data_points),
                x_range=plot.x_range,
                y_range=plot.y_range,
                x_ticks=list(plot.x_ticks),
                y_ticks=list(plot.y_ticks),
                y_errors=list(plot.y_errors) if plot.y_errors is not None else None,
                x_errors=list(plot.x_errors) if plot.x_errors is not None else None,
                x_label=plot.x_label,
                y_label=plot.y_label,
                title=plot.title,
                width_mm=max(36.0, px1 - px0),
                height_mm=max(26.0, py1 - py0),
                axes_template_locked=True,
                handwritten_markers=plot.handwritten_markers,
                handwritten_curve=plot.handwritten_curve,
                handwritten_error_bars=plot.handwritten_error_bars,
                curve_samples=plot.curve_samples,
                gp_lengthscale=plot.gp_lengthscale,
                gp_amplitude_mm=plot.gp_amplitude_mm,
                seed=plot.seed,
            )
            p_res = compile_plot(builder, page_id, fitted_plot, x0_mm=px0, y0_mm=py0)
        else:
            p_x0 = default_x0 + max(0.0, 0.5 * (default_w - plot.width_mm))
            p_res = compile_plot(builder, page_id, plot, x0_mm=p_x0, y0_mm=cursor_y)
        builder.update_payload(
            page_id,
            {
                "compiled_plot_max_anchor_error_mm": p_res.max_anchor_error_mm,
                "compiled_plot_max_anchor_error_ticks": p_res.max_anchor_error_ticks,
            },
        )
        cursor_y = max(cursor_y, p_res.box_xyxy_mm[3] + page_spec.paragraph_gap_mm)

    if include_correction and placed_glyphs:
        add_correction_annotation(
            builder,
            placed_glyphs[0],
            correction_type="cross_out",
            reason="template_correction",
            spec=page_spec,
        )

    graph = builder.build()
    graph.metadata["layout_overflow"] = overflow_summary
    report = validate_document_graph(graph)
    if not report.passed:
        raise RuntimeError(f"Compiled template overlay document failed validation: {report.to_json()}")
    return graph
