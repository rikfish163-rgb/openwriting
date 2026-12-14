"""OpenWriting deterministic structured document compiler."""

from __future__ import annotations

from openwriting.compiler.layout import (
    LineLayoutResult,
    PageSpec,
    add_correction_annotation,
    compute_glyph_box_mm,
    estimate_char_advance_mm,
    find_cjk_font_path,
    is_cjk_char,
    layout_text_line,
    load_cjk_font,
)
from openwriting.compiler.math_compiler import (
    MathBox,
    MathCompileResult,
    MathFraction,
    MathMatrix,
    MathNode,
    MathRoot,
    MathScript,
    MathSeq,
    MathSymbol,
    compile_math,
    compile_math_standalone,
    parse_math_ast,
)
from openwriting.compiler.pdf_parser import (
    TemplateDocument,
    TemplatePage,
    TemplateRegion,
    attach_template_regions,
    available_backends,
    normalize_illumination,
    parse_image_template,
    parse_template,
    register_layout_backend,
    unregister_layout_backend,
)
from openwriting.compiler.plot_compiler import (
    PlotCompileResult,
    PlotSpec,
    build_constrained_curve_mm,
    build_rbf_covariance,
    compile_plot,
    project_constrained_gp,
)
from openwriting.compiler.report_compiler import (
    FullPhysicsLabReportSpec,
    PhysicsLabReportSpec,
    compile_document,
    compile_full_physics_lab_report,
    compile_onto_template,
    compile_physics_lab_report,
    default_full_lab_plot,
    default_full_lab_table,
    default_vertical_slice_plot,
    default_vertical_slice_table,
)
from openwriting.compiler.table_compiler import (
    TableCompileResult,
    TableSpec,
    compile_table,
    is_numeric_value,
)

__all__ = [
    # Layout & fonts
    "PageSpec",
    "LineLayoutResult",
    "find_cjk_font_path",
    "load_cjk_font",
    "is_cjk_char",
    "estimate_char_advance_mm",
    "compute_glyph_box_mm",
    "layout_text_line",
    "add_correction_annotation",
    # Math
    "MathNode",
    "MathSymbol",
    "MathSeq",
    "MathFraction",
    "MathRoot",
    "MathScript",
    "MathMatrix",
    "MathBox",
    "MathCompileResult",
    "parse_math_ast",
    "compile_math",
    "compile_math_standalone",
    # Table
    "TableSpec",
    "TableCompileResult",
    "is_numeric_value",
    "compile_table",
    # Plot & constrained GP
    "PlotSpec",
    "PlotCompileResult",
    "build_rbf_covariance",
    "project_constrained_gp",
    "build_constrained_curve_mm",
    "compile_plot",
    # PDF / image template parser
    "TemplateRegion",
    "TemplatePage",
    "TemplateDocument",
    "available_backends",
    "normalize_illumination",
    "register_layout_backend",
    "unregister_layout_backend",
    "parse_image_template",
    "parse_template",
    "attach_template_regions",
    # Report compiler
    "PhysicsLabReportSpec",
    "FullPhysicsLabReportSpec",
    "default_vertical_slice_table",
    "default_vertical_slice_plot",
    "default_full_lab_table",
    "default_full_lab_plot",
    "compile_physics_lab_report",
    "compile_full_physics_lab_report",
    "compile_onto_template",
    "compile_document",
]
