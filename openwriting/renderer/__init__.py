"""OpenWriting three-tier physical pen, ink, paper, and camera rendering engine.

Tiers:
- R0 (`r0_coverage`): Differentiable vector coverage & variable-width rasterizer on local tiles.
- R1 (`r1_deposition`, `graphite`): Anisotropic elliptical nib deposition across 4 distinct
  instruments (gel, ballpoint, fountain, pencil/graphite) with Beer-Lambert optical blending.
- R2 (`r2_kubelka_munk`, `camera`): Finite-layer Kubelka-Munk optical mixing, paper micro-relief
  and pen indentation normal maps, material-dependent specular sheen, and unified smartphone
  camera acquisition (curl, perspective, desk illumination, lens distortion/PSF, noise, JPEG).
- Dual outputs (`compositor`, `pdf_export`, `pipeline`): Exact-mm printable PDFs and
  photorealistic smartphone captures via `render(...)` and `render_counterfactual(...)`.
"""

from __future__ import annotations

from openwriting.renderer.camera import (
    CameraConfig,
    apply_camera_pipeline,
    color_temperature_gains,
    linear_to_srgb,
    srgb_to_linear,
)
from openwriting.renderer.compositor import (
    CompositedPage,
    LoadedTemplate,
    composite_page_tiled,
    load_template,
)
from openwriting.renderer.graphite import (
    GraphiteOutput,
    paper_heightmap_mm,
    render_graphite_tile,
)
from openwriting.renderer.ink_refiner import (
    InkRefinerConfig,
    NeuralInkRefiner,
    build_refiner_input,
    refine_r1_tile,
)
from openwriting.renderer.pdf_export import (
    export_multipage_pdf,
    export_print_pdf,
    mm_to_pt,
    pt_to_mm,
    read_pdf_all_page_sizes_mm,
    read_pdf_page_count,
    read_pdf_page_size_mm,
    write_exact_mm_pdf,
    write_multipage_exact_mm_pdf,
)
from openwriting.renderer.pipeline import (
    RenderResult,
    render,
    render_counterfactual,
    render_counterfactual_tiles,
)
from openwriting.renderer.r0_coverage import (
    R0TileOutput,
    render_r0_motor_ir,
    render_r0_tile,
)
from openwriting.renderer.r1_deposition import (
    PARAM_SLOTS,
    PEN_BALLPOINT,
    PEN_FOUNTAIN,
    PEN_GEL,
    PEN_NAMES,
    PEN_PENCIL,
    DecodedMaterial,
    R1TileOutput,
    beer_lambert_composite,
    decode_material,
    render_r1_motor_ir_tile,
    render_r1_tile,
)
from openwriting.renderer.r2_kubelka_munk import (
    R2TileOutput,
    apply_r2_tile,
    compute_surface_normal_map,
    kubelka_munk_ks_from_color,
    kubelka_munk_reflectance,
)
from openwriting.renderer.sampling import (
    SampledStrokes,
    derive_physical_velocity,
    eval_cubic_bernstein,
    eval_cubic_bezier,
    evaluate_time_warp,
    fbm_2d_mm,
    infer_page_size_mm,
    is_ink_operation,
    make_tile_grid_mm,
    quadrature_nodes_weights,
    sample_motor_ir,
    subdivide_bernstein_1d,
    subdivide_bezier_cubic,
    value_noise_2d_mm,
)

__all__ = [
    # High-level public API
    "render",
    "render_counterfactual",
    "render_counterfactual_tiles",
    "RenderResult",
    # Sampling & kinematics
    "SampledStrokes",
    "sample_motor_ir",
    "eval_cubic_bezier",
    "eval_cubic_bernstein",
    "evaluate_time_warp",
    "derive_physical_velocity",
    "quadrature_nodes_weights",
    "subdivide_bezier_cubic",
    "subdivide_bernstein_1d",
    "is_ink_operation",
    "make_tile_grid_mm",
    "infer_page_size_mm",
    "value_noise_2d_mm",
    "fbm_2d_mm",
    # Tier R0
    "R0TileOutput",
    "render_r0_tile",
    "render_r0_motor_ir",
    # Tier R1 + Graphite
    "PEN_GEL",
    "PEN_BALLPOINT",
    "PEN_FOUNTAIN",
    "PEN_PENCIL",
    "PEN_NAMES",
    "PARAM_SLOTS",
    "DecodedMaterial",
    "R1TileOutput",
    "decode_material",
    "beer_lambert_composite",
    "render_r1_tile",
    "render_r1_motor_ir_tile",
    "GraphiteOutput",
    "paper_heightmap_mm",
    "render_graphite_tile",
    # Optional R1.5 neural ink refiner
    "InkRefinerConfig",
    "NeuralInkRefiner",
    "build_refiner_input",
    "refine_r1_tile",
    # Tier R2 + Camera
    "R2TileOutput",
    "kubelka_munk_ks_from_color",
    "kubelka_munk_reflectance",
    "compute_surface_normal_map",
    "apply_r2_tile",
    "CameraConfig",
    "apply_camera_pipeline",
    "color_temperature_gains",
    "linear_to_srgb",
    "srgb_to_linear",
    # Compositor & PDF export
    "LoadedTemplate",
    "CompositedPage",
    "load_template",
    "composite_page_tiled",
    "export_print_pdf",
    "export_multipage_pdf",
    "write_exact_mm_pdf",
    "write_multipage_exact_mm_pdf",
    "read_pdf_page_size_mm",
    "read_pdf_all_page_sizes_mm",
    "read_pdf_page_count",
    "mm_to_pt",
    "pt_to_mm",
]
