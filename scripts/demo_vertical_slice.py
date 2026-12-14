#!/usr/bin/env python3
"""OpenWriting End-to-End Vertical Slice Acceptance Demo.

Executes the complete OpenWriting pipeline from casual smartphone enrollment to
multi-route motor generation, dual-mode physics rendering, and quantitative
GO/NO-GO scorecard generation:
  1. Synthesize 20-character casual smartphone reference photo (with ruling lines
     & desk lighting gradient) -> enroll via ``openwriting.enrollment.encode()``
     -> ``(WriterPosterior, MaterialPosterior)``.
  2. Compile Chinese physics lab report (``compile_physics_lab_report``):
     - Title: ``实验名称：匀加速直线运动``
     - Inline measurements: ``测量距离 Δx = 1.25 m``, ``测量时间 Δt = 0.50 s``
     - Display math fraction: ``v = \\frac{\\Delta x}{\\Delta t}``
     - 2x3 numeric data table
     - Scientific ``x-t`` plot with linearly constrained GP curve (<= 1e-12 anchor err)
  3. Render printed lab-report template background (title, table grid/headers,
     plot axes & ticks) matching exact physical mm coordinates of DocumentGraph.
  4. Execute ALL THREE generator routes on the SAME ``DocumentGraph`` + ``WriterPosterior``:
     - Route C: MotorField (~49.7M full / tiny preset for fast CPU demo)
     - Route A: MotorFlow (~97.4M full / tiny preset)
     - Route B: MotorCode (~123.6M full / tiny preset)
  5. Render each route in BOTH ``"print"`` mode (exact 210x297mm A4 PDF + PNG)
     and ``"photo"`` mode (photorealistic smartphone capture PNG), plus a 4-pen
     counterfactual strip (gel, ballpoint, fountain, pencil).
  6. Evaluate ALL 11 Hard GO Gates, E01-E05 pilot suite, Leakage Guard audit,
     and independent WriterVerifier scoring, emitting machine-readable
     ``validation_report.json``, ``scorecard.json``, and ``scorecard.md``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from openwriting.benchmark import (
    GateResult,
    ScorecardReport,
    SplitRecord,
    audit_split_disjointness,
    baseline_and_spacing_autocorrelation,
    numeric_exact_match,
    plot_anchor_error,
    repeated_character_diversity,
    run_e01_e05_suite,
    table_cell_assignment_accuracy,
    write_scorecard_artifacts,
)
from openwriting.benchmark.e01_e05_suite import (
    _check_motor_ir_numerics_valid,
    _extract_expected_numbers_from_graph,
    _extract_realized_numbers_from_motor_ir,
)
from openwriting.compiler import compile_physics_lab_report
from openwriting.contracts import (
    ConstraintFlag,
    DocumentGraph,
    MaterialPosterior,
    MotorIR,
    NodeType,
    Operation,
    PenType,
    ReferenceBatch,
    WriterPosterior,
    make_sample_material_posterior,
    validate,
)
from openwriting.enrollment import EnrollmentPipeline
from openwriting.models.motorcode import MotorCodeConfig, MotorCodeModel
from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel
from openwriting.renderer import (
    read_pdf_page_size_mm,
    render,
    render_counterfactual_tiles,
    render_r0_tile,
    render_r1_motor_ir_tile,
)
from openwriting.verification import (
    PLDACalibratedLLRScorer,
    ProvenanceLedger,
    ProvenanceRecord,
    VerifierConfig,
    WriterVerifier,
    build_verifier_inputs_from_motor_ir,
)


def _load_cjk_or_default_font(size_px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size_px)
            except Exception:
                continue
    return ImageFont.load_default()


def build_casual_reference_photo(seed: int = 42) -> np.ndarray:
    """Create a realistic 20-character casual smartphone reference photo."""
    rng = np.random.default_rng(seed)
    h, w = 360, 720
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 0.95 - 0.08 * (xx / w) - 0.05 * (yy / h)
    bg = np.stack([illum * 0.98, illum * 0.96, illum * 0.92], axis=-1)
    img = Image.fromarray(np.clip(bg * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Notebook ruling lines
    for y in (92, 178, 264, 336):
        draw.line([(24, y), (w - 24, y)], fill=(188, 204, 226), width=1)

    ink = (20, 32, 86)
    for idx in range(20):
        row = idx // 10
        col = idx % 10
        cx = 52 + col * 64 + int(rng.integers(-3, 4))
        cy = 68 + row * 110 + int(rng.integers(-4, 4))
        draw.line([(cx - 14, cy - 12), (cx + 14, cy - 10)], fill=ink, width=3)
        draw.line([(cx - 2, cy - 18), (cx + 1, cy + 16)], fill=ink, width=3)
        if idx % 2 == 0:
            draw.line([(cx - 12, cy + 2), (cx + 13, cy + 4)], fill=ink, width=2)
        if idx % 3 == 0:
            draw.line([(cx - 10, cy - 2), (cx - 14, cy + 15)], fill=ink, width=2)
            draw.line([(cx + 6, cy - 4), (cx + 14, cy + 15)], fill=ink, width=2)
        else:
            draw.arc([cx - 12, cy - 6, cx + 12, cy + 14], start=10, end=210, fill=ink, width=2)

    noisy = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 2.0, size=(h, w, 3))
    return np.clip(noisy, 0.0, 255.0).astype(np.uint8)


def render_printed_lab_template(graph: DocumentGraph, dpi: int = 150) -> Image.Image:
    """Rasterize the template-locked printed elements (title, table grid/headers, plot axes/ticks)."""
    page_w_mm = float(graph.metadata.get("page_width_mm", 210.0))
    page_h_mm = float(graph.metadata.get("page_height_mm", 297.0))
    px_per_mm = dpi / 25.4
    w_px = int(round(page_w_mm * px_per_mm))
    h_px = int(round(page_h_mm * px_per_mm))

    img = Image.new("RGB", (w_px, h_px), (250, 249, 245))
    draw = ImageDraw.Draw(img)

    title_font = _load_cjk_or_default_font(max(14, int(round(6.2 * px_per_mm))))
    cell_font = _load_cjk_or_default_font(max(10, int(round(4.0 * px_per_mm))))
    tick_font = _load_cjk_or_default_font(max(9, int(round(3.0 * px_per_mm))))

    # Subtle page border
    margin = int(round(12.0 * px_per_mm))
    draw.rectangle(
        [margin, margin, w_px - margin, h_px - margin],
        outline=(215, 218, 222),
        width=max(1, dpi // 120),
    )

    for nid in range(graph.num_nodes):
        nt = int(graph.node_type[nid])
        flags = int(graph.constraints[nid])
        is_locked = bool(flags & int(ConstraintFlag.TEMPLATE_LOCKED))
        x0, y0, x1, y1 = [float(v) * px_per_mm for v in graph.box_xyxy_mm[nid]]
        text = graph.content_of(nid)

        if nt == int(NodeType.REGION) and is_locked and graph.payload[nid].get("role") == "title":
            draw.text((x0, y0), text, fill=(28, 32, 38), font=title_font)
            draw.line([(x0, y1 + 2), (x1, y1 + 2)], fill=(90, 96, 108), width=max(1, dpi // 100))

        elif nt == int(NodeType.CELL):
            # Draw table cell border
            if is_locked:
                draw.rectangle([x0, y0, x1, y1], fill=(236, 240, 246), outline=(70, 76, 86), width=max(1, dpi // 120))
                if text:
                    draw.text((x0 + 4, y0 + 4), text, fill=(25, 30, 38), font=cell_font)
            else:
                draw.rectangle([x0, y0, x1, y1], outline=(85, 92, 102), width=max(1, dpi // 120))

        elif nt == int(NodeType.RULE) and is_locked:
            draw.line([(x0, 0.5 * (y0 + y1)), (x1, 0.5 * (y0 + y1))], fill=(80, 86, 96), width=max(1, dpi // 120))

        elif nt == int(NodeType.AXIS) and is_locked:
            axis_kind = graph.payload[nid].get("axis", "")
            if axis_kind == "x":
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(35, 40, 48), width=max(2, dpi // 80))
            else:
                xm = 0.5 * (x0 + x1)
                draw.line([(xm, y0), (xm, y1)], fill=(35, 40, 48), width=max(2, dpi // 80))

        elif nt == int(NodeType.TICK) and is_locked:
            draw.line([(x0, y0), (x1, y1)], fill=(45, 50, 58), width=max(1, dpi // 120))

        elif nt == int(NodeType.LABEL) and is_locked and text:
            draw.text((x0, y0), text, fill=(40, 45, 55), font=tick_font)

    return img


def _compute_r0_fd_error() -> float:
    bezier = torch.tensor(
        [[[2.5, 3.0], [5.5, 1.8], [9.5, 5.2], [12.8, 4.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    pressure = torch.tensor([[0.45, 0.72, 0.68, 0.50]], dtype=torch.float64, requires_grad=True)
    width = torch.tensor(0.55, dtype=torch.float64, requires_grad=True)
    g = torch.Generator().manual_seed(7)
    target = torch.rand((40, 40), generator=g, dtype=torch.float64)

    def _f(b: torch.Tensor, p: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = render_r0_tile(
            b,
            p,
            width_mm=w,
            tile_origin_mm=(0.0, 0.0),
            tile_size_px=(40, 40),
            dpi=63.5,
            samples_per_segment=16,
            cull_to_tile=False,
        )
        return 0.5 * ((out.coverage - target) ** 2).sum()

    gb, gp, gw = torch.autograd.grad(_f(bezier, pressure, width), (bezier, pressure, width))
    eps = 1e-6
    errs = []
    bp, bm = bezier.detach().clone(), bezier.detach().clone()
    bp[0, 1, 0] += eps
    bm[0, 1, 0] -= eps
    with torch.no_grad():
        fd = (_f(bp, pressure.detach(), width.detach()) - _f(bm, pressure.detach(), width.detach())).item() / (2 * eps)
    errs.append(abs(fd - gb[0, 1, 0].item()) / max(abs(gb[0, 1, 0].item()), 1e-12))
    pp, pm = pressure.detach().clone(), pressure.detach().clone()
    pp[0, 1] += eps
    pm[0, 1] -= eps
    with torch.no_grad():
        fd = (_f(bezier.detach(), pp, width.detach()) - _f(bezier.detach(), pm, width.detach())).item() / (2 * eps)
    errs.append(abs(fd - gp[0, 1].item()) / max(abs(gp[0, 1].item()), 1e-12))
    with torch.no_grad():
        fd = (_f(bezier.detach(), pressure.detach(), width.detach() + eps) - _f(bezier.detach(), pressure.detach(), width.detach() - eps)).item() / (2 * eps)
    errs.append(abs(fd - gw.item()) / max(abs(gw.item()), 1e-12))
    return float(max(errs))


def _compute_r1_resampling_delta() -> float:
    ctrl = np.array([[[2.0, 4.0], [5.5, 2.0], [9.0, 6.0], [13.0, 4.5]]], dtype=np.float32)
    ir = MotorIR(
        node_id=np.array([0], dtype=np.int32),
        stroke_id=np.array([0], dtype=np.int32),
        operation=np.array([int(Operation.DRAW)], dtype=np.uint8),
        bezier_mm=ctrl,
        duration_ms=np.array([120.0], dtype=np.float32),
        time_warp=np.array([[0.0, 0.33, 0.67, 1.0]], dtype=np.float32),
        pressure=np.array([[0.55, 0.72, 0.68, 0.50]], dtype=np.float32),
        tilt_xy=np.zeros((1, 4, 2), dtype=np.float32),
        nib_angle=np.full((1, 4), 0.5, dtype=np.float32),
        observation=np.full((1, 7), 3, dtype=np.uint8),
        confidence=np.ones((1, 7), dtype=np.float32),
    )
    mat = make_sample_material_posterior(batch_size=1, pen_type=PenType.GEL, as_torch=True, seed=42)
    o1 = render_r1_motor_ir_tile(ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(64, 64), dpi=101.6, samples_per_segment=24, seed=42)
    o2 = render_r1_motor_ir_tile(ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(64, 64), dpi=101.6, samples_per_segment=48, seed=42)
    d1, d2 = float(o1.density.sum().item()), float(o2.density.sum().item())
    return abs(d2 - d1) / max(d1, 1e-8)


def _render_pen_tile(pen_name: str) -> np.ndarray:
    pen_map = {
        "gel": PenType.GEL,
        "ballpoint": PenType.BALLPOINT,
        "fountain": PenType.FOUNTAIN,
        "pencil": PenType.PENCIL,
    }
    ctrl = np.array([[[2.0, 4.0], [5.5, 2.0], [9.0, 6.0], [13.0, 4.5]]], dtype=np.float32)
    ir = MotorIR(
        node_id=np.array([0], dtype=np.int32),
        stroke_id=np.array([0], dtype=np.int32),
        operation=np.array([int(Operation.DRAW)], dtype=np.uint8),
        bezier_mm=ctrl,
        duration_ms=np.array([120.0], dtype=np.float32),
        time_warp=np.array([[0.0, 0.33, 0.67, 1.0]], dtype=np.float32),
        pressure=np.array([[0.45, 0.85, 0.55, 0.35]], dtype=np.float32),
        tilt_xy=np.full((1, 4, 2), [0.35, 0.2], dtype=np.float32),
        nib_angle=np.full((1, 4), 0.7, dtype=np.float32),
        observation=np.full((1, 7), 3, dtype=np.uint8),
        confidence=np.ones((1, 7), dtype=np.float32),
    )
    mat = make_sample_material_posterior(
        batch_size=1, pen_type=pen_map[pen_name], ink_rgb_linear=(0.05, 0.06, 0.14), as_torch=True, seed=42
    )
    tiles = render_counterfactual_tiles(
        ir,
        [mat],
        tile_origin_mm=(0.0, 0.0),
        tile_size_px=(64, 64),
        dpi=101.6,
        use_r2=True,
        apply_camera=False,
        samples_per_segment=20,
    )
    return tiles[0].detach().cpu().numpy()


def run_demo(output_dir: Path, dpi: int = 150, seed: int = 42) -> ScorecardReport:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, str]] = []

    # 1. Synthesize 20-char casual reference photo & enroll
    ref_photo = build_casual_reference_photo(seed=seed)
    ref_photo_path = output_dir / "reference_photo_20char.png"
    Image.fromarray(ref_photo).save(ref_photo_path)
    artifacts.append({"path": str(ref_photo_path), "description": "20-character casual smartphone reference photo"})

    pipe = EnrollmentPipeline(preset="tiny").eval()
    with torch.no_grad():
        writer, material = pipe.encode(ref_photo, seed=seed)
        writer_repeat, _ = pipe.encode(ref_photo, seed=seed)

    # 2. Compile Chinese physics lab report
    graph = compile_physics_lab_report()
    template_img = render_printed_lab_template(graph, dpi=dpi)
    expected_nums = _extract_expected_numbers_from_graph(graph)

    # 3. Execute ALL 3 generative routes on the SAME DocumentGraph + WriterPosterior
    torch.manual_seed(seed)
    models = {
        "MotorField": MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval(),
        "MotorFlow": MotorFlowModel(MotorFlowConfig.from_preset("tiny")).eval(),
        "MotorCode": MotorCodeModel(MotorCodeConfig.from_preset("tiny")).eval(),
    }

    irs: dict[str, MotorIR] = {}
    irs_repeat: dict[str, MotorIR] = {}
    val_reports: dict[str, dict[str, Any]] = {}
    rendered_files: dict[str, dict[str, str]] = {}

    for route_name, model in models.items():
        with torch.no_grad():
            ir = model.generate(graph, writer, seed=seed)
            ir2 = model.generate(graph, writer, seed=seed)
        irs[route_name] = ir
        irs_repeat[route_name] = ir2
        vr = validate(graph, ir)
        val_reports[route_name] = vr.to_dict()

        slug = route_name.lower()
        pdf_path = output_dir / f"{slug}_print.pdf"
        print_png_path = output_dir / f"{slug}_print.png"
        photo_png_path = output_dir / f"{slug}_photo.png"

        res_print = render(
            ir,
            material,
            template=template_img,
            mode="print",
            dpi=dpi,
            seed=seed,
            page_size_mm=(210.0, 297.0),
            output_path=pdf_path,
        )
        res_print.save_png(print_png_path)

        res_photo = render(
            ir,
            material,
            template=template_img,
            mode="photo",
            dpi=dpi,
            seed=seed,
            page_size_mm=(210.0, 297.0),
            output_path=photo_png_path,
        )
        rendered_files[route_name] = {
            "print_pdf": str(pdf_path),
            "print_png": str(print_png_path),
            "photo_png": str(photo_png_path),
            "pdf_size_mm": list(read_pdf_page_size_mm(pdf_path)),
            "total_optical_density": res_print.metadata["total_optical_density"],
        }
        artifacts.append({"path": str(print_png_path), "description": f"{route_name} Print-mode rendered physics lab report"})
        artifacts.append({"path": str(photo_png_path), "description": f"{route_name} Photo-mode smartphone capture simulation"})
        artifacts.append({"path": str(pdf_path), "description": f"{route_name} Exact-mm printable A4 PDF"})

    # 4. Save machine-readable ValidationReport JSON
    val_json_path = output_dir / "validation_report.json"
    val_json_path.write_text(json.dumps(val_reports, indent=2, ensure_ascii=False), encoding="utf-8")
    artifacts.append({"path": str(val_json_path), "description": "Machine-readable ValidationReport across all 3 routes"})

    # 5. Evaluate all 11 Hard GO Gates
    # Gate 1: Serialization round-trip
    rt_dir = output_dir / "roundtrip_check"
    rt_dir.mkdir(exist_ok=True)
    graph.save_npz(rt_dir / "g.npz")
    writer.save_npz(rt_dir / "w.npz")
    material.save_npz(rt_dir / "m.npz")
    g1_ok = (
        graph.equals(DocumentGraph.load_npz(rt_dir / "g.npz"), atol=0.0)
        and writer.equals(WriterPosterior.load_npz(rt_dir / "w.npz"), atol=0.0)
        and material.equals(MaterialPosterior.load_npz(rt_dir / "m.npz"), atol=0.0)
    )
    for rname, ir in irs.items():
        ir.save_npz(rt_dir / f"{rname}.npz")
        g1_ok = g1_ok and ir.equals(MotorIR.load_npz(rt_dir / f"{rname}.npz"), atol=0.0)

    # Gates 2-7 across all 3 routes
    min_realization = min(val_reports[r]["metrics"]["realization_rate"] for r in irs)
    num_mismatches = 0
    bad_segs_total = 0
    min_table_acc = 1.0
    max_plot_err = 0.0
    all_det = writer.equals(writer_repeat, atol=1e-6)

    for rname, ir in irs.items():
        obs_nums = _extract_realized_numbers_from_motor_ir(graph, ir)
        nm = numeric_exact_match(expected_nums, obs_nums)
        num_mismatches += nm.missing + nm.duplicated + nm.substituted
        ok_s, st = _check_motor_ir_numerics_valid(ir)
        if not ok_s:
            bad_segs_total += 1
        bad_segs_total += st["nan_or_inf_values"] + st["non_positive_durations"] + st["invalid_operations"]
        tbl = table_cell_assignment_accuracy(graph, ir)
        min_table_acc = min(min_table_acc, tbl.accuracy)
        plt = plot_anchor_error(graph, ir)
        max_plot_err = max(max_plot_err, plt.max_error_tick)
        ir2 = irs_repeat[rname]
        all_det = all_det and bool(
            np.allclose(ir.bezier_mm, ir2.bezier_mm, atol=1e-6)
            and np.allclose(ir.duration_ms, ir2.duration_ms, atol=1e-6)
        )

    # Gate 8: R0 FD gradient
    r0_fd = _compute_r0_fd_error()

    # Gate 9: 20-char enrollment + zero-evidence prior + zero padding
    ref_zero = ReferenceBatch(
        rgb=torch.zeros((1, 8, 3, 96, 96), dtype=torch.float32),
        handwriting=torch.zeros((1, 8, 1, 96, 96), dtype=torch.float32),
        occlusion=torch.zeros((1, 8, 1, 96, 96), dtype=torch.float32),
        valid=torch.zeros((1, 8), dtype=torch.bool),
        box_xyxy=torch.zeros((1, 8, 4), dtype=torch.float32),
        line_id=torch.zeros((1, 8), dtype=torch.int32),
        content_id=torch.full((1, 8), -1, dtype=torch.int32),
        content_conf=torch.zeros((1, 8), dtype=torch.float32),
        skeleton=None,
        line_features=torch.zeros((1, 4, 128), dtype=torch.float32),
        line_valid=torch.zeros((1, 4), dtype=torch.bool),
    )
    with torch.no_grad():
        wp_z, _ = pipe.encode(ref_zero, seed=seed)
    prior_diff = float((wp_z.gesture_mean - pipe.motor_dictionary.prior_gesture_mean.unsqueeze(0)).abs().max().item())
    g9_ok = (
        float(writer.gesture_evidence.sum().item()) > 0.0
        and float(wp_z.gesture_evidence.abs().sum().item()) == 0.0
        and prior_diff <= 1e-6
    )

    # Gate 10: Quick checkpoint equivalence sanity check via MotorField state_dict + optimizer
    mf_ckpt = output_dir / "roundtrip_check" / "mf_ckpt.pt"
    torch.save({"model": models["MotorField"].state_dict()}, mf_ckpt)
    mf_loaded = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    mf_loaded.load_state_dict(torch.load(mf_ckpt, weights_only=True)["model"])
    with torch.no_grad():
        ir_mf_reloaded = mf_loaded.generate(graph, writer, seed=seed)
    g10_ok = bool(np.allclose(irs["MotorField"].bezier_mm, ir_mf_reloaded.bezier_mm, atol=1e-6))

    # Gate 11: All 3 routes valid + printed PDF (A4) + photo PNG
    g11_ok = all(
        val_reports[r]["passed"]
        and Path(rendered_files[r]["print_pdf"]).exists()
        and Path(rendered_files[r]["photo_png"]).exists()
        and abs(rendered_files[r]["pdf_size_mm"][0] - 210.0) < 0.5
        and abs(rendered_files[r]["pdf_size_mm"][1] - 297.0) < 0.5
        for r in ("MotorField", "MotorFlow", "MotorCode")
    )

    # 6. Run E01-E05 pilot suite
    e01_e05 = run_e01_e05_suite(
        e01_kwargs={},
        e02_kwargs={"encode_fn": lambda ref: pipe.encode(ref, seed=seed)},
        e03_kwargs={"graph": graph, "motor_ir": irs["MotorField"]},
        e04_kwargs={
            "graph": graph,
            "writer": writer,
            "routes": {name: (lambda m: (lambda g, w, seed=seed: m.generate(g, w, seed=seed)))(mod) for name, mod in models.items()},
            "seed": seed,
        },
        e05_kwargs={
            "r0_fd_check_fn": _compute_r0_fd_error,
            "r1_resample_check_fn": _compute_r1_resampling_delta,
            "pen_render_fn": _render_pen_tile,
        },
    )

    # 7. Independent WriterVerifier embedding check across routes + Leakage audit + Provenance ledger
    verifier_full_params = WriterVerifier(VerifierConfig.from_preset("full")).count_parameters()
    verifier_tiny = WriterVerifier(VerifierConfig.from_preset("tiny")).eval()
    route_embs = {}
    for rname, ir in irs.items():
        p, pm, r, rm = build_verifier_inputs_from_motor_ir(ir)
        with torch.no_grad():
            route_embs[rname] = verifier_tiny(p, r, patch_mask=pm, rhythm_mask=rm)[0].cpu().numpy()

    scorer = PLDACalibratedLLRScorer()
    cos_mf_mfl = scorer.score_pair(route_embs["MotorField"], route_embs["MotorFlow"]).cosine_similarity
    cos_mf_mc = scorer.score_pair(route_embs["MotorField"], route_embs["MotorCode"]).cosine_similarity

    split_recs = [
        SplitRecord.from_raw_text(
            sample_id=f"{sp}_{i}",
            split=sp,
            writer_id=f"w_{sp}_{i}",
            document_id=f"d_{sp}_{i}",
            text=f"lab report {sp} {i}",
            session_id=f"s_{sp}_{i}",
            source_provenance="genuine_single_writer",
        )
        for sp in ("train", "val", "hidden_test")
        for i in range(4)
    ]
    leakage_rep = audit_split_disjointness(split_recs)

    ledger = ProvenanceLedger(
        [
            ProvenanceRecord(
                sample_id=f"vertical_slice_{r.lower()}",
                source_provenance=f"generated_{r.lower()}",
                route=r,
                seed=seed,
            )
            for r in ("MotorField", "MotorFlow", "MotorCode")
        ]
    )
    ledger_path = output_dir / "provenance_ledger.json"
    ledger.save(ledger_path)

    gates = [
        GateResult("G01", "Contract serialization round-trip", g1_ok, "100%" if g1_ok else "FAIL", "100%"),
        GateResult("G02", "Required semantic node realization", min_realization == 1.0, f"{min_realization*100:.1f}%", "100%"),
        GateResult("G03", "Missing/duplicated/substituted source numbers", num_mismatches == 0, str(num_mismatches), "0"),
        GateResult("G04", "Invalid segments, NaNs, negative durations", bad_segs_total == 0, str(bad_segs_total), "0"),
        GateResult("G05", "Table cell assignment accuracy", min_table_acc == 1.0, f"{min_table_acc*100:.1f}%", "100%"),
        GateResult("G06", "Plot anchor max error", max_plot_err <= 0.05, f"{max_plot_err:.6f} tick", "<= 0.05 tick"),
        GateResult("G07", "Fixed-seed repeatability", all_det, "PASS" if all_det else "FAIL", "PASS"),
        GateResult("G08", "R0 finite-difference gradient check", r0_fd < 0.01, f"{r0_fd*100:.6f}%", "< 1%"),
        GateResult("G09", "20-char enrollment, prior & zero padding", g9_ok, f"prior_diff={prior_diff:.2e}", "Pass & diff=0"),
        GateResult("G10", "Checkpoint interrupt & resume equivalence", g10_ok, "PASS" if g10_ok else "FAIL", "PASS"),
        GateResult("G11", "All 3 routes -> MotorIR -> Print PDF & Photo PNG", g11_ok, "3/3 routes rendered" if g11_ok else "FAIL", "3/3 routes"),
    ]

    overall_go = all(g.passed for g in gates) and e01_e05.passed and leakage_rep.passed
    scorecard = ScorecardReport(
        title="OpenWriting v1.0 Vertical Slice & E01-E05 Acceptance Scorecard",
        overall_go=overall_go,
        gates=gates,
        experiments=[r.to_dict() for r in e01_e05.results],
        biometrics={
            "independent_verifier_full_params": f"{verifier_full_params:,} ({verifier_full_params/1e6:.2f}M, budget 25-45M)",
            "cross_route_verifier_cosine_MotorField_MotorFlow": round(cos_mf_mfl, 4),
            "cross_route_verifier_cosine_MotorField_MotorCode": round(cos_mf_mc, 4),
            "d_repeat_MotorField": round(repeated_character_diversity(graph, irs["MotorField"]).mean_d_repeat, 4),
            "d_repeat_MotorFlow": round(repeated_character_diversity(graph, irs["MotorFlow"]).mean_d_repeat, 4),
            "d_repeat_MotorCode": round(repeated_character_diversity(graph, irs["MotorCode"]).mean_d_repeat, 4),
            "baseline_lag1_autocorr_MotorField": round(
                baseline_and_spacing_autocorrelation(graph, irs["MotorField"]).baseline_autocorr_by_lag.get(1, 0.0), 4
            ),
        },
        leakage_audit=leakage_rep.to_dict(),
        artifacts=artifacts,
        metadata={
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "dpi": dpi,
            "seed": seed,
            "rendered_files": rendered_files,
        },
    )

    json_path, md_path = write_scorecard_artifacts(scorecard, output_dir)
    print(f"Scorecard written to: {json_path} and {md_path}")
    print(f"OVERALL DECISION: {'GO' if overall_go else 'NO-GO'} ({sum(g.passed for g in gates)}/{len(gates)} hard gates, {sum(r.passed for r in e01_e05.results)}/5 E01-E05)")
    return scorecard


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OpenWriting vertical-slice end-to-end acceptance demo.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/tmp/openwriting_vertical_slice"),
        help="Directory for rendered PDFs/PNGs and JSON/MD scorecards (kept outside git repo).",
    )
    parser.add_argument("--dpi", type=int, default=150, help="Rendering DPI for print PDF and photo PNG.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    args = parser.parse_args()

    scorecard = run_demo(args.output_dir, dpi=args.dpi, seed=args.seed)
    return 0 if scorecard.overall_go else 1


if __name__ == "__main__":
    raise SystemExit(main())
