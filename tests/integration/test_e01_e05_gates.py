"""End-to-end E01-E05 pilot evaluation gate suite across all real OpenWriting modules."""

from __future__ import annotations

import numpy as np
import torch

from openwriting.benchmark import (
    run_e01_e05_suite,
    repeated_character_diversity,
)
from openwriting.compiler import compile_physics_lab_report
from openwriting.contracts import (
    MotorIR,
    Operation,
    PenType,
    make_sample_material_posterior,
    make_sample_motor_ir,
    make_sample_writer_posterior,
)
from openwriting.enrollment import EnrollmentPipeline
from openwriting.models.motorcode import MotorCodeConfig, MotorCodeModel
from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel
from openwriting.renderer import (
    render_counterfactual_tiles,
    render_r0_tile,
    render_r1_motor_ir_tile,
)
from openwriting.verification import (
    VerifierConfig,
    WriterVerifier,
    build_verifier_inputs_from_motor_ir,
)


def _measure_r0_fd_max_rel_error() -> float:
    bezier = torch.tensor(
        [[[2.0, 3.0], [5.0, 1.5], [9.0, 5.5], [12.5, 4.0]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    pressure = torch.tensor([[0.5, 0.75, 0.65, 0.45]], dtype=torch.float64, requires_grad=True)
    width = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    g = torch.Generator().manual_seed(11)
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
    # Check bezier entry
    bp, bm = bezier.detach().clone(), bezier.detach().clone()
    bp[0, 1, 0] += eps
    bm[0, 1, 0] -= eps
    with torch.no_grad():
        fd = (_f(bp, pressure.detach(), width.detach()) - _f(bm, pressure.detach(), width.detach())).item() / (2 * eps)
    errs.append(abs(fd - gb[0, 1, 0].item()) / max(abs(gb[0, 1, 0].item()), 1e-12))

    # Check pressure entry
    pp, pm = pressure.detach().clone(), pressure.detach().clone()
    pp[0, 1] += eps
    pm[0, 1] -= eps
    with torch.no_grad():
        fd = (_f(bezier.detach(), pp, width.detach()) - _f(bezier.detach(), pm, width.detach())).item() / (2 * eps)
    errs.append(abs(fd - gp[0, 1].item()) / max(abs(gp[0, 1].item()), 1e-12))

    # Check width entry
    with torch.no_grad():
        fd = (_f(bezier.detach(), pressure.detach(), width.detach() + eps) - _f(bezier.detach(), pressure.detach(), width.detach() - eps)).item() / (2 * eps)
    errs.append(abs(fd - gw.item()) / max(abs(gw.item()), 1e-12))

    return float(max(errs))


def _measure_r1_resampling_delta() -> float:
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
    out_1x = render_r1_motor_ir_tile(
        ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(64, 64), dpi=101.6, samples_per_segment=24, seed=42
    )
    out_2x = render_r1_motor_ir_tile(
        ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(64, 64), dpi=101.6, samples_per_segment=48, seed=42
    )
    od1 = float(out_1x.density.sum().item())
    od2 = float(out_2x.density.sum().item())
    return abs(od2 - od1) / max(od1, 1e-8)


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
        batch_size=1,
        pen_type=pen_map[pen_name],
        ink_rgb_linear=(0.05, 0.06, 0.14),
        as_torch=True,
        seed=42,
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


def test_e01_to_e05_full_pilot_suite_passes() -> None:
    """Run complete E01-E05 pilot suite against live OpenWriting modules and assert all 5 PASS."""
    graph = compile_physics_lab_report()
    writer = make_sample_writer_posterior(batch_size=1, as_torch=True, seed=42)

    pipe = EnrollmentPipeline(preset="tiny").eval()
    mf = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    mfl = MotorFlowModel(MotorFlowConfig.from_preset("tiny")).eval()
    mc = MotorCodeModel(MotorCodeConfig.from_preset("tiny")).eval()

    with torch.no_grad():
        ir_mf = mf.generate(graph, writer, seed=42)

    routes = {
        "MotorField": lambda g, w, seed=42: mf.generate(g, w, seed=seed),
        "MotorFlow": lambda g, w, seed=42: mfl.generate(g, w, seed=seed),
        "MotorCode": lambda g, w, seed=42: mc.generate(g, w, seed=seed),
    }

    report = run_e01_e05_suite(
        e01_kwargs={},
        e02_kwargs={"encode_fn": lambda ref: pipe.encode(ref, seed=42)},
        e03_kwargs={"graph": graph, "motor_ir": ir_mf},
        e04_kwargs={"graph": graph, "writer": writer, "routes": routes, "seed": 42},
        e05_kwargs={
            "r0_fd_check_fn": _measure_r0_fd_max_rel_error,
            "r1_resample_check_fn": _measure_r1_resampling_delta,
            "pen_render_fn": _render_pen_tile,
        },
    )
    assert len(report.results) == 5
    for res in report.results:
        assert res.passed, f"{res.experiment_id} failed: {res.failures} ({res.summary})"
    assert report.passed


def test_e04_variant_ablation_and_independent_verifier_scoring() -> None:
    """Verify E04 MotorField variant-selection ablation & independent WriterVerifier embedding check."""
    graph = compile_physics_lab_report()
    writer = make_sample_writer_posterior(batch_size=1, as_torch=True, seed=42)
    mf = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()

    with torch.no_grad():
        ir_pop = mf.generate(graph, writer, seed=42, imperfections={"force_canonical": False})
        ir_can = mf.generate(graph, writer, seed=42, imperfections={"force_canonical": True})

    div_pop = repeated_character_diversity(graph, ir_pop)
    div_can = repeated_character_diversity(graph, ir_can)
    assert div_pop.num_repeated_chars >= 2
    assert not div_pop.is_clone_collapsed
    assert div_pop.mean_d_repeat > 0.0 and div_can.mean_d_repeat > 0.0

    # Score both MotorIR outputs with the independent WriterVerifier
    verifier = WriterVerifier(VerifierConfig.from_preset("tiny")).eval()
    p1, pm1, r1, rm1 = build_verifier_inputs_from_motor_ir(ir_pop)
    p2, pm2, r2, rm2 = build_verifier_inputs_from_motor_ir(ir_can)
    with torch.no_grad():
        e1 = verifier(p1, r1, patch_mask=pm1, rhythm_mask=rm1)
        e2 = verifier(p2, r2, patch_mask=pm2, rhythm_mask=rm2)
    assert e1.shape == (1, 128) and bool(torch.isfinite(e1).all())
    assert e2.shape == (1, 128) and bool(torch.isfinite(e2).all())
