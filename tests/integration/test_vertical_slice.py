"""End-to-end vertical-slice acceptance suite enforcing ALL 11 Hard GO Gates.

Vertical Slice Hard GO Gates:
 1. Contract serialization round-trip: 100%
 2. Required semantic node realization: 100%
 3. Missing/duplicated/substituted source numeric values: 0
 4. Invalid segments, NaNs, negative durations: 0
 5. Table cell assignment: 100%
 6. Plot anchor error: <= 0.05 tick
 7. Fixed-seed repeatability: Pass
 8. R0 renderer finite-difference gradient check: relative error < 1%
 9. Enrollment on 20-character input: completes cleanly, zero-evidence returns prior,
    padding contributes 0
10. Model checkpoint interrupt & resume equivalence: Pass
11. All three routes (MotorField, MotorFlow, MotorCode) execute the SAME DocumentGraph
    -> valid MotorIR -> rendered print PDF + photo PNG cleanly!
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from openwriting.benchmark import (
    extract_numeric_tokens,
    numeric_exact_match,
    plot_anchor_error,
    table_cell_assignment_accuracy,
)
from openwriting.benchmark.e01_e05_suite import (
    _check_motor_ir_numerics_valid,
    _extract_expected_numbers_from_graph,
    _extract_realized_numbers_from_motor_ir,
)
from openwriting.compiler import compile_physics_lab_report
from openwriting.contracts import (
    DocumentGraph,
    MaterialPosterior,
    MotorIR,
    Operation,
    PenType,
    ReferenceBatch,
    WriterPosterior,
    make_sample_material_posterior,
    make_sample_writer_posterior,
    validate,
)
from openwriting.enrollment import EnrollmentPipeline, encode
from openwriting.models.motorcode import (
    MotorCodeConfig,
    MotorCodeModel,
    MotorCodeTrainConfig,
    train_motorcode,
)
from openwriting.models.motorfield import (
    MotorFieldConfig,
    MotorFieldModel,
    MotorFieldTrainer,
    TrainConfig,
    make_synthetic_training_batch,
)
from openwriting.models.motorflow import (
    MotorFlowConfig,
    MotorFlowModel,
    MotorFlowTrainConfig,
    train_motorflow,
)
from openwriting.renderer import (
    read_pdf_page_size_mm,
    render,
    render_r0_tile,
)


def make_casual_20_char_photo(seed: int = 42) -> np.ndarray:
    """Synthesize a messy 20-character smartphone photo with ruling lines & lighting gradient."""
    rng = np.random.default_rng(seed)
    h, w = 360, 720
    # Paper background with mild warm desk lighting gradient
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 0.94 - 0.08 * (xx / w) - 0.05 * (yy / h)
    canvas = np.stack([illum * 0.98, illum * 0.96, illum * 0.92], axis=-1)
    canvas = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)

    img = Image.fromarray(canvas, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Faint notebook ruling lines (must be separated cleanly from ink by soft segmentation)
    for row_y in (92, 178, 264, 336):
        draw.line([(20, row_y), (w - 20, row_y)], fill=(190, 205, 224), width=1)

    # Draw 20 distinct synthetic multi-stroke handwritten characters across 2 rows of 10
    ink = (22, 34, 88)  # blue-black gel ink
    for idx in range(20):
        row = idx // 10
        col = idx % 10
        cx = 52 + col * 64 + int(rng.integers(-3, 4))
        cy = 68 + row * 110 + int(rng.integers(-4, 4))
        # Horizontal, vertical, diagonal, and hook strokes varied per glyph
        draw.line([(cx - 14, cy - 12), (cx + 14, cy - 10)], fill=ink, width=3)
        draw.line([(cx - 2, cy - 18), (cx + 1, cy + 16)], fill=ink, width=3)
        if idx % 2 == 0:
            draw.line([(cx - 12, cy + 2), (cx + 13, cy + 4)], fill=ink, width=2)
        if idx % 3 == 0:
            draw.line([(cx - 10, cy - 2), (cx - 14, cy + 15)], fill=ink, width=2)
            draw.line([(cx + 6, cy - 4), (cx + 14, cy + 15)], fill=ink, width=2)
        else:
            draw.arc([cx - 12, cy - 6, cx + 12, cy + 14], start=10, end=210, fill=ink, width=2)

    arr = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 2.0, size=(h, w, 3))
    return np.clip(arr, 0.0, 255.0).astype(np.uint8)


@pytest.fixture(scope="module")
def vertical_slice_bundle() -> dict[str, Any]:
    """Compile physics lab report once and generate MotorIR across all 3 routes."""
    graph = compile_physics_lab_report()
    photo = make_casual_20_char_photo(seed=42)
    pipe = EnrollmentPipeline(preset="tiny").eval()
    with torch.no_grad():
        writer, material = pipe.encode(photo, seed=42)

    torch.manual_seed(42)
    motorfield = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    torch.manual_seed(42)
    motorflow = MotorFlowModel(MotorFlowConfig.from_preset("tiny")).eval()
    torch.manual_seed(42)
    motorcode = MotorCodeModel(MotorCodeConfig.from_preset("tiny")).eval()

    with torch.no_grad():
        ir_field = motorfield.generate(graph, writer, seed=42)
        ir_flow = motorflow.generate(graph, writer, seed=42)
        ir_code = motorcode.generate(graph, writer, seed=42)

    return {
        "graph": graph,
        "photo": photo,
        "pipeline": pipe,
        "writer": writer,
        "material": material,
        "models": {
            "MotorField": motorfield,
            "MotorFlow": motorflow,
            "MotorCode": motorcode,
        },
        "irs": {
            "MotorField": ir_field,
            "MotorFlow": ir_flow,
            "MotorCode": ir_code,
        },
    }


def test_gate_01_contract_serialization_roundtrip_100_percent(
    vertical_slice_bundle: dict[str, Any], tmp_path: Path
) -> None:
    """Gate 1: Contract serialization round-trip is 100% lossless on live vertical-slice outputs."""
    graph: DocumentGraph = vertical_slice_bundle["graph"]
    writer: WriterPosterior = vertical_slice_bundle["writer"]
    material: MaterialPosterior = vertical_slice_bundle["material"]

    g_npz = tmp_path / "graph.npz"
    g_json = tmp_path / "graph.json"
    graph.save_npz(g_npz)
    graph.save_json(g_json)
    assert graph.equals(DocumentGraph.load_npz(g_npz), atol=0.0)
    assert graph.equals(DocumentGraph.load_json(g_json), atol=1e-5)

    w_npz = tmp_path / "writer.npz"
    w_json = tmp_path / "writer.json"
    writer.save_npz(w_npz)
    writer.save_json(w_json)
    assert writer.equals(WriterPosterior.load_npz(w_npz), atol=0.0)
    assert writer.equals(WriterPosterior.load_json(w_json), atol=1e-5)

    mat_npz = tmp_path / "material.npz"
    material.save_npz(mat_npz)
    assert material.equals(MaterialPosterior.load_npz(mat_npz), atol=0.0)

    for route_name, ir in vertical_slice_bundle["irs"].items():
        m_npz = tmp_path / f"{route_name}.npz"
        m_json = tmp_path / f"{route_name}.json"
        ir.save_npz(m_npz)
        ir.save_json(m_json)
        assert ir.equals(MotorIR.load_npz(m_npz), atol=0.0), f"{route_name} NPZ round-trip drifted"
        assert ir.equals(MotorIR.load_json(m_json), atol=1e-5), f"{route_name} JSON round-trip drifted"


def test_gate_02_to_06_structural_numeric_table_plot_all_routes(
    vertical_slice_bundle: dict[str, Any],
) -> None:
    """Gates 2, 3, 4, 5, 6 across ALL three routes on the compiled physics lab report."""
    graph: DocumentGraph = vertical_slice_bundle["graph"]
    expected_nums = _extract_expected_numbers_from_graph(graph)
    assert len(expected_nums) >= 6, f"Expected numeric tokens in lab report, got {expected_nums}"

    for route_name, ir in vertical_slice_bundle["irs"].items():
        # Gate 2: Required semantic node realization == 100% + all 9 contract invariants
        report = validate(graph, ir)
        assert report.passed, f"{route_name} failed contract validation: {report.summary()}"
        assert report.metrics["realization_rate"] == 1.0, (
            f"{route_name} realization_rate={report.metrics['realization_rate']}"
        )

        # Gate 3: Missing/duplicated/substituted source numeric values == 0
        obs_nums = _extract_realized_numbers_from_motor_ir(graph, ir)
        num_res = numeric_exact_match(expected_nums, obs_nums)
        assert num_res.passed, f"{route_name} numeric mismatch: {num_res}"
        assert num_res.missing == 0 and num_res.duplicated == 0 and num_res.substituted == 0

        # Gate 4: Invalid segments, NaNs, negative durations == 0
        ok_seg, stats = _check_motor_ir_numerics_valid(ir)
        assert ok_seg, f"{route_name} invalid segments: {stats}"
        assert stats["nan_or_inf_values"] == 0
        assert stats["non_positive_durations"] == 0
        assert stats["out_of_range_pressure"] == 0
        assert stats["invalid_operations"] == 0

        # Gate 5: Table cell assignment == 100%
        tbl = table_cell_assignment_accuracy(graph, ir)
        assert tbl.passed and tbl.accuracy == 1.0, f"{route_name} table cell failure: {tbl}"

        # Gate 6: Plot anchor error <= 0.05 tick
        plt = plot_anchor_error(graph, ir, tolerance_tick=0.05)
        assert plt.passed and plt.max_error_tick <= 0.05, (
            f"{route_name} plot anchor error {plt.max_error_tick:.5f} > 0.05 tick"
        )


def test_gate_07_fixed_seed_repeatability(vertical_slice_bundle: dict[str, Any]) -> None:
    """Gate 7: Fixed-seed repeatability across enrollment, all 3 routes, and renderer."""
    graph: DocumentGraph = vertical_slice_bundle["graph"]
    photo: np.ndarray = vertical_slice_bundle["photo"]
    pipe: EnrollmentPipeline = vertical_slice_bundle["pipeline"]
    writer: WriterPosterior = vertical_slice_bundle["writer"]
    material: MaterialPosterior = vertical_slice_bundle["material"]

    # Enrollment determinism
    with torch.no_grad():
        w2, m2 = pipe.encode(photo, seed=42)
    assert writer.equals(w2, atol=1e-6)
    assert material.equals(m2, atol=1e-6)

    # All 3 generative routes determinism
    for route_name, model in vertical_slice_bundle["models"].items():
        ir1 = vertical_slice_bundle["irs"][route_name]
        with torch.no_grad():
            ir2 = model.generate(graph, writer, seed=42)
        assert np.allclose(ir1.bezier_mm, ir2.bezier_mm, atol=1e-6), f"{route_name} non-deterministic bezier"
        assert np.allclose(ir1.duration_ms, ir2.duration_ms, atol=1e-6), f"{route_name} non-deterministic dur"
        assert np.array_equal(ir1.operation, ir2.operation), f"{route_name} non-deterministic op"

    # Renderer determinism (fast DPI)
    ir_field = vertical_slice_bundle["irs"]["MotorField"]
    r1 = render(ir_field, material, mode="photo", dpi=72, seed=42)
    r2 = render(ir_field, material, mode="photo", dpi=72, seed=42)
    assert np.array_equal(r1.image_uint8, r2.image_uint8)


def test_gate_08_r0_renderer_finite_difference_gradient_under_1_percent() -> None:
    """Gate 8: Independent central finite-difference gradient check on R0 (< 1% relative error)."""
    # Smooth two-segment fixture inside a 16x16 mm tile
    bezier = torch.tensor(
        [
            [[2.5, 3.0], [5.5, 1.8], [9.5, 5.2], [12.8, 4.0]],
            [[3.0, 9.5], [6.2, 11.4], [10.0, 8.2], [13.2, 10.8]],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    pressure = torch.tensor(
        [[0.45, 0.72, 0.68, 0.50], [0.55, 0.80, 0.60, 0.42]],
        dtype=torch.float64,
        requires_grad=True,
    )
    width_mm = torch.tensor(0.55, dtype=torch.float64, requires_grad=True)

    # Smooth quadratic target loss on tile coverage
    g = torch.Generator().manual_seed(7)
    target = torch.rand((48, 48), generator=g, dtype=torch.float64)

    def _loss(b: torch.Tensor, p: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = render_r0_tile(
            b,
            p,
            width_mm=w,
            tile_origin_mm=(0.0, 0.0),
            tile_size_px=(48, 48),
            dpi=76.2,  # 16 mm tile
            samples_per_segment=16,
            cull_to_tile=False,
        )
        return 0.5 * ((out.coverage - target) ** 2).sum()

    loss_val = _loss(bezier, pressure, width_mm)
    grad_b, grad_p, grad_w = torch.autograd.grad(loss_val, (bezier, pressure, width_mm))

    eps = 1e-6

    def _rel_fd_err(param: torch.Tensor, analytic: torch.Tensor, idx_list: list[tuple[int, ...]]) -> float:
        an_vals, fd_vals = [], []
        for idx in idx_list:
            p_plus = param.detach().clone()
            p_minus = param.detach().clone()
            if idx:
                p_plus[idx] += eps
                p_minus[idx] -= eps
            else:
                p_plus = p_plus + eps
                p_minus = p_minus - eps
            with torch.no_grad():
                if param is bezier:
                    l_p = _loss(p_plus, pressure.detach(), width_mm.detach()).item()
                    l_m = _loss(p_minus, pressure.detach(), width_mm.detach()).item()
                elif param is pressure:
                    l_p = _loss(bezier.detach(), p_plus, width_mm.detach()).item()
                    l_m = _loss(bezier.detach(), p_minus, width_mm.detach()).item()
                else:
                    l_p = _loss(bezier.detach(), pressure.detach(), p_plus).item()
                    l_m = _loss(bezier.detach(), pressure.detach(), p_minus).item()
            fd_vals.append((l_p - l_m) / (2.0 * eps))
            an_vals.append(analytic[idx].item() if idx else analytic.item())
        a = np.asarray(an_vals, dtype=np.float64)
        f = np.asarray(fd_vals, dtype=np.float64)
        return float(np.linalg.norm(a - f) / max(np.linalg.norm(a), np.linalg.norm(f), 1e-12))

    err_b = _rel_fd_err(bezier, grad_b, [(0, 1, 0), (0, 2, 1), (1, 0, 0), (1, 3, 1)])
    err_p = _rel_fd_err(pressure, grad_p, [(0, 1), (0, 2), (1, 0), (1, 3)])
    err_w = _rel_fd_err(width_mm, grad_w, [()])

    assert err_b < 0.01, f"R0 bezier FD relative error {err_b:.4%} >= 1%"
    assert err_p < 0.01, f"R0 pressure FD relative error {err_p:.4%} >= 1%"
    assert err_w < 0.01, f"R0 width FD relative error {err_w:.4%} >= 1%"


def test_gate_09_enrollment_20_char_prior_and_zero_padding() -> None:
    """Gate 9: 20-char casual enrollment succeeds, zero-evidence returns exact prior, padding contributes 0."""
    pipe = EnrollmentPipeline(preset="tiny").eval()
    photo = make_casual_20_char_photo(seed=101)
    with torch.no_grad():
        wp_photo, mp_photo = pipe.encode(photo, seed=42)
    assert bool(torch.isfinite(wp_photo.global_mean).all())
    assert bool(torch.isfinite(wp_photo.gesture_mean).all())
    assert float(wp_photo.gesture_evidence.sum().item()) > 0.0
    assert bool(torch.isfinite(mp_photo.ink_rgb_linear).all())

    # Build controlled 20-valid / 44-padded ReferenceBatch with unknown content_id == -1
    g = torch.Generator().manual_seed(42)
    n_max = 64
    rgb = torch.ones((1, n_max, 3, 96, 96), dtype=torch.float32)
    hw = torch.zeros((1, n_max, 1, 96, 96), dtype=torch.float32)
    occ = torch.zeros((1, n_max, 1, 96, 96), dtype=torch.float32)
    valid = torch.zeros((1, n_max), dtype=torch.bool)
    box = torch.zeros((1, n_max, 4), dtype=torch.float32)
    line_id = torch.zeros((1, n_max), dtype=torch.int32)
    content_id = torch.full((1, n_max), -1, dtype=torch.int32)
    content_conf = torch.zeros((1, n_max), dtype=torch.float32)
    line_feat = torch.zeros((1, 16, 128), dtype=torch.float32)
    line_valid = torch.zeros((1, 16), dtype=torch.bool)

    for i in range(20):
        valid[0, i] = True
        hw[0, i, 0, 20:70, 25 + (i % 20) : 30 + (i % 20)] = 0.9
        rgb[0, i] = (1.0 - hw[0, i]).clamp(0.0, 1.0)
        box[0, i] = torch.tensor([i * 10.0, 10.0, i * 10.0 + 8.0, 20.0])
    line_valid[0, 0] = True
    line_feat[0, 0] = torch.randn((128,), generator=g) * 0.1

    ref_20 = ReferenceBatch(
        rgb=rgb.clone(),
        handwriting=hw.clone(),
        occlusion=occ.clone(),
        valid=valid.clone(),
        box_xyxy=box.clone(),
        line_id=line_id.clone(),
        content_id=content_id.clone(),
        content_conf=content_conf.clone(),
        skeleton=None,
        line_features=line_feat.clone(),
        line_valid=line_valid.clone(),
    )

    # Zero-evidence batch MUST return exact learned prior
    ref_zero = ReferenceBatch(
        rgb=torch.full_like(rgb, float("nan")),
        handwriting=torch.full_like(hw, float("nan")),
        occlusion=torch.zeros_like(occ),
        valid=torch.zeros_like(valid),
        box_xyxy=torch.zeros_like(box),
        line_id=torch.zeros_like(line_id),
        content_id=content_id.clone(),
        content_conf=torch.zeros_like(content_conf),
        skeleton=None,
        line_features=torch.zeros_like(line_feat),
        line_valid=torch.zeros_like(line_valid),
    )

    with torch.no_grad():
        wp_zero, _ = pipe.encode(ref_zero, seed=42)
        prior_mean = pipe.motor_dictionary.prior_gesture_mean.unsqueeze(0)
        prior_logvar = pipe.motor_dictionary.prior_gesture_logvar.unsqueeze(0)

    assert float(wp_zero.gesture_evidence.abs().sum().item()) == 0.0
    assert torch.allclose(wp_zero.gesture_mean, prior_mean, atol=1e-6)
    assert torch.allclose(wp_zero.gesture_logvar, prior_logvar, atol=1e-6)

    # Corrupt all padded slots [20:64] and verify bitwise invariance
    ref_20_bad = ReferenceBatch(
        rgb=rgb.clone(),
        handwriting=hw.clone(),
        occlusion=occ.clone(),
        valid=valid.clone(),
        box_xyxy=box.clone(),
        line_id=line_id.clone(),
        content_id=content_id.clone(),
        content_conf=content_conf.clone(),
        skeleton=None,
        line_features=line_feat.clone(),
        line_valid=line_valid.clone(),
    )
    ref_20_bad.rgb[:, 20:] = 0.0
    ref_20_bad.handwriting[:, 20:] = 1.0
    ref_20_bad.box_xyxy[:, 20:] = 1234.0
    ref_20_bad.line_features[:, 1:] = 999.0

    with torch.no_grad():
        wp_a, _ = pipe.encode(ref_20, seed=42)
        wp_b, _ = pipe.encode(ref_20_bad, seed=42)

    assert wp_a.equals(wp_b, atol=1e-6)


def test_gate_10_checkpoint_interrupt_and_resume_equivalence(tmp_path: Path) -> None:
    """Gate 10: Model checkpoint interrupt & resume equivalence (MotorField, MotorFlow, MotorCode)."""
    import copy

    # 1. Route C: MotorField exact 4-step continuous vs 2-step + resume 2-step
    data = make_synthetic_training_batch(num_samples=4, seed=77)
    base_mf = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    init_mf = copy.deepcopy(base_mf.state_dict())

    mf_cont = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    mf_cont.load_state_dict(init_mf)
    cfg_mf_cont = TrainConfig(
        preset="tiny",
        max_steps=8,
        warmup_steps=2,
        use_bf16=False,
        seed=77,
        device="cpu",
        checkpoint_dir=str(tmp_path / "mf_cont"),
    )
    trainer_cont = MotorFieldTrainer(mf_cont, cfg_mf_cont)
    hist_cont = trainer_cont.fit(data, num_steps=4)

    mf_p1 = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    mf_p1.load_state_dict(init_mf)
    cfg_mf_res = TrainConfig(
        preset="tiny",
        max_steps=8,
        warmup_steps=2,
        use_bf16=False,
        seed=77,
        device="cpu",
        checkpoint_dir=str(tmp_path / "mf_res"),
    )
    trainer_p1 = MotorFieldTrainer(mf_p1, cfg_mf_res)
    hist_p1 = trainer_p1.fit(data, num_steps=2)
    ckpt_mf = trainer_p1.save_checkpoint(tmp_path / "mf_res" / "interrupt.pt")
    assert ckpt_mf.exists()

    mf_p2 = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    trainer_p2 = MotorFieldTrainer(mf_p2, cfg_mf_res)
    hist_p2 = trainer_p2.fit(data, num_steps=2, resume_from=ckpt_mf)
    assert abs(hist_cont[-1]["loss"] - hist_p2[-1]["loss"]) < 1e-5
    for (n1, p1), (n2, p2) in zip(mf_cont.named_parameters(), mf_p2.named_parameters()):
        assert n1 == n2
        assert torch.allclose(p1, p2, atol=1e-5), f"MotorField param {n1} diverged after resume"

    # 2. Route A: MotorFlow interrupt & resume
    torch.manual_seed(79)
    base_mflow = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    init_mflow = copy.deepcopy(base_mflow.state_dict())

    mflow_cont_model = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    mflow_cont_model.load_state_dict(init_mflow)
    mflow_cfg = MotorFlowTrainConfig(
        preset="tiny",
        total_steps=4,
        warmup_steps=1,
        use_bf16=False,
        seed=79,
        checkpoint_dir=str(tmp_path / "mflow_res"),
        save_every_steps=2,
    )
    mflow_cont = train_motorflow(
        mflow_cont_model,
        MotorFlowTrainConfig(
            preset="tiny",
            total_steps=4,
            warmup_steps=1,
            use_bf16=False,
            seed=79,
            checkpoint_dir=None,
        ),
        device=torch.device("cpu"),
    )

    mflow_p1_model = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    mflow_p1_model.load_state_dict(init_mflow)
    mflow_p1 = train_motorflow(
        mflow_p1_model,
        mflow_cfg,
        device=torch.device("cpu"),
        stop_after_steps=2,
    )
    assert mflow_p1["checkpoint_path"] is not None

    mflow_p2_model = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    mflow_p2 = train_motorflow(
        mflow_p2_model,
        mflow_cfg,
        device=torch.device("cpu"),
        resume_from=mflow_p1["checkpoint_path"],
    )
    assert abs(mflow_cont["history"][-1]["loss"] - mflow_p2["history"][-1]["loss"]) < 1e-5
    for (n1, p1), (n2, p2) in zip(
        mflow_cont_model.named_parameters(), mflow_p2_model.named_parameters()
    ):
        assert torch.allclose(p1, p2, atol=1e-5), f"MotorFlow param {n1} diverged after resume"

    # 3. Route B: MotorCode interrupt & resume
    torch.manual_seed(83)
    base_mcode = MotorCodeModel(MotorCodeConfig.from_preset("tiny"))
    init_mcode = copy.deepcopy(base_mcode.state_dict())

    mcode_cont_model = MotorCodeModel(MotorCodeConfig.from_preset("tiny"))
    mcode_cont_model.load_state_dict(init_mcode)
    mcode_cont = train_motorcode(
        mcode_cont_model,
        MotorCodeTrainConfig(
            preset="tiny",
            total_steps=4,
            warmup_steps=1,
            use_bf16=False,
            seed=83,
            checkpoint_dir=None,
        ),
        device=torch.device("cpu"),
    )

    mcode_cfg = MotorCodeTrainConfig(
        preset="tiny",
        total_steps=4,
        warmup_steps=1,
        use_bf16=False,
        seed=83,
        checkpoint_dir=str(tmp_path / "mcode_res"),
        save_every_steps=2,
    )
    mcode_p1_model = MotorCodeModel(MotorCodeConfig.from_preset("tiny"))
    mcode_p1_model.load_state_dict(init_mcode)
    mcode_p1 = train_motorcode(
        mcode_p1_model,
        mcode_cfg,
        device=torch.device("cpu"),
        stop_after_steps=2,
    )
    assert mcode_p1["checkpoint_path"] is not None

    mcode_p2_model = MotorCodeModel(MotorCodeConfig.from_preset("tiny"))
    mcode_p2 = train_motorcode(
        mcode_p2_model,
        mcode_cfg,
        device=torch.device("cpu"),
        resume_from=mcode_p1["checkpoint_path"],
    )
    assert abs(mcode_cont["history"][-1]["loss"] - mcode_p2["history"][-1]["loss"]) < 1e-5
    for (n1, p1), (n2, p2) in zip(
        mcode_cont_model.named_parameters(), mcode_p2_model.named_parameters()
    ):
        assert torch.allclose(p1, p2, atol=1e-5), f"MotorCode param {n1} diverged after resume"


def test_gate_11_all_three_routes_render_print_pdf_and_photo_png(
    vertical_slice_bundle: dict[str, Any], tmp_path: Path
) -> None:
    """Gate 11: All 3 routes execute SAME DocumentGraph -> valid MotorIR -> print PDF + photo PNG."""
    material: MaterialPosterior = vertical_slice_bundle["material"]
    for route_name, ir in vertical_slice_bundle["irs"].items():
        pdf_path = tmp_path / f"{route_name.lower()}_print.pdf"
        photo_path = tmp_path / f"{route_name.lower()}_photo.png"

        print_res = render(
            ir,
            material,
            mode="print",
            dpi=100,
            seed=42,
            page_size_mm=(210.0, 297.0),
            output_path=pdf_path,
        )
        assert print_res.pdf_bytes is not None and len(print_res.pdf_bytes) > 500
        assert pdf_path.exists()
        w_mm, h_mm = read_pdf_page_size_mm(pdf_path)
        assert abs(w_mm - 210.0) < 0.5 and abs(h_mm - 297.0) < 0.5
        assert print_res.metadata["total_optical_density"] > 10.0

        photo_res = render(
            ir,
            material,
            mode="photo",
            dpi=100,
            seed=42,
            page_size_mm=(210.0, 297.0),
            output_path=photo_path,
        )
        assert photo_path.exists() and len(photo_res.png_bytes) > 1000
        assert photo_res.image_uint8.ndim == 3 and photo_res.image_uint8.shape[2] == 3
        assert float(photo_res.image_uint8.std()) > 1.0
