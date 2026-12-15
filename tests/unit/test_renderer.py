"""Unit tests for OpenWriting's three-tier physical rendering engine (`openwriting/renderer/`).

Verifies all Frozen Contract v1.0 & physics acceptance criteria:
  1. Tier R0 differentiable local-tile rasterizer: central finite-difference gradient
     check with relative error < 1% wrt `bezier_mm`, `pressure`, and `width_mm`.
  2. Sampling & monotonic time-warp kinematics: derived velocity consistency.
  3. Tier R1 resampling invariance: 2x denser quadrature AND 2x de Casteljau Bézier
     subdivision change total optical density by < 2% across all 4 pen types.
  4. Zero ink deposited on `AIR_MOVE` and `LIFT` operations across R0, R1, R2.
  5. Distinct measurable physical signatures across all 4 instruments:
     gel, ballpoint, fountain, and pencil (`graphite.py`).
  6. Arbitrary linear-RGB colors (black, blue-black, red, green), Beer-Lambert
     nonlinear intersection darkening, and physical blending over printed grid lines.
  7. Tier R2 Kubelka-Munk optical mixing (exact Beer-Lambert limit + opaque hiding),
     indentation normal maps, and material-dependent specular sheen.
  8. Dual output modes: `"print"` exact-mm PDF + seamless tiled compositing,
     `"photo"` unified smartphone camera pipeline, and `render_counterfactual`.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from openwriting.contracts import (
    MATERIAL_PARAM_DIM,
    NUM_CHANNELS,
    NUM_PEN_TYPES,
    MaterialPosterior,
    MotorIR,
    Observation,
    Operation,
    PenType,
    make_sample_material_posterior,
    make_sample_motor_ir,
)
from openwriting.renderer import (
    CameraConfig,
    InkRefinerConfig,
    NeuralInkRefiner,
    apply_camera_pipeline,
    apply_r2_tile,
    beer_lambert_composite,
    build_refiner_input,
    composite_page_tiled,
    compute_surface_normal_map,
    derive_physical_velocity,
    eval_cubic_bezier,
    evaluate_time_warp,
    export_multipage_pdf,
    kubelka_munk_ks_from_color,
    kubelka_munk_reflectance,
    make_tile_grid_mm,
    paper_heightmap_mm,
    read_pdf_all_page_sizes_mm,
    read_pdf_page_count,
    read_pdf_page_size_mm,
    refine_r1_tile,
    render,
    render_counterfactual,
    render_counterfactual_tiles,
    render_graphite_tile,
    render_r0_motor_ir,
    render_r0_tile,
    render_r1_motor_ir_tile,
    render_r1_tile,
    sample_motor_ir,
    subdivide_bernstein_1d,
    subdivide_bezier_cubic,
)


# ---------------------------------------------------------------------------
# Helpers for deterministic synthetic fixtures
# ---------------------------------------------------------------------------

def _make_material(
    pen_type: PenType,
    ink_rgb_linear: tuple[float, float, float] = (0.03, 0.03, 0.035),
    params: np.ndarray | None = None,
    as_torch: bool = False,
) -> MaterialPosterior:
    logits = np.full((1, NUM_PEN_TYPES), -8.0, dtype=np.float32)
    logits[0, int(pen_type)] = 8.0
    ink = np.asarray([ink_rgb_linear], dtype=np.float32)
    p = np.zeros((1, MATERIAL_PARAM_DIM), dtype=np.float32) if params is None else params.astype(np.float32)
    lv = np.full((1, MATERIAL_PARAM_DIM), -1.5, dtype=np.float32)
    mp = MaterialPosterior(pen_logits=logits, ink_rgb_linear=ink, params=p, logvar=lv)
    return mp.to_torch() if as_torch else mp


def _make_motor_ir_from_segments(
    beziers: list[np.ndarray],
    *,
    ops: list[Operation] | None = None,
    stroke_ids: list[int] | None = None,
    durations_ms: list[float] | None = None,
    pressures: list[np.ndarray] | None = None,
    tilts: list[np.ndarray] | None = None,
    nib_angles: list[np.ndarray] | None = None,
    time_warps: list[np.ndarray] | None = None,
    page_size_mm: tuple[float, float] = (40.0, 40.0),
) -> MotorIR:
    S = len(beziers)
    op_arr = np.asarray([int(Operation.DRAW) for _ in range(S)] if ops is None else [int(o) for o in ops], dtype=np.uint8)
    sid_arr = np.asarray(list(range(S)) if stroke_ids is None else stroke_ids, dtype=np.int32)
    dur_arr = np.asarray([160.0] * S if durations_ms is None else durations_ms, dtype=np.float32)
    tw_arr = (
        np.tile(np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32), (S, 1))
        if time_warps is None
        else np.stack(time_warps, axis=0).astype(np.float32)
    )
    p_arr = (
        np.full((S, 4), 0.6, dtype=np.float32)
        if pressures is None
        else np.stack(pressures, axis=0).astype(np.float32)
    )
    tilt_arr = (
        np.full((S, 4, 2), [0.10, -0.08], dtype=np.float32)
        if tilts is None
        else np.stack(tilts, axis=0).astype(np.float32)
    )
    nib_arr = (
        np.full((S, 4), 0.0, dtype=np.float32)
        if nib_angles is None
        else np.stack(nib_angles, axis=0).astype(np.float32)
    )
    return MotorIR(
        node_id=np.arange(S, dtype=np.int32),
        stroke_id=sid_arr,
        operation=op_arr,
        bezier_mm=np.stack(beziers, axis=0).astype(np.float32),
        duration_ms=dur_arr,
        time_warp=tw_arr,
        pressure=p_arr,
        tilt_xy=tilt_arr,
        nib_angle=nib_arr,
        observation=np.full((S, NUM_CHANNELS), int(Observation.GENERATED), dtype=np.uint8),
        confidence=np.full((S, NUM_CHANNELS), 0.95, dtype=np.float32),
        metadata={"page_size_mm": list(page_size_mm), "source_provenance": "unit_test"},
    )


def _subdivide_motor_ir_2x(motor_ir: MotorIR) -> MotorIR:
    """Subdivide every segment in MotorIR into 2 exact de Casteljau halves preserving stroke_id and velocity."""
    bez = torch.from_numpy(motor_ir.bezier_mm)
    press = torch.from_numpy(motor_ir.pressure)
    tilt = torch.from_numpy(motor_ir.tilt_xy)
    nib = torch.from_numpy(motor_ir.nib_angle)

    b_l, b_r = subdivide_bezier_cubic(bez, 0.5)
    p_l, p_r = subdivide_bernstein_1d(press, 0.5)
    t_l, t_r = subdivide_bernstein_1d(tilt, 0.5)
    n_l, n_r = subdivide_bernstein_1d(nib, 0.5)

    # Interleave left and right halves so stroke ordering stays strictly sequential!
    S = len(motor_ir)
    new_bez = torch.stack((b_l, b_r), dim=1).reshape(2 * S, 4, 2).numpy()
    new_press = torch.stack((p_l, p_r), dim=1).reshape(2 * S, 4).numpy()
    new_tilt = torch.stack((t_l, t_r), dim=1).reshape(2 * S, 4, 2).numpy()
    new_nib = torch.stack((n_l, n_r), dim=1).reshape(2 * S, 4).numpy()

    # For linear time_warp [0, 1/3, 2/3, 1], each half takes exactly duration_ms / 2
    new_dur = np.repeat(motor_ir.duration_ms * 0.5, 2).astype(np.float32)
    new_tw = np.tile(np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float32), (2 * S, 1))
    new_nid = np.repeat(motor_ir.node_id, 2).astype(np.int32)
    new_sid = np.repeat(motor_ir.stroke_id, 2).astype(np.int32)
    new_op = np.repeat(motor_ir.operation, 2).astype(np.uint8)
    new_obs = np.repeat(motor_ir.observation, 2, axis=0).astype(np.uint8)
    new_conf = np.repeat(motor_ir.confidence, 2, axis=0).astype(np.float32)

    return MotorIR(
        node_id=new_nid,
        stroke_id=new_sid,
        operation=new_op,
        bezier_mm=new_bez,
        duration_ms=new_dur,
        time_warp=new_tw,
        pressure=new_press,
        tilt_xy=new_tilt,
        nib_angle=new_nib,
        observation=new_obs,
        confidence=new_conf,
        metadata=dict(motor_ir.metadata),
    )


def _central_fd_relative_error(fn, x: torch.Tensor, eps: float) -> float:
    """Compute relative L2 error between autograd gradient and central finite differences."""
    x_var = x.detach().clone().requires_grad_(True)
    y = fn(x_var)
    (grad_auto,) = torch.autograd.grad(y, x_var)
    grad_auto_flat = grad_auto.detach().reshape(-1)

    grad_fd_flat = torch.zeros_like(grad_auto_flat)
    x_base = x.detach().clone()
    for i in range(grad_fd_flat.numel()):
        x_plus = x_base.clone()
        x_minus = x_base.clone()
        x_plus.reshape(-1)[i] += eps
        x_minus.reshape(-1)[i] -= eps
        with torch.no_grad():
            f_plus = fn(x_plus)
            f_minus = fn(x_minus)
        grad_fd_flat[i] = (f_plus - f_minus) / (2.0 * eps)

    diff_norm = torch.linalg.norm(grad_auto_flat - grad_fd_flat).item()
    ref_norm = max(torch.linalg.norm(grad_fd_flat).item(), 1e-12)
    return diff_norm / ref_norm


# ---------------------------------------------------------------------------
# 1. R0 Differentiable Rasterizer: Exact Finite-Difference Gradient Check (< 1%)
# ---------------------------------------------------------------------------

def test_r0_finite_difference_gradients_under_1pct():
    """R0 finite-difference gradient check MUST achieve relative error < 1% on
    smooth fixtures for bezier_mm, pressure, and width_mm (tested in both float64 & float32).
    """
    bezier_base = torch.tensor(
        [
            [[3.0, 4.0], [6.0, 2.2], [9.5, 8.8], [13.0, 6.0]],
            [[4.0, 11.0], [7.5, 9.0], [10.0, 12.5], [13.5, 10.2]],
        ],
        dtype=torch.float64,
    )
    pressure_base = torch.tensor(
        [[0.45, 0.72, 0.65, 0.50], [0.55, 0.60, 0.80, 0.48]],
        dtype=torch.float64,
    )
    width_base = torch.tensor([0.75, 0.62], dtype=torch.float64)

    # Smooth target weighting field to produce nontrivial scalar loss
    H, W = 40, 40
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, H, dtype=torch.float64),
        torch.linspace(0.0, 1.0, W, dtype=torch.float64),
        indexing="ij",
    )
    target = torch.exp(-((xx - 0.55) ** 2 + (yy - 0.42) ** 2) / 0.12)

    def loss_fn(bez: torch.Tensor, press: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        out = render_r0_tile(
            bezier_mm=bez,
            pressure=press,
            width_mm=width,
            tile_origin_mm=(0.0, 0.0),
            tile_size_px=(H, W),
            dpi=64.0,
            samples_per_segment=16,
            cull_to_tile=False,
        )
        return ((out.coverage - target) ** 2).mean()

    err_bez_f64 = _central_fd_relative_error(
        lambda b: loss_fn(b, pressure_base, width_base), bezier_base, eps=1e-6
    )
    err_press_f64 = _central_fd_relative_error(
        lambda p: loss_fn(bezier_base, p, width_base), pressure_base, eps=1e-6
    )
    err_width_f64 = _central_fd_relative_error(
        lambda w: loss_fn(bezier_base, pressure_base, w), width_base, eps=1e-6
    )

    assert err_bez_f64 < 1e-4, f"Float64 bezier FD rel error too high: {err_bez_f64:.6e}"
    assert err_press_f64 < 1e-4, f"Float64 pressure FD rel error too high: {err_press_f64:.6e}"
    assert err_width_f64 < 1e-4, f"Float64 width FD rel error too high: {err_width_f64:.6e}"

    # Also verify float32 practical training precision is strictly < 1%
    bez32 = bezier_base.float()
    press32 = pressure_base.float()
    width32 = width_base.float()
    target32 = target.float()

    def loss_fn32(bez: torch.Tensor, press: torch.Tensor, width: torch.Tensor) -> torch.Tensor:
        out = render_r0_tile(
            bezier_mm=bez,
            pressure=press,
            width_mm=width,
            tile_origin_mm=(0.0, 0.0),
            tile_size_px=(H, W),
            dpi=64.0,
            samples_per_segment=16,
            cull_to_tile=False,
        )
        return ((out.coverage - target32) ** 2).mean()

    err_bez_f32 = _central_fd_relative_error(lambda b: loss_fn32(b, press32, width32), bez32, eps=2e-3)
    err_press_f32 = _central_fd_relative_error(lambda p: loss_fn32(bez32, p, width32), press32, eps=2e-3)
    err_width_f32 = _central_fd_relative_error(lambda w: loss_fn32(bez32, press32, w), width32, eps=2e-3)

    assert err_bez_f32 < 0.01, f"Float32 bezier FD rel error >= 1%: {err_bez_f32:.4%}"
    assert err_press_f32 < 0.01, f"Float32 pressure FD rel error >= 1%: {err_press_f32:.4%}"
    assert err_width_f32 < 0.01, f"Float32 width FD rel error >= 1%: {err_width_f32:.4%}"


def test_r0_motor_ir_wrapper_gradient_flow():
    """Verify render_r0_motor_ir flows clean finite gradients into overrides and material."""
    motor_ir = make_sample_motor_ir(seed=7)
    mat = make_sample_material_posterior(batch_size=1, pen_type=PenType.GEL, as_torch=True)
    mat.ink_rgb_linear.requires_grad_(True)
    bez_var = torch.from_numpy(motor_ir.bezier_mm).clone().requires_grad_(True)
    press_var = torch.from_numpy(motor_ir.pressure).clone().requires_grad_(True)

    out = render_r0_motor_ir(
        motor_ir,
        mat,
        tile_origin_mm=(20.0, 35.0),
        tile_size_px=(64, 96),
        dpi=72.0,
        bezier_mm_override=bez_var,
        pressure_override=press_var,
    )
    loss = out.rgb_linear.mean() + out.coverage.mean()
    loss.backward()

    assert bez_var.grad is not None and torch.isfinite(bez_var.grad).all()
    assert float(bez_var.grad.abs().sum().item()) > 0.0
    assert press_var.grad is not None and float(press_var.grad.abs().sum().item()) > 0.0
    assert mat.ink_rgb_linear.grad is not None and float(mat.ink_rgb_linear.grad.abs().sum().item()) > 0.0


# ---------------------------------------------------------------------------
# 2. Sampling, Curvature, Monotonic Time Warp, and Derived Velocity
# ---------------------------------------------------------------------------

def test_sampling_monotonic_time_warp_and_derived_velocity():
    """Monotonic t(s) MUST have dt/ds > 0 even on adversarial inputs, and velocity v(s)
    must satisfy the exact arc-length chain rule integral int ||v(s)|| dt(s) == L.
    """
    # Quarter-circle cubic Bézier of radius R=10 mm: k = 4*(sqrt(2)-1)/3 * R
    R = 10.0
    k = 0.5522847498 * R
    bez = torch.tensor([[[0.0, R], [k, R], [R, k], [R, 0.0]]], dtype=torch.float64)
    s = torch.linspace(0.005, 0.995, 100, dtype=torch.float64)

    pos, d1, _d2, speed_s, tangent, normal, signed_curv = eval_cubic_bezier(bez, s)
    # Unit tangent & orthogonal normal
    assert torch.allclose(torch.linalg.norm(tangent, dim=-1), torch.ones_like(speed_s), atol=1e-6)
    assert torch.allclose((tangent * normal).sum(dim=-1), torch.zeros_like(speed_s), atol=1e-6)
    # Quarter circle curvature magnitude ~ 1 / R = 0.1 mm^-1
    mean_curv = float(signed_curv.abs().mean().item())
    assert abs(mean_curv - 1.0 / R) < 0.005

    # Test identity, ease-in-out, all-zeros, and non-monotonic time_warp inputs
    warps = torch.tensor(
        [
            [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0],
            [0.0, 0.12, 0.88, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.8, 0.2, 0.9, 0.1],
        ],
        dtype=torch.float64,
    )
    t_norm, dt_ds = evaluate_time_warp(warps, s)
    assert torch.all(dt_ds > 0.0), "dt/ds must be strictly positive everywhere"
    assert torch.all(t_norm[:, 1:] > t_norm[:, :-1]), "t(s) must be strictly monotonic"

    # Chain-rule consistency: int_0^1 ||v(s)|| * T * t'(s) ds == arc length L
    dur_ms = torch.tensor([200.0], dtype=torch.float64)
    _, dt_ds_ease = evaluate_time_warp(warps[1:2], s)
    _v_vec, v_speed = derive_physical_velocity(d1, speed_s, dur_ms, dt_ds_ease)

    # Integral of speed * dt_phys == arc length = pi * R / 2
    ds = 1.0 / len(s)
    arc_from_vel = float((v_speed * (dur_ms.unsqueeze(-1) * 1e-3 * dt_ds_ease) * ds).sum().item())
    exact_quarter_arc = 0.5 * np.pi * R
    assert abs(arc_from_vel - exact_quarter_arc) / exact_quarter_arc < 0.01

    # Doubling duration halves velocity everywhere
    _, v_speed_2x = derive_physical_velocity(d1, speed_s, dur_ms * 2.0, dt_ds_ease)
    assert torch.allclose(v_speed_2x, 0.5 * v_speed, rtol=1e-5)


# ---------------------------------------------------------------------------
# 3. Resampling Invariance of R1 Deposition (< 2% change on 2x denser sampling!)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("pen_type", [PenType.GEL, PenType.BALLPOINT, PenType.FOUNTAIN, PenType.PENCIL])
def test_r1_resampling_invariance_under_2pct(pen_type: PenType):
    """2x denser quadrature AND 2x de Casteljau Bézier subdivision MUST change total
    R1 optical density by < 2% for EVERY pen type.
    """
    curve = np.array([[4.0, 6.0], [10.0, 2.0], [16.0, 14.0], [22.0, 8.0]], dtype=np.float32)
    motor_1x = _make_motor_ir_from_segments(
        [curve],
        stroke_ids=[0],
        durations_ms=[220.0],
        pressures=[np.array([0.45, 0.72, 0.68, 0.50], dtype=np.float32)],
        tilts=[np.array([[0.25, -0.15]] * 4, dtype=np.float32)],
        nib_angles=[np.full((4,), 0.65, dtype=np.float32)],
    )
    motor_2x = _subdivide_motor_ir_2x(motor_1x)
    mat = _make_material(pen_type, ink_rgb_linear=(0.04, 0.06, 0.14))

    # (A) 2x denser quadrature sampling on the same Bézier
    out_q1 = render_r1_motor_ir_tile(
        motor_1x, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(120, 160), dpi=150.0,
        samples_per_segment=20, seed=42,
    )
    out_q2 = render_r1_motor_ir_tile(
        motor_1x, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(120, 160), dpi=150.0,
        samples_per_segment=40, seed=42,
    )
    od_q1 = float(out_q1.density.sum().item())
    od_q2 = float(out_q2.density.sum().item())
    assert od_q1 > 10.0, "Expected non-trivial deposited optical density"
    rel_diff_q = abs(od_q2 - od_q1) / od_q1
    assert rel_diff_q < 0.02, f"{pen_type.name} 2x quadrature rel diff {rel_diff_q:.4%} >= 2%"

    # (B) 2x denser Bézier segment subdivision via de Casteljau
    out_b2 = render_r1_motor_ir_tile(
        motor_2x, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(120, 160), dpi=150.0,
        samples_per_segment=20, seed=42,
    )
    od_b2 = float(out_b2.density.sum().item())
    rel_diff_b = abs(od_b2 - od_q1) / od_q1
    assert rel_diff_b < 0.02, f"{pen_type.name} 2x Bezier split rel diff {rel_diff_b:.4%} >= 2%"


# ---------------------------------------------------------------------------
# 4. Zero Ink on AIR_MOVE / LIFT
# ---------------------------------------------------------------------------

def test_zero_ink_on_air_move_and_lift():
    """LIFT and AIR_MOVE operations MUST deposit strictly ZERO ink across R0, R1, and R2,
    even if adversarial non-zero pressure values are present.
    """
    seg1 = np.array([[3.0, 5.0], [8.0, 5.0], [13.0, 10.0], [18.0, 10.0]], dtype=np.float32)
    seg2 = np.array([[18.0, 10.0], [14.0, 15.0], [8.0, 15.0], [4.0, 12.0]], dtype=np.float32)

    pen_up_ir = _make_motor_ir_from_segments(
        [seg1, seg2],
        ops=[Operation.LIFT, Operation.AIR_MOVE],
        pressures=[np.full((4,), 0.95, dtype=np.float32), np.full((4,), 0.90, dtype=np.float32)],
    )
    mat = _make_material(PenType.GEL, ink_rgb_linear=(0.02, 0.02, 0.02))
    bg = (0.96, 0.95, 0.93)

    # R0 check
    r0_out = render_r0_motor_ir(
        pen_up_ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(80, 80), dpi=100.0,
        background_rgb_linear=bg,
    )
    assert float(r0_out.coverage.max().item()) == 0.0
    assert float(r0_out.density.max().item()) == 0.0

    # R1 check
    r1_out = render_r1_motor_ir_tile(
        pen_up_ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(80, 80), dpi=100.0,
        paper_rgb_linear=bg,
    )
    assert float(r1_out.density.max().item()) == 0.0
    assert float(r1_out.alpha.max().item()) == 0.0
    bg_t = torch.tensor(bg).view(3, 1, 1).expand_as(r1_out.rgb_linear)
    assert torch.allclose(r1_out.rgb_linear, bg_t, atol=1e-6)

    # Adding AIR_MOVE/LIFT segments next to a DRAW segment must leave ink unchanged
    draw_only = _make_motor_ir_from_segments([seg1], ops=[Operation.DRAW], stroke_ids=[0])
    draw_plus_air = _make_motor_ir_from_segments(
        [seg1, seg2, seg2],
        ops=[Operation.DRAW, Operation.LIFT, Operation.AIR_MOVE],
        stroke_ids=[0, 1, 2],
    )
    r1_a = render_r1_motor_ir_tile(draw_only, mat, tile_size_px=(80, 80), dpi=100.0, seed=42)
    r1_b = render_r1_motor_ir_tile(draw_plus_air, mat, tile_size_px=(80, 80), dpi=100.0, seed=42)
    assert torch.allclose(r1_a.density, r1_b.density, atol=1e-6)


# ---------------------------------------------------------------------------
# 5. Distinct Measurable Physical Signatures Across All 4 Pen Types
# ---------------------------------------------------------------------------

def test_four_pen_types_distinct_physical_signatures():
    """Prove all 4 instrument models (gel, ballpoint, fountain, pencil) exhibit distinct
    measurable physical signatures matching their physics models.
    """
    # Shared fixture: horizontal stroke + vertical stroke + sharp corner turn
    horiz = np.array([[4.0, 7.0], [9.0, 7.0], [14.0, 7.0], [19.0, 7.0]], dtype=np.float32)
    vert = np.array([[11.5, 11.0], [11.5, 15.0], [11.5, 19.0], [11.5, 23.0]], dtype=np.float32)
    corner = np.array([[22.0, 6.0], [28.0, 6.0], [28.0, 6.2], [22.0, 14.0]], dtype=np.float32)

    motor_ir = _make_motor_ir_from_segments(
        [horiz, vert, corner],
        stroke_ids=[0, 1, 2],
        durations_ms=[180.0, 180.0, 180.0],
        pressures=[np.full((4,), 0.55, dtype=np.float32)] * 3,
        tilts=[np.full((4, 2), [0.35, 0.0], dtype=np.float32)] * 3,
        nib_angles=[np.full((4,), 0.0, dtype=np.float32)] * 3,  # broad axis along X -> vertical stroke wide, horiz thin!
    )

    outputs = {}
    for pen in (PenType.GEL, PenType.BALLPOINT, PenType.FOUNTAIN, PenType.PENCIL):
        mat = _make_material(pen, ink_rgb_linear=(0.03, 0.03, 0.04))
        outputs[pen] = render_r1_motor_ir_tile(
            motor_ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(180, 210), dpi=180.0, seed=42
        )

    # (a) All 6 pairs of pen types produce measurably distinct density fields
    pens = list(outputs.keys())
    for i in range(len(pens)):
        for j in range(i + 1, len(pens)):
            d_i = outputs[pens[i]].density
            d_j = outputs[pens[j]].density
            rel_l2 = float(torch.linalg.norm(d_i - d_j).item() / (torch.linalg.norm(d_i).item() + 1e-6))
            assert rel_l2 > 0.15, f"{pens[i].name} vs {pens[j].name} too similar (rel L2={rel_l2:.3f})"

    # (b) Gel vs Ballpoint: Gel has denser core at medium pressure
    gel_peak = float(outputs[PenType.GEL].density.quantile(0.995).item())
    bp_peak = float(outputs[PenType.BALLPOINT].density.quantile(0.995).item())
    assert gel_peak > bp_peak * 1.35, f"Expected denser gel ({gel_peak:.3f}) > ballpoint ({bp_peak:.3f})"

    # (c) Gel start/end pooling vs Pencil zero liquid pooling on a uniform straight stroke
    straight = _make_motor_ir_from_segments(
        [np.array([[4.0, 10.0], [10.0, 10.0], [16.0, 10.0], [22.0, 10.0]], dtype=np.float32)],
        stroke_ids=[0],
        durations_ms=[220.0],
        pressures=[np.full((4,), 0.55, dtype=np.float32)],
        tilts=[np.zeros((4, 2), dtype=np.float32)],
    )
    gel_str = render_r1_motor_ir_tile(
        straight, _make_material(PenType.GEL), tile_origin_mm=(0.0, 5.0), tile_size_px=(80, 200), dpi=200.0, seed=42
    ).density
    pen_str = render_r1_motor_ir_tile(
        straight, _make_material(PenType.PENCIL), tile_origin_mm=(0.0, 5.0), tile_size_px=(80, 200), dpi=200.0, seed=42
    ).density
    fp_str = render_r1_motor_ir_tile(
        straight, _make_material(PenType.FOUNTAIN), tile_origin_mm=(0.0, 5.0), tile_size_px=(80, 200), dpi=200.0, seed=42
    ).density

    # Center row y=10mm -> row index ~39; stroke spans x=4..22mm -> cols ~31..173
    cy = 39
    gel_start = float(gel_str[cy - 2 : cy + 3, 32:38].mean().item())
    gel_mid = float(gel_str[cy - 2 : cy + 3, 92:112].mean().item())
    gel_end = float(gel_str[cy - 2 : cy + 3, 166:172].mean().item())
    assert gel_start > gel_mid * 1.12 and gel_end > gel_mid * 1.12, (
        f"Gel pen must show start/end pooling: start={gel_start:.3f}, mid={gel_mid:.3f}, end={gel_end:.3f}"
    )

    # Fountain pen end-stroke shading: end darker than mid-stroke!
    fp_mid = float(fp_str[cy - 2 : cy + 3, 85:115].mean().item())
    fp_end = float(fp_str[cy - 2 : cy + 3, 164:172].mean().item())
    assert fp_end > fp_mid * 1.25, f"Fountain pen must show end-stroke shading: mid={fp_mid:.3f}, end={fp_end:.3f}"

    # Pencil MUST have ZERO liquid pooling (end not pooled higher than mid!) AND higher tooth variance!
    pen_mid_line = pen_str[cy, 75:130]
    gel_mid_line = gel_str[cy, 75:130]
    pen_end_val = float(pen_str[cy - 1 : cy + 2, 166:172].mean().item())
    pen_mid_val = float(pen_str[cy - 1 : cy + 2, 75:130].mean().item())
    assert pen_end_val <= pen_mid_val * 1.08, (
        f"Pencil must have zero liquid pooling: end={pen_end_val:.3f} vs mid={pen_mid_val:.3f}"
    )
    # Interior micro-roughness tooth variance along centerline much higher for pencil than smooth gel
    gel_cv = float(gel_mid_line.std().item() / (gel_mid_line.mean().item() + 1e-6))
    pen_cv = float(pen_mid_line.std().item() / (pen_mid_line.mean().item() + 1e-6))
    assert pen_cv > gel_cv * 3.0, f"Pencil tooth texture CV ({pen_cv:.3f}) should >> gel ({gel_cv:.3f})"

    # (d) Fountain pen strong nib-angle anisotropy: vertical stroke width >> horizontal stroke width when nib_angle=0
    fp_dens = outputs[PenType.FOUNTAIN].density
    # Horizontal stroke around y=7mm -> row ~50, sample cross-section along Y at x=11.5mm (col ~81)
    h_cross = fp_dens[35:65, 81]
    h_eff_w = float(h_cross.sum().item() / (h_cross.max().item() + 1e-6))
    h_width_px = float((h_cross > 0.25 * h_cross.max()).sum().item())
    # Vertical stroke around x=11.5mm -> col ~81, sample cross-section along X at y=17mm (row ~120)
    v_cross = fp_dens[120, 65:98]
    v_eff_w = float(v_cross.sum().item() / (v_cross.max().item() + 1e-6))
    v_width_px = float((v_cross > 0.25 * v_cross.max()).sum().item())
    assert v_eff_w >= h_eff_w * 2.0 and v_width_px >= h_width_px * 1.8, (
        f"Fountain nib anisotropy too weak: vert eff={v_eff_w:.2f}px ({v_width_px}px) "
        f"vs horiz eff={h_eff_w:.2f}px ({h_width_px}px)"
    )

    # (e) Gel high-speed railroading: fast light stroke develops centerline trough
    fast_ir = _make_motor_ir_from_segments(
        [np.array([[2.0, 10.0], [10.0, 10.0], [18.0, 10.0], [26.0, 10.0]], dtype=np.float32)],
        durations_ms=[90.0],  # ~266 mm/s very fast stroke
        pressures=[np.full((4,), 0.25, dtype=np.float32)],
    )
    slow_ir = _make_motor_ir_from_segments(
        [np.array([[2.0, 10.0], [10.0, 10.0], [18.0, 10.0], [26.0, 10.0]], dtype=np.float32)],
        durations_ms=[900.0],  # ~26 mm/s slow stroke
        pressures=[np.full((4,), 0.25, dtype=np.float32)],
    )
    fast_d = render_r1_motor_ir_tile(
        fast_ir, _make_material(PenType.GEL), tile_origin_mm=(0.0, 6.0), tile_size_px=(80, 180), dpi=254.0, seed=42
    ).density
    slow_d = render_r1_motor_ir_tile(
        slow_ir, _make_material(PenType.GEL), tile_origin_mm=(0.0, 6.0), tile_size_px=(80, 180), dpi=254.0, seed=42
    ).density
    # On fast stroke, centerline relative to flanking rails dips compared to slow stroke
    fast_prof = fast_d[:, 70:110].mean(dim=1)
    slow_prof = slow_d[:, 70:110].mean(dim=1)
    peak_idx = int(slow_prof.argmax().item())
    fast_center_ratio = float(fast_prof[peak_idx].item() / (fast_prof.max().item() + 1e-6))
    slow_center_ratio = float(slow_prof[peak_idx].item() / (slow_prof.max().item() + 1e-6))
    assert fast_center_ratio < slow_center_ratio, (
        f"Expected gel railroading center dip on fast stroke ({fast_center_ratio:.3f} vs {slow_center_ratio:.3f})"
    )

    # (f) Ballpoint strong pressure sensitivity vs gel
    light_ir = _make_motor_ir_from_segments(
        [np.array([[4.0, 10.0], [10.0, 10.0], [16.0, 10.0], [22.0, 10.0]], dtype=np.float32)],
        pressures=[np.full((4,), 0.20, dtype=np.float32)],
    )
    heavy_ir = _make_motor_ir_from_segments(
        [np.array([[4.0, 10.0], [10.0, 10.0], [16.0, 10.0], [22.0, 10.0]], dtype=np.float32)],
        pressures=[np.full((4,), 0.90, dtype=np.float32)],
    )
    bp_light = render_r1_motor_ir_tile(light_ir, _make_material(PenType.BALLPOINT), tile_origin_mm=(0.0, 5.0), tile_size_px=(64, 160), dpi=150.0).density.sum().item()
    bp_heavy = render_r1_motor_ir_tile(heavy_ir, _make_material(PenType.BALLPOINT), tile_origin_mm=(0.0, 5.0), tile_size_px=(64, 160), dpi=150.0).density.sum().item()
    gel_light = render_r1_motor_ir_tile(light_ir, _make_material(PenType.GEL), tile_origin_mm=(0.0, 5.0), tile_size_px=(64, 160), dpi=150.0).density.sum().item()
    gel_heavy = render_r1_motor_ir_tile(heavy_ir, _make_material(PenType.GEL), tile_origin_mm=(0.0, 5.0), tile_size_px=(64, 160), dpi=150.0).density.sum().item()
    assert (bp_heavy / (bp_light + 1e-6)) > (gel_heavy / (gel_light + 1e-6)) * 1.5

    # (g) Pencil tilt directional shading widens stroke significantly
    upright_ir = _make_motor_ir_from_segments(
        [np.array([[4.0, 10.0], [10.0, 10.0], [16.0, 10.0], [22.0, 10.0]], dtype=np.float32)],
        tilts=[np.full((4, 2), [0.0, 0.0], dtype=np.float32)],
    )
    tilted_ir = _make_motor_ir_from_segments(
        [np.array([[4.0, 10.0], [10.0, 10.0], [16.0, 10.0], [22.0, 10.0]], dtype=np.float32)],
        tilts=[np.full((4, 2), [0.0, 0.95], dtype=np.float32)],  # tilted perpendicular to stroke
    )
    p_up = render_r1_motor_ir_tile(upright_ir, _make_material(PenType.PENCIL), tile_origin_mm=(0.0, 5.0), tile_size_px=(80, 160), dpi=160.0).density
    p_tilt = render_r1_motor_ir_tile(tilted_ir, _make_material(PenType.PENCIL), tile_origin_mm=(0.0, 5.0), tile_size_px=(80, 160), dpi=160.0).density
    w_up = float((p_up[:, 60:100].mean(dim=1) > 0.05).sum().item())
    w_tilt = float((p_tilt[:, 60:100].mean(dim=1) > 0.05).sum().item())
    assert w_tilt > w_up * 1.5, f"Tilted pencil shading should widen stroke ({w_tilt} vs {w_up})"


# ---------------------------------------------------------------------------
# 6. Arbitrary Linear-RGB Color Generalization & Beer-Lambert Intersection Physics
# ---------------------------------------------------------------------------

def test_arbitrary_colors_and_beer_lambert_intersection_and_grid():
    """Verify black, blue-black, red, and green inks, nonlinear intersection darkening,
    and physical Beer-Lambert blending over printed grid lines.
    """
    # Two crossing strokes intersecting at (10, 10) mm
    s1 = np.array([[4.0, 10.0], [8.0, 10.0], [12.0, 10.0], [16.0, 10.0]], dtype=np.float32)
    s2 = np.array([[10.0, 4.0], [10.0, 8.0], [10.0, 12.0], [10.0, 16.0]], dtype=np.float32)
    cross_ir = _make_motor_ir_from_segments([s1, s2], stroke_ids=[0, 1])

    colors = {
        "black": (0.03, 0.03, 0.035),
        "blue_black": (0.04, 0.09, 0.30),
        "red": (0.72, 0.05, 0.05),
        "green": (0.06, 0.48, 0.12),
    }

    rendered_rgb = {}
    for name, rgb in colors.items():
        mat = _make_material(PenType.FOUNTAIN, ink_rgb_linear=rgb)
        out = render_r1_motor_ir_tile(
            cross_ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(120, 120), dpi=152.4, seed=42
        )
        # Sample single-stroke core away from intersection (e.g., around x=7mm, y=10mm -> col 42, row 60)
        core_mask = out.density > 0.4
        assert int(core_mask.sum().item()) > 50
        mean_ink_rgb = out.rgb_linear[:, core_mask].mean(dim=1)
        rendered_rgb[name] = mean_ink_rgb

    # Exact chromatic signatures in linear RGB
    r_red = rendered_rgb["red"]
    assert r_red[0] > r_red[1] * 2.5 and r_red[0] > r_red[2] * 2.5
    r_green = rendered_rgb["green"]
    assert r_green[1] > r_green[0] * 2.0 and r_green[1] > r_green[2] * 1.4
    r_bb = rendered_rgb["blue_black"]
    assert r_bb[2] > r_bb[1] and r_bb[2] > r_bb[0] * 1.4
    r_blk = rendered_rgb["black"]
    assert float(r_blk.max().item()) < 0.25 and abs(float(r_blk[0] - r_blk[1])) < 0.05

    # Nonlinear darkening at intersection + physical blending over a printed grid line
    paper_with_grid = torch.full((3, 120, 120), 0.96, dtype=torch.float32)
    paper_with_grid[:, :, 38:42] = 0.55  # printed vertical grey grid line at col 40

    mat_blue = _make_material(PenType.FOUNTAIN, ink_rgb_linear=(0.08, 0.16, 0.45))
    out_grid = render_r1_motor_ir_tile(
        cross_ir, mat_blue, tile_origin_mm=(0.0, 0.0), tile_size_px=(120, 120), dpi=152.4,
        paper_rgb_linear=paper_with_grid, seed=42,
    )
    # Intersection (row 60, col 60) MUST be darker than single stroke on white (row 60, col 46)
    luma_cross = float(out_grid.rgb_linear[:, 59:62, 59:62].mean().item())
    luma_single = float(out_grid.rgb_linear[:, 59:62, 45:48].mean().item())
    assert luma_cross < luma_single * 0.72, (
        f"Expected nonlinear intersection darkening: cross={luma_cross:.3f} vs single={luma_single:.3f}"
    )

    # Ink over printed grey grid line (row 60, col 40) MUST darken below both plain grid and ink-over-paper
    luma_ink_grid = float(out_grid.rgb_linear[:, 60, 40].mean().item())
    assert luma_ink_grid < min(0.55, luma_single)


# ---------------------------------------------------------------------------
# 7. Tier R2: Kubelka-Munk Exact Limit, Opaque Hiding, Relief Normals, Specular
# ---------------------------------------------------------------------------

def test_r2_kubelka_munk_relief_and_specular():
    """Verify finite-layer KM matches Beer-Lambert at S=0, exhibits opaque hiding at high
    opacity, produces valid perturbed indentation normals, and shows material-dependent gloss.
    """
    H, W = 32, 32
    density = torch.linspace(0.0, 2.5, H * W).view(H, W)
    substrate = torch.full((3, H, W), 0.95)
    substrate[:, :, :16] = 0.15  # dark printed stripe on left half

    ink_red = torch.tensor([0.75, 0.08, 0.08])
    k_bl = -torch.log(ink_red)

    # Exact Beer-Lambert limit when opacity == 0 (S == 0)
    K0, S0 = kubelka_munk_ks_from_color(ink_red, k_bl, opacity=0.0)
    r_km_trans = kubelka_munk_reflectance(density, substrate, K0, S0)
    r_bl = beer_lambert_composite(density, substrate, k_bl, pencil_weight=0.0)
    assert torch.allclose(r_km_trans, r_bl, atol=1e-5)

    # Zero density yields exact substrate
    r_zero = kubelka_munk_reflectance(torch.zeros_like(density), substrate, K0 + 0.5, S0 + 1.5)
    assert torch.allclose(r_zero, substrate, atol=1e-5)

    # Opaque red pigment hides dark substrate much better than transparent Beer-Lambert!
    Ko, So = kubelka_munk_ks_from_color(ink_red, k_bl, opacity=0.95)
    r_km_opaque = kubelka_munk_reflectance(density, substrate, Ko, So)
    # At thick density over dark substrate (bottom-left), opaque red > transparent red!
    assert float(r_km_opaque[0, -1, 0].item()) > float(r_bl[0, -1, 0].item()) * 3.0

    # Normal map & material-dependent specular sheen via apply_r2_tile
    seg = _make_motor_ir_from_segments(
        [np.array([[3.0, 8.0], [7.0, 8.0], [11.0, 8.0], [15.0, 8.0]], dtype=np.float32)],
        pressures=[np.full((4,), 0.85, dtype=np.float32)],
    )
    x_mm, y_mm, px_mm = make_tile_grid_mm((0.0, 0.0), (80, 96), 150.0)
    sampled = sample_motor_ir(seg)
    paper = torch.full((3, 80, 96), 0.96)

    mat_gel = _make_material(PenType.GEL, ink_rgb_linear=(0.03, 0.03, 0.04))
    mat_fp = _make_material(PenType.FOUNTAIN, ink_rgb_linear=(0.03, 0.03, 0.04))

    r1_gel = render_r1_tile(sampled, mat_gel, x_mm, y_mm, pixel_size_mm=px_mm, paper_rgb_linear=paper, seed=42)
    r2_gel = apply_r2_tile(
        r1_gel, paper, mat_gel, pixel_size_mm=px_mm,
        light_dir=(-0.1, -0.1, 0.99), view_dir=(0.1, 0.1, 0.99),
    )
    r1_fp = render_r1_tile(sampled, mat_fp, x_mm, y_mm, pixel_size_mm=px_mm, paper_rgb_linear=paper, seed=42)
    r2_fp = apply_r2_tile(
        r1_fp, paper, mat_fp, pixel_size_mm=px_mm,
        light_dir=(-0.1, -0.1, 0.99), view_dir=(0.1, 0.1, 0.99),
    )

    # Unit normals everywhere, perturbed along indented stroke
    n_len = torch.linalg.norm(r2_gel.normal_map, dim=0)
    assert torch.allclose(n_len, torch.ones_like(n_len), atol=1e-5)
    assert float(r2_gel.normal_map[:2].abs().max().item()) > 0.02

    # Gel glossy sheen > fountain matte sheen along stroke
    stroke_mask = r1_gel.density > 0.3
    gel_spec = float(r2_gel.specular_map[:, stroke_mask].mean().item())
    fp_spec = float(r2_fp.specular_map[:, stroke_mask].mean().item())
    assert gel_spec > fp_spec * 2.0


# ---------------------------------------------------------------------------
# 8. Dual Output Modes ("print" PDF + "photo" PNG), Tiled Seamlessness, Counterfactual
# ---------------------------------------------------------------------------

def test_tiled_compositor_is_seamless():
    """Verify multi-tile rendering matches single-tile rendering with zero tile-seam artifacts."""
    seg = _make_motor_ir_from_segments(
        [np.array([[2.0, 5.0], [10.0, 12.0], [18.0, 8.0], [26.0, 18.0]], dtype=np.float32)],
        page_size_mm=(30.0, 24.0),
    )
    mat = _make_material(PenType.PENCIL, ink_rgb_linear=(0.05, 0.05, 0.06))
    c_single = composite_page_tiled(seg, mat, dpi=120, seed=77, tier="r1", tile_size_px=512)
    c_tiled = composite_page_tiled(seg, mat, dpi=120, seed=77, tier="r1", tile_size_px=48)
    assert c_tiled.tiles_rendered > 1
    assert torch.allclose(c_single.density, c_tiled.density, atol=1e-5)
    assert torch.allclose(c_single.rgb_linear, c_tiled.rgb_linear, atol=1e-5)


def test_print_mode_pdf_and_photo_mode_png(tmp_path: Path):
    """End-to-end test of public `render(...)` API in both 'print' (PDF) and 'photo' (PNG) modes."""
    motor_ir = make_sample_motor_ir(seed=42)
    mat_blue = make_sample_material_posterior(
        batch_size=1, pen_type=PenType.FOUNTAIN, ink_rgb_linear=(0.04, 0.09, 0.28)
    )

    # Synthetic printed lab-report template with horizontal rules and table border
    tmpl = np.full((594, 420, 3), 248, dtype=np.uint8)
    tmpl[180:183, 40:380, :] = 120   # printed divider line
    tmpl[210:260, 40:280, :] = np.minimum(tmpl[210:260, 40:280, :], 235)
    tmpl[210:212, 40:280, :] = 90    # printed table top border
    tmpl[258:260, 40:280, :] = 90    # printed table bottom border

    # (A) Print mode -> exact-mm PDF (A4: 210 x 297 mm)
    pdf_path = tmp_path / "lab_report_print.pdf"
    res_print = render(
        motor_ir,
        mat_blue,
        template=tmpl,
        mode="print",
        dpi=100,
        seed=42,
        page_size_mm=(210.0, 297.0),
        output_path=pdf_path,
    )
    assert res_print.mode == "print"
    assert res_print.pdf_bytes is not None
    assert res_print.pdf_bytes.startswith(b"%PDF-1.4")
    assert b"%%EOF" in res_print.pdf_bytes[-64:]
    assert pdf_path.exists() and pdf_path.stat().st_size > 1000
    assert res_print.metadata["tiles_skipped"] > 0

    w_mm, h_mm = read_pdf_page_size_mm(pdf_path)
    assert abs(w_mm - 210.0) < 0.05 and abs(h_mm - 297.0) < 0.05

    # Also verify custom non-A4 page size (A5: 148 x 210 mm)
    res_a5 = render(motor_ir, mat_blue, mode="print", dpi=72, seed=42, page_size_mm=(148.0, 210.0))
    w_a5, h_a5 = read_pdf_page_size_mm(res_a5.pdf_bytes)
    assert abs(w_a5 - 148.0) < 0.05 and abs(h_a5 - 210.0) < 0.05

    # (B) Photo mode -> unified photographed PNG with camera optics & illumination gradient
    png_path = tmp_path / "lab_report_photo.png"
    res_photo_1 = render(
        motor_ir,
        mat_blue,
        template=tmpl,
        mode="photo",
        dpi=100,
        seed=42,
        page_size_mm=(210.0, 297.0),
        output_path=png_path,
    )
    assert res_photo_1.mode == "photo"
    assert res_photo_1.pdf_bytes is None
    assert png_path.exists()
    decoded = Image.open(io.BytesIO(res_photo_1.png_bytes))
    assert decoded.mode == "RGB"
    assert decoded.size == res_photo_1.image.size

    # Determinism with identical seed
    res_photo_1_repeat = render(
        motor_ir, mat_blue, template=tmpl, mode="photo", dpi=100, seed=42, page_size_mm=(210.0, 297.0)
    )
    assert np.array_equal(res_photo_1.image_uint8, res_photo_1_repeat.image_uint8)

    # Distinct camera/lighting variation with different seed
    res_photo_2 = render(
        motor_ir, mat_blue, template=tmpl, mode="photo", dpi=100, seed=99, page_size_mm=(210.0, 297.0)
    )
    assert not np.array_equal(res_photo_1.image_uint8, res_photo_2.image_uint8)

    # Photo differs meaningfully from flat print (illumination gradient, curl, noise, JPEG)
    mean_abs_diff = float(np.abs(res_photo_1.image_uint8.astype(np.float32) - res_print.image_uint8.astype(np.float32)).mean())
    assert mean_abs_diff > 3.0


def test_counterfactual_rerendering_and_differentiable_tiles():
    """Verify `render_counterfactual` (E05 evaluation) and `render_counterfactual_tiles` (autograd)."""
    seg = _make_motor_ir_from_segments(
        [np.array([[4.0, 8.0], [10.0, 4.0], [16.0, 12.0], [22.0, 8.0]], dtype=np.float32)],
        page_size_mm=(28.0, 20.0),
    )
    mats = [
        _make_material(PenType.GEL, (0.03, 0.03, 0.04)),
        _make_material(PenType.BALLPOINT, (0.04, 0.09, 0.30)),
        _make_material(PenType.FOUNTAIN, (0.72, 0.06, 0.06)),
        _make_material(PenType.PENCIL, (0.06, 0.45, 0.12)),
    ]
    results = render_counterfactual(seg, mats, seeds=[10, 20, 30, 40], mode="photo", dpi=120)
    assert len(results) == 4
    for i in range(4):
        for j in range(i + 1, 4):
            diff = float(np.abs(results[i].image_uint8.astype(np.float32) - results[j].image_uint8.astype(np.float32)).mean())
            assert diff > 2.0

    # Differentiable tile counterfactual helper for E05 training
    m_grad = _make_material(PenType.GEL, (0.05, 0.10, 0.30), as_torch=True)
    m_grad.pen_logits.requires_grad_(True)
    m_grad.ink_rgb_linear.requires_grad_(True)
    m_grad.params.requires_grad_(True)

    tiles = render_counterfactual_tiles(
        seg,
        [m_grad],
        tile_origin_mm=(0.0, 0.0),
        tile_size_px=(48, 64),
        dpi=72.0,
        apply_camera=True,
        apply_jpeg=False,
    )
    assert tiles.shape == (1, 3, 48, 64)
    loss = tiles.mean()
    loss.backward()
    assert m_grad.ink_rgb_linear.grad is not None and float(m_grad.ink_rgb_linear.grad.abs().sum().item()) > 0.0
    assert m_grad.pen_logits.grad is not None and torch.isfinite(m_grad.pen_logits.grad).all()
    assert m_grad.params.grad is not None and float(m_grad.params.grad.abs().sum().item()) > 0.0


def test_crisp_gel_fountain_ink_contrast_and_pen_tip_cues():
    """Verify #21 visual realism fixes: crisp high-contrast black/blue-black/red gel cores
    (black core linear reflectance <= 0.12), steep super-Gaussian edges, and visible 笔锋/顿笔 taper.
    """
    # Fast-exit straight stroke to measure core contrast, edge crispness, and exit 笔锋 taper
    stroke = _make_motor_ir_from_segments(
        [np.array([[4.0, 10.0], [10.0, 10.0], [16.0, 10.0], [22.0, 10.0]], dtype=np.float32)],
        stroke_ids=[0],
        durations_ms=[160.0],
        pressures=[np.array([0.65, 0.65, 0.55, 0.25], dtype=np.float32)],
        tilts=[np.zeros((4, 2), dtype=np.float32)],
    )

    # 1. Black gel pen core linear reflectance MUST be <= 0.12 (crisp dark ink, not washed gray!)
    mat_black = _make_material(PenType.GEL, ink_rgb_linear=(0.03, 0.03, 0.035))
    out_blk = render_r1_motor_ir_tile(
        stroke, mat_black, tile_origin_mm=(0.0, 5.0), tile_size_px=(100, 240), dpi=254.0, seed=42
    )
    cy = int(out_blk.density[:, 120].argmax().item())
    core_lin_black = float(out_blk.rgb_linear[:, cy, 90:150].mean().item())
    assert core_lin_black <= 0.12, f"Black gel core reflectance too washed out: {core_lin_black:.4f}"

    # 2. Steep crisp edge: ink transitions from dark core (< 0.20) to near-paper (> 0.80) within <= 2.5 px at 254 DPI
    cross_luma = out_blk.rgb_linear[:, :, 120].mean(dim=0)
    mid_band_px = int(((cross_luma > 0.20) & (cross_luma < 0.80)).sum().item())
    # Both sides combined should be <= 5 px (<= 2.5 px per side -> crisp ~1 px transition!)
    assert mid_band_px <= 5, f"Gel stroke edge too blurry: {mid_band_px} transition pixels across both edges"

    # 3. Visible 笔锋 exit taper: fast lifting exit (near x=21.3mm) markedly narrower than mid-stroke (x=12.0mm).
    # Measure at 508 DPI (0.05 mm/px) so the slender ~0.25 mm -> ~0.11 mm exit taper is resolved
    # cleanly above the 2-pixel Nyquist parity floor.
    out_taper = render_r1_motor_ir_tile(
        stroke, mat_black, tile_origin_mm=(0.0, 5.0), tile_size_px=(200, 480), dpi=508.0, seed=42
    )
    mid_prof = out_taper.density[:, 240]
    exit_prof = out_taper.density[:, 426]
    mid_w = float(mid_prof.sum().item() / (mid_prof.max().item() + 1e-6)) * (25.4 / 508.0)
    exit_w = float(exit_prof.sum().item() / (exit_prof.max().item() + 1e-6)) * (25.4 / 508.0)
    assert exit_w < mid_w * 0.70, f"Expected clean tapered exit width (exit={exit_w:.3f}mm < 0.70*mid={mid_w:.3f}mm)"

    # 4. Vibrant blue-black & red cores remain rich and clearly chromatic
    mat_navy = _make_material(PenType.GEL, ink_rgb_linear=(0.04, 0.09, 0.28))
    out_navy = render_r1_motor_ir_tile(
        stroke, mat_navy, tile_origin_mm=(0.0, 5.0), tile_size_px=(100, 240), dpi=254.0, seed=42
    )
    navy_core = out_navy.rgb_linear[:, cy, 90:150].mean(dim=1)
    assert float(navy_core[2].item()) > float(navy_core[0].item()) * 3.0 and float(navy_core.mean().item()) < 0.15

    mat_red = _make_material(PenType.GEL, ink_rgb_linear=(0.72, 0.05, 0.05))
    out_red = render_r1_motor_ir_tile(
        stroke, mat_red, tile_origin_mm=(0.0, 5.0), tile_size_px=(100, 240), dpi=254.0, seed=42
    )
    red_core = out_red.rgb_linear[:, cy, 90:150].mean(dim=1)
    assert float(red_core[0].item()) > 0.35 and float(red_core[1].item()) < 0.04


# ---------------------------------------------------------------------------
# 9. U6 Physics Upgrades: Meniscus Relief, Coupled Fold/CA/Corner-PSF, Multi-Page PDF, Stroke Width
# ---------------------------------------------------------------------------

def test_u6_ink_meniscus_positive_relief():
    """Verify positive ink-meniscus height relief on thick gel/fountain 顿笔 pooling beads
    opposite the paper indentation groove, with zero liquid meniscus for dry pencil.
    """
    seg = _make_motor_ir_from_segments(
        [np.array([[3.0, 8.0], [7.0, 8.0], [11.0, 8.0], [15.0, 8.0]], dtype=np.float32)],
        durations_ms=[320.0],
        pressures=[np.full((4,), 0.65, dtype=np.float32)],
    )
    x_mm, y_mm, px_mm = make_tile_grid_mm((0.0, 0.0), (80, 96), 150.0)
    sampled = sample_motor_ir(seg)
    paper = torch.full((3, 80, 96), 0.96)

    mat_gel = _make_material(PenType.GEL, ink_rgb_linear=(0.025, 0.025, 0.030))
    mat_pencil = _make_material(PenType.PENCIL, ink_rgb_linear=(0.05, 0.05, 0.055))

    r1_gel = render_r1_tile(sampled, mat_gel, x_mm, y_mm, pixel_size_mm=px_mm, paper_rgb_linear=paper, seed=42)
    r2_gel = apply_r2_tile(
        r1_gel, paper, mat_gel, pixel_size_mm=px_mm,
        light_dir=(-0.15, -0.15, 0.98), view_dir=(0.15, 0.15, 0.98),
    )
    # Compare gel height WITH meniscus against pure indentation-only baseline (meniscus=0)
    _, h_no_meniscus = compute_surface_normal_map(
        r1_gel.paper_height, r1_gel.indentation, pixel_size_mm=px_mm,
        paper_relief_mm=0.018, indent_depth_mm=0.045, meniscus_height_mm=0.0,
    )
    core_mask = r1_gel.density > 1.0
    assert int(core_mask.sum().item()) > 20
    meniscus_delta = (r2_gel.surface_height_mm - h_no_meniscus)[core_mask]
    assert float(meniscus_delta.mean().item()) > 0.015, (
        f"Expected positive gel meniscus relief > 0.015 mm, got {meniscus_delta.mean().item():.4f}"
    )

    # Dry graphite pencil MUST contribute strictly zero positive liquid meniscus
    r1_pen = render_r1_tile(sampled, mat_pencil, x_mm, y_mm, pixel_size_mm=px_mm, paper_rgb_linear=paper, seed=42)
    r2_pen = apply_r2_tile(r1_pen, paper, mat_pencil, pixel_size_mm=px_mm)
    _, h_pen_zero = compute_surface_normal_map(
        r1_pen.paper_height, r1_pen.indentation, pixel_size_mm=px_mm,
        paper_relief_mm=0.018, indent_depth_mm=0.045, meniscus_height_mm=0.0,
    )
    assert torch.allclose(r2_pen.surface_height_mm, h_pen_zero, atol=1e-6)

    # Thick pooled stroke start bead catches higher specular sheen than thinner mid-stroke
    cy = int(r1_gel.density[:, 48].argmax().item())
    spec_start = float(r2_gel.specular_map[:, cy - 1 : cy + 2, 18:24].max().item())
    spec_mid = float(r2_gel.specular_map[:, cy - 1 : cy + 2, 44:52].mean().item())
    assert spec_start > spec_mid * 1.10


def test_u6_camera_coupled_crease_ca_and_corner_psf():
    """Verify geometrically coupled 3D fold crease, lateral chromatic aberration at corners,
    and spatially varying corner PSF softening in `camera.py`.
    """
    H, W = 160, 160

    # (a) Coupled 3D fold crease: causes BOTH geometric line displacement AND coupled shading!
    img_line = torch.full((3, H, W), 0.95, dtype=torch.float32)
    img_line[:, H // 2 - 1 : H // 2 + 1, 10 : W - 10] = 0.05  # sharp horizontal rule at fold y=0.50

    base_cfg = CameraConfig(
        curl_amplitude=0.0,
        perspective_pitch_deg=0.0,
        perspective_yaw_deg=0.0,
        in_plane_roll_deg=0.0,
        lens_k1=0.0,
        zoom=1.0,
        illumination_gradient=0.0,
        vignette_strength=0.0,
        crease_strength=0.0,
        psf_sigma_px=0.0,
        corner_psf_sigma_px=0.0,
        chromatic_aberration_px=0.0,
        color_temp_k=6500.0,
        shot_noise_std=0.0,
        read_noise_std=0.0,
        apply_jpeg=False,
    )
    crease_cfg = CameraConfig(**{**base_cfg.__dict__, "crease_strength": 0.08, "crease_y_norm": 0.50, "crease_angle_deg": 0.0})
    _, lin_flat = apply_camera_pipeline(img_line, config=base_cfg, seed=1)
    _, lin_crease = apply_camera_pipeline(img_line, config=crease_cfg, seed=1)

    # Check geometric centroid shift of the dark line across the fold
    ys = torch.arange(H, dtype=torch.float32)
    dark_flat = torch.clamp(0.9 - lin_flat.mean(dim=0)[:, W // 2], min=0.0)
    dark_crease = torch.clamp(0.9 - lin_crease.mean(dim=0)[:, W // 2], min=0.0)
    y_flat = float((ys * dark_flat).sum().item() / (dark_flat.sum().item() + 1e-6))
    y_crease = float((ys * dark_crease).sum().item() / (dark_crease.sum().item() + 1e-6))
    assert abs(y_crease - y_flat) > 0.25, f"Expected geometric fold shift > 0.25px, got {abs(y_crease - y_flat):.3f}px"

    # Check coupled shading across paper above/below the fold (away from the black line)
    above = float(lin_crease[:, H // 2 - 12, W // 2].mean().item())
    below = float(lin_crease[:, H // 2 + 12, W // 2].mean().item())
    assert abs(above - below) > 0.015, f"Expected coupled fold shading contrast, got {above:.4f} vs {below:.4f}"

    # (b) Lateral chromatic aberration: neutral B&W corner edge separates R vs B at corners, ~0 at center
    img_edges = torch.full((3, H, W), 0.92, dtype=torch.float32)
    img_edges[:, 8:28, 12:18] = 0.06                      # crisp vertical bar near top-left corner
    img_edges[:, H // 2 - 10 : H // 2 + 10, W // 2 - 3 : W // 2 + 3] = 0.06  # identical bar at center

    ca_cfg = CameraConfig(**{**base_cfg.__dict__, "chromatic_aberration_px": 0.80})
    _, lin_ca = apply_camera_pipeline(img_edges, config=ca_cfg, seed=2)
    rb_corner = float((lin_ca[0, 10:26, 8:22] - lin_ca[2, 10:26, 8:22]).abs().max().item())
    rb_center = float((lin_ca[0, H // 2 - 8 : H // 2 + 8, W // 2 - 6 : W // 2 + 6] - lin_ca[2, H // 2 - 8 : H // 2 + 8, W // 2 - 6 : W // 2 + 6]).abs().max().item())
    assert rb_corner > 0.08 and rb_corner > rb_center * 4.0, (
        f"Expected clear radial lateral CA at corner ({rb_corner:.4f}) >> center ({rb_center:.4f})"
    )

    # (c) Spatially varying corner PSF softening: corner bar has gentler peak edge gradient than center bar
    psf_cfg = CameraConfig(**{**base_cfg.__dict__, "psf_sigma_px": 0.25, "corner_psf_sigma_px": 1.35})
    _, lin_psf = apply_camera_pipeline(img_edges, config=psf_cfg, seed=3)
    grad_x = (lin_psf.mean(dim=0)[:, 1:] - lin_psf.mean(dim=0)[:, :-1]).abs()
    center_sharp = float(grad_x[H // 2 - 6 : H // 2 + 6, W // 2 - 6 : W // 2 + 6].max().item())
    corner_sharp = float(grad_x[10:26, 8:22].max().item())
    assert center_sharp > corner_sharp * 1.45, (
        f"Expected sharper center ({center_sharp:.4f}) than corner ({corner_sharp:.4f})"
    )


def test_u6_multipage_pdf_export(tmp_path: Path):
    """Verify multi-page PDF batch export preserves exact physical mm sizes across all pages."""
    ir = make_sample_motor_ir(seed=42)
    mat_gel = _make_material(PenType.GEL, ink_rgb_linear=(0.025, 0.025, 0.030))
    mat_fp = _make_material(PenType.FOUNTAIN, ink_rgb_linear=(0.035, 0.080, 0.270))

    p1 = render(ir, mat_gel, mode="print", dpi=72, seed=42, page_size_mm=(210.0, 297.0))
    p2 = render(ir, mat_fp, mode="print", dpi=72, seed=43, page_size_mm=(210.0, 297.0))
    p3 = render(ir, mat_gel, mode="print", dpi=72, seed=44, page_size_mm=(148.0, 210.0))

    assert p1.overlay_rgba_srgb is not None and p1.overlay_rgba_srgb.shape[2] == 4

    out_pdf = tmp_path / "lab_report_3pages.pdf"
    pdf_bytes = export_multipage_pdf([p1, p2, p3], output_path=out_pdf)
    assert pdf_bytes.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_bytes[-64:]
    assert out_pdf.exists() and out_pdf.stat().st_size > 2000

    assert read_pdf_page_count(out_pdf) == 3
    sizes = read_pdf_all_page_sizes_mm(out_pdf)
    expected = [(210.0, 297.0), (210.0, 297.0), (148.0, 210.0)]
    for got, exp in zip(sizes, expected):
        assert abs(got[0] - exp[0]) < 0.05 and abs(got[1] - exp[1]) < 0.05

    # Also verify overlay mode using an existing multi-page template PDF
    out_overlay_pdf = tmp_path / "lab_report_overlay.pdf"
    ov_bytes = export_multipage_pdf([p1, p2], template_pdf_path=out_pdf, output_path=out_overlay_pdf)
    assert ov_bytes.startswith(b"%PDF-1.4") and out_overlay_pdf.exists()


def test_u6_gel_stroke_width_calibrated_slender_chinese_ratio():
    """Verify #231 Phase 4 R1.5 authentic 0.5mm gel-pen & 4-instrument stroke widths at 300 DPI:
      - Gel pen:      0.34 - 0.38 mm visual core FWHM (silky 0.5mm black gel pen)
      - Ballpoint:    0.25 - 0.31 mm visual width (~0.28 mm)
      - Fountain pen: 0.38 - 0.46 mm broad-axis visual width (~0.42 mm)
      - Pencil:       0.32 - 0.40 mm upright visual width (~0.36 mm)
    """
    horiz = _make_motor_ir_from_segments(
        [np.array([[2.0, 5.0], [5.0, 5.0], [8.0, 5.0], [11.0, 5.0]], dtype=np.float32)],
        stroke_ids=[0],
        durations_ms=[160.0],
        pressures=[np.full((4,), 0.60, dtype=np.float32)],
        tilts=[np.zeros((4, 2), dtype=np.float32)],
        nib_angles=[np.full((4,), 0.5 * np.pi, dtype=np.float32)],  # broad axis along Y -> horiz stroke is broad!
    )
    dpi = 300.0
    px_mm = 25.4 / dpi

    def _measure_visual_fwhm_mm(pen: PenType, rgb: tuple[float, float, float]) -> float:
        out = render_r1_motor_ir_tile(
            horiz,
            _make_material(pen, ink_rgb_linear=rgb),
            tile_origin_mm=(0.0, 2.0),
            tile_size_px=(72, 160),
            dpi=dpi,
            seed=42,
        )
        # Continuous half-drop optical absorption FWHM in mm (avoids integer-pixel rounding artifacts!)
        luma = out.rgb_linear[:, :, 65:95].mean(dim=(0, 2))
        paper_luma = float(luma[:10].mean().item())
        abs_prof = torch.clamp(paper_luma - luma, min=0.0)
        peak = float(abs_prof.max().item())
        assert peak > 0.25, f"{pen.name} peak absorption too weak: {peak:.3f}"
        # Linear-interpolated crossing width at 50% of peak absorption
        above = (abs_prof >= 0.5 * peak).nonzero(as_tuple=False).squeeze(-1)
        i0, i1 = int(above[0].item()), int(above[-1].item())
        # Sub-pixel linear interpolation at left and right 50%-drop edges
        half = 0.5 * peak
        left = i0 - (float(abs_prof[i0].item()) - half) / max(float(abs_prof[i0].item() - abs_prof[max(i0 - 1, 0)].item()), 1e-6)
        right = i1 + (float(abs_prof[i1].item()) - half) / max(float(abs_prof[i1].item() - abs_prof[min(i1 + 1, len(abs_prof) - 1)].item()), 1e-6)
        return (right - left) * px_mm

    w_gel = _measure_visual_fwhm_mm(PenType.GEL, (0.025, 0.025, 0.030))
    w_bp = _measure_visual_fwhm_mm(PenType.BALLPOINT, (0.03, 0.06, 0.18))
    w_fp = _measure_visual_fwhm_mm(PenType.FOUNTAIN, (0.03, 0.07, 0.22))
    w_pen = _measure_visual_fwhm_mm(PenType.PENCIL, (0.05, 0.05, 0.055))

    assert 0.34 <= w_gel <= 0.38, f"Gel FWHM {w_gel:.3f} mm outside 0.34-0.38 mm"
    assert 0.25 <= w_bp <= 0.31, f"Ballpoint FWHM {w_bp:.3f} mm outside 0.25-0.31 mm"
    assert 0.38 <= w_fp <= 0.46, f"Fountain broad FWHM {w_fp:.3f} mm outside 0.38-0.46 mm"
    assert 0.32 <= w_pen <= 0.40, f"Pencil upright FWHM {w_pen:.3f} mm outside 0.32-0.40 mm"


# ---------------------------------------------------------------------------
# 10. Phase 4 R1.5 Gel Kinematics (顿笔 / Corner Pooling / 收笔出锋) & NeuralInkRefiner
# ---------------------------------------------------------------------------

def test_r15_gel_entry_press_corner_pooling_and_exit_taper():
    """Verify #231 R1.5 fluent gel-pen stroke profile:
      1. Subtle entry press (起笔顿笔): wider (~1.08-1.25x) & richer ink over first 8% vs mid-stroke.
      2. Curvature-coupled corner pooling on 2-segment 横折 corner (darker corner than straight mid-segments).
      3. Graceful velocity-tapered exit flick (收笔出锋): narrows smoothly toward ~0.55x over last 14%
         with crisp high-contrast jet-black ink.
    """
    mat = _make_material(PenType.GEL, ink_rgb_linear=(0.025, 0.025, 0.030))
    dpi = 508.0
    px_mm = 25.4 / dpi  # 0.05 mm/px

    # (a) Entry press (顿笔) & exit flick (收笔出锋) along a 20 mm horizontal stroke
    stroke = _make_motor_ir_from_segments(
        [np.array([[4.0, 8.0], [10.0, 8.0], [17.0, 8.0], [24.0, 8.0]], dtype=np.float32)],
        stroke_ids=[0],
        durations_ms=[200.0],
        pressures=[np.array([0.65, 0.60, 0.58, 0.35], dtype=np.float32)],
        tilts=[np.zeros((4, 2), dtype=np.float32)],
    )
    out = render_r1_motor_ir_tile(
        stroke, mat, tile_origin_mm=(0.0, 4.0), tile_size_px=(160, 560), dpi=dpi, seed=42
    )

    def _eff_width_mm(col: int) -> float:
        luma = out.rgb_linear[:, :, col].mean(dim=0)
        paper = float(luma[:12].mean().item())
        ab = torch.clamp(paper - luma, min=0.0)
        peak = float(ab.max().item())
        above = (ab >= 0.5 * peak).nonzero(as_tuple=False).squeeze(-1)
        i0, i1 = int(above[0].item()), int(above[-1].item())
        half = 0.5 * peak
        left = i0 - (float(ab[i0].item()) - half) / max(float(ab[i0].item() - ab[max(i0 - 1, 0)].item()), 1e-6)
        right = i1 + (float(ab[i1].item()) - half) / max(float(ab[i1].item() - ab[min(i1 + 1, len(ab) - 1)].item()), 1e-6)
        return (right - left) * px_mm

    # x=4.6mm (~3% arc length -> entry press), x=14.0mm (50% mid), x=23.5mm (~97.5% exit flick)
    col_entry = int(round(4.6 / px_mm))
    col_mid = int(round(14.0 / px_mm))
    col_exit = int(round(23.5 / px_mm))

    w_entry = _eff_width_mm(col_entry)
    w_mid = _eff_width_mm(col_mid)
    w_exit = _eff_width_mm(col_exit)

    assert w_entry > w_mid * 1.06, f"Expected entry press 顿笔 wider than mid ({w_entry:.3f} vs {w_mid:.3f} mm)"
    assert w_entry < w_mid * 1.32, f"Entry press 顿笔 too bloated ({w_entry:.3f} vs {w_mid:.3f} mm)"
    assert 0.42 * w_mid <= w_exit <= 0.68 * w_mid, (
        f"Expected exit flick 收笔出锋 ~0.55x mid ({w_exit:.3f} vs {w_mid:.3f} mm, ratio={w_exit/w_mid:.2f})"
    )
    # Crisp high-contrast dark core at both mid-stroke and tapered exit
    cy = int(out.density[:, col_mid].argmax().item())
    assert float(out.rgb_linear[:, cy, col_mid].mean().item()) <= 0.08
    assert float(out.rgb_linear[:, cy, col_exit].mean().item()) <= 0.12

    # (b) 2-segment 横折 corner pooling: sharp 90-deg join deposits richer ink than straight mid-arm
    corner_ir = _make_motor_ir_from_segments(
        [
            np.array([[4.0, 6.0], [7.0, 6.0], [10.0, 6.0], [13.0, 6.0]], dtype=np.float32),
            np.array([[13.0, 6.0], [13.0, 9.0], [13.0, 12.0], [13.0, 15.0]], dtype=np.float32),
        ],
        stroke_ids=[0, 0],
        durations_ms=[110.0, 110.0],
        pressures=[np.full((4,), 0.60, dtype=np.float32)] * 2,
    )
    out_c = render_r1_motor_ir_tile(
        corner_ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(200, 200), dpi=254.0, seed=42
    )
    # Corner at (13.0, 6.0) -> (row=60, col=130); straight arm mid at (8.5, 6.0) -> (row=60, col=85)
    d_corner = float(out_c.density[58:63, 128:133].max().item())
    d_straight = float(out_c.density[58:63, 82:88].max().item())
    assert d_corner > d_straight * 1.18, f"Expected corner pooling > straight mid ({d_corner:.3f} vs {d_straight:.3f})"


def test_neural_ink_refiner_budget_exact_identity_and_pipeline_hook():
    """Verify #231 NeuralInkRefiner parameter budget (~4-6M full), exact zero-init identity
    on arbitrary (H, W) shapes, pipeline hook `render(..., refiner=...)`, and autograd flow.
    """
    # 1. Parameter budget check: full in [4M, 6M], smoke compact (< 300K)
    ref_full = NeuralInkRefiner(preset="full")
    n_full = ref_full.num_parameters()
    assert 4_000_000 <= n_full <= 6_000_000, f"NeuralInkRefiner full params {n_full:,} outside 4-6M"

    ref_smoke = NeuralInkRefiner(preset="smoke")
    n_smoke = ref_smoke.num_parameters()
    assert 50_000 <= n_smoke <= 300_000, f"NeuralInkRefiner smoke params {n_smoke:,} unexpected"

    # 2. Exact bit-for-bit identity at initialization (both even & odd non-multiple-of-4 shapes!)
    ref_smoke.eval()
    for shape in ((2, 4, 32, 48), (1, 4, 37, 53)):
        x = torch.rand(shape, dtype=torch.float32)
        with torch.no_grad():
            y = ref_smoke(x)
        assert y.shape == (shape[0], 1, shape[2], shape[3])
        max_diff = float((y - x[:, 0:1]).abs().max().item())
        assert max_diff == 0.0, f"Expected exact zero-init identity on {shape}, got max diff {max_diff}"

    # 3. Pipeline hook `render(..., refiner=...)`: exact identity at init in print mode
    seg = _make_motor_ir_from_segments(
        [np.array([[4.0, 8.0], [10.0, 6.0], [16.0, 12.0], [22.0, 10.0]], dtype=np.float32)],
        page_size_mm=(30.0, 20.0),
    )
    mat = _make_material(PenType.GEL, ink_rgb_linear=(0.025, 0.025, 0.030))
    res_base = render(seg, mat, mode="print", dpi=100, seed=42, page_size_mm=(30.0, 20.0))
    res_ref = render(seg, mat, mode="print", dpi=100, seed=42, page_size_mm=(30.0, 20.0), refiner=ref_smoke)
    assert res_base.metadata["used_refiner"] is False
    assert res_ref.metadata["used_refiner"] is True
    assert float((res_base.rgb_linear - res_ref.rgb_linear).abs().max().item()) == 0.0
    assert np.array_equal(res_base.image_uint8, res_ref.image_uint8)

    # 4. Kinematic input packing & differentiable gradient flow through `render_counterfactual_tiles`
    r1_tile = render_r1_motor_ir_tile(
        seg, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(48, 64), dpi=72.0, return_kinematic_maps=True
    )
    assert r1_tile.pressure_map is not None and r1_tile.speed_map is not None
    ref_in = build_refiner_input(r1_tile)
    assert ref_in.shape == (1, 4, 48, 64)
    assert float(r1_tile.pressure_map.max().item()) > 0.3
    assert float(r1_tile.speed_map.max().item()) > 0.3

    # Perturb final conv slightly to verify clean gradients into both out_conv & deep ConvNeXt blocks
    ref_train = NeuralInkRefiner(preset="smoke")
    with torch.no_grad():
        ref_train.out_conv.weight.fill_(0.02)
    tiles = render_counterfactual_tiles(
        seg,
        [mat],
        tile_origin_mm=(0.0, 0.0),
        tile_size_px=(48, 64),
        dpi=72.0,
        apply_camera=False,
        refiner=ref_train,
    )
    loss = tiles.mean()
    loss.backward()
    assert ref_train.out_conv.weight.grad is not None and float(ref_train.out_conv.weight.grad.abs().sum().item()) > 0.0
    assert ref_train.stem.weight.grad is not None and float(ref_train.stem.weight.grad.abs().sum().item()) > 0.0



