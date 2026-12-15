"""Tier R1: Physical anisotropic elliptical nib deposition & Beer-Lambert optical density.

Implements:
    D(u) = sum_j a_j * exp(-0.5 * (u - x_j)^T Q_j^{-1} (u - x_j)) * Delta s_j
modulated by (pressure, derived velocity, tilt_xy, nib_angle, curvature) across
4 physically distinct writing instruments:
  0. Gel pen: dense core, start/stop/turn pooling (顿笔), high-speed micro railroading/skip.
  1. Ballpoint pen: pressure-sensitive light coverage, directional drag texture,
     occasional corner ink blob at sharp turns.
  2. Fountain pen: strong nib-angle anisotropy, end-stroke shading, capillary fiber feathering.
  3. Pencil / Graphite: delegates to `graphite.py` (procedural paper heightmap tooth,
     zero liquid pooling, tilt directional shading, light smudge).

Arbitrary linear-RGB ink color generalization via Beer-Lambert law:
    R(u) = R_paper(u) * exp(-D(u) * k),   k = -ln(R_ink)
which naturally darkens nonlinearly at stroke intersections and blends physically
over printed lines/grids.

Strictly deposits ZERO ink on `LIFT` and `AIR_MOVE` operations, and is strictly
resampling-invariant under denser Bézier sampling or de Casteljau subdivision.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from openwriting.contracts.writer_posterior import (
    MATERIAL_PARAM_DIM,
    PEN_TYPE_NAMES,
    MaterialPosterior,
    PenType,
)
from openwriting.renderer.graphite import GraphiteOutput, paper_heightmap_mm, render_graphite_tile
from openwriting.renderer.sampling import (
    SampledStrokes,
    fbm_2d_mm,
    sample_motor_ir,
    to_tensor,
    value_noise_2d_mm,
)

PEN_GEL = int(PenType.GEL)
PEN_BALLPOINT = int(PenType.BALLPOINT)
PEN_FOUNTAIN = int(PenType.FOUNTAIN)
PEN_PENCIL = int(PenType.PENCIL)
PEN_NAMES = PEN_TYPE_NAMES

# Documented semantic layout of MaterialPosterior.params[B, 24]
# All slots are zero-centered: params == zeros(24) yields physically calibrated defaults.
PARAM_SLOTS = {
    0: "base_radius_scale",
    1: "pressure_width_sens",
    2: "ink_flow_scale",
    3: "velocity_thinning",
    4: "nib_anisotropy_mod",
    5: "nib_angle_offset_rad",
    6: "gel_pooling_strength",
    7: "gel_railroading_strength",
    8: "ballpoint_pressure_gamma",
    9: "ballpoint_drag_strength",
    10: "ballpoint_blob_strength",
    11: "fountain_anisotropy_boost",
    12: "fountain_shading_strength",
    13: "fountain_feathering_strength",
    14: "pencil_softness",
    15: "pencil_grain_contrast",
    16: "pencil_tilt_shading_boost",
    17: "pencil_smudge_strength",
    18: "km_opacity",
    19: "specular_gloss",
    20: "specular_roughness",
    21: "paper_relief_amp",
    22: "indent_depth",
    23: "edge_crispness",
}


@dataclass
class DecodedMaterial:
    """Decoded differentiable physical parameters from MaterialPosterior."""

    pen_weights: Tensor        # [4] softmax weights over (gel, ballpoint, fountain, pencil)
    ink_rgb_linear: Tensor     # [3] linear RGB ink reflectance in (0, 1)
    k_beer_lambert: Tensor     # [3] Beer-Lambert spectral absorption coefficient -ln(ink_rgb_linear)
    params: Tensor             # [24] raw continuous parameters
    base_radius_mm: Tensor     # scalar physical base nib radius in mm
    flow_scale: Tensor         # scalar ink flow multiplier
    pressure_sens: Tensor      # scalar pressure-to-width multiplier
    velocity_thin: Tensor      # scalar velocity thinning strength
    nib_angle_offset: Tensor   # scalar nib angle offset in radians
    gel_pooling: Tensor
    gel_railroading: Tensor
    ballpoint_gamma: Tensor
    ballpoint_drag: Tensor
    ballpoint_blob: Tensor
    fountain_aniso: Tensor
    fountain_shading: Tensor
    fountain_feather: Tensor
    pencil_softness: Tensor
    pencil_grain: Tensor
    pencil_tilt_boost: Tensor
    pencil_smudge: Tensor
    km_opacity: Tensor         # in [0, 1]
    specular_gloss: Tensor
    specular_roughness: Tensor
    paper_relief_mm: Tensor
    indent_depth_mm: Tensor


@dataclass
class R1TileOutput:
    """Output of Tier R1 physical ink deposition and Beer-Lambert optical blending."""

    density: Tensor           # [H, W] total physical optical density D(u) >= 0
    rgb_linear: Tensor        # [3, H, W] Beer-Lambert composited linear RGB reflectance
    alpha: Tensor             # [H, W] effective ink opacity mask in [0, 1] (for PDF overlays)
    indentation: Tensor       # [H, W] mechanical pen indentation depth proxy in [0, 1]
    paper_height: Tensor      # [H, W] tile-consistent procedural paper heightmap in [0, 1]
    pen_weights: Tensor       # [4] normalized pen mixture weights
    per_pen_density: dict[str, Tensor]
    pressure_map: Tensor | None = None  # [H, W] optional local stroke pressure in [0, 1]
    speed_map: Tensor | None = None     # [H, W] optional normalized stroke speed in [0, 1]


def _smooth_scale(p: Tensor, gain: float = 0.35) -> Tensor:
    """Smooth bounded positive multiplier centered at 1.0 when p == 0."""
    return torch.exp(gain * torch.tanh(p))


def decode_material(
    material: Any,
    *,
    batch_idx: int = 0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> DecodedMaterial:
    """Decode a Contract v1.0 MaterialPosterior (or dict) into physical parameters."""
    if material is None:
        pen_logits = torch.tensor([6.0, -6.0, -6.0, -6.0], dtype=dtype, device=device)
        ink_rgb = torch.tensor([0.03, 0.03, 0.035], dtype=dtype, device=device)
        params = torch.zeros((24,), dtype=dtype, device=device)
    else:
        if isinstance(material, dict):
            raw_logits = material.get("pen_logits", [6.0, -6.0, -6.0, -6.0])
            raw_rgb = material.get("ink_rgb_linear", [0.03, 0.03, 0.035])
            raw_params = material.get("params", [0.0] * 24)
        else:
            raw_logits = getattr(material, "pen_logits")
            raw_rgb = getattr(material, "ink_rgb_linear")
            raw_params = getattr(material, "params")

        pen_logits = to_tensor(raw_logits, dtype=dtype, device=device)
        ink_rgb = to_tensor(raw_rgb, dtype=dtype, device=device)
        params = to_tensor(raw_params, dtype=dtype, device=device)

        if pen_logits.ndim == 2:
            pen_logits = pen_logits[batch_idx]
        if ink_rgb.ndim == 2:
            ink_rgb = ink_rgb[batch_idx]
        if params.ndim == 2:
            params = params[batch_idx]

    # Pad or trim params defensively if a custom fixture passes fewer/more slots
    if params.numel() < 24:
        pad = torch.zeros((24 - params.numel(),), dtype=dtype, device=params.device)
        params = torch.cat((params.reshape(-1), pad), dim=0)
    else:
        params = params.reshape(-1)[:24]

    pen_weights = F.softmax(pen_logits, dim=-1)
    # During non-differentiable inference, prune negligible (<1.5%) residual softmax tails
    # (e.g., fixture logits [3, -2, -2, -2] -> exact pure instrument with zero cross-pen bleed)
    if not pen_weights.requires_grad:
        keep_pen = pen_weights >= 0.015
        if bool(keep_pen.any().item()):
            pruned = torch.where(keep_pen, pen_weights, torch.zeros_like(pen_weights))
            pen_weights = pruned / torch.clamp(pruned.sum(), min=1e-8)
    ink_rgb_safe = torch.clamp(ink_rgb, min=1e-3, max=0.999)
    k_bl = -torch.log(ink_rgb_safe)

    # Default pen-specific opacity baselines (mixed smoothly by pen_weights):
    # gel: deep saturated micro-pigment/dye (0.03), ballpoint: oil dye paste (0.04),
    # fountain: transparent aqueous dye (0.015), pencil: dry particulate graphite (0.30)
    base_opacity_vec = torch.tensor([0.03, 0.04, 0.015, 0.30], dtype=dtype, device=pen_weights.device)
    base_opacity = (pen_weights * base_opacity_vec).sum()
    # Allow params[18] to shift opacity smoothly around the instrument baseline
    km_opacity = torch.clamp(base_opacity + 0.45 * torch.tanh(params[18]), 0.0, 0.98)

    return DecodedMaterial(
        pen_weights=pen_weights,
        ink_rgb_linear=ink_rgb_safe,
        k_beer_lambert=k_bl,
        params=params,
        # R1.5 calibrated physical stroke widths at 300 DPI matching real 0.5mm gel pen captures:
        # Gel 0.34-0.38mm, Ballpoint ~0.28mm, Fountain ~0.42mm broad, Pencil ~0.36mm upright
        base_radius_mm=0.165 * _smooth_scale(params[0], 0.45),
        pressure_sens=1.0 * _smooth_scale(params[1], 0.40),
        flow_scale=1.0 * _smooth_scale(params[2], 0.40),
        velocity_thin=0.22 * _smooth_scale(params[3], 0.45),
        nib_angle_offset=0.5 * torch.tanh(params[5]),
        gel_pooling=1.0 * _smooth_scale(params[6], 0.50),
        gel_railroading=1.0 * _smooth_scale(params[7], 0.50),
        ballpoint_gamma=1.55 * _smooth_scale(params[8], 0.25),
        ballpoint_drag=1.0 * _smooth_scale(params[9], 0.50),
        ballpoint_blob=1.0 * _smooth_scale(params[10], 0.50),
        fountain_aniso=1.0 * _smooth_scale(params[4] + params[11], 0.35),
        fountain_shading=1.0 * _smooth_scale(params[12], 0.50),
        fountain_feather=1.0 * _smooth_scale(params[13], 0.50),
        pencil_softness=1.0 * _smooth_scale(params[14], 0.45),
        pencil_grain=1.0 * _smooth_scale(params[15], 0.45),
        pencil_tilt_boost=1.0 * _smooth_scale(params[16], 0.45),
        pencil_smudge=0.14 * _smooth_scale(params[17], 0.50),
        km_opacity=km_opacity,
        specular_gloss=1.0 * _smooth_scale(params[19], 0.50),
        specular_roughness=1.0 * _smooth_scale(params[20], 0.40),
        paper_relief_mm=0.018 * _smooth_scale(params[21], 0.45),
        indent_depth_mm=0.045 * _smooth_scale(params[22], 0.50),
    )


def _cull_samples_to_tile(
    sampled: SampledStrokes,
    x_mm: Tensor,
    y_mm: Tensor,
    margin_mm: float,
) -> Tensor:
    """Return indices of quadrature points within the expanded tile bounding box."""
    with torch.no_grad():
        x0 = float(x_mm[0, 0].item()) - margin_mm
        x1 = float(x_mm[0, -1].item()) + margin_mm
        y0 = float(y_mm[0, 0].item()) - margin_mm
        y1 = float(y_mm[-1, 0].item()) + margin_mm
        px = sampled.pos_mm[:, 0]
        py = sampled.pos_mm[:, 1]
        in_box = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
        return torch.nonzero(in_box, as_tuple=False).squeeze(-1)


def _precision_matrix_2d(
    e1: Tensor,
    e2: Tensor,
    sigma1: Tensor,
    sigma2: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute symmetric 2x2 precision matrix Q^{-1} = e1 e1^T / s1^2 + e2 e2^T / s2^2."""
    inv1 = 1.0 / (sigma1 * sigma1)
    inv2 = 1.0 / (sigma2 * sigma2)
    q11 = e1[:, 0] * e1[:, 0] * inv1 + e2[:, 0] * e2[:, 0] * inv2
    q12 = e1[:, 0] * e1[:, 1] * inv1 + e2[:, 0] * e2[:, 1] * inv2
    q22 = e1[:, 1] * e1[:, 1] * inv1 + e2[:, 1] * e2[:, 1] * inv2
    return q11, q12, q22


def _longitudinal_norm(tan: Tensor, q11: Tensor, q12: Tensor, q22: Tensor) -> Tensor:
    """Exact Gaussian line-integral normalization sqrt(T^T Q^{-1} T / (2*pi))."""
    t_q_t = tan[:, 0] * tan[:, 0] * q11 + 2.0 * tan[:, 0] * tan[:, 1] * q12 + tan[:, 1] * tan[:, 1] * q22
    return torch.sqrt(torch.clamp(t_q_t, min=1e-6) / (2.0 * 3.141592653589793))


def _schur_tangent_normal_decomp(
    tan: Tensor,
    nrm: Tensor,
    q11: Tensor,
    q12: Tensor,
    q22: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Exact Schur-complement decomposition of d^T M d along stroke (tangent, normal).

    Decomposes:
        d^T M d = alpha * (d_par + shear * d_perp)^2 + kappa_perp * d_perp^2
    where alpha = T^T M T, beta = T^T M N, shear = beta / alpha, and
    kappa_perp = N^T M N - beta^2 / alpha = 1 / (N^T Q N).
    This allows sharpening the cross-stroke profile to a flat-top super-Gaussian
    exp(-0.5 * (kappa_perp * d_perp^2)^p) while keeping the exact analytical
    longitudinal line integral sqrt(2*pi / alpha) -> 100% resampling-invariant!
    """
    tx, ty = tan[:, 0], tan[:, 1]
    nx, ny = nrm[:, 0], nrm[:, 1]
    alpha = torch.clamp(tx * tx * q11 + 2.0 * tx * ty * q12 + ty * ty * q22, min=1e-6)
    beta = tx * nx * q11 + (tx * ny + ty * nx) * q12 + ty * ny * q22
    gamma = nx * nx * q11 + 2.0 * nx * ny * q12 + ny * ny * q22
    shear = beta / alpha
    kappa_perp = torch.clamp(gamma - (beta * beta) / alpha, min=1e-6)
    return alpha, shear, kappa_perp


def _render_gel_tile(
    sampled: SampledStrokes,
    keep: Tensor,
    x_mm: Tensor,
    y_mm: Tensor,
    mat: DecodedMaterial,
    pixel_size_mm: float,
    seed: int,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Gel pen: crisp flat-top 0.5mm core, 笔锋 tapered entry/exit, start/stop/turn 顿笔 pooling,
    faint micro paper-fiber edge bite, and high-speed micro railroading/skip.
    """
    dtype = x_mm.dtype
    device = x_mm.device
    H, W = x_mm.shape

    pos = sampled.pos_mm[keep]
    tan = sampled.tangent[keep]
    nrm = sampled.normal[keep]
    curv = sampled.curvature[keep]
    press = torch.clamp(sampled.pressure[keep], 0.0, 1.0)
    vel = sampled.velocity_mm_s[keep]
    u_prog = sampled.stroke_progress[keep]
    arc_w = sampled.arc_weight_mm[keep]

    # Silky anti-aliasing (~0.32 px -> smooth, crisp 0.5mm gel ink edge at 300 DPI)
    aa_mm = 0.32 * pixel_size_mm

    # R1.5 fluent gel-pen kinematics (depends purely on stroke-level progress, velocity,
    # curvature, and pressure -> strictly resampling-invariant!):
    # 1) Subtle entry press (起笔顿笔): ~1.16x width & slight ink pooling over first 8% of arc length
    entry_zone = torch.exp(-((u_prog / 0.080) ** 2))
    # 2) End-of-stroke zone & smoothstep over last 14% of arc length for 收笔出锋
    end_zone = torch.exp(-(((1.0 - u_prog) / 0.095) ** 2))
    exit_t = torch.clamp((u_prog - 0.86) / 0.14, 0.0, 1.0)
    exit_smooth = exit_t * exit_t * (3.0 - 2.0 * exit_t)

    slow_factor = 1.0 / (1.0 + (vel / 40.0) ** 2)
    vel_flick = torch.sigmoid((vel - 55.0) / 28.0)
    lift_release = torch.sigmoid((0.46 - press) * 9.0)
    turn_factor = torch.tanh(curv * 0.55)

    # Entry press (起笔顿笔 ~1.16x on normal strokes; gently gated on whisper-light ligature hairlines)
    entry_press_gate = torch.clamp((press - 0.08) / 0.42, 0.25, 1.0)
    entry_press = 1.0 + 0.16 * entry_zone * entry_press_gate * (0.72 + 0.28 * slow_factor)

    # Curvature-coupled corner fullness (slower bends deposit slightly fuller silky ink)
    corner_dwell = 1.0 + 0.07 * mat.gel_pooling * turn_factor * (0.55 + 0.45 * slow_factor)

    # Graceful velocity-tapered exit flick (收笔出锋):
    # - Natural pressure-release / fast exit flicks taper smoothly down to ~0.50-0.55x width over the last 14%
    # - Firm constant-pressure stops taper gently (~0.68x) with rich end-stop pooling (回锋/顿笔)
    taper_drop = torch.clamp(0.14 + 0.12 * vel_flick + 0.32 * lift_release, 0.18, 0.54)
    exit_taper = 1.0 - taper_drop * exit_smooth

    # Authentic 0.5mm black gel pen optical core (~0.34-0.38 mm visual FWHM at 300 DPI)
    r = (
        mat.base_radius_mm
        * 1.02
        * (0.78 + 0.32 * mat.pressure_sens * press)
        * entry_press
        * corner_dwell
        * exit_taper
    )
    speed_thin = 1.0 / (1.0 + 0.14 * mat.velocity_thin * torch.clamp((vel - 55.0) / 80.0, min=0.0))
    r = r * speed_thin

    # Keep longitudinal sigma_par closely matched to sigma_perp at 300 DPI (~1.18x -> crisp round
    # 0.5mm rollerball tip with zero corner overshoot whiskers!) while scaling smoothly with pixel
    # spacing at lower DPI for < 1% resampling invariance.
    sigma_par = torch.sqrt((0.72 * r) ** 2 + (0.85 * pixel_size_mm) ** 2)
    sigma_perp = torch.sqrt((0.68 * r) ** 2 + aa_mm * aa_mm)

    inv_spar2 = 1.0 / (sigma_par * sigma_par)
    inv_sperp2 = 1.0 / (sigma_perp * sigma_perp)
    long_norm = torch.sqrt(inv_spar2 / (2.0 * 3.141592653589793))

    # Rich entry/corner/end pooling (起笔顿笔, 转折顿笔, 收笔凝墨): keeps tapered exits dark & crisp!
    pooling = 1.0 + mat.gel_pooling * (
        0.42 * entry_zone
        + 1.10 * end_zone
        + 0.36 * slow_factor
        + 0.55 * turn_factor
    )

    # Rich velvety 0.5mm gel core density (eliminates pale/washed appearance while keeping intersections darker)
    rate = 2.55 * mat.flow_scale * (0.80 + 0.30 * press) * pooling
    amp = rate * long_norm * arc_w
    indent_amp = (0.62 * press * press) * long_norm * arc_w

    # High-speed railroading activates ONLY on ultra-fast light whip strokes (>165 mm/s),
    # keeping everyday student writing (40-135 mm/s) 100% silky & free of scratchy cracks!
    rail_act = mat.gel_railroading * torch.sigmoid((vel - 165.0) / 24.0) * (1.0 - 0.55 * press)
    rail_sig = 0.28 * sigma_perp
    rail_inv_2s2 = 0.5 / (rail_sig * rail_sig)

    px_x = x_mm.reshape(1, -1)
    px_y = y_mm.reshape(1, -1)
    P = H * W
    dens_flat = torch.zeros((P,), dtype=dtype, device=device)
    fast_flat = torch.zeros((P,), dtype=dtype, device=device)
    indent_flat = torch.zeros((P,), dtype=dtype, device=device)

    K = pos.shape[0]
    for start in range(0, K, chunk_size):
        end = min(start + chunk_size, K)
        dx = px_x - pos[start:end, 0:1]
        dy = px_y - pos[start:end, 1:2]
        d_par = dx * tan[start:end, 0:1] + dy * tan[start:end, 1:2]
        d_perp = dx * nrm[start:end, 0:1] + dy * nrm[start:end, 1:2]

        q_par = (d_par * d_par) * inv_spar2[start:end, None]
        q_perp = (d_perp * d_perp) * inv_sperp2[start:end, None]
        # Silky flat-top super-Gaussian cross-section (p=2.0) with exact Gaussian longitudinal integral
        # -> rich solid gel core and clean smooth edges with zero blurry halo!
        base_kern = torch.exp(-0.5 * (q_par + torch.pow(q_perp + 1e-6, 2.0)))

        # Centerline micro-railroading trough perpendicular to stroke tangent (ultra-fast strokes only)
        trough = torch.exp(-(d_perp * d_perp) * rail_inv_2s2[start:end, None])
        rail_mod = 1.0 - 0.62 * rail_act[start:end, None] * trough

        contrib = amp[start:end, None] * base_kern * rail_mod
        dens_flat = dens_flat + contrib.sum(dim=0)
        fast_flat = fast_flat + (amp[start:end, None] * rail_act[start:end, None] * base_kern).sum(dim=0)
        indent_flat = indent_flat + (indent_amp[start:end, None] * base_kern).sum(dim=0)

    density = dens_flat.view(H, W)
    fast_weight = fast_flat.view(H, W)

    # Very subtle organic paper-fiber micro-modulation (~4% smooth edge bite, zero scratchy noise)
    fiber_micro = fbm_2d_mm(x_mm, y_mm, base_freq_per_mm=10.5, octaves=2, seed=seed + 509)
    density = density * (0.96 + 0.08 * fiber_micro)

    # Subtle world-space high-speed micro-skip on ultra-fast strokes only (strictly resampling-invariant!)
    skip_noise = value_noise_2d_mm(x_mm, y_mm, frequency_per_mm=16.0, seed=seed + 521)
    skip_drop = torch.sigmoid((0.32 - skip_noise) * 14.0)
    fast_ratio = fast_weight / (density + 1e-4)
    density = density * (1.0 - 0.25 * fast_ratio * skip_drop)

    indentation = torch.tanh(indent_flat.view(H, W) * 1.15)
    return torch.clamp(density, min=0.0), indentation


def _render_ballpoint_tile(
    sampled: SampledStrokes,
    keep: Tensor,
    x_mm: Tensor,
    y_mm: Tensor,
    mat: DecodedMaterial,
    pixel_size_mm: float,
    seed: int,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Ballpoint pen: crisp fine line, pressure-sensitive light coverage, directional drag texture,
    tapered entry/exit, and occasional corner ink blob.
    """
    dtype = x_mm.dtype
    device = x_mm.device
    H, W = x_mm.shape

    pos = sampled.pos_mm[keep]
    tan = sampled.tangent[keep]
    nrm = sampled.normal[keep]
    curv = sampled.curvature[keep]
    press = torch.clamp(sampled.pressure[keep], 0.0, 1.0)
    vel = sampled.velocity_mm_s[keep]
    u_prog = sampled.stroke_progress[keep]
    arc_w = sampled.arc_weight_mm[keep]

    aa_mm = 0.28 * pixel_size_mm
    # Subtle entry/exit pen-lift taper
    entry_taper = 0.84 + 0.16 * (1.0 - torch.exp(-((u_prog / 0.06) ** 2)))
    exit_taper = 1.0 - 0.24 * torch.exp(-(((1.0 - u_prog) / 0.09) ** 2))

    # Firm, fine tungsten-carbide ball tip (~0.26-0.30 mm visual width at 300 DPI)
    r = mat.base_radius_mm * 0.85 * (0.64 + 0.52 * mat.pressure_sens * press) * entry_taper * exit_taper
    sigma_par = torch.sqrt((1.05 * r) ** 2 + (0.45 * pixel_size_mm) ** 2 + 0.10 ** 2)
    sigma_perp = torch.sqrt((0.68 * r) ** 2 + aa_mm * aa_mm)

    inv_spar2 = 1.0 / (sigma_par * sigma_par)
    inv_sperp2 = 1.0 / (sigma_perp * sigma_perp)
    long_norm = torch.sqrt(inv_spar2 / (2.0 * 3.141592653589793))

    # Strongly pressure-sensitive viscous paste transfer (light strokes stay pale/scratchy)
    press_eff = torch.pow(press + 1e-4, mat.ballpoint_gamma)
    vel_mod = 1.0 / (1.0 + 0.16 * mat.velocity_thin * (vel / 75.0))
    rate = 1.08 * mat.flow_scale * (0.14 + 1.05 * press_eff) * vel_mod
    amp = rate * long_norm * arc_w

    # Ballpoint creates the strongest paper groove indentation due to high focal tip pressure
    indent_amp = (1.20 * press * press) * long_norm * arc_w

    # Occasional localized corner ink blob at sharp high-curvature turns
    # Uses smooth world-space noise at pos_mm so blob deposition is strictly resampling-invariant!
    blob_noise = value_noise_2d_mm(pos[:, 0], pos[:, 1], frequency_per_mm=0.45, seed=seed + 613)
    curv_gate = torch.sigmoid((curv - 1.15) * 2.4)
    blob_gate = torch.sigmoid((blob_noise - 0.52) * 5.0)
    blob_sig = torch.sqrt((r * 1.40) ** 2 + aa_mm * aa_mm)
    blob_inv_2s2 = 0.5 / (blob_sig * blob_sig)
    blob_amp = mat.ballpoint_blob * 1.75 * curv_gate * blob_gate * (0.35 + 0.65 * press) * (0.3989422804014327 / blob_sig) * arc_w

    # World-space transverse striation phase (continuous in world pos -> resampling-invariant!)
    drag_phase = 6.2831853 * value_noise_2d_mm(pos[:, 0], pos[:, 1], frequency_per_mm=1.2, seed=seed + 641)

    px_x = x_mm.reshape(1, -1)
    px_y = y_mm.reshape(1, -1)
    P = H * W
    dens_flat = torch.zeros((P,), dtype=dtype, device=device)
    blob_flat = torch.zeros((P,), dtype=dtype, device=device)
    indent_flat = torch.zeros((P,), dtype=dtype, device=device)

    K = pos.shape[0]
    for start in range(0, K, chunk_size):
        end = min(start + chunk_size, K)
        dx = px_x - pos[start:end, 0:1]
        dy = px_y - pos[start:end, 1:2]
        d_par = dx * tan[start:end, 0:1] + dy * tan[start:end, 1:2]
        d_perp = dx * nrm[start:end, 0:1] + dy * nrm[start:end, 1:2]

        q_par = (d_par * d_par) * inv_spar2[start:end, None]
        q_perp = (d_perp * d_perp) * inv_sperp2[start:end, None]
        # Crisp super-Gaussian ballpoint edge (p=1.60)
        base_kern = torch.exp(-0.5 * (q_par + torch.pow(q_perp + 1e-6, 1.60)))

        # Directional viscous paste drag striations running parallel to stroke tangent
        striation = 1.0 + 0.22 * mat.ballpoint_drag * torch.cos(46.0 * d_perp + drag_phase[start:end, None])

        dens_flat = dens_flat + (amp[start:end, None] * base_kern * striation).sum(dim=0)

        # Rounded corner ink blob
        dist2 = dx * dx + dy * dy
        bkern = torch.exp(-dist2 * blob_inv_2s2[start:end, None])
        blob_flat = blob_flat + (blob_amp[start:end, None] * bkern).sum(dim=0)

        indent_flat = indent_flat + (indent_amp[start:end, None] * base_kern).sum(dim=0)

    # Fine world-space paper drag texture (linear in base_d -> preserves exact integral invariance!)
    drag_micro = fbm_2d_mm(x_mm, y_mm, base_freq_per_mm=9.5, octaves=2, seed=seed + 677)
    base_d = torch.clamp(dens_flat.view(H, W), min=0.0)
    drag_mod = 1.0 - mat.ballpoint_drag * 0.30 * (1.0 - drag_micro)
    density = base_d * drag_mod + blob_flat.view(H, W)

    indentation = torch.tanh(indent_flat.view(H, W) * 1.45)
    return torch.clamp(density, min=0.0), indentation


def _render_fountain_tile(
    sampled: SampledStrokes,
    keep: Tensor,
    x_mm: Tensor,
    y_mm: Tensor,
    mat: DecodedMaterial,
    pixel_size_mm: float,
    seed: int,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Fountain pen: crisp anisotropic calligraphic nib (笔锋), rich dye density with
    end-stroke shading & 顿笔 corner pooling, and subtle anisotropic capillary fiber feathering.
    """
    dtype = x_mm.dtype
    device = x_mm.device
    H, W = x_mm.shape

    pos = sampled.pos_mm[keep]
    tan = sampled.tangent[keep]
    nrm = sampled.normal[keep]
    curv = sampled.curvature[keep]
    press = torch.clamp(sampled.pressure[keep], 0.0, 1.0)
    vel = sampled.velocity_mm_s[keep]
    nib_ang = sampled.nib_angle[keep] + mat.nib_angle_offset
    u_prog = sampled.stroke_progress[keep]
    arc_w = sampled.arc_weight_mm[keep]

    # Nib coordinate frame strictly locked to physical nib_angle (independent of tangent!)
    c_ang = torch.cos(nib_ang)
    s_ang = torch.sin(nib_ang)
    e1 = torch.stack((c_ang, s_ang), dim=-1)      # broad nib axis
    e2 = torch.stack((-s_ang, c_ang), dim=-1)     # thin slit axis

    aa_mm = 0.28 * pixel_size_mm
    # Clean calligraphic entry/exit taper (笔锋 on pressure release / fast flick; crisp firm 顿笔 otherwise)
    lift_release = torch.sigmoid((0.46 - press) * 9.0)
    fast_flick = torch.sigmoid((vel - 110.0) / 22.0) * (1.0 - press)
    exit_flick = torch.clamp(lift_release + 0.55 * fast_flick, 0.0, 1.0)
    entry_taper = 0.82 + 0.18 * (1.0 - torch.exp(-((u_prog / 0.060) ** 2)))
    exit_taper = 1.0 - (0.04 + 0.40 * exit_flick) * torch.exp(-(((1.0 - u_prog) / 0.105) ** 2))

    # Strong calligraphic thick/thin anisotropy (~3.15x ratio, ~0.40-0.44 mm broad axis at 300 DPI)
    aspect = torch.clamp(3.15 * mat.fountain_aniso, min=1.8, max=5.5)
    r_major = mat.base_radius_mm * 1.22 * (0.76 + 0.46 * mat.pressure_sens * press) * entry_taper * exit_taper
    r_minor = r_major / aspect
    sigma_1 = torch.sqrt((0.66 * r_major) ** 2 + aa_mm * aa_mm)
    sigma_2 = torch.sqrt((0.66 * r_minor) ** 2 + aa_mm * aa_mm)

    q11, q12, q22 = _precision_matrix_2d(e1, e2, sigma_1, sigma_2)
    alpha, shear, kappa_perp = _schur_tangent_normal_decomp(tan, nrm, q11, q12, q22)
    long_norm = torch.sqrt(alpha / (2.0 * 3.141592653589793))

    # Rich aqueous dye shading: vibrant mid-stroke with unmistakable dark pooled termination + corner dwell!
    end_shade = 0.78 + 0.28 * u_prog + 0.92 * mat.fountain_shading * torch.exp(-(((1.0 - u_prog) / 0.14) ** 2))
    start_touch = 0.18 * mat.fountain_shading * torch.exp(-((u_prog / 0.06) ** 2))
    turn_pool = 0.22 * mat.fountain_shading * torch.tanh(curv * 0.40)
    vel_flow = 1.0 / (1.0 + 0.20 * mat.velocity_thin * (vel / 85.0))
    rate = 1.55 * mat.flow_scale * (0.70 + 0.40 * press) * (end_shade + start_touch + turn_pool) * vel_flow
    amp = rate * long_norm * arc_w

    # Crisp micro-feathering halo aligned with nib footprint (~0.5-1.2 px cellulose wicking fringe)
    hq11, hq12, hq22 = _precision_matrix_2d(e1, e2, sigma_1 * 1.38, sigma_2 * 1.32)
    h_long_norm = _longitudinal_norm(tan, hq11, hq12, hq22)
    halo_amp = (0.28 * mat.fountain_feather) * rate * h_long_norm * arc_w

    # Fountain pens glide with minimal paper indentation
    indent_amp = (0.22 * press * press) * long_norm * arc_w

    px_x = x_mm.reshape(1, -1)
    px_y = y_mm.reshape(1, -1)
    P = H * W
    core_flat = torch.zeros((P,), dtype=dtype, device=device)
    halo_flat = torch.zeros((P,), dtype=dtype, device=device)
    indent_flat = torch.zeros((P,), dtype=dtype, device=device)

    K = pos.shape[0]
    for start in range(0, K, chunk_size):
        end = min(start + chunk_size, K)
        dx = px_x - pos[start:end, 0:1]
        dy = px_y - pos[start:end, 1:2]
        d_par = dx * tan[start:end, 0:1] + dy * tan[start:end, 1:2]
        d_perp = dx * nrm[start:end, 0:1] + dy * nrm[start:end, 1:2]

        # Exact Schur-complement super-Gaussian core (p=1.70): preserves exact nib-angle width
        # AND exact analytical longitudinal integral while sharpening stroke edges dramatically!
        shifted_par = d_par + shear[start:end, None] * d_perp
        q_par = alpha[start:end, None] * (shifted_par * shifted_par)
        q_perp = kappa_perp[start:end, None] * (d_perp * d_perp)
        core_kern = torch.exp(-0.5 * (q_par + torch.pow(q_perp + 1e-6, 1.70)))
        core_flat = core_flat + (amp[start:end, None] * core_kern).sum(dim=0)

        hquad = hq11[start:end, None] * dx * dx + 2.0 * hq12[start:end, None] * dx * dy + hq22[start:end, None] * dy * dy
        hkern = torch.exp(-0.5 * hquad)
        halo_flat = halo_flat + (halo_amp[start:end, None] * hkern).sum(dim=0)

        indent_flat = indent_flat + (indent_amp[start:end, None] * core_kern).sum(dim=0)

    core_d = core_flat.view(H, W)
    halo_d = halo_flat.view(H, W)

    # World-space directional capillary fiber wicking (cross-linked paper fibers -> zero tile seams)
    fiber_h = fbm_2d_mm(x_mm, y_mm, base_freq_per_mm=8.5, octaves=3, seed=seed + 811, anisotropy_xy=(2.4, 0.7))
    fiber_v = fbm_2d_mm(x_mm, y_mm, base_freq_per_mm=8.5, octaves=3, seed=seed + 853, anisotropy_xy=(0.7, 2.4))
    fiber_wick = torch.pow(torch.clamp(0.55 * fiber_h + 0.45 * fiber_v, 0.0, 1.0), 2.6)
    # Feathering appears cleanly along boundaries where halo > 0, zero away from ink!
    density = core_d + halo_d * (1.45 * fiber_wick)

    indentation = torch.tanh(indent_flat.view(H, W) * 0.65)
    return torch.clamp(density, min=0.0), indentation


def beer_lambert_composite(
    density: Tensor,
    paper_rgb_linear: Tensor,
    k_beer_lambert: Tensor,
    *,
    pencil_weight: Tensor | float = 0.0,
) -> Tensor:
    """Apply exact Beer-Lambert optical absorption R(u) = R_paper(u) * exp(-D(u) * k).

    Nonlinearly darkens at stroke intersections (D_total = D_1 + D_2 -> exp(-(D_1+D_2)*k))
    and blends physically over printed template lines/grids.
    For dry graphite (`pencil_weight > 0`), applies a subtle charcoal reflectance floor so
    heavy graphite saturates naturally to charcoal grey rather than wet pitch-black.
    """
    trans = torch.exp(-density.unsqueeze(0) * k_beer_lambert.view(3, 1, 1))
    pw = pencil_weight if isinstance(pencil_weight, Tensor) else torch.tensor(float(pencil_weight), dtype=density.dtype, device=density.device)
    # Pure liquid inks (pw == 0): exact R_paper * exp(-D * k)
    # Pure pencil (pw == 1): R_paper * (0.11 + 0.89 * exp(-D * k)) -> natural charcoal floor
    floor = 0.11 * pw
    effective_trans = floor + (1.0 - floor) * trans
    return paper_rgb_linear * effective_trans


def _rasterize_kinematic_maps(
    sampled: SampledStrokes,
    keep: Tensor,
    x_mm: Tensor,
    y_mm: Tensor,
    base_radius_mm: Tensor,
    pixel_size_mm: float,
    chunk_size: int,
) -> tuple[Tensor, Tensor]:
    """Compute smooth resampling-invariant per-pixel local pressure [0,1] and normalized speed [0,1].

    Used as physical conditioning channels `[pressure_map, speed_map]` for `NeuralInkRefiner`.
    """
    dtype = x_mm.dtype
    device = x_mm.device
    H, W = x_mm.shape

    pos = sampled.pos_mm[keep]
    press = torch.clamp(sampled.pressure[keep], 0.0, 1.0)
    speed_norm = torch.tanh(sampled.velocity_mm_s[keep] / 120.0)
    arc_w = sampled.arc_weight_mm[keep]

    sig = torch.sqrt((1.05 * base_radius_mm) ** 2 + (0.65 * pixel_size_mm) ** 2 + 0.12 ** 2)
    inv_2s2 = 0.5 / (sig * sig)
    norm_w = (0.3989422804014327 / sig) * arc_w

    px_x = x_mm.reshape(1, -1)
    px_y = y_mm.reshape(1, -1)
    P = H * W
    w_sum = torch.zeros((P,), dtype=dtype, device=device)
    p_num = torch.zeros((P,), dtype=dtype, device=device)
    v_num = torch.zeros((P,), dtype=dtype, device=device)

    K = pos.shape[0]
    for start in range(0, K, chunk_size):
        end = min(start + chunk_size, K)
        dx = px_x - pos[start:end, 0:1]
        dy = px_y - pos[start:end, 1:2]
        kern = torch.exp(-(dx * dx + dy * dy) * inv_2s2)
        w = norm_w[start:end, None] * kern
        w_sum = w_sum + w.sum(dim=0)
        p_num = p_num + (w * press[start:end, None]).sum(dim=0)
        v_num = v_num + (w * speed_norm[start:end, None]).sum(dim=0)

    # Smooth support mask so blank paper stays 0.0 while inked regions carry true local averages
    support = torch.tanh(w_sum * 4.0)
    denom = w_sum + 1e-5
    pressure_map = (support * (p_num / denom)).view(H, W)
    speed_map = (support * (v_num / denom)).view(H, W)
    return torch.clamp(pressure_map, 0.0, 1.0), torch.clamp(speed_map, 0.0, 1.0)


def render_r1_tile(
    sampled: SampledStrokes,
    material: Any,
    x_mm: Tensor,
    y_mm: Tensor,
    *,
    pixel_size_mm: float,
    paper_rgb_linear: Tensor | tuple[float, float, float] = (0.97, 0.965, 0.945),
    paper_height: Tensor | None = None,
    seed: int = 42,
    chunk_size: int = 256,
    cull_margin_mm: float = 3.5,
    batch_idx: int = 0,
    return_kinematic_maps: bool = False,
) -> R1TileOutput:
    """Render Tier R1 anisotropic ink deposition & Beer-Lambert reflectance on a local tile."""
    dtype = x_mm.dtype
    device = x_mm.device
    H, W = x_mm.shape

    mat = decode_material(material, batch_idx=batch_idx, dtype=dtype, device=device)

    if isinstance(paper_rgb_linear, Tensor):
        paper_rgb = paper_rgb_linear.to(dtype=dtype, device=device)
        if paper_rgb.ndim == 1:
            paper_rgb = paper_rgb.view(3, 1, 1).expand(3, H, W)
    else:
        paper_rgb = torch.tensor(paper_rgb_linear, dtype=dtype, device=device).view(3, 1, 1).expand(3, H, W)

    if paper_height is None:
        paper_height = paper_heightmap_mm(x_mm, y_mm, seed=seed)
    else:
        paper_height = paper_height.to(dtype=dtype, device=device)

    zero = torch.zeros((H, W), dtype=dtype, device=device)
    if sampled.pos_mm.shape[0] == 0:
        return R1TileOutput(
            density=zero,
            rgb_linear=paper_rgb.clone(),
            alpha=zero,
            indentation=zero,
            paper_height=paper_height,
            pen_weights=mat.pen_weights,
            per_pen_density={},
            pressure_map=zero if return_kinematic_maps else None,
            speed_map=zero if return_kinematic_maps else None,
        )

    keep = _cull_samples_to_tile(sampled, x_mm, y_mm, margin_mm=cull_margin_mm)
    if keep.numel() == 0:
        return R1TileOutput(
            density=zero,
            rgb_linear=paper_rgb.clone(),
            alpha=zero,
            indentation=zero,
            paper_height=paper_height,
            pen_weights=mat.pen_weights,
            per_pen_density={},
            pressure_map=zero if return_kinematic_maps else None,
            speed_map=zero if return_kinematic_maps else None,
        )

    need_all_grad = mat.pen_weights.requires_grad
    w_cpu = mat.pen_weights.detach().cpu().tolist()

    total_density = torch.zeros((H, W), dtype=dtype, device=device)
    total_indent = torch.zeros((H, W), dtype=dtype, device=device)
    per_pen: dict[str, Tensor] = {}

    if need_all_grad or w_cpu[PEN_GEL] > 1e-4:
        d_gel, ind_gel = _render_gel_tile(sampled, keep, x_mm, y_mm, mat, pixel_size_mm, seed, chunk_size)
        total_density = total_density + mat.pen_weights[PEN_GEL] * d_gel
        total_indent = total_indent + mat.pen_weights[PEN_GEL] * ind_gel
        per_pen["gel"] = d_gel

    if need_all_grad or w_cpu[PEN_BALLPOINT] > 1e-4:
        d_bp, ind_bp = _render_ballpoint_tile(sampled, keep, x_mm, y_mm, mat, pixel_size_mm, seed, chunk_size)
        total_density = total_density + mat.pen_weights[PEN_BALLPOINT] * d_bp
        total_indent = total_indent + mat.pen_weights[PEN_BALLPOINT] * ind_bp
        per_pen["ballpoint"] = d_bp

    if need_all_grad or w_cpu[PEN_FOUNTAIN] > 1e-4:
        d_fp, ind_fp = _render_fountain_tile(sampled, keep, x_mm, y_mm, mat, pixel_size_mm, seed, chunk_size)
        total_density = total_density + mat.pen_weights[PEN_FOUNTAIN] * d_fp
        total_indent = total_indent + mat.pen_weights[PEN_FOUNTAIN] * ind_fp
        per_pen["fountain"] = d_fp

    if need_all_grad or w_cpu[PEN_PENCIL] > 1e-4:
        g_out: GraphiteOutput = render_graphite_tile(
            sampled=sampled,
            x_mm=x_mm,
            y_mm=y_mm,
            pixel_size_mm=pixel_size_mm,
            base_radius_mm=mat.base_radius_mm * 1.22,
            softness=mat.pencil_softness,
            grain_contrast=mat.pencil_grain,
            tilt_shading_boost=mat.pencil_tilt_boost,
            smudge_strength=mat.pencil_smudge,
            paper_height=paper_height,
            seed=seed,
            chunk_size=chunk_size,
            cull_margin_mm=cull_margin_mm,
        )
        total_density = total_density + mat.pen_weights[PEN_PENCIL] * g_out.density
        total_indent = total_indent + mat.pen_weights[PEN_PENCIL] * g_out.indentation
        per_pen["pencil"] = g_out.density

    rgb_linear = beer_lambert_composite(
        total_density,
        paper_rgb,
        mat.k_beer_lambert,
        pencil_weight=mat.pen_weights[PEN_PENCIL],
    )
    # Effective visual opacity alpha in [0, 1] (used for transparent PDF overlay export)
    k_mean = mat.k_beer_lambert.mean()
    alpha = 1.0 - torch.exp(-total_density * k_mean)

    pressure_map = None
    speed_map = None
    if return_kinematic_maps:
        pressure_map, speed_map = _rasterize_kinematic_maps(
            sampled, keep, x_mm, y_mm, mat.base_radius_mm, pixel_size_mm, chunk_size
        )

    return R1TileOutput(
        density=total_density,
        rgb_linear=rgb_linear,
        alpha=alpha,
        indentation=total_indent,
        paper_height=paper_height,
        pen_weights=mat.pen_weights,
        per_pen_density=per_pen,
        pressure_map=pressure_map,
        speed_map=speed_map,
    )


def render_r1_motor_ir_tile(
    motor_ir: Any,
    material: Any,
    *,
    tile_origin_mm: tuple[float, float] = (0.0, 0.0),
    tile_size_px: tuple[int, int] = (128, 128),
    dpi: float = 200.0,
    paper_rgb_linear: Tensor | tuple[float, float, float] = (0.97, 0.965, 0.945),
    samples_per_segment: int | None = None,
    samples_per_mm: float = 10.0,
    seed: int = 42,
    return_kinematic_maps: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> R1TileOutput:
    """Convenience entry point sampling MotorIR and rendering Tier R1 on a single tile."""
    from openwriting.renderer.sampling import make_tile_grid_mm

    sampled = sample_motor_ir(
        motor_ir,
        samples_per_segment=samples_per_segment,
        samples_per_mm=samples_per_mm,
        dtype=dtype,
        device=device,
    )
    x_mm, y_mm, px_mm = make_tile_grid_mm(
        tile_origin_mm, tile_size_px, dpi, dtype=dtype, device=sampled.pos_mm.device
    )
    return render_r1_tile(
        sampled=sampled,
        material=material,
        x_mm=x_mm,
        y_mm=y_mm,
        pixel_size_mm=px_mm,
        paper_rgb_linear=paper_rgb_linear,
        seed=seed,
        return_kinematic_maps=return_kinematic_maps,
    )
