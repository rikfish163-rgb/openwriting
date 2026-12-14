"""Physical graphite / pencil deposition model (`graphite.py`).

Unlike liquid inks (gel, ballpoint, fountain), dry graphite transfers mechanically
by shearing microscopic carbon flakes onto elevated paper cellulose peaks:
  1. Zero liquid pooling (no wet start/stop/turn ink pools or corner blobs).
  2. Modulated strongly by a tile-consistent, world-space procedural paper heightmap
     micro-roughness: paper peaks catch graphite first while valleys stay bright at
     light/medium pressure ("paper tooth").
  3. Tilt-sensitive directional shading: tilting the pencil widens the elliptical
     contact footprint along the tilt vector, producing broad textured side-shading.
  4. Light directional smudge: soft low-amplitude graphite dust smear along motion/hand
     drag direction.
  5. Charcoal reflectance floor & dry optical mixing: graphite cannot absorb 100% of
     light like black liquid dye; it saturates to a characteristic dark graphite grey.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from openwriting.renderer.sampling import SampledStrokes, fbm_2d_mm, value_noise_2d_mm


@dataclass
class GraphiteOutput:
    """Intermediate physical outputs from the dry graphite deposition model."""

    density: Tensor           # [H, W] effective graphite optical density (zero liquid pooling)
    coverage: Tensor          # [H, W] particulate surface coverage in [0, 1]
    contact_load: Tensor      # [H, W] unmodulated mechanical lead contact load
    smudge_density: Tensor    # [H, W] soft smeared graphite dust density
    paper_height: Tensor      # [H, W] procedural paper micro-roughness heightmap in [0, 1]
    indentation: Tensor       # [H, W] mechanical groove indentation depth proxy


def paper_heightmap_mm(
    x_mm: Tensor,
    y_mm: Tensor,
    *,
    seed: int = 42,
    tooth_freq_per_mm: float = 5.5,
    fiber_freq_per_mm: float = 2.4,
) -> Tensor:
    """Deterministic, tile-consistent procedural paper surface heightmap in [0, 1].

    Combines fine paper tooth (high-frequency peaks where graphite catches),
    medium cellulose fiber bumps, and subtle anisotropic paper-machine grain.
    Pure function of physical coordinates (x_mm, y_mm), so it is 100% seamless
    across compositor tiles and 100% invariant to stroke resampling.
    """
    # Fine tooth micro-peaks (~0.18 mm scale, crisply resolved at 150-300 DPI)
    tooth = fbm_2d_mm(
        x_mm, y_mm,
        base_freq_per_mm=tooth_freq_per_mm,
        octaves=3,
        lacunarity=1.95,
        gain=0.58,
        seed=seed + 101,
    )
    # Slightly anisotropic cellulose fibers
    fibers = fbm_2d_mm(
        x_mm, y_mm,
        base_freq_per_mm=fiber_freq_per_mm,
        octaves=3,
        lacunarity=2.05,
        gain=0.50,
        seed=seed + 307,
        anisotropy_xy=(1.0, 2.1),
    )
    # Crisp micro-peaks layer
    micro = value_noise_2d_mm(x_mm, y_mm, frequency_per_mm=tooth_freq_per_mm * 1.9, seed=seed + 709)
    # Center and stretch contrast gently across [0, 1] so paper peaks & valleys are distinct
    raw = 0.50 * tooth + 0.25 * fibers + 0.25 * micro
    height = 0.5 + 1.85 * (raw - 0.5)
    return torch.clamp(height, 0.0, 1.0)


def render_graphite_tile(
    sampled: SampledStrokes,
    x_mm: Tensor,
    y_mm: Tensor,
    *,
    pixel_size_mm: float,
    base_radius_mm: Tensor | float = 0.24,
    softness: Tensor | float = 1.0,
    grain_contrast: Tensor | float = 1.0,
    tilt_shading_boost: Tensor | float = 1.0,
    smudge_strength: Tensor | float = 0.14,
    paper_height: Tensor | None = None,
    seed: int = 42,
    chunk_size: int = 256,
    cull_margin_mm: float = 3.5,
) -> GraphiteOutput:
    """Evaluate the physical dry-graphite deposition field on a tile.

    Strict invariants:
      - Zero wet liquid pooling: speed drops, stroke ends, and sharp turns do NOT
        produce wet ink blobs or dark pooling rings.
      - Resampling-invariant: uses exact arc-length weights `sampled.arc_weight_mm`
        with longitudinal Gaussian normalization and world-space paper heightmap.
    """
    dtype = x_mm.dtype
    device = x_mm.device
    H, W = x_mm.shape

    if paper_height is None:
        paper_height = paper_heightmap_mm(x_mm, y_mm, seed=seed)
    else:
        paper_height = paper_height.to(dtype=dtype, device=device)

    N = sampled.pos_mm.shape[0]
    if N == 0:
        zero = torch.zeros((H, W), dtype=dtype, device=device)
        return GraphiteOutput(
            density=zero,
            coverage=zero,
            contact_load=zero,
            smudge_density=zero,
            paper_height=paper_height,
            indentation=zero,
        )

    base_r = base_radius_mm if isinstance(base_radius_mm, Tensor) else torch.tensor(float(base_radius_mm), dtype=dtype, device=device)
    soft_t = softness if isinstance(softness, Tensor) else torch.tensor(float(softness), dtype=dtype, device=device)
    grain_t = grain_contrast if isinstance(grain_contrast, Tensor) else torch.tensor(float(grain_contrast), dtype=dtype, device=device)
    tilt_boost = tilt_shading_boost if isinstance(tilt_shading_boost, Tensor) else torch.tensor(float(tilt_shading_boost), dtype=dtype, device=device)
    smudge_t = smudge_strength if isinstance(smudge_strength, Tensor) else torch.tensor(float(smudge_strength), dtype=dtype, device=device)

    # Spatial culling to tile bounding box
    with torch.no_grad():
        x0 = float(x_mm[0, 0].item()) - cull_margin_mm
        x1 = float(x_mm[0, -1].item()) + cull_margin_mm
        y0 = float(y_mm[0, 0].item()) - cull_margin_mm
        y1 = float(y_mm[-1, 0].item()) + cull_margin_mm
        px = sampled.pos_mm[:, 0]
        py = sampled.pos_mm[:, 1]
        in_box = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
        keep = torch.nonzero(in_box, as_tuple=False).squeeze(-1)

    if keep.numel() == 0:
        zero = torch.zeros((H, W), dtype=dtype, device=device)
        return GraphiteOutput(
            density=zero,
            coverage=zero,
            contact_load=zero,
            smudge_density=zero,
            paper_height=paper_height,
            indentation=zero,
        )

    pos = sampled.pos_mm[keep]            # [K, 2]
    tan = sampled.tangent[keep]           # [K, 2]
    press = torch.clamp(sampled.pressure[keep], 0.0, 1.0)  # [K]
    tilt = sampled.tilt_xy[keep]          # [K, 2]
    arc_w = sampled.arc_weight_mm[keep]   # [K]

    # Tilt-driven elliptical contact footprint:
    # Vertical pencil (|tilt| ~ 0) -> crisp sharp point; tilted pencil -> wide directional shading!
    tilt_mag = torch.sqrt((tilt * tilt).sum(dim=-1) + 1e-6)  # [K]
    # Unit direction of tilt (fall back smoothly to tangent when tilt ~ 0)
    tilt_dir = tilt / tilt_mag.unsqueeze(-1)
    blend = torch.clamp(tilt_mag / 0.15, 0.0, 1.0).unsqueeze(-1)
    e1 = blend * tilt_dir + (1.0 - blend) * tan
    e1 = e1 / torch.sqrt((e1 * e1).sum(dim=-1, keepdim=True) + 1e-8)
    e2 = torch.stack((-e1[:, 1], e1[:, 0]), dim=-1)

    # Footprint semi-axes in mm:
    # Minor axis stays crisp; major axis widens substantially with tilt for shading!
    aa_mm = 0.42 * pixel_size_mm
    r_tip = base_r * (0.68 + 0.55 * press)
    sigma_minor = torch.sqrt((0.55 * r_tip) ** 2 + aa_mm * aa_mm)
    sigma_major = torch.sqrt((0.55 * r_tip * (1.0 + 2.2 * tilt_boost * torch.clamp(tilt_mag, 0.0, 1.2))) ** 2 + aa_mm * aa_mm)

    # Covariance Q = sigma_major^2 e1 e1^T + sigma_minor^2 e2 e2^T + sigma_long^2 tan tan^T
    # Adding longitudinal variance strictly along stroke tangent T guarantees smooth quadrature
    # convergence (< 1% resampling error) with ZERO widening of cross-stroke width N^T Q N!
    sl_sq = (0.45 * pixel_size_mm) ** 2 + 0.15 ** 2
    s1_sq = sigma_major * sigma_major
    s2_sq = sigma_minor * sigma_minor
    c11 = e1[:, 0] * e1[:, 0] * s1_sq + e2[:, 0] * e2[:, 0] * s2_sq + tan[:, 0] * tan[:, 0] * sl_sq
    c12 = e1[:, 0] * e1[:, 1] * s1_sq + e2[:, 0] * e2[:, 1] * s2_sq + tan[:, 0] * tan[:, 1] * sl_sq
    c22 = e1[:, 1] * e1[:, 1] * s1_sq + e2[:, 1] * e2[:, 1] * s2_sq + tan[:, 1] * tan[:, 1] * sl_sq

    det = torch.clamp(c11 * c22 - c12 * c12, min=1e-10)
    q11 = c22 / det
    q12 = -c12 / det
    q22 = c11 / det

    # Exact longitudinal line-integral normalization: sqrt(T^T Q^{-1} T / (2*pi))
    t_q_t = tan[:, 0] * tan[:, 0] * q11 + 2.0 * tan[:, 0] * tan[:, 1] * q12 + tan[:, 1] * tan[:, 1] * q22
    long_norm = torch.sqrt(torch.clamp(t_q_t, min=1e-6) / (2.0 * 3.141592653589793))

    # Mechanical abrasion rate: purely pressure + tilt-area dilution (NO liquid start/stop/turn pooling!)
    # Tilting spreads the same force over a wider area -> softer, more textured shading
    tilt_dilution = 1.0 / (1.0 + 0.95 * tilt_boost * torch.clamp(tilt_mag, 0.0, 1.2))
    # Gentle saturation with pressure (HB..4B softness)
    deposition_rate = (0.72 * soft_t) * (0.18 + 0.92 * torch.pow(press + 1e-4, 0.85)) * tilt_dilution
    amp = deposition_rate * long_norm * arc_w  # [K]

    # Indentation pressure weight (firm pencil tip grooves paper when vertical & pressed hard)
    indent_amp = (press * press * tilt_dilution) * long_norm * arc_w

    # Light smudge footprint: slightly wider, offset gently along tangent + slight downward-right hand drag
    smudge_offset_mm = 0.22 * (0.6 * tan + 0.4 * torch.tensor([0.75, 0.45], dtype=dtype, device=device))
    smudge_pos = pos + smudge_offset_mm
    smudge_sig = torch.sqrt((sigma_major * 2.1) ** 2 + (0.28 ** 2))
    smudge_inv_2s2 = 0.5 / (smudge_sig * smudge_sig)
    smudge_amp = (smudge_t * 0.16 * soft_t) * (press + 0.15) * (0.3989422804014327 / smudge_sig) * arc_w

    # Chunked rasterization over tile pixels
    px_x = x_mm.reshape(1, -1)  # [1, P]
    px_y = y_mm.reshape(1, -1)  # [1, P]
    P = H * W

    load_flat = torch.zeros((P,), dtype=dtype, device=device)
    press_num_flat = torch.zeros((P,), dtype=dtype, device=device)
    indent_flat = torch.zeros((P,), dtype=dtype, device=device)
    smudge_flat = torch.zeros((P,), dtype=dtype, device=device)

    K = pos.shape[0]
    for start in range(0, K, chunk_size):
        end = min(start + chunk_size, K)
        dx = px_x - pos[start:end, 0:1]  # [C, P]
        dy = px_y - pos[start:end, 1:2]  # [C, P]
        quad = q11[start:end, None] * dx * dx + 2.0 * q12[start:end, None] * dx * dy + q22[start:end, None] * dy * dy
        kern = torch.exp(-0.5 * quad)
        w_contrib = amp[start:end, None] * kern
        load_flat = load_flat + w_contrib.sum(dim=0)
        press_num_flat = press_num_flat + (w_contrib * press[start:end, None]).sum(dim=0)
        indent_flat = indent_flat + (indent_amp[start:end, None] * kern).sum(dim=0)

        # Light smudge accumulation
        sdx = px_x - smudge_pos[start:end, 0:1]
        sdy = px_y - smudge_pos[start:end, 1:2]
        skern = torch.exp(-(sdx * sdx + sdy * sdy) * smudge_inv_2s2[start:end, None])
        smudge_flat = smudge_flat + (smudge_amp[start:end, None] * skern).sum(dim=0)

    contact_load = load_flat.view(H, W)
    # Local pressure field is 0th-order resampling-invariant (ratio of two arc-length integrals)
    local_press = (press_num_flat / (load_flat + 1e-6)).view(H, W)
    indentation = torch.tanh(indent_flat.view(H, W) * 1.4)
    smudge_raw = smudge_flat.view(H, W)

    # Peak-selective mechanical abrasion transfer modulated by procedural paper heightmap!
    # Local contact pressure governs how deeply graphite penetrates paper valleys:
    # light pressure catches only paper peaks; heavy pressure fills valleys.
    # Linear in contact_load -> strictly resampling-invariant!
    threshold = 0.66 - 0.36 * torch.clamp(local_press, 0.0, 1.0)
    sharpness = 6.5 + 4.5 * torch.clamp(grain_t, 0.2, 2.5)
    peak_catch = torch.sigmoid(sharpness * (paper_height - threshold))

    tooth_factor = 0.10 + 1.50 * peak_catch
    core_density = contact_load * tooth_factor

    # Smudge settles lightly across both peaks and upper valleys (gentler grain modulation)
    smudge_density = smudge_raw * (0.45 + 0.65 * paper_height)

    # Dry graphite optical density (strictly linear in arc-length integral -> resampling-invariant;
    # charcoal optical floor is enforced in Beer-Lambert / Kubelka-Munk reflectance!)
    density = core_density + smudge_density
    coverage = 1.0 - torch.exp(-density * 1.35)

    return GraphiteOutput(
        density=density,
        coverage=coverage,
        contact_load=contact_load,
        smudge_density=smudge_density,
        paper_height=paper_height,
        indentation=indentation,
    )
