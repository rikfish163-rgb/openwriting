"""Tier R2: Finite-layer Kubelka-Munk optical mixing, paper micro-relief / pen
indentation normal map, and material-dependent specular sheen.

Mathematical formulation:
1. Overflow-free finite-layer Kubelka-Munk two-flux reflectance for pigment layer
   of optical thickness X = D(u) with absorption K and scattering S over substrate R_g:
       bS = sqrt(K^2 + 2*K*S + eps^2)
       e  = exp(-2 * bS * X) in (0, 1]
       R_KM(X) = [ S*(1 - e) - R_g * ((S + K)*(1 - e) - bS*(1 + e)) ]
               / [ (S + K)*(1 - e) + bS*(1 + e) - R_g * S*(1 - e) ]
   Properties:
     - Exact limit S -> 0 with K = 0.5 * k_BL yields R_KM(X) = R_g * exp(-k_BL * X)
       (exact Beer-Lambert law for transparent dyes!).
     - Exact limit X = 0 yields R_KM(0) = R_g (zero alteration where no ink is deposited!).
     - Exact limit X -> inf with S > 0 yields R_inf = 1 + K/S - sqrt((K/S)^2 + 2 K/S)
       (realistic opaque/semi-opaque pigment hiding over printed lines/grids!).
     - Overflow-free for arbitrarily large X and C^inf differentiable!
2. Paper micro-relief + pen nib groove indentation normal map.
3. Material-dependent Blinn-Phong microfacet specular sheen under angled directional light
   (glossy gel / waxy ballpoint / pooled fountain sheen / broad metallic graphite).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from openwriting.renderer.r1_deposition import (
    DecodedMaterial,
    PEN_BALLPOINT,
    PEN_FOUNTAIN,
    PEN_GEL,
    PEN_PENCIL,
    R1TileOutput,
    decode_material,
)


@dataclass
class R2TileOutput:
    """Output of Tier R2 optical mixing, surface micro-relief, and specular shading."""

    rgb_linear: Tensor          # [3, H, W] physically shaded linear-RGB reflectance
    albedo_rgb_linear: Tensor   # [3, H, W] Kubelka-Munk diffuse albedo before lighting/specular
    normal_map: Tensor          # [3, H, W] unit surface normal (nx, ny, nz) from relief + indentation
    specular_map: Tensor        # [3, H, W] material-dependent specular sheen contribution
    surface_height_mm: Tensor   # [H, W] combined paper relief - pen indentation height in mm
    density: Tensor             # [H, W] underlying ink optical density D(u)
    alpha: Tensor               # [H, W] effective visual ink opacity mask in [0, 1]


def kubelka_munk_ks_from_color(
    ink_rgb_linear: Tensor,
    k_beer_lambert: Tensor,
    opacity: Tensor | float,
    *,
    scattering_gain: float = 1.8,
) -> tuple[Tensor, Tensor]:
    """Convert target linear RGB color + pigment opacity into Kubelka-Munk (K, S) coefficients.

    When opacity == 0: S = 0 and K = 0.5 * k_beer_lambert (exact transparent Beer-Lambert).
    When opacity -> 1: K/S = (1 - R_inf)^2 / (2 R_inf) so thick strokes converge to R_inf = ink_rgb_linear.
    """
    op = opacity if isinstance(opacity, Tensor) else torch.tensor(float(opacity), dtype=ink_rgb_linear.dtype, device=ink_rgb_linear.device)
    op = torch.clamp(op, 0.0, 1.0)
    r_inf = torch.clamp(ink_rgb_linear, min=1e-3, max=0.995)

    # Exact Kubelka-Munk K/S ratio for infinite-thickness reflectance r_inf:
    # K_opaque = S * (1 - r_inf)^2 / (2 * r_inf) so thick pigment never washes out lighter than r_inf
    ks_ratio = ((1.0 - r_inf) ** 2) / (2.0 * r_inf)
    S = op * scattering_gain * torch.ones_like(r_inf)
    K_opaque = S * ks_ratio
    K_transparent = 0.5 * k_beer_lambert
    K = (1.0 - op) * K_transparent + K_opaque
    return K, S


def kubelka_munk_reflectance(
    density: Tensor,
    substrate_rgb_linear: Tensor,
    K_rgb: Tensor,
    S_rgb: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """Overflow-free finite-layer Kubelka-Munk optical reflectance [3, H, W].

    Args:
        density: [H, W] non-negative optical thickness X = D(u).
        substrate_rgb_linear: [3, H, W] underlying paper + printed template reflectance R_g.
        K_rgb: [3] spectral absorption coefficient K >= 0.
        S_rgb: [3] spectral scattering coefficient S >= 0.

    Returns:
        [3, H, W] linear RGB reflectance in [0, 1].
    """
    X = torch.clamp(density, min=0.0).unsqueeze(0)        # [1, H, W]
    K = torch.clamp(K_rgb, min=0.0).view(3, 1, 1)         # [3, 1, 1]
    S = torch.clamp(S_rgb, min=0.0).view(3, 1, 1)         # [3, 1, 1]
    R_g = torch.clamp(substrate_rgb_linear, 0.0, 1.0)     # [3, H, W]

    # bS = sqrt(K^2 + 2*K*S + eps^2) > 0 everywhere
    bS = torch.sqrt(K * K + 2.0 * K * S + eps * eps)
    # Clamp exponent smoothly to avoid any numerical edge issues; exp(-2*bS*X) in (0, 1]
    u = torch.clamp(bS * X, max=40.0)
    e = torch.exp(-2.0 * u)

    one_minus_e = 1.0 - e
    one_plus_e = 1.0 + e
    SK = S + K

    num = S * one_minus_e - R_g * (SK * one_minus_e - bS * one_plus_e)
    den = SK * one_minus_e + bS * one_plus_e - R_g * S * one_minus_e
    R_km = num / torch.clamp(den, min=eps)
    return torch.clamp(R_km, 0.0, 1.0)


def _gaussian_blur_2d(field: Tensor, sigma_px: float = 1.2) -> Tensor:
    """Separable smooth 2D Gaussian blur for [H, W] tensor (differentiable, replicate-padded)."""
    if sigma_px <= 1e-3:
        return field
    radius = max(1, int(round(2.5 * sigma_px)))
    coords = torch.arange(-radius, radius + 1, dtype=field.dtype, device=field.device)
    k1d = torch.exp(-0.5 * (coords / sigma_px) ** 2)
    k1d = k1d / k1d.sum()
    x = field.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    x = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    x = F.conv2d(x, k1d.view(1, 1, 1, -1))
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    x = F.conv2d(x, k1d.view(1, 1, -1, 1))
    return x.squeeze(0).squeeze(0)


def compute_surface_normal_map(
    paper_height: Tensor,
    indentation: Tensor,
    pixel_size_mm: float,
    *,
    density: Tensor | None = None,
    paper_relief_mm: Tensor | float = 0.018,
    indent_depth_mm: Tensor | float = 0.045,
    meniscus_height_mm: Tensor | float = 0.0,
) -> tuple[Tensor, Tensor]:
    """Compute physical surface height (mm) and unit normal map [3, H, W] from paper relief,
    pen indentation groove, and optional positive ink-meniscus pooling relief.

    Thick gel / fountain pooling beads (顿笔) sit slightly proud (+Z) atop the recessed
    paper indentation trough (-Z), creating realistic convex meniscus rim slopes that catch
    angled specular highlights while dry graphite pencil contributes zero liquid meniscus.

    Args:
        paper_height: [H, W] normalized procedural paper micro-relief in [0, 1].
        indentation: [H, W] pen tip indentation depth proxy in [0, 1].
        pixel_size_mm: physical pixel spacing in mm.
        density: Optional [H, W] optical density D(u) driving positive ink-meniscus relief.
        paper_relief_mm: Amplitude of cellulose paper micro-relief in mm.
        indent_depth_mm: Maximum nib groove depth in mm.
        meniscus_height_mm: Maximum positive ink-meniscus bead elevation in mm (0 for pencil).

    Returns:
        normal_map: [3, H, W] unit normals (nx, ny, nz), with +Z pointing out of the page.
        surface_height_mm: [H, W] surface elevation in mm.
    """
    smooth_indent = _gaussian_blur_2d(indentation, sigma_px=1.25)
    height_mm = paper_relief_mm * (paper_height - 0.5) - indent_depth_mm * smooth_indent

    if density is not None:
        # Positive convex meniscus bead weighted strongly on thick 顿笔 pooling regions
        d_pos = torch.clamp(density, min=0.0)
        meniscus_raw = torch.tanh(d_pos * 0.65) * (0.35 + 0.65 * torch.sigmoid((d_pos - 1.15) * 2.4))
        smooth_meniscus = _gaussian_blur_2d(meniscus_raw, sigma_px=0.65)
        height_mm = height_mm + meniscus_height_mm * smooth_meniscus

    # Replicate-padded central differences for dz/dx and dz/dy
    h4 = height_mm.unsqueeze(0).unsqueeze(0)
    h_pad = F.pad(h4, (1, 1, 1, 1), mode="replicate").squeeze(0).squeeze(0)

    dz_dx = (h_pad[1:-1, 2:] - h_pad[1:-1, :-2]) / (2.0 * pixel_size_mm)
    dz_dy = (h_pad[2:, 1:-1] - h_pad[:-2, 1:-1]) / (2.0 * pixel_size_mm)

    # Surface normal = normalize(-dz/dx, -dz/dy, 1)
    ones = torch.ones_like(dz_dx)
    n_raw = torch.stack((-dz_dx, -dz_dy, ones), dim=0)  # [3, H, W]
    n_norm = torch.sqrt((n_raw * n_raw).sum(dim=0, keepdim=True) + 1e-8)
    return n_raw / n_norm, height_mm


def apply_r2_tile(
    r1_out: R1TileOutput,
    paper_rgb_linear: Tensor,
    material: Any,
    *,
    pixel_size_mm: float,
    use_kubelka_munk: bool = True,
    light_dir: tuple[float, float, float] = (-0.42, -0.35, 0.84),
    view_dir: tuple[float, float, float] = (0.05, 0.14, 0.99),
    enable_specular: bool = True,
    enable_relief: bool = True,
    relief_strength: float = 1.0,
    specular_strength: float = 1.0,
    batch_idx: int = 0,
) -> R2TileOutput:
    """Elevate a Tier R1 tile to Tier R2 with Kubelka-Munk optics, relief normals, and specular sheen."""
    dtype = r1_out.density.dtype
    device = r1_out.density.device
    H, W = r1_out.density.shape

    mat: DecodedMaterial = decode_material(material, batch_idx=batch_idx, dtype=dtype, device=device)

    if paper_rgb_linear.ndim == 1:
        paper_rgb = paper_rgb_linear.to(dtype=dtype, device=device).view(3, 1, 1).expand(3, H, W)
    else:
        paper_rgb = paper_rgb_linear.to(dtype=dtype, device=device)

    # 1. Optical mixing: finite-layer Kubelka-Munk OR pure R1 Beer-Lambert
    if use_kubelka_munk:
        # For graphite pencil, lift r_inf slightly to realistic charcoal reflectance
        r_inf = torch.lerp(
            mat.ink_rgb_linear,
            torch.clamp(0.11 + 0.82 * mat.ink_rgb_linear, 0.11, 0.95),
            mat.pen_weights[PEN_PENCIL],
        )
        K_rgb, S_rgb = kubelka_munk_ks_from_color(r_inf, mat.k_beer_lambert, mat.km_opacity)
        albedo = kubelka_munk_reflectance(r1_out.density, paper_rgb, K_rgb, S_rgb)
    else:
        albedo = r1_out.rgb_linear

    # 2. Surface micro-relief + pen indentation groove + positive ink-meniscus pooling relief
    # Gel pen forms the most pronounced positive glossy bead; fountain pools subtly; pencil has zero liquid meniscus!
    meniscus_scale_vec = torch.tensor([0.055, 0.022, 0.032, 0.0], dtype=dtype, device=device)
    meniscus_height_mm = (mat.pen_weights * meniscus_scale_vec).sum() * relief_strength

    normal_map, height_mm = compute_surface_normal_map(
        r1_out.paper_height,
        r1_out.indentation,
        pixel_size_mm=pixel_size_mm,
        density=r1_out.density,
        paper_relief_mm=mat.paper_relief_mm * relief_strength,
        indent_depth_mm=mat.indent_depth_mm * relief_strength,
        meniscus_height_mm=meniscus_height_mm,
    )

    # Normalize light & view directions
    l_vec = torch.tensor(light_dir, dtype=dtype, device=device)
    l_vec = l_vec / torch.linalg.norm(l_vec)
    v_vec = torch.tensor(view_dir, dtype=dtype, device=device)
    v_vec = v_vec / torch.linalg.norm(v_vec)
    h_vec = l_vec + v_vec
    h_vec = h_vec / torch.linalg.norm(h_vec)

    # 3. Micro-relief diffuse modulation (normalized by flat paper l_z so mean brightness is preserved)
    if enable_relief and relief_strength > 0.0:
        n_dot_l = torch.clamp((normal_map * l_vec.view(3, 1, 1)).sum(dim=0), min=0.0)
        rel_diff = n_dot_l / torch.clamp(l_vec[2], min=0.2)
        # Subtle micro-relief contrast (paper tooth + grooved stroke rim catch light/shadow!)
        diffuse_mod = 0.82 + 0.18 * torch.clamp(rel_diff, 0.5, 1.5)
        shaded_diffuse = albedo * diffuse_mod.unsqueeze(0)
    else:
        shaded_diffuse = albedo

    # 4. Material-dependent specular sheen (subtle realistic dielectric Fresnel gloss under
    # angled light — crisp meniscus glints without washing out dark ink cores!)
    if enable_specular and specular_strength > 0.0:
        n_dot_h = torch.clamp((normal_map * h_vec.view(3, 1, 1)).sum(dim=0), min=0.0)
        w = mat.pen_weights

        # Physically calibrated dielectric Fresnel peaks (F0 ~ 0.04-0.06) + raised meniscus rim
        # sheen boost on thick gel/fountain 顿笔 beads without washing out flat ink cores!
        meniscus_boost = 1.0 + 0.55 * torch.sigmoid((r1_out.density - 1.35) * 2.5)
        gloss_gel = 0.055 * meniscus_boost * (1.0 - torch.exp(-r1_out.density * 1.4)) * torch.pow(n_dot_h, 92.0 / mat.specular_roughness)
        gloss_bp = 0.050 * (1.0 - torch.exp(-r1_out.density * 1.8)) * torch.pow(n_dot_h, 64.0 / mat.specular_roughness)
        fountain_pool_mask = torch.sigmoid((r1_out.density - 1.35) * 3.0)
        gloss_fp = 0.024 * meniscus_boost * fountain_pool_mask * torch.pow(n_dot_h, 48.0 / mat.specular_roughness)
        gloss_pencil = 0.065 * (1.0 - torch.exp(-r1_out.density * 1.5)) * torch.pow(n_dot_h, 18.0 / mat.specular_roughness)

        spec_scalar = (
            w[PEN_GEL] * gloss_gel
            + w[PEN_BALLPOINT] * gloss_bp
            + w[PEN_FOUNTAIN] * gloss_fp
            + w[PEN_PENCIL] * gloss_pencil
        ) * mat.specular_gloss * specular_strength

        # Dielectric inks reflect mostly neutral white light; graphite adds slight warm-metallic tint
        spec_tint = torch.tensor([1.0, 0.99, 0.97], dtype=dtype, device=device).view(3, 1, 1)
        specular_map = spec_scalar.unsqueeze(0) * spec_tint
    else:
        specular_map = torch.zeros_like(albedo)

    rgb_linear = torch.clamp(shaded_diffuse + specular_map, 0.0, 1.0)
    return R2TileOutput(
        rgb_linear=rgb_linear,
        albedo_rgb_linear=albedo,
        normal_map=normal_map,
        specular_map=specular_map,
        surface_height_mm=height_mm,
        density=r1_out.density,
        alpha=r1_out.alpha,
    )
