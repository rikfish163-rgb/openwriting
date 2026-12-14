"""Unified photographed-mode smartphone camera acquisition pipeline (`camera.py`).

Crucial physical design invariant:
The entire page (printed template + paper + synthesized handwriting ALREADY composited
together in linear reflectance space) passes through ONE unified camera pipeline so
every physical optical distortion affects printed content and handwriting identically:
  1. 3D page surface curl + handheld perspective tilt + radial lens distortion
     (evaluated in a single differentiable `grid_sample` pass to avoid double-resampling!).
  2. Curl-aware desk lamp illumination gradient + radial lens vignetting (in linear light).
  3. Optical lens PSF softness (differentiable Gaussian blur).
  4. Ambient lighting color temperature / white balance shift.
  5. Heteroscedastic smartphone CMOS sensor noise (Poisson shot + Gaussian read noise).
  6. sRGB OETF encoding + real JPEG compression round-trip.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor


@dataclass
class CameraConfig:
    """Physical parameters for smartphone photographed-document acquisition."""

    # Page curl & camera geometry
    curl_amplitude: float = 0.018          # normalized page curl wave amplitude
    curl_freq: float = 1.15                # curl spatial wave frequency across page
    perspective_pitch_deg: float = 4.0     # top-to-bottom camera tilt in degrees
    perspective_yaw_deg: float = -2.2      # left-to-right camera yaw in degrees
    in_plane_roll_deg: float = 0.8         # subtle handheld rotation in degrees
    lens_k1: float = -0.022                # radial barrel (<0) / pincushion (>0) distortion
    zoom: float = 1.04                     # slight crop-in so curled page fills frame cleanly

    # Desk illumination, geometrically coupled 3D paper crease & vignetting
    light_center_xy: tuple[float, float] = (0.28, 0.22)  # normalized lamp position (x, y) in [0, 1]
    illumination_gradient: float = 0.20    # directional desk lamp falloff strength
    vignette_strength: float = 0.13        # lens corner darkening
    crease_strength: float = 0.032         # coupled 3D paper fold height/shading amplitude
    crease_y_norm: float = 0.51            # horizontal fold location in [0, 1] (e.g. folded A4 sheet)
    crease_angle_deg: float = 1.2          # slight diagonal tilt of physical fold crease
    crease_width_norm: float = 0.035       # half-width of the C^1 fold ridge profile
    exposure_gain: float = 0.97            # linear exposure scaling

    # Lens PSF, corner optical falloff, lateral chromatic aberration & color temperature
    psf_sigma_px: float = 0.30             # sharp center optical PSF blur in pixels
    corner_psf_sigma_px: float = 0.85      # additional corner lens softening sigma in pixels
    chromatic_aberration_px: float = 0.55  # radial R/B lateral chromatic shift (~0.3-0.8 px at corners)
    color_temp_k: float = 5200.0           # illumination color temperature in Kelvin (3500..7500)

    # Sensor noise & JPEG compression
    shot_noise_std: float = 0.011          # Poisson-like signal-dependent CMOS noise
    read_noise_std: float = 0.0035         # signal-independent dark read noise (keeps deep blacks clean)
    jpeg_quality: int = 90                 # JPEG compression quality (1..100)
    apply_jpeg: bool = True                # disable during pure differentiable autograd training

    # Out-of-page desk backdrop reflectance (if perspective reveals tiny border)
    desk_rgb_linear: tuple[float, float, float] = (0.24, 0.20, 0.16)

    @classmethod
    def from_seed(cls, seed: int) -> "CameraConfig":
        """Sample a realistic smartphone desk-capture configuration deterministically from seed."""
        rng = np.random.default_rng(int(seed) + 7919)
        return cls(
            curl_amplitude=float(rng.uniform(0.008, 0.024)),
            curl_freq=float(rng.uniform(0.85, 1.45)),
            perspective_pitch_deg=float(rng.uniform(-5.5, 5.5)),
            perspective_yaw_deg=float(rng.uniform(-4.0, 4.0)),
            in_plane_roll_deg=float(rng.uniform(-1.5, 1.5)),
            lens_k1=float(rng.uniform(-0.028, -0.006)),
            zoom=1.05,
            light_center_xy=(float(rng.uniform(0.14, 0.86)), float(rng.uniform(0.10, 0.42))),
            illumination_gradient=float(rng.uniform(0.15, 0.26)),
            vignette_strength=float(rng.uniform(0.09, 0.18)),
            crease_strength=float(rng.uniform(0.018, 0.045)),
            crease_y_norm=float(rng.uniform(0.44, 0.56)),
            crease_angle_deg=float(rng.uniform(-2.2, 2.2)),
            crease_width_norm=float(rng.uniform(0.026, 0.044)),
            exposure_gain=float(rng.uniform(0.93, 1.01)),
            psf_sigma_px=float(rng.uniform(0.24, 0.38)),
            corner_psf_sigma_px=float(rng.uniform(0.65, 1.10)),
            chromatic_aberration_px=float(rng.uniform(0.32, 0.76)),
            color_temp_k=float(rng.uniform(4400.0, 6200.0)),
            shot_noise_std=float(rng.uniform(0.008, 0.015)),
            read_noise_std=float(rng.uniform(0.0025, 0.0050)),
            jpeg_quality=int(rng.integers(87, 94)),
            apply_jpeg=True,
        )


def linear_to_srgb(rgb_linear: Tensor) -> Tensor:
    """IEC 61966-2-1 exact linear-RGB -> sRGB transfer function (differentiable)."""
    x = torch.clamp(rgb_linear, 0.0, 1.0)
    # Smooth safe floor for power derivative at 0
    low = 12.92 * x
    high = 1.055 * torch.pow(torch.clamp(x, min=1e-7), 1.0 / 2.4) - 0.055
    return torch.where(x <= 0.0031308, low, high)


def srgb_to_linear(rgb_srgb: Tensor) -> Tensor:
    """IEC 61966-2-1 exact sRGB -> linear-RGB transfer function (differentiable)."""
    x = torch.clamp(rgb_srgb, 0.0, 1.0)
    low = x / 12.92
    high = torch.pow(torch.clamp((x + 0.055) / 1.055, min=1e-7), 2.4)
    return torch.where(x <= 0.04045, low, high)


def color_temperature_gains(temp_k: float, *, dtype: torch.dtype, device: torch.device) -> Tensor:
    """Compute linear-RGB white-balance gains relative to D65 (6500K) using Tanner approximation."""
    t = max(2000.0, min(12000.0, float(temp_k))) / 100.0
    if t <= 66.0:
        r = 255.0
        g = 99.4708025861 * math.log(t) - 161.1195681661
        b = 0.0 if t <= 19.0 else 138.5177312231 * math.log(t - 10.0) - 305.0447927307
    else:
        r = 329.698727446 * ((t - 60.0) ** -0.1332047592)
        g = 288.1221695283 * ((t - 60.0) ** -0.0755148492)
        b = 255.0
    rgb_srgb = torch.tensor(
        [max(0.0, min(255.0, r)) / 255.0, max(0.0, min(255.0, g)) / 255.0, max(0.0, min(255.0, b)) / 255.0],
        dtype=dtype,
        device=device,
    )
    rgb_lin = srgb_to_linear(rgb_srgb)
    # Normalize luminance gain to 1.0 so color temperature shifts hue without altering exposure
    luma = 0.2126 * rgb_lin[0] + 0.7152 * rgb_lin[1] + 0.0722 * rgb_lin[2]
    # Apply moderate smartphone auto-WB partial adaptation (45% residual cast)
    neutral = torch.ones((3,), dtype=dtype, device=device)
    gains = rgb_lin / torch.clamp(luma, min=1e-4)
    return 0.55 * neutral + 0.45 * gains


def _gaussian_psf_blur(img: Tensor, sigma_px: float) -> Tensor:
    """Apply separable Gaussian optical PSF blur to [3, H, W] image."""
    if sigma_px <= 1e-3:
        return img
    radius = max(1, int(round(2.5 * sigma_px)))
    coords = torch.arange(-radius, radius + 1, dtype=img.dtype, device=img.device)
    k1d = torch.exp(-0.5 * (coords / sigma_px) ** 2)
    k1d = k1d / k1d.sum()

    x = img.unsqueeze(0)  # [1, 3, H, W]
    kw = k1d.view(1, 1, 1, -1).expand(3, 1, 1, -1)
    kh = k1d.view(1, 1, -1, 1).expand(3, 1, -1, 1)
    x = F.pad(x, (radius, radius, 0, 0), mode="replicate")
    x = F.conv2d(x, kw, groups=3)
    x = F.pad(x, (0, 0, radius, radius), mode="replicate")
    x = F.conv2d(x, kh, groups=3)
    return x.squeeze(0)


def _build_camera_sampling_grid(
    H: int,
    W: int,
    cfg: CameraConfig,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build combined lens-distortion + perspective + page-curl sampling grid and curl shading.

    Returns:
        grid: [1, H, W, 2] normalized sampling coordinates in [-1, 1] for grid_sample.
        curl_shade: [H, W] illumination cosine modulation from curved page surface normal.
        in_bounds_mask: [H, W] soft mask of pixels falling inside the physical page.
    """
    ys = torch.linspace(-1.0, 1.0, H, dtype=dtype, device=device)
    xs = torch.linspace(-1.0, 1.0, W, dtype=dtype, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]

    # 1. Radial lens distortion (barrel/pincushion)
    r2 = gx * gx + gy * gy
    rad_scale = 1.0 + cfg.lens_k1 * r2
    ux = gx * rad_scale / max(cfg.zoom, 0.5)
    uy = gy * rad_scale / max(cfg.zoom, 0.5)

    # 2. In-plane handheld roll rotation
    roll = math.radians(cfg.in_plane_roll_deg)
    cr, sr = math.cos(roll), math.sin(roll)
    rx = cr * ux - sr * uy
    ry = sr * ux + cr * uy

    # 3. Handheld perspective homography (pitch + yaw)
    pitch = math.radians(cfg.perspective_pitch_deg)
    yaw = math.radians(cfg.perspective_yaw_deg)
    # Projective foreshortening denominator w = 1 + a*x + b*y
    p_x = 0.35 * math.sin(yaw)
    p_y = 0.35 * math.sin(pitch)
    denom = torch.clamp(1.0 + p_x * rx + p_y * ry, min=0.4)
    px = rx / denom
    py = ry / denom

    # 4. Smooth 3D page surface curl + geometrically coupled 3D fold crease
    # Height profile z_total(x, y) = z_curl + z_crease governs BOTH parallax geometry AND shading!
    phase = cfg.curl_freq * math.pi * (0.5 * (px + 1.0))
    z_curl = cfg.curl_amplitude * (
        0.65 * torch.sin(phase)
        + 0.35 * torch.exp(-((px - 0.85) ** 2 + (py - 0.85) ** 2) / 0.45)
    )
    dz_curl_dx = cfg.curl_amplitude * 0.65 * (0.5 * cfg.curl_freq * math.pi) * torch.cos(phase)

    # Coupled C^1 physical paper fold crease along y = 2*crease_y_norm - 1 (with slight tilt)
    if cfg.crease_strength > 0.0:
        yc = 2.0 * cfg.crease_y_norm - 1.0
        slope_tilt = math.tan(math.radians(cfg.crease_angle_deg))
        w_fold = max(2.0 * cfg.crease_width_norm, 0.02)
        u_fold = (py - yc + slope_tilt * px) / w_fold
        gauss_fold = torch.exp(-0.5 * u_fold * u_fold)
        # Fold height ridge z_crease and exact surface normal slope dz_crease/dy
        z_crease = (0.38 * cfg.crease_strength) * gauss_fold
        dz_crease_dy = -(cfg.crease_strength) * u_fold * gauss_fold
        # Localized 2D fold displacement perpendicular to crease (bends printed rules + strokes together!)
        fold_disp_y = (0.14 * cfg.crease_strength) * gauss_fold * torch.tanh(0.8 * py + 0.35)
        fold_disp_x = (0.04 * cfg.crease_strength) * gauss_fold * px
    else:
        z_crease = torch.zeros_like(z_curl)
        dz_crease_dy = torch.zeros_like(z_curl)
        fold_disp_x = torch.zeros_like(z_curl)
        fold_disp_y = torch.zeros_like(z_curl)

    z_total = z_curl + z_crease
    # Combined 3D parallax + fold geometric displacement
    sx = px - 0.45 * z_total * px - fold_disp_x
    sy = py - 0.35 * z_total * py - fold_disp_y

    # Coupled Lambertian surface illumination across BOTH page curl and fold crease normal!
    lx = 2.0 * cfg.light_center_xy[0] - 1.0
    ly = 2.0 * cfg.light_center_xy[1] - 1.0
    ly_eff = ly if abs(ly) > 0.25 else (-0.45 if ly <= 0.0 else 0.45)
    curl_shade = torch.clamp(
        1.0 - 0.9 * dz_curl_dx * lx + 1.35 * dz_crease_dy * (-ly_eff) - 0.8 * z_curl,
        0.78,
        1.14,
    )

    # Soft page boundary mask for clean desk margin compositing
    edge_x = torch.clamp((1.0 - torch.abs(sx)) * 40.0, 0.0, 1.0)
    edge_y = torch.clamp((1.0 - torch.abs(sy)) * 40.0, 0.0, 1.0)
    in_bounds = edge_x * edge_y

    grid = torch.stack((sx, sy), dim=-1).unsqueeze(0)  # [1, H, W, 2]
    return grid, curl_shade, in_bounds


def _jpeg_roundtrip(rgb_srgb: Tensor, quality: int) -> Tensor:
    """Apply real JPEG encode/decode compression artifacts to [3, H, W] sRGB tensor in [0, 1]."""
    arr = (
        torch.clamp(rgb_srgb, 0.0, 1.0)
        .detach()
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    pil_img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=int(max(10, min(100, quality))), subsampling=2)
    buf.seek(0)
    decoded = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
    out = torch.from_numpy(decoded).permute(2, 0, 1).to(device=rgb_srgb.device, dtype=rgb_srgb.dtype)
    # Straight-through estimator if caller requires gradients!
    if rgb_srgb.requires_grad:
        return rgb_srgb + (out - rgb_srgb).detach()
    return out


def apply_camera_pipeline(
    unified_linear_rgb: Tensor,
    *,
    config: CameraConfig | None = None,
    seed: int = 42,
) -> tuple[Tensor, Tensor]:
    """Apply the unified smartphone camera acquisition pipeline to a full page image.

    BOTH the printed template and synthesized handwriting MUST already be composited in
    `unified_linear_rgb` ([3, H, W] in linear reflectance [0, 1]) before calling this.

    Returns:
        photo_srgb: [3, H, W] final sRGB image in [0, 1] (after JPEG if enabled).
        photo_linear: [3, H, W] pre-JPEG linear camera radiance in [0, 1].
    """
    cfg = config if config is not None else CameraConfig.from_seed(seed)
    dtype = unified_linear_rgb.dtype
    device = unified_linear_rgb.device
    _, H, W = unified_linear_rgb.shape

    # 1. Unified geometric warp: lens distortion + perspective + curl + coupled 3D fold crease
    #    + subtle lateral chromatic aberration (radial R/B shift ~0.3-0.8 px near page corners)
    grid, curl_shade, in_bounds = _build_camera_sampling_grid(H, W, cfg, dtype=dtype, device=device)
    if cfg.chromatic_aberration_px > 1e-4:
        # Radial shift proportional to distance from optical center (0 at center, +/-0.5*ca_px at corners)
        ca_norm_x = (0.5 * cfg.chromatic_aberration_px) * (2.0 / max(W - 1, 1))
        ca_norm_y = (0.5 * cfg.chromatic_aberration_px) * (2.0 / max(H - 1, 1))
        gx_g = grid[0, ..., 0]
        gy_g = grid[0, ..., 1]
        r_radial = torch.sqrt(gx_g * gx_g + gy_g * gy_g + 1e-6)
        # Scale radially so shift is 0 at center and reaches ca_norm at r = sqrt(2)
        shift_x = (gx_g / 1.41421356) * r_radial * ca_norm_x
        shift_y = (gy_g / 1.41421356) * r_radial * ca_norm_y
        grid_r = torch.stack((gx_g + shift_x, gy_g + shift_y), dim=-1).unsqueeze(0)
        grid_b = torch.stack((gx_g - shift_x, gy_g - shift_y), dim=-1).unsqueeze(0)

        w_r = F.grid_sample(unified_linear_rgb[0:1].unsqueeze(0), grid_r, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0)
        w_g = F.grid_sample(unified_linear_rgb[1:2].unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0)
        w_b = F.grid_sample(unified_linear_rgb[2:3].unsqueeze(0), grid_b, mode="bilinear", padding_mode="border", align_corners=True).squeeze(0)
        warped = torch.cat((w_r, w_g, w_b), dim=0)
    else:
        warped = F.grid_sample(
            unified_linear_rgb.unsqueeze(0),
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0)

    desk = torch.tensor(cfg.desk_rgb_linear, dtype=dtype, device=device).view(3, 1, 1)
    img = warped * in_bounds.unsqueeze(0) + desk * (1.0 - in_bounds.unsqueeze(0))

    # 2. Desk illumination gradient + coupled curl/crease shading + radial lens vignetting
    ys = torch.linspace(0.0, 1.0, H, dtype=dtype, device=device)
    xs = torch.linspace(0.0, 1.0, W, dtype=dtype, device=device)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")

    lx, ly = cfg.light_center_xy
    dist_lamp = torch.sqrt((gx - lx) ** 2 + (gy - ly) ** 2 + 0.12)
    illum_grad = 1.0 - cfg.illumination_gradient * (dist_lamp - 0.35)
    illum_grad = torch.clamp(illum_grad, 0.55, 1.18)

    r2_center = (gx - 0.5) ** 2 + (gy - 0.5) ** 2
    vignette = 1.0 - cfg.vignette_strength * (2.6 * r2_center)
    vignette = torch.clamp(vignette, 0.65, 1.0)

    irradiance = cfg.exposure_gain * illum_grad * curl_shade * vignette
    img = img * irradiance.unsqueeze(0)

    # 3. Spatially varying optical lens PSF (crisp center sweet spot, gentle radial corner falloff)
    img_center = _gaussian_psf_blur(img, cfg.psf_sigma_px)
    if cfg.corner_psf_sigma_px > cfg.psf_sigma_px + 0.05:
        extra_sigma = math.sqrt(max(cfg.corner_psf_sigma_px ** 2 - cfg.psf_sigma_px ** 2, 1e-4))
        img_corner = _gaussian_psf_blur(img_center, extra_sigma)
        # r2_center in [0, 0.5]: zero softening inside central lens sweet spot, smoothly rising toward corners
        w_corner = torch.pow(torch.clamp((r2_center - 0.05) / 0.33, 0.0, 1.0), 1.15)
        img = img_center * (1.0 - w_corner.unsqueeze(0)) + img_corner * w_corner.unsqueeze(0)
    else:
        img = img_center

    # 4. Color temperature / white balance shift
    wb_gains = color_temperature_gains(cfg.color_temp_k, dtype=dtype, device=device).view(3, 1, 1)
    img = img * wb_gains

    # 5. Heteroscedastic smartphone CMOS sensor noise (Poisson shot + Gaussian read noise)
    if cfg.shot_noise_std > 0.0 or cfg.read_noise_std > 0.0:
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + 104729)
        eps = torch.randn(img.shape, generator=gen, dtype=dtype).to(device)
        noise_std = torch.sqrt(
            (cfg.read_noise_std ** 2) + (cfg.shot_noise_std ** 2) * torch.clamp(img, min=0.0)
        )
        img = img + eps * noise_std

    photo_linear = torch.clamp(img, 0.0, 1.0)

    # 6. Smartphone filmic micro-contrast tone curve + sRGB OETF encoding
    # Preserves crisp deep blacks (no washed shadow lift!) with smooth highlight roll-off
    tonemapped = torch.pow(torch.clamp(photo_linear, min=1e-7), 1.05)
    tonemapped = tonemapped / (1.0 + 0.05 * tonemapped) * 1.05
    photo_srgb = linear_to_srgb(torch.clamp(tonemapped, 0.0, 1.0))

    # 7. Real JPEG compression round-trip
    if cfg.apply_jpeg and cfg.jpeg_quality is not None:
        photo_srgb = _jpeg_roundtrip(photo_srgb, cfg.jpeg_quality)

    return photo_srgb, photo_linear
