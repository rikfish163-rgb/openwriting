"""Dual-Domain Real Human Casualness vs AI Uncanny-Neatness Authenticity Critics.

Provides two strictly architecturally distinct models and differentiable physical
forensics for Phase 2 human-casualness training and leakage-free evaluation:

1. ``HumanVsAICritic`` (for high-weight generator training, ``lambda_human=0.80``):
   - Spectral-norm multi-scale 2D CNN (GroupNorm/InstanceNorm, zero BatchNorm drift)
   - 1D horizontal Transformer rhythm encoder over 64 horizontal spatial slots
   - Differentiable 7-metric physical forensic branch
   - Smooth relativistic/softplus ``authenticity_loss(strip, ...)`` + feature matching
     designed for stable backpropagation through differentiable Tier-R0 strips.
2. ``EvalHumanDetector`` (strictly frozen & architecturally distinct judge):
   - ConvNeXt-style 7x7 depthwise-separable 2D backbone
   - 2D FFT radial + angular log-power spectral branch
   - Bidirectional GRU horizontal rhythm encoder + 7-metric forensic fusion
   - Trained on disjoint human writers and strictly held-out frontier AI generators
     (e.g., ``nano3`` / ``nano-pro``) to prevent generator reward hacking.
3. ``make_causal_neat_counterfactual(strip_np, rng)``:
   - Constructs paired AI-regularized counterfactuals directly from real human line
     strips by equalizing character height, equalizing horizontal pitch, flattening
     baseline to ruler-straight, cloning repeated glyphs, and applying mild smoothing,
     forcing critics to learn genuine human casualness rather than scanner shortcuts.

Frozen Input Contract:
- ``LINE_STRIP_H = 96``, ``LINE_STRIP_W = 512``
- Ink-absorption grayscale ``[0, 1]`` where ``0.0 = paper`` and ``1.0 = ink``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

try:
    from scipy import ndimage as _scipy_ndimage  # type: ignore

    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _scipy_ndimage = None
    _HAS_SCIPY = False

from PIL import Image, ImageFilter

# Frozen Phase 2 line-strip contract shared with MotorField & MotorHybrid trainers
LINE_STRIP_H: int = 96
LINE_STRIP_W: int = 512

FORENSIC_FEATURE_NAMES: tuple[str, ...] = (
    "char_height_cv",
    "spacing_cv",
    "baseline_ar1_wander",
    "repeat_glyph_divergence",
    "stroke_width_cv",
    "corner_pooling_ratio",
    "edge_sharpness_kurtosis",
)


# ---------------------------------------------------------------------------
# Strip Normalization & Differentiable 7-Metric Physical Forensics
# ---------------------------------------------------------------------------


def _standardize_strip_tensor(strip: torch.Tensor) -> torch.Tensor:
    """Normalize input strip tensor to ``[B, 1, H, W]`` FP32 ink absorption in ``[0, 1]``."""
    x = strip.float()
    if x.ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif x.ndim == 3:
        x = x.unsqueeze(1)
    elif x.ndim == 4:
        if x.shape[1] == 3:
            x = x.mean(dim=1, keepdim=True)
        elif x.shape[1] != 1:
            x = x[:, :1]
    else:
        raise ValueError(f"Expected strip tensor of 2/3/4 dims, got shape {tuple(strip.shape)}")
    return x.clamp(0.0, 1.0)


def normalize_image_to_ink_strip(
    img: np.ndarray | Image.Image,
    *,
    target_h: int = LINE_STRIP_H,
    target_w: int = LINE_STRIP_W,
    already_ink_absorption: bool = False,
) -> np.ndarray:
    """Convert an RGB/grayscale line photo or crop into a clean ``(96, 512)`` float32 ink strip.

    Output is ink-absorption in ``[0, 1]`` (``0 = paper``, ``1 = ink``), preserving
    aspect ratio height-fitted to ``target_h`` with clean zero-ink paper padding on the right
    (or centered vertically) so character aspect ratios and stroke widths stay truthful.
    """
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(img, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=-1)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)

    if already_ink_absorption:
        ink = arr
    else:
        # Local paper-envelope normalization so uneven paper shadows become clean 0.0 background
        h0, w0 = arr.shape
        if h0 >= 8 and w0 >= 8:
            small_w = max(4, min(32, w0 // 8))
            small_h = max(4, min(12, h0 // 4))
            bg_pil = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
            bg_small = bg_pil.filter(ImageFilter.MaxFilter(size=5)).resize((small_w, small_h), Image.BILINEAR)
            bg = np.asarray(bg_small.resize((w0, h0), Image.BILINEAR), dtype=np.float32) / 255.0
            bg = np.maximum(bg, 0.35)
            norm_refl = np.clip(arr / bg, 0.0, 1.0)
        else:
            norm_refl = arr
        ink = np.clip(1.0 - norm_refl, 0.0, 1.0)
        # Suppress faint paper noise floor (< 0.05) smoothly while keeping real pencil/faint ink
        ink = np.clip((ink - 0.04) / 0.96, 0.0, 1.0)

    h, w = ink.shape
    if h == target_h and w == target_w:
        return ink.astype(np.float32)

    # Scale preserving aspect ratio to fit within target_h x target_w
    scale = min(float(target_h) / float(max(h, 1)), float(target_w) / float(max(w, 1)))
    # If strip is very wide (long line), fit height first and crop/scale cleanly to target_w
    if w * (float(target_h) / float(max(h, 1))) > target_w * 1.15:
        scale = float(target_w) / float(max(w, 1))
    new_h = max(4, min(target_h, int(round(h * scale))))
    new_w = max(4, min(target_w, int(round(w * scale))))

    pil_ink = Image.fromarray(np.clip(ink * 255.0, 0, 255).astype(np.uint8), mode="L")
    resized = np.asarray(pil_ink.resize((new_w, new_h), Image.BILINEAR), dtype=np.float32) / 255.0

    canvas = np.zeros((target_h, target_w), dtype=np.float32)
    y0 = (target_h - new_h) // 2
    x0 = max(0, min(target_w - new_w, 8 if (target_w - new_w) >= 16 else (target_w - new_w) // 2))
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def extract_human_forensics(strip: torch.Tensor) -> torch.Tensor:
    """Differentiable ``(B, 7)`` forensic summary of real-human casualness vs AI tidiness.

    Order of returned features (``FORENSIC_FEATURE_NAMES``):
    0. ``char_height_cv``: coefficient of variation of per-slot vertical ink spread
    1. ``spacing_cv``: coefficient of variation of inter-slot horizontal ink spacing
    2. ``baseline_ar1_wander``: correlated organic wander of per-slot baseline position
    3. ``repeat_glyph_divergence``: dissimilarity among most-similar character slots
    4. ``stroke_width_cv``: spatial variation of local stroke thickness (area/perimeter)
    5. ``corner_pooling_ratio``: excess ink density at stroke turns/endpoints (顿笔)
    6. ``edge_sharpness_kurtosis``: log-compressed gradient kurtosis along ink edges
    """
    x = _standardize_strip_tensor(strip)  # [B, 1, H, W] float32 in [0, 1]
    b, _, h, w = x.shape
    dev = x.device
    eps = 1e-5

    # Resize to canonical working grid if needed while remaining 100% differentiable
    if h != LINE_STRIP_H or w != LINE_STRIP_W:
        xw = F.interpolate(x, size=(LINE_STRIP_H, LINE_STRIP_W), mode="bilinear", align_corners=False)
    else:
        xw = x
    _, _, hh, ww = xw.shape  # 96, 512

    # --- Overlapping 25px horizontal sliding windows (64 positions, stride 8) ---
    # Smoother than hard 32px cuts (avoids slicing characters in half) AND keeps
    # analytical gradients bounded for stable R1 penalty and lambda_human=0.80 backprop.
    x_win = F.avg_pool2d(xw, kernel_size=(1, 25), stride=(1, 8), padding=(0, 12)).squeeze(1)  # [B, H, 64]
    win_mass = x_win.mean(dim=1)  # [B, 64]
    win_peak = win_mass.amax(dim=1, keepdim=True).clamp(min=0.05)
    # Softly select only ink-bearing character windows (ignores empty gaps & margins smoothly)
    active_w = torch.sigmoid(((win_mass / win_peak) - 0.38) * 10.0) * torch.sigmoid((win_mass - 0.015) * 25.0)
    norm_w = active_w / active_w.sum(dim=1, keepdim=True).clamp(min=0.1)  # [B, 64]

    y_grid = torch.linspace(0.0, 1.0, hh, device=dev, dtype=torch.float32).view(1, hh, 1)
    y_prof = x_win + 1e-4  # [B, H, 64]
    y_prob = y_prof / y_prof.sum(dim=1, keepdim=True).clamp(min=0.05)
    mu_y = (y_prob * y_grid).sum(dim=1)  # [B, 64]
    var_y = (y_prob * (y_grid - mu_y.unsqueeze(1)).pow(2)).sum(dim=1)
    sigma_y = torch.sqrt(var_y.clamp(min=5e-4))  # [B, 64]

    # 1. char_height_cv: CV of vertical ink spread across active character windows
    h_mean = (norm_w * sigma_y).sum(dim=1, keepdim=True)
    h_var = (norm_w * (sigma_y - h_mean).pow(2)).sum(dim=1)
    char_height_cv = (torch.sqrt(h_var.clamp(min=1e-5)) / (h_mean.squeeze(1) + 0.03)).clamp(0.0, 2.0)

    # 2. spacing_cv: irregularity of horizontal ink profile across active span
    col_mass = xw.squeeze(1).mean(dim=1)  # [B, W]
    col_bins = F.avg_pool1d(col_mass.unsqueeze(1), kernel_size=12, stride=8, padding=4).squeeze(1)  # [B, 64]
    # Look at spacing/density variability across 16 coarse slots + local ink rhythm modulation
    n_slots = 16
    slot_w = ww // n_slots
    slots_hw = xw.squeeze(1).view(b, hh, n_slots, slot_w).permute(0, 2, 1, 3)  # [B, K, H, Sw]
    slot_mass = slots_hw.mean(dim=(-2, -1))
    s_peak = slot_mass.amax(dim=1, keepdim=True).clamp(min=0.05)
    s_act = torch.sigmoid(((slot_mass / s_peak) - 0.30) * 10.0) * torch.sigmoid((slot_mass - 0.012) * 25.0)
    s_norm = s_act / s_act.sum(dim=1, keepdim=True).clamp(min=0.1)

    x_local = torch.linspace(0.0, 1.0, slot_w, device=dev, dtype=torch.float32).view(1, 1, slot_w)
    x_prof = slots_hw.sum(dim=-2) + 1e-4  # [B, K, Sw]
    x_prob = x_prof / x_prof.sum(dim=-1, keepdim=True).clamp(min=0.05)
    mu_x_local = (x_prob * x_local).sum(dim=-1)
    slot_offsets = torch.arange(n_slots, device=dev, dtype=torch.float32).view(1, n_slots)
    mu_x_global = slot_offsets + mu_x_local
    dx = (mu_x_global[:, 1:] - mu_x_global[:, :-1]).clamp(min=0.1)
    pair_w = s_act[:, 1:] * s_act[:, :-1]
    pair_norm = pair_w / pair_w.sum(dim=1, keepdim=True).clamp(min=0.1)
    dx_mean = (pair_norm * dx).sum(dim=1, keepdim=True)
    dx_var = (pair_norm * (dx - dx_mean).pow(2)).sum(dim=1)
    cb_mean = (norm_w * col_bins).sum(dim=1, keepdim=True)
    cb_cv = torch.sqrt((norm_w * (col_bins - cb_mean).pow(2)).sum(dim=1).clamp(min=1e-5)) / (cb_mean.squeeze(1) + 0.02)
    spacing_cv = (
        0.65 * (torch.sqrt(dx_var.clamp(min=1e-5)) / (dx_mean.squeeze(1) + 0.1))
        + 0.35 * (cb_cv * 0.45)
    ).clamp(0.0, 2.0)

    # 3. baseline_ar1_wander: detrended baseline std boosted by positive lag-1 AR(1) correlation
    baseline_y = mu_y + 0.70 * sigma_y  # [B, 64] smooth character lower baseline
    t_idx = torch.linspace(-1.0, 1.0, baseline_y.shape[1], device=dev, dtype=torch.float32).view(1, -1)
    b_mean = (norm_w * baseline_y).sum(dim=1, keepdim=True)
    t_mean = (norm_w * t_idx).sum(dim=1, keepdim=True)
    cov_bt = (norm_w * (baseline_y - b_mean) * (t_idx - t_mean)).sum(dim=1, keepdim=True)
    var_t = (norm_w * (t_idx - t_mean).pow(2)).sum(dim=1, keepdim=True).clamp(min=1e-3)
    slope = cov_bt / var_t
    b_resid = (baseline_y - b_mean) - slope * (t_idx - t_mean)
    b_var = (norm_w * b_resid.pow(2)).sum(dim=1)
    b_std = torch.sqrt(b_var.clamp(min=1e-5))
    # Lag-4 (32px ≈ 1 character step) autocorrelation of baseline wander
    w_lag = active_w[:, 4:] * active_w[:, :-4]
    w_lag_norm = w_lag / w_lag.sum(dim=1, keepdim=True).clamp(min=0.1)
    lag1_cov = (w_lag_norm * b_resid[:, 4:] * b_resid[:, :-4]).sum(dim=1)
    ar1 = (lag1_cov / (b_var + 1e-3)).clamp(-1.0, 1.0)
    baseline_ar1_wander = (b_std * 10.0 * (0.65 + 0.35 * ar1.clamp(min=0.0))).clamp(0.0, 2.0)

    # 4. repeat_glyph_divergence: 1 - max off-diagonal similarity among active character slots
    slot_desc = F.adaptive_avg_pool2d(slots_hw.reshape(b * n_slots, 1, hh, slot_w), (12, 8)).reshape(b, n_slots, 96)
    slot_desc = slot_desc - slot_desc.mean(dim=-1, keepdim=True)
    slot_desc = F.normalize(slot_desc, p=2, dim=-1, eps=1e-3)
    sim_mat = torch.bmm(slot_desc, slot_desc.transpose(1, 2))
    eye = torch.eye(n_slots, device=dev, dtype=torch.bool).unsqueeze(0)
    pair_active = s_act.unsqueeze(2) * s_act.unsqueeze(1)
    sim_masked = sim_mat.masked_fill(eye, -2.0) - (1.0 - pair_active) * 2.0
    max_sim_per_slot = torch.logsumexp(sim_masked * 8.0, dim=-1) / 8.0
    mean_top_sim = (s_norm * max_sim_per_slot.clamp(-1.0, 1.0)).sum(dim=1)
    repeat_glyph_divergence = (1.0 - mean_top_sim).clamp(0.0, 2.0)

    # --- Spatial Gradient / Curvature / Edge Statistics (Features 5, 6, 7) ---
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev).view(1, 1, 3, 3) / 4.0
    gx = F.conv2d(xw, kx, padding=1)
    gy = F.conv2d(xw, ky, padding=1)
    gmag = torch.sqrt((gx * gx + gy * gy).clamp(min=1e-5))

    # 5. stroke_width_cv: local area / perimeter ratio variance across active 16x16 patches
    local_area = F.avg_pool2d(xw, kernel_size=16, stride=16)
    local_perim = F.avg_pool2d(gmag, kernel_size=16, stride=16)
    local_w = (local_area / (local_perim + 0.04)).flatten(1)
    patch_act = torch.sigmoid((local_area.flatten(1) - 0.03) * 25.0)
    pa_norm = patch_act / patch_act.sum(dim=1, keepdim=True).clamp(min=0.1)
    lw_mean = (pa_norm * local_w).sum(dim=1, keepdim=True)
    lw_var = (pa_norm * (local_w - lw_mean).pow(2)).sum(dim=1)
    stroke_width_cv = (torch.sqrt(lw_var.clamp(min=1e-5)) / (lw_mean.squeeze(1) + 0.06)).clamp(0.0, 2.0)

    # 6. corner_pooling_ratio: ink density at Harris structure-tensor corners vs stroke body
    ixx = F.avg_pool2d(gx * gx, kernel_size=3, stride=1, padding=1)
    iyy = F.avg_pool2d(gy * gy, kernel_size=3, stride=1, padding=1)
    ixy = F.avg_pool2d(gx * gy, kernel_size=3, stride=1, padding=1)
    det_m = ixx * iyy - ixy * ixy
    trace_m = ixx + iyy
    corner_resp = F.relu(det_m - 0.04 * trace_m * trace_m)
    corner_w = corner_resp / (corner_resp.sum(dim=(-2, -1), keepdim=True) + 0.01)
    ink_corner = (xw * corner_w).sum(dim=(-2, -1)).squeeze(1)
    body_mask = torch.sigmoid((xw - 0.15) * 15.0)
    ink_body = (xw * body_mask).sum(dim=(-2, -1)).squeeze(1) / (body_mask.sum(dim=(-2, -1)).squeeze(1) + 1.0)
    corner_pooling_ratio = ((ink_corner / (ink_body + 0.08)) - 0.5).clamp(0.0, 2.0)

    # 7. edge_sharpness_kurtosis: excess kurtosis of edge gradient magnitude on active stroke pixels
    edge_mask = torch.sigmoid((gmag - 0.04) * 20.0)
    em_sum = edge_mask.sum(dim=(-2, -1)).squeeze(1).clamp(min=4.0)
    em_norm = edge_mask / em_sum.view(b, 1, 1, 1)
    g_mean = (em_norm * gmag).sum(dim=(-2, -1), keepdim=True)
    g_cent = gmag - g_mean
    m2 = (em_norm * g_cent.pow(2)).sum(dim=(-2, -1)).squeeze(1).clamp(min=1e-4)
    m4 = (em_norm * g_cent.pow(4)).sum(dim=(-2, -1)).squeeze(1)
    kurt = (m4 / (m2 * m2 + 1e-4)).clamp(0.0, 100.0)
    edge_sharpness_kurtosis = (torch.log1p(kurt) / 4.0).clamp(0.0, 2.0)

    return torch.stack(
        [
            char_height_cv,
            spacing_cv,
            baseline_ar1_wander,
            repeat_glyph_divergence,
            stroke_width_cv,
            corner_pooling_ratio,
            edge_sharpness_kurtosis,
        ],
        dim=-1,
    )


def extract_human_forensics_dict(strip_np: np.ndarray) -> dict[str, float]:
    """Compute human-readable dict of the 7 physical forensic signatures for reports."""
    arr = np.asarray(strip_np, dtype=np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    with torch.no_grad():
        t = torch.from_numpy(arr)
        vec = extract_human_forensics(t)[0].cpu().numpy()
    return {name: round(float(val), 5) for name, val in zip(FORENSIC_FEATURE_NAMES, vec)}


# ---------------------------------------------------------------------------
# Causal AI-Neat Counterfactual Generator (Tier A4)
# ---------------------------------------------------------------------------


def _segment_strip_character_boxes(strip: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Segment horizontal character bounding boxes ``(x0, y0, x1, y1)`` from an ink strip."""
    h, w = strip.shape
    mask = strip > 0.14
    if not mask.any():
        return []

    boxes: list[tuple[int, int, int, int]] = []
    if _HAS_SCIPY and _scipy_ndimage is not None:
        labeled, n_cc = _scipy_ndimage.label(mask)
        raw: list[tuple[int, int, int, int]] = []
        slices = _scipy_ndimage.find_objects(labeled)
        for sl in slices:
            if sl is None:
                continue
            ys, xs = sl
            x0, x1 = int(xs.start), int(xs.stop)
            y0, y1 = int(ys.start), int(ys.stop)
            if (x1 - x0) * (y1 - y0) < 6:
                continue
            raw.append((x0, y0, x1, y1))
        raw.sort(key=lambda b: b[0])
        # Merge horizontally overlapping components (vertical radicals) + close narrow radicals
        for b in raw:
            if not boxes:
                boxes.append(b)
                continue
            px0, py0, px1, py1 = boxes[-1]
            cx0, cy0, cx1, cy1 = b
            pw = px1 - px0
            cw = cx1 - cx0
            ov = min(px1, cx1) - max(px0, cx0)
            gap = cx0 - px1
            merged_w = max(px1, cx1) - min(px0, cx0)
            if ov >= 0 or (gap <= 3 and merged_w <= int(h * 0.82) and min(pw, cw) < int(h * 0.48)):
                boxes[-1] = (min(px0, cx0), min(py0, cy0), max(px1, cx1), max(py1, cy1))
            else:
                boxes.append(b)
    else:
        # Pure-numpy horizontal projection fallback
        col_ink = mask.any(axis=0)
        in_run = False
        start = 0
        for x in range(w):
            if col_ink[x] and not in_run:
                in_run = True
                start = x
            elif not col_ink[x] and in_run:
                in_run = False
                if x - start >= 3:
                    ys = np.where(mask[:, start:x].any(axis=1))[0]
                    if ys.size > 0:
                        boxes.append((start, int(ys.min()), x, int(ys.max()) + 1))
        if in_run and w - start >= 3:
            ys = np.where(mask[:, start:w].any(axis=1))[0]
            if ys.size > 0:
                boxes.append((start, int(ys.min()), w, int(ys.max()) + 1))
    return boxes


def make_causal_neat_counterfactual(
    strip_np: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Create a paired AI-regularized ('uncanny-neat') counterfactual from a real human line strip.

    Applies all 5 causal interventions on the exact same real human strokes so the
    critic cannot rely on background/scanner shortcuts and MUST learn pure human
    casualness vs mechanical AI tidiness:
      (a) Equalize every character height to the exact line median height
      (b) Equalize inter-character horizontal pitch to ruler-uniform spacing
      (c) Flatten character baseline to a ruler-straight horizontal line
      (d) Clone 25-35% of character glyphs identically (collapsing D_repeat)
      (e) Apply mild Gaussian smoothing + uniform intensity compression (removing 顿笔 edge bite)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    strip = np.asarray(strip_np, dtype=np.float32)
    if strip.ndim == 3:
        strip = strip[..., 0] if strip.shape[-1] == 1 else strip.mean(axis=-1)
    if strip.max() > 1.5:
        strip = strip / 255.0
    strip = np.clip(strip, 0.0, 1.0)
    if strip.shape != (LINE_STRIP_H, LINE_STRIP_W):
        strip = normalize_image_to_ink_strip(strip, already_ink_absorption=True)

    h, w = strip.shape
    boxes = _segment_strip_character_boxes(strip)

    if len(boxes) < 2:
        # Even for degenerate single-blob strips, smooth + vertically standardize
        pil = Image.fromarray(np.clip(strip * 255.0, 0, 255).astype(np.uint8), mode="L")
        sm = np.asarray(pil.filter(ImageFilter.GaussianBlur(radius=0.85)), dtype=np.float32) / 255.0
        return np.clip(sm * 0.92, 0.0, 1.0)

    # Extract character crops
    crops = [strip[y0:y1, x0:x1].copy() for (x0, y0, x1, y1) in boxes]
    heights = np.array([y1 - y0 for (_, y0, _, y1) in boxes], dtype=np.float32)
    widths = np.array([x1 - x0 for (x0, _, x1, _) in boxes], dtype=np.float32)

    # (a) Equalize every character height strictly to line median (clamped inside strip)
    target_h = int(np.clip(round(float(np.median(heights))), 24, int(h * 0.72)))
    median_w = int(np.clip(round(float(np.median(widths))), 18, int(target_h * 1.05)))

    # (d) Clone ~30% of glyphs identically onto other slots to replicate AI/font repetition
    n_chars = len(crops)
    if n_chars >= 4:
        n_clones = max(1, int(round(0.30 * n_chars)))
        donor_pool = rng.choice(n_chars, size=max(1, min(3, n_chars // 2)), replace=False)
        dst_slots = rng.choice(n_chars, size=min(n_clones, n_chars - 1), replace=False)
        for dst in dst_slots:
            src = int(rng.choice(donor_pool))
            crops[int(dst)] = crops[src].copy()

    # Resize every glyph to identical target_h and homogenized width (blended 70% toward median_w)
    norm_crops: list[np.ndarray] = []
    for crop in crops:
        ch, cw = crop.shape
        aspect_w = max(8, int(round(cw * (float(target_h) / float(max(ch, 1))))))
        homog_w = max(10, min(int(target_h * 1.15), int(round(0.30 * aspect_w + 0.70 * median_w))))
        pil_c = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8), mode="L")
        arr_c = np.asarray(pil_c.resize((homog_w, target_h), Image.BILINEAR), dtype=np.float32) / 255.0
        # Homogenize peak ink intensity across characters (removes human pressure ebb-and-flow)
        peak = float(arr_c.max())
        if peak > 0.15:
            arr_c = np.clip(arr_c * (0.86 / peak), 0.0, 1.0)
        norm_crops.append(arr_c)

    # (b) & (c) Place on strictly ruler-straight horizontal baseline with uniform pitch
    canvas = np.zeros((h, w), dtype=np.float32)
    margin_x = 12
    usable_w = max(w - 2 * margin_x, 32)
    max_fit = min(len(norm_crops), max(2, usable_w // max(median_w + 4, 14)))
    used = norm_crops[:max_fit]
    pitch = float(usable_w - used[-1].shape[1]) / float(max(len(used) - 1, 1))
    pitch = min(pitch, float(median_w) * 1.38)
    y_top = (h - target_h) // 2  # ruler-flat baseline at exact constant y_top + target_h!

    for idx, arr_c in enumerate(used):
        ch, cw = arr_c.shape
        cx_center = margin_x + int(round(idx * pitch + 0.5 * median_w))
        x0 = max(0, min(w - cw, cx_center - cw // 2))
        canvas[y_top : y_top + ch, x0 : x0 + cw] = np.maximum(
            canvas[y_top : y_top + ch, x0 : x0 + cw], arr_c
        )

    # (e) Mild Gaussian smoothing removing crisp physical pen edges & corner pooling spikes
    sigma = float(rng.uniform(0.65, 1.05))
    pil_out = Image.fromarray(np.clip(canvas * 255.0, 0, 255).astype(np.uint8), mode="L")
    smooth = np.asarray(pil_out.filter(ImageFilter.GaussianBlur(radius=sigma)), dtype=np.float32) / 255.0
    # Slight soft tone compression toward uniform mid-dark AI ink
    smooth = np.clip(np.tanh(smooth * 1.45) * 0.94, 0.0, 1.0)
    return smooth.astype(np.float32)


# ---------------------------------------------------------------------------
# Model 1: HumanVsAICritic (Training Critic, Spectral-Norm CNN + 1D Transformer)
# ---------------------------------------------------------------------------


def _gn_groups(ch: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


def _sn_conv2d(
    in_ch: int,
    out_ch: int,
    kernel_size: int | tuple[int, int] = 3,
    stride: int | tuple[int, int] = 1,
    padding: int | tuple[int, int] = 1,
    bias: bool = True,
) -> nn.Module:
    return spectral_norm(nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias))


def _sn_linear(in_f: int, out_f: int, bias: bool = True) -> nn.Module:
    return spectral_norm(nn.Linear(in_f, out_f, bias=bias))


class _SNResBlock2d(nn.Module):
    """Spectral-norm 2D residual block with GroupNorm (zero BatchNorm drift)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int | tuple[int, int] = 1,
    ) -> None:
        super().__init__()
        self.conv1 = _sn_conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.conv2 = _sn_conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.act = nn.SiLU(inplace=False)
        if stride != 1 and stride != (1, 1) or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                _sn_conv2d(in_ch, out_ch, kernel_size=1, stride=stride, padding=0, bias=False),
                nn.GroupNorm(_gn_groups(out_ch), out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.shortcut(x))


def _sinusoidal_1d_pe(length: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / max(dim, 1))
    )
    pe = torch.zeros((length, dim), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe.to(dtype=dtype)


@dataclass(frozen=True)
class HumanCriticConfig:
    """Configuration for ``HumanVsAICritic`` (``full`` ~9.8M params, ``smoke`` ~0.5M)."""

    preset: Literal["smoke", "full"] = "full"
    channels: tuple[int, int, int, int] = (48, 96, 192, 320)
    rhythm_dim: int = 320
    rhythm_heads: int = 8
    rhythm_layers: int = 4
    rhythm_ffn: int = 1024
    forensic_dim: int = 128
    dropout: float = 0.1

    @classmethod
    def from_preset(cls, preset: Literal["smoke", "full"] = "full") -> HumanCriticConfig:
        if preset == "full":
            return cls(preset="full")
        if preset == "smoke":
            return cls(
                preset="smoke",
                channels=(16, 32, 64, 96),
                rhythm_dim=96,
                rhythm_heads=4,
                rhythm_layers=2,
                rhythm_ffn=192,
                forensic_dim=48,
                dropout=0.0,
            )
        raise ValueError(f"Unknown HumanCriticConfig preset: {preset!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HumanVsAICritic(nn.Module):
    """Spectral-Norm Multi-Scale 2D CNN + 1D Horizontal Transformer + Forensic Critic.

    Designed for high-weight differentiable backpropagation (``lambda_human=0.80``)
    through Tier-R0 rasterized line strips ``[B, 1, 96, 512]`` without gradient explosion.
    """

    def __init__(
        self,
        preset: Literal["smoke", "full"] = "full",
        *,
        config: HumanCriticConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or HumanCriticConfig.from_preset(preset)
        c0, c1, c2, c3 = self.config.channels

        # Multi-scale stem (3x3 micro-edge + 5x5 stroke-body)
        half0 = c0 // 2
        self.stem_3x3 = _sn_conv2d(1, half0, kernel_size=3, stride=2, padding=1, bias=False)
        self.stem_5x5 = _sn_conv2d(1, c0 - half0, kernel_size=5, stride=2, padding=2, bias=False)
        self.stem_norm = nn.GroupNorm(_gn_groups(c0), c0)
        self.stem_act = nn.SiLU(inplace=False)

        # 48x256 -> 24x128 -> 12x64 -> 6x64 (preserving 64 horizontal rhythm slots!)
        self.stage1 = nn.Sequential(_SNResBlock2d(c0, c0, stride=1), _SNResBlock2d(c0, c0, stride=1))
        self.stage2 = nn.Sequential(_SNResBlock2d(c0, c1, stride=2), _SNResBlock2d(c1, c1, stride=1))
        self.stage3 = nn.Sequential(_SNResBlock2d(c1, c2, stride=2), _SNResBlock2d(c2, c2, stride=1))
        self.stage4 = nn.Sequential(_SNResBlock2d(c2, c3, stride=(2, 1)), _SNResBlock2d(c3, c3, stride=1))

        # Horizontal 1D Transformer rhythm encoder
        self.rhythm_in = _sn_linear(c3 * 2, self.config.rhythm_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.config.rhythm_dim,
            nhead=self.config.rhythm_heads,
            dim_feedforward=self.config.rhythm_ffn,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.rhythm_transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.config.rhythm_layers,
            enable_nested_tensor=False,
        )
        self.rhythm_attn = _sn_linear(self.config.rhythm_dim, 1)

        # Differentiable 7-metric forensic branch
        self.forensic_mlp = nn.Sequential(
            nn.LayerNorm(len(FORENSIC_FEATURE_NAMES)),
            _sn_linear(len(FORENSIC_FEATURE_NAMES), self.config.forensic_dim),
            nn.SiLU(inplace=False),
            _sn_linear(self.config.forensic_dim, self.config.forensic_dim),
            nn.SiLU(inplace=False),
        )

        # Fusion classifier head (spectral-norm bounded Lipschitz constant!)
        fused_in = self.config.rhythm_dim * 2 + self.config.forensic_dim
        self.head = nn.Sequential(
            _sn_linear(fused_in, self.config.rhythm_dim),
            nn.LayerNorm(self.config.rhythm_dim),
            nn.SiLU(inplace=False),
            nn.Dropout(self.config.dropout),
            _sn_linear(self.config.rhythm_dim, 1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, strip: torch.Tensor) -> dict[str, Any]:
        """Forward pass on ink-absorption strip ``[B, 1, 96, 512]`` in ``[0, 1]``."""
        x = _standardize_strip_tensor(strip)
        if x.shape[-2:] != (LINE_STRIP_H, LINE_STRIP_W):
            x = F.interpolate(x, size=(LINE_STRIP_H, LINE_STRIP_W), mode="bilinear", align_corners=False)

        forensics = extract_human_forensics(x)  # [B, 7] FP32

        # Multi-scale spectral-norm CNN
        s = torch.cat([self.stem_3x3(x), self.stem_5x5(x)], dim=1)
        s = self.stem_act(self.stem_norm(s))
        f1 = self.stage1(s)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)  # [B, c3, 6, 64]

        # Collapse height via mean + max pooling to retain horizontal rhythm sequence [B, 64, 2*c3]
        h_mean = f4.mean(dim=2)  # [B, c3, 64]
        h_max = f4.amax(dim=2)  # [B, c3, 64]
        seq = torch.cat([h_mean, h_max], dim=1).transpose(1, 2)  # [B, 64, 2*c3]
        seq = self.rhythm_in(seq)
        pe = _sinusoidal_1d_pe(seq.shape[1], seq.shape[2], seq.device, seq.dtype)
        seq = self.rhythm_transformer(seq + pe.unsqueeze(0))

        attn_w = F.softmax(self.rhythm_attn(seq).squeeze(-1), dim=-1).unsqueeze(-1)
        r_mean = (seq * attn_w).sum(dim=1)
        r_std = torch.sqrt(((seq - r_mean.unsqueeze(1)).pow(2) * attn_w).sum(dim=1).clamp(min=1e-6))
        r_vec = torch.cat([r_mean, r_std], dim=-1)

        f_vec = self.forensic_mlp(forensics.to(r_vec.dtype))
        logit = self.head(torch.cat([r_vec, f_vec], dim=-1)).squeeze(-1).float()
        prob_human = torch.sigmoid(logit)

        return {
            "logit": logit,
            "prob_human": prob_human,
            "forensics": forensics,
            "features": [f1, f2, f3, f4],
        }

    def authenticity_loss(
        self,
        strip: torch.Tensor,
        target_real_features: Sequence[torch.Tensor] | None = None,
        *,
        fm_weight: float = 0.25,
        forensic_weight: float = 0.15,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Differentiable high-weight generator realism loss (softplus + FM + forensic prior).

        Safe for ``lambda_human=0.80`` backpropagation through R0 rasterized strips:
        softplus gradient magnitude is strictly bounded in ``(0, 1]`` and spectral-norm
        layers prevent discriminator gradient explosion.
        """
        out = self.forward(strip)
        logit = out["logit"]
        forensics = out["forensics"]
        feats: list[torch.Tensor] = out["features"]

        # 1. Smooth non-saturating softplus authenticity loss (push logit > 0 => prob_human -> 1)
        l_adv = F.softplus(-logit.clamp(-12.0, 12.0)).mean()

        # 2. Optional multi-scale feature matching L1 against real human target feature maps
        l_fm = logit.new_zeros(())
        if target_real_features is not None and len(target_real_features) > 0:
            fm_terms: list[torch.Tensor] = []
            for pred_f, tgt_f in zip(feats, target_real_features):
                pf = pred_f.float()
                tf = tgt_f.detach().float().to(pf.device)
                if pf.shape == tf.shape:
                    fm_terms.append(F.l1_loss(pf, tf))
                else:
                    # Match channel mean + spatial std cleanly across differing batch/widths
                    p_mu = pf.mean(dim=(0, 2, 3))
                    t_mu = tf.mean(dim=(0, 2, 3))
                    p_sd = pf.std(dim=(0, 2, 3), unbiased=False)
                    t_sd = tf.std(dim=(0, 2, 3), unbiased=False)
                    fm_terms.append(F.l1_loss(p_mu, t_mu) + F.l1_loss(p_sd, t_sd))
            if fm_terms:
                l_fm = sum(fm_terms) / float(len(fm_terms))

        # 3. Gentle forensic anti-neatness floor (penalizes uncanny robotic uniformity only when
        #    below realistic human casualness lower bounds; zero penalty once natural!)
        floors = torch.tensor(
            [0.14, 0.16, 0.08, 0.14, 0.12, 0.06, 0.35],
            device=forensics.device,
            dtype=torch.float32,
        ).view(1, 7)
        l_forensic = F.softplus((floors - forensics) * 6.0).mean() / 6.0

        total = l_adv + fm_weight * l_fm + forensic_weight * l_forensic
        metrics = {
            "l_human_total": float(total.detach().item()),
            "l_human_adv": float(l_adv.detach().item()),
            "l_human_fm": float(l_fm.detach().item()),
            "l_human_forensic": float(l_forensic.detach().item()),
            "p_human": float(out["prob_human"].detach().mean().item()),
            "height_cv": float(forensics[:, 0].detach().mean().item()),
            "spacing_cv": float(forensics[:, 1].detach().mean().item()),
            "baseline_wander": float(forensics[:, 2].detach().mean().item()),
            "repeat_div": float(forensics[:, 3].detach().mean().item()),
        }
        return total, metrics

    def save_checkpoint(self, path: str | Path, extra: Mapping[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_type": "HumanVsAICritic",
            "preset": self.config.preset,
            "config": self.config.to_dict(),
            "model_state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = dict(extra)
        tmp = out_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)
        return out_path


def load_human_critic(path: str | Path, device: str | torch.device = "cpu") -> HumanVsAICritic:
    """Load a trained ``HumanVsAICritic`` checkpoint onto ``device`` in eval mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    preset = str(payload.get("preset", "full"))
    cfg_dict = payload.get("config")
    if isinstance(cfg_dict, Mapping):
        cfg = HumanCriticConfig(
            preset=preset,  # type: ignore[arg-type]
            channels=tuple(int(v) for v in cfg_dict.get("channels", (48, 96, 192, 320))),  # type: ignore[arg-type]
            rhythm_dim=int(cfg_dict.get("rhythm_dim", 320)),
            rhythm_heads=int(cfg_dict.get("rhythm_heads", 8)),
            rhythm_layers=int(cfg_dict.get("rhythm_layers", 4)),
            rhythm_ffn=int(cfg_dict.get("rhythm_ffn", 1024)),
            forensic_dim=int(cfg_dict.get("forensic_dim", 128)),
            dropout=float(cfg_dict.get("dropout", 0.1)),
        )
    else:
        cfg = HumanCriticConfig.from_preset(preset)  # type: ignore[arg-type]
    model = HumanVsAICritic(preset=cfg.preset, config=cfg)
    sd = payload.get("model_state_dict", payload)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Model 2: EvalHumanDetector (Architecturally Distinct Frozen Judge)
# ---------------------------------------------------------------------------


class _ConvNeXtBlock2d(nn.Module):
    """Large-kernel 7x7 depthwise ConvNeXt block (architecturally distinct from 3x3 ResNet)."""

    def __init__(self, dim: int, expand: int = 3) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(1, dim)  # Channel-wise LayerNorm equivalent in NCHW
        self.pw1 = nn.Conv2d(dim, dim * expand, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * expand, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(self.act(self.pw1(self.norm(self.dwconv(x)))))
        return x + h


@dataclass(frozen=True)
class EvalDetectorConfig:
    """Configuration for architecturally distinct ``EvalHumanDetector``."""

    preset: Literal["smoke", "full"] = "full"
    dims: tuple[int, int, int, int] = (48, 96, 192, 288)
    gru_hidden: int = 192
    fft_hidden: int = 128
    forensic_dim: int = 96
    dropout: float = 0.15

    @classmethod
    def from_preset(cls, preset: Literal["smoke", "full"] = "full") -> EvalDetectorConfig:
        if preset == "full":
            return cls(preset="full")
        if preset == "smoke":
            return cls(
                preset="smoke",
                dims=(16, 32, 64, 96),
                gru_hidden=48,
                fft_hidden=48,
                forensic_dim=32,
                dropout=0.0,
            )
        raise ValueError(f"Unknown EvalDetectorConfig preset: {preset!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EvalHumanDetector(nn.Module):
    """Disjoint Frozen Authenticity Judge: ConvNeXt-7x7 + 2D FFT Spectral + BiGRU + Forensics.

    Zero architectural or weight overlap with ``HumanVsAICritic``. Trained strictly on
    disjoint real writers and strictly held-out frontier AI generators (e.g., ``nano3`` /
    ``nano-pro``) so benchmark ``P_human`` scores cannot be reward-hacked.
    """

    def __init__(
        self,
        preset: Literal["smoke", "full"] = "full",
        *,
        config: EvalDetectorConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or EvalDetectorConfig.from_preset(preset)
        d0, d1, d2, d3 = self.config.dims

        # Branch A: ConvNeXt 7x7 depthwise backbone
        self.stem = nn.Sequential(
            nn.Conv2d(1, d0, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(1, d0),
        )
        self.stage1 = nn.Sequential(_ConvNeXtBlock2d(d0), _ConvNeXtBlock2d(d0))
        self.down2 = nn.Sequential(nn.GroupNorm(1, d0), nn.Conv2d(d0, d1, kernel_size=2, stride=2))
        self.stage2 = nn.Sequential(_ConvNeXtBlock2d(d1), _ConvNeXtBlock2d(d1))
        self.down3 = nn.Sequential(nn.GroupNorm(1, d1), nn.Conv2d(d1, d2, kernel_size=2, stride=2))
        self.stage3 = nn.Sequential(_ConvNeXtBlock2d(d2), _ConvNeXtBlock2d(d2))
        self.down4 = nn.Sequential(nn.GroupNorm(1, d2), nn.Conv2d(d2, d3, kernel_size=(2, 1), stride=(2, 1)))
        self.stage4 = nn.Sequential(_ConvNeXtBlock2d(d3), _ConvNeXtBlock2d(d3))

        # Branch B: 2D FFT log-power spectral encoder (16x16 adaptive-pooled half-spectrum -> 256)
        self.fft_encoder = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, self.config.fft_hidden),
            nn.GELU(),
            nn.Linear(self.config.fft_hidden, self.config.fft_hidden),
            nn.GELU(),
        )

        # Branch C: Bidirectional GRU horizontal rhythm sequence encoder
        self.rhythm_gru = nn.GRU(
            input_size=d3,
            hidden_size=self.config.gru_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=self.config.dropout,
        )

        # Branch D: Differentiable 7-metric forensics
        self.forensic_mlp = nn.Sequential(
            nn.LayerNorm(len(FORENSIC_FEATURE_NAMES)),
            nn.Linear(len(FORENSIC_FEATURE_NAMES), self.config.forensic_dim),
            nn.GELU(),
        )

        fused_dim = d3 + self.config.gru_hidden * 4 + self.config.fft_hidden + self.config.forensic_dim
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, d3),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(d3, 1),
        )

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _extract_fft_descriptor(self, x: torch.Tensor) -> torch.Tensor:
        # Compute 2D real FFT log-power spectrum strictly in FP32
        xf = x.float().squeeze(1)  # [B, H, W]
        spec = torch.fft.rfft2(xf, norm="ortho")
        log_pow = torch.log1p(spec.real.pow(2) + spec.imag.pow(2)).unsqueeze(1)  # [B, 1, H, W//2+1]
        pooled = F.adaptive_avg_pool2d(log_pow, (16, 16)).flatten(1)  # [B, 256]
        return pooled

    def forward(self, strip: torch.Tensor) -> dict[str, torch.Tensor]:
        x = _standardize_strip_tensor(strip)
        if x.shape[-2:] != (LINE_STRIP_H, LINE_STRIP_W):
            x = F.interpolate(x, size=(LINE_STRIP_H, LINE_STRIP_W), mode="bilinear", align_corners=False)

        forensics = extract_human_forensics(x)
        fft_raw = self._extract_fft_descriptor(x)

        h = self.stage1(self.stem(x))
        h = self.stage2(self.down2(h))
        h = self.stage3(self.down3(h))
        h = self.stage4(self.down4(h))  # [B, d3, 6, 64]

        spatial_vec = h.mean(dim=(-2, -1))
        seq = h.mean(dim=2).transpose(1, 2)  # [B, 64, d3]
        gru_out, _ = self.rhythm_gru(seq)  # [B, 64, 2*H]
        gru_mean = gru_out.mean(dim=1)
        gru_std = torch.sqrt(gru_out.var(dim=1, unbiased=False).clamp(min=1e-6))

        fft_vec = self.fft_encoder(fft_raw.to(spatial_vec.dtype))
        for_vec = self.forensic_mlp(forensics.to(spatial_vec.dtype))

        fused = torch.cat([spatial_vec, gru_mean, gru_std, fft_vec, for_vec], dim=-1)
        logit = self.classifier(fused).squeeze(-1).float()
        prob_human = torch.sigmoid(logit)

        return {
            "logit": logit,
            "prob_human": prob_human,
            "forensics": forensics,
            "spectral_feat": fft_vec,
        }

    def save_checkpoint(self, path: str | Path, extra: Mapping[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_type": "EvalHumanDetector",
            "preset": self.config.preset,
            "config": self.config.to_dict(),
            "model_state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = dict(extra)
        tmp = out_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)
        return out_path


def load_eval_human_detector(path: str | Path, device: str | torch.device = "cpu") -> EvalHumanDetector:
    """Load a strictly frozen ``EvalHumanDetector`` checkpoint onto ``device``."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    preset = str(payload.get("preset", "full"))
    cfg_dict = payload.get("config")
    if isinstance(cfg_dict, Mapping):
        cfg = EvalDetectorConfig(
            preset=preset,  # type: ignore[arg-type]
            dims=tuple(int(v) for v in cfg_dict.get("dims", (48, 96, 192, 288))),  # type: ignore[arg-type]
            gru_hidden=int(cfg_dict.get("gru_hidden", 192)),
            fft_hidden=int(cfg_dict.get("fft_hidden", 128)),
            forensic_dim=int(cfg_dict.get("forensic_dim", 96)),
            dropout=float(cfg_dict.get("dropout", 0.15)),
        )
    else:
        cfg = EvalDetectorConfig.from_preset(preset)  # type: ignore[arg-type]
    model = EvalHumanDetector(preset=cfg.preset, config=cfg)
    sd = payload.get("model_state_dict", payload)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


__all__ = [
    "LINE_STRIP_H",
    "LINE_STRIP_W",
    "FORENSIC_FEATURE_NAMES",
    "HumanCriticConfig",
    "HumanVsAICritic",
    "EvalDetectorConfig",
    "EvalHumanDetector",
    "normalize_image_to_ink_strip",
    "extract_human_forensics",
    "extract_human_forensics_dict",
    "make_causal_neat_counterfactual",
    "load_human_critic",
    "load_eval_human_detector",
]
