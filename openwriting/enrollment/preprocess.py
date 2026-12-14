"""Casual offline handwriting preprocessing, rectification, and soft segmentation.

Maps messy user photos (homework, notes, exams with printed text, ruling lines,
shadows, arbitrary ink colors, and faint pencil strokes) into continuous [0, 1]
multitask segmentation maps and a padded ReferenceBatch without hard early
thresholding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from openwriting.contracts import ReferenceBatch

ImageLike = Union[str, Path, Image.Image, np.ndarray, torch.Tensor]

PATCH_SIZE = 96
MAX_PATCHES = 64
MAX_LINES = 16
LINE_FEATURE_DIM = 128


@dataclass
class SegmentationMaps:
    """Continuous multitask soft segmentation maps in [0, 1].

    All tensors have shape ``[B, 1, H, W]`` with float values strictly in ``[0, 1]``.
    """

    handwriting: torch.Tensor
    printed_text: torch.Tensor
    ruling_grid: torch.Tensor
    background: torch.Tensor
    occlusion: torch.Tensor

    def as_stacked(self) -> torch.Tensor:
        """Stack all 5 probability channels into ``[B, 5, H, W]``."""
        return torch.cat(
            [
                self.handwriting,
                self.printed_text,
                self.ruling_grid,
                self.background,
                self.occlusion,
            ],
            dim=1,
        )


def load_image_tensor(
    source: ImageLike,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Convert an image path, PIL Image, ndarray, or tensor to ``[B, 3, H, W]`` in ``[0, 1]``."""
    if isinstance(source, (str, Path)):
        with Image.open(source) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    elif isinstance(source, Image.Image):
        arr = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    elif isinstance(source, np.ndarray):
        arr = source
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
            if arr.size > 0 and float(np.nanmax(arr)) > 1.5:
                arr = arr / 255.0
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim == 3:
            if arr.shape[-1] == 4:
                arr = arr[..., :3]
            if arr.shape[-1] == 3:
                tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            elif arr.shape[0] == 3:
                tensor = torch.from_numpy(arr).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 3D ndarray shape for image: {arr.shape}")
        elif arr.ndim == 4:
            if arr.shape[1] == 3:
                tensor = torch.from_numpy(arr)
            elif arr.shape[-1] in (3, 4):
                tensor = torch.from_numpy(arr[..., :3]).permute(0, 3, 1, 2)
            else:
                raise ValueError(f"Unsupported 4D ndarray shape for image: {arr.shape}")
        else:
            raise ValueError(f"Unsupported ndarray ndim={arr.ndim} for image")
    elif isinstance(source, torch.Tensor):
        tensor = source.detach() if not source.requires_grad else source
        if tensor.dtype == torch.uint8:
            tensor = tensor.to(dtype=dtype) / 255.0
        else:
            tensor = tensor.to(dtype=dtype)
            if tensor.numel() > 0 and float(tensor.detach().max().item()) > 1.5:
                tensor = tensor / 255.0
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0).repeat(3, 1, 1).unsqueeze(0)
        elif tensor.ndim == 3:
            if tensor.shape[0] == 3:
                tensor = tensor.unsqueeze(0)
            elif tensor.shape[-1] in (3, 4):
                tensor = tensor[..., :3].permute(2, 0, 1).unsqueeze(0)
            else:
                raise ValueError(f"Unsupported 3D tensor shape for image: {tuple(tensor.shape)}")
        elif tensor.ndim == 4:
            if tensor.shape[1] == 3:
                pass
            elif tensor.shape[-1] in (3, 4):
                tensor = tensor[..., :3].permute(0, 3, 1, 2)
            else:
                raise ValueError(f"Unsupported 4D tensor shape for image: {tuple(tensor.shape)}")
        else:
            raise ValueError(f"Unsupported tensor ndim={tensor.ndim} for image")
    else:
        raise TypeError(f"Unsupported image input type: {type(source)!r}")

    tensor = tensor.to(device=device, dtype=dtype).clamp(0.0, 1.0)
    return tensor.contiguous()


def estimate_soft_background(rgb: torch.Tensor, kernel_size: int = 31) -> torch.Tensor:
    """Estimate smooth local paper reflectance ``[B, 3, H, W]`` across shadows/lighting."""
    b, c, h, w = rgb.shape
    scale = max(1, min(4, min(h, w) // 48))
    if scale > 1:
        small = F.interpolate(
            rgb,
            size=(max(16, h // scale), max(16, w // scale)),
            mode="bilinear",
            align_corners=False,
        )
    else:
        small = rgb

    k = max(7, int(kernel_size // scale))
    if k % 2 == 0:
        k += 1
    k = min(k, min(small.shape[-2], small.shape[-1]))
    if k % 2 == 0:
        k = max(1, k - 1)
    pad = k // 2

    # Morphological closing (dilate then erode) erases thin dark strokes while
    # remaining unbiased on smooth illumination ramps and cast shadow gradients.
    dilated = F.max_pool2d(F.pad(small, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    closed = -F.max_pool2d(F.pad(-dilated, (pad, pad, pad, pad), mode="reflect"), k, stride=1)
    smooth_k = max(5, (k // 3) | 1)
    spad = smooth_k // 2
    smooth_bg = F.avg_pool2d(
        F.pad(closed, (spad, spad, spad, spad), mode="reflect"),
        smooth_k,
        stride=1,
    )
    bg = F.interpolate(smooth_bg, size=(h, w), mode="bilinear", align_corners=False)
    return bg.clamp(0.05, 1.0)


def _rotate_image(img: torch.Tensor, angle_deg: torch.Tensor) -> torch.Tensor:
    """Rotate ``[B, C, H, W]`` around center by per-item ``angle_deg [B]`` (degrees)."""
    b, _, h, w = img.shape
    rad = angle_deg * (math.pi / 180.0)
    cos_a = torch.cos(rad)
    sin_a = torch.sin(rad)

    aspect = float(w) / max(float(h), 1.0)
    theta = torch.zeros(b, 2, 3, device=img.device, dtype=img.dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a / aspect
    theta[:, 1, 0] = sin_a * aspect
    theta[:, 1, 1] = cos_a

    grid = F.affine_grid(theta, size=list(img.shape), align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def _perspective_rectify(img: torch.Tensor, quad_xy: torch.Tensor) -> torch.Tensor:
    """Warp ``[B, C, H, W]`` using 4 source corner points ``quad_xy [B, 4, 2]`` (TL, TR, BR, BL)."""
    b, _, h, w = img.shape
    device, dtype = img.device, img.dtype
    dst = torch.tensor(
        [[0.0, 0.0], [w - 1.0, 0.0], [w - 1.0, h - 1.0], [0.0, h - 1.0]],
        device=device,
        dtype=dtype,
    ).unsqueeze(0).expand(b, -1, -1)

    ys = torch.linspace(0.0, h - 1.0, h, device=device, dtype=dtype)
    xs = torch.linspace(0.0, w - 1.0, w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ones = torch.ones_like(gx)
    dst_grid = torch.stack([gx, gy, ones], dim=-1).reshape(-1, 3)  # [H*W, 3]

    out_list = []
    for i in range(b):
        src_pts = quad_xy[i].to(device=device, dtype=dtype)
        dst_pts = dst[i]
        # Solve homography mapping destination pixel -> source pixel.
        rows = []
        rhs = []
        for p in range(4):
            xd, yd = dst_pts[p, 0], dst_pts[p, 1]
            xs_p, ys_p = src_pts[p, 0], src_pts[p, 1]
            rows.append(torch.stack([xd, yd, torch.tensor(1.0, device=device, dtype=dtype),
                                     torch.tensor(0.0, device=device, dtype=dtype),
                                     torch.tensor(0.0, device=device, dtype=dtype),
                                     torch.tensor(0.0, device=device, dtype=dtype),
                                     -xd * xs_p, -yd * xs_p]))
            rhs.append(xs_p)
            rows.append(torch.stack([torch.tensor(0.0, device=device, dtype=dtype),
                                     torch.tensor(0.0, device=device, dtype=dtype),
                                     torch.tensor(0.0, device=device, dtype=dtype),
                                     xd, yd, torch.tensor(1.0, device=device, dtype=dtype),
                                     -xd * ys_p, -yd * ys_p]))
            rhs.append(ys_p)
        A = torch.stack(rows, dim=0)
        bv = torch.stack(rhs, dim=0)
        h_vec = torch.linalg.solve(A, bv)
        H_mat = torch.cat([h_vec, torch.ones(1, device=device, dtype=dtype)], dim=0).reshape(3, 3)
        mapped = dst_grid @ H_mat.T
        denom = mapped[:, 2:3].clamp(min=1e-6)
        uv = mapped[:, :2] / denom
        norm_x = (uv[:, 0] / max(w - 1.0, 1.0)) * 2.0 - 1.0
        norm_y = (uv[:, 1] / max(h - 1.0, 1.0)) * 2.0 - 1.0
        grid = torch.stack([norm_x, norm_y], dim=-1).reshape(1, h, w, 2)
        warped = F.grid_sample(
            img[i : i + 1], grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        out_list.append(warped)
    return torch.cat(out_list, dim=0)


def rectify_document(
    rgb: torch.Tensor,
    max_skew_deg: float = 12.0,
    quad_xy: Optional[torch.Tensor] = None,
    min_rotate_deg: float = 0.75,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically rectify page perspective (if ``quad_xy`` given) or deskew lines.

    Returns ``(rectified_rgb [B, 3, H, W], estimated_skew_deg [B])``.
    """
    b, _, h, w = rgb.shape
    device, dtype = rgb.device, rgb.dtype
    if quad_xy is not None:
        return _perspective_rectify(rgb, quad_xy), torch.zeros(b, device=device, dtype=dtype)

    if max_skew_deg <= 0.0 or min(h, w) < 32:
        return rgb, torch.zeros(b, device=device, dtype=dtype)

    with torch.no_grad():
        bg = estimate_soft_background(rgb)
        rel = (rgb / bg.clamp(min=0.15)).clamp(0.0, 1.0)
        darkness = (1.0 - rel).max(dim=1, keepdim=True).values
        # Downsample for fast deterministic skew search.
        scale = max(1, max(h, w) // 160)
        small = F.interpolate(
            darkness,
            size=(max(24, h // scale), max(24, w // scale)),
            mode="bilinear",
            align_corners=False,
        )
        coarse_angles = torch.linspace(-max_skew_deg, max_skew_deg, 17, device=device, dtype=dtype)
        best_angles = torch.zeros(b, device=device, dtype=dtype)
        for i in range(b):
            sample = small[i : i + 1]
            if float(sample.max().item()) < 0.03:
                continue
            best_score = -1.0
            best_ang = 0.0
            for ang in coarse_angles:
                rot = _rotate_image(sample, ang.unsqueeze(0))
                proj = rot.mean(dim=-1)  # horizontal projection [1, 1, H']
                score = float(proj.var(unbiased=False).item())
                if score > best_score:
                    best_score = score
                    best_ang = float(ang.item())
            # Fine search around best coarse angle.
            fine_angles = torch.linspace(best_ang - 1.5, best_ang + 1.5, 7, device=device, dtype=dtype)
            for ang in fine_angles:
                rot = _rotate_image(sample, ang.unsqueeze(0))
                proj = rot.mean(dim=-1)
                score = float(proj.var(unbiased=False).item())
                if score > best_score:
                    best_score = score
                    best_ang = float(ang.item())
            if abs(best_ang) >= min_rotate_deg:
                best_angles[i] = best_ang

    if bool((best_angles.abs() >= min_rotate_deg).any().item()):
        rectified = _rotate_image(rgb, best_angles)
    else:
        rectified = rgb
    return rectified, best_angles


def compute_soft_skeleton(handwriting: torch.Tensor) -> torch.Tensor:
    """Compute differentiable continuous soft centerline response in ``[0, 1]``.

    Works on ``[..., 1, H, W]`` without binary thinning so faint pencil strokes
    remain intact.
    """
    orig_shape = handwriting.shape
    hw = handwriting.reshape(-1, 1, orig_shape[-2], orig_shape[-1]).clamp(0.0, 1.0)
    device, dtype = hw.device, hw.dtype

    gauss = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=dtype,
    ).reshape(1, 1, 3, 3) / 16.0
    lap = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=device,
        dtype=dtype,
    ).reshape(1, 1, 3, 3)

    smooth = F.conv2d(F.pad(hw, (1, 1, 1, 1), mode="reflect"), gauss)
    local_max = F.max_pool2d(F.pad(smooth, (1, 1, 1, 1), mode="reflect"), 3, stride=1)
    ridge = smooth * torch.exp(-(((local_max - smooth) / 0.14) ** 2))
    neg_lap = F.relu(-F.conv2d(F.pad(smooth, (1, 1, 1, 1), mode="reflect"), lap))
    skel = (0.75 * ridge + 0.50 * torch.minimum(smooth, neg_lap * 1.5)).clamp(0.0, 1.0)
    return skel.reshape(orig_shape)


def classical_soft_segment(rgb: torch.Tensor) -> SegmentationMaps:
    """Fast deterministic analytical multitask soft segmentation in ``[0, 1]``.

    Designed specifically to preserve faint pencil strokes (no hard early
    thresholding), factor out uneven desk shadows, suppress long straight ruling
    lines, and separate printed text from handwriting softly.
    """
    b, _, h, w = rgb.shape
    device, dtype = rgb.device, rgb.dtype

    bg = estimate_soft_background(rgb)
    rel = (rgb / bg.clamp(min=0.15)).clamp(0.0, 1.2)
    channel_drop = (1.0 - rel).clamp(0.0, 1.0)
    max_drop = channel_drop.max(dim=1, keepdim=True).values
    lum_drop = (
        0.299 * channel_drop[:, 0:1]
        + 0.587 * channel_drop[:, 1:2]
        + 0.114 * channel_drop[:, 2:3]
    )
    rel_mean = rel.mean(dim=1, keepdim=True)
    chroma_dev = torch.sqrt(((rel - rel_mean) ** 2).sum(dim=1, keepdim=True) + 1e-8)

    # Color-invariant continuous optical ink response; preserves faint pencil strokes.
    raw_ink = (0.65 * max_drop + 0.35 * lum_drop + 0.30 * chroma_dev).clamp(0.0, 1.5)
    ink_prob = (1.0 - torch.exp(-6.0 * raw_ink)).clamp(0.0, 1.0)

    # --- Ruling / grid soft probability ---
    # Detect long thin straight horizontal and vertical structures spanning >= 1/5 page.
    k_h = min(65, max(21, (w // 4) | 1))
    k_v = min(65, max(21, (h // 4) | 1))
    if k_h > w:
        k_h = max(3, w if w % 2 == 1 else w - 1)
    if k_v > h:
        k_v = max(3, h if h % 2 == 1 else h - 1)

    pad_h = k_h // 2
    h_run = F.avg_pool2d(
        F.pad(ink_prob, (pad_h, pad_h, 0, 0), mode="reflect"),
        kernel_size=(1, k_h),
        stride=1,
    )
    v_thick = F.avg_pool2d(
        F.pad(ink_prob, (0, 0, 4, 4), mode="reflect"),
        kernel_size=(9, 1),
        stride=1,
    )
    # A ruling line has high long-range support AND narrow perpendicular thickness.
    h_ruling = torch.sigmoid(14.0 * (h_run - 0.28)) * torch.sigmoid(12.0 * (0.34 - v_thick))

    pad_v = k_v // 2
    v_run = F.avg_pool2d(
        F.pad(ink_prob, (0, 0, pad_v, pad_v), mode="reflect"),
        kernel_size=(k_v, 1),
        stride=1,
    )
    h_thick = F.avg_pool2d(
        F.pad(ink_prob, (4, 4, 0, 0), mode="reflect"),
        kernel_size=(1, 9),
        stride=1,
    )
    v_ruling = torch.sigmoid(14.0 * (v_run - 0.28)) * torch.sigmoid(12.0 * (0.34 - h_thick))

    ruling_grid = (torch.maximum(h_ruling, v_ruling) * ink_prob).clamp(0.0, 1.0)

    # --- Occlusion soft probability (shadows, fingers, large solid dark blobs) ---
    bg_lum = 0.299 * bg[:, 0:1] + 0.587 * bg[:, 1:2] + 0.114 * bg[:, 2:3]
    flat_bg = bg_lum.reshape(b, -1)
    page_bright = torch.quantile(flat_bg, 0.85, dim=-1).reshape(b, 1, 1, 1).clamp(min=0.2)
    shadow_drop = ((page_bright - bg_lum) / page_bright - 0.18).clamp(0.0, 1.0)

    blob_k = min(15, min(h, w) if min(h, w) % 2 == 1 else max(3, min(h, w) - 1))
    bpad = blob_k // 2
    solid_blob = -F.max_pool2d(
        F.pad(-raw_ink.clamp(0.0, 1.0), (bpad, bpad, bpad, bpad), mode="reflect"),
        kernel_size=blob_k,
        stride=1,
    )
    occlusion = (1.0 - torch.exp(-3.5 * (shadow_drop + 1.8 * solid_blob))).clamp(0.0, 1.0)

    # --- Printed text vs handwriting soft separation ---
    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    ).reshape(1, 1, 3, 3)
    sobel_y = sobel_x.transpose(-1, -2)
    ink_pad = F.pad(raw_ink, (1, 1, 1, 1), mode="reflect")
    gx = F.conv2d(ink_pad, sobel_x).abs()
    gy = F.conv2d(ink_pad, sobel_y).abs()
    grad_mag = gx + gy + 1e-4
    rectilinear = (gx - gy).abs() / grad_mag

    win = min(15, min(h, w) if min(h, w) % 2 == 1 else max(3, min(h, w) - 1))
    wpad = win // 2
    local_rect = F.avg_pool2d(
        F.pad(rectilinear * ink_prob, (wpad, wpad, wpad, wpad), mode="reflect"),
        kernel_size=win,
        stride=1,
    ) / (
        F.avg_pool2d(
            F.pad(ink_prob, (wpad, wpad, wpad, wpad), mode="reflect"),
            kernel_size=win,
            stride=1,
        )
        + 1e-3
    )
    local_chroma = F.avg_pool2d(
        F.pad(chroma_dev, (wpad, wpad, wpad, wpad), mode="reflect"),
        kernel_size=win,
        stride=1,
    )
    local_density = F.avg_pool2d(
        F.pad(ink_prob, (wpad, wpad, wpad, wpad), mode="reflect"),
        kernel_size=win,
        stride=1,
    )
    # Crisp printed text tends to be achromatic and strongly axis-aligned/rectilinear.
    printed_logit = (
        10.0 * (local_rect - 0.84)
        + 1.5 * (local_density - 0.20)
        - 10.0 * local_chroma
    )
    printed_cue = torch.sigmoid(printed_logit)

    non_ruling_ink = (ink_prob * (1.0 - 0.96 * ruling_grid) * (1.0 - 0.70 * solid_blob)).clamp(
        0.0, 1.0
    )
    printed_text = (non_ruling_ink * printed_cue).clamp(0.0, 1.0)
    handwriting = (non_ruling_ink * (1.0 - 0.82 * printed_cue)).clamp(0.0, 1.0)

    fg_union = torch.maximum(
        torch.maximum(handwriting, printed_text),
        torch.maximum(ruling_grid, occlusion),
    )
    background = (1.0 - fg_union).clamp(0.0, 1.0)

    return SegmentationMaps(
        handwriting=handwriting,
        printed_text=printed_text,
        ruling_grid=ruling_grid,
        background=background,
        occlusion=occlusion,
    )


class _ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 4) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0 and g > 1:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SoftSegmentationNet(nn.Module):
    """Hybrid analytical + trainable multitask soft segmentation network.

    Starts calibrated to the analytical soft segmenter (``residual_scale == 0``)
    so vertical-slice enrollment works cleanly before GPU training while remaining
    100% end-to-end differentiable and trainable on Colab A100.
    """

    def __init__(self, base_channels: int = 24, mode: str = "hybrid") -> None:
        super().__init__()
        if mode not in ("classical", "hybrid", "neural"):
            raise ValueError(f"Unsupported segmentation mode: {mode!r}")
        self.mode = mode
        c1, c2 = base_channels, base_channels * 2
        self.enc1 = nn.Sequential(_ConvGNAct(8, c1), _ConvGNAct(c1, c1))
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(min(8, c2), c2),
            nn.SiLU(inplace=True),
            _ConvGNAct(c2, c2),
        )
        self.dec1 = nn.Sequential(_ConvGNAct(c1 + c2, c1), nn.Conv2d(c1, 5, kernel_size=1))
        # Zero-initialized gate preserves analytical calibration before training.
        self.residual_scale = nn.Parameter(torch.zeros(1, 5, 1, 1))

    def forward(self, rgb: torch.Tensor) -> SegmentationMaps:
        classical = classical_soft_segment(rgb)
        if self.mode == "classical":
            return classical

        c_stack = classical.as_stacked()
        feats_in = torch.cat([rgb, c_stack], dim=1)
        e1 = self.enc1(feats_in)
        e2 = self.enc2(e1)
        up = F.interpolate(e2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        delta_logits = self.dec1(torch.cat([e1, up], dim=1))

        if self.mode == "neural":
            probs = torch.sigmoid(delta_logits)
        else:
            eps = 1e-4
            base_logits = torch.logit(c_stack.clamp(eps, 1.0 - eps))
            probs = torch.sigmoid(base_logits + self.residual_scale * delta_logits)

        return SegmentationMaps(
            handwriting=probs[:, 0:1],
            printed_text=probs[:, 1:2],
            ruling_grid=probs[:, 2:3],
            background=probs[:, 3:4],
            occlusion=probs[:, 4:5],
        )


def _find_1d_spans(
    profile: np.ndarray,
    threshold: float,
    min_len: int = 4,
    merge_gap: int = 3,
) -> list[Tuple[int, int]]:
    """Find contiguous ``[start, end)`` spans where 1D soft energy exceeds ``threshold``."""
    active = profile > threshold
    n = len(profile)
    spans: list[Tuple[int, int]] = []
    i = 0
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < n and active[j]:
            j += 1
        if spans and (i - spans[-1][1]) <= merge_gap:
            spans[-1] = (spans[-1][0], j)
        else:
            spans.append((i, j))
        i = j
    return [(s, e) for (s, e) in spans if (e - s) >= min_len]


def _extract_square_patch(
    tensor_chw: torch.Tensor,
    box_xyxy: Tuple[float, float, float, float],
    pad_value: float,
    out_size: int = PATCH_SIZE,
) -> torch.Tensor:
    """Aspect-preserving square crop around ``box_xyxy`` resized to ``out_size x out_size``."""
    c, h, w = tensor_chw.shape
    x1, y1, x2, y2 = box_xyxy
    bw = max(x2 - x1, 2.0)
    bh = max(y2 - y1, 2.0)
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(bw, bh) * 1.18
    side = max(side, 8.0)

    sx1 = int(math.floor(cx - 0.5 * side))
    sy1 = int(math.floor(cy - 0.5 * side))
    sx2 = int(math.ceil(cx + 0.5 * side))
    sy2 = int(math.ceil(cy + 0.5 * side))
    crop_h = max(1, sy2 - sy1)
    crop_w = max(1, sx2 - sx1)

    canvas = torch.full(
        (c, crop_h, crop_w),
        fill_value=pad_value,
        device=tensor_chw.device,
        dtype=tensor_chw.dtype,
    )
    ix1 = max(0, sx1)
    iy1 = max(0, sy1)
    ix2 = min(w, sx2)
    iy2 = min(h, sy2)
    if ix2 > ix1 and iy2 > iy1:
        canvas[:, (iy1 - sy1) : (iy2 - sy1), (ix1 - sx1) : (ix2 - sx1)] = tensor_chw[
            :, iy1:iy2, ix1:ix2
        ]

    resized = F.interpolate(
        canvas.unsqueeze(0),
        size=(out_size, out_size),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0)
    return resized


def _compute_line_feature(
    hw_line: np.ndarray,
    line_box: Tuple[int, int, int, int],
    patch_boxes: Sequence[Tuple[float, float, float, float]],
    img_h: int,
    img_w: int,
) -> np.ndarray:
    """Compute a deterministic 128-D line layout, rhythm, slant, and baseline vector."""
    feat = np.zeros(LINE_FEATURE_DIM, dtype=np.float32)
    x1, y1, x2, y2 = line_box
    lh = max(y2 - y1, 1)
    lw = max(x2 - x1, 1)

    # [0:8] Global line geometry in normalized page coordinates.
    feat[0] = (0.5 * (y1 + y2)) / max(img_h, 1)
    feat[1] = lh / max(img_h, 1)
    feat[2] = x1 / max(img_w, 1)
    feat[3] = x2 / max(img_w, 1)
    feat[4] = lw / max(img_w, 1)
    feat[5] = len(patch_boxes) / float(MAX_PATCHES)
    feat[6] = float(hw_line.mean())
    feat[7] = float(hw_line.std())

    # [8:40] 16 horizontal bins of vertical center-of-mass and spread (baseline trajectory).
    ys = np.linspace(0.0, 1.0, lh, dtype=np.float32)[:, None]
    n_bins = 16
    edges = np.linspace(0, lw, n_bins + 1, dtype=np.int32)
    com_vals = np.zeros(n_bins, dtype=np.float32)
    bin_weights = np.zeros(n_bins, dtype=np.float32)
    for bi in range(n_bins):
        bx1, bx2 = int(edges[bi]), max(int(edges[bi + 1]), int(edges[bi]) + 1)
        sl = hw_line[:, bx1 : min(bx2, lw)]
        mass = float(sl.sum())
        if mass > 1e-5:
            com = float((sl * ys).sum() / mass)
            spread = float(np.sqrt(max(((sl * ((ys - com) ** 2)).sum() / mass), 0.0)))
            feat[8 + bi] = com
            feat[24 + bi] = spread
            com_vals[bi] = com
            bin_weights[bi] = mass

    # [40:44] Baseline linear slope, intercept, wobble residual, curvature.
    valid_bins = bin_weights > 1e-4
    if valid_bins.sum() >= 2:
        xs_b = np.linspace(-1.0, 1.0, n_bins, dtype=np.float32)[valid_bins]
        ys_b = com_vals[valid_bins]
        slope, intercept = np.polyfit(xs_b, ys_b, 1)
        resid = ys_b - (slope * xs_b + intercept)
        feat[40] = float(slope)
        feat[41] = float(intercept)
        feat[42] = float(np.sqrt(np.mean(resid**2)))
        feat[43] = float(np.max(np.abs(resid)))

    # [44:76] 32-bin horizontal energy cadence profile (rhythm).
    h_prof = hw_line.mean(axis=0)
    if h_prof.size > 0:
        idx = np.linspace(0, h_prof.size - 1, 32)
        feat[44:76] = np.interp(idx, np.arange(h_prof.size), h_prof).astype(np.float32)

    # [76:84] 8-bin stroke gradient orientation histogram (captures slant).
    if lh >= 3 and lw >= 3:
        gy, gx = np.gradient(hw_line)
        mag = np.hypot(gx, gy) * hw_line
        ang = np.mod(np.arctan2(gy, gx), np.pi)  # [0, pi)
        hist, _ = np.histogram(ang, bins=8, range=(0.0, np.pi), weights=mag)
        hist_sum = float(hist.sum())
        if hist_sum > 1e-6:
            feat[76:84] = (hist / hist_sum).astype(np.float32)

    # [84:108] Inter-patch gap and patch width statistics normalized by line height.
    if patch_boxes:
        widths = np.array([(b[2] - b[0]) / lh for b in patch_boxes], dtype=np.float32)
        heights = np.array([(b[3] - b[1]) / lh for b in patch_boxes], dtype=np.float32)
        aspects = np.array(
            [(b[2] - b[0]) / max(b[3] - b[1], 1.0) for b in patch_boxes],
            dtype=np.float32,
        )
        feat[84] = float(widths.mean())
        feat[85] = float(widths.std())
        feat[86] = float(heights.mean())
        feat[87] = float(heights.std())
        feat[88] = float(aspects.mean())
        feat[89] = float(aspects.std())
        if len(patch_boxes) >= 2:
            gaps = np.array(
                [
                    (patch_boxes[k + 1][0] - patch_boxes[k][2]) / lh
                    for k in range(len(patch_boxes) - 1)
                ],
                dtype=np.float32,
            )
            feat[90] = float(gaps.mean())
            feat[91] = float(gaps.std())
            feat[92] = float(np.median(gaps))
            feat[93] = float(gaps.min())
            feat[94] = float(gaps.max())
            ghist, _ = np.histogram(gaps, bins=12, range=(-0.5, 2.5))
            feat[95:107] = (ghist / max(len(gaps), 1)).astype(np.float32)

    # [108:128] Low-frequency DCT/FFT cadence spectrum of horizontal energy profile.
    if h_prof.size >= 4:
        centered = h_prof - h_prof.mean()
        spec = np.abs(np.fft.rfft(centered))
        spec_norm = float(np.linalg.norm(spec)) + 1e-6
        k_spec = min(20, spec.size)
        feat[108 : 108 + k_spec] = (spec[:k_spec] / spec_norm).astype(np.float32)

    return feat


def extract_reference_batch(
    rgb: torch.Tensor,
    seg: SegmentationMaps,
    *,
    max_patches: int = MAX_PATCHES,
    max_lines: int = MAX_LINES,
    include_skeleton: bool = True,
    content_ids: Optional[Sequence[Sequence[int]]] = None,
    content_confs: Optional[Sequence[Sequence[float]]] = None,
    manual_boxes: Optional[Sequence[Sequence[Tuple[float, float, float, float]]]] = None,
) -> ReferenceBatch:
    """Extract padded ``ReferenceBatch`` from rectified RGB and soft segmentation maps.

    Preserves unnormalized ``box_xyxy`` pixel coordinates, sets ``content_id = -1``
    when unknown, and keeps all continuous soft stroke probabilities intact.
    """
    max_patches = min(int(max_patches), MAX_PATCHES)
    max_lines = min(int(max_lines), MAX_LINES)

    b, _, h, w = rgb.shape
    device, dtype = rgb.device, rgb.dtype
    skel_full = compute_soft_skeleton(seg.handwriting) if include_skeleton else None

    patch_rgb = torch.zeros(b, max_patches, 3, PATCH_SIZE, PATCH_SIZE, device=device, dtype=dtype)
    patch_hw = torch.zeros(b, max_patches, 1, PATCH_SIZE, PATCH_SIZE, device=device, dtype=dtype)
    patch_occ = torch.zeros(b, max_patches, 1, PATCH_SIZE, PATCH_SIZE, device=device, dtype=dtype)
    patch_skel = (
        torch.zeros(b, max_patches, 1, PATCH_SIZE, PATCH_SIZE, device=device, dtype=dtype)
        if include_skeleton
        else None
    )
    valid = torch.zeros(b, max_patches, device=device, dtype=torch.bool)
    box_xyxy = torch.zeros(b, max_patches, 4, device=device, dtype=dtype)
    line_id = torch.full((b, max_patches), -1, device=device, dtype=torch.int32)
    content_id = torch.full((b, max_patches), -1, device=device, dtype=torch.int32)
    content_conf = torch.zeros(b, max_patches, device=device, dtype=dtype)
    line_features = torch.zeros(b, max_lines, LINE_FEATURE_DIM, device=device, dtype=dtype)
    line_valid = torch.zeros(b, max_lines, device=device, dtype=torch.bool)

    hw_np_batch = seg.handwriting.detach().cpu().numpy()  # [B, 1, H, W]

    for bi in range(b):
        hw_img = hw_np_batch[bi, 0]  # [H, W]
        page_peak = float(np.percentile(hw_img, 99.5)) if hw_img.size > 0 else 0.0
        # Estimate paper brightness for clean square crop RGB padding.
        paper_pad_rgb = float(torch.quantile(rgb[bi].detach().reshape(-1), 0.90).item())

        extracted_boxes: list[Tuple[float, float, float, float]] = []
        extracted_line_ids: list[int] = []

        if manual_boxes is not None and bi < len(manual_boxes):
            # Use caller-supplied boxes directly and group them into lines by y-center.
            raw_boxes = list(manual_boxes[bi])[:max_patches]
            if raw_boxes:
                sorted_boxes = sorted(raw_boxes, key=lambda bx: (0.5 * (bx[1] + bx[3]), bx[0]))
                lines_grouped: list[list[Tuple[float, float, float, float]]] = []
                for bx in sorted_boxes:
                    yc = 0.5 * (bx[1] + bx[3])
                    bh = max(bx[3] - bx[1], 4.0)
                    placed = False
                    for grp in lines_grouped:
                        gyc = np.mean([0.5 * (g[1] + g[3]) for g in grp])
                        gbh = np.mean([max(g[3] - g[1], 4.0) for g in grp])
                        if abs(yc - gyc) <= 0.65 * max(bh, gbh):
                            grp.append(bx)
                            placed = True
                            break
                    if not placed:
                        lines_grouped.append([bx])
                lines_grouped = lines_grouped[:max_lines]
                for li, grp in enumerate(lines_grouped):
                    grp.sort(key=lambda bx: bx[0])
                    lx1 = max(0, int(math.floor(min(g[0] for g in grp))))
                    ly1 = max(0, int(math.floor(min(g[1] for g in grp))))
                    lx2 = min(w, int(math.ceil(max(g[2] for g in grp))))
                    ly2 = min(h, int(math.ceil(max(g[3] for g in grp))))
                    line_valid[bi, li] = True
                    lf = _compute_line_feature(
                        hw_img[ly1:ly2, lx1:lx2], (lx1, ly1, lx2, ly2), grp, h, w
                    )
                    line_features[bi, li] = torch.from_numpy(lf).to(device=device, dtype=dtype)
                    for bx in grp:
                        if len(extracted_boxes) < max_patches:
                            extracted_boxes.append(bx)
                            extracted_line_ids.append(li)
        elif page_peak >= 0.04:
            # Proposal localization uses adaptive soft energy projections (pixel values remain
            # completely unthresholded continuous probabilities in ReferenceBatch.handwriting).
            y_proj = hw_img.mean(axis=1)
            y_smooth = np.convolve(y_proj, np.ones(5, dtype=np.float32) / 5.0, mode="same")
            y_floor = float(np.percentile(y_smooth, 15))
            y_rel = np.maximum(y_smooth - y_floor, 0.0)
            y_thr = max(0.005, 0.14 * float(y_rel.max()))
            line_spans = _find_1d_spans(y_rel, threshold=y_thr, min_len=6, merge_gap=3)
            # Keep strongest lines up to max_lines in top-to-bottom order.
            if len(line_spans) > max_lines:
                scored = sorted(
                    line_spans,
                    key=lambda sp: float(hw_img[sp[0] : sp[1], :].sum()),
                    reverse=True,
                )[:max_lines]
                line_spans = sorted(scored, key=lambda sp: sp[0])

            for li, (ly1, ly2) in enumerate(line_spans):
                lh = ly2 - ly1
                line_strip = hw_img[ly1:ly2, :]
                line_peak = float(line_strip.max()) if line_strip.size > 0 else 0.0
                if line_peak < 0.03:
                    continue
                x_proj = line_strip.mean(axis=0)
                k_sm = max(3, min(7, (lh // 6) | 1))
                x_smooth = np.convolve(
                    x_proj, np.ones(k_sm, dtype=np.float32) / float(k_sm), mode="same"
                )
                x_floor = float(np.percentile(x_smooth, 15))
                x_rel = np.maximum(x_smooth - x_floor, 0.0)
                x_thr = max(0.004, 0.14 * float(x_rel.max()))
                char_spans = _find_1d_spans(
                    x_rel, threshold=x_thr, min_len=max(4, lh // 6), merge_gap=2
                )

                # Split wide cursive/connected spans proportionally to line height.
                line_boxes: list[Tuple[float, float, float, float]] = []
                max_char_w = max(int(round(1.65 * lh)), 12)
                step_w = max(int(round(1.05 * lh)), 10)
                for cx1, cx2 in char_spans:
                    cw = cx2 - cx1
                    if cw <= max_char_w:
                        sub_spans = [(cx1, cx2)]
                    else:
                        n_chunks = max(2, int(math.ceil(cw / float(step_w))))
                        edges = np.linspace(cx1, cx2, n_chunks + 1, dtype=np.int32)
                        sub_spans = [(int(edges[k]), int(edges[k + 1])) for k in range(n_chunks)]
                    for sx1, sx2 in sub_spans:
                        sub = line_strip[:, sx1:sx2]
                        if sub.size == 0 or float(sub.max()) < max(0.03, 0.20 * line_peak):
                            continue
                        # Tighten vertical bounds inside this patch softly.
                        sub_y = sub.max(axis=1)
                        active_y = np.where(sub_y > max(0.02, 0.15 * float(sub_y.max())))[0]
                        if active_y.size > 0:
                            py1 = float(ly1 + int(active_y[0]))
                            py2 = float(ly1 + int(active_y[-1]) + 1)
                        else:
                            py1, py2 = float(ly1), float(ly2)
                        line_boxes.append((float(sx1), py1, float(sx2), py2))

                if not line_boxes:
                    continue

                lx1 = max(0, int(math.floor(min(bx[0] for bx in line_boxes))))
                lx2 = min(w, int(math.ceil(max(bx[2] for bx in line_boxes))))
                line_valid[bi, li] = True
                lf = _compute_line_feature(
                    hw_img[ly1:ly2, lx1:lx2], (lx1, ly1, lx2, ly2), line_boxes, h, w
                )
                line_features[bi, li] = torch.from_numpy(lf).to(device=device, dtype=dtype)

                for bx in line_boxes:
                    if len(extracted_boxes) < max_patches:
                        extracted_boxes.append(bx)
                        extracted_line_ids.append(li)

        # Populate padded patch tensors for batch item bi.
        for pi, (bx, li) in enumerate(zip(extracted_boxes, extracted_line_ids)):
            valid[bi, pi] = True
            box_xyxy[bi, pi] = torch.tensor(bx, device=device, dtype=dtype)
            line_id[bi, pi] = li
            patch_rgb[bi, pi] = _extract_square_patch(rgb[bi], bx, pad_value=paper_pad_rgb)
            patch_hw[bi, pi] = _extract_square_patch(seg.handwriting[bi], bx, pad_value=0.0)
            patch_occ[bi, pi] = _extract_square_patch(seg.occlusion[bi], bx, pad_value=0.0)
            if patch_skel is not None and skel_full is not None:
                patch_skel[bi, pi] = _extract_square_patch(skel_full[bi], bx, pad_value=0.0)
            if content_ids is not None and bi < len(content_ids) and pi < len(content_ids[bi]):
                cid = int(content_ids[bi][pi])
                content_id[bi, pi] = cid
                if (
                    content_confs is not None
                    and bi < len(content_confs)
                    and pi < len(content_confs[bi])
                ):
                    content_conf[bi, pi] = float(content_confs[bi][pi])
                else:
                    content_conf[bi, pi] = 1.0 if cid >= 0 else 0.0

    return ReferenceBatch(
        rgb=patch_rgb,
        handwriting=patch_hw,
        occlusion=patch_occ,
        valid=valid,
        box_xyxy=box_xyxy,
        line_id=line_id,
        content_id=content_id,
        content_conf=content_conf,
        skeleton=patch_skel,
        line_features=line_features,
        line_valid=line_valid,
    )


class ReferencePreprocessor(nn.Module):
    """End-to-end casual photo preprocessor producing ``ReferenceBatch``."""

    def __init__(
        self,
        segmentation_mode: str = "hybrid",
        base_channels: int = 24,
        max_patches: int = MAX_PATCHES,
        max_lines: int = MAX_LINES,
        include_skeleton: bool = True,
        rectify: bool = True,
    ) -> None:
        super().__init__()
        self.segmenter = SoftSegmentationNet(
            base_channels=base_channels, mode=segmentation_mode
        )
        self.max_patches = min(int(max_patches), MAX_PATCHES)
        self.max_lines = min(int(max_lines), MAX_LINES)
        self.include_skeleton = include_skeleton
        self.rectify = rectify

    def segment(
        self,
        image: ImageLike,
        quad_xy: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, SegmentationMaps]:
        """Load, optionally rectify, and softly segment an input reference image."""
        param_device = next(self.parameters()).device
        rgb = load_image_tensor(image, device=param_device)
        if self.rectify:
            rgb, _ = rectify_document(rgb, quad_xy=quad_xy)
        seg = self.segmenter(rgb)
        return rgb, seg

    def forward(
        self,
        reference: Union[ReferenceBatch, ImageLike],
        *,
        quad_xy: Optional[torch.Tensor] = None,
        content_ids: Optional[Sequence[Sequence[int]]] = None,
        content_confs: Optional[Sequence[Sequence[float]]] = None,
        manual_boxes: Optional[Sequence[Sequence[Tuple[float, float, float, float]]]] = None,
    ) -> ReferenceBatch:
        """Convert raw image(s) into ``ReferenceBatch``, or pass through an existing batch."""
        if isinstance(reference, ReferenceBatch):
            return reference
        rgb, seg = self.segment(reference, quad_xy=quad_xy)
        return extract_reference_batch(
            rgb,
            seg,
            max_patches=self.max_patches,
            max_lines=self.max_lines,
            include_skeleton=self.include_skeleton,
            content_ids=content_ids,
            content_confs=content_confs,
            manual_boxes=manual_boxes,
        )


__all__ = [
    "PATCH_SIZE",
    "MAX_PATCHES",
    "MAX_LINES",
    "LINE_FEATURE_DIM",
    "SegmentationMaps",
    "SoftSegmentationNet",
    "ReferencePreprocessor",
    "load_image_tensor",
    "estimate_soft_background",
    "rectify_document",
    "compute_soft_skeleton",
    "classical_soft_segment",
    "extract_reference_batch",
]
