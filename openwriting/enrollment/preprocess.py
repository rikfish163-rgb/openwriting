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
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps

try:
    from scipy import ndimage as _scipy_ndimage
except Exception:  # pragma: no cover
    _scipy_ndimage = None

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
            img = ImageOps.exif_transpose(img)
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    elif isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source)
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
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


def _rotate_image(
    img: torch.Tensor,
    angle_deg: torch.Tensor,
    *,
    padding_mode: str = "border",
    fill_value: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rotate ``[B, C, H, W]`` around center by per-item ``angle_deg [B]`` (degrees).

    When ``fill_value`` (broadcastable to ``[B, C, 1, 1]``) is supplied, out-of-frame
    corners are smoothly filled with ``fill_value`` (e.g. estimated paper color) so
    dark desk/frame borders never smear across the rotated canvas.
    """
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
    if fill_value is not None:
        fv = fill_value.to(device=img.device, dtype=img.dtype)
        return F.grid_sample(
            img - fv, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ) + fv
    return F.grid_sample(img, grid, mode="bilinear", padding_mode=padding_mode, align_corners=False)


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
        scale = max(1, max(h, w) // 200)
        small = F.interpolate(
            darkness,
            size=(max(24, h // scale), max(24, w // scale)),
            mode="bilinear",
            align_corners=False,
        )
        _, _, hs, ws = small.shape
        # Mask out outer 6% border frame during skew search so dark desk/paper edges
        # can NEVER hijack horizontal-projection variance!
        my = max(2, int(round(0.06 * hs))) if hs >= 36 else 0
        mx = max(2, int(round(0.06 * ws))) if ws >= 36 else 0
        interior_mask = torch.zeros((1, 1, hs, ws), device=device, dtype=dtype)
        interior_mask[:, :, my : max(my + 1, hs - my), mx : max(mx + 1, ws - mx)] = 1.0

        coarse_angles = torch.linspace(-max_skew_deg, max_skew_deg, 25, device=device, dtype=dtype)
        best_angles = torch.zeros(b, device=device, dtype=dtype)
        # Local smooth paper background from interior-clamped border prevents both
        # dark desk-edge smearing AND bright-white step seams on shadowed corners.
        inset_y = min(max(2, int(round(0.03 * h))), max(1, h // 6)) if h >= 32 else 0
        inset_x = min(max(2, int(round(0.03 * w))), max(1, w // 6)) if w >= 32 else 0
        if inset_y > 0 and inset_x > 0:
            bg_clean = F.pad(
                bg[:, :, inset_y : h - inset_y, inset_x : w - inset_x],
                (inset_x, inset_x, inset_y, inset_y),
                mode="replicate",
            )
        else:
            bg_clean = bg

        for i in range(b):
            sample = small[i : i + 1] * interior_mask
            s_max = float(sample.max().item())
            if s_max < 0.03:
                continue
            # Emphasize crisp ink strokes over diffuse background shading.
            s_floor = float(torch.quantile(sample.reshape(-1), 0.70).item())
            sample_sharp = (sample - s_floor).clamp(min=0.0).pow(2)
            if float(sample_sharp.max().item()) < 1e-5:
                continue

            best_score = -1.0
            best_ang = 0.0
            for ang in coarse_angles:
                rot = _rotate_image(sample_sharp, ang.unsqueeze(0), padding_mode="zeros")
                proj = rot[:, :, my : max(my + 1, hs - my), mx : max(mx + 1, ws - mx)].mean(dim=-1)
                score = float(proj.var(unbiased=False).item())
                if score > best_score:
                    best_score = score
                    best_ang = float(ang.item())
            # Fine search around best coarse angle (0.25 deg resolution).
            fine_angles = torch.linspace(
                max(-max_skew_deg, best_ang - 1.0),
                min(max_skew_deg, best_ang + 1.0),
                9,
                device=device,
                dtype=dtype,
            )
            for ang in fine_angles:
                rot = _rotate_image(sample_sharp, ang.unsqueeze(0), padding_mode="zeros")
                proj = rot[:, :, my : max(my + 1, hs - my), mx : max(mx + 1, ws - mx)].mean(dim=-1)
                score = float(proj.var(unbiased=False).item())
                if score > best_score:
                    best_score = score
                    best_ang = float(ang.item())
            if abs(best_ang) >= min_rotate_deg:
                best_angles[i] = best_ang

    if bool((best_angles.abs() >= min_rotate_deg).any().item()):
        # Smoothly blend rotated image with local background at out-of-frame wedges.
        rot_img = _rotate_image(rgb, best_angles, padding_mode="border")
        rot_bg = _rotate_image(bg_clean, best_angles, padding_mode="border")
        ones = torch.ones((b, 1, h, w), device=device, dtype=dtype)
        in_frame = _rotate_image(ones, best_angles, padding_mode="zeros").clamp(0.0, 1.0)
        # Erode 2px inward from rotated frame edge so dark border strips never leak inside.
        in_frame_soft = -F.max_pool2d(F.pad(-in_frame, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
        rectified = rot_img * in_frame_soft + rot_bg * (1.0 - in_frame_soft)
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

    # --- Ruling / grid soft probability with crossing-stroke protection ---
    # Detect long thin straight horizontal and vertical structures spanning >= 1/3 page
    # while supporting realistic 3-8 px notebook ruling lines AND protecting crossing strokes.
    k_h = max(45, (w // 3) | 1)
    k_v = max(45, (h // 3) | 1)
    if k_h > w:
        k_h = max(3, w if w % 2 == 1 else w - 1)
    if k_v > h:
        k_v = max(3, h if h % 2 == 1 else h - 1)

    t_win_v = min(21, max(13, (h // 18) | 1))
    if t_win_v > h:
        t_win_v = max(3, h if h % 2 == 1 else h - 1)
    t_pad_v = t_win_v // 2

    t_win_h = min(21, max(13, (w // 18) | 1))
    if t_win_h > w:
        t_win_h = max(3, w if w % 2 == 1 else w - 1)
    t_pad_h = t_win_h // 2

    pad_h = k_h // 2
    h_run = F.avg_pool2d(
        F.pad(ink_prob, (pad_h, pad_h, 0, 0), mode="reflect"),
        kernel_size=(1, k_h),
        stride=1,
    )
    v_thick = F.avg_pool2d(
        F.pad(ink_prob, (0, 0, t_pad_v, t_pad_v), mode="reflect"),
        kernel_size=(t_win_v, 1),
        stride=1,
    )
    # A ruling line has high long-range horizontal support AND thin perpendicular profile.
    h_ruling = torch.sigmoid(16.0 * (h_run - 0.42)) * torch.sigmoid(14.0 * (0.52 - v_thick))

    # Protect strokes crossing a horizontal ruling line: if ink is present BOTH above and below
    # the line band (shift +/- cross_off px), preserve the crossing stroke.
    cross_off_v = max(4, min(8, t_pad_v))
    if h > 2 * cross_off_v + 1:
        pad_c = F.pad(ink_prob, (0, 0, cross_off_v, cross_off_v), mode="replicate")
        above_v = pad_c[:, :, :h, :]
        below_v = pad_c[:, :, 2 * cross_off_v : 2 * cross_off_v + h, :]
        h_crossing = torch.minimum(above_v, below_v).clamp(0.0, 1.0)
    else:
        h_crossing = torch.zeros_like(ink_prob)
    bare_h_ruling = (h_ruling * (1.0 - 0.85 * h_crossing)).clamp(0.0, 1.0)

    pad_v = k_v // 2
    v_run = F.avg_pool2d(
        F.pad(ink_prob, (0, 0, pad_v, pad_v), mode="reflect"),
        kernel_size=(k_v, 1),
        stride=1,
    )
    h_thick = F.avg_pool2d(
        F.pad(ink_prob, (t_pad_h, t_pad_h, 0, 0), mode="reflect"),
        kernel_size=(1, t_win_h),
        stride=1,
    )
    v_ruling = torch.sigmoid(16.0 * (v_run - 0.42)) * torch.sigmoid(14.0 * (0.52 - h_thick))

    cross_off_h = max(4, min(8, t_pad_h))
    if w > 2 * cross_off_h + 1:
        pad_ch = F.pad(ink_prob, (cross_off_h, cross_off_h, 0, 0), mode="replicate")
        left_h = pad_ch[:, :, :, :w]
        right_h = pad_ch[:, :, :, 2 * cross_off_h : 2 * cross_off_h + w]
        v_crossing = torch.minimum(left_h, right_h).clamp(0.0, 1.0)
    else:
        v_crossing = torch.zeros_like(ink_prob)
    bare_v_ruling = (v_ruling * (1.0 - 0.85 * v_crossing)).clamp(0.0, 1.0)

    ruling_grid = (torch.maximum(h_ruling, v_ruling) * ink_prob).clamp(0.0, 1.0)
    bare_ruling_gate = torch.maximum(bare_h_ruling, bare_v_ruling).clamp(0.0, 1.0)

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

    non_ruling_ink = (ink_prob * (1.0 - 0.995 * bare_ruling_gate) * (1.0 - 0.70 * solid_blob)).clamp(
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


def _label_connected_components(mask: np.ndarray) -> Tuple[np.ndarray, int]:
    """8-connected component labeling using scipy if present, else pure-NumPy BFS."""
    if _scipy_ndimage is not None:
        struct = np.ones((3, 3), dtype=np.int32)
        labels, n_comp = _scipy_ndimage.label(mask, structure=struct)
        return labels, int(n_comp)

    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if labels[y0, x0] != 0:
            continue
        cur += 1
        stack = [(y0, x0)]
        labels[y0, x0] = cur
        while stack:
            cy, cx = stack.pop()
            for ny in range(max(0, cy - 1), min(h, cy + 2)):
                for nx in range(max(0, cx - 1), min(w, cx + 2)):
                    if mask[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = cur
                        stack.append((ny, nx))
    return labels, cur


def _extract_chinese_aware_lines_and_boxes(
    hw_img: np.ndarray,
    occ_img: np.ndarray,
    *,
    max_lines: int = MAX_LINES,
    max_patches: int = MAX_PATCHES,
) -> list[Tuple[Tuple[int, int, int, int], list[Tuple[float, float, float, float]]]]:
    """Locate text lines and whole-character boxes with Chinese radical merging.

    Preserves unthresholded soft probabilities downstream (thresholding is strictly
    used for bounding-box proposal localization). Rejects desk/paper-edge artifacts
    and merges vertically-stacked (香/紫/三/落/照) and left-right split radicals
    (炉/烟/瀑/挂/前/川/流/疑/银/河) while keeping standalone punctuation intact.
    """
    h, w = hw_img.shape
    if h < 8 or w < 8:
        return []

    # Gently downweight strong cast-shadow/desk occlusion while preserving faint pencil.
    prop = hw_img * (1.0 - 0.50 * np.clip(occ_img - 0.35, 0.0, 1.0))

    # Measure ink dynamic range from interior (excluding 5% frame border on real photos).
    my = max(0, int(round(0.05 * h))) if h >= 80 else 0
    mx = max(0, int(round(0.05 * w))) if w >= 80 else 0
    interior = prop[my : h - my, mx : w - mx] if (h - 2 * my > 8 and w - 2 * mx > 8) else prop
    if interior.size == 0:
        return []

    p_peak = max(float(np.percentile(interior, 99.8)), float(interior.max()) * 0.85)
    p_floor = float(np.percentile(interior, 50))
    p_span = max(p_peak - p_floor, 0.0)
    if p_peak < 0.12 or p_span < 0.06:
        return []

    thr = p_floor + max(0.06, 0.22 * p_span)
    mask = prop > thr
    labels, n_comp = _label_connected_components(mask)
    if n_comp == 0:
        return []

    # Extract per-component bounding boxes & ink statistics cleanly.
    if _scipy_ndimage is not None:
        slices = _scipy_ndimage.find_objects(labels)
    else:
        slices = [None] * n_comp
        for cid in range(1, n_comp + 1):
            ys_c, xs_c = np.nonzero(labels == cid)
            if ys_c.size > 0:
                slices[cid - 1] = (
                    slice(int(ys_c.min()), int(ys_c.max()) + 1),
                    slice(int(xs_c.min()), int(xs_c.max()) + 1),
                )

    raw_comps: list[dict[str, float]] = []
    min_area = max(3, int(round(0.000008 * h * w)))
    border_tol = max(2, int(round(0.008 * min(h, w))))

    for cid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sy, sx = sl
        y1, y2 = int(sy.start), int(sy.stop)
        x1, x2 = int(sx.start), int(sx.stop)
        sub_mask = labels[y1:y2, x1:x2] == cid
        area = int(sub_mask.sum())
        if area < min_area:
            continue
        bw = float(x2 - x1)
        bh = float(y2 - y1)
        sub_hw = hw_img[y1:y2, x1:x2]
        peak_hw = float(sub_hw[sub_mask].max())
        mass = float(sub_hw[sub_mask].sum())

        if peak_hw < max(0.10, 0.28 * p_peak):
            continue
        # Reject ultra-thin surviving ruling-line remnants before valley-splitting.
        if (bw / max(bh, 1.0) > 12.0 and bh <= 9.0) or (bh / max(bw, 1.0) > 12.0 and bw <= 9.0):
            continue

        # Reject desk/paper-edge artifacts touching outer frame border.
        touches_border = (
            x1 <= border_tol or y1 <= border_tol or x2 >= (w - border_tol) or y2 >= (h - border_tol)
        )
        if touches_border:
            aspect_ext = max(bw / max(bh, 1.0), bh / max(bw, 1.0))
            if (
                bw >= 0.20 * w
                or bh >= 0.20 * h
                or aspect_ext >= 4.0
                or peak_hw < 0.60 * p_peak
            ):
                continue

        # Reject gigantic non-character background blobs.
        if bw > 0.55 * w and bh > 0.35 * h:
            continue

        raw_comps.append(
            {
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "area": float(area),
                "mass": mass,
                "peak": peak_hw,
            }
        )

    if not raw_comps:
        return []

    # Robust estimate of characteristic character height H_char (resistant to tiny dots/strokes).
    all_dims = np.array([max(c["x2"] - c["x1"], c["y2"] - c["y1"]) for c in raw_comps], dtype=np.float32)
    all_hs = np.array([c["y2"] - c["y1"] for c in raw_comps], dtype=np.float32)
    tall_hs = all_hs[all_dims >= max(6.0, float(np.percentile(all_dims, 40)))]
    h_char = float(np.percentile(tall_hs if tall_hs.size > 0 else all_hs, 75))
    h_char = max(h_char, 10.0)

    def _merge_two(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
        return {
            "x1": min(a["x1"], b["x1"]),
            "y1": min(a["y1"], b["y1"]),
            "x2": max(a["x2"], b["x2"]),
            "y2": max(a["y2"], b["y2"]),
            "area": a["area"] + b["area"],
            "mass": a["mass"] + b["mass"],
            "peak": max(a["peak"], b["peak"]),
        }

    # --- Stage A: Merge vertically-stacked & horizontally-overlapping sub-strokes ---
    # Automatically reassembles top-bottom & enclosure Hanzi (香/紫/看/前/直/三/落/天/是/照/遥).
    comps = list(raw_comps)
    changed = True
    while changed and len(comps) > 1:
        changed = False
        n_c = len(comps)
        used = [False] * n_c
        next_comps: list[dict[str, float]] = []
        # Sort by top-left so deterministic.
        comps.sort(key=lambda c: (c["y1"], c["x1"]))
        for i in range(n_c):
            if used[i]:
                continue
            cur = comps[i]
            used[i] = True
            for j in range(i + 1, n_c):
                if used[j]:
                    continue
                oth = comps[j]
                x_ov = min(cur["x2"], oth["x2"]) - max(cur["x1"], oth["x1"])
                x_gap = max(0.0, max(cur["x1"], oth["x1"]) - min(cur["x2"], oth["x2"]))
                y_gap = max(0.0, max(cur["y1"], oth["y1"]) - min(cur["y2"], oth["y2"]))
                w_m = max(cur["x2"], oth["x2"]) - min(cur["x1"], oth["x1"])
                h_m = max(cur["y2"], oth["y2"]) - min(cur["y1"], oth["y1"])
                min_w = min(cur["x2"] - cur["x1"], oth["x2"] - oth["x1"])
                # Stage A is strictly for vertically-stacked / enclosing parts of one character:
                # require genuine horizontal overlap so side-by-side left-right radicals (like
                # 是|钅|艮|氵|可) stay separate for Stage C's aspect-aware radical pairing!
                if (
                    x_ov >= max(1.0, 0.20 * max(min_w, 1.0))
                    and y_gap <= 0.42 * h_char
                    and h_m <= 1.38 * h_char
                    and w_m <= 1.38 * h_char
                ):
                    cur = _merge_two(cur, oth)
                    used[j] = True
                    changed = True
            next_comps.append(cur)
        comps = next_comps

    # Update H_char after Stage A vertical assembly.
    hs_a = np.array([c["y2"] - c["y1"] for c in comps], dtype=np.float32)
    major_hs = hs_a[hs_a >= 0.50 * h_char]
    if major_hs.size > 0:
        h_char = max(10.0, float(np.median(major_hs)))

    # --- Stage B: Group components into text lines (tracks gentle baseline slope) ---
    comps.sort(key=lambda c: c["x1"])
    line_groups: list[list[dict[str, float]]] = []
    for c in comps:
        yc = 0.5 * (c["y1"] + c["y2"])
        best_li = -1
        best_dist = float("inf")
        for li, grp in enumerate(line_groups):
            # Compare against local right-most components in the line so mild slope tracks cleanly.
            tail = grp[-4:]
            ref_yc = float(np.mean([0.5 * (g["y1"] + g["y2"]) for g in tail]))
            ref_h = max(h_char, float(np.mean([g["y2"] - g["y1"] for g in tail])))
            dist = abs(yc - ref_yc)
            if dist <= 0.65 * ref_h and dist < best_dist:
                best_dist = dist
                best_li = li
        if best_li >= 0:
            line_groups[best_li].append(c)
        else:
            line_groups.append([c])

    # Sort lines top-to-bottom and merge any split lines that share the same vertical band.
    line_groups.sort(key=lambda grp: float(np.mean([0.5 * (g["y1"] + g["y2"]) for g in grp])))
    merged_lines: list[list[dict[str, float]]] = []
    for grp in line_groups:
        grp_yc = float(np.mean([0.5 * (g["y1"] + g["y2"]) for g in grp]))
        if merged_lines:
            prev_yc = float(np.mean([0.5 * (g["y1"] + g["y2"]) for g in merged_lines[-1]]))
            if abs(grp_yc - prev_yc) <= 0.62 * h_char:
                merged_lines[-1].extend(grp)
                continue
        merged_lines.append(grp)

    # Drop tiny noise-only or thin edge-seam phantom lines (e.g. rotated desk border strips).
    if len(merged_lines) > 1:
        line_masses = [sum(g["mass"] for g in grp) for grp in merged_lines]
        line_peaks = [max(g["peak"] for g in grp) for grp in merged_lines]
        max_lm = max(line_masses)
        max_lp = max(line_peaks)
        kept_lines: list[list[dict[str, float]]] = []
        edge_band = max(8.0, 0.045 * float(h))
        for grp, lm, lp in zip(merged_lines, line_masses, line_peaks):
            if len(grp) < 2 and lm < 0.04 * max_lm:
                continue
            gy1 = min(g["y1"] for g in grp)
            gy2 = max(g["y2"] for g in grp)
            gh_med = float(np.median([g["y2"] - g["y1"] for g in grp]))
            near_tb_edge = (gy1 <= edge_band) or (gy2 >= float(h) - edge_band)
            if near_tb_edge and (gh_med < 0.55 * h_char or lp < 0.65 * max_lp):
                continue
            kept_lines.append(grp)
        if kept_lines:
            merged_lines = kept_lines

    if len(merged_lines) > max_lines:
        scored = sorted(
            merged_lines,
            key=lambda grp: sum(g["mass"] for g in grp),
            reverse=True,
        )[:max_lines]
        merged_lines = sorted(
            scored,
            key=lambda grp: float(np.mean([0.5 * (g["y1"] + g["y2"]) for g in grp])),
        )

    # --- Stage C: Intra-line greedy smallest-gap Chinese left-right radical merging ---
    results: list[Tuple[Tuple[int, int, int, int], list[Tuple[float, float, float, float]]]] = []
    for grp in merged_lines:
        grp.sort(key=lambda c: (c["x1"], c["y1"]))
        ghs = np.array([c["y2"] - c["y1"] for c in grp], dtype=np.float32)
        h_line = max(10.0, float(np.percentile(ghs, 75)))
        line_yc = float(np.median([0.5 * (c["y1"] + c["y2"]) for c in grp]))

        # First absorb any tiny inner stroke/dot contained inside another character box (e.g. 遥/照).
        absorbed = [False] * len(grp)
        items: list[dict[str, float]] = []
        for i in range(len(grp)):
            if absorbed[i]:
                continue
            cur = dict(grp[i])
            for j in range(len(grp)):
                if i == j or absorbed[j]:
                    continue
                oth = grp[j]
                ow = max(oth["x2"] - oth["x1"], 1.0)
                oh = max(oth["y2"] - oth["y1"], 1.0)
                cw = max(cur["x2"] - cur["x1"], 1.0)
                ch = max(cur["y2"] - cur["y1"], 1.0)
                if ow * oh >= cw * ch:
                    continue
                x_ov = max(0.0, min(cur["x2"], oth["x2"]) - max(cur["x1"], oth["x1"]))
                y_ov = max(0.0, min(cur["y2"], oth["y2"]) - max(cur["y1"], oth["y1"]))
                if (x_ov >= 0.65 * ow and y_ov >= 0.65 * oh) and (
                    max(cur["x2"], oth["x2"]) - min(cur["x1"], oth["x1"]) <= 1.35 * h_line
                ):
                    cur = _merge_two(cur, oth)
                    absorbed[j] = True
            items.append(cur)
        items.sort(key=lambda c: (c["x1"], c["y1"]))

        def _is_standalone_punct(idx: int, cur_items: list[dict[str, float]]) -> bool:
            c = cur_items[idx]
            cw = c["x2"] - c["x1"]
            ch = c["y2"] - c["y1"]
            yc = 0.5 * (c["y1"] + c["y2"])
            if not (ch <= 0.44 * h_line and cw <= 0.44 * h_line and yc >= line_yc + 0.04 * h_line):
                return False
            # Ensure it is not tightly tucked inside a character (like bottom dots of 照/点).
            g_l = (c["x1"] - cur_items[idx - 1]["x2"]) if idx > 0 else h_line
            g_r = (cur_items[idx + 1]["x1"] - c["x2"]) if idx + 1 < len(cur_items) else h_line
            return g_l > 0.12 * h_line and g_r > 0.12 * h_line

        while len(items) > 1:
            pos_gaps = [
                items[k + 1]["x1"] - items[k]["x2"]
                for k in range(len(items) - 1)
                if (items[k + 1]["x1"] - items[k]["x2"]) > 0.0
            ]
            med_gap = float(np.median(pos_gaps)) if len(pos_gaps) >= 4 else (0.35 * h_line)

            best_idx = -1
            best_score = float("inf")
            for k in range(len(items) - 1):
                a, b = items[k], items[k + 1]
                gap = b["x1"] - a["x2"]
                x_ov = -gap
                w_a = a["x2"] - a["x1"]
                w_b = b["x2"] - b["x1"]
                w_m = max(a["x2"], b["x2"]) - min(a["x1"], b["x1"])
                h_m = max(a["y2"], b["y2"]) - min(a["y1"], b["y1"])

                if h_m > 1.48 * h_line:
                    continue
                if _is_standalone_punct(k, items) or _is_standalone_punct(k + 1, items):
                    continue

                # Prevent an already full-width Hanzi (e.g. 是) from stealing a narrow radical
                # (e.g. 钅 of 银) just because a sweeping tail brushes within 1px!
                steals_neighbor_radical = False
                if w_a >= 0.78 * h_line and w_b <= 0.55 * h_line and w_m > 1.15 * h_line:
                    if k + 2 < len(items):
                        c_next = items[k + 2]
                        w_bc = max(b["x2"], c_next["x2"]) - min(b["x1"], c_next["x1"])
                        gap_bc = c_next["x1"] - b["x2"]
                        if w_bc <= 1.18 * h_line and gap_bc <= 0.28 * h_line:
                            steals_neighbor_radical = True
                if w_b >= 0.78 * h_line and w_a <= 0.55 * h_line and w_m > 1.15 * h_line:
                    if k - 1 >= 0:
                        c_prev = items[k - 1]
                        w_pa = max(c_prev["x2"], a["x2"]) - min(c_prev["x1"], a["x1"])
                        gap_pa = a["x1"] - c_prev["x2"]
                        if w_pa <= 1.18 * h_line and gap_pa <= 0.28 * h_line:
                            steals_neighbor_radical = True
                if steals_neighbor_radical and x_ov < 0.35 * min(w_a, w_b):
                    continue

                can_merge = False
                if gap <= 0.02 * h_line and (
                    w_m <= 1.18 * h_line
                    or (w_m <= 1.32 * h_line and x_ov >= 0.22 * min(w_a, w_b))
                ):
                    # Horizontally overlapping / touching parts of one character.
                    can_merge = True
                elif (
                    min(w_a, w_b) <= 0.62 * h_line
                    and gap <= 0.28 * h_line
                    and w_m <= 1.18 * h_line
                    and (gap <= 0.12 * h_line or gap <= 0.78 * med_gap)
                ):
                    # Narrow left/right Chinese radical (氵, 火, 扌, 钅, 刂, 川 strokes).
                    can_merge = True
                elif (
                    gap <= 0.16 * h_line
                    and w_m <= 1.08 * h_line
                    and (gap <= 0.10 * h_line or gap <= 0.65 * med_gap)
                ):
                    # Two balanced halves of a left-right Hanzi (疑, 照, 明).
                    can_merge = True

                if can_merge:
                    # Prefer smaller gap + smaller resulting box width (so narrow radical pairs
                    # like 氵+可 beat attaching 氵 onto wider 艮 on ties), and penalize
                    # attaching a radical onto an already full-width glyph (是 + 钅).
                    width_pen = 0.12 * w_m + 0.35 * max(0.0, w_m - 1.02 * h_line)
                    full_glyph_pen = (0.25 * h_line) if (max(w_a, w_b) >= 0.80 * h_line and w_m > 1.08 * h_line) else 0.0
                    score = gap + width_pen + full_glyph_pen
                    if score < best_score:
                        best_score = score
                        best_idx = k

            if best_idx < 0:
                break
            merged = _merge_two(items[best_idx], items[best_idx + 1])
            items[best_idx : best_idx + 2] = [merged]
            items.sort(key=lambda c: (c["x1"], c["y1"]))

        # Final post-merge containment absorption (absorbs inner stroke dots like in 遥/照
        # after surrounding radicals finish merging into the enclosing character box).
        post_absorbed = [False] * len(items)
        cleaned_items: list[dict[str, float]] = []
        for i in range(len(items)):
            if post_absorbed[i]:
                continue
            cur = dict(items[i])
            for j in range(len(items)):
                if i == j or post_absorbed[j]:
                    continue
                oth = items[j]
                ow = max(oth["x2"] - oth["x1"], 1.0)
                oh = max(oth["y2"] - oth["y1"], 1.0)
                cw = max(cur["x2"] - cur["x1"], 1.0)
                ch = max(cur["y2"] - cur["y1"], 1.0)
                if ow * oh >= cw * ch:
                    continue
                x_ov = max(0.0, min(cur["x2"], oth["x2"]) - max(cur["x1"], oth["x1"]))
                y_ov = max(0.0, min(cur["y2"], oth["y2"]) - max(cur["y1"], oth["y1"]))
                if x_ov >= 0.65 * ow and y_ov >= 0.65 * oh:
                    cur = _merge_two(cur, oth)
                    post_absorbed[j] = True
            cleaned_items.append(cur)
        items = sorted(cleaned_items, key=lambda c: (c["x1"], c["y1"]))

        # --- Stage D: Valley-split any genuinely touching cursive multi-char blobs ---
        ly1 = max(0, int(math.floor(min(c["y1"] for c in items))))
        ly2 = min(h, int(math.ceil(max(c["y2"] for c in items))))
        lh_box = max(ly2 - ly1, 1)
        line_strip = hw_img[ly1:ly2, :]
        x_prof = line_strip.mean(axis=0)
        k_sm = max(3, min(7, (lh_box // 6) | 1))
        x_smooth = np.convolve(x_prof, np.ones(k_sm, dtype=np.float32) / float(k_sm), mode="same")

        max_char_w = max(1.65 * h_line, 14.0)
        step_w = max(1.05 * h_line, 10.0)
        line_boxes: list[Tuple[float, float, float, float]] = []

        for c in items:
            cx1, cy1, cx2, cy2 = c["x1"], c["y1"], c["x2"], c["y2"]
            cw = cx2 - cx1
            if cw <= max_char_w:
                line_boxes.append((cx1, cy1, cx2, cy2))
                continue
            n_chunks = max(2, int(round(cw / step_w)))
            cuts = [int(round(cx1))]
            for ci in range(1, n_chunks):
                target_x = cx1 + cw * (float(ci) / float(n_chunks))
                lo = max(cuts[-1] + 4, int(round(target_x - 0.25 * h_line)))
                hi = min(int(round(cx2)) - 4, int(round(target_x + 0.25 * h_line)))
                if hi > lo:
                    best_x = lo + int(np.argmin(x_smooth[lo:hi]))
                else:
                    best_x = int(round(target_x))
                cuts.append(best_x)
            cuts.append(int(round(cx2)))
            for ci in range(len(cuts) - 1):
                sx1, sx2 = cuts[ci], cuts[ci + 1]
                if sx2 - sx1 < 3:
                    continue
                sub = line_strip[:, sx1:sx2]
                if sub.size == 0 or float(sub.max()) < max(0.03, 0.20 * p_peak):
                    continue
                sub_y = sub.max(axis=1)
                active_y = np.where(sub_y > max(0.02, 0.15 * float(sub_y.max())))[0]
                if active_y.size > 0:
                    py1 = float(ly1 + int(active_y[0]))
                    py2 = float(ly1 + int(active_y[-1]) + 1)
                else:
                    py1, py2 = float(cy1), float(cy2)
                line_boxes.append((float(sx1), py1, float(sx2), py2))

        if not line_boxes:
            continue
        lx1 = max(0, int(math.floor(min(bx[0] for bx in line_boxes))))
        lx2 = min(w, int(math.ceil(max(bx[2] for bx in line_boxes))))
        results.append(((lx1, ly1, lx2, ly2), line_boxes))

    return results


BIOMETRIC_SLOT_OFFSET = 24
BIOMETRIC_FIELD_NAMES: Tuple[str, ...] = (
    "slant_deg",
    "aspect_ratio",
    "spacing_ratio",
    "baseline_slope_deg",
    "baseline_jitter",
    "stroke_width_ratio",
    "neatness_index",
    "size_cv",
)


@dataclass
class WriterBiometrics:
    """Explicit calibrated geometric writer measurements extracted strictly without RGB.

    All tensor fields have shape ``[B]`` (or ``[B, 8]`` for ``vector``) and are
    strictly material-invariant (ignore ``ReferenceBatch.rgb``) and padding-invariant.
    """

    slant_deg: torch.Tensor          # [B] signed slant angle in degrees (+ = right-leaning)
    aspect_ratio: torch.Tensor       # [B] median char width / height
    spacing_ratio: torch.Tensor      # [B] median inter-char gap / median char width
    baseline_slope_deg: torch.Tensor # [B] mean line baseline tilt in deg (+ = downward right)
    baseline_jitter: torch.Tensor    # [B] RMS baseline residual / median char height
    stroke_width_ratio: torch.Tensor # [B] mean stroke width / char height
    neatness_index: torch.Tensor     # [B] regularity score in [0, 1] (1 = very neat)
    size_cv: torch.Tensor            # [B] char height coefficient of variation
    has_evidence: torch.Tensor       # [B] bool, True iff >= 1 valid patch
    evidence_gate: torch.Tensor      # [B] smooth confidence gate in [0, 1], exact 0 at 0 patches
    vector: torch.Tensor             # [B, 8] standardized biometric anchor vector

    def to_metadata_dict(self, batch_index: int = 0) -> Dict[str, float]:
        """Return JSON-serializable physical biometric measurements for ``batch_index``."""
        i = int(batch_index)
        return {
            "slant_deg": round(float(self.slant_deg[i].detach().item()), 3),
            "aspect_ratio": round(float(self.aspect_ratio[i].detach().item()), 4),
            "spacing_ratio": round(float(self.spacing_ratio[i].detach().item()), 4),
            "baseline_slope_deg": round(float(self.baseline_slope_deg[i].detach().item()), 3),
            "baseline_jitter": round(float(self.baseline_jitter[i].detach().item()), 4),
            "stroke_width_ratio": round(float(self.stroke_width_ratio[i].detach().item()), 4),
            "neatness_index": round(float(self.neatness_index[i].detach().item()), 4),
            "size_cv": round(float(self.size_cv[i].detach().item()), 4),
            "evidence_gate": round(float(self.evidence_gate[i].detach().item()), 4),
        }


def extract_writer_biometrics(reference: ReferenceBatch) -> WriterBiometrics:
    """Extract calibrated geometric biometric style descriptors strictly without ``reference.rgb``.

    Guarantees:
    - Material invariance: ``reference.rgb`` is NEVER read (bitwise ``diff == 0.0``).
    - Padding invariance: ``valid == False`` slots contribute strictly zero.
    - Zero-evidence safety: returns neutral defaults with ``evidence_gate == 0.0``.
    """
    ref_t = reference.to_torch() if not reference.is_torch else reference
    hw_raw = ref_t.handwriting
    valid_raw = ref_t.valid
    box_raw = ref_t.box_xyxy
    lid_raw = ref_t.line_id
    assert (
        isinstance(hw_raw, torch.Tensor)
        and isinstance(valid_raw, torch.Tensor)
        and isinstance(box_raw, torch.Tensor)
        and isinstance(lid_raw, torch.Tensor)
    )

    device = hw_raw.device
    work_dtype = torch.float64 if hw_raw.dtype == torch.float64 else torch.float32

    with torch.amp.autocast(device_type=device.type, enabled=False):
        hw = hw_raw.to(device=device, dtype=work_dtype)
        valid = valid_raw.to(device=device, dtype=torch.bool)
        boxes = box_raw.to(device=device, dtype=work_dtype)
        line_id = lid_raw.to(device=device, dtype=torch.long)

        b, n, _, ph, pw = hw.shape
        v_img = valid[:, :, None, None, None]
        safe_hw = torch.where(v_img, hw, torch.zeros_like(hw)).clamp(0.0, 1.0)
        safe_boxes = torch.where(valid.unsqueeze(-1), boxes, torch.zeros_like(boxes))

        # Per-patch Sobel gradients for slant angle & integral-geometry stroke width.
        if n > 0:
            flat_hw = safe_hw.reshape(b * n, 1, ph, pw)
            sx_k = torch.tensor(
                [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                device=device,
                dtype=work_dtype,
            ).reshape(1, 1, 3, 3) / 8.0
            sy_k = sx_k.transpose(-1, -2)
            pad_hw = F.pad(flat_hw, (1, 1, 1, 1), mode="reflect")
            gx = F.conv2d(pad_hw, sx_k).reshape(b, n, ph, pw)
            gy = F.conv2d(pad_hw, sy_k).reshape(b, n, ph, pw)
            gmag = torch.sqrt(gx * gx + gy * gy + 1e-10)
            abs_gx = gx.abs()
            # Focus on near-vertical stroke edges so horizontal strokes do not dilute slant.
            vert_mask = (abs_gx > 0.50 * gy.abs()).to(work_dtype) * safe_hw.squeeze(2) * abs_gx
            # For right-leaning '/' strokes (+Y down), sign(gx) * gy > 0 on BOTH stroke edges.
            slant_num_p = (vert_mask * torch.sign(gx) * gy).sum(dim=(-2, -1))  # [B, N]
            slant_den_p = (vert_mask * abs_gx).sum(dim=(-2, -1))              # [B, N]
            # Integral geometry: area = L * W, edge gradient integral = 2 * L -> W_px = 2 * area / grad_sum.
            area_p = safe_hw.squeeze(2).sum(dim=(-2, -1))                     # [B, N]
            edge_p = gmag.sum(dim=(-2, -1))                                   # [B, N]
            w_stroke_patch_px = (2.0 * area_p / edge_p.clamp(min=1e-4)).clamp(0.8, 28.0)
        else:
            slant_num_p = torch.zeros(b, 0, device=device, dtype=work_dtype)
            slant_den_p = torch.zeros(b, 0, device=device, dtype=work_dtype)
            area_p = torch.zeros(b, 0, device=device, dtype=work_dtype)
            w_stroke_patch_px = torch.zeros(b, 0, device=device, dtype=work_dtype)

        slant_out = torch.zeros(b, device=device, dtype=work_dtype)
        aspect_out = torch.ones(b, device=device, dtype=work_dtype)
        spacing_out = torch.full((b,), 0.30, device=device, dtype=work_dtype)
        slope_out = torch.zeros(b, device=device, dtype=work_dtype)
        jitter_out = torch.zeros(b, device=device, dtype=work_dtype)
        swr_out = torch.full((b,), 0.06, device=device, dtype=work_dtype)
        neat_out = torch.full((b,), 0.50, device=device, dtype=work_dtype)
        cv_out = torch.zeros(b, device=device, dtype=work_dtype)
        has_ev = torch.zeros(b, device=device, dtype=torch.bool)
        ev_gate = torch.zeros(b, device=device, dtype=work_dtype)

        for bi in range(b):
            v_idx = torch.nonzero(valid[bi], as_tuple=False).squeeze(-1)
            k_valid = int(v_idx.numel())
            if k_valid == 0:
                continue
            has_ev[bi] = True
            ev_gate[bi] = 1.0 - math.exp(-0.25 * float(k_valid))

            bx = safe_boxes[bi, v_idx]  # [K, 4]
            bw = (bx[:, 2] - bx[:, 0]).clamp(min=1.0)
            bh = (bx[:, 3] - bx[:, 1]).clamp(min=1.0)
            xc = 0.5 * (bx[:, 0] + bx[:, 2])
            yc = 0.5 * (bx[:, 1] + bx[:, 3])
            lids = line_id[bi, v_idx]

            # Exclude tiny punctuation marks (h < 0.45 * 75th-percentile height) from char shape stats.
            h_q75 = torch.quantile(bh, 0.75).clamp(min=1.0)
            is_body = bh >= 0.45 * h_q75
            if int(is_body.sum().item()) < 2:
                is_body = torch.ones_like(is_body, dtype=torch.bool)

            bw_b = bw[is_body]
            bh_b = bh[is_body]
            med_w = bw_b.median().clamp(min=1.0)
            med_h = bh_b.median().clamp(min=1.0)

            # 1. Slant angle (deg) aggregated across body patches.
            s_num = slant_num_p[bi, v_idx][is_body].sum()
            s_den = slant_den_p[bi, v_idx][is_body].sum()
            if float(s_den.item()) > 1e-5:
                slant_rad = torch.atan2(s_num, s_den)
                slant_out[bi] = (slant_rad * (180.0 / math.pi)).clamp(-25.0, 25.0)

            # 2. Aspect ratio (width / height).
            aspect_out[bi] = (bw_b / bh_b).median().clamp(0.35, 2.20)

            # 3. Stroke-width-to-height ratio in patch coordinates.
            # _extract_square_patch scales max(bw, bh) * 1.18 -> PATCH_SIZE (96 px).
            max_side = torch.maximum(bw_b, bh_b)
            char_h_patch = (float(PATCH_SIZE) / 1.18) * (bh_b / max_side)
            sw_p = w_stroke_patch_px[bi, v_idx][is_body]
            a_p = area_p[bi, v_idx][is_body]
            valid_sw = a_p > 5.0
            if bool(valid_sw.any().item()):
                swr_out[bi] = (sw_p[valid_sw] / char_h_patch[valid_sw].clamp(min=4.0)).median().clamp(0.015, 0.25)

            # 4. Character size regularity (height CV).
            cv_h = (bh_b.std(unbiased=False) / bh_b.mean().clamp(min=1.0)).clamp(0.0, 1.0)
            cv_out[bi] = cv_h

            # 5. Per-line spacing ratio, baseline slope (deg), and baseline jitter.
            uniq_lids = torch.unique(lids[lids >= 0])
            gaps_list: list[torch.Tensor] = []
            slopes_deg: list[torch.Tensor] = []
            slope_ws: list[float] = []
            jitters: list[torch.Tensor] = []

            for ul in uniq_lids.tolist():
                in_line = (lids == ul) & is_body
                if int(in_line.sum().item()) < 2:
                    continue
                lx = xc[in_line]
                ly = yc[in_line]
                lbx = bx[in_line]
                order = torch.argsort(lx)
                lx = lx[order]
                ly = ly[order]
                lbx = lbx[order]

                # Inter-character gaps normalized by median body width.
                line_gaps = (lbx[1:, 0] - lbx[:-1, 2]) / med_w
                # Ignore huge clause/paragraph gaps > 2.5 char widths when estimating regular spacing.
                reg_gaps = line_gaps[line_gaps < 2.5]
                if reg_gaps.numel() > 0:
                    gaps_list.append(reg_gaps)

                # Linear baseline fit y = a * x + c (in pixels, +Y down).
                x_c = lx - lx.mean()
                y_c = ly - ly.mean()
                denom_x = (x_c * x_c).sum()
                if float(denom_x.item()) > 1.0:
                    slope_val = (x_c * y_c).sum() / denom_x
                    slopes_deg.append(torch.atan(slope_val) * (180.0 / math.pi))
                    slope_ws.append(float(lx.numel()))
                    resid = y_c - slope_val * x_c
                    rms_res = torch.sqrt((resid * resid).mean() + 1e-10) / med_h
                    jitters.append(rms_res)

            cv_gap = torch.zeros((), device=device, dtype=work_dtype)
            if gaps_list:
                all_gaps = torch.cat(gaps_list, dim=0)
                spacing_out[bi] = all_gaps.median().clamp(-0.20, 2.50)
                if all_gaps.numel() >= 2:
                    cv_gap = (
                        all_gaps.std(unbiased=False) / (all_gaps.mean().abs() + 0.35)
                    ).clamp(0.0, 2.0)

            if slopes_deg:
                sw_t = torch.tensor(slope_ws, device=device, dtype=work_dtype)
                sl_t = torch.stack(slopes_deg)
                slope_out[bi] = ((sl_t * sw_t).sum() / sw_t.sum().clamp(min=1.0)).clamp(-15.0, 15.0)
                jitter_out[bi] = torch.stack(jitters).mean().clamp(0.0, 1.0)

            # 6. Composite neatness / regularity index in (0, 1].
            neat_out[bi] = torch.exp(-(1.2 * cv_h + 2.0 * jitter_out[bi] + 0.5 * cv_gap)).clamp(0.0, 1.0)

        # Standardized 8-D biometric anchor vector (zero when has_evidence == False).
        bio_vec = torch.stack(
            [
                slant_out / 15.0,
                torch.log(aspect_out.clamp(min=0.35)),
                (spacing_out - 0.30) / 0.30,
                slope_out / 10.0,
                jitter_out / 0.15,
                (swr_out - 0.06) / 0.04,
                2.0 * neat_out - 1.0,
                cv_out / 0.25,
            ],
            dim=-1,
        ).clamp(-3.0, 3.0)
        bio_vec = torch.where(has_ev.unsqueeze(-1), bio_vec * ev_gate.unsqueeze(-1), torch.zeros_like(bio_vec))

        return WriterBiometrics(
            slant_deg=slant_out,
            aspect_ratio=aspect_out,
            spacing_ratio=spacing_out,
            baseline_slope_deg=slope_out,
            baseline_jitter=jitter_out,
            stroke_width_ratio=swr_out,
            neatness_index=neat_out,
            size_cv=cv_out,
            has_evidence=has_ev,
            evidence_gate=ev_gate,
            vector=bio_vec,
        )


def fuse_biometrics_into_style_vectors(
    rhythm: torch.Tensor,
    constraint_style: torch.Tensor,
    biometrics: WriterBiometrics,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministically fuse calibrated geometric biometrics into ``rhythm`` & ``constraint_style``.

    Writes standardized physical descriptors into reserved channels ``[:, 24:32]``
    (``BIOMETRIC_SLOT_OFFSET``) gated smoothly by ``biometrics.evidence_gate``:
    - Zero valid patches (``has_evidence == False``): returns ``(rhythm, constraint_style)``
      bitwise unchanged so exact population prior recovery holds (``diff == 0.0``).
    - Preserves ``rhythm[:, :24]`` and ``constraint_style[:, :24]`` as learned neural features.
    - Adds zero learnable parameters -> 100% Phase-1 checkpoint ``strict=True`` compatible.
    """
    if rhythm.shape[-1] < BIOMETRIC_SLOT_OFFSET + 8 or constraint_style.shape[-1] < BIOMETRIC_SLOT_OFFSET + 8:
        return rhythm, constraint_style

    device, dtype = rhythm.device, rhythm.dtype
    has_ev = biometrics.has_evidence.to(device=device, dtype=torch.bool).unsqueeze(-1)  # [B, 1]
    gate = biometrics.evidence_gate.to(device=device, dtype=dtype).unsqueeze(-1)        # [B, 1]
    bio_rhythm = biometrics.vector.to(device=device, dtype=dtype)                       # [B, 8]
    # Constraint-oriented ordering: [spacing, aspect, neatness, slope, jitter, size_cv, slant, swr]
    bio_cstyle = bio_rhythm[:, [2, 1, 6, 3, 4, 7, 0, 5]]

    r_tail_orig = rhythm[:, BIOMETRIC_SLOT_OFFSET : BIOMETRIC_SLOT_OFFSET + 8]
    c_tail_orig = constraint_style[:, BIOMETRIC_SLOT_OFFSET : BIOMETRIC_SLOT_OFFSET + 8]

    r_tail = torch.where(has_ev, (1.0 - gate) * r_tail_orig + bio_rhythm, r_tail_orig)
    c_tail = torch.where(has_ev, (1.0 - gate) * c_tail_orig + bio_cstyle, c_tail_orig)

    r_out = torch.cat([rhythm[:, :BIOMETRIC_SLOT_OFFSET], r_tail], dim=-1)
    c_out = torch.cat([constraint_style[:, :BIOMETRIC_SLOT_OFFSET], c_tail], dim=-1)
    return r_out, c_out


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
    occ_np_batch = seg.occlusion.detach().cpu().numpy()  # [B, 1, H, W]

    for bi in range(b):
        hw_img = hw_np_batch[bi, 0]  # [H, W]
        occ_img = occ_np_batch[bi, 0]  # [H, W]
        page_peak = float(np.percentile(hw_img, 99.5)) if hw_img.size > 0 else 0.0
        # Estimate interior paper brightness for clean square crop RGB padding.
        py0, py1 = (max(0, int(0.06 * h)), min(h, int(0.94 * h))) if h >= 32 else (0, h)
        px0, px1 = (max(0, int(0.06 * w)), min(w, int(0.94 * w))) if w >= 32 else (0, w)
        paper_pad_rgb = float(torch.quantile(rgb[bi, :, py0:py1, px0:px1].detach().reshape(-1), 0.90).item())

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
            # 2D connected-component + Chinese radical-merging localization (preserves
            # completely unthresholded continuous probabilities in ReferenceBatch.handwriting).
            cc_lines = _extract_chinese_aware_lines_and_boxes(
                hw_img,
                occ_img,
                max_lines=max_lines,
                max_patches=max_patches,
            )
            for li, ((lx1, ly1, lx2, ly2), line_boxes) in enumerate(cc_lines):
                if li >= max_lines or not line_boxes:
                    break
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
    "BIOMETRIC_SLOT_OFFSET",
    "BIOMETRIC_FIELD_NAMES",
    "SegmentationMaps",
    "WriterBiometrics",
    "SoftSegmentationNet",
    "ReferencePreprocessor",
    "load_image_tensor",
    "estimate_soft_background",
    "rectify_document",
    "compute_soft_skeleton",
    "classical_soft_segment",
    "extract_writer_biometrics",
    "fuse_biometrics_into_style_vectors",
    "extract_reference_batch",
]
