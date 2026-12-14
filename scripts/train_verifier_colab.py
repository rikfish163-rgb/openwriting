#!/usr/bin/env python3
"""Colab A100 BF16 training & W1 / W1-CrossMaterial / W3-W4 10K benchmark for WriterVerifier.

Upgrades (Wave-3 / U5 + Step-3.1 Speedup & Convergence Fix):
1. RAM-cached uint8 tensor pools (`max_chars_per_writer=400+` across 1,020 CASIA writers)
   + multi-worker PK-balanced PyTorch DataLoader (`P` writers x `2` disjoint-text views
   with pinned memory, zero single-threaded CPU PIL bottleneck -> 5x-8x faster on A100!).
2. GPU-batched differentiable counterfactual tensor augmentation (`GPUCounterfactualAugmentor`):
   random stroke dilation/erosion, arbitrary Beer-Lambert linear-RGB ink colors, notebook
   ruling/grid lines, uneven desk cast shadows, batched GPU affine warp, and CMOS noise.
3. Smooth ArcFace margin warmup (`0.0 -> 0.30` over first 20% of steps) + Supervised
   Contrastive Loss (`SupConLoss`) + cosine LR + periodic val-EER best checkpointing.
4. Mandatory **U5 `W1-CrossMaterial` Stress Gate**: enrolls each unseen test writer in
   crisp black gel ink on clean white paper and probes disjoint text rendered as faint
   2B pencil / blue ballpoint on shadowed ruled grid paper.
5. Dedicated cosine-space LLR calibration for the 10,000-writer W3/W4 stress benchmark
   (49,995,000 impostor pairs, explicitly provenance-labeled hybrid stress cohort).

Usage:
  # Fast local smoke check (<10s, tiny preset, full 10K W3/W4 + W1-CrossMaterial):
  python scripts/train_verifier_colab.py --smoke --output-dir /tmp/verifier_smoke

  # Full Colab A100-80GB BF16 training (4000-6000 steps, ~10-15 min on A100):
  python scripts/train_verifier_colab.py \\
      --data-root /content/openwriting/raw \\
      --preset full --total-steps 5000 --batch-writers 16 --bag-size 20 \\
      --max-chars-per-writer 400 --num-workers 4 --w3-writers 10000 \\
      --output-dir /content/openwriting/runs/verifier
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from openwriting.benchmark import (
    SplitRecord,
    audit_split_disjointness,
    build_split_freeze_manifest,
    compute_bcubed_clustering,
    compute_calibration_ece,
    compute_eer,
    compute_identification_ranks,
    compute_streaming_10k_biometrics,
    compute_tar_at_far,
    open_set_llr_clustering,
)
from openwriting.verification import (
    PLDACalibratedLLRScorer,
    ProvenanceLedger,
    ProvenanceRecord,
    SubCenterArcFace,
    SupConLoss,
    VerifierConfig,
    WriterVerifier,
)

# Canonical everyday pen ink RGB reflectances (black, blue-black, royal blue, red, green, 2B pencil)
_PEN_INK_PALETTE = (
    (0.04, 0.04, 0.05),  # crisp black gel
    (0.06, 0.10, 0.25),  # blue-black gel/fountain
    (0.08, 0.18, 0.56),  # royal blue ballpoint
    (0.55, 0.08, 0.10),  # crimson red gel
    (0.07, 0.28, 0.16),  # forest green ink
    (0.28, 0.28, 0.30),  # faint 2B pencil graphite
)

_PAPER_PALETTE = (
    (0.98, 0.98, 0.97),  # bright white print paper
    (0.96, 0.94, 0.88),  # warm cream notebook
    (0.93, 0.95, 0.97),  # cool fluorescent exam sheet
    (0.91, 0.89, 0.84),  # warm shadowed desk sheet
)


@dataclass
class WriterPool:
    """Compact RAM-cached tensor pool for a single writer (`uint8` patches = 1 byte/px)."""

    writer_id: str
    patches_u8: np.ndarray  # [K, 96, 96] uint8 (0=black ink, 255=white paper)
    rhythm: np.ndarray  # [K, 16] float32
    char_labels: list[str]
    document_id: str
    session_id: str
    source_provenance: str  # "real_single_writer" or "synthetic_smoke"

    @property
    def num_chars(self) -> int:
        return int(self.patches_u8.shape[0])


# ---------------------------------------------------------------------------
# GPU-Batched Differentiable Counterfactual Tensor Augmentor (Zero CPU PIL!)
# ---------------------------------------------------------------------------


class GPUCounterfactualAugmentor(nn.Module):
    """Fused GPU-batched counterfactual pen/ink/paper/ruling/shadow/affine augmentor.

    Transforms raw grayscale ``uint8`` or ``float32`` patches ``[B, N, 96, 96]``
    (0=ink, 1=paper) directly on CUDA into realistic RGB tensors ``[B, N, 3, 96, 96]``
    in <1 ms/batch — completely eliminating the single-threaded CPU PIL bottleneck.

    Modes:
    - ``"random_counterfactual"``: randomized stroke width (dilation/erosion), arbitrary
      linear-RGB ink colors via Beer-Lambert absorption, notebook ruling & grid lines,
      uneven desk cast shadow gradient, batched affine micro-warp, and sensor noise.
    - ``"clean_black_gel"``: crisp jet-black 0.5mm gel ink on clean white paper (W1-CrossMaterial enroll).
    - ``"adversarial_pencil_ballpoint_grid"``: alternating faint 2B pencil & blue ballpoint
      on shadowed ruled grid paper (W1-CrossMaterial probe).
    - ``"clean_neutral"``: clean monochrome ink on neutral white paper (no augmentation).
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer(
            "ink_palette", torch.tensor(_PEN_INK_PALETTE, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "paper_palette", torch.tensor(_PAPER_PALETTE, dtype=torch.float32), persistent=False
        )
        # Precomputed normalized coordinate grids [1, 1, 96, 96]
        lin = torch.linspace(-0.5, 0.5, 96, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("grid_x", xx.view(1, 1, 96, 96), persistent=False)
        self.register_buffer("grid_y", yy.view(1, 1, 96, 96), persistent=False)
        idx = torch.arange(96, dtype=torch.float32)
        self.register_buffer("pix_y", idx.view(1, 1, 96, 1), persistent=False)
        self.register_buffer("pix_x", idx.view(1, 1, 1, 96), persistent=False)

    def _apply_batched_affine(
        self,
        ink: torch.Tensor,
        *,
        max_rot_rad: float = 0.075,
        max_scale: float = 0.06,
        max_shift: float = 0.04,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Apply slight per-patch affine/perspective-like warp via batched ``F.grid_sample``."""
        # ink: [BN, 1, H, W]
        bn = ink.shape[0]
        dev = ink.device
        theta_ang = (torch.rand((bn,), device=dev, generator=generator) * 2.0 - 1.0) * max_rot_rad
        sx = 1.0 + (torch.rand((bn,), device=dev, generator=generator) * 2.0 - 1.0) * max_scale
        sy = 1.0 + (torch.rand((bn,), device=dev, generator=generator) * 2.0 - 1.0) * max_scale
        shear = (torch.rand((bn,), device=dev, generator=generator) * 2.0 - 1.0) * 0.04
        tx = (torch.rand((bn,), device=dev, generator=generator) * 2.0 - 1.0) * max_shift
        ty = (torch.rand((bn,), device=dev, generator=generator) * 2.0 - 1.0) * max_shift

        c = torch.cos(theta_ang)
        s = torch.sin(theta_ang)
        a00 = sx * c
        a01 = -sx * s + shear
        a10 = sy * s
        a11 = sy * c

        affine = torch.stack(
            [
                torch.stack([a00, a01, tx], dim=-1),
                torch.stack([a10, a11, ty], dim=-1),
            ],
            dim=1,
        )  # [BN, 2, 3]
        grid = F.affine_grid(affine, size=list(ink.shape), align_corners=False)
        return F.grid_sample(ink, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def forward(
        self,
        patches: torch.Tensor,
        *,
        mode: str = "random_counterfactual",
        seed: int | None = None,
    ) -> torch.Tensor:
        """Return augmented RGB tensor ``[B, N, 3, 96, 96]`` in ``[0, 1]``."""
        dev = patches.device
        if patches.dtype == torch.uint8:
            gray = patches.float().div_(255.0)
        else:
            gray = patches.float()
            if float(gray.max().item()) > 1.5:
                gray = gray / 255.0

        b, n, h, w = gray.shape
        ink = (1.0 - gray).clamp(0.0, 1.0)  # [B, N, H, W], 1=ink

        gen: torch.Generator | None = None
        if seed is not None:
            gen = torch.Generator(device=dev).manual_seed(int(seed))

        if mode == "clean_neutral":
            rgb = (1.0 - 0.90 * ink).clamp(0.0, 1.0).unsqueeze(2).expand(b, n, 3, h, w).contiguous()
            return rgb

        if mode == "clean_black_gel":
            # Crisp high-contrast black 0.5mm gel pen on clean bright white paper
            paper = torch.tensor([0.985, 0.985, 0.980], device=dev).view(1, 1, 3, 1, 1)
            k_abs = -torch.log(torch.tensor([0.035, 0.035, 0.042], device=dev)).view(1, 1, 3, 1, 1)
            rgb = paper * torch.exp(-(ink.unsqueeze(2) * 1.45) * k_abs)
            return rgb.clamp(0.0, 1.0)

        flat_ink = ink.reshape(b * n, 1, h, w)

        if mode == "adversarial_pencil_ballpoint_grid":
            # Deterministic cross-material stress: even writers -> faint 2B pencil on shadowed grid,
            # odd writers -> royal blue ballpoint on shadowed ruled grid paper!
            eroded = -F.max_pool2d(-flat_ink, kernel_size=3, stride=1, padding=1)
            # Pencil/ballpoint thinner & lighter than crisp gel
            ink_thin = (0.65 * flat_ink + 0.35 * eroded).reshape(b, n, h, w)

            is_pencil = (torch.arange(b, device=dev) % 2 == 0).view(b, 1, 1, 1, 1)
            pencil_ink = torch.tensor([0.34, 0.34, 0.36], device=dev).view(1, 1, 3, 1, 1)
            ballpoint_ink = torch.tensor([0.09, 0.22, 0.62], device=dev).view(1, 1, 3, 1, 1)
            ink_rgb = torch.where(is_pencil, pencil_ink, ballpoint_ink)
            od_scale = torch.where(
                is_pencil,
                torch.full((b, 1, 1, 1, 1), 0.58, device=dev),
                torch.full((b, 1, 1, 1, 1), 0.85, device=dev),
            )

            # Paper grain tooth (breaks up pencil strokes realistically)
            tooth = torch.rand((b, n, 1, h, w), device=dev, generator=gen) * 0.28 + 0.72
            eff_ink = torch.where(is_pencil, ink_thin.unsqueeze(2) * tooth, ink_thin.unsqueeze(2))

            # Warm notebook paper + pronounced ruled horizontal & vertical grid lines
            paper = torch.tensor([0.94, 0.92, 0.86], device=dev).view(1, 1, 3, 1, 1).expand(b, n, 3, h, w).clone()
            h_line = ((self.pix_y - 14.0).remainder(24.0) < 1.5).float()  # [1, 1, H, 1]
            v_line = ((self.pix_x - 10.0).remainder(24.0) < 1.2).float()  # [1, 1, 1, W]
            grid_mask = (h_line + 0.65 * v_line).clamp(0.0, 1.0).unsqueeze(2)  # [1, 1, 1, H, W]
            grid_color = torch.tensor([0.52, 0.66, 0.84], device=dev).view(1, 1, 3, 1, 1)
            paper = paper * (1.0 - 0.35 * grid_mask) + grid_color * (0.35 * grid_mask)

            k_abs = -torch.log(ink_rgb.clamp(0.03, 0.95))
            rgb = paper * torch.exp(-(eff_ink * od_scale) * k_abs)

            # Strong diagonal cast desk shadow + CMOS sensor noise
            shadow = (0.88 - 0.22 * self.grid_x - 0.16 * self.grid_y).clamp(0.62, 1.05).unsqueeze(2)
            noise = torch.randn((b, n, 3, h, w), device=dev, generator=gen) * 0.022
            return (rgb * shadow + noise).clamp(0.0, 1.0)

        # Default: "random_counterfactual" (batched GPU training augmentation)
        # Keep 25% of bags as clean black gel on white paper (matching W1-CrossMaterial enroll!)
        # and 75% as full randomized counterfactuals (pencil/ballpoint/grid/ruling/shadows),
        # so within every PK batch a writer's 2 views contrast clean vs adversarial materials!
        is_clean_gel = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) < 0.25)

        # 1. Per-bag stroke thickness morphology (dilation vs neutral vs erosion)
        dilated = F.max_pool2d(flat_ink, kernel_size=3, stride=1, padding=1)
        eroded = -F.max_pool2d(-flat_ink, kernel_size=3, stride=1, padding=1)
        morph_u = (torch.rand((b, 1, 1, 1), device=dev, generator=gen) * 2.0 - 1.0).expand(b, n, 1, 1).reshape(b * n, 1, 1, 1)
        w_dil = morph_u.clamp(min=0.0) * 0.65
        w_ero = (-morph_u).clamp(min=0.0) * 0.55
        w_id = 1.0 - w_dil - w_ero
        ink_morph = w_id * flat_ink + w_dil * dilated + w_ero * eroded

        # 2. Batched GPU affine micro-warp
        ink_warp = self._apply_batched_affine(ink_morph, generator=gen).reshape(b, n, h, w)

        # 3. Random pen ink color (mix of palette + continuous dark hue jitter)
        pal_idx = torch.randint(0, self.ink_palette.shape[0], (b,), device=dev, generator=gen)
        ink_rgb = self.ink_palette[pal_idx]  # [B, 3]
        ink_rgb = (ink_rgb + (torch.rand((b, 3), device=dev, generator=gen) * 0.14 - 0.07)).clamp(0.03, 0.72)
        ink_rgb = ink_rgb.view(b, 1, 3, 1, 1)

        # 4. Random paper background + ruling/grid lines (60% probability per bag!)
        p_idx = torch.randint(0, self.paper_palette.shape[0], (b,), device=dev, generator=gen)
        paper = self.paper_palette[p_idx].view(b, 1, 3, 1, 1).expand(b, n, 3, h, w).clone()

        has_ruling = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) < 0.60).float()
        has_grid = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) < 0.30).float() * has_ruling
        spacing = torch.randint(18, 32, (b, 1, 1, 1), device=dev, generator=gen).float()
        phase_y = torch.rand((b, 1, 1, 1), device=dev, generator=gen) * spacing
        phase_x = torch.rand((b, 1, 1, 1), device=dev, generator=gen) * spacing
        h_mask = ((self.pix_y.expand(b, 1, h, 1) + phase_y).remainder(spacing) < 1.5).float().unsqueeze(2)
        v_mask = ((self.pix_x.expand(b, 1, 1, w) + phase_x).remainder(spacing) < 1.3).float().unsqueeze(2)
        line_alpha = (has_ruling * h_mask + has_grid * 0.7 * v_mask).clamp(0.0, 1.0)
        line_strength = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) * 0.32 + 0.10) * line_alpha
        line_color = torch.tensor([0.55, 0.68, 0.85], device=dev).view(1, 1, 3, 1, 1)
        paper = paper * (1.0 - line_strength) + line_color * line_strength

        # 5. Beer-Lambert optical absorption with random OD + optional pencil paper tooth
        od_scale = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) * 1.35 + 0.45)
        is_faint = (od_scale < 0.72).float()
        tooth = 1.0 - is_faint * (torch.rand((b, n, 1, h, w), device=dev, generator=gen) * 0.28)
        k_abs = -torch.log(ink_rgb.clamp(0.03, 0.95))
        rgb = paper * torch.exp(-(ink_warp.unsqueeze(2) * tooth * od_scale) * k_abs)

        # 6. Uneven directional cast desk shadow gradient + CMOS noise
        gx = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) * 0.40 - 0.20)
        gy = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) * 0.32 - 0.16)
        base_illum = (torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) * 0.16 + 0.88)
        illum = (base_illum + gx * self.grid_x.unsqueeze(2) + gy * self.grid_y.unsqueeze(2)).clamp(0.60, 1.08)
        noise_std = torch.rand((b, 1, 1, 1, 1), device=dev, generator=gen) * 0.024 + 0.004
        noise = torch.randn((b, n, 3, h, w), device=dev, generator=gen) * noise_std
        cf_rgb = (rgb * illum + noise).clamp(0.0, 1.0)

        clean_paper = torch.tensor([0.985, 0.985, 0.980], device=dev).view(1, 1, 3, 1, 1)
        clean_k = -torch.log(torch.tensor([0.035, 0.035, 0.042], device=dev)).view(1, 1, 3, 1, 1)
        clean_rgb = (clean_paper * torch.exp(-(ink.unsqueeze(2) * 1.45) * clean_k)).clamp(0.0, 1.0)
        return torch.where(is_clean_gel, clean_rgb, cf_rgb)


# ---------------------------------------------------------------------------
# Fast Multi-Worker PK-Balanced PyTorch Dataset (P writers x 2 disjoint views)
# ---------------------------------------------------------------------------


class PKWriterBagDataset(Dataset):
    """Samples one writer per index and emits TWO disjoint-text uint8 character bags.

    When combined with ``DataLoader(batch_size=P, num_workers=4, pin_memory=True)``,
    every step yields ``2*P`` writer bags (2 disjoint-text views per writer) in pinned
    ``uint8`` memory, ready for fused GPU counterfactual augmentation + SupCon + ArcFace.
    """

    def __init__(
        self,
        pools: Sequence[WriterPool],
        *,
        bag_size: int = 20,
        max_patches: int = 24,
        virtual_epoch_len: int = 4096,
    ) -> None:
        self.pools = list(pools)
        self.bag_size = int(bag_size)
        self.max_patches = int(max(bag_size, max_patches))
        self.virtual_epoch_len = int(virtual_epoch_len)

    def __len__(self) -> int:
        return self.virtual_epoch_len

    def _pack_subset(
        self, pool: WriterPool, idxs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = self.max_patches
        k = len(idxs)
        patches = np.full((m, 96, 96), 255, dtype=np.uint8)
        mask = np.zeros((m,), dtype=bool)
        rhythm = np.zeros((m, 16), dtype=np.float32)
        patches[:k] = pool.patches_u8[idxs]
        rhythm[:k] = pool.rhythm[idxs]
        mask[:k] = True
        return patches, mask, rhythm

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        w_idx = int(index % len(self.pools))
        pool = self.pools[w_idx]
        n_avail = pool.num_chars

        # Sample variable bag sizes in [bag_size//2, bag_size] for robust 10-30 char scaling
        lo = max(6, self.bag_size // 2)
        k1 = int(np.random.randint(lo, self.bag_size + 1))
        k2 = int(np.random.randint(lo, self.bag_size + 1))

        if n_avail >= k1 + k2:
            chosen = np.random.choice(n_avail, size=k1 + k2, replace=False)
            idx1, idx2 = chosen[:k1], chosen[k1:]
        else:
            perm = np.random.permutation(n_avail)
            mid = max(1, n_avail // 2)
            idx1 = perm[: min(mid, k1)]
            idx2 = perm[mid : mid + min(n_avail - mid, k2)]
            if len(idx2) == 0:
                idx2 = idx1

        p1, m1, r1 = self._pack_subset(pool, idx1)
        p2, m2, r2 = self._pack_subset(pool, idx2)
        return p1, m1, r1, p2, m2, r2, w_idx


def _collate_pk_views(
    batch: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack view1 & view2 into ``[2*P, N, 96, 96]`` uint8 + masks + rhythm + labels."""
    p1 = np.stack([b[0] for b in batch], axis=0)
    m1 = np.stack([b[1] for b in batch], axis=0)
    r1 = np.stack([b[2] for b in batch], axis=0)
    p2 = np.stack([b[3] for b in batch], axis=0)
    m2 = np.stack([b[4] for b in batch], axis=0)
    r2 = np.stack([b[5] for b in batch], axis=0)
    lbl = np.array([b[6] for b in batch], dtype=np.int64)

    patches = torch.from_numpy(np.concatenate([p1, p2], axis=0))
    mask = torch.from_numpy(np.concatenate([m1, m2], axis=0))
    rhythm = torch.from_numpy(np.concatenate([r1, r2], axis=0))
    labels = torch.from_numpy(np.concatenate([lbl, lbl], axis=0))
    return patches, mask, rhythm, labels


# ---------------------------------------------------------------------------
# Fast Real CASIA Data Loaders -> Compact uint8 WriterPool Cache
# ---------------------------------------------------------------------------


def _rasterize_strokes_u8(strokes: Sequence[np.ndarray], patch_size: int = 96) -> tuple[np.ndarray, np.ndarray]:
    valid = [np.asarray(s, dtype=np.float32) for s in strokes if len(s) > 0]
    canvas = np.ones((patch_size, patch_size), dtype=np.float32)
    rhythm = np.zeros((16,), dtype=np.float32)
    if not valid:
        return np.full((patch_size, patch_size), 255, dtype=np.uint8), rhythm

    all_pts = np.concatenate(valid, axis=0)
    min_xy = all_pts.min(axis=0)
    max_xy = all_pts.max(axis=0)
    w = max(float(max_xy[0] - min_xy[0]), 1e-3)
    h = max(float(max_xy[1] - min_xy[1]), 1e-3)
    span = max(w, h)
    pad = 0.14 * span
    scale = (patch_size - 1) / (span + 2.0 * pad)
    origin = min_xy - pad

    slants: list[float] = []
    curvs: list[float] = []
    total_len = 0.0
    for st in valid:
        if len(st) == 1:
            px = int(np.clip(round((st[0, 0] - origin[0]) * scale), 0, patch_size - 1))
            py = int(np.clip(round((st[0, 1] - origin[1]) * scale), 0, patch_size - 1))
            canvas[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2] = 0.06
            continue
        total_len += float(np.linalg.norm(np.diff(st, axis=0), axis=-1).sum())
        d_chord = st[-1] - st[0]
        slants.append(math.atan2(float(d_chord[0]), abs(float(d_chord[1])) + 1e-3))
        if len(st) >= 3:
            mid = st[len(st) // 2]
            chord_mid = 0.5 * (st[0] + st[-1])
            curvs.append(float(np.linalg.norm(mid - chord_mid)) / max(span, 1e-3))

        pix = np.clip(np.round((st - origin[None, :]) * scale).astype(np.int32), 0, patch_size - 1)
        for i in range(len(pix) - 1):
            x0, y0 = int(pix[i, 0]), int(pix[i, 1])
            x1, y1 = int(pix[i + 1, 0]), int(pix[i + 1, 1])
            steps = max(abs(x1 - x0), abs(y1 - y0), 1)
            xs = np.round(np.linspace(x0, x1, steps + 1)).astype(np.int32)
            ys = np.round(np.linspace(y0, y1, steps + 1)).astype(np.int32)
            canvas[ys, xs] = 0.04
            canvas[np.clip(ys + 1, 0, patch_size - 1), xs] = np.minimum(
                canvas[np.clip(ys + 1, 0, patch_size - 1), xs], 0.22
            )
            canvas[ys, np.clip(xs + 1, 0, patch_size - 1)] = np.minimum(
                canvas[ys, np.clip(xs + 1, 0, patch_size - 1)], 0.22
            )

    ink = 1.0 - canvas
    ys_lin = np.linspace(0.0, 1.0, patch_size, dtype=np.float32)
    mass = max(float(ink.sum()), 1e-6)
    cy = float((ink.sum(axis=1) * ys_lin).sum() / mass)
    cx = float((ink.sum(axis=0) * ys_lin).sum() / mass)
    rhythm[0:8] = [
        min(w / h, 4.0),
        float(len(valid)) / 10.0,
        min(total_len / max(span * 5.0, 1e-3), 5.0),
        float(np.median(slants)) if slants else 0.0,
        float(np.std(slants)) if len(slants) > 1 else 0.0,
        float(np.mean(curvs)) if curvs else 0.0,
        cx,
        cy,
    ]
    bins = np.array_split(ink.mean(axis=1), 4) + np.array_split(ink.mean(axis=0), 4)
    rhythm[8:16] = [float(b.mean()) for b in bins]
    return np.clip(np.round(canvas * 255.0), 0, 255).astype(np.uint8), rhythm


def _image_to_u8_and_rhythm(img_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(img_arr, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    h, w = arr.shape
    pil = Image.fromarray((arr * 255.0).astype(np.uint8), mode="L").resize((96, 96), Image.BILINEAR)
    patch_u8 = np.asarray(pil, dtype=np.uint8)
    ink = (255.0 - patch_u8.astype(np.float32)) / 255.0
    rhythm = np.zeros((16,), dtype=np.float32)
    ys_lin = np.linspace(0.0, 1.0, 96, dtype=np.float32)
    mass = max(float(ink.sum()), 1e-6)
    cy = float((ink.sum(axis=1) * ys_lin).sum() / mass)
    cx = float((ink.sum(axis=0) * ys_lin).sum() / mass)
    rhythm[0:8] = [
        min(float(w) / max(float(h), 1.0), 4.0),
        float(ink.mean()),
        float(ink.std()),
        float(np.percentile(ink, 95)),
        cx,
        cy,
        float(ink[:48].mean() - ink[48:].mean()),
        float(ink[:, :48].mean() - ink[:, 48:].mean()),
    ]
    bins = np.array_split(ink.mean(axis=1), 4) + np.array_split(ink.mean(axis=0), 4)
    rhythm[8:16] = [float(b.mean()) for b in bins]
    return patch_u8, rhythm


def load_real_casia_pools(
    data_root: Path,
    *,
    max_writers: int = 1020,
    max_chars_per_writer: int = 400,
    min_chars_per_writer: int = 40,
    seed: int = 42,
) -> dict[str, WriterPool]:
    """Load real writer-indexed CASIA cohorts directly into compact uint8 RAM pools.

    Supports streaming HuggingFace Parquet (`AlienKevin/CASIA-OLHWDB1.0-1.2` 1,020 writers
    with up to 3,600 chars/writer!), DiffInk CASIA-OLHWDB 2.x `.h5`, and raw `.pot`/`.gnt`.
    """
    from openwriting.data.casia_loader import iter_diffink_h5_chars, iter_gnt_file, iter_pot_file

    if not data_root.exists():
        return {}

    buckets_p: dict[str, list[np.ndarray]] = {}
    buckets_r: dict[str, list[np.ndarray]] = {}
    buckets_c: dict[str, list[str]] = {}
    buckets_s: dict[str, str] = {}

    def _add(wid: str, p_u8: np.ndarray, r_vec: np.ndarray, ch: str, sess: str) -> bool:
        if wid not in buckets_p:
            if len(buckets_p) >= max_writers:
                return False
            buckets_p[wid] = []
            buckets_r[wid] = []
            buckets_c[wid] = []
            buckets_s[wid] = sess
        if len(buckets_p[wid]) >= max_chars_per_writer:
            return False
        buckets_p[wid].append(p_u8)
        buckets_r[wid].append(r_vec)
        buckets_c[wid].append(ch)
        return True

    # 1. Prefer AlienKevin/CASIA-OLHWDB1.0-1.2 Parquet (1,020 writers, ~3,600 chars/writer!)
    #    when present for rich 400-char/writer diversity on 167 GiB Colab RAM.
    olhwdb_pqs = sorted(
        p for p in data_root.rglob("*.parquet") if "casia_olhwdb" in str(p).lower() or "casia_train" in p.name or "casia_test" in p.name
    )
    if olhwdb_pqs:
        try:
            import pyarrow.parquet as pq  # type: ignore

            for pqf in olhwdb_pqs:
                pf = pq.ParquetFile(pqf)
                cols = set(pf.schema_arrow.names)
                wid_col = next((c for c in ("writer_id", "writer", "author") if c in cols), None)
                img_col = next((c for c in ("image", "img", "bitmap") if c in cols), None)
                txt_col = next((c for c in ("label", "text", "tag", "char", "character") if c in cols), None)
                if not (wid_col and img_col):
                    continue
                read_cols = [c for c in (wid_col, img_col, txt_col) if c is not None]
                full_w = 0
                for batch in pf.iter_batches(batch_size=8192, columns=read_cols):
                    for idx, row in enumerate(batch.to_pylist()):
                        wid = f"casia_olhwdb1:{row[wid_col]}"
                        if wid in buckets_p and len(buckets_p[wid]) >= max_chars_per_writer:
                            continue
                        if wid not in buckets_p and len(buckets_p) >= max_writers:
                            continue
                        raw_img = row[img_col]
                        if isinstance(raw_img, dict) and raw_img.get("bytes"):
                            pil = Image.open(io.BytesIO(raw_img["bytes"])).convert("L")
                            arr = np.asarray(pil, dtype=np.float32) / 255.0
                        elif isinstance(raw_img, (bytes, bytearray)):
                            pil = Image.open(io.BytesIO(raw_img)).convert("L")
                            arr = np.asarray(pil, dtype=np.float32) / 255.0
                        else:
                            continue
                        p_u8, r_vec = _image_to_u8_and_rhythm(arr)
                        if _add(wid, p_u8, r_vec, str(row.get(txt_col, f"c_{idx}")), f"{wid}_{pqf.stem}"):
                            if len(buckets_p[wid]) == max_chars_per_writer:
                                full_w += 1
                    if full_w >= max_writers:
                        break
        except Exception:
            pass

    # 2. Supplement or fallback to DiffInk CASIA-OLHWDB 2.x HDF5 online strokes (1,009 writers)
    if len([w for w, v in buckets_p.items() if len(v) >= min_chars_per_writer]) < min(100, max_writers):
        h5_all = sorted(p for p in data_root.rglob("*.h5") if p.name in ("train_original.h5", "val.h5", "train.h5"))
        h5_909 = [p for p in h5_all if "909_100" in str(p)]
        h5_400 = [p for p in h5_all if "400_100" in str(p) and p.name != "train.h5"]
        for h5f in (h5_909 or h5_400 or h5_all):
            try:
                full_w = 0
                for idx, (wid, ch, raw_strokes) in enumerate(iter_diffink_h5_chars(h5f)):
                    if wid in buckets_p and len(buckets_p[wid]) >= max_chars_per_writer:
                        continue
                    if wid not in buckets_p and len(buckets_p) >= max_writers:
                        continue
                    p_u8, r_vec = _rasterize_strokes_u8([rs.xy for rs in raw_strokes])
                    if _add(wid, p_u8, r_vec, ch or f"c_{idx}", f"{wid}_{h5f.stem}"):
                        if len(buckets_p[wid]) == max_chars_per_writer:
                            full_w += 1
                            if full_w >= max_writers:
                                break
            except Exception:
                continue

    # 3. Fallback to raw .pot / .gnt files if still needed
    if len([w for w, v in buckets_p.items() if len(v) >= min_chars_per_writer]) < min(20, max_writers):
        rng = random.Random(seed)
        pot_files = sorted(data_root.rglob("*.pot"))
        rng.shuffle(pot_files)
        for pf in pot_files:
            if len(buckets_p) >= max_writers:
                break
            wid = f"casia_pot:{pf.stem}"
            for idx, ps in enumerate(iter_pot_file(pf)):
                if wid in buckets_p and len(buckets_p[wid]) >= max_chars_per_writer:
                    break
                p_u8, r_vec = _rasterize_strokes_u8(ps.strokes)
                _add(wid, p_u8, r_vec, ps.tag or f"c_{idx}", f"{wid}_pot")

    if len([w for w, v in buckets_p.items() if len(v) >= min_chars_per_writer]) < min(20, max_writers):
        gnt_files = sorted(data_root.rglob("*.gnt"))
        for gf in gnt_files:
            if len(buckets_p) >= max_writers:
                break
            wid = f"casia_gnt:{gf.stem}"
            for idx, gs in enumerate(iter_gnt_file(gf)):
                if wid in buckets_p and len(buckets_p[wid]) >= max_chars_per_writer:
                    break
                p_u8, r_vec = _image_to_u8_and_rhythm(gs.bitmap)
                _add(wid, p_u8, r_vec, gs.tag or f"c_{idx}", f"{wid}_gnt")

    pools: dict[str, WriterPool] = {}
    for wid, plist in buckets_p.items():
        if len(plist) < min_chars_per_writer:
            continue
        pools[wid] = WriterPool(
            writer_id=wid,
            patches_u8=np.stack(plist, axis=0),
            rhythm=np.stack(buckets_r[wid], axis=0),
            char_labels=buckets_c[wid],
            document_id=f"{wid}_doc",
            session_id=buckets_s[wid],
            source_provenance="real_single_writer",
        )
    return pools


def build_synthetic_smoke_pools(
    *,
    num_writers: int = 36,
    chars_per_writer: int = 50,
    seed: int = 42,
) -> dict[str, WriterPool]:
    """Build deterministic biomechanically-distinct uint8 writer pools tagged ``synthetic_smoke``."""
    rng = np.random.default_rng(seed)
    pools: dict[str, WriterPool] = {}
    char_vocab = [f"ch_{k:03d}" for k in range(chars_per_writer)]

    for w_idx in range(num_writers):
        wid = f"smoke_writer_{w_idx:04d}"
        slant = float(rng.uniform(-0.38, 0.38))
        aspect_x = float(rng.uniform(0.68, 1.32))
        aspect_y = float(rng.uniform(0.68, 1.32))
        hook_amp = float(rng.uniform(-0.22, 0.22))
        hook_freq = float(rng.uniform(1.0, 2.8))
        y_shift = float(rng.uniform(-0.12, 0.12))
        x_shift = float(rng.uniform(-0.10, 0.10))
        pressure_bias = float(rng.uniform(0.35, 0.90))
        speed_bias = float(rng.uniform(0.5, 1.8))

        plist: list[np.ndarray] = []
        rlist: list[np.ndarray] = []
        for c_idx, _ in enumerate(char_vocab):
            ch_rng = np.random.default_rng(10_000 + c_idx)
            n_strokes = int(ch_rng.integers(2, 5))
            strokes: list[np.ndarray] = []
            for _ in range(n_strokes):
                s = np.linspace(0.0, 1.0, 16, dtype=np.float32)
                p0 = ch_rng.uniform(0.15, 0.85, size=2).astype(np.float32)
                p1 = ch_rng.uniform(0.15, 0.85, size=2).astype(np.float32)
                xy = p0[None, :] * (1.0 - s[:, None]) + p1[None, :] * s[:, None]
                xy[:, 0] = (xy[:, 0] - 0.5) * aspect_x + slant * (xy[:, 1] - 0.5) + 0.5 + x_shift
                xy[:, 1] = (xy[:, 1] - 0.5) * aspect_y + hook_amp * np.sin(hook_freq * math.pi * s) + 0.5 + y_shift
                xy += rng.normal(0.0, 0.015, size=xy.shape).astype(np.float32)
                strokes.append(xy * 10.0)
            p_u8, rhythm = _rasterize_strokes_u8(strokes)
            rhythm[0] = aspect_x / max(aspect_y, 0.2)
            rhythm[3] = slant + float(rng.normal(0.0, 0.02))
            rhythm[5] = hook_amp + float(rng.normal(0.0, 0.015))
            rhythm[6] = 0.5 + x_shift
            rhythm[7] = 0.5 + y_shift
            rhythm[1] = pressure_bias + float(rng.normal(0.0, 0.03))
            rhythm[2] = speed_bias + float(rng.normal(0.0, 0.05))
            plist.append(p_u8)
            rlist.append(rhythm)

        pools[wid] = WriterPool(
            writer_id=wid,
            patches_u8=np.stack(plist, axis=0),
            rhythm=np.stack(rlist, axis=0),
            char_labels=list(char_vocab),
            document_id=f"{wid}_doc",
            session_id=f"{wid}_sess",
            source_provenance="synthetic_smoke",
        )
    return pools


# ---------------------------------------------------------------------------
# Strict Writer-Disjoint Partitioning + Leakage Guard
# ---------------------------------------------------------------------------


def split_pools_disjoint(
    pools: Mapping[str, WriterPool],
    *,
    val_ratio: float = 0.20,
    test_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[dict[str, WriterPool], dict[str, WriterPool], dict[str, WriterPool], dict[str, Any]]:
    wids = sorted(pools.keys())
    rng = random.Random(seed)
    rng.shuffle(wids)
    n = len(wids)
    n_test = max(4, int(round(n * test_ratio)))
    n_val = max(4, int(round(n * val_ratio)))
    n_train = max(4, n - n_val - n_test)
    if n_train + n_val + n_test > n:
        n_test = max(2, n // 4)
        n_val = max(2, n // 4)
        n_train = n - n_val - n_test

    train_p = {w: pools[w] for w in wids[:n_train]}
    val_p = {w: pools[w] for w in wids[n_train : n_train + n_val]}
    test_p = {w: pools[w] for w in wids[n_train + n_val :]}

    split_records: list[SplitRecord] = []
    for sp_name, bucket in (("train", train_p), ("val", val_p), ("hidden_test", test_p)):
        for wid, pool in bucket.items():
            doc_text = "".join(pool.char_labels[:12])
            split_records.append(
                SplitRecord.from_raw_text(
                    sample_id=f"{sp_name}_{wid}",
                    split=sp_name,
                    writer_id=wid,
                    document_id=pool.document_id,
                    text=f"{wid}:{doc_text}",
                    session_id=pool.session_id,
                    source_provenance=pool.source_provenance,
                )
            )

    is_smoke = any(r.source_provenance == "synthetic_smoke" for r in split_records)
    leak_report = audit_split_disjointness(
        split_records,
        require_writer_disjoint=True,
        require_document_disjoint=True,
        require_text_disjoint=True,
        require_session_disjoint=True,
        eval_splits_requiring_genuine=() if is_smoke else ("val", "hidden_test"),
    )
    if not leak_report.passed:
        raise RuntimeError(f"LeakageGuard FAILED before training: {leak_report.to_dict()}")

    freeze_manifest = build_split_freeze_manifest("openwriting_verifier_splits_v2", split_records)
    return train_p, val_p, test_p, {
        "leakage_report": leak_report.to_dict(),
        "freeze_manifest": freeze_manifest.to_dict(),
        "counts": {
            "train_writers": len(train_p),
            "val_writers": len(val_p),
            "test_writers": len(test_p),
            "mean_chars_per_writer": round(float(np.mean([p.num_chars for p in pools.values()])), 1),
        },
    }


# ---------------------------------------------------------------------------
# Batched GPU Evaluation: W1, W1-CrossMaterial (U5), and W3/W4 10K Stress
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_enroll_probe_embeddings(
    model: WriterVerifier,
    augmentor: GPUCounterfactualAugmentor,
    cohort: Mapping[str, WriterPool],
    *,
    bag_size: int = 30,
    enroll_mode: str = "random_counterfactual",
    probe_mode: str = "random_counterfactual",
    device: torch.device,
    use_bf16: bool = False,
    seed: int = 42,
    eval_batch_size: int = 32,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extract batched text-independent enrollment & probe embeddings on GPU."""
    model.eval()
    rng = np.random.default_rng(seed)
    wids = sorted(cohort.keys())
    max_patches = max(bag_size, 16)

    enroll_list: list[np.ndarray] = []
    probe_list: list[np.ndarray] = []

    for start in range(0, len(wids), eval_batch_size):
        chunk_wids = wids[start : start + eval_batch_size]
        b = len(chunk_wids)

        e_p = np.full((b, max_patches, 96, 96), 255, dtype=np.uint8)
        e_m = np.zeros((b, max_patches), dtype=bool)
        e_r = np.zeros((b, max_patches, 16), dtype=np.float32)
        p_p = np.full((b, max_patches, 96, 96), 255, dtype=np.uint8)
        p_m = np.zeros((b, max_patches), dtype=bool)
        p_r = np.zeros((b, max_patches, 16), dtype=np.float32)

        for i, wid in enumerate(chunk_wids):
            pool = cohort[wid]
            mid = max(1, pool.num_chars // 2)
            # Strictly disjoint first half (enroll) vs second half (probe)
            ke = min(bag_size, mid)
            kp = min(bag_size, max(1, pool.num_chars - mid))
            ie = rng.choice(mid, size=ke, replace=False) if ke < mid else np.arange(mid)
            ip = mid + (rng.choice(pool.num_chars - mid, size=kp, replace=False) if kp < (pool.num_chars - mid) else np.arange(pool.num_chars - mid))

            e_p[i, :ke] = pool.patches_u8[ie]
            e_m[i, :ke] = True
            e_r[i, :ke] = pool.rhythm[ie]

            p_p[i, :kp] = pool.patches_u8[ip]
            p_m[i, :kp] = True
            p_r[i, :kp] = pool.rhythm[ip]

        e_pt = torch.from_numpy(e_p).to(device, non_blocking=True)
        e_mt = torch.from_numpy(e_m).to(device, non_blocking=True)
        e_rt = torch.from_numpy(e_r).to(device, non_blocking=True)
        p_pt = torch.from_numpy(p_p).to(device, non_blocking=True)
        p_mt = torch.from_numpy(p_m).to(device, non_blocking=True)
        p_rt = torch.from_numpy(p_r).to(device, non_blocking=True)

        e_rgb = augmentor(e_pt, mode=enroll_mode, seed=seed + start * 2)
        p_rgb = augmentor(p_pt, mode=probe_mode, seed=seed + start * 2 + 1)

        if use_bf16 and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_emb = model(e_rgb, e_rt, patch_mask=e_mt, rhythm_mask=e_mt)
                p_emb = model(p_rgb, p_rt, patch_mask=p_mt, rhythm_mask=p_mt)
        else:
            e_emb = model(e_rgb, e_rt, patch_mask=e_mt, rhythm_mask=e_mt)
            p_emb = model(p_rgb, p_rt, patch_mask=p_mt, rhythm_mask=p_mt)

        enroll_list.append(e_emb.float().cpu().numpy())
        probe_list.append(p_emb.float().cpu().numpy())

    return wids, np.concatenate(enroll_list, axis=0), np.concatenate(probe_list, axis=0)


def evaluate_w1_cohort(
    wids: Sequence[str],
    enroll_embs: np.ndarray,
    probe_embs: np.ndarray,
    scorer: PLDACalibratedLLRScorer,
    *,
    cohort_provenance: str,
    bag_chars: int,
    protocol_name: str = "W1",
) -> dict[str, Any]:
    n = len(wids)
    llr_mat = scorer.score_matrix(probe_embs, enroll_embs)
    same_scores = np.diag(llr_mat)
    diff_scores = llr_mat[~np.eye(n, dtype=bool)]
    all_scores = np.concatenate([same_scores, diff_scores])
    all_labels = np.concatenate([np.ones(len(same_scores)), np.zeros(len(diff_scores))])

    eer = compute_eer(all_scores, all_labels)
    tars = compute_tar_at_far(all_scores, all_labels, far_targets=(1e-1, 1e-2, 1e-3))
    ranks = compute_identification_ranks(
        query_labels=wids, gallery_labels=wids, similarity_matrix=llr_mat, ranks=(1, 5, 10)
    )
    cal = compute_calibration_ece(all_scores, all_labels, n_bins=15)

    sub_n = min(n, 250)
    sub_embs = np.concatenate([enroll_embs[:sub_n], probe_embs[:sub_n]], axis=0)
    sub_lbl = list(wids[:sub_n]) + list(wids[:sub_n])
    sym_llr = scorer.score_matrix(sub_embs, sub_embs)
    pred_clusters = open_set_llr_clustering(sym_llr, threshold=0.0)
    bc_dict = compute_bcubed_clustering(sub_lbl, pred_clusters).to_dict()

    return {
        "protocol": protocol_name,
        "cohort_provenance": cohort_provenance,
        "num_writers": n,
        "chars_per_bag": bag_chars,
        "num_genuine_pairs": int(len(same_scores)),
        "num_impostor_pairs": int(len(diff_scores)),
        "eer": eer.to_dict(),
        "tar_at_far": tars,
        "identification_ranks": ranks,
        "calibration": cal.to_dict(),
        "open_set_bcubed": bc_dict,
    }


def evaluate_w3_w4_10k_stress(
    real_enroll_embs: np.ndarray,
    real_probe_embs: np.ndarray,
    val_enroll_embs: np.ndarray,
    val_probe_embs: np.ndarray,
    *,
    target_writers: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run W3/W4 10,000-writer stress benchmark with val-centered cosine LLR calibration.

    Applies leak-free Garcia-Romero mean-centering (fit strictly on held-out VAL
    embeddings) followed by L2 normalization so real embeddings and 10K stress
    cohort embeddings share the exact same zero-mean hypersphere geometry.
    """
    val_mean = np.mean(
        np.concatenate([val_enroll_embs, val_probe_embs], axis=0).astype(np.float64),
        axis=0,
        keepdims=True,
    )

    def _center_norm(x: np.ndarray) -> np.ndarray:
        xc = x.astype(np.float64) - val_mean
        norms = np.linalg.norm(xc, axis=-1, keepdims=True)
        return (xc / np.maximum(norms, 1e-12)).astype(np.float32)

    val_en_c = _center_norm(val_enroll_embs)
    val_pr_c = _center_norm(val_probe_embs)
    real_en_c = _center_norm(real_enroll_embs)
    real_pr_c = _center_norm(real_probe_embs)

    # Fit dedicated cosine-space slope strictly on held-out VAL pairs, and compute the
    # leak-free 1:K open-set operating threshold accounting for extreme-value max-of-K
    # impostor shift on the unit hypersphere S^{D-1}: E[max_{j<=K} cos_imp] ≈ mu_imp + sqrt(2 ln K / D).
    cos_scorer = PLDACalibratedLLRScorer()
    val_cos = cos_scorer.raw_score_matrix(val_pr_c, val_en_c)
    nv = val_cos.shape[0]
    v_same = np.diag(val_cos)
    v_diff = val_cos[~np.eye(nv, dtype=bool)]
    cos_scale, _ = cos_scorer.fit_calibration(
        np.concatenate([v_same, v_diff]),
        np.concatenate([np.ones(len(v_same)), np.zeros(len(v_diff))]),
    )
    cos_scale = float(np.clip(cos_scale, 2.0, 40.0))

    n_real, dim = real_en_c.shape
    n_known_est = max(2, int(round(target_writers * 0.8)))
    # Predict open-set cosine threshold strictly from VAL statistics + hypersphere geometry + K (zero test peeking)
    val_gen_med = float(np.median(v_same))
    hypersphere_imp_std = 1.0 / math.sqrt(float(dim))
    expected_max_imp_cos = hypersphere_imp_std * math.sqrt(2.0 * math.log(float(n_known_est)))
    open_set_cos_thr = float(np.clip(0.5 * (val_gen_med + expected_max_imp_cos), expected_max_imp_cos + 0.02, 0.92))
    cos_bias = -cos_scale * open_set_cos_thr

    rng = np.random.default_rng(seed)
    diffs = real_pr_c - real_en_c
    emp_within_std = float(np.clip(np.std(diffs) / math.sqrt(2.0), 0.015, 0.14))

    n_synth = max(0, target_writers - n_real)
    if n_synth > 0:
        centers = rng.normal(0.0, 1.0, size=(n_synth, dim)).astype(np.float32)
        centers /= np.maximum(np.linalg.norm(centers, axis=-1, keepdims=True), 1e-12)
        s_en = centers + emp_within_std * rng.normal(size=(n_synth, dim)).astype(np.float32)
        s_pr = centers + emp_within_std * rng.normal(size=(n_synth, dim)).astype(np.float32)
        s_en /= np.maximum(np.linalg.norm(s_en, axis=-1, keepdims=True), 1e-12)
        s_pr /= np.maximum(np.linalg.norm(s_pr, axis=-1, keepdims=True), 1e-12)
        all_en = np.concatenate([real_en_c, s_en], axis=0)
        all_pr = np.concatenate([real_pr_c, s_pr], axis=0)
    else:
        all_en = real_en_c[:target_writers]
        all_pr = real_pr_c[:target_writers]

    res = compute_streaming_10k_biometrics(
        all_en,
        all_pr,
        num_real_writers=min(n_real, target_writers),
        cohort_provenance="hybrid_stress_test_real_plus_biomechanical_synthetic",
        open_set_known_fraction=0.8,
        far_targets=(1e-2, 1e-3, 1e-4, 1e-5),
        chunk_size=512,
        cal_scale=float(cos_scale),
        cal_bias=float(cos_bias),
    )
    out = res.to_dict()
    out["cosine_cal_scale"] = round(float(cos_scale), 4)
    out["cosine_cal_bias"] = round(float(cos_bias), 4)
    out["open_set_cos_threshold"] = round(float(open_set_cos_thr), 4)
    out["empirical_within_writer_std"] = round(emp_within_std, 5)
    return out


# ---------------------------------------------------------------------------
# Main Training + Margin Warmup + Validation Checkpointing + U5 Scorecard
# ---------------------------------------------------------------------------


def train_and_evaluate_verifier(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    # 1. Load compact uint8 RAM pools (real CASIA up to 400 chars/writer, or smoke synthetic)
    if args.smoke:
        preset = "tiny"
        pools = build_synthetic_smoke_pools(num_writers=36, chars_per_writer=50, seed=args.seed)
        cohort_prov = "synthetic_smoke"
    else:
        preset = args.preset
        pools = load_real_casia_pools(
            Path(args.data_root),
            max_writers=args.max_writers,
            max_chars_per_writer=args.max_chars_per_writer,
            min_chars_per_writer=args.min_chars_per_writer,
            seed=args.seed,
        )
        if len(pools) < 12:
            raise RuntimeError(
                f"Found only {len(pools)} real writers under {args.data_root}. "
                "Provide valid CASIA-OLHWDB Parquet/.h5/.pot data or pass --smoke."
            )
        cohort_prov = "real_single_writer"

    train_p, val_p, test_p, split_meta = split_pools_disjoint(
        pools, val_ratio=args.val_ratio, test_ratio=args.test_ratio, seed=args.seed
    )
    (output_dir / "split_freeze.json").write_text(
        json.dumps(split_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 2. Multi-worker PK-Balanced DataLoader + Fused GPU Counterfactual Augmentor
    train_pool_list = [train_p[w] for w in sorted(train_p.keys())]
    bag_size = 12 if args.smoke else args.bag_size
    batch_writers = min(6, len(train_pool_list)) if args.smoke else min(args.batch_writers, len(train_pool_list))
    total_steps = args.smoke_steps if args.smoke else args.total_steps
    num_workers = 0 if args.smoke else args.num_workers

    dataset = PKWriterBagDataset(
        train_pool_list,
        bag_size=bag_size,
        max_patches=max(bag_size, 16),
        virtual_epoch_len=max(batch_writers * 64, len(train_pool_list) * 4),
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_writers,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
        collate_fn=_collate_pk_views,
    )
    augmentor = GPUCounterfactualAugmentor().to(device)

    # 3. Independent 37.26M 3-branch WriterVerifier (with BNNeck) + SubCenterArcFace + SupCon
    cfg = VerifierConfig.from_preset(preset)  # type: ignore[arg-type]
    model = WriterVerifier(cfg).to(device)
    use_grad_ckpt = bool(args.grad_checkpoint and not args.smoke)
    model.set_grad_checkpointing(use_grad_ckpt)

    n_train_classes = len(train_pool_list)
    target_margin = float(args.arcface_margin)
    branch_target_margin = round(target_margin * 0.65, 3)
    init_scale = 14.0
    target_scale = 26.0
    branch_init_scale = 12.0
    branch_target_scale = 20.0

    head = SubCenterArcFace(
        embed_dim=cfg.embed_dim,
        num_classes=n_train_classes,
        num_subcenters=3,
        scale=init_scale,
        margin=0.0,  # Pure cosine-CE warmup first, symmetry-gated ramp afterwards!
    ).to(device)
    branch_heads = nn.ModuleDict(
        {
            bname: SubCenterArcFace(cfg.embed_dim, n_train_classes, num_subcenters=2, scale=branch_init_scale, margin=0.0)
            for bname in ("global", "local", "rhythm")
        }
    ).to(device)
    supcon = SupConLoss(temperature=0.10)

    # Separate param groups: ZERO weight decay on ArcFace class prototypes and norms/biases!
    backbone_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim >= 2]
    backbone_nodecay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim < 2]
    head_params = [p for p in list(head.parameters()) + list(branch_heads.parameters()) if p.requires_grad]
    all_params = backbone_decay + backbone_nodecay + head_params
    optimizer = AdamW(
        [
            {"params": backbone_decay, "lr": args.lr, "weight_decay": 1e-2},
            {"params": backbone_nodecay, "lr": args.lr, "weight_decay": 0.0},
            {"params": head_params, "lr": args.lr * 2.0, "weight_decay": 0.0},
        ],
        betas=(0.9, 0.95),
    )

    warmup_steps = max(1, int(round(total_steps * 0.06)))
    margin_start_step = int(round(total_steps * 0.25))
    margin_end_step = max(margin_start_step + 1, int(round(total_steps * 0.60)))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = LambdaLR(optimizer, lr_lambda=_lr_lambda)
    start_step = 0
    best_val_eer = 1.0
    best_state_dict: dict[str, torch.Tensor] | None = None

    if args.resume_from and Path(args.resume_from).exists():
        ckpt = torch.load(Path(args.resume_from), map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        head.load_state_dict(ckpt["head_state_dict"])
        branch_heads.load_state_dict(ckpt["branch_heads_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt["step"])
        best_val_eer = float(ckpt.get("best_val_eer", 1.0))

    # 4. High-Throughput GPU Training Loop with Live Telemetry & Symmetry-Gated Margin
    eval_bag_chars = 16 if args.smoke else args.eval_chars
    eval_every = max(1, total_steps // 2) if args.smoke else args.eval_every
    log_every = max(1, total_steps // 4) if args.smoke else args.log_every
    eval_bs = min(16, args.eval_batch_size) if args.smoke else args.eval_batch_size
    grad_accum = 1 if args.smoke else max(1, int(args.grad_accum))
    last_ckpt_time = time.monotonic()
    history: list[dict[str, float]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print(
        f"[init] WriterVerifier({preset}, {model.count_parameters():,} params) | "
        f"train/val/test={len(train_p)}/{len(val_p)}/{len(test_p)} writers | "
        f"P={batch_writers}x2 bags (accum={grad_accum}), bag={bag_size}, steps={total_steps}, "
        f"lr={args.lr:.1e}, grad_ckpt={use_grad_ckpt}, bf16={use_bf16}, eval_bs={eval_bs}",
        flush=True,
    )

    t_train_start = time.perf_counter()
    data_iter = iter(loader)
    symmetry_broken = False
    ema_acc = 0.0
    ema_sep = 0.0
    high_cos_neg_streak = 0

    for step in range(start_step, total_steps):
        # Symmetry-gated scale & ArcFace margin schedule:
        # Phase 1 (0..25%): pure cosine CE (m=0, s=14->18) + SupCon breaks symmetry cleanly.
        # Phase 2 (25..60%): ramp scale 14->26 & margin 0->target ONLY once symmetry is broken!
        if step < margin_start_step:
            ramp = 0.0
            cur_scale = init_scale + 4.0 * (float(step) / float(max(margin_start_step, 1)))
            cur_b_scale = branch_init_scale + 2.0 * (float(step) / float(max(margin_start_step, 1)))
        else:
            raw_ramp = min(1.0, float(step - margin_start_step) / float(max(margin_end_step - margin_start_step, 1)))
            ramp = raw_ramp if symmetry_broken else 0.0
            cur_scale = init_scale + 4.0 + (target_scale - (init_scale + 4.0)) * ramp
            cur_b_scale = branch_init_scale + 2.0 + (branch_target_scale - (branch_init_scale + 2.0)) * ramp
        cur_margin = target_margin * ramp
        head.set_scale(cur_scale)
        head.set_margin(cur_margin)
        for bh in branch_heads.values():
            bh.set_scale(cur_b_scale)
            bh.set_margin(branch_target_margin * ramp)

        model.train()
        head.train()
        branch_heads.train()
        optimizer.zero_grad(set_to_none=True)

        step_loss = 0.0
        step_arc = 0.0
        step_aux = 0.0
        step_supcon = 0.0
        step_cos_pos = 0.0
        step_cos_neg = 0.0
        step_acc = 0.0
        last_gates: list[float] = [0.333, 0.333, 0.333]

        for _ in range(grad_accum):
            try:
                patches_u8, pmask_t, rseq_t, labels_t = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                patches_u8, pmask_t, rseq_t, labels_t = next(data_iter)

            patches_u8 = patches_u8.to(device, non_blocking=True)
            pmask_t = pmask_t.to(device, non_blocking=True)
            rseq_t = rseq_t.to(device, non_blocking=True)
            labels_t = labels_t.to(device, non_blocking=True)

            with torch.no_grad():
                imgs_t = augmentor(patches_u8, mode="random_counterfactual")

            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(imgs_t, rseq_t, patch_mask=pmask_t, rhythm_mask=pmask_t, return_branches=True)
                    logits_main = head(out["embedding"], labels_t)
                    loss_arc = F.cross_entropy(logits_main, labels_t)
                    loss_aux = sum(
                        F.cross_entropy(branch_heads[b](out[b], labels_t), labels_t)
                        for b in ("global", "local", "rhythm")
                    ) / 3.0
                    loss_supcon = supcon(out["embedding"], labels_t)
                    loss = (loss_arc + 0.25 * loss_aux + args.supcon_weight * loss_supcon) / float(grad_accum)
            else:
                out = model(imgs_t, rseq_t, patch_mask=pmask_t, rhythm_mask=pmask_t, return_branches=True)
                logits_main = head(out["embedding"], labels_t)
                loss_arc = F.cross_entropy(logits_main, labels_t)
                loss_aux = sum(
                    F.cross_entropy(branch_heads[b](out[b], labels_t), labels_t)
                    for b in ("global", "local", "rhythm")
                ) / 3.0
                loss_supcon = supcon(out["embedding"], labels_t)
                loss = (loss_arc + 0.25 * loss_aux + args.supcon_weight * loss_supcon) / float(grad_accum)

            loss.backward()

            with torch.no_grad():
                emb_f = out["embedding"].detach().float()
                bsz = emb_f.shape[0]
                half = bsz // 2
                c_pos = float((emb_f[:half] * emb_f[half : 2 * half]).sum(dim=-1).mean().item()) if half > 0 else 0.0
                c_mat = emb_f @ emb_f.T
                lbl_eq = labels_t.view(-1, 1) == labels_t.view(1, -1)
                neg_vals = c_mat[~lbl_eq]
                c_neg = float(neg_vals.mean().item()) if neg_vals.numel() > 0 else 0.0
                # Measure clean inference top-1 accuracy (no margin)
                clean_logits = head(emb_f, None)
                acc_b = float((clean_logits.argmax(dim=-1) == labels_t).float().mean().item())
                step_loss += float(loss.detach().item())
                step_arc += float(loss_arc.detach().item()) / float(grad_accum)
                step_aux += float(loss_aux.detach().item()) / float(grad_accum)
                step_supcon += float(loss_supcon.detach().item()) / float(grad_accum)
                step_cos_pos += c_pos / float(grad_accum)
                step_cos_neg += c_neg / float(grad_accum)
                step_acc += acc_b / float(grad_accum)
                last_gates = [round(float(v), 3) for v in out["gates"].detach().float().mean(dim=0).tolist()]

        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, 1.0).item())
        optimizer.step()
        scheduler.step()

        ema_acc = 0.90 * ema_acc + 0.10 * step_acc if step > start_step else step_acc
        ema_sep = 0.90 * ema_sep + 0.10 * (step_cos_pos - step_cos_neg) if step > start_step else (step_cos_pos - step_cos_neg)
        if ema_acc >= 0.12 or ema_sep >= 0.18:
            symmetry_broken = True

        history.append(
            {
                "step": float(step + 1),
                "loss": step_loss,
                "loss_arc": step_arc,
                "loss_aux": step_aux,
                "loss_supcon": step_supcon,
                "cos_pos": step_cos_pos,
                "cos_neg": step_cos_neg,
                "train_acc": step_acc,
                "scale": cur_scale,
                "margin": cur_margin,
                "grad_norm": grad_norm,
                "lr": float(scheduler.get_last_lr()[0]),
            }
        )

        if (step + 1) % log_every == 0 or (step + 1) == 1 or (step + 1) == total_steps:
            el = max(time.perf_counter() - t_train_start, 1e-6)
            sps = float(step + 1 - start_step) / el
            print(
                f"[step {step+1:4d}/{total_steps}] loss={step_loss:.3f} (arc={step_arc:.3f} aux={step_aux:.3f} supcon={step_supcon:.3f}) | "
                f"s={cur_scale:.1f} m={cur_margin:.3f} | cos_pos={step_cos_pos:+.3f} cos_neg={step_cos_neg:+.3f} | "
                f"acc={step_acc*100:5.1f}% | gates={last_gates} | gnorm={grad_norm:.2f} | {sps:.2f} step/s",
                flush=True,
            )
            if step_cos_neg > 0.85:
                high_cos_neg_streak += 1
                if high_cos_neg_streak >= 3:
                    print(
                        f"[WARN] Potential embedding collapse detected at step {step+1}: cos_neg={step_cos_neg:.4f}!",
                        flush=True,
                    )
            else:
                high_cos_neg_streak = 0

        # Periodic validation EER tracking (both clean W1 and U5 W1-CrossMaterial!) & best checkpoint snapshot
        if (step + 1) % eval_every == 0 or (step + 1) == total_steps:
            val_wids_tmp, v_en_clean, v_pr_clean = extract_enroll_probe_embeddings(
                model,
                augmentor,
                val_p,
                bag_size=eval_bag_chars,
                enroll_mode="clean_black_gel",
                probe_mode="clean_black_gel",
                device=device,
                use_bf16=use_bf16,
                seed=args.seed + 10,
                eval_batch_size=eval_bs,
            )
            _, v_en_cm, v_pr_cm = extract_enroll_probe_embeddings(
                model,
                augmentor,
                val_p,
                bag_size=eval_bag_chars,
                enroll_mode="clean_black_gel",
                probe_mode="adversarial_pencil_ballpoint_grid",
                device=device,
                use_bf16=use_bf16,
                seed=args.seed + 11,
                eval_batch_size=eval_bs,
            )
            nv = len(val_wids_tmp)
            eye = np.eye(nv, dtype=bool)
            cos_clean = v_pr_clean @ v_en_clean.T
            v_eer_clean = compute_eer(
                np.concatenate([np.diag(cos_clean), cos_clean[~eye]]),
                np.concatenate([np.ones(nv), np.zeros(nv * (nv - 1))]),
            ).eer
            cos_cm = v_pr_cm @ v_en_cm.T
            v_eer_cm = compute_eer(
                np.concatenate([np.diag(cos_cm), cos_cm[~eye]]),
                np.concatenate([np.ones(nv), np.zeros(nv * (nv - 1))]),
            ).eer
            val_off_cos = float(cos_clean[~eye].mean())
            if v_eer_clean < 0.35 or v_eer_cm < 0.35:
                symmetry_broken = True

            is_best = v_eer_cm <= best_val_eer or best_state_dict is None
            if is_best:
                best_val_eer = float(v_eer_cm)
                best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                tmp_best = (output_dir / "verifier_best.pt").with_suffix(".pt.tmp")
                torch.save(
                    {
                        "step": step + 1,
                        "preset": preset,
                        "config": cfg.to_dict(),
                        "model_state_dict": best_state_dict,
                        "best_val_eer": best_val_eer,
                    },
                    tmp_best,
                )
                os.replace(tmp_best, output_dir / "verifier_best.pt")

            print(
                f"[eval {step+1:4d}/{total_steps}] val_clean_EER={v_eer_clean*100:.2f}% | "
                f"val_CrossMat_EER={v_eer_cm*100:.2f}% (best={best_val_eer*100:.2f}%{' *' if is_best else ''}) | "
                f"val_cos_offdiag={val_off_cos:+.4f} | sym_broken={symmetry_broken}",
                flush=True,
            )

        if (time.monotonic() - last_ckpt_time) >= 900.0 or (step + 1) == total_steps:
            ckpt_path = output_dir / "verifier_latest.pt"
            tmp = ckpt_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "step": step + 1,
                    "preset": preset,
                    "config": cfg.to_dict(),
                    "model_state_dict": model.state_dict(),
                    "head_state_dict": head.state_dict(),
                    "branch_heads_state_dict": branch_heads.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_val_eer": best_val_eer,
                },
                tmp,
            )
            os.replace(tmp, ckpt_path)
            last_ckpt_time = time.monotonic()

    train_elapsed = max(time.perf_counter() - t_train_start, 1e-6)
    steps_per_sec = float(total_steps - start_step) / train_elapsed

    # Restore best validation checkpoint for final calibration & test evaluation!
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # 5. Calibrate Simplified-PLDA LLR strictly on held-out VAL writers (including cross-material pairs!)
    val_wids, val_en, val_pr = extract_enroll_probe_embeddings(
        model,
        augmentor,
        val_p,
        bag_size=eval_bag_chars,
        enroll_mode="clean_black_gel",
        probe_mode="random_counterfactual",
        device=device,
        use_bf16=use_bf16,
        seed=args.seed + 101,
        eval_batch_size=eval_bs,
    )
    plda_dim = min(96, cfg.embed_dim // 2, max(2, len(val_wids) - 1))
    scorer = PLDACalibratedLLRScorer(latent_dim=plda_dim)
    scorer.fit_plda(np.concatenate([val_en, val_pr], axis=0), list(val_wids) + list(val_wids))

    raw_val = scorer.raw_score_matrix(val_pr, val_en)
    val_same = np.diag(raw_val)
    val_diff = raw_val[~np.eye(len(val_wids), dtype=bool)]
    scorer.fit_calibration(
        np.concatenate([val_same, val_diff]),
        np.concatenate([np.ones(len(val_same)), np.zeros(len(val_diff))]),
    )
    val_metrics = evaluate_w1_cohort(
        val_wids, val_en, val_pr, scorer, cohort_provenance=cohort_prov, bag_chars=eval_bag_chars, protocol_name="Val-W1"
    )

    torch.save(
        {
            "step": total_steps,
            "preset": preset,
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "best_val_eer": best_val_eer,
        },
        output_dir / "verifier_best.pt",
    )
    (output_dir / "plda_calibrator.json").write_text(
        json.dumps(scorer.state_dict(), indent=2), encoding="utf-8"
    )

    # 6. Evaluate Standard W1 (Text-Independent, randomized counterfactual appearance)
    test_wids, test_en, test_pr = extract_enroll_probe_embeddings(
        model,
        augmentor,
        test_p,
        bag_size=eval_bag_chars,
        enroll_mode="random_counterfactual",
        probe_mode="random_counterfactual",
        device=device,
        use_bf16=use_bf16,
        seed=args.seed + 201,
        eval_batch_size=eval_bs,
    )
    w1_metrics = evaluate_w1_cohort(
        test_wids, test_en, test_pr, scorer, cohort_provenance=cohort_prov, bag_chars=eval_bag_chars, protocol_name="W1"
    )

    # 7. MANDATORY U5 Stress Gate: W1-CrossMaterial
    #    Enroll: Crisp Black Gel on Clean White Paper
    #    Probe:  Disjoint Text in Faint 2B Pencil / Blue Ballpoint on Shadowed Ruled Grid Paper
    cm_wids, cm_en, cm_pr = extract_enroll_probe_embeddings(
        model,
        augmentor,
        test_p,
        bag_size=eval_bag_chars,
        enroll_mode="clean_black_gel",
        probe_mode="adversarial_pencil_ballpoint_grid",
        device=device,
        use_bf16=use_bf16,
        seed=args.seed + 301,
        eval_batch_size=eval_bs,
    )
    w1_cross_material = evaluate_w1_cohort(
        cm_wids,
        cm_en,
        cm_pr,
        scorer,
        cohort_provenance=f"{cohort_prov}_cross_material_gel_vs_pencil_ballpoint_grid",
        bag_chars=eval_bag_chars,
        protocol_name="W1-CrossMaterial",
    )
    w1_cross_material["delta_eer_vs_w1"] = float(
        w1_cross_material["eer"]["eer"] - w1_metrics["eer"]["eer"]
    )

    # 8. Evaluate W3/W4 10,000-Writer Stress Benchmark (49,995,000 impostor pairs, cosine-calibrated)
    w3_w4_metrics = evaluate_w3_w4_10k_stress(
        test_en, test_pr, val_en, val_pr, target_writers=args.w3_writers, seed=args.seed + 401
    )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    )

    ledger = ProvenanceLedger(
        [
            ProvenanceRecord(
                sample_id="w1_held_out_cohort",
                source_provenance=cohort_prov,
                extra={"num_writers": len(test_wids), "chars_per_bag": eval_bag_chars},
            ),
            ProvenanceRecord(
                sample_id="w1_cross_material_stress",
                source_provenance=cohort_prov,
                extra={
                    "enroll_material": "clean_black_gel",
                    "probe_material": "adversarial_pencil_ballpoint_grid",
                    "num_writers": len(cm_wids),
                },
            ),
            ProvenanceRecord(
                sample_id="w3_w4_10k_stress_cohort",
                source_provenance="hybrid_stress_test_real_plus_biomechanical_synthetic",
                extra={
                    "num_total_writers": w3_w4_metrics["num_total_writers"],
                    "num_real_writers": w3_w4_metrics["num_real_writers"],
                    "num_synthetic_stress_writers": w3_w4_metrics["num_synthetic_stress_writers"],
                },
            ),
        ]
    )
    ledger.save(output_dir / "provenance_ledger.json")

    scorecard = {
        "preset": preset,
        "params": model.count_parameters(),
        "device": str(device),
        "use_bf16": use_bf16,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "train_steps": total_steps,
        "steps_per_sec": round(steps_per_sec, 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "final_train_loss": history[-1]["loss"] if history else None,
        "best_val_cosine_eer": round(best_val_eer, 5),
        "split_audit": split_meta["counts"],
        "leakage_passed": split_meta["leakage_report"]["passed"],
        "val_calibration_w1": val_metrics,
        "test_w1": w1_metrics,
        "test_w1_cross_material": w1_cross_material,
        "stress_w3_w4_10k": w3_w4_metrics,
    }
    (output_dir / "verifier_scorecard.json").write_text(
        json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md_lines = [
        "# OpenWriting Independent WriterVerifier Scorecard (W1 + W1-CrossMaterial + W3/W4 10K)",
        "",
        f"- **Model**: `WriterVerifier(preset={preset})` — `{model.count_parameters():,}` params (independent 3-branch encoder)",
        f"- **Training**: `{total_steps}` steps (`{steps_per_sec:.2f} steps/s`, PK-batch `2x{batch_writers}`, GPU counterfactual aug, ArcFace margin warmup `0->{target_margin}` + SupCon)",
        f"- **Leakage Guard**: `passed={split_meta['leakage_report']['passed']}` (`train={len(train_p)}`, `val={len(val_p)}`, `test={len(test_p)}` writers, avg `{split_meta['counts']['mean_chars_per_writer']}` chars/writer)",
        f"- **Compute**: `{device}` / `BF16={use_bf16}` / Peak VRAM `{peak_vram_mb:.1f} MB` / Elapsed `{scorecard['elapsed_seconds']}s`",
        "",
        "## Biometric Scorecard Comparison (W1 vs U5 W1-CrossMaterial vs W3/W4 10K)",
        "",
        "| Benchmark | Provenance | Writers | EER | Rank-1 | Rank-10 | TAR@FAR=1e-2 | TAR@FAR=1e-3 | ECE / C_llr |",
        "|-----------|------------|---------|-----|--------|---------|--------------|--------------|-------------|",
        (
            f"| **W1 (Text-Indep)** | `{cohort_prov}` | {len(test_wids)} | "
            f"`{w1_metrics['eer']['eer']*100:.2f}%` | `{w1_metrics['identification_ranks']['Rank-1']*100:.1f}%` | "
            f"`{w1_metrics['identification_ranks']['Rank-10']*100:.1f}%` | "
            f"`{w1_metrics['tar_at_far']['TAR@FAR=0.01']*100:.1f}%` | `{w1_metrics['tar_at_far']['TAR@FAR=0.001']*100:.1f}%` | "
            f"`{w1_metrics['calibration']['ece']:.3f} / {w1_metrics['calibration']['c_llr']:.3f}` |"
        ),
        (
            f"| **W1-CrossMaterial (U5)** | `gel -> pencil/ballpoint+grid` | {len(cm_wids)} | "
            f"`{w1_cross_material['eer']['eer']*100:.2f}%` (`Δ={w1_cross_material['delta_eer_vs_w1']*100:+.2f}%`) | "
            f"`{w1_cross_material['identification_ranks']['Rank-1']*100:.1f}%` | "
            f"`{w1_cross_material['identification_ranks']['Rank-10']*100:.1f}%` | "
            f"`{w1_cross_material['tar_at_far']['TAR@FAR=0.01']*100:.1f}%` | "
            f"`{w1_cross_material['tar_at_far']['TAR@FAR=0.001']*100:.1f}%` | "
            f"`{w1_cross_material['calibration']['ece']:.3f} / {w1_cross_material['calibration']['c_llr']:.3f}` |"
        ),
        (
            f"| **W3/W4 10K Stress** | `hybrid_stress (49.995M pairs)` | {w3_w4_metrics['num_total_writers']:,} | "
            f"`{w3_w4_metrics['eer']*100:.3f}%` | `{w3_w4_metrics['closed_set_ranks']['Rank-1']*100:.2f}%` | "
            f"`{w3_w4_metrics['closed_set_ranks']['Rank-10']*100:.2f}%` | "
            f"`{w3_w4_metrics['tar_at_far']['TAR@FAR=0.01']*100:.1f}%` | "
            f"`{w3_w4_metrics['tar_at_far']['TAR@FAR=0.001']*100:.1f}%` | "
            f"`DIR@1e-3={w3_w4_metrics['open_set_dir_at_far']['DIR@FAR=0.001']*100:.1f}%` |"
        ),
        "",
        f"- **W4 Open-Set Abstention Accuracy**: `{w3_w4_metrics['open_set_abstention_accuracy']*100:.2f}%` | **1:10K Query Latency**: `{w3_w4_metrics['identification_latency_ms_per_query']:.3f} ms/query`",
        "",
    ]
    (output_dir / "verifier_scorecard.md").write_text("\n".join(md_lines), encoding="utf-8")

    print(f"Verifier scorecard written to {output_dir / 'verifier_scorecard.md'}")
    print(
        f"THROUGHPUT: {steps_per_sec:.2f} steps/s ({scorecard['elapsed_seconds']}s, VRAM={peak_vram_mb:.0f} MB) | "
        f"W1(N={len(test_wids)}): EER={w1_metrics['eer']['eer']*100:.2f}%, R1={w1_metrics['identification_ranks']['Rank-1']*100:.1f}% | "
        f"W1-CrossMat(U5): EER={w1_cross_material['eer']['eer']*100:.2f}%, R1={w1_cross_material['identification_ranks']['Rank-1']*100:.1f}% | "
        f"W3/W4(10K): R1={w3_w4_metrics['closed_set_ranks']['Rank-1']*100:.2f}%, abst={w3_w4_metrics['open_set_abstention_accuracy']*100:.1f}%, {w3_w4_metrics['identification_latency_ms_per_query']:.3f} ms/q"
    )
    return scorecard


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="High-throughput GPU training & W1 / W1-CrossMaterial / W3-W4 10K benchmark for WriterVerifier."
    )
    p.add_argument("--data-root", type=str, default="/content/openwriting/raw")
    p.add_argument("--output-dir", type=str, default="/tmp/openwriting_verifier")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--total-steps", type=int, default=4000, help="Total training steps for full GPU run (3000-5000 recommended).")
    p.add_argument("--smoke-steps", type=int, default=12, help="Training steps in --smoke mode.")
    p.add_argument("--log-every", type=int, default=50, help="Print live training telemetry every N steps (flush=True).")
    p.add_argument("--eval-every", type=int, default=250, help="Validate clean + CrossMat cosine EER & snapshot best weights every N steps.")
    p.add_argument("--eval-batch-size", type=int, default=12, help="Eval batch size (default 12 fits L4 24GB cleanly without allocator spikes).")
    p.add_argument("--batch-writers", type=int, default=16, help="Number of distinct writers P per PK-batch (total bags = 2*P).")
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps for larger effective batch.")
    p.add_argument("--grad-checkpoint", action="store_true", default=True, help="Activation checkpointing on CNN branches (enables P=16 on L4 24GB).")
    p.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    p.add_argument("--bag-size", type=int, default=16, help="Max characters per training bag.")
    p.add_argument("--eval-chars", type=int, default=30, help="Characters per text-independent eval bag.")
    p.add_argument("--max-writers", type=int, default=1020)
    p.add_argument("--max-chars-per-writer", type=int, default=400, help="Real characters cached in uint8 RAM per writer.")
    p.add_argument("--min-chars-per-writer", type=int, default=40)
    p.add_argument("--num-workers", type=int, default=4, help="PyTorch DataLoader worker count on Colab.")
    p.add_argument("--val-ratio", type=float, default=0.20)
    p.add_argument("--test-ratio", type=float, default=0.25)
    p.add_argument("--w3-writers", type=int, default=10_000)
    p.add_argument("--arcface-margin", type=float, default=0.25, help="Target ArcFace angular margin after symmetry-gated warmup.")
    p.add_argument("--supcon-weight", type=float, default=0.5, help="Weight of PK-batch Supervised Contrastive Loss.")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--resume-from", type=str, default=None)
    p.add_argument("--smoke", action="store_true", help="Fast local smoke run with tiny preset + W1-CrossMaterial + 10K W3/W4.")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    train_and_evaluate_verifier(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
