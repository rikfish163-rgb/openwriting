"""Material-invariant Reference Encoder for OpenWriting enrollment.

Encodes a padded ``ReferenceBatch`` into ``GestureEvidence`` and ``WriterPosterior``
via the 96x32 ``MotorDictionary``. Supports ``tiny``, ``small``, and ``full``
(~27M parameter) width presets.

Architectural invariants:
- Material invariance: conditions strictly on geometric channels
  (``handwriting``, ``occlusion``, ``skeleton``, ``box_xyxy``, ``line_id``,
  ``content_id``, ``line_features``) and NEVER reads raw ``rgb`` ink color.
- Padding invariance: uses GroupNorm/LayerNorm (zero BatchNorm), sanitizes
  invalid slots before every layer, computes box normalization strictly over
  valid patches, and masks attention so ``valid=False`` slots have exact zero
  influence.
- Unknown content handling: ``content_id == -1`` maps cleanly to a learned
  unknown embedding without index errors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from openwriting.contracts import GestureEvidence, ReferenceBatch, WriterPosterior
from openwriting.enrollment.motor_dictionary import (
    CONSTRAINT_STYLE_DIM,
    GESTURE_DIM,
    GLOBAL_DIM,
    NUM_GESTURE_FAMILIES,
    RHYTHM_DIM,
    MotorDictionary,
    _as_tensor,
)
from openwriting.enrollment.preprocess import (
    LINE_FEATURE_DIM,
    MAX_LINES,
    compute_soft_skeleton,
    extract_writer_biometrics,
    fuse_biometrics_into_style_vectors,
)


@dataclass(frozen=True)
class ReferenceEncoderConfig:
    """Architecture width configuration for ``ReferenceEncoder``."""

    backbone_dims: Tuple[int, int, int, int] = (96, 192, 384, 512)
    backbone_blocks: Tuple[int, int, int, int] = (2, 2, 3, 2)
    d_model: int = 512
    num_heads: int = 8
    context_layers: int = 2
    ffn_mult: float = 3.0
    gesture_queries_per_patch: int = 4
    content_vocab_size: int = 4096
    dropout: float = 0.0


REFERENCE_ENCODER_PRESETS: Dict[str, ReferenceEncoderConfig] = {
    "tiny": ReferenceEncoderConfig(
        backbone_dims=(24, 40, 64, 96),
        backbone_blocks=(1, 1, 1, 1),
        d_model=128,
        num_heads=4,
        context_layers=1,
        ffn_mult=2.0,
        gesture_queries_per_patch=4,
        content_vocab_size=1024,
        dropout=0.0,
    ),
    "small": ReferenceEncoderConfig(
        backbone_dims=(48, 96, 192, 256),
        backbone_blocks=(1, 2, 2, 1),
        d_model=256,
        num_heads=8,
        context_layers=2,
        ffn_mult=2.5,
        gesture_queries_per_patch=4,
        content_vocab_size=2048,
        dropout=0.0,
    ),
    # Full ~27M-budget preset for Colab A100 training.
    "full": ReferenceEncoderConfig(
        backbone_dims=(96, 192, 352, 512),
        backbone_blocks=(2, 2, 3, 2),
        d_model=512,
        num_heads=8,
        context_layers=2,
        ffn_mult=2.75,
        gesture_queries_per_patch=4,
        content_vocab_size=4096,
        dropout=0.0,
    ),
}


def _gn(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    g = min(max_groups, channels)
    while channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, channels)


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = _gn(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _gn(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return F.silu(out + self.skip(x))


class DirectionalHighFreqBranch(nn.Module):
    """Multi-orientation Sobel/Gabor + Laplacian high-frequency geometric edge branch.

    Consumes ONLY material-invariant ``handwriting`` (never ``rgb``), extracting 10
    zero-mean directional & high-frequency orientation response maps (Sobel mag/|gx|/|gy|,
    Laplacian corner/hook energy, and 6 oriented Gabor wavelets at 0°–150°) and encoding
    them into ``[B*N, out_dim, 6, 6]`` spatial tokens with strict GroupNorm padding invariance.
    """

    def __init__(self, out_dim: int = 128) -> None:
        super().__init__()
        self.out_dim = out_dim

        # Fixed analytical 3x3 Sobel + Laplacian bank (zero-mean -> exact 0 on blank/padded patches).
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 4.0
        sobel_y = sobel_x.T.clone()
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
        self.register_buffer("k_sobel_lap", torch.stack([sobel_x, sobel_y, lap], dim=0).unsqueeze(1))

        # Fixed 6-orientation 7x7 real Gabor bank (0, 30, 60, 90, 120, 150 deg), zero-mean L1-normalized.
        coords = torch.arange(-3, 4, dtype=torch.float32)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        sigma = 1.6
        lambd = 4.2
        gamma = 0.65
        gabors = []
        for idx in range(6):
            theta = idx * (math.pi / 6.0)
            x_th = xx * math.cos(theta) + yy * math.sin(theta)
            y_th = -xx * math.sin(theta) + yy * math.cos(theta)
            g = torch.exp(-0.5 * (x_th**2 + (gamma * y_th) ** 2) / (sigma**2)) * torch.cos(
                2.0 * math.pi * x_th / lambd
            )
            g = g - g.mean()
            g = g / (g.abs().sum().clamp(min=1e-6))
            gabors.append(g)
        self.register_buffer("k_gabor", torch.stack(gabors, dim=0).unsqueeze(1))  # [6, 1, 7, 7]

        c1 = max(16, out_dim // 4)
        c2 = max(32, out_dim // 2)
        c3 = max(48, (out_dim * 3) // 4)
        self.encoder = nn.Sequential(
            nn.Conv2d(10, c1, kernel_size=3, stride=2, padding=1, bias=False),  # 96 -> 48
            _gn(c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),  # 48 -> 24
            _gn(c2),
            nn.SiLU(),
            nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),  # 24 -> 12
            _gn(c3),
            nn.SiLU(),
            nn.Conv2d(c3, out_dim, kernel_size=3, stride=2, padding=1, bias=False),  # 12 -> 6
            _gn(out_dim),
            nn.SiLU(),
        )

    def extract_raw_maps(self, hw: torch.Tensor) -> torch.Tensor:
        """Compute 10 directional/high-frequency maps ``[BN, 10, H, W]`` from ``hw [BN, 1, H, W]``."""
        k_sl = self.k_sobel_lap.to(device=hw.device, dtype=hw.dtype)
        k_gb = self.k_gabor.to(device=hw.device, dtype=hw.dtype)
        sl = F.conv2d(F.pad(hw, (1, 1, 1, 1), mode="constant", value=0.0), k_sl)
        gx, gy, lap = sl[:, 0:1], sl[:, 1:2], sl[:, 2:3]
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8) - 1e-4
        mag = mag.clamp(min=0.0)
        gabor_resp = F.conv2d(F.pad(hw, (3, 3, 3, 3), mode="constant", value=0.0), k_gb).abs()
        return torch.cat([mag, gx.abs(), gy.abs(), lap.abs(), gabor_resp], dim=1)

    def forward(self, hw: torch.Tensor) -> torch.Tensor:
        raw = self.extract_raw_maps(hw)
        return self.encoder(raw)


def apply_drop_segment(
    handwriting: torch.Tensor,
    occlusion: torch.Tensor,
    skeleton: torch.Tensor,
    valid: torch.Tensor,
    *,
    drop_prob: float = 0.5,
    max_blocks: int = 3,
    patch_drop_prob: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU-native DropSegment stroke/fragment & sparse-patch masking.

    Simulates partial stroke occlusions (e.g., ruling-line crossings or missing fragments
    in 20-char casual samples) strictly during training while preserving at least one
    valid patch per batch item when available.
    """
    if drop_prob <= 0.0 and patch_drop_prob <= 0.0:
        return handwriting, occlusion, skeleton, valid

    b, n, _, h, w = handwriting.shape
    device, dtype = handwriting.device, handwriting.dtype
    out_valid = valid

    # Optional sparse patch dropout (never drops the last valid patch in a batch item).
    if patch_drop_prob > 0.0 and n > 1:
        keep_rand = torch.rand(b, n, device=device) >= patch_drop_prob
        cand_valid = valid & keep_rand
        # Preserve original valid mask for any batch item where all patches would be dropped.
        has_kept = cand_valid.any(dim=1, keepdim=True)
        out_valid = torch.where(has_kept, cand_valid, valid)

    if drop_prob <= 0.0 or max_blocks <= 0 or n == 0:
        v_img = out_valid[:, :, None, None, None]
        return (
            torch.where(v_img, handwriting, torch.zeros_like(handwriting)),
            torch.where(v_img, occlusion, torch.zeros_like(occlusion)),
            torch.where(v_img, skeleton, torch.zeros_like(skeleton)),
            out_valid,
        )

    # Vectorized cutout blocks + ruling-like thin band cuts per patch.
    apply_patch = (torch.rand(b, n, device=device) < drop_prob) & out_valid  # [B, N]
    ys = torch.arange(h, device=device, dtype=torch.float32).view(1, 1, 1, h, 1)
    xs = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, 1, w)

    cut_union = torch.zeros(b, n, 1, h, w, device=device, dtype=dtype)
    for bi_idx in range(max_blocks):
        # Mix square fragment cuts and elongated ruling-band cuts.
        is_band = (bi_idx == max_blocks - 1)
        if is_band:
            bh = torch.empty(b, n, 1, 1, 1, device=device).uniform_(3.0, 9.0)
            bw = torch.empty(b, n, 1, 1, 1, device=device).uniform_(w * 0.45, w * 0.95)
        else:
            bh = torch.empty(b, n, 1, 1, 1, device=device).uniform_(h * 0.12, h * 0.30)
            bw = torch.empty(b, n, 1, 1, 1, device=device).uniform_(w * 0.12, w * 0.30)
        cy = torch.empty(b, n, 1, 1, 1, device=device).uniform_(h * 0.15, h * 0.85)
        cx = torch.empty(b, n, 1, 1, 1, device=device).uniform_(w * 0.15, w * 0.85)
        active = (torch.rand(b, n, 1, 1, 1, device=device) < 0.70).to(dtype)
        in_y = (ys >= (cy - 0.5 * bh)) & (ys <= (cy + 0.5 * bh))
        in_x = (xs >= (cx - 0.5 * bw)) & (xs <= (cx + 0.5 * bw))
        block = (in_y & in_x).to(dtype) * active
        cut_union = torch.maximum(cut_union, block)

    cut_mask = cut_union * apply_patch[:, :, None, None, None].to(dtype)
    # Attenuate stroke probability inside cut regions and reflect occlusion realistically.
    atten = torch.empty(b, n, 1, 1, 1, device=device, dtype=dtype).uniform_(0.0, 0.20)
    hw_out = handwriting * (1.0 - cut_mask * (1.0 - atten))
    skel_out = skeleton * (1.0 - cut_mask * (1.0 - atten))
    occ_out = torch.maximum(occlusion, (0.75 * cut_mask).to(dtype)).clamp(0.0, 1.0)

    v_img = out_valid[:, :, None, None, None]
    return (
        torch.where(v_img, hw_out, torch.zeros_like(hw_out)),
        torch.where(v_img, occ_out, torch.zeros_like(occ_out)),
        torch.where(v_img, skel_out, torch.zeros_like(skel_out)),
        out_valid,
    )


class PatchGeometryBackbone(nn.Module):
    """Per-patch GroupNorm ResNet mapping ``[B*N, 3, 96, 96]`` -> ``[B*N, C, 6, 6]``."""

    def __init__(
        self,
        dims: Tuple[int, int, int, int],
        blocks: Tuple[int, int, int, int],
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = dims
        self.stem = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=3, stride=2, padding=1, bias=False),  # 96 -> 48
            _gn(c0),
            nn.SiLU(),
        )
        self.stage1 = self._make_stage(c0, c0, blocks[0], stride=1)  # 48
        self.stage2 = self._make_stage(c0, c1, blocks[1], stride=2)  # 24
        self.stage3 = self._make_stage(c1, c2, blocks[2], stride=2)  # 12
        self.stage4 = self._make_stage(c2, c3, blocks[3], stride=2)  # 6
        self.out_dim = c3

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, num_blocks: int, stride: int) -> nn.Sequential:
        layers = [_ResBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(_ResBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return x


class MaskedTransformerBlock(nn.Module):
    """Pre-norm Transformer block strictly invariant to masked padded tokens."""

    def __init__(self, d_model: int, num_heads: int, ffn_mult: float = 3.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        if self.head_dim * num_heads != d_model:
            raise ValueError(f"d_model={d_model} must be divisible by num_heads={num_heads}")

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        ffn_dim = int(round(d_model * ffn_mult))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Apply masked self-attention on ``x [B, T, D]`` with boolean ``valid [B, T]``."""
        b, t, d = x.shape
        if t == 0:
            return x

        valid_mask = valid.unsqueeze(-1)  # [B, T, 1]
        h = self.norm1(torch.where(valid_mask, x, torch.zeros_like(x)))
        qkv = self.qkv(h).reshape(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  # each [B, T, H, Dh]
        q = q.transpose(1, 2)  # [B, H, T, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)  # [B, H, T, T]
        key_valid = valid[:, None, None, :]  # [B, 1, 1, T]
        any_valid = valid.any(dim=-1)[:, None, None, None]  # [B, 1, 1, 1]
        # Replace masked logits with large negative value; zero out completely when no valid keys.
        neg_inf = torch.finfo(scores.dtype).min / 2.0
        masked_scores = torch.where(key_valid, scores, torch.full_like(scores, neg_inf))
        attn = torch.softmax(masked_scores, dim=-1)
        attn = torch.where(key_valid & any_valid, attn, torch.zeros_like(attn))

        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(b, t, d)
        x = torch.where(valid_mask, x + self.proj(ctx), torch.zeros_like(x))
        x = torch.where(valid_mask, x + self.ffn(self.norm2(x)), torch.zeros_like(x))
        return x


class GestureProposalExtractor(nn.Module):
    """Cross-attention module extracting ``K`` local gesture proposals per patch."""

    def __init__(self, d_model: int, num_heads: int, num_queries: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_queries = num_queries

        self.queries = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.spatial_pos = nn.Parameter(torch.randn(1, 36, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(self, spatial_tokens: torch.Tensor, patch_ctx: torch.Tensor) -> torch.Tensor:
        """Extract ``[B*N, K, D]`` gesture tokens from ``spatial_tokens [B*N, 36, D]``."""
        bn, s, d = spatial_tokens.shape
        pos = self.spatial_pos[:, :s, :]
        kv_in = self.norm_kv(spatial_tokens + pos)
        q_in = self.norm_q(self.queries.expand(bn, -1, -1) + patch_ctx.unsqueeze(1))

        q = self.q_proj(q_in).reshape(bn, self.num_queries, self.num_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(kv_in).reshape(bn, s, 2, self.num_heads, self.head_dim)
        k, v = kv.unbind(dim=2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim**-0.5)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bn, self.num_queries, d)
        tok = q_in + self.out_proj(out)
        tok = tok + self.ffn(self.norm_ffn(tok))
        return tok


class ReferenceEncoder(nn.Module):
    """Material-invariant Reference Encoder producing ``GestureEvidence`` and ``WriterPosterior``."""

    def __init__(
        self,
        preset: str = "full",
        config: Optional[ReferenceEncoderConfig] = None,
        motor_dictionary: Optional[MotorDictionary] = None,
        *,
        global_only: bool = False,
        gradient_checkpointing: bool = False,
        drop_segment_prob: float = 0.0,
        drop_segment_max_blocks: int = 3,
        drop_patch_prob: float = 0.0,
    ) -> None:
        super().__init__()
        if config is None:
            if preset not in REFERENCE_ENCODER_PRESETS:
                raise ValueError(
                    f"Unknown preset {preset!r}; choose from {sorted(REFERENCE_ENCODER_PRESETS)}"
                )
            config = REFERENCE_ENCODER_PRESETS[preset]
        self.config = config
        self.global_only = bool(global_only)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.drop_segment_prob = float(drop_segment_prob)
        self.drop_segment_max_blocks = int(drop_segment_max_blocks)
        self.drop_patch_prob = float(drop_patch_prob)
        d = config.d_model

        self.backbone = PatchGeometryBackbone(config.backbone_dims, config.backbone_blocks)
        self.spatial_proj = nn.Linear(self.backbone.out_dim, d)

        # Multi-orientation directional Sobel/Gabor high-frequency branch (material-invariant).
        hf_dim = max(32, d // 4)
        self.directional_hf_branch = DirectionalHighFreqBranch(out_dim=hf_dim)
        self.hf_proj = nn.Linear(hf_dim, d)
        self.hf_gate = nn.Linear(2 * d, d)

        # Geometry metadata projection (scale-normalized width/height/aspect/position + line id).
        self.geom_proj = nn.Sequential(
            nn.Linear(8, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.line_id_embed = nn.Embedding(MAX_LINES + 1, d)  # index MAX_LINES reserved for unknown

        # Content conditioning safely supporting content_id == -1.
        self.content_embed = nn.Embedding(config.content_vocab_size, d)
        self.unknown_content_embed = nn.Parameter(torch.zeros(d))

        # Line-level feature projection for rhythm and constraint style.
        self.line_feat_proj = nn.Sequential(
            nn.LayerNorm(LINE_FEATURE_DIM),
            nn.Linear(LINE_FEATURE_DIM, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.patch_type_embed = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.line_type_embed = nn.Parameter(torch.randn(1, 1, d) * 0.02)

        # Contextual patch + line Transformer (strictly padding-invariant).
        self.context_blocks = nn.ModuleList(
            [
                MaskedTransformerBlock(d, config.num_heads, ffn_mult=config.ffn_mult)
                for _ in range(config.context_layers)
            ]
        )

        # Local gesture proposal extractor & evidence heads.
        self.gesture_extractor = GestureProposalExtractor(
            d_model=d,
            num_heads=config.num_heads,
            num_queries=config.gesture_queries_per_patch,
        )
        self.family_head = nn.Linear(d, NUM_GESTURE_FAMILIES)
        self.gesture_mean_head = nn.Linear(d, GESTURE_DIM)
        self.gesture_logvar_head = nn.Linear(d, GESTURE_DIM)
        self.gesture_rel_head = nn.Linear(d, 1)

        # Per-patch global evidence heads.
        self.global_mean_head = nn.Linear(d, GLOBAL_DIM)
        self.global_logvar_head = nn.Linear(d, GLOBAL_DIM)
        self.global_rel_head = nn.Linear(d, 1)

        # Rhythm & constraint-style heads (residual over dictionary priors, gated by evidence).
        self.rhythm_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, RHYTHM_DIM))
        self.constraint_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, CONSTRAINT_STYLE_DIM))
        self.rhythm_gate_head = nn.Linear(d, 1)
        self.constraint_gate_head = nn.Linear(d, 1)

        self.motor_dictionary = (
            motor_dictionary if motor_dictionary is not None else MotorDictionary()
        )

    def parameter_count(self) -> int:
        """Return total number of learnable parameters."""
        return sum(p.numel() for p in self.parameters())

    def _encode_box_geometry(
        self,
        box_xyxy: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scale-normalized geometric descriptors strictly using valid patches."""
        b, n, _ = box_xyxy.shape
        device, dtype = box_xyxy.device, box_xyxy.dtype
        safe_box = torch.where(valid.unsqueeze(-1), box_xyxy, torch.zeros_like(box_xyxy))
        x1, y1, x2, y2 = safe_box.unbind(dim=-1)
        w = (x2 - x1).clamp(min=0.0)
        h = (y2 - y1).clamp(min=0.0)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        geom = torch.zeros(b, n, 8, device=device, dtype=dtype)
        for bi in range(b):
            v = valid[bi]
            if not bool(v.any().item()):
                continue
            vw = w[bi][v].clamp(min=1.0)
            vh = h[bi][v].clamp(min=1.0)
            vcx = cx[bi][v]
            vcy = cy[bi][v]

            med_w = vw.median().clamp(min=1.0)
            med_h = vh.median().clamp(min=1.0)
            x_min = x1[bi][v].min()
            y_min = y1[bi][v].min()
            span_x = (x2[bi][v].max() - x_min).clamp(min=med_w)
            span_y = (y2[bi][v].max() - y_min).clamp(min=med_h)

            rel_w = torch.log((w[bi].clamp(min=1.0)) / med_w).clamp(-3.0, 3.0)
            rel_h = torch.log((h[bi].clamp(min=1.0)) / med_h).clamp(-3.0, 3.0)
            aspect = torch.log((w[bi].clamp(min=1.0)) / (h[bi].clamp(min=1.0))).clamp(-3.0, 3.0)
            norm_cx = ((cx[bi] - x_min) / span_x).clamp(0.0, 1.0)
            norm_cy = ((cy[bi] - y_min) / span_y).clamp(0.0, 1.0)
            centered_cx = ((cx[bi] - vcx.mean()) / span_x).clamp(-2.0, 2.0)
            centered_cy = ((cy[bi] - vcy.mean()) / span_y).clamp(-2.0, 2.0)
            area_rel = torch.log((w[bi] * h[bi]).clamp(min=1.0) / (med_w * med_h)).clamp(-4.0, 4.0)

            feats = torch.stack(
                [rel_w, rel_h, aspect, norm_cx, norm_cy, centered_cx, centered_cy, area_rel],
                dim=-1,
            )
            geom[bi] = torch.where(v.unsqueeze(-1), feats, torch.zeros_like(feats))
        return geom

    def extract_evidence(
        self,
        reference: ReferenceBatch,
    ) -> Tuple[GestureEvidence, Dict[str, torch.Tensor]]:
        """Run the material-invariant encoder and return ``(GestureEvidence, aux_tensors)``."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        # Material invariance: strictly ignore reference.rgb!
        hw = _as_tensor(reference.handwriting, device, dtype)
        occ = _as_tensor(reference.occlusion, device, dtype)
        valid = _as_tensor(reference.valid, device, torch.bool)
        box_xyxy = _as_tensor(reference.box_xyxy, device, dtype)
        line_id = _as_tensor(reference.line_id, device, torch.long)
        content_id = _as_tensor(reference.content_id, device, torch.long)
        content_conf = _as_tensor(reference.content_conf, device, dtype)
        line_features = _as_tensor(reference.line_features, device, dtype)
        line_valid = _as_tensor(reference.line_valid, device, torch.bool)

        b, n, _, ph, pw = hw.shape
        l = line_features.shape[1]
        k_q = self.config.gesture_queries_per_patch
        m = n * k_q

        # Sanitize all padded slots BEFORE backbone and projections.
        v_img = valid[:, :, None, None, None]
        safe_hw = torch.where(v_img, hw, torch.zeros_like(hw)).clamp(0.0, 1.0)
        safe_occ = torch.where(v_img, occ, torch.zeros_like(occ)).clamp(0.0, 1.0)
        if reference.skeleton is not None:
            skel_raw = _as_tensor(reference.skeleton, device, dtype)
            safe_skel = torch.where(v_img, skel_raw, torch.zeros_like(skel_raw)).clamp(0.0, 1.0)
        else:
            safe_skel = compute_soft_skeleton(safe_hw)

        # Stochastic DropSegment stroke/fragment masking strictly during training.
        if self.training and (self.drop_segment_prob > 0.0 or self.drop_patch_prob > 0.0):
            safe_hw, safe_occ, safe_skel, valid = apply_drop_segment(
                safe_hw,
                safe_occ,
                safe_skel,
                valid,
                drop_prob=self.drop_segment_prob,
                max_blocks=self.drop_segment_max_blocks,
                patch_drop_prob=self.drop_patch_prob,
            )

        # Patch visibility quality from stroke mass & non-occlusion.
        stroke_mass = safe_hw.mean(dim=(-3, -2, -1))  # [B, N]
        clear_ratio = (1.0 - safe_occ.mean(dim=(-3, -2, -1))).clamp(0.0, 1.0)  # [B, N]
        patch_vis = ((1.0 - torch.exp(-18.0 * stroke_mass)) * clear_ratio).clamp(0.0, 1.0)
        patch_vis = torch.where(valid, patch_vis, torch.zeros_like(patch_vis))

        # Encode patches independently (no BatchNorm, zero cross-patch leakage).
        geom_in = torch.cat([safe_hw, safe_occ, safe_skel], dim=2)  # [B, N, 3, 96, 96]
        if n > 0:
            flat_geom = geom_in.reshape(b * n, 3, ph, pw)
            flat_hw = safe_hw.reshape(b * n, 1, ph, pw)
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                spatial_map = grad_checkpoint(self.backbone, flat_geom, use_reentrant=False)
                hf_map = grad_checkpoint(self.directional_hf_branch, flat_hw, use_reentrant=False)
            else:
                spatial_map = self.backbone(flat_geom)  # [B*N, C, 6, 6]
                hf_map = self.directional_hf_branch(flat_hw)  # [B*N, C_hf, 6, 6]
            spatial_flat = spatial_map.flatten(2).transpose(1, 2)  # [B*N, 36, C]
            hf_flat = hf_map.flatten(2).transpose(1, 2)  # [B*N, 36, C_hf]
            base_tokens = self.spatial_proj(spatial_flat)  # [B*N, 36, D]
            hf_tokens = self.hf_proj(hf_flat)  # [B*N, 36, D]
            gate = torch.sigmoid(self.hf_gate(torch.cat([base_tokens, hf_tokens], dim=-1)))
            spatial_tokens = base_tokens + gate * hf_tokens
            # Strictly zero invalid patch spatial tokens before pooling/gesture cross-attention.
            valid_bn = valid.reshape(b * n, 1, 1)
            spatial_tokens = torch.where(valid_bn, spatial_tokens, torch.zeros_like(spatial_tokens))
            patch_pool = spatial_tokens.mean(dim=1).reshape(b, n, self.config.d_model)

            geom_feats = self._encode_box_geometry(box_xyxy, valid)
            geom_emb = self.geom_proj(geom_feats)

            safe_lid = torch.where(
                valid & (line_id >= 0) & (line_id < MAX_LINES),
                line_id.clamp(0, MAX_LINES - 1),
                torch.full_like(line_id, MAX_LINES),
            )
            lid_emb = self.line_id_embed(safe_lid)

            # Unknown content_id == -1 handled cleanly via unknown_content_embed.
            has_content = valid & (content_id >= 0)
            safe_cid = torch.where(
                has_content,
                content_id.remainder(self.config.content_vocab_size),
                torch.zeros_like(content_id),
            )
            conf = torch.where(has_content, content_conf.clamp(0.0, 1.0), torch.zeros_like(content_conf))
            known_emb = self.content_embed(safe_cid)
            unk_emb = self.unknown_content_embed.view(1, 1, -1).expand(b, n, -1)
            c_emb = conf.unsqueeze(-1) * known_emb + (1.0 - conf.unsqueeze(-1)) * unk_emb

            patch_tokens = patch_pool + geom_emb + lid_emb + c_emb + self.patch_type_embed
            patch_tokens = torch.where(valid.unsqueeze(-1), patch_tokens, torch.zeros_like(patch_tokens))
        else:
            spatial_tokens = torch.zeros(0, 36, self.config.d_model, device=device, dtype=dtype)
            patch_tokens = torch.zeros(b, 0, self.config.d_model, device=device, dtype=dtype)

        safe_lf = torch.where(line_valid.unsqueeze(-1), line_features, torch.zeros_like(line_features))
        if l > 0:
            line_tokens = self.line_feat_proj(safe_lf) + self.line_type_embed
            line_tokens = torch.where(
                line_valid.unsqueeze(-1), line_tokens, torch.zeros_like(line_tokens)
            )
        else:
            line_tokens = torch.zeros(b, 0, self.config.d_model, device=device, dtype=dtype)

        # Joint masked Transformer over valid patch + line tokens.
        joint_tokens = torch.cat([patch_tokens, line_tokens], dim=1)
        joint_valid = torch.cat([valid, line_valid], dim=1)
        for blk in self.context_blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                joint_tokens = grad_checkpoint(blk, joint_tokens, joint_valid, use_reentrant=False)
            else:
                joint_tokens = blk(joint_tokens, joint_valid)

        patch_ctx = joint_tokens[:, :n, :]
        line_ctx = joint_tokens[:, n:, :]

        # Extract local gesture evidence per patch.
        if n > 0:
            g_tokens = self.gesture_extractor(
                spatial_tokens, patch_ctx.reshape(b * n, self.config.d_model)
            ).reshape(b, n, k_q, self.config.d_model)
            g_tokens = g_tokens.reshape(b, m, self.config.d_model)

            g_valid = valid.unsqueeze(-1).expand(b, n, k_q).reshape(b, m)
            p_ids = (
                torch.arange(n, device=device, dtype=torch.int32)
                .view(1, n, 1)
                .expand(b, n, k_q)
                .reshape(b, m)
            )
            p_ids = torch.where(g_valid, p_ids, torch.full_like(p_ids, -1))
            vis_rep = patch_vis.unsqueeze(-1).expand(b, n, k_q).reshape(b, m)

            fam_logits = self.family_head(g_tokens)
            fam_prob = torch.softmax(fam_logits, dim=-1)
            fam_prob = torch.where(g_valid.unsqueeze(-1), fam_prob, torch.zeros_like(fam_prob))

            g_mean = torch.where(
                g_valid.unsqueeze(-1), self.gesture_mean_head(g_tokens), torch.zeros(b, m, GESTURE_DIM, device=device, dtype=dtype)
            )
            g_logvar = torch.where(
                g_valid.unsqueeze(-1),
                self.gesture_logvar_head(g_tokens).clamp(-4.0, 4.0),
                torch.zeros(b, m, GESTURE_DIM, device=device, dtype=dtype),
            )
            raw_rel = torch.sigmoid(self.gesture_rel_head(g_tokens).squeeze(-1)) * (0.25 + 0.75 * vis_rep)
            g_rel = torch.where(g_valid, raw_rel, torch.zeros_like(raw_rel))

            glob_mean = torch.where(
                valid.unsqueeze(-1), self.global_mean_head(patch_ctx), torch.zeros(b, n, GLOBAL_DIM, device=device, dtype=dtype)
            )
            glob_logvar = torch.where(
                valid.unsqueeze(-1),
                self.global_logvar_head(patch_ctx).clamp(-4.0, 4.0),
                torch.zeros(b, n, GLOBAL_DIM, device=device, dtype=dtype),
            )
            glob_rel = torch.where(
                valid,
                torch.sigmoid(self.global_rel_head(patch_ctx).squeeze(-1)) * (0.25 + 0.75 * patch_vis),
                torch.zeros(b, n, device=device, dtype=dtype),
            )
        else:
            g_valid = torch.zeros(b, 0, device=device, dtype=torch.bool)
            p_ids = torch.zeros(b, 0, device=device, dtype=torch.int32)
            fam_prob = torch.zeros(b, 0, NUM_GESTURE_FAMILIES, device=device, dtype=dtype)
            g_mean = torch.zeros(b, 0, GESTURE_DIM, device=device, dtype=dtype)
            g_logvar = torch.zeros(b, 0, GESTURE_DIM, device=device, dtype=dtype)
            g_rel = torch.zeros(b, 0, device=device, dtype=dtype)
            glob_mean = torch.zeros(b, 0, GLOBAL_DIM, device=device, dtype=dtype)
            glob_logvar = torch.zeros(b, 0, GLOBAL_DIM, device=device, dtype=dtype)
            glob_rel = torch.zeros(b, 0, device=device, dtype=dtype)

        evidence = GestureEvidence(
            family_prob=fam_prob,
            mean=g_mean,
            logvar=g_logvar,
            reliability=g_rel,
            patch_id=p_ids,
            valid=g_valid,
        )

        # Masked pooling for rhythm & constraint_style; returns exact prior when no tokens valid.
        all_valid_f = joint_valid.to(dtype)
        all_count = all_valid_f.sum(dim=1, keepdim=True)  # [B, 1]
        has_any = all_count > 0.0

        # Prioritize line_ctx for rhythm when line_valid exists, else fall back to joint_tokens.
        line_count = line_valid.to(dtype).sum(dim=1, keepdim=True)
        has_lines = line_count > 0.0
        rhythm_pool_lines = (
            (line_ctx * line_valid.to(dtype).unsqueeze(-1)).sum(dim=1) / line_count.clamp(min=1.0)
        )
        joint_pool = (
            (joint_tokens * all_valid_f.unsqueeze(-1)).sum(dim=1) / all_count.clamp(min=1.0)
        )
        rhythm_pool = torch.where(has_lines, rhythm_pool_lines, joint_pool)

        prior_rhythm = self.motor_dictionary.prior_rhythm.unsqueeze(0).expand(b, -1)
        prior_cstyle = self.motor_dictionary.prior_constraint_style.unsqueeze(0).expand(b, -1)

        rhythm_delta = self.rhythm_head(rhythm_pool) * torch.sigmoid(self.rhythm_gate_head(rhythm_pool))
        cstyle_delta = self.constraint_head(joint_pool) * torch.sigmoid(self.constraint_gate_head(joint_pool))
        rhythm = torch.where(has_any, prior_rhythm + rhythm_delta, prior_rhythm)
        constraint_style = torch.where(has_any, prior_cstyle + cstyle_delta, prior_cstyle)

        # Fuse calibrated material-invariant geometric biometrics into rhythm/constraint_style [:, 24:32].
        # Returns exact prior untouched when zero valid patches exist; zero extra parameters.
        biometrics = extract_writer_biometrics(reference)
        rhythm, constraint_style = fuse_biometrics_into_style_vectors(rhythm, constraint_style, biometrics)

        aux: Dict[str, Any] = {
            "global_obs_mean": glob_mean,
            "global_obs_logvar": glob_logvar,
            "global_reliability": glob_rel,
            "global_valid": valid,
            "rhythm": rhythm,
            "constraint_style": constraint_style,
            "patch_vis": patch_vis,
            "biometrics": biometrics,
        }
        return evidence, aux

    def forward(
        self,
        reference: ReferenceBatch,
        *,
        return_evidence: bool = False,
    ) -> WriterPosterior | Tuple[WriterPosterior, GestureEvidence]:
        """Encode ``ReferenceBatch`` into a calibrated ``WriterPosterior``."""
        evidence, aux = self.extract_evidence(reference)
        valid_count = aux["global_valid"].to(aux["patch_vis"].dtype).sum(dim=1, keepdim=True)
        mean_vis = aux["patch_vis"].sum(dim=1, keepdim=True) / valid_count.clamp(min=1.0)

        # In global-only ablation mode (E02 baseline), zero out gesture evidence so the
        # 96x32 motor dictionary remains at population prior while global_mean/logvar,
        # rhythm, and constraint_style remain active.
        if self.global_only:
            evidence_for_dict = GestureEvidence(
                family_prob=evidence.family_prob,
                mean=evidence.mean,
                logvar=evidence.logvar,
                reliability=torch.zeros_like(evidence.reliability),
                patch_id=evidence.patch_id,
                valid=torch.zeros_like(evidence.valid),
            )
        else:
            evidence_for_dict = evidence

        posterior = self.motor_dictionary(
            evidence_for_dict,
            global_obs_mean=aux["global_obs_mean"],
            global_obs_logvar=aux["global_obs_logvar"],
            global_reliability=aux["global_reliability"],
            global_valid=aux["global_valid"],
            rhythm=aux["rhythm"],
            constraint_style=aux["constraint_style"],
        )
        # Calibrate quality in [0, 1] by combining evidence mass and visual clarity.
        if self.global_only:
            total_ev = aux["global_reliability"].sum(dim=-1, keepdim=True)
            ev_factor = 1.0 - torch.exp(-0.15 * total_ev)
        else:
            total_ev = posterior.gesture_evidence.sum(dim=-1, keepdim=True)
            ev_factor = 1.0 - torch.exp(-0.08 * total_ev)
        quality = torch.where(
            valid_count > 0.0,
            (ev_factor * (0.35 + 0.65 * mean_vis)).clamp(0.0, 1.0),
            torch.zeros_like(ev_factor),
        )
        biometrics = aux.get("biometrics")
        meta: Dict[str, Any] = {}
        if biometrics is not None and bool(biometrics.has_evidence.any().item()):
            meta["biometrics"] = biometrics.to_metadata_dict(0)
            if posterior.batch_size > 1:
                meta["biometrics_batch"] = [
                    biometrics.to_metadata_dict(i) for i in range(posterior.batch_size)
                ]

        posterior = WriterPosterior(
            global_mean=posterior.global_mean,
            global_logvar=posterior.global_logvar,
            gesture_mean=posterior.gesture_mean,
            gesture_logvar=posterior.gesture_logvar,
            gesture_evidence=posterior.gesture_evidence,
            rhythm=posterior.rhythm,
            constraint_style=posterior.constraint_style,
            quality=quality,
            metadata=meta,
        )
        if return_evidence:
            return posterior, evidence
        return posterior


__all__ = [
    "ReferenceEncoderConfig",
    "REFERENCE_ENCODER_PRESETS",
    "DirectionalHighFreqBranch",
    "apply_drop_segment",
    "PatchGeometryBackbone",
    "MaskedTransformerBlock",
    "GestureProposalExtractor",
    "ReferenceEncoder",
]
