"""Stage 3: Elastic Dual-Axis Cross-Attention + 1D RoPE Continuous Text-Line Flow Matching.

Solves the fundamental horizontal drift bottleneck diagnosed in Stage 2B (`64x768`, CER 0.877)
and Stage 2B-50px (`64x512`, CER 0.630):
  1. ZERO rigid pixel-concatenated printed line `C_line` — eliminates pixel-space double-ghosting
     when real human character spacing compresses or stretches relative to printed glyphs.
  2. `GlyphSequenceEncoder`: renders any Unicode string (Chinese, punctuation, digits, Latin,
     symbols — zero OOV) into `B_v = 4` vertical structural band tokens per character (preserving
     top/upper-mid/lower-mid/bottom radical geometry and punctuation height), enriched by a
     2-layer Bidirectional 1D RoPE Transformer over the character sequence.
  3. `ElasticContentStyleAttentionBlock`: length-invariant character-unit dual-axis Gaussian
     prior `-alpha_h * (L_eff * (u_x - v_i))^2 - beta_h * (u_y - v_b)^2` across learnable
     multi-head bandwidths (sharp local heads for zero alignment cold-start + broad elastic heads
     that smoothly glide +-2..4 chars to match writer-specific spacing & cursive ligatures!).
  4. `StylePacingHead`: predicts writer-specific horizontal pacing factor `beta(style_global)`
     for 100% zero-GT-width-leakage inference.
  5. Full compatibility with warm-starting `ContentNormalizedStyleEncoder` from Stage 2A
     `stage2a_ms_rdfm_ema.pt`, Dual Content+Style CFG, and unbiased Light-Origin `MS-RDFM`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.data.hwdb_lines import CanonicalLineRenderer

from .flow_matching import FlowLossBreakdown, RDFMConfig, gaussian_blur_2d
from .generator import AdaGNResBlock, SinusoidalTimestepMLP, _gn
from .reference_encoder import ContentNormalizedStyleEncoder, StyleEncoderConfig


# ---------------------------------------------------------------------------
# 1. 1D RoPE & Contextual Glyph Sequence Encoder (4 vertical bands per char)
# ---------------------------------------------------------------------------


def _apply_rope_1d(x: torch.Tensor) -> torch.Tensor:
    """Apply 1D Rotary Position Embedding to `x: [B, H, L, D]` (even D)."""
    _, _, seq_len, head_dim = x.shape
    half = head_dim // 2
    if half == 0:
        return x
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, half]
    cos = freqs.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = freqs.sin().to(dtype=x.dtype)[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half : 2 * half]
    rot = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    if 2 * half < head_dim:
        rot = torch.cat([rot, x[..., 2 * half :]], dim=-1)
    return rot


class RoPE1DTransformerLayer(nn.Module):
    """Pre-Norm Bidirectional 1D RoPE Transformer layer over character tokens."""

    def __init__(self, d_model: int, num_heads: int = 4, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.proj = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        hid = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hid),
            nn.GELU(),
            nn.Linear(hid, d_model),
        )

    def forward(self, x: torch.Tensor, key_valid_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        b, l, c = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = _apply_rope_1d(q.view(b, l, self.num_heads, self.head_dim).transpose(1, 2))
        k = _apply_rope_1d(k.view(b, l, self.num_heads, self.head_dim).transpose(1, 2))
        v = v.view(b, l, self.num_heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if key_valid_mask is not None:
            # Broadcast [B, 1, 1, L] additive mask (-inf for padded positions)
            attn_mask = torch.zeros((b, 1, 1, l), device=x.device, dtype=q.dtype)
            attn_mask = attn_mask.masked_fill(~key_valid_mask[:, None, None, :], float("-inf"))

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, l, c)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class GlyphSequenceEncoder(nn.Module):
    """Encodes arbitrary Chinese/punctuation/Latin/digit strings into elastic 2D sub-glyph patch tokens.

    For each character `c_i` rendered as a `[1, 64, 64]` canonical glyph (preserving baseline height
    of punctuation like `，` vs `“`):
      - Extracts a `num_vbands x num_hbands` (`4 x 4 = 16`) 2D spatial sub-glyph feature grid
        preserving BOTH top-bottom AND left-right Chinese radical topology (`力+口`, `忄+夬`, `氵+罙`)!
      - Contextualizes across the character sequence via a 2-layer 1D RoPE Transformer and broadcasts
        contextual inter-char rhythm back into all 16 sub-glyph tokens.
      - Returns `[B, L * (B_v * B_h) + B_v, d_content]` (appending `B_v` learnable `<BLANK>` margin
        vertical-band tokens).
    """

    def __init__(
        self,
        d_content: int = 256,
        num_vbands: int = 4,
        num_hbands: int = 4,
        num_heads: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.d_content = int(d_content)
        self.num_vbands = int(num_vbands)
        self.num_hbands = int(num_hbands)
        self.tokens_per_char = self.num_vbands * self.num_hbands

        # 64x64 -> 32x32 -> 16x16 -> 8x8 -> 4x4 spatial sub-glyph patch grid!
        self.conv_stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            _gn(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            _gn(64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            _gn(128),
            nn.SiLU(),
            nn.Conv2d(128, d_content, kernel_size=3, stride=2, padding=1),
            _gn(d_content),
            nn.SiLU(),
        )
        self.grid_pos = nn.Parameter(torch.randn(1, self.tokens_per_char, d_content) * 0.02)
        self.patch_proj = nn.Linear(d_content, d_content)
        self.char_layers = nn.ModuleList(
            [RoPE1DTransformerLayer(d_content, num_heads=num_heads) for _ in range(num_layers)]
        )
        self.char_to_patch = nn.Linear(d_content, d_content)
        self.out_norm = nn.LayerNorm(d_content)

        # Learnable <BLANK> margin band tokens (one per vertical band)
        self.blank_band_tokens = nn.Parameter(torch.randn(1, num_vbands, d_content) * 0.02)

    def encode_unique_glyphs(self, unique_glyphs: torch.Tensor) -> torch.Tensor:
        """Encode `[U, 1, 64, 64]` unique canonical glyphs -> `[U, B_v * B_h, d_content]`."""
        feat = self.conv_stem(unique_glyphs * 2.0 - 1.0)  # [U, d_content, 4, 4]
        if feat.shape[2] != self.num_vbands or feat.shape[3] != self.num_hbands:
            feat = F.adaptive_avg_pool2d(feat, (self.num_vbands, self.num_hbands))
        # Flatten in row-major `(vy, hx)` order: [U, B_v * B_h, d_content]
        patches = feat.flatten(2).transpose(1, 2).contiguous()
        return self.patch_proj(patches) + self.grid_pos

    def forward_with_summary(
        self,
        unique_glyphs: torch.Tensor,
        char_indices: torch.Tensor,
        char_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(content_tokens [B, L*16 + 4, D], char_summary [B, L, D])`."""
        u_patches = self.encode_unique_glyphs(unique_glyphs)  # [U, P, D]
        b, l = char_indices.shape
        safe_idx = char_indices.clamp(min=0, max=max(u_patches.shape[0] - 1, 0))
        seq_patches = u_patches[safe_idx]  # [B, L, P, D]
        seq_patches = seq_patches * char_valid[:, :, None, None].to(seq_patches.dtype)

        # Contextual 1D RoPE Transformer over character-level summary -> residual broadcast to patches
        char_sum = seq_patches.mean(dim=2)  # [B, L, D]
        for layer in self.char_layers:
            char_sum = layer(char_sum, key_valid_mask=char_valid)
        ctx = self.char_to_patch(char_sum).unsqueeze(2)  # [B, L, 1, D]
        seq_patches = self.out_norm(seq_patches + ctx)
        seq_flat = seq_patches.reshape(b, l * self.tokens_per_char, self.d_content)

        blank = self.blank_band_tokens.expand(b, -1, -1)
        return torch.cat([seq_flat, blank], dim=1), char_sum

    def forward(
        self,
        unique_glyphs: torch.Tensor,
        char_indices: torch.Tensor,
        char_valid: torch.Tensor,
    ) -> torch.Tensor:
        """Return `[B, L * (B_v * B_h) + B_v, d_content]`."""
        tokens, _ = self.forward_with_summary(unique_glyphs, char_indices, char_valid)
        return tokens


class MonotonicElasticBoundaryHead(nn.Module):
    """Differentiable character- and writer-conditioned monotonic width & center predictor (Stage 3c).

    Predicts bounded per-character log-width residuals `delta_i` from 1D-RoPE contextual character
    features `char_sum` and `style_global`, producing strictly monotonic normalized centers
    `0 < c_1 < ... < c_L < 1` whose relative widths sum strictly to `1.0`.
    Zero-initialized final layer ensures exact mathematical identity when warm-starting from Stage 3b.
    """

    def __init__(self, d_content: int, d_style: int, *, max_log_scale: float = 0.55) -> None:
        super().__init__()
        self.max_log_scale = float(max_log_scale)
        hid = max(64, d_content // 2)
        self.char_proj = nn.Linear(d_content, hid)
        self.style_proj = nn.Linear(d_style, hid)
        self.out_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hid, 1),
        )
        nn.init.zeros_(self.out_mlp[-1].weight)
        nn.init.zeros_(self.out_mlp[-1].bias)

    def forward(
        self,
        char_summary: torch.Tensor,  # [B, L, d_content]
        style_global: torch.Tensor,  # [B, d_style]
        canon_widths_u: torch.Tensor,  # [B, L]
        char_valid: torch.Tensor,  # [B, L] bool
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return `(pred_centers_u [B, L], pred_widths_u [B, L])` strictly monotonic in `(0, 1)`."""
        h = self.char_proj(char_summary) + self.style_proj(style_global).unsqueeze(1)
        delta = torch.tanh(self.out_mlp(h).squeeze(-1).float()) * self.max_log_scale  # [B, L]
        valid_f = char_valid.to(dtype=torch.float32)
        raw_w = canon_widths_u.float().clamp_min(1e-4) * torch.exp(delta) * valid_f
        denom = raw_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pred_w = raw_w / denom  # strictly sums to 1.0 over valid chars
        cum_right = torch.cumsum(pred_w, dim=1)
        pred_c = cum_right - 0.5 * pred_w
        pred_c = torch.where(char_valid, pred_c, torch.full_like(pred_c, 1.5))
        pred_w = torch.where(char_valid, pred_w, torch.full_like(pred_w, 0.05))
        return pred_c, pred_w


# ---------------------------------------------------------------------------
# 2. Content Sequence Pack Helper (Zero-OOV Cached Canonical Glyph Collation)
# ---------------------------------------------------------------------------


@dataclass
class LineContentPack:
    """Collatable tensor pack representing a batch of variable-length text lines."""

    unique_glyphs: torch.Tensor  # [U, 1, 64, 64] float32 in [0, 1]
    char_indices: torch.Tensor  # [B, L_max] int64
    char_valid: torch.Tensor  # [B, L_max] bool
    char_centers_u: torch.Tensor  # [B, L_max] float32 proportional centers in (0, 1)
    char_widths_u: torch.Tensor  # [B, L_max] float32 proportional char widths in (0, 1)
    l_eff: torch.Tensor  # [B] float32 effective character count (`natural_width / 44`)
    natural_width: torch.Tensor  # [B] float32 natural proportional width at 48px line scale
    active_width_px: torch.Tensor  # [B] float32 active writing span in pixels
    x_margin_px: float = 12.0

    def to(self, device: torch.device, non_blocking: bool = False) -> "LineContentPack":
        return LineContentPack(
            unique_glyphs=self.unique_glyphs.to(device, non_blocking=non_blocking),
            char_indices=self.char_indices.to(device, non_blocking=non_blocking),
            char_valid=self.char_valid.to(device, non_blocking=non_blocking),
            char_centers_u=self.char_centers_u.to(device, non_blocking=non_blocking),
            char_widths_u=self.char_widths_u.to(device, non_blocking=non_blocking),
            l_eff=self.l_eff.to(device, non_blocking=non_blocking),
            natural_width=self.natural_width.to(device, non_blocking=non_blocking),
            active_width_px=self.active_width_px.to(device, non_blocking=non_blocking),
            x_margin_px=self.x_margin_px,
        )

    def concat(self, other: "LineContentPack") -> "LineContentPack":
        """Concatenate two packs along batch dim cleanly (for pairwise MS-RDFM / Dual-CFG)."""
        l1 = self.char_indices.shape[1]
        l2 = other.char_indices.shape[1]
        lmax = max(l1, l2)
        u_offset = self.unique_glyphs.shape[0]

        def _pad_l(t: torch.Tensor, target_l: int, val: float | int | bool) -> torch.Tensor:
            if t.shape[1] == target_l:
                return t
            return F.pad(t, (0, target_l - t.shape[1]), value=val)

        return LineContentPack(
            unique_glyphs=torch.cat([self.unique_glyphs, other.unique_glyphs], dim=0),
            char_indices=torch.cat(
                [_pad_l(self.char_indices, lmax, 0), _pad_l(other.char_indices + u_offset, lmax, 0)], dim=0
            ),
            char_valid=torch.cat(
                [_pad_l(self.char_valid, lmax, False), _pad_l(other.char_valid, lmax, False)], dim=0
            ),
            char_centers_u=torch.cat(
                [_pad_l(self.char_centers_u, lmax, 1.5), _pad_l(other.char_centers_u, lmax, 1.5)], dim=0
            ),
            char_widths_u=torch.cat(
                [_pad_l(self.char_widths_u, lmax, 0.05), _pad_l(other.char_widths_u, lmax, 0.05)], dim=0
            ),
            l_eff=torch.cat([self.l_eff, other.l_eff], dim=0),
            natural_width=torch.cat([self.natural_width, other.natural_width], dim=0),
            active_width_px=torch.cat([self.active_width_px, other.active_width_px], dim=0),
            x_margin_px=self.x_margin_px,
        )


class CanonicalSequenceCollator:
    """Fast cached renderer turning arbitrary strings into `LineContentPack` (zero OOV)."""

    def __init__(self, *, canvas_height: int = 64, font_size: int = 44, x_margin_px: float = 12.0) -> None:
        self.line_renderer = CanonicalLineRenderer(
            canvas_height=canvas_height, font_size=font_size, x_margin=int(x_margin_px), default_pacing=0.92
        )
        self.font_size = float(font_size)
        self.x_margin_px = float(x_margin_px)
        self._glyph64_cache: Dict[str, Tuple[np.ndarray, float]] = {}

    def get_char_glyph_and_adv(self, ch: str) -> Tuple[np.ndarray, float]:
        cached = self._glyph64_cache.get(ch)
        if cached is not None:
            return cached
        strip, adv = self.line_renderer._render_char_strip(ch)  # [64, adv]
        # Center horizontally inside a clean [64, 64] patch preserving exact vertical height!
        out = np.zeros((64, 64), dtype=np.float32)
        sw = strip.shape[1]
        if sw <= 64:
            x0 = (64 - sw) // 2
            out[:, x0 : x0 + sw] = strip
        else:
            from PIL import Image

            pil = Image.fromarray(np.clip(strip * 255.0, 0, 255).astype(np.uint8), mode="L")
            out = np.asarray(pil.resize((64, 64), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        res = (out, float(max(adv, 8)))
        self._glyph64_cache[ch] = res
        return res

    def measure_natural_width(self, text: str) -> float:
        s = str(text or "")
        if not s:
            return self.font_size
        return float(sum(self.get_char_glyph_and_adv(ch)[1] for ch in s))

    def build_pack(
        self,
        texts: Sequence[str],
        active_widths_px: Sequence[float],
    ) -> LineContentPack:
        bsz = len(texts)
        cleaned = [str(t or "").strip() or "一" for t in texts]
        l_max = max(len(t) for t in cleaned)

        char_to_uid: Dict[str, int] = {}
        unique_list: List[np.ndarray] = []
        char_indices = np.zeros((bsz, l_max), dtype=np.int64)
        char_valid = np.zeros((bsz, l_max), dtype=bool)
        char_centers_u = np.full((bsz, l_max), 1.5, dtype=np.float32)
        char_widths_u = np.full((bsz, l_max), 0.05, dtype=np.float32)
        nat_ws = np.zeros((bsz,), dtype=np.float32)
        l_effs = np.zeros((bsz,), dtype=np.float32)

        for b_idx, txt in enumerate(cleaned):
            advs: List[float] = []
            for i, ch in enumerate(txt):
                uid = char_to_uid.get(ch)
                glyph64, adv = self.get_char_glyph_and_adv(ch)
                if uid is None:
                    uid = len(unique_list)
                    char_to_uid[ch] = uid
                    unique_list.append(glyph64)
                char_indices[b_idx, i] = uid
                char_valid[b_idx, i] = True
                advs.append(adv)
            total_adv = max(sum(advs), 1.0)
            nat_ws[b_idx] = total_adv
            l_effs[b_idx] = max(1.0, total_adv / self.font_size)
            cum = 0.0
            for i, adv in enumerate(advs):
                char_centers_u[b_idx, i] = (cum + 0.5 * adv) / total_adv
                char_widths_u[b_idx, i] = adv / total_adv
                cum += adv

        unique_arr = np.stack(unique_list, axis=0)[:, None, :, :].astype(np.float32)
        return LineContentPack(
            unique_glyphs=torch.from_numpy(unique_arr),
            char_indices=torch.from_numpy(char_indices),
            char_valid=torch.from_numpy(char_valid),
            char_centers_u=torch.from_numpy(char_centers_u),
            char_widths_u=torch.from_numpy(char_widths_u),
            l_eff=torch.from_numpy(l_effs),
            natural_width=torch.from_numpy(nat_ws),
            active_width_px=torch.tensor([float(w) for w in active_widths_px], dtype=torch.float32),
            x_margin_px=self.x_margin_px,
        )


# ---------------------------------------------------------------------------
# 3. Elastic Dual-Axis Content + Style Cross-Attention Block
# ---------------------------------------------------------------------------


class ElasticContentStyleAttentionBlock(nn.Module):
    """Spatial block combining optional 2D self-attention, Elastic Content Cross-Attention,
    and Reference Style Memory Cross-Attention."""

    def __init__(
        self,
        ch: int,
        d_content: int,
        d_style: int,
        *,
        num_heads: int = 8,
        num_vbands: int = 4,
        num_hbands: int = 4,
        with_self_attn: bool = False,
    ) -> None:
        super().__init__()
        assert ch % num_heads == 0, f"ch={ch} must be divisible by num_heads={num_heads}"
        self.ch = ch
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        self.num_vbands = num_vbands
        self.num_hbands = num_hbands
        self.with_self_attn = with_self_attn

        if with_self_attn:
            self.norm_sa = nn.LayerNorm(ch)
            self.sa_qkv = nn.Linear(ch, ch * 3)
            self.sa_proj = nn.Linear(ch, ch)

        # Elastic Content Cross-Attention (Q from 2D spatial map, KV from L*16 + 4 content tokens)
        self.norm_cq = nn.LayerNorm(ch)
        self.norm_ckv = nn.LayerNorm(d_content)
        self.cq_proj = nn.Linear(ch, ch)
        self.ckv_proj = nn.Linear(d_content, ch * 2)
        self.c_out = nn.Linear(ch, ch)

        # Learnable per-head elastic bandwidths in sub-character units (horizontal) & band units (vertical)
        # Spectrum from razor-sharp sub-radical alignment (12.0) to wide global rhythm (0.04)
        init_ax = np.geomspace(12.0, 0.04, num_heads).astype(np.float32)
        init_ay = np.geomspace(12.0, 0.25, num_heads).astype(np.float32)
        self.log_alpha_x = nn.Parameter(torch.tensor(np.log(np.expm1(init_ax)), dtype=torch.float32))
        self.log_alpha_y = nn.Parameter(torch.tensor(np.log(np.expm1(init_ay)), dtype=torch.float32))
        self.blank_inside_bias = nn.Parameter(torch.full((num_heads,), -6.0, dtype=torch.float32))

        # Reference Style Memory Cross-Attention (identical semantics to Stage 2A!)
        self.norm_sq = nn.LayerNorm(ch)
        self.norm_skv = nn.LayerNorm(d_style)
        self.sq_proj = nn.Linear(ch, ch)
        self.skv_proj = nn.Linear(d_style, ch * 2)
        self.s_out = nn.Linear(ch, ch)

        self.norm_ffn = nn.LayerNorm(ch)
        self.ffn = nn.Sequential(
            nn.Linear(ch, ch * 2),
            nn.GELU(),
            nn.Linear(ch * 2, ch),
        )

    def _build_elastic_bias(
        self,
        h_s: int,
        w_s: int,
        full_w_px: int,
        char_centers_u: torch.Tensor,  # [B, L]
        char_widths_u: torch.Tensor,  # [B, L]
        char_valid: torch.Tensor,  # [B, L]
        l_eff: torch.Tensor,  # [B]
        active_width_px: torch.Tensor,  # [B]
        x_margin_px: float,
        content_dropped: Optional[torch.Tensor],  # [B] bool or None
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Compute `[B, H_heads, h_s * w_s, L * B_v * B_h + B_v]` length-invariant 2D elastic alignment bias."""
        b, l = char_centers_u.shape
        device = char_centers_u.device
        bv, bh = self.num_vbands, self.num_hbands
        p_char = bv * bh

        # Pixel centers of spatial grid columns & normalized rows
        x_px = (torch.arange(w_s, device=device, dtype=torch.float32) + 0.5) * (float(full_w_px) / float(w_s))
        u_x = (x_px[None, :] - float(x_margin_px)) / active_width_px[:, None].clamp_min(16.0)  # [B, w_s]
        u_y = (torch.arange(h_s, device=device, dtype=torch.float32) + 0.5) / float(h_s)  # [h_s]

        # Exact sub-glyph horizontal centers for each `(char i, horizontal band hx)`:
        # Offsets in `(-0.375, -0.125, +0.125, +0.375) * char_width_u` preserve left/right radicals!
        hx_offs = ((torch.arange(bh, device=device, dtype=torch.float32) + 0.5) / float(bh)) - 0.5  # [B_h]
        sub_centers_u = char_centers_u[:, :, None] + char_widths_u[:, :, None] * hx_offs[None, None, :]  # [B, L, B_h]

        # Horizontal distance in length-invariant CHARACTER UNITS: [B, w_s, L, B_h]
        dx_char = l_eff[:, None, None, None] * (u_x[:, :, None, None] - sub_centers_u[:, None, :, :])
        dx2 = dx_char.pow(2)  # [B, w_s, L, B_h]

        # Vertical distance between spatial rows and the `B_v` vertical band centers: [h_s, B_v]
        v_y = (torch.arange(bv, device=device, dtype=torch.float32) + 0.5) / float(bv)  # [B_v]
        dy2 = (u_y[:, None] - v_y[None, :]).pow(2)  # [h_s, B_v]

        alpha_x = F.softplus(self.log_alpha_x).view(1, self.num_heads, 1, 1)  # [1, H, 1, 1]
        alpha_y = F.softplus(self.log_alpha_y).view(1, self.num_heads, 1, 1)  # [1, H, 1, 1]

        # Combine into [B, H, h_s, w_s, L, B_v, B_h] (matching row-major `(vy, hx)` flatten!)
        bx = -alpha_x[:, :, None, :, :, None, None] * dx2[:, None, None, :, :, None, :]
        by = -alpha_y[:, :, :, None, None, :, None] * dy2[None, None, :, None, None, :, None]
        char_bias = (bx + by).reshape(b, self.num_heads, h_s * w_s, l * p_char)

        valid_c = char_valid.clone()
        if content_dropped is not None and bool(content_dropped.any().item()):
            valid_c = valid_c & (~content_dropped[:, None])
        valid_tokens = valid_c[:, :, None].expand(b, l, p_char).reshape(b, 1, 1, l * p_char)
        char_bias = char_bias.masked_fill(~valid_tokens, -1e4)

        # <BLANK> margin band tokens: discouraged inside active text span, natural outside!
        d_out = F.relu(-u_x) * l_eff[:, None] + F.relu(u_x - 1.0) * l_eff[:, None]  # [B, w_s]
        inside_weight = torch.exp(-2.0 * d_out.pow(2))
        if content_dropped is not None and bool(content_dropped.any().item()):
            inside_weight = torch.where(content_dropped[:, None], torch.zeros_like(inside_weight), inside_weight)
        blank_bx = self.blank_inside_bias.view(1, self.num_heads, 1, 1, 1) * inside_weight[:, None, None, :, None]
        blank_by = -alpha_y[:, :, :, None, :] * dy2[None, None, :, None, :]
        blank_bias = (blank_bx + blank_by).reshape(b, self.num_heads, h_s * w_s, bv)

        return torch.cat([char_bias, blank_bias], dim=-1).to(dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        full_w_px: int,
        content_tokens: torch.Tensor,  # [B, L*16 + 4, d_content]
        char_centers_u: torch.Tensor,
        char_widths_u: torch.Tensor,
        char_valid: torch.Tensor,
        l_eff: torch.Tensor,
        active_width_px: torch.Tensor,
        x_margin_px: float,
        content_dropped: Optional[torch.Tensor],
        style_tokens: torch.Tensor,  # [B, K, d_style]
    ) -> torch.Tensor:
        b, c, h_s, w_s = x.shape
        seq = x.flatten(2).transpose(1, 2)  # [B, h_s*w_s, C]

        if self.with_self_attn:
            q, k, v = self.sa_qkv(self.norm_sa(seq)).chunk(3, dim=-1)
            q = q.view(b, h_s * w_s, self.num_heads, self.head_dim).transpose(1, 2)
            k = k.view(b, h_s * w_s, self.num_heads, self.head_dim).transpose(1, 2)
            v = v.view(b, h_s * w_s, self.num_heads, self.head_dim).transpose(1, 2)
            sa = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).contiguous().view(b, h_s * w_s, c)
            seq = seq + self.sa_proj(sa)

        # 1. Elastic Dual-Axis 2D Sub-Glyph Content Cross-Attention
        cq = self.cq_proj(self.norm_cq(seq)).view(b, h_s * w_s, self.num_heads, self.head_dim).transpose(1, 2)
        ck, cv = self.ckv_proj(self.norm_ckv(content_tokens)).chunk(2, dim=-1)
        t_c = content_tokens.shape[1]
        ck = ck.view(b, t_c, self.num_heads, self.head_dim).transpose(1, 2)
        cv = cv.view(b, t_c, self.num_heads, self.head_dim).transpose(1, 2)

        bias = self._build_elastic_bias(
            h_s=h_s,
            w_s=w_s,
            full_w_px=full_w_px,
            char_centers_u=char_centers_u,
            char_widths_u=char_widths_u,
            char_valid=char_valid,
            l_eff=l_eff,
            active_width_px=active_width_px,
            x_margin_px=x_margin_px,
            content_dropped=content_dropped,
            dtype=cq.dtype,
        )
        ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=bias)
        ca = ca.transpose(1, 2).contiguous().view(b, h_s * w_s, c)
        seq = seq + self.c_out(ca)

        # 2. Writer Style Memory Cross-Attention
        sq = self.sq_proj(self.norm_sq(seq)).view(b, h_s * w_s, self.num_heads, self.head_dim).transpose(1, 2)
        sk, sv = self.skv_proj(self.norm_skv(style_tokens)).chunk(2, dim=-1)
        t_s = style_tokens.shape[1]
        sk = sk.view(b, t_s, self.num_heads, self.head_dim).transpose(1, 2)
        sv = sv.view(b, t_s, self.num_heads, self.head_dim).transpose(1, 2)
        sca = F.scaled_dot_product_attention(sq, sk, sv)
        sca = sca.transpose(1, 2).contiguous().view(b, h_s * w_s, c)
        seq = seq + self.s_out(sca)

        seq = seq + self.ffn(self.norm_ffn(seq))
        return seq.transpose(1, 2).reshape(b, c, h_s, w_s)


# ---------------------------------------------------------------------------
# 4. Complete ElasticInkFlowLineModel (Style + Sequence + Elastic U-Net + Width Head)
# ---------------------------------------------------------------------------


@dataclass
class ElasticLineConfig:
    """Configuration for Stage 3 `ElasticInkFlowLineModel`."""

    channels: Tuple[int, int, int, int] = (48, 96, 160, 224)
    d_cond: int = 256
    d_content: int = 256
    num_heads: int = 8
    num_vbands: int = 4
    num_hbands: int = 4
    seq_layers: int = 2
    dropout: float = 0.0
    use_monotonic_boundary: bool = False
    use_neatness_cond: bool = False
    style: StyleEncoderConfig = field(default_factory=StyleEncoderConfig.poc)

    @classmethod
    def tiny(
        cls, *, use_monotonic_boundary: bool = False, use_neatness_cond: bool = False
    ) -> "ElasticLineConfig":
        return cls(
            channels=(24, 48, 64, 96),
            d_cond=128,
            d_content=96,
            num_heads=4,
            num_vbands=4,
            seq_layers=1,
            use_monotonic_boundary=use_monotonic_boundary,
            use_neatness_cond=use_neatness_cond,
            style=StyleEncoderConfig(
                base_channels=16, feat_dim=64, d_style=64, num_style_tokens=16, num_heads=4
            ),
        )

    @classmethod
    def base(
        cls, *, use_monotonic_boundary: bool = False, use_neatness_cond: bool = False
    ) -> "ElasticLineConfig":
        """~15.1M parameter Stage 3 model (100% compatible with Stage 2A `poc` style encoder!)."""
        return cls(
            channels=(48, 96, 160, 224),
            d_cond=256,
            d_content=256,
            num_heads=8,
            num_vbands=4,
            seq_layers=2,
            use_monotonic_boundary=use_monotonic_boundary,
            use_neatness_cond=use_neatness_cond,
            style=StyleEncoderConfig.poc(),
        )


class ElasticLineUNet(nn.Module):
    """Non-aligned 2D U-Net driven by Elastic Dual-Axis Content & Style Cross-Attention."""

    def __init__(self, config: ElasticLineConfig) -> None:
        super().__init__()
        self.config = config
        c0, c1, c2, c3 = config.channels
        d_cond = config.d_cond
        d_content = config.d_content
        d_style = config.style.d_style
        nh = config.num_heads
        nb = config.num_vbands
        nhb = config.num_hbands

        self.time_mlp = SinusoidalTimestepMLP(d_cond)
        self.style_global_proj = nn.Sequential(
            nn.Linear(d_style, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )
        # Stage 3d continuous neatness conditioning (`neatness in [0, 1]`, zero-init for exact Stage 3c warm-start!)
        self.neatness_mlp: Optional[nn.Sequential] = None
        if bool(config.use_neatness_cond):
            self.neatness_mlp = nn.Sequential(
                nn.Linear(1, d_cond // 2),
                nn.SiLU(),
                nn.Linear(d_cond // 2, d_cond),
            )
            nn.init.zeros_(self.neatness_mlp[-1].weight)
            nn.init.zeros_(self.neatness_mlp[-1].bias)

        # Input channels: [x_t, y_coord (-1..1), active_span_mask (0..1)] — ZERO rigid printed pixels!
        self.in_conv = nn.Conv2d(3, c0, kernel_size=3, padding=1)

        # Encoder
        self.enc0 = AdaGNResBlock(c0, c0, d_cond, config.dropout)
        self.down0 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)  # 64 -> 32

        self.enc1 = AdaGNResBlock(c1, c1, d_cond, config.dropout)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)  # 32 -> 16 (4px/token!)

        self.enc2 = AdaGNResBlock(c2, c2, d_cond, config.dropout)
        self.attn2 = ElasticContentStyleAttentionBlock(
            c2, d_content, d_style, num_heads=nh, num_vbands=nb, num_hbands=nhb, with_self_attn=False
        )
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)  # 16 -> 8 (8px/token)

        self.enc3 = AdaGNResBlock(c3, c3, d_cond, config.dropout)
        self.attn3 = ElasticContentStyleAttentionBlock(
            c3, d_content, d_style, num_heads=nh, num_vbands=nb, num_hbands=nhb, with_self_attn=True
        )
        self.down3 = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1)  # 8 -> 4 (16px/token)

        # Bottleneck
        self.mid1 = AdaGNResBlock(c3, c3, d_cond, config.dropout)
        self.mid_attn = ElasticContentStyleAttentionBlock(
            c3, d_content, d_style, num_heads=nh, num_vbands=nb, num_hbands=nhb, with_self_attn=True
        )
        self.mid2 = AdaGNResBlock(c3, c3, d_cond, config.dropout)

        # Decoder (Elastic Content + Style Cross-Attention at ALL 3 semantic scales: 4, 8, 16!)
        self.up3 = nn.Conv2d(c3, c3, kernel_size=3, padding=1)
        self.dec3 = AdaGNResBlock(c3 * 2, c3, d_cond, config.dropout)
        self.dec3_attn = ElasticContentStyleAttentionBlock(
            c3, d_content, d_style, num_heads=nh, num_vbands=nb, num_hbands=nhb, with_self_attn=True
        )

        self.up2 = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
        self.dec2 = AdaGNResBlock(c2 * 2, c2, d_cond, config.dropout)
        self.dec2_attn = ElasticContentStyleAttentionBlock(
            c2, d_content, d_style, num_heads=nh, num_vbands=nb, num_hbands=nhb, with_self_attn=False
        )

        self.up1 = nn.Conv2d(c2, c1, kernel_size=3, padding=1)
        self.dec1 = AdaGNResBlock(c1 * 2, c1, d_cond, config.dropout)

        self.up0 = nn.Conv2d(c1, c0, kernel_size=3, padding=1)
        self.dec0 = AdaGNResBlock(c0 * 2, c0, d_cond, config.dropout)

        self.out_norm = _gn(c0)
        self.out_conv = nn.Conv2d(c0, 1, kernel_size=3, padding=1)
        nn.init.normal_(self.out_conv.weight, std=1e-3)
        nn.init.zeros_(self.out_conv.bias)

    @staticmethod
    def _upsample_like(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return F.interpolate(x, size=ref.shape[-2:], mode="nearest")

    @staticmethod
    def _build_coord_channels(
        x_t: torch.Tensor, active_width_px: torch.Tensor, x_margin_px: float
    ) -> torch.Tensor:
        b, _, h, w = x_t.shape
        device, dtype = x_t.device, x_t.dtype
        y_lin = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        x_px = torch.arange(w, device=device, dtype=torch.float32).view(1, 1, 1, w)
        x_end = (float(x_margin_px) + active_width_px).view(b, 1, 1, 1)
        # Smooth [0, 1] active-span envelope (4px smooth edge transition)
        left_ramp = torch.sigmoid((x_px - (float(x_margin_px) - 2.0)) / 3.0)
        right_ramp = torch.sigmoid(((x_end + 2.0) - x_px) / 3.0)
        span_mask = (left_ramp * right_ramp).expand(b, 1, h, w).to(dtype=dtype)
        return torch.cat([x_t, y_lin, span_mask], dim=1)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        content_tokens: torch.Tensor,
        content_pack: LineContentPack,
        style_tokens: torch.Tensor,
        style_global: torch.Tensor,
        *,
        content_dropped: Optional[torch.Tensor] = None,
        char_centers_u_override: Optional[torch.Tensor] = None,
        char_widths_u_override: Optional[torch.Tensor] = None,
        neatness: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        full_w = int(x_t.shape[-1])
        cond = self.time_mlp(t) + self.style_global_proj(style_global)
        if self.neatness_mlp is not None:
            if neatness is None:
                n_in = torch.full((x_t.shape[0], 1), 0.4, device=x_t.device, dtype=cond.dtype)
            else:
                n_in = (neatness.to(device=x_t.device, dtype=cond.dtype).view(-1, 1).clamp(0.0, 1.0) * 2.0) - 1.0
            cond = cond + self.neatness_mlp(n_in)
        attn_kw = dict(
            full_w_px=full_w,
            content_tokens=content_tokens,
            char_centers_u=char_centers_u_override if char_centers_u_override is not None else content_pack.char_centers_u,
            char_widths_u=char_widths_u_override if char_widths_u_override is not None else content_pack.char_widths_u,
            char_valid=content_pack.char_valid,
            l_eff=content_pack.l_eff,
            active_width_px=content_pack.active_width_px,
            x_margin_px=content_pack.x_margin_px,
            content_dropped=content_dropped,
            style_tokens=style_tokens,
        )

        x_in = self._build_coord_channels(x_t, content_pack.active_width_px, content_pack.x_margin_px)
        h0 = self.enc0(self.in_conv(x_in), cond)
        h1 = self.enc1(self.down0(h0), cond)
        h2 = self.attn2(self.enc2(self.down1(h1), cond), **attn_kw)
        h3 = self.attn3(self.enc3(self.down2(h2), cond), **attn_kw)

        mid = self.down3(h3)
        mid = self.mid1(mid, cond)
        mid = self.mid_attn(mid, **attn_kw)
        mid = self.mid2(mid, cond)

        u3 = self.up3(self._upsample_like(mid, h3))
        d3 = self.dec3_attn(self.dec3(torch.cat([u3, h3], dim=1), cond), **attn_kw)

        u2 = self.up2(self._upsample_like(d3, h2))
        d2 = self.dec2_attn(self.dec2(torch.cat([u2, h2], dim=1), cond), **attn_kw)

        u1 = self.up1(self._upsample_like(d2, h1))
        d1 = self.dec1(torch.cat([u1, h1], dim=1), cond)

        u0 = self.up0(self._upsample_like(d1, h0))
        d0 = self.dec0(torch.cat([u0, h0], dim=1), cond)

        t_view = t.to(dtype=x_t.dtype).view(-1, 1, 1, 1)
        return self.out_conv(F.silu(self.out_norm(d0))) - (1.0 - t_view) * x_t


class ElasticInkFlowLineModel(nn.Module):
    """End-to-end Stage 3 continuous text-line Flow Matching model."""

    def __init__(self, config: Optional[ElasticLineConfig] = None) -> None:
        super().__init__()
        self.config = config or ElasticLineConfig.base()
        self.style_encoder = ContentNormalizedStyleEncoder(self.config.style)
        self.seq_encoder = GlyphSequenceEncoder(
            d_content=self.config.d_content,
            num_vbands=self.config.num_vbands,
            num_hbands=self.config.num_hbands,
            num_heads=min(self.config.num_heads, 4),
            num_layers=self.config.seq_layers,
        )
        self.unet = ElasticLineUNet(self.config)

        # Writer-specific horizontal pacing head (predicts beta in [0.55, 1.55]; zero GT leakage!)
        d_s = self.config.style.d_style
        self.pacing_head = nn.Sequential(
            nn.Linear(d_s, d_s // 2),
            nn.SiLU(),
            nn.Linear(d_s // 2, 1),
        )
        nn.init.zeros_(self.pacing_head[-1].weight)
        nn.init.zeros_(self.pacing_head[-1].bias)

        self.boundary_head: Optional[MonotonicElasticBoundaryHead] = (
            MonotonicElasticBoundaryHead(self.config.d_content, d_s)
            if self.config.use_monotonic_boundary
            else None
        )

    @staticmethod
    def density_to_flow(d: torch.Tensor) -> torch.Tensor:
        return d * 2.0 - 1.0

    @staticmethod
    def flow_to_density(x: torch.Tensor) -> torch.Tensor:
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

    def encode_style(
        self,
        ref_imgs: torch.Tensor,
        ref_canons: Optional[torch.Tensor] = None,
        *,
        ref_valid: Optional[torch.Tensor] = None,
        has_canon: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.style_encoder(ref_imgs, ref_canons, ref_valid=ref_valid, has_canon=has_canon)

    def null_style(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tok = self.style_encoder.null_style_tokens.expand(batch_size, -1, -1)
        return tok, tok.mean(dim=1)

    def predict_pacing(self, style_global: torch.Tensor) -> torch.Tensor:
        """Predict writer horizontal pacing factor `beta = ink_width / natural_width` in `[0.55, 1.55]`."""
        return 0.55 + 1.0 * torch.sigmoid(self.pacing_head(style_global).squeeze(-1))

    def encode_content(self, pack: LineContentPack) -> torch.Tensor:
        return self.seq_encoder(pack.unique_glyphs, pack.char_indices, pack.char_valid)

    def encode_content_with_summary(self, pack: LineContentPack) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.seq_encoder.forward_with_summary(pack.unique_glyphs, pack.char_indices, pack.char_valid)

    def predict_boundaries(
        self,
        char_summary: torch.Tensor,
        style_global: torch.Tensor,
        content_pack: LineContentPack,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.boundary_head is None:
            return content_pack.char_centers_u, content_pack.char_widths_u
        return self.boundary_head(char_summary, style_global, content_pack.char_widths_u, content_pack.char_valid)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        content_pack: LineContentPack,
        style_tokens: torch.Tensor,
        style_global: torch.Tensor,
        *,
        content_tokens: Optional[torch.Tensor] = None,
        char_summary: Optional[torch.Tensor] = None,
        content_dropped: Optional[torch.Tensor] = None,
        neatness: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if content_tokens is None:
            ct, csum = self.encode_content_with_summary(content_pack)
        else:
            ct = content_tokens
            csum = char_summary
        pred_c, pred_w = None, None
        if self.boundary_head is not None and csum is not None:
            pred_c, pred_w = self.boundary_head(
                csum, style_global, content_pack.char_widths_u, content_pack.char_valid
            )
            if content_dropped is not None and bool(content_dropped.any().item()):
                pred_c = torch.where(content_dropped[:, None], content_pack.char_centers_u, pred_c)
                pred_w = torch.where(content_dropped[:, None], content_pack.char_widths_u, pred_w)
        return self.unet(
            x_t,
            t,
            ct,
            content_pack,
            style_tokens,
            style_global,
            content_dropped=content_dropped,
            char_centers_u_override=pred_c,
            char_widths_u_override=pred_w,
            neatness=neatness,
        )

    def load_style_encoder_from_stage2a(self, ckpt_path: str | object) -> int:
        """Warm-start `ContentNormalizedStyleEncoder` directly from a Stage 2A checkpoint."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        prefix = "style_encoder."
        se_sd = {k[len(prefix) :]: v for k, v in sd.items() if k.startswith(prefix)}
        if not se_sd:
            raise ValueError(f"No `style_encoder.*` keys found in {ckpt_path}")
        self.style_encoder.load_state_dict(se_sd, strict=True)
        return len(se_sd)

    def load_backbone_from_stage2a(self, ckpt_path: str | object) -> Dict[str, int]:
        """Warm-start BOTH `style_encoder` AND all shape-matching U-Net ResBlocks/Conv/StyleAttn
        weights from a trained Stage 2A checkpoint (`stage2a_ms_rdfm_ema.pt`), preserving crisp
        1.5px Chinese stroke denoising from Step 1!"""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_sd = ck.get("state_dict", ck)
        dst_sd = self.state_dict()
        loaded = 0
        partial = 0
        for k, v in src_sd.items():
            if k in dst_sd and dst_sd[k].shape == v.shape:
                dst_sd[k] = v.to(dtype=dst_sd[k].dtype)
                loaded += 1
            elif k == "unet.in_conv.weight" and "unet.in_conv.weight" in dst_sd:
                # Copy channel 0 (`x_t`) weights directly; keep coord channels small random init
                dst_sd[k] = dst_sd[k].clone()
                dst_sd[k][:, 0:1, :, :] = v[:, 0:1, :, :].to(dtype=dst_sd[k].dtype)
                partial += 1
        self.load_state_dict(dst_sd, strict=True)
        return {"exact_keys": loaded, "partial_keys": partial, "total_dst_keys": len(dst_sd)}

    def count_parameters(self) -> Dict[str, int]:
        se = sum(p.numel() for p in self.style_encoder.parameters())
        sq = sum(p.numel() for p in self.seq_encoder.parameters())
        un = sum(p.numel() for p in self.unet.parameters())
        ph = sum(p.numel() for p in self.pacing_head.parameters())
        bh = sum(p.numel() for p in self.boundary_head.parameters()) if self.boundary_head is not None else 0
        return {
            "style_encoder": se,
            "seq_encoder": sq,
            "unet": un,
            "pacing_head": ph,
            "boundary_head": bh,
            "total": se + sq + un + ph + bh,
        }


# ---------------------------------------------------------------------------
# 5. Stage 3 Training Losses (Single FM + Unbiased Pairwise MS-RDFM + Pacing) & ODE Sampler
# ---------------------------------------------------------------------------


def _drop_style_line(
    model: ElasticInkFlowLineModel,
    style_tokens: torch.Tensor,
    style_global: torch.Tensor,
    drop_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if not bool(drop_mask.any().item()):
        return style_tokens, style_global
    nt, ng = model.null_style(style_tokens.shape[0])
    return (
        torch.where(drop_mask.view(-1, 1, 1), nt, style_tokens),
        torch.where(drop_mask.view(-1, 1), ng, style_global),
    )


def compute_line_single_flow_loss(
    model: ElasticInkFlowLineModel,
    target_img: torch.Tensor,  # [B, 1, 64, W]
    content_pack: LineContentPack,
    ref_imgs: torch.Tensor,
    ref_canons: Optional[torch.Tensor],
    cfg: RDFMConfig,
    *,
    ref_has_canon: Optional[torch.Tensor] = None,
    true_ink_widths: Optional[torch.Tensor] = None,
    neatness: Optional[torch.Tensor] = None,
    neatness_drop_prob: float = 0.10,
    pacing_loss_weight: float = 0.05,
    generator: Optional[torch.Generator] = None,
) -> FlowLossBreakdown:
    """Single-writer continuous-line Rectified Flow loss with Dual-CFG + Writer Pacing supervision."""
    x1 = model.density_to_flow(target_img)
    bsz, device, dtype = x1.shape[0], x1.device, x1.dtype

    st, sg = model.encode_style(ref_imgs, ref_canons, has_canon=ref_has_canon)
    loss_pacing = x1.new_zeros(())
    if true_ink_widths is not None and pacing_loss_weight > 0.0:
        pred_beta = model.predict_pacing(sg)
        true_beta = (true_ink_widths.to(device=device, dtype=torch.float32) / content_pack.natural_width.clamp_min(16.0)).clamp(0.55, 1.55)
        loss_pacing = F.smooth_l1_loss(pred_beta.float(), true_beta)

    u = torch.rand((bsz,), device=device, dtype=dtype, generator=generator)
    shift = max(float(cfg.time_shift), 1.0)
    t = u / (u + shift * (1.0 - u)).clamp_min(1e-6) if shift > 1.0 else u
    t = t * (1.0 - cfg.min_t_pos) + cfg.min_t_pos

    content_dropped = torch.zeros((bsz,), device=device, dtype=torch.bool)
    if model.training:
        if cfg.style_cfg_drop_prob > 0.0:
            drop_s = torch.rand((bsz,), device=device, generator=generator) < cfg.style_cfg_drop_prob
            st, sg = _drop_style_line(model, st, sg, drop_s)
        if cfg.content_cfg_drop_prob > 0.0:
            content_dropped = torch.rand((bsz,), device=device, generator=generator) < cfg.content_cfg_drop_prob

    neat_in = neatness
    if neat_in is not None:
        neat_in = neat_in.to(device=device, dtype=torch.float32)
        if model.training and neatness_drop_prob > 0.0:
            drop_n = torch.rand((bsz,), device=device, generator=generator) < float(neatness_drop_prob)
            neat_in = torch.where(drop_n, torch.full_like(neat_in, 0.5), neat_in)

    eps = torch.randn(x1.shape, device=device, dtype=dtype, generator=generator)
    t_view = t.view(bsz, 1, 1, 1)
    x_t = (1.0 - t_view) * eps + t_view * x1
    target_v = x1 - eps
    pred_v = model.predict_velocity(
        x_t, t, content_pack, st, sg, content_dropped=content_dropped, neatness=neat_in
    )

    # Conditioning-only unbiased active-span weighting (focuses 3.5x gradient on ink span vs right padding)
    span_mask = ElasticLineUNet._build_coord_channels(
        x_t, content_pack.active_width_px, content_pack.x_margin_px
    )[:, 2:3, :, :]
    span_w = 1.0 + 2.5 * span_mask
    loss_fm = ((pred_v - target_v).pow(2) * span_w).mean() / span_w.mean().clamp_min(1e-6)
    total = loss_fm + float(pacing_loss_weight) * loss_pacing
    zero = loss_fm.new_zeros(())
    return FlowLossBreakdown(
        total=total,
        loss_fm=loss_fm,
        loss_diff=zero,
        metrics={
            "loss_total": float(total.item()),
            "loss_fm": float(loss_fm.item()),
            "loss_diff": 0.0,
            "loss_pacing": float(loss_pacing.item()),
        },
    )


def _compute_style_supcon_loss(
    model: ElasticInkFlowLineModel,
    ref_a_imgs: torch.Tensor,
    ref_a_canons: Optional[torch.Tensor],
    ref_b_imgs: torch.Tensor,
    ref_b_canons: Optional[torch.Tensor],
    *,
    ref_a_has_canon: Optional[torch.Tensor] = None,
    ref_b_has_canon: Optional[torch.Tensor] = None,
    temperature: float = 0.15,
) -> torch.Tensor:
    """Two-view InfoNCE / NT-Xent writer identity contrastive loss by splitting each writer's
    reference set into two disjoint halves (zero extra data I/O, strengthens Line Gate 2/3!)."""
    n_ref = int(ref_a_imgs.shape[1])
    if n_ref < 4:
        return ref_a_imgs.new_zeros(())
    half = n_ref // 2
    imgs_all = torch.cat([ref_a_imgs, ref_b_imgs], dim=0)  # [2B, R, 1, 64, 64]
    cans_all = (
        torch.cat([ref_a_canons, ref_b_canons], dim=0)
        if (ref_a_canons is not None and ref_b_canons is not None)
        else None
    )
    hc_all = (
        torch.cat([ref_a_has_canon, ref_b_has_canon], dim=0)
        if (ref_a_has_canon is not None and ref_b_has_canon is not None)
        else None
    )
    _, g1 = model.encode_style(
        imgs_all[:, :half],
        cans_all[:, :half] if cans_all is not None else None,
        has_canon=hc_all[:, :half] if hc_all is not None else None,
    )
    _, g2 = model.encode_style(
        imgs_all[:, half : 2 * half],
        cans_all[:, half : 2 * half] if cans_all is not None else None,
        has_canon=hc_all[:, half : 2 * half] if hc_all is not None else None,
    )
    z1 = F.normalize(g1.float(), dim=-1)
    z2 = F.normalize(g2.float(), dim=-1)
    logits = (z1 @ z2.transpose(0, 1)) / float(temperature)
    labels = torch.arange(z1.shape[0], device=z1.device, dtype=torch.long)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.transpose(0, 1), labels))


def compute_line_pairwise_flow_loss(
    model: ElasticInkFlowLineModel,
    target_a: torch.Tensor,
    target_b: torch.Tensor,
    pack_a: LineContentPack,
    pack_b: LineContentPack,
    ref_a_imgs: torch.Tensor,
    ref_a_canons: Optional[torch.Tensor],
    ref_b_imgs: torch.Tensor,
    ref_b_canons: Optional[torch.Tensor],
    cfg: RDFMConfig,
    *,
    ref_a_has_canon: Optional[torch.Tensor] = None,
    ref_b_has_canon: Optional[torch.Tensor] = None,
    true_ink_widths_a: Optional[torch.Tensor] = None,
    true_ink_widths_b: Optional[torch.Tensor] = None,
    gt_char_widths_a: Optional[torch.Tensor] = None,
    gt_char_widths_b: Optional[torch.Tensor] = None,
    neatness_a: Optional[torch.Tensor] = None,
    neatness_b: Optional[torch.Tensor] = None,
    neatness_drop_prob: float = 0.10,
    pacing_loss_weight: float = 0.05,
    boundary_loss_weight: float = 0.08,
    style_supcon_weight: float = 0.0,
    generator: Optional[torch.Generator] = None,
) -> FlowLossBreakdown:
    """Exact unbiased Light-Origin `MS-RDFM` pairwise Flow Matching loss for continuous lines."""
    x_a = model.density_to_flow(target_a)
    x_b = model.density_to_flow(target_b)
    bsz, device, dtype = x_a.shape[0], x_a.device, x_a.dtype

    st_a, sg_a = model.encode_style(ref_a_imgs, ref_a_canons, has_canon=ref_a_has_canon)
    st_b, sg_b = model.encode_style(ref_b_imgs, ref_b_canons, has_canon=ref_b_has_canon)

    loss_pacing = x_a.new_zeros(())
    if true_ink_widths_a is not None and true_ink_widths_b is not None and pacing_loss_weight > 0.0:
        pa = model.predict_pacing(sg_a)
        pb = model.predict_pacing(sg_b)
        ta = (true_ink_widths_a.to(device=device, dtype=torch.float32) / pack_a.natural_width.clamp_min(16.0)).clamp(0.55, 1.55)
        tb = (true_ink_widths_b.to(device=device, dtype=torch.float32) / pack_b.natural_width.clamp_min(16.0)).clamp(0.55, 1.55)
        loss_pacing = 0.5 * (F.smooth_l1_loss(pa.float(), ta) + F.smooth_l1_loss(pb.float(), tb))

    loss_supcon = x_a.new_zeros(())
    if style_supcon_weight > 0.0 and bsz >= 2:
        loss_supcon = _compute_style_supcon_loss(
            model,
            ref_a_imgs,
            ref_a_canons,
            ref_b_imgs,
            ref_b_canons,
            ref_a_has_canon=ref_a_has_canon,
            ref_b_has_canon=ref_b_has_canon,
        )

    if cfg.mode in ("rdfm", "ms_rdfm", "b3_origin") and cfg.origin_prob > 0.0:
        k_orig = max(1, min(bsz, int(round(bsz * float(cfg.origin_prob)))))
        is_origin = torch.zeros((bsz,), device=device, dtype=torch.bool)
        is_origin[:k_orig] = True
    else:
        is_origin = torch.zeros((bsz,), device=device, dtype=torch.bool)

    u_pos = torch.rand((bsz,), device=device, dtype=dtype, generator=generator)
    shift = max(float(cfg.time_shift), 1.0)
    t_pos = u_pos / (u_pos + shift * (1.0 - u_pos)).clamp_min(1e-6) if shift > 1.0 else u_pos
    t_pos = t_pos * (1.0 - cfg.min_t_pos) + cfg.min_t_pos
    t = torch.where(is_origin, torch.zeros_like(t_pos), t_pos)

    eps_a = torch.randn(x_a.shape, device=device, dtype=dtype, generator=generator)
    eps_b_ind = torch.randn(x_b.shape, device=device, dtype=dtype, generator=generator)
    if cfg.mode in ("rdfm", "ms_rdfm"):
        eps_b = torch.where(is_origin.view(bsz, 1, 1, 1), eps_a, eps_b_ind)
    else:
        eps_b = eps_b_ind

    allow_cfg = ~is_origin
    drop_ca = torch.zeros((bsz,), device=device, dtype=torch.bool)
    drop_cb = torch.zeros((bsz,), device=device, dtype=torch.bool)
    if model.training and bool(allow_cfg.any().item()):
        if cfg.style_cfg_drop_prob > 0.0:
            drop_sa = (torch.rand((bsz,), device=device, generator=generator) < cfg.style_cfg_drop_prob) & allow_cfg
            drop_sb = (torch.rand((bsz,), device=device, generator=generator) < cfg.style_cfg_drop_prob) & allow_cfg
            st_a, sg_a = _drop_style_line(model, st_a, sg_a, drop_sa)
            st_b, sg_b = _drop_style_line(model, st_b, sg_b, drop_sb)
        if cfg.content_cfg_drop_prob > 0.0:
            drop_ca = (torch.rand((bsz,), device=device, generator=generator) < cfg.content_cfg_drop_prob) & allow_cfg
            drop_cb = (torch.rand((bsz,), device=device, generator=generator) < cfg.content_cfg_drop_prob) & allow_cfg

    t_view = t.view(bsz, 1, 1, 1)
    xt_a = (1.0 - t_view) * eps_a + t_view * x_a
    xt_b = (1.0 - t_view) * eps_b + t_view * x_b
    u_a, u_b = x_a - eps_a, x_b - eps_b

    pack_cat = pack_a.concat(pack_b)
    ct_cat, csum_cat = model.encode_content_with_summary(pack_cat)

    loss_boundary = x_a.new_zeros(())
    if (
        model.boundary_head is not None
        and gt_char_widths_a is not None
        and gt_char_widths_b is not None
        and boundary_loss_weight > 0.0
    ):
        _, pw_a = model.boundary_head(csum_cat[:bsz], sg_a, pack_a.char_widths_u, pack_a.char_valid)
        _, pw_b = model.boundary_head(csum_cat[bsz:], sg_b, pack_b.char_widths_u, pack_b.char_valid)
        va = pack_a.char_valid.float()
        vb = pack_b.char_valid.float()
        la_b = (F.l1_loss(pw_a.float(), gt_char_widths_a.to(device=device, dtype=torch.float32), reduction="none") * va).sum() / va.sum().clamp_min(1.0)
        lb_b = (F.l1_loss(pw_b.float(), gt_char_widths_b.to(device=device, dtype=torch.float32), reduction="none") * vb).sum() / vb.sum().clamp_min(1.0)
        loss_boundary = 0.5 * (la_b + lb_b)

    neat_cat: Optional[torch.Tensor] = None
    if neatness_a is not None and neatness_b is not None:
        na = neatness_a.to(device=device, dtype=torch.float32)
        nb = neatness_b.to(device=device, dtype=torch.float32)
        if model.training and neatness_drop_prob > 0.0 and bool(allow_cfg.any().item()):
            dna = (torch.rand((bsz,), device=device, generator=generator) < float(neatness_drop_prob)) & allow_cfg
            dnb = (torch.rand((bsz,), device=device, generator=generator) < float(neatness_drop_prob)) & allow_cfg
            na = torch.where(dna, torch.full_like(na, 0.5), na)
            nb = torch.where(dnb, torch.full_like(nb, 0.5), nb)
        neat_cat = torch.cat([na, nb], dim=0)

    v_cat = model.predict_velocity(
        torch.cat([xt_a, xt_b], dim=0),
        torch.cat([t, t], dim=0),
        pack_cat,
        torch.cat([st_a, st_b], dim=0),
        torch.cat([sg_a, sg_b], dim=0),
        content_tokens=ct_cat,
        char_summary=csum_cat,
        content_dropped=torch.cat([drop_ca, drop_cb], dim=0),
        neatness=neat_cat,
    )
    v_a, v_b = v_cat[:bsz], v_cat[bsz:]
    span_ma = ElasticLineUNet._build_coord_channels(
        xt_a, pack_a.active_width_px, pack_a.x_margin_px
    )[:, 2:3, :, :]
    span_mb = ElasticLineUNet._build_coord_channels(
        xt_b, pack_b.active_width_px, pack_b.x_margin_px
    )[:, 2:3, :, :]
    sw_a = 1.0 + 2.5 * span_ma
    sw_b = 1.0 + 2.5 * span_mb
    loss_fm = 0.5 * (
        ((v_a - u_a).pow(2) * sw_a).mean() / sw_a.mean().clamp_min(1e-6)
        + ((v_b - u_b).pow(2) * sw_b).mean() / sw_b.mean().clamp_min(1e-6)
    )

    zero = loss_fm.new_zeros(())
    loss_diff = zero
    diff_weight = 0.0
    if cfg.mode in ("rdfm", "ms_rdfm") and bool(is_origin.any().item()):
        origin_frac = float(is_origin.float().mean().item())
        pd_orig = (v_b - v_a)[is_origin]
        td_orig = (u_b - u_a)[is_origin]
        # Unbiased conditioning-only active-span union weighting focuses MS-RDFM onto real ink differences!
        span_u = 1.0 + 3.0 * torch.maximum(span_ma[is_origin], span_mb[is_origin])
        span_u_norm = span_u / span_u.mean().clamp_min(1e-6)
        if cfg.mode == "rdfm":
            loss_diff = ((pd_orig - td_orig).pow(2) * span_u_norm).mean()
        else:
            ms_loss = zero
            for sig, w_s in zip(cfg.pyramid_sigmas, cfg.pyramid_weights):
                if float(w_s) <= 0.0:
                    continue
                if float(sig) <= 1e-6:
                    scale_mse = ((pd_orig - td_orig).pow(2) * span_u_norm).mean()
                else:
                    scale_mse = (
                        (gaussian_blur_2d(pd_orig, float(sig)) - gaussian_blur_2d(td_orig, float(sig))).pow(2)
                        * span_u_norm
                    ).mean()
                ms_loss = ms_loss + float(w_s) * scale_mse
            loss_diff = ms_loss
        diff_weight = float(cfg.lambda_origin) * origin_frac

    total = (
        loss_fm
        + diff_weight * loss_diff
        + float(pacing_loss_weight) * loss_pacing
        + float(boundary_loss_weight) * loss_boundary
        + float(style_supcon_weight) * loss_supcon
    )
    return FlowLossBreakdown(
        total=total,
        loss_fm=loss_fm,
        loss_diff=loss_diff,
        metrics={
            "loss_total": float(total.item()),
            "loss_fm": float(loss_fm.item()),
            "loss_diff": float(loss_diff.item()),
            "loss_pacing": float(loss_pacing.item()),
            "loss_boundary": float(loss_boundary.item()),
            "loss_supcon": float(loss_supcon.item()),
        },
    )


@torch.no_grad()
def sample_elastic_line_ode(
    model: ElasticInkFlowLineModel,
    content_pack: LineContentPack,
    style_tokens: torch.Tensor,
    style_global: torch.Tensor,
    *,
    canvas_width: Optional[int] = None,
    steps: int = 16,
    solver: str = "heun",
    cfg_scale: float = 2.4,
    content_cfg_scale: float = 2.0,
    noise: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
    time_shift: float = 2.5,
    neatness: Optional[float | torch.Tensor] = None,
) -> torch.Tensor:
    """Deterministic Dual-CFG ODE sampler for `ElasticInkFlowLineModel` (ZERO GT width leakage)."""
    was_training = model.training
    model.eval()
    try:
        bsz = style_tokens.shape[0]
        device = style_tokens.device
        dtype = style_tokens.dtype
        pack = content_pack.to(device)

        if canvas_width is None:
            raw_max = int(math.ceil(float(pack.active_width_px.max().item()) + 2.0 * pack.x_margin_px + 16.0))
            w_canvas = max(64, min(1280, ((raw_max + 15) // 16) * 16))
        else:
            w_canvas = max(64, ((int(canvas_width) + 15) // 16) * 16)

        if noise is not None:
            x = noise.to(device=device, dtype=dtype).clone()
        else:
            gen = torch.Generator(device=device)
            if seed is not None:
                gen.manual_seed(int(seed))
            x = torch.randn((bsz, 1, 64, w_canvas), device=device, dtype=dtype, generator=gen)

        # Precompute content tokens & char summary ONCE across all ODE steps (huge inference speedup!)
        ct, csum = model.encode_content_with_summary(pack)
        use_s = abs(float(cfg_scale) - 1.0) > 1e-5
        use_c = abs(float(content_cfg_scale) - 1.0) > 1e-5
        null_st, null_sg = model.null_style(bsz) if (use_s or use_c) else (None, None)

        pack_2 = pack.concat(pack) if (use_s and not use_c) else None
        pack_3 = pack.concat(pack).concat(pack) if use_c else None
        ct_2 = torch.cat([ct, ct], dim=0) if (use_s and not use_c) else None
        ct_3 = torch.cat([ct, ct, ct], dim=0) if use_c else None
        csum_2 = torch.cat([csum, csum], dim=0) if (use_s and not use_c) else None
        csum_3 = torch.cat([csum, csum, csum], dim=0) if use_c else None
        drop_none = torch.zeros((bsz,), device=device, dtype=torch.bool)
        drop_3 = torch.cat(
            [torch.ones((bsz,), device=device, dtype=torch.bool), drop_none, drop_none], dim=0
        ) if use_c else None

        neat_t: Optional[torch.Tensor] = None
        if neatness is not None:
            if isinstance(neatness, torch.Tensor):
                neat_t = neatness.to(device=device, dtype=torch.float32).view(-1)
                if neat_t.shape[0] == 1 and bsz > 1:
                    neat_t = neat_t.expand(bsz)
            else:
                neat_t = torch.full((bsz,), float(neatness), device=device, dtype=torch.float32)
        neat_neutral = torch.full((bsz,), 0.5, device=device, dtype=torch.float32) if neat_t is not None else None
        neat_2 = torch.cat([neat_neutral, neat_t], dim=0) if (neat_t is not None and neat_neutral is not None) else None
        neat_3 = torch.cat([neat_neutral, neat_t, neat_t], dim=0) if (neat_t is not None and neat_neutral is not None) else None

        def _vel(x_cur: torch.Tensor, t_val: float) -> torch.Tensor:
            t_vec = torch.full((bsz,), float(t_val), device=device, dtype=dtype)
            if not use_s and not use_c:
                return model.predict_velocity(
                    x_cur, t_vec, pack, style_tokens, style_global, content_tokens=ct, char_summary=csum, neatness=neat_t
                )
            assert null_st is not None and null_sg is not None
            if not use_c:
                assert pack_2 is not None and ct_2 is not None and csum_2 is not None
                v_all = model.predict_velocity(
                    torch.cat([x_cur, x_cur], dim=0),
                    torch.cat([t_vec, t_vec], dim=0),
                    pack_2,
                    torch.cat([null_st, style_tokens], dim=0),
                    torch.cat([null_sg, style_global], dim=0),
                    content_tokens=ct_2,
                    char_summary=csum_2,
                    neatness=neat_2,
                )
                vu, vc = v_all[:bsz], v_all[bsz:]
                return vu + float(cfg_scale) * (vc - vu)
            assert pack_3 is not None and ct_3 is not None and csum_3 is not None and drop_3 is not None
            v_all = model.predict_velocity(
                torch.cat([x_cur, x_cur, x_cur], dim=0),
                torch.cat([t_vec, t_vec, t_vec], dim=0),
                pack_3,
                torch.cat([null_st, null_st, style_tokens], dim=0),
                torch.cat([null_sg, null_sg, style_global], dim=0),
                content_tokens=ct_3,
                char_summary=csum_3,
                content_dropped=drop_3,
                neatness=neat_3,
            )
            v_uu, v_cu, v_cs = v_all[:bsz], v_all[bsz : 2 * bsz], v_all[2 * bsz :]
            return v_uu + float(content_cfg_scale) * (v_cu - v_uu) + float(cfg_scale) * (v_cs - v_cu)

        n_steps = max(1, int(steps))
        us = torch.linspace(0.0, 1.0, n_steps + 1).tolist()
        shift = max(float(time_shift), 1.0)
        ts = [u / max(u + shift * (1.0 - u), 1e-6) for u in us] if shift > 1.0 else us

        for i in range(n_steps):
            t0, t1 = ts[i], ts[i + 1]
            dt = t1 - t0
            v0 = _vel(x, t0)
            if solver == "heun" and i < n_steps - 1:
                v1 = _vel(x + dt * v0, t1)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0

        dens = model.flow_to_density(x)
        return torch.where(dens < 0.02, torch.zeros_like(dens), dens)
    finally:
        if was_training:
            model.train()
