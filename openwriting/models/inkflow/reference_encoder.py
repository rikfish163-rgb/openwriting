"""Content-Normalized Local Visual Style Memory for OpenWriting-v2.

Eliminates BOTH fatal failures of Phase 1-4:
1. NO Bayesian precision-reliability gating or KL posterior compression (which drove
   `global_reliability` to `6.5e-10` and collapsed `global_mean` to a constant!).
2. NO raw RGB patch K/V passthrough into the generator (which leaks radicals/characters
   from reference text A into target text B!).

Instead:
- Shared lightweight GroupNorm ResNet `E(.)` encodes each reference character ink field `I_i`
  and its paired canonical printed glyph `C_i = Glyph(c_i)`.
- Local deviation fusion `D_i = A(F_i, F_i - P_i, P_i)` extracts content-normalized personal
  writing traits (radical ratios, slant/kangjian tilt, turn sharpness, hook flare, tapering).
  Supports a transcript-free fallback (`canonical_mask = False`) using a learned null glyph
  feature so casual un-transcribed photos remain supported.
- Permutation-invariant Learnable-Query Set Pooling compresses all `{D_i}_{i=1}^N` into a
  compact memory `S_ref: [B, K, d_style]` (`K = 16 or 32`) + global summary `g_style: [B, d_style]`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8
    while groups > 1 and ch % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, ch)


class _ConvResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = _gn(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = _gn(out_ch)
        self.skip = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                _gn(out_ch),
            )
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


@dataclass
class StyleEncoderConfig:
    """Configuration for ContentNormalizedStyleEncoder."""

    base_channels: int = 32
    feat_dim: int = 128
    d_style: int = 128
    num_style_tokens: int = 24
    num_heads: int = 4
    grid_pool_size: int = 4  # 4x4 = 16 local tokens per reference char
    canonical_drop_prob: float = 0.15  # trains transcript-free fallback gently
    dropout: float = 0.0

    @classmethod
    def poc(cls) -> "StyleEncoderConfig":
        """Compact ~1.8M-param encoder for 48h PoC (128x128)."""
        return cls(
            base_channels=32,
            feat_dim=128,
            d_style=128,
            num_style_tokens=24,
            num_heads=4,
            grid_pool_size=4,
            canonical_drop_prob=0.15,
        )

    @classmethod
    def full(cls) -> "StyleEncoderConfig":
        """Scaled ~5M-param encoder for Chinese lines & multi-script deployment."""
        return cls(
            base_channels=48,
            feat_dim=192,
            d_style=256,
            num_style_tokens=32,
            num_heads=8,
            grid_pool_size=4,
            canonical_drop_prob=0.15,
        )


class ContentNormalizedStyleEncoder(nn.Module):
    """Permutation-invariant content-normalized visual style memory encoder."""

    def __init__(self, config: Optional[StyleEncoderConfig] = None) -> None:
        super().__init__()
        self.config = config or StyleEncoderConfig.poc()
        c = self.config.base_channels
        d_f = self.config.feat_dim
        d_s = self.config.d_style

        # Shared visual backbone E(.): [M, 1, 128, 128] -> [M, feat_dim, 16, 16]
        self.backbone = nn.Sequential(
            nn.Conv2d(1, c, kernel_size=3, stride=2, padding=1, bias=False),  # 64x64
            _gn(c),
            nn.SiLU(),
            _ConvResBlock(c, c * 2, stride=2),  # 32x32
            _ConvResBlock(c * 2, d_f, stride=2),  # 16x16
            _ConvResBlock(d_f, d_f, stride=1),  # 16x16
        )

        # Learned null canonical map for transcript-free fallback.
        self.null_canon_feat = nn.Parameter(torch.zeros(1, d_f, 1, 1))

        # Local deviation fusion A(F_i, F_i - P_i, P_i) -> [M, d_style, 4, 4]
        self.diff_fuse = nn.Sequential(
            nn.Conv2d(d_f * 3, d_s, kernel_size=3, padding=1, bias=False),
            _gn(d_s),
            nn.SiLU(),
            _ConvResBlock(d_s, d_s, stride=1),
        )
        self.spatial_pool = nn.AdaptiveAvgPool2d(
            (self.config.grid_pool_size, self.config.grid_pool_size)
        )
        # Learnable 2D local grid position embedding (preserves radical-zone geometry:
        # top/bottom/left/right stroke habits without leaking character identity).
        n_grid = self.config.grid_pool_size * self.config.grid_pool_size
        self.grid_pos_emb = nn.Parameter(torch.randn(1, 1, n_grid, d_s) * 0.02)

        # Permutation-invariant Learnable-Query Set Pooling: [B, N*G, d_s] -> [B, K, d_s]
        self.style_queries = nn.Parameter(
            torch.randn(1, self.config.num_style_tokens, d_s) * 0.02
        )
        self.pool_norm_q = nn.LayerNorm(d_s)
        self.pool_norm_kv = nn.LayerNorm(d_s)
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=d_s,
            num_heads=self.config.num_heads,
            dropout=self.config.dropout,
            batch_first=True,
        )
        self.pool_ffn_norm = nn.LayerNorm(d_s)
        self.pool_ffn = nn.Sequential(
            nn.Linear(d_s, d_s * 2),
            nn.GELU(),
            nn.Linear(d_s * 2, d_s),
        )

        # Self-attention refinement across the K pooled style memory slots.
        self.mem_norm1 = nn.LayerNorm(d_s)
        self.mem_self_attn = nn.MultiheadAttention(
            embed_dim=d_s,
            num_heads=self.config.num_heads,
            dropout=self.config.dropout,
            batch_first=True,
        )
        self.mem_norm2 = nn.LayerNorm(d_s)
        self.mem_ffn = nn.Sequential(
            nn.Linear(d_s, d_s * 2),
            nn.GELU(),
            nn.Linear(d_s * 2, d_s),
        )
        self.out_norm = nn.LayerNorm(d_s)
        self.global_norm = nn.LayerNorm(d_s)

        # Unconditional null style memory for CFG drop.
        self.null_style_tokens = nn.Parameter(
            torch.zeros(1, self.config.num_style_tokens, d_s)
        )

    def encode_pair_features(
        self,
        ref_imgs: torch.Tensor,
        ref_canons: Optional[torch.Tensor] = None,
        *,
        has_canon: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute per-reference local deviation tokens `[B, N, G, d_style]`.

        Args:
            ref_imgs: `[B, N, 1, H, W]` calibrated ink density in `[0, 1]`.
            ref_canons: optional `[B, N, 1, H, W]` paired canonical printed glyphs.
            has_canon: optional `[B, N]` bool mask indicating valid canonical transcript.
        """
        bsz, n_ref, ch, h, w = ref_imgs.shape
        flat_imgs = ref_imgs.reshape(bsz * n_ref, ch, h, w)
        f_img = self.backbone(flat_imgs)  # [B*N, d_f, h', w']

        if ref_canons is not None:
            flat_can = ref_canons.reshape(bsz * n_ref, ch, h, w)
            f_can = self.backbone(flat_can)
            if has_canon is not None:
                m = has_canon.reshape(bsz * n_ref, 1, 1, 1).to(dtype=f_can.dtype)
                f_can = m * f_can + (1.0 - m) * self.null_canon_feat
            elif self.training and self.config.canonical_drop_prob > 0.0:
                keep = (
                    torch.rand(bsz, 1, 1, 1, 1, device=ref_imgs.device)
                    >= self.config.canonical_drop_prob
                ).expand(bsz, n_ref, 1, 1, 1).reshape(bsz * n_ref, 1, 1, 1).to(f_can.dtype)
                f_can = keep * f_can + (1.0 - keep) * self.null_canon_feat
        else:
            f_can = self.null_canon_feat.expand_as(f_img)

        fused = self.diff_fuse(torch.cat([f_img, f_img - f_can, f_can], dim=1))
        pooled = self.spatial_pool(fused)  # [B*N, d_s, g, g]
        n_grid = self.config.grid_pool_size * self.config.grid_pool_size
        tokens = pooled.flatten(2).transpose(1, 2).reshape(bsz, n_ref, n_grid, self.config.d_style)
        return tokens + self.grid_pos_emb

    def forward(
        self,
        ref_imgs: torch.Tensor,
        ref_canons: Optional[torch.Tensor] = None,
        *,
        ref_valid: Optional[torch.Tensor] = None,
        has_canon: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode a set of reference glyphs into compact permutation-invariant style memory.

        Returns:
            style_tokens: `[B, K, d_style]` for U-Net Cross-Attention.
            style_global: `[B, d_style]` mean-pooled vector for AdaGN modulation.
        """
        bsz, n_ref = ref_imgs.shape[0], ref_imgs.shape[1]
        if n_ref == 0:
            s_tok = self.null_style_tokens.expand(bsz, -1, -1)
            return s_tok, s_tok.mean(dim=1)

        local_tokens = self.encode_pair_features(
            ref_imgs, ref_canons, has_canon=has_canon
        )  # [B, N, G, d_s]
        n_grid = local_tokens.shape[2]
        kv_flat = local_tokens.reshape(bsz, n_ref * n_grid, self.config.d_style)

        key_padding_mask: Optional[torch.Tensor] = None
        all_invalid: Optional[torch.Tensor] = None
        if ref_valid is not None:
            valid_tok = ref_valid.unsqueeze(-1).expand(bsz, n_ref, n_grid).reshape(bsz, n_ref * n_grid)
            all_invalid = ~valid_tok.any(dim=1)
            # Avoid NaN inside MultiheadAttention when an entire batch row is invalid.
            safe_valid = torch.where(all_invalid.unsqueeze(-1), torch.ones_like(valid_tok), valid_tok)
            key_padding_mask = ~safe_valid

        q = self.style_queries.expand(bsz, -1, -1)
        attn_out, _ = self.pool_attn(
            self.pool_norm_q(q),
            self.pool_norm_kv(kv_flat),
            self.pool_norm_kv(kv_flat),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        mem = q + attn_out
        mem = mem + self.pool_ffn(self.pool_ffn_norm(mem))

        mem_n = self.mem_norm1(mem)
        sa_out, _ = self.mem_self_attn(mem_n, mem_n, mem_n, need_weights=False)
        mem = mem + sa_out
        mem = mem + self.mem_ffn(self.mem_norm2(mem))
        mem = self.out_norm(mem)

        if all_invalid is not None and bool(all_invalid.any().item()):
            null_exp = self.null_style_tokens.expand(bsz, -1, -1)
            mem = torch.where(all_invalid.view(bsz, 1, 1), null_exp, mem)

        return mem, self.global_norm(mem.mean(dim=1))
