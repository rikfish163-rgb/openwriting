"""Conditional Multi-Scale Ink-Field U-Net for OpenWriting-v2 (10M–25M PoC -> 30M–60M Lines).

Design invariants:
1. 100% identical train, validation, and inference semantics: pure Gaussian noise
   `eps ~ N(0, I)` -> calibrated ink-density field `X in [0, 1]` (or `[-1, 1]` centered).
2. Zero StrokeBank prototype lock, zero coordinate clamps, zero VAE bottleneck in v2 PoC.
3. Fully convolutional multi-scale spatial pyramid + deep Cross-Attention to `S_ref` so the
   exact same architecture runs natively on `128x128` isolated characters, `64x256..512`
   continuous phrases, AND `64x1024` full handwritten lines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .reference_encoder import ContentNormalizedStyleEncoder, StyleEncoderConfig


def _gn(ch: int) -> nn.GroupNorm:
    groups = 8
    while groups > 1 and ch % groups != 0:
        groups //= 2
    return nn.GroupNorm(groups, ch)


class SinusoidalTimestepMLP(nn.Module):
    """Maps continuous flow time `t in [0, 1]` -> `[B, d_cond]`."""

    def __init__(self, d_cond: int, freq_dim: int = 128) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class AdaGNResBlock(nn.Module):
    """Residual block modulated by `(t_emb + g_style)` via Adaptive GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, d_cond: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gn1 = _gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, out_ch * 2))
        self.gn2 = _gn(out_ch)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.gn1(x)))
        scale, shift = self.cond_proj(cond).chunk(2, dim=-1)
        h = self.gn2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        h = self.conv2(self.drop(F.silu(h)))
        return h + self.skip(x)


class SpatialStyleAttentionBlock(nn.Module):
    """2D self-attention + Cross-Attention to Reference Style Memory `S_ref [B, K, d_style]`."""

    def __init__(
        self,
        ch: int,
        d_style: int,
        num_heads: int = 4,
        with_self_attn: bool = True,
    ) -> None:
        super().__init__()
        self.with_self_attn = with_self_attn
        if with_self_attn:
            self.norm_sa = nn.LayerNorm(ch)
            self.self_attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)
        self.norm_ca_q = nn.LayerNorm(ch)
        self.norm_ca_kv = nn.LayerNorm(d_style)
        self.kv_proj = nn.Linear(d_style, ch * 2)
        self.cross_q = nn.Linear(ch, ch)
        self.cross_out = nn.Linear(ch, ch)
        self.num_heads = num_heads
        self.head_dim = ch // num_heads
        assert ch % num_heads == 0, f"Channel {ch} must be divisible by num_heads {num_heads}"

        self.norm_ffn = nn.LayerNorm(ch)
        self.ffn = nn.Sequential(
            nn.Linear(ch, ch * 2),
            nn.GELU(),
            nn.Linear(ch * 2, ch),
        )

    def forward(self, x: torch.Tensor, style_tokens: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        seq = x.flatten(2).transpose(1, 2)  # [B, H*W, C]

        if self.with_self_attn:
            s_n = self.norm_sa(seq)
            sa, _ = self.self_attn(s_n, s_n, s_n, need_weights=False)
            seq = seq + sa

        # Cross-attention to K style memory tokens
        q = self.cross_q(self.norm_ca_q(seq)).view(b, h * w, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(self.norm_ca_kv(style_tokens)).chunk(2, dim=-1)
        k = k.view(b, style_tokens.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, style_tokens.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        ca = F.scaled_dot_product_attention(q, k, v)
        ca = ca.transpose(1, 2).contiguous().view(b, h * w, c)
        seq = seq + self.cross_out(ca)

        seq = seq + self.ffn(self.norm_ffn(seq))
        return seq.transpose(1, 2).reshape(b, c, h, w)


@dataclass
class InkFlowConfig:
    """Configuration for InkFlowModel (Style Encoder + Conditional U-Net)."""

    channels: Tuple[int, int, int, int] = (48, 96, 192, 256)
    d_cond: int = 256
    num_heads: int = 4
    dropout: float = 0.0
    style_cfg_drop_prob: float = 0.10
    style: StyleEncoderConfig = field(default_factory=StyleEncoderConfig.poc)

    @classmethod
    def tiny(cls) -> "InkFlowConfig":
        """Ultra-fast ~1.5M model for unit tests & CPU checks."""
        return cls(
            channels=(24, 48, 64, 96),
            d_cond=128,
            num_heads=4,
            style=StyleEncoderConfig(
                base_channels=16,
                feat_dim=64,
                d_style=64,
                num_style_tokens=16,
                num_heads=4,
            ),
        )

    @classmethod
    def poc(cls) -> "InkFlowConfig":
        """Compact ~15M model for 48h / 30 CU PoC (`128x128` real ink fields)."""
        return cls(
            channels=(48, 96, 160, 224),
            d_cond=256,
            num_heads=4,
            style=StyleEncoderConfig.poc(),
        )

    @classmethod
    def full(cls) -> "InkFlowConfig":
        """~45M model for Chinese phrases & full `64x1024` text lines."""
        return cls(
            channels=(64, 128, 256, 384),
            d_cond=384,
            num_heads=8,
            style=StyleEncoderConfig.full(),
        )


class InkFlowUNet(nn.Module):
    """Multi-scale Conditional U-Net predicting velocity `v_theta(x_t, t, c_img, S_ref)`."""

    def __init__(self, config: InkFlowConfig) -> None:
        super().__init__()
        self.config = config
        c0, c1, c2, c3 = config.channels
        d_cond = config.d_cond
        d_style = config.style.d_style

        self.time_mlp = SinusoidalTimestepMLP(d_cond)
        self.style_global_proj = nn.Sequential(
            nn.Linear(d_style, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )

        # Input stem concatenates noisy state x_t [1] + target canonical glyph c_img [1]
        self.in_conv = nn.Conv2d(2, c0, kernel_size=3, padding=1)

        # Multi-scale target content pyramid so canonical topology stays sharp at every level
        self.content_s1 = nn.Conv2d(1, c1, kernel_size=3, stride=2, padding=1)  # 64
        self.content_s2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)  # 32
        self.content_s3 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)  # 16

        # Encoder
        self.enc0 = AdaGNResBlock(c0, c0, d_cond, config.dropout)
        self.down0 = nn.Conv2d(c0, c1, kernel_size=3, stride=2, padding=1)  # 128 -> 64

        self.enc1 = AdaGNResBlock(c1, c1, d_cond, config.dropout)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)  # 64 -> 32

        self.enc2 = AdaGNResBlock(c2, c2, d_cond, config.dropout)
        self.attn2 = SpatialStyleAttentionBlock(c2, d_style, config.num_heads, with_self_attn=False)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)  # 32 -> 16

        # Bottleneck at 16x16 (and 8x8 for full-char receptive field!)
        self.enc3 = AdaGNResBlock(c3, c3, d_cond, config.dropout)
        self.down3 = nn.Conv2d(c3, c3, kernel_size=3, stride=2, padding=1)  # 16 -> 8
        self.mid1 = AdaGNResBlock(c3, c3, d_cond, config.dropout)
        self.mid_attn = SpatialStyleAttentionBlock(c3, d_style, config.num_heads, with_self_attn=True)
        self.mid2 = AdaGNResBlock(c3, c3, d_cond, config.dropout)

        # Decoder
        self.up3 = nn.Conv2d(c3, c3, kernel_size=3, padding=1)
        self.dec3 = AdaGNResBlock(c3 * 2, c3, d_cond, config.dropout)
        self.dec3_attn = SpatialStyleAttentionBlock(c3, d_style, config.num_heads, with_self_attn=True)

        self.up2 = nn.Conv2d(c3, c2, kernel_size=3, padding=1)
        self.dec2 = AdaGNResBlock(c2 * 2, c2, d_cond, config.dropout)
        self.dec2_attn = SpatialStyleAttentionBlock(c2, d_style, config.num_heads, with_self_attn=False)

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
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        target_canon: torch.Tensor,
        style_tokens: torch.Tensor,
        style_global: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.time_mlp(t) + self.style_global_proj(style_global)

        # Multi-scale content features
        cf1 = F.silu(self.content_s1(target_canon))
        cf2 = F.silu(self.content_s2(cf1))
        cf3 = F.silu(self.content_s3(cf2))

        h0 = self.enc0(self.in_conv(torch.cat([x_t, target_canon], dim=1)), cond)
        h1 = self.enc1(self.down0(h0) + cf1, cond)
        h2 = self.attn2(self.enc2(self.down1(h1) + cf2, cond), style_tokens)
        h3 = self.enc3(self.down2(h2) + cf3, cond)

        mid = self.down3(h3)
        mid = self.mid1(mid, cond)
        mid = self.mid_attn(mid, style_tokens)
        mid = self.mid2(mid, cond)

        u3 = self.up3(self._upsample_like(mid, h3))
        d3 = self.dec3_attn(self.dec3(torch.cat([u3, h3], dim=1), cond), style_tokens)

        u2 = self.up2(self._upsample_like(d3, h2))
        d2 = self.dec2_attn(self.dec2(torch.cat([u2, h2], dim=1), cond), style_tokens)

        u1 = self.up1(self._upsample_like(d2, h1))
        d1 = self.dec1(torch.cat([u1, h1], dim=1), cond)

        u0 = self.up0(self._upsample_like(d1, h0))
        d0 = self.dec0(torch.cat([u0, h0], dim=1), cond)

        # Clean linear residual `-(1 - t) * x_t`:
        # At t=0, u = X - x_0 so raw_out directly predicts clean ink field X (eliminates
        # high-frequency noise passthrough through GroupNorm/Conv while keeping v_b - v_a
        # mathematically identical and 100% unbiased across all t in [0, 1]).
        t_view = t.to(dtype=x_t.dtype).view(-1, 1, 1, 1)
        return self.out_conv(F.silu(self.out_norm(d0))) - (1.0 - t_view) * x_t


class InkFlowModel(nn.Module):
    """End-to-end InkFlow v2 model coupling `ContentNormalizedStyleEncoder` + `InkFlowUNet`.

    Data representation convention:
    - Input/output targets in dataset are ink density `d in [0, 1]`.
    - Flow operates in centered space `x = 2 * d - 1 in [-1, 1]` for balanced Gaussian transport.
    """

    def __init__(self, config: Optional[InkFlowConfig] = None) -> None:
        super().__init__()
        self.config = config or InkFlowConfig.poc()
        self.style_encoder = ContentNormalizedStyleEncoder(self.config.style)
        self.unet = InkFlowUNet(self.config)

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
        return self.style_encoder(
            ref_imgs, ref_canons, ref_valid=ref_valid, has_canon=has_canon
        )

    def null_style(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        tok = self.style_encoder.null_style_tokens.expand(batch_size, -1, -1)
        return tok, tok.mean(dim=1)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        target_canon: torch.Tensor,
        style_tokens: torch.Tensor,
        style_global: torch.Tensor,
    ) -> torch.Tensor:
        c_flow = self.density_to_flow(target_canon)
        return self.unet(x_t, t, c_flow, style_tokens, style_global)

    def count_parameters(self) -> dict[str, int]:
        se = sum(p.numel() for p in self.style_encoder.parameters())
        un = sum(p.numel() for p in self.unet.parameters())
        return {"style_encoder": se, "unet": un, "total": se + un}
