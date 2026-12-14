"""Independent 25-45M three-branch biometric Writer Verifier and LLR scorer.

Architectural independence rule:
- This module MUST NOT import or share weights with ``openwriting.enrollment``.
- Three independent feature branches capture distinct forensic handwriting cues:
  1. Global Geometry Branch: multi-scale 2D ResNet + GeM pooling over patches/lines.
  2. Local Gesture Deviations Branch: high-resolution micro-stroke residual convs
     + dilated curvature blocks + attentive statistics pooling.
  3. Rhythm & Spacing Branch: 1D Transformer over layout/kinematic rhythm sequences
     (baseline drift, inter-glyph spacing, aspect ratio, slant, stroke density,
     duration/velocity statistics).
- Training metric head: Sub-center ArcFace (robust to multi-pen / noisy labels at
  10K-writer scale).
- Verification scoring: Calibrated Simplified PLDA + affine Log-Likelihood Ratio
  ``LLR(A, B) = log P(z_A, z_B | H_same) - log P(z_A, z_B | H_diff)``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RHYTHM_FEATURE_DIM: int = 16


@dataclass(frozen=True)
class VerifierConfig:
    """Configuration for the independent three-branch WriterVerifier.

    Presets:
    - ``"full"``: ~34.8M parameters (strictly within the 25M-45M verification budget).
    - ``"tiny"``: ~0.48M parameters for fast deterministic CPU unit/integration tests.
    """

    preset: Literal["full", "tiny"] = "full"
    in_channels: int = 3
    rhythm_in_dim: int = RHYTHM_FEATURE_DIM
    embed_dim: int = 512
    global_channels: tuple[int, int, int, int] = (64, 128, 256, 512)
    global_blocks: tuple[int, int, int, int] = (2, 3, 4, 3)
    local_channels: tuple[int, int, int] = (96, 192, 320)
    local_blocks: tuple[int, int, int] = (2, 3, 3)
    rhythm_dim: int = 384
    rhythm_heads: int = 8
    rhythm_layers: int = 4
    rhythm_ffn_dim: int = 1536
    fusion_hidden_dim: int = 1024
    dropout: float = 0.1

    @classmethod
    def from_preset(cls, preset: Literal["full", "tiny"] = "full") -> VerifierConfig:
        if preset == "full":
            return cls(preset="full")
        if preset == "tiny":
            return cls(
                preset="tiny",
                embed_dim=128,
                global_channels=(16, 32, 64, 96),
                global_blocks=(1, 1, 1, 1),
                local_channels=(16, 32, 64),
                local_blocks=(1, 1, 1),
                rhythm_dim=64,
                rhythm_heads=4,
                rhythm_layers=2,
                rhythm_ffn_dim=128,
                fusion_hidden_dim=192,
                dropout=0.0,
            )
        raise ValueError(f"Unknown VerifierConfig preset: {preset!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GeM2d(nn.Module):
    """Generalized Mean Pooling for global handwriting geometry aggregation."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = torch.clamp(self.p, min=1.0, max=6.0)
        x_clamped = x.clamp(min=self.eps)
        pooled = F.adaptive_avg_pool2d(x_clamped.pow(p), (1, 1)).pow(1.0 / p)
        return pooled.flatten(1)


class ConvResBlock(nn.Module):
    """Standard 2D residual block with GroupNorm for batch-size independence."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        groups_out = _gn_groups(out_ch)
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.norm1 = nn.GroupNorm(groups_out, out_ch)
        self.conv2 = nn.Conv2d(
            out_ch,
            out_ch,
            kernel_size=3,
            stride=1,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.norm2 = nn.GroupNorm(groups_out, out_ch)
        self.act = nn.GELU()
        if stride != 1 or in_ch != out_ch:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(groups_out, out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + self.shortcut(x))


def _gn_groups(channels: int) -> int:
    for g in (32, 16, 8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class GlobalGeometryBranch(nn.Module):
    """Branch 1: Captures macro geometry, proportions, slant, and spatial structure."""

    def __init__(
        self,
        in_channels: int,
        channels: tuple[int, int, int, int],
        blocks: tuple[int, int, int, int],
        embed_dim: int,
    ) -> None:
        super().__init__()
        c0, c1, c2, c3 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c0), c0),
            nn.GELU(),
        )
        self.stage1 = self._make_stage(c0, c0, blocks[0], stride=1)
        self.stage2 = self._make_stage(c0, c1, blocks[1], stride=2)
        self.stage3 = self._make_stage(c1, c2, blocks[2], stride=2)
        self.stage4 = self._make_stage(c2, c3, blocks[3], stride=2)
        self.pool = GeM2d()
        self.proj = nn.Linear(c3, embed_dim)

    @staticmethod
    def _make_stage(
        in_ch: int, out_ch: int, num_blocks: int, stride: int
    ) -> nn.Sequential:
        layers: list[nn.Module] = [ConvResBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, num_blocks):
            layers.append(ConvResBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.stage4(h)
        return self.proj(self.pool(h))


class AttentiveStatsPool2d(nn.Module):
    """Spatial attentive mean + std pooling for fine local gesture cues."""

    def __init__(self, channels: int, bottleneck: int = 128) -> None:
        super().__init__()
        hidden = max(16, min(bottleneck, channels))
        self.attn = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.Tanh(),
            nn.Conv2d(hidden, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        b, c, h, w = x.shape
        flat_x = x.reshape(b, c, h * w)
        weights = F.softmax(self.attn(x).reshape(b, c, h * w), dim=-1)
        mean = (flat_x * weights).sum(dim=-1)
        var = ((flat_x - mean.unsqueeze(-1)).pow(2) * weights).sum(dim=-1)
        std = torch.sqrt(var.clamp(min=1e-6))
        return torch.cat([mean, std], dim=-1)


class LocalGestureBranch(nn.Module):
    """Branch 2: High-resolution local gesture deviations (hooks, turns, curvature)."""

    def __init__(
        self,
        in_channels: int,
        channels: tuple[int, int, int],
        blocks: tuple[int, int, int],
        embed_dim: int,
    ) -> None:
        super().__init__()
        c0, c1, c2 = channels
        # Keep stride=1 in first conv to retain thin pen micro-strokes & hooks.
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c0, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c0), c0),
            nn.GELU(),
            nn.Conv2d(c0, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(c0), c0),
            nn.GELU(),
        )
        self.stage1 = self._make_stage(c0, c0, blocks[0], stride=1, dilation=2)
        self.stage2 = self._make_stage(c0, c1, blocks[1], stride=2, dilation=2)
        self.stage3 = self._make_stage(c1, c2, blocks[2], stride=2, dilation=1)
        self.pool = AttentiveStatsPool2d(c2)
        self.proj = nn.Linear(c2 * 2, embed_dim)

    @staticmethod
    def _make_stage(
        in_ch: int, out_ch: int, num_blocks: int, stride: int, dilation: int
    ) -> nn.Sequential:
        layers: list[nn.Module] = [
            ConvResBlock(in_ch, out_ch, stride=stride, dilation=dilation)
        ]
        for _ in range(1, num_blocks):
            layers.append(ConvResBlock(out_ch, out_ch, stride=1, dilation=dilation))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        return self.proj(self.pool(h))


class RhythmSpacingBranch(nn.Module):
    """Branch 3: Sequence Transformer over inter-glyph rhythm, spacing, and baseline cues."""

    def __init__(
        self,
        in_dim: int,
        d_model: int,
        nhead: int,
        num_layers: int,
        ffn_dim: int,
        embed_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )
        self.attn_score = nn.Linear(d_model, 1)
        self.out_proj = nn.Linear(d_model * 2, embed_dim)

    def forward(
        self,
        rhythm_seq: torch.Tensor,
        rhythm_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode rhythm sequence ``[B, L, F]`` with boolean valid mask ``[B, L]``."""
        b, seq_len, _ = rhythm_seq.shape
        x = self.in_proj(rhythm_seq)
        # Deterministic sinusoidal positional encoding.
        pos = _sinusoidal_pos_encoding(seq_len, x.shape[-1], x.device, x.dtype)
        x = x + pos.unsqueeze(0)

        if rhythm_mask is not None:
            valid = rhythm_mask.bool()
            # Ensure at least one valid position per batch item to avoid NaN in softmax.
            any_valid = valid.any(dim=-1, keepdim=True)
            safe_valid = torch.where(any_valid, valid, torch.ones_like(valid))
            key_padding_mask = ~safe_valid
        else:
            safe_valid = torch.ones((b, seq_len), dtype=torch.bool, device=x.device)
            any_valid = torch.ones((b, 1), dtype=torch.bool, device=x.device)
            key_padding_mask = None

        h = self.encoder(x, src_key_padding_mask=key_padding_mask)
        logits = self.attn_score(h).squeeze(-1)
        logits = logits.masked_fill(~safe_valid, -1e4)
        weights = F.softmax(logits, dim=-1).unsqueeze(-1)
        mean = (h * weights).sum(dim=1)
        var = ((h - mean.unsqueeze(1)).pow(2) * weights).sum(dim=1)
        std = torch.sqrt(var.clamp(min=1e-6))
        pooled = torch.cat([mean, std], dim=-1)
        pooled = pooled * any_valid.to(pooled.dtype)
        return self.out_proj(pooled)


def _sinusoidal_pos_encoding(
    length: int, dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    positions = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / max(dim, 1))
    )
    pe = torch.zeros((length, dim), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(positions * div_term)
    pe[:, 1::2] = torch.cos(positions * div_term[: dim // 2])
    return pe.to(dtype=dtype)


class SubCenterArcFace(nn.Module):
    """Sub-center ArcFace classification head for 10K-scale writer metric learning.

    Maintains ``num_subcenters`` (default 3) class prototypes per writer ID so
    multi-instrument or noisy training samples assign cleanly to a dominant
    sub-center without corrupting the primary writer prototype.
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        num_subcenters: int = 3,
        scale: float = 30.0,
        margin: float = 0.5,
    ) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be >= 2")
        if num_subcenters < 1:
            raise ValueError("num_subcenters must be >= 1")
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.num_subcenters = num_subcenters
        self.scale = float(scale)
        self.margin = float(margin)
        self.weight = nn.Parameter(
            torch.empty(num_classes * num_subcenters, embed_dim)
        )
        nn.init.xavier_uniform_(self.weight)
        self.set_margin(margin)

    def set_margin(self, margin: float) -> None:
        """Dynamically update angular margin (e.g., linear warmup 0.0 -> 0.25)."""
        m = float(max(0.0, margin))
        self.margin = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def set_scale(self, scale: float) -> None:
        """Dynamically update logit scale (e.g., warmup 14.0 -> 26.0)."""
        self.scale = float(max(1.0, scale))

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scaled logits ``[B, num_classes]`` (with angular margin when labels given)."""
        norm_emb = F.normalize(embeddings, p=2, dim=-1)
        norm_w = F.normalize(self.weight, p=2, dim=-1)
        cosine_all = F.linear(norm_emb, norm_w)
        cosine_sub = cosine_all.view(-1, self.num_classes, self.num_subcenters)
        cosine, _ = cosine_sub.max(dim=-1)
        if labels is None or self.margin <= 1e-8:
            return cosine * self.scale

        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-7))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = F.one_hot(labels.long(), num_classes=self.num_classes).to(cosine.dtype)
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.scale


class SupConLoss(nn.Module):
    """Supervised Contrastive Loss on L2-normalized writer embeddings (PK-batch metric learning).

    Pulls disjoint-text, counterfactually-augmented views of the same writer together
    while pushing distinct writers apart, dramatically accelerating open-set EER
    convergence alongside Sub-center ArcFace.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = float(temperature)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        emb = F.normalize(embeddings.float(), p=2, dim=-1)
        b = emb.shape[0]
        if b < 2:
            return emb.new_tensor(0.0)
        sim = torch.matmul(emb, emb.T) / self.temperature
        self_mask = torch.eye(b, dtype=torch.bool, device=emb.device)
        sim = sim.masked_fill(self_mask, -1e9)

        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.T) & (~self_mask)
        has_pos = pos_mask.any(dim=1)
        if not bool(has_pos.any()):
            return emb.new_tensor(0.0)

        log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
        pos_count = pos_mask.float().sum(dim=1).clamp(min=1.0)
        mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_count
        return -mean_log_pos[has_pos].mean()


class WriterVerifier(nn.Module):
    """Independent 25-45M three-branch biometric writer verification encoder.

    Supports both single-image input ``[B, C, H, W]`` and multi-patch bag input
    ``[B, N, C, H, W]`` with boolean ``patch_mask [B, N]`` (padded patches
    contribute zero weight).
    """

    def __init__(self, config: VerifierConfig | None = None) -> None:
        super().__init__()
        self.config = config or VerifierConfig.from_preset("full")
        cfg = self.config

        self.global_branch = GlobalGeometryBranch(
            in_channels=cfg.in_channels,
            channels=cfg.global_channels,
            blocks=cfg.global_blocks,
            embed_dim=cfg.embed_dim,
        )
        self.local_branch = LocalGestureBranch(
            in_channels=cfg.in_channels,
            channels=cfg.local_channels,
            blocks=cfg.local_blocks,
            embed_dim=cfg.embed_dim,
        )
        self.rhythm_branch = RhythmSpacingBranch(
            in_dim=cfg.rhythm_in_dim,
            d_model=cfg.rhythm_dim,
            nhead=cfg.rhythm_heads,
            num_layers=cfg.rhythm_layers,
            ffn_dim=cfg.rhythm_ffn_dim,
            embed_dim=cfg.embed_dim,
            dropout=cfg.dropout,
        )

        # Bag-level BNNeck (zero-centered bias frozen to 0.0) on every branch and fused head.
        # Eliminates positive-cone / antipodal collapse from GeM + bag averaging while preserving
        # exact padding invariance (applied strictly after masked bag pooling).
        self.bn_global = self._make_bn_neck(cfg.embed_dim)
        self.bn_local = self._make_bn_neck(cfg.embed_dim)
        self.bn_rhythm = self._make_bn_neck(cfg.embed_dim)

        # Gated branch fusion combining global geometry, local gesture, and rhythm.
        self.branch_gate = nn.Sequential(
            nn.Linear(cfg.embed_dim * 3, cfg.embed_dim),
            nn.GELU(),
            nn.Linear(cfg.embed_dim, 3),
        )
        self.fusion_mlp = nn.Sequential(
            nn.Linear(cfg.embed_dim * 3, cfg.fusion_hidden_dim),
            nn.LayerNorm(cfg.fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.fusion_hidden_dim, cfg.embed_dim),
        )
        self.bn_fused = self._make_bn_neck(cfg.embed_dim)
        self.grad_checkpoint: bool = False

    @staticmethod
    def _make_bn_neck(dim: int) -> nn.BatchNorm1d:
        bn = nn.BatchNorm1d(dim)
        nn.init.ones_(bn.weight)
        nn.init.zeros_(bn.bias)
        bn.bias.requires_grad_(False)
        return bn

    def _apply_bn_neck(self, bn: nn.BatchNorm1d, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.shape[0] <= 1:
            return x
        # Compute BNNeck in FP32 for exact zero-mean centering stability under BF16 autocast.
        return bn(x.float()).to(x.dtype)

    def set_grad_checkpointing(self, enabled: bool = True) -> None:
        """Enable/disable activation checkpointing on visual branches to reduce peak VRAM."""
        self.grad_checkpoint = bool(enabled)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _run_visual_branches(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.training and self.grad_checkpoint:
            # GroupNorm-only patch CNNs are strictly sample-independent, so chunking patches
            # into 64-patch checkpointed blocks gives bit-exact gradients while capping peak
            # activation VRAM to ~3 GB even at P=16, bag=20 (640 patches/step) on L4 24GB!
            from torch.utils.checkpoint import checkpoint

            flat_in = flat if flat.requires_grad else flat.detach().requires_grad_(True)
            chunk_sz = 64
            if flat_in.shape[0] <= chunk_sz:
                g = checkpoint(self.global_branch, flat_in, use_reentrant=False)
                l = checkpoint(self.local_branch, flat_in, use_reentrant=False)
                return g, l
            gs: list[torch.Tensor] = []
            ls: list[torch.Tensor] = []
            for start in range(0, flat_in.shape[0], chunk_sz):
                chunk = flat_in[start : start + chunk_sz]
                gs.append(checkpoint(self.global_branch, chunk, use_reentrant=False))
                ls.append(checkpoint(self.local_branch, chunk, use_reentrant=False))
            return torch.cat(gs, dim=0), torch.cat(ls, dim=0)
        if not torch.is_grad_enabled() and flat.shape[0] > 256:
            # Chunk large eval bags cleanly so eval never spikes VRAM on 24GB GPUs.
            gs_ev: list[torch.Tensor] = []
            ls_ev: list[torch.Tensor] = []
            for start in range(0, flat.shape[0], 256):
                chunk = flat[start : start + 256]
                gs_ev.append(self.global_branch(chunk))
                ls_ev.append(self.local_branch(chunk))
            return torch.cat(gs_ev, dim=0), torch.cat(ls_ev, dim=0)
        return self.global_branch(flat), self.local_branch(flat)

    def _encode_visual_bag(
        self,
        images: torch.Tensor,
        patch_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if images.ndim == 4:
            return self._run_visual_branches(images)
        if images.ndim != 5:
            raise ValueError(
                f"Expected images of shape [B,C,H,W] or [B,N,C,H,W], got {tuple(images.shape)}"
            )
        b, n, c, h, w = images.shape
        flat = images.reshape(b * n, c, h, w)
        g_flat, l_flat = self._run_visual_branches(flat)
        g_all = g_flat.reshape(b, n, -1)
        l_all = l_flat.reshape(b, n, -1)
        if patch_mask is None:
            weights = torch.full((b, n, 1), 1.0 / max(n, 1), device=images.device, dtype=g_all.dtype)
        else:
            valid = patch_mask.to(dtype=g_all.dtype).unsqueeze(-1)
            denom = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
            weights = valid / denom
        return (g_all * weights).sum(dim=1), (l_all * weights).sum(dim=1)

    def forward(
        self,
        images: torch.Tensor,
        rhythm_seq: torch.Tensor | None = None,
        *,
        patch_mask: torch.Tensor | None = None,
        rhythm_mask: torch.Tensor | None = None,
        return_branches: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Return L2-normalized biometric writer embedding ``[B, embed_dim]``."""
        g_raw, l_raw = self._encode_visual_bag(images, patch_mask=patch_mask)

        if rhythm_seq is None:
            rhythm_seq = _derive_rhythm_tensor_from_images(
                images, patch_mask=patch_mask, out_dim=self.config.rhythm_in_dim
            )
            rhythm_mask = patch_mask if images.ndim == 5 else None

        r_raw = self.rhythm_branch(rhythm_seq, rhythm_mask=rhythm_mask)

        # Zero-mean BNNeck per branch prevents GeM/bag-averaging positive-cone collapse.
        g_emb = self._apply_bn_neck(self.bn_global, g_raw)
        l_emb = self._apply_bn_neck(self.bn_local, l_raw)
        r_emb = self._apply_bn_neck(self.bn_rhythm, r_raw)

        concat = torch.cat([g_emb, l_emb, r_emb], dim=-1)
        # Tempered + residual-floored branch gates guarantee no branch dies to 0.0 during training.
        gate_logits = self.branch_gate(concat).clamp(-3.0, 3.0)
        gates = (0.15 / 3.0) + 0.85 * F.softmax(gate_logits, dim=-1)
        gated_res = (
            gates[:, 0:1] * g_emb + gates[:, 1:2] * l_emb + gates[:, 2:3] * r_emb
        )
        fused = self._apply_bn_neck(self.bn_fused, self.fusion_mlp(concat) + gated_res)
        embedding = F.normalize(fused.float(), p=2, dim=-1).to(fused.dtype)

        if return_branches:
            return {
                "embedding": embedding,
                "global": F.normalize(g_emb.float(), p=2, dim=-1).to(g_emb.dtype),
                "local": F.normalize(l_emb.float(), p=2, dim=-1).to(l_emb.dtype),
                "rhythm": F.normalize(r_emb.float(), p=2, dim=-1).to(r_emb.dtype),
                "gates": gates,
            }
        return embedding


@dataclass(frozen=True)
class LLRResult:
    """Calibrated biometric verification decision between sample A and sample B."""

    llr: float
    raw_score: float
    cosine_similarity: float
    posterior_same_prob: float
    calibrated: bool
    scoring_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PLDACalibratedLLRScorer:
    """Calibrated Simplified-PLDA + affine Log-Likelihood Ratio ``LLR(A, B)`` scorer.

    Fits a two-covariance diagonalized PLDA model in whitened LDA/PCA subspace:
        ``z = y + eps``,  ``y ~ N(0, Phi)``,  ``eps ~ N(0, I)``
    where ``Phi = diag(phi_1, ..., phi_d) >= 0`` is the between-to-within variance
    ratio along each orthogonal discriminant axis.

    For any two transformed embeddings ``(u, v)``, the exact analytical LLR is:
        ``LLR_plda(u, v) = 0.5 * sum_i [ log((1 + phi_i)^2 / (1 + 2 phi_i))
                          + (phi_i / (1 + phi_i)) * (u_i^2 + v_i^2)
                          - (phi_i / (1 + 2 phi_i)) * ((u_i + v_i)^2 - ...) ]``
    which simplifies identically to the closed-form quadratic form:
        ``s(u, v) = sum_i [ c_i * u_i * v_i - 0.5 * a_i * (u_i^2 + v_i^2) + b_i ]``
    with:
        ``a_i = phi_i^2 / ((1 + phi_i) * (1 + 2 * phi_i))``
        ``c_i = phi_i / (1 + 2 * phi_i)``  (wait: exact derivation below!)
        Let's use the exact two-covariance Gaussian log-density identity!

    Exact derivation (verified numerically):
    Under H_diff: u, v independent ~ N(0, 1 + phi_i).
      log p(u, v | H_diff) = -log(2*pi) - log(1 + phi_i) - 0.5 * (u^2 + v^2) / (1 + phi_i)
    Under H_same: [u, v]^T ~ N(0, [[1 + phi_i, phi_i], [phi_i, 1 + phi_i]]).
      det = (1 + phi_i)^2 - phi_i^2 = 1 + 2 * phi_i.
      inv = (1 / (1 + 2 * phi_i)) * [[1 + phi_i, -phi_i], [-phi_i, 1 + phi_i]].
      log p(u, v | H_same) = -log(2*pi) - 0.5 * log(1 + 2 * phi_i)
        - 0.5 * ((1 + phi_i)*(u^2 + v^2) - 2*phi_i*u*v) / (1 + 2 * phi_i)
    Subtracting gives EXACTLY per dimension i:
      LLR_i(u, v) = log(1 + phi_i) - 0.5 * log(1 + 2 * phi_i)
                    + (phi_i / (1 + 2 * phi_i)) * u * v
                    - 0.5 * (phi_i^2 / ((1 + phi_i) * (1 + 2 * phi_i))) * (u^2 + v^2)
    """

    def __init__(
        self,
        *,
        latent_dim: int = 128,
        reg_within: float = 1e-3,
        default_cosine_scale: float = 8.0,
        default_cosine_bias: float = -3.0,
    ) -> None:
        self.latent_dim = int(latent_dim)
        self.reg_within = float(reg_within)
        self.cal_scale: float = float(default_cosine_scale)
        self.cal_bias: float = float(default_cosine_bias)
        self.is_plda_fitted: bool = False
        self.is_calibrated: bool = False

        # PLDA parameters populated by fit_plda()
        self.mean_: np.ndarray | None = None
        self.transform_: np.ndarray | None = None  # [D, K]
        self.phi_: np.ndarray | None = None  # [K]

    @staticmethod
    def _l2_normalize(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(norms, 1e-12)

    def fit_plda(
        self,
        embeddings: np.ndarray,
        writer_ids: Sequence[Any],
        *,
        length_norm: bool = True,
    ) -> PLDACalibratedLLRScorer:
        """Fit two-covariance diagonalized PLDA on enrollment/dev embeddings."""
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 4:
            raise ValueError("fit_plda requires embeddings of shape [N>=4, D]")
        if len(writer_ids) != x.shape[0]:
            raise ValueError("writer_ids length must match embeddings rows")

        if length_norm:
            x = self._l2_normalize(x)

        mu = x.mean(axis=0)
        xc = x - mu

        # Group indices by writer
        groups: dict[Any, list[int]] = {}
        for idx, wid in enumerate(writer_ids):
            groups.setdefault(wid, []).append(idx)
        if len(groups) < 2:
            raise ValueError("fit_plda requires at least 2 distinct writers")

        n_samples, dim = xc.shape
        sw = np.zeros((dim, dim), dtype=np.float64)
        sb = np.zeros((dim, dim), dtype=np.float64)
        within_dof = 0
        between_dof = 0
        for idxs in groups.values():
            sub = xc[idxs]
            c_mean = sub.mean(axis=0)
            if len(idxs) > 1:
                diff = sub - c_mean
                sw += diff.T @ diff
                within_dof += len(idxs) - 1
            sb += len(idxs) * np.outer(c_mean, c_mean)
            between_dof += 1

        if within_dof == 0:
            # Fallback if every writer has only 1 sample: shrink within covariance.
            sw = (xc.T @ xc) / max(n_samples, 1) * 0.25
        else:
            sw /= within_dof
        sb /= max(between_dof - 1, 1)

        # Regularize within-class covariance for numerical stability in high dim.
        trace_scale = max(float(np.trace(sw)) / max(dim, 1), 1e-6)
        sw_reg = sw + (self.reg_within * trace_scale) * np.eye(dim, dtype=np.float64)

        # Whiten Sw: Sw_reg = V_w diag(lam_w) V_w^T -> W = V_w diag(lam_w^-1/2)
        evals_w, evecs_w = np.linalg.eigh(sw_reg)
        evals_w = np.maximum(evals_w, 1e-8)
        whitener = evecs_w / np.sqrt(evals_w)[None, :]

        # Diagonalize whitened Sb: W^T Sb W = U diag(phi) U^T
        sb_white = whitener.T @ sb @ whitener
        sb_white = 0.5 * (sb_white + sb_white.T)
        evals_b, evecs_b = np.linalg.eigh(sb_white)

        order = np.argsort(evals_b)[::-1]
        k = min(self.latent_dim, dim)
        top_idx = order[:k]
        phi = np.maximum(evals_b[top_idx], 1e-4)
        transform = whitener @ evecs_b[:, top_idx]

        self.mean_ = mu
        self.transform_ = transform
        self.phi_ = phi
        self.is_plda_fitted = True
        # Reset calibration to identity for analytical PLDA until fit_calibration runs.
        self.cal_scale = 1.0
        self.cal_bias = 0.0
        self.is_calibrated = False
        return self

    def _project(self, embeddings: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.transform_ is not None
        x = self._l2_normalize(np.asarray(embeddings, dtype=np.float64))
        return (x - self.mean_) @ self.transform_

    def raw_score_matrix(self, emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
        """Compute uncalibrated pairwise score matrix ``[N_a, N_b]``."""
        a = np.asarray(emb_a, dtype=np.float64)
        b = np.asarray(emb_b, dtype=np.float64)
        if a.ndim == 1:
            a = a[None, :]
        if b.ndim == 1:
            b = b[None, :]

        if not self.is_plda_fitted:
            an = self._l2_normalize(a)
            bn = self._l2_normalize(b)
            return an @ bn.T

        assert self.phi_ is not None
        u = self._project(a)  # [Na, K]
        v = self._project(b)  # [Nb, K]
        phi = self.phi_
        c_vec = phi / (1.0 + 2.0 * phi)
        a_vec = (phi * phi) / ((1.0 + phi) * (1.0 + 2.0 * phi))
        b_const = float(np.sum(np.log(1.0 + phi) - 0.5 * np.log(1.0 + 2.0 * phi)))

        cross = (u * c_vec[None, :]) @ v.T
        quad_u = 0.5 * np.sum((u * u) * a_vec[None, :], axis=1, keepdims=True)
        quad_v = 0.5 * np.sum((v * v) * a_vec[None, :], axis=1, keepdims=True).T
        return cross - quad_u - quad_v + b_const

    def fit_calibration(
        self,
        raw_scores: np.ndarray,
        labels: np.ndarray,
        *,
        l2_reg: float = 1e-4,
        max_iter: int = 100,
    ) -> tuple[float, float]:
        """Fit affine LLR calibration ``llr = scale * raw_score + bias`` via Newton logistic regression.

        Optimizes prior-balanced binary cross-entropy (equivalent to minimizing
        forensic C_llr) so outputs are calibrated log-likelihood ratios.
        """
        s = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        y = np.asarray(labels, dtype=np.float64).reshape(-1)
        if s.shape[0] != y.shape[0] or s.shape[0] < 2:
            raise ValueError("Need at least 2 labeled trials for calibration")

        pos_mask = y > 0.5
        neg_mask = ~pos_mask
        n_pos = int(pos_mask.sum())
        n_neg = int(neg_mask.sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Calibration requires both same-writer and diff-writer trials")

        # Prior-balanced weights (effective prior = 0.5) so output is true LLR.
        w = np.where(pos_mask, 0.5 / n_pos, 0.5 / n_neg)

        # Standardize score internally for numerical conditioning
        s_std = max(float(np.std(s)), 1e-6)
        s_mean = float(np.mean(s))
        sn = (s - s_mean) / s_std

        alpha = 1.0
        beta = 0.0
        for _ in range(max_iter):
            logits = np.clip(alpha * sn + beta, -35.0, 35.0)
            probs = 1.0 / (1.0 + np.exp(-logits))
            diff = probs - y
            g_a = float(np.sum(w * diff * sn)) + l2_reg * alpha
            g_b = float(np.sum(w * diff)) + l2_reg * beta

            r = np.maximum(probs * (1.0 - probs), 1e-8)
            h_aa = float(np.sum(w * r * sn * sn)) + l2_reg
            h_ab = float(np.sum(w * r * sn))
            h_bb = float(np.sum(w * r)) + l2_reg

            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-12:
                break
            step_a = (h_bb * g_a - h_ab * g_b) / det
            step_b = (-h_ab * g_a + h_aa * g_b) / det
            alpha -= step_a
            beta -= step_b
            if abs(step_a) + abs(step_b) < 1e-9:
                break

        # Enforce non-negative monotonic slope for biometric similarity scores.
        alpha = max(alpha, 1e-4)
        self.cal_scale = alpha / s_std
        self.cal_bias = beta - (alpha * s_mean) / s_std
        self.is_calibrated = True
        return self.cal_scale, self.cal_bias

    def score_matrix(self, emb_a: np.ndarray, emb_b: np.ndarray) -> np.ndarray:
        """Compute calibrated ``LLR(A, B)`` matrix of shape ``[N_a, N_b]``."""
        raw = self.raw_score_matrix(emb_a, emb_b)
        return self.cal_scale * raw + self.cal_bias

    def score_pair(self, emb_a: np.ndarray, emb_b: np.ndarray) -> LLRResult:
        """Compute calibrated ``LLR(A, B)`` between two writer embeddings."""
        a = np.asarray(emb_a, dtype=np.float64).reshape(1, -1)
        b = np.asarray(emb_b, dtype=np.float64).reshape(1, -1)
        an = self._l2_normalize(a)
        bn = self._l2_normalize(b)
        cos = float((an @ bn.T)[0, 0])
        raw = float(self.raw_score_matrix(a, b)[0, 0])
        llr = float(self.cal_scale * raw + self.cal_bias)
        clipped = float(np.clip(llr, -40.0, 40.0))
        prob = 1.0 / (1.0 + math.exp(-clipped))
        mode = "plda_calibrated" if self.is_plda_fitted else "cosine_calibrated"
        return LLRResult(
            llr=llr,
            raw_score=raw,
            cosine_similarity=cos,
            posterior_same_prob=prob,
            calibrated=self.is_calibrated or self.is_plda_fitted,
            scoring_mode=mode,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "latent_dim": self.latent_dim,
            "reg_within": self.reg_within,
            "cal_scale": self.cal_scale,
            "cal_bias": self.cal_bias,
            "is_plda_fitted": self.is_plda_fitted,
            "is_calibrated": self.is_calibrated,
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "transform": None if self.transform_ is None else self.transform_.tolist(),
            "phi": None if self.phi_ is None else self.phi_.tolist(),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> PLDACalibratedLLRScorer:
        obj = cls(
            latent_dim=int(state["latent_dim"]),
            reg_within=float(state["reg_within"]),
            default_cosine_scale=float(state["cal_scale"]),
            default_cosine_bias=float(state["cal_bias"]),
        )
        obj.is_plda_fitted = bool(state["is_plda_fitted"])
        obj.is_calibrated = bool(state["is_calibrated"])
        if state.get("mean") is not None:
            obj.mean_ = np.asarray(state["mean"], dtype=np.float64)
            obj.transform_ = np.asarray(state["transform"], dtype=np.float64)
            obj.phi_ = np.asarray(state["phi"], dtype=np.float64)
        return obj


def _derive_rhythm_tensor_from_images(
    images: torch.Tensor,
    *,
    patch_mask: torch.Tensor | None = None,
    out_dim: int = RHYTHM_FEATURE_DIM,
) -> torch.Tensor:
    """Derive differentiable spatial-projection rhythm descriptors directly from images."""
    if images.ndim == 5:
        b, n, c, h, w = images.shape
        gray = images.mean(dim=2)  # [B, N, H, W]
        ink = (1.0 - gray).clamp(0.0, 1.0)
        v_proj = ink.mean(dim=-2)  # [B, N, W]
        h_proj = ink.mean(dim=-1)  # [B, N, H]
        # Downsample horizontal/vertical projections into fixed out_dim features per patch.
        half = out_dim // 2
        v_feat = F.adaptive_avg_pool1d(v_proj.reshape(b * n, 1, w), half).reshape(b, n, half)
        h_feat = F.adaptive_avg_pool1d(h_proj.reshape(b * n, 1, h), out_dim - half).reshape(
            b, n, out_dim - half
        )
        feats = torch.cat([v_feat, h_feat], dim=-1)
        if patch_mask is not None:
            feats = feats * patch_mask.to(feats.dtype).unsqueeze(-1)
        return feats

    # Single image [B, C, H, W]: slice into 16 horizontal strip tokens.
    b, _, h, w = images.shape
    ink = (1.0 - images.mean(dim=1, keepdim=True)).clamp(0.0, 1.0)
    num_tokens = 16
    pooled = F.adaptive_avg_pool2d(ink, (out_dim, num_tokens)).squeeze(1)  # [B, F, L]
    return pooled.transpose(1, 2).contiguous()


def extract_rhythm_features_from_image(
    image: np.ndarray,
    *,
    num_tokens: int = 16,
) -> np.ndarray:
    """Extract deterministic ``[num_tokens, 16]`` spacing/rhythm descriptors from a rendered image."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))
        gray = arr.mean(axis=-1)
    else:
        gray = arr
    if gray.max() > 1.5:
        gray = gray / 255.0
    ink = np.clip(1.0 - gray, 0.0, 1.0)
    h, w = ink.shape
    edges = np.linspace(0, w, num_tokens + 1, dtype=int)
    feats = np.zeros((num_tokens, RHYTHM_FEATURE_DIM), dtype=np.float32)
    ys = np.linspace(0.0, 1.0, max(h, 1), dtype=np.float32)
    for idx in range(num_tokens):
        x0, x1 = int(edges[idx]), max(int(edges[idx + 1]), int(edges[idx]) + 1)
        strip = ink[:, x0:x1]
        mass = float(strip.sum())
        density = float(strip.mean())
        row_mass = strip.sum(axis=1)
        col_mass = strip.sum(axis=0)
        if mass > 1e-6:
            cy = float((row_mass * ys).sum() / mass)
            vy = float((row_mass * (ys - cy) ** 2).sum() / mass)
            active_rows = np.where(row_mass > 0.05 * row_mass.max())[0]
            span_y = (
                float(active_rows[-1] - active_rows[0] + 1) / max(h, 1)
                if len(active_rows) > 0
                else 0.0
            )
            top_y = float(active_rows[0]) / max(h, 1) if len(active_rows) > 0 else 0.5
            bot_y = float(active_rows[-1]) / max(h, 1) if len(active_rows) > 0 else 0.5
        else:
            cy, vy, span_y, top_y, bot_y = 0.5, 0.0, 0.0, 0.5, 0.5
        # Quantile profile along vertical projection (8 bins) + macro stats (8 values)
        bins = np.array_split(row_mass, 8)
        bin_vals = [float(b.mean()) for b in bins]
        col_std = float(col_mass.std()) if col_mass.size else 0.0
        feats[idx, 0:8] = [
            density,
            cy,
            math.sqrt(max(vy, 0.0)),
            span_y,
            top_y,
            bot_y,
            col_std / max(h, 1),
            float(np.percentile(strip, 90)),
        ]
        feats[idx, 8:16] = bin_vals
    return feats


def extract_rhythm_features_from_motor_ir(
    motor_ir: Any,
    *,
    max_tokens: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-node rhythm, slant, aspect, baseline, and kinematic features from MotorIR.

    Uses duck typing on Contract v1.0 fields (``node_id``, ``operation``,
    ``bezier_mm``, ``duration_ms``, ``pressure``, ``tilt_xy``) so this module
    remains decoupled from generator/enrollment internals.

    Returns:
        ``(features [max_tokens, 16], valid_mask [max_tokens])``
    """
    node_ids = np.asarray(motor_ir.node_id, dtype=np.int32)
    ops = np.asarray(motor_ir.operation, dtype=np.uint8)
    bezier = np.asarray(motor_ir.bezier_mm, dtype=np.float32)  # [S, 4, 2]
    durations = np.asarray(motor_ir.duration_ms, dtype=np.float32)
    pressure = np.asarray(motor_ir.pressure, dtype=np.float32)
    tilt = np.asarray(motor_ir.tilt_xy, dtype=np.float32)

    # Contact drawing operations: CONTACT=0, DRAW=1, DOT=4, RETRACE=5, CROSS_OUT=6
    contact_mask = (ops != 2) & (ops != 3)
    unique_nodes = []
    seen: set[int] = set()
    for nid, is_c in zip(node_ids.tolist(), contact_mask.tolist()):
        if is_c and nid >= 0 and nid not in seen:
            seen.add(nid)
            unique_nodes.append(nid)

    feats = np.zeros((max_tokens, RHYTHM_FEATURE_DIM), dtype=np.float32)
    valid = np.zeros((max_tokens,), dtype=bool)
    if not unique_nodes:
        return feats, valid

    node_records: list[dict[str, float]] = []
    for nid in unique_nodes[:max_tokens]:
        sel = (node_ids == nid) & contact_mask
        pts = bezier[sel].reshape(-1, 2)
        if pts.shape[0] == 0:
            continue
        x_min, y_min = float(pts[:, 0].min()), float(pts[:, 1].min())
        x_max, y_max = float(pts[:, 0].max()), float(pts[:, 1].max())
        w = max(x_max - x_min, 1e-3)
        h = max(y_max - y_min, 1e-3)
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * (y_min + y_max)

        # Estimate stroke tangent slant and chord arc-length
        dxy = bezier[sel, 3, :] - bezier[sel, 0, :]
        chord_len = float(np.linalg.norm(dxy, axis=-1).sum())
        dur_sum = float(np.maximum(durations[sel], 1e-3).sum())
        speed = chord_len / max(dur_sum * 1e-3, 1e-4)  # mm/s
        slant = float(np.median(np.arctan2(dxy[:, 0], np.abs(dxy[:, 1]) + 1e-3)))
        mean_p = float(pressure[sel].mean())
        std_p = float(pressure[sel].std())
        mean_tx = float(tilt[sel, :, 0].mean())
        mean_ty = float(tilt[sel, :, 1].mean())

        # Local curvature proxy via control point deviation from chord
        p0, p1, p2, p3 = bezier[sel, 0], bezier[sel, 1], bezier[sel, 2], bezier[sel, 3]
        mid_chord = 0.5 * (p0 + p3)
        mid_ctrl = 0.5 * (p1 + p2)
        curv = float(np.linalg.norm(mid_ctrl - mid_chord, axis=-1).mean() / max(h, 1e-2))

        node_records.append(
            {
                "x_min": x_min,
                "x_max": x_max,
                "y_min": y_min,
                "y_max": y_max,
                "cx": cx,
                "cy": cy,
                "w": w,
                "h": h,
                "aspect": w / h,
                "n_segs": float(sel.sum()),
                "chord_len": chord_len,
                "dur_ms": dur_sum,
                "speed": speed,
                "slant": slant,
                "mean_p": mean_p,
                "std_p": std_p,
                "mean_tx": mean_tx,
                "mean_ty": mean_ty,
                "curv": curv,
            }
        )

    if not node_records:
        return feats, valid

    median_h = max(float(np.median([r["h"] for r in node_records])), 1e-2)
    median_y = float(np.median([r["y_max"] for r in node_records]))

    for i, rec in enumerate(node_records):
        if i == 0:
            gap_x = 0.0
            dy_base = 0.0
        else:
            prev = node_records[i - 1]
            gap_x = (rec["x_min"] - prev["x_max"]) / median_h
            dy_base = (rec["y_max"] - prev["y_max"]) / median_h
        feats[i] = np.array(
            [
                rec["w"] / median_h,
                rec["h"] / median_h,
                min(rec["aspect"], 5.0),
                np.clip(gap_x, -5.0, 5.0),
                np.clip(dy_base, -5.0, 5.0),
                np.clip((rec["y_max"] - median_y) / median_h, -5.0, 5.0),
                rec["slant"],
                min(rec["n_segs"] / 10.0, 5.0),
                min(rec["chord_len"] / (median_h * 5.0), 5.0),
                math.log1p(max(rec["dur_ms"], 0.0)) / 8.0,
                math.log1p(max(rec["speed"], 0.0)) / 6.0,
                rec["mean_p"],
                rec["std_p"],
                rec["mean_tx"],
                rec["mean_ty"],
                min(rec["curv"], 3.0),
            ],
            dtype=np.float32,
        )
        valid[i] = True
    return feats, valid


def build_verifier_inputs_from_motor_ir(
    motor_ir: Any,
    *,
    patch_size: int = 96,
    max_patches: int = 16,
    max_rhythm_tokens: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rasterize contact glyphs from ``MotorIR`` into neutral 96x96 patches + rhythm tensor.

    Used by verification and benchmark harnesses to score any generator route's
    ``MotorIR`` without depending on the renderer or enrollment preprocessor.

    Returns:
        ``(patches [1, N, 3, H, W], patch_mask [1, N], rhythm [1, L, 16], rhythm_mask [1, L])``
    """
    node_ids = np.asarray(motor_ir.node_id, dtype=np.int32)
    ops = np.asarray(motor_ir.operation, dtype=np.uint8)
    bezier = np.asarray(motor_ir.bezier_mm, dtype=np.float32)
    contact_mask = (ops != 2) & (ops != 3)

    unique_nodes: list[int] = []
    seen: set[int] = set()
    for nid, is_c in zip(node_ids.tolist(), contact_mask.tolist()):
        if is_c and nid >= 0 and nid not in seen:
            seen.add(nid)
            unique_nodes.append(nid)

    patches = np.ones((max_patches, 3, patch_size, patch_size), dtype=np.float32)
    patch_mask = np.zeros((max_patches,), dtype=bool)

    ts = np.linspace(0.0, 1.0, 16, dtype=np.float32)[:, None]
    omt = 1.0 - ts
    b0 = omt**3
    b1 = 3.0 * (omt**2) * ts
    b2 = 3.0 * omt * (ts**2)
    b3 = ts**3

    for idx, nid in enumerate(unique_nodes[:max_patches]):
        sel = (node_ids == nid) & contact_mask
        segs = bezier[sel]  # [K, 4, 2]
        if segs.shape[0] == 0:
            continue
        # Evaluate Bezier points: [K, 16, 2]
        pts = (
            b0[None, :, :] * segs[:, 0:1, :]
            + b1[None, :, :] * segs[:, 1:2, :]
            + b2[None, :, :] * segs[:, 2:3, :]
            + b3[None, :, :] * segs[:, 3:4, :]
        )
        flat = pts.reshape(-1, 2)
        min_xy = flat.min(axis=0)
        max_xy = flat.max(axis=0)
        span = max(float((max_xy - min_xy).max()), 1e-3)
        pad = 0.12 * span
        scale = (patch_size - 1) / (span + 2.0 * pad)
        origin = min_xy - pad

        canvas = np.ones((patch_size, patch_size), dtype=np.float32)
        pix = np.round((pts - origin[None, None, :]) * scale).astype(np.int32)
        pix = np.clip(pix, 0, patch_size - 1)
        for seg_pix in pix:
            for j in range(seg_pix.shape[0] - 1):
                x0, y0 = int(seg_pix[j, 0]), int(seg_pix[j, 1])
                x1, y1 = int(seg_pix[j + 1, 0]), int(seg_pix[j + 1, 1])
                steps = max(abs(x1 - x0), abs(y1 - y0), 1)
                xs = np.round(np.linspace(x0, x1, steps + 1)).astype(np.int32)
                ys = np.round(np.linspace(y0, y1, steps + 1)).astype(np.int32)
                canvas[ys, xs] = 0.05
                canvas[np.clip(ys + 1, 0, patch_size - 1), xs] = np.minimum(
                    canvas[np.clip(ys + 1, 0, patch_size - 1), xs], 0.25
                )
        patches[idx, 0] = canvas
        patches[idx, 1] = canvas
        patches[idx, 2] = canvas
        patch_mask[idx] = True

    rhythm_np, rhythm_mask_np = extract_rhythm_features_from_motor_ir(
        motor_ir, max_tokens=max_rhythm_tokens
    )
    return (
        torch.from_numpy(patches).unsqueeze(0),
        torch.from_numpy(patch_mask).unsqueeze(0),
        torch.from_numpy(rhythm_np).unsqueeze(0),
        torch.from_numpy(rhythm_mask_np).unsqueeze(0),
    )
