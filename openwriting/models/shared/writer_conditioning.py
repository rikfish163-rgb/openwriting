"""Uncertainty-aware writer conditioning module (~4M full / configurable small).

Consumes ONLY `WriterPosterior` fields from Frozen Contract v1.0:
- global_mean [B, 256], global_logvar [B, 256]
- gesture_mean [B, 96, 32], gesture_logvar [B, 96, 32], gesture_evidence [B, 96]
- rhythm [B, 32], constraint_style [B, 32], quality [B, 1]

NEVER depends on enrollment internals (`openwriting.enrollment`).
Produces global conditioning vectors, evidence-gated per-gesture tokens,
epistemic uncertainty summary, and reusable AdaLN/FiLM modulation helpers
shared by MotorField, MotorFlow, and MotorCode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from openwriting.contracts.writer_posterior import (
    CONSTRAINT_STYLE_DIM,
    GESTURE_DIM,
    NUM_GESTURE_FAMILIES,
    RHYTHM_DIM,
    WRITER_GLOBAL_DIM as GLOBAL_DIM,
)


@dataclass
class WriterConditioningConfig:
    """Configuration for WriterConditioning."""

    d_cond: int = 512
    n_mixer_layers: int = 2
    n_heads: int = 8
    dropout: float = 0.05
    global_dim: int = GLOBAL_DIM
    num_gesture_families: int = NUM_GESTURE_FAMILIES
    gesture_dim: int = GESTURE_DIM
    rhythm_dim: int = RHYTHM_DIM
    constraint_style_dim: int = CONSTRAINT_STYLE_DIM

    @classmethod
    def from_preset(cls, preset: str = "full") -> "WriterConditioningConfig":
        if preset == "tiny":
            return cls(d_cond=128, n_mixer_layers=1, n_heads=4, dropout=0.0)
        if preset == "medium":
            return cls(d_cond=256, n_mixer_layers=2, n_heads=4, dropout=0.05)
        if preset == "full":
            return cls(d_cond=512, n_mixer_layers=1, n_heads=8, dropout=0.05)
        raise ValueError(f"Unknown WriterConditioningConfig preset: {preset!r}")


@dataclass
class WriterCondition:
    """Processed uncertainty-aware writer conditioning bundle."""

    global_cond: torch.Tensor  # [B, d_cond]
    rhythm_cond: torch.Tensor  # [B, d_cond]
    constraint_cond: torch.Tensor  # [B, d_cond]
    gesture_tokens: torch.Tensor  # [B, 96, d_cond]
    gesture_gate: torch.Tensor  # [B, 96] in [0, 1], evidence-weighted confidence
    epistemic_uncertainty: torch.Tensor  # [B, 1] in [0, 1]
    raw_global_mean: torch.Tensor  # [B, 256]
    raw_rhythm: torch.Tensor  # [B, 32]
    raw_constraint_style: torch.Tensor  # [B, 32]


def _to_tensor(val: Any, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(val, torch.Tensor):
        t = val.to(device=device, dtype=dtype)
    else:
        t = torch.as_tensor(np.asarray(val), device=device, dtype=dtype)
    return t


def extract_writer_tensors(
    writer: Any,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Extract batched [B, ...] tensors from a WriterPosterior object or dict."""
    getter = (lambda k: writer[k]) if isinstance(writer, dict) else (lambda k: getattr(writer, k))

    global_mean = _to_tensor(getter("global_mean"), device, dtype)
    global_logvar = _to_tensor(getter("global_logvar"), device, dtype)
    gesture_mean = _to_tensor(getter("gesture_mean"), device, dtype)
    gesture_logvar = _to_tensor(getter("gesture_logvar"), device, dtype)
    gesture_evidence = _to_tensor(getter("gesture_evidence"), device, dtype)
    rhythm = _to_tensor(getter("rhythm"), device, dtype)
    constraint_style = _to_tensor(getter("constraint_style"), device, dtype)
    quality = _to_tensor(getter("quality"), device, dtype)

    # Support unbatched inputs transparently by unsqueezing dim 0
    if global_mean.ndim == 1:
        global_mean = global_mean.unsqueeze(0)
        global_logvar = global_logvar.unsqueeze(0)
        gesture_mean = gesture_mean.unsqueeze(0)
        gesture_logvar = gesture_logvar.unsqueeze(0)
        gesture_evidence = gesture_evidence.unsqueeze(0)
        rhythm = rhythm.unsqueeze(0)
        constraint_style = constraint_style.unsqueeze(0)
    if quality.ndim == 0:
        quality = quality.view(1, 1)
    elif quality.ndim == 1:
        quality = quality.unsqueeze(-1)

    return {
        "global_mean": global_mean,
        "global_logvar": global_logvar,
        "gesture_mean": gesture_mean,
        "gesture_logvar": gesture_logvar,
        "gesture_evidence": gesture_evidence,
        "rhythm": rhythm,
        "constraint_style": constraint_style,
        "quality": quality,
    }


class AdaLNModulation(nn.Module):
    """Reusable Adaptive LayerNorm modulation block (zero-initialized gate)."""

    def __init__(self, d_model: int, d_cond: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_cond, d_model * 3),
        )
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(
        self, x: torch.Tensor, cond: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (modulated_x, residual_gate) where cond broadcasts to x."""
        params = self.proj(cond)
        while params.ndim < x.ndim:
            params = params.unsqueeze(-2)
        shift, scale, gate = params.chunk(3, dim=-1)
        x_mod = self.norm(x) * (1.0 + scale.clamp(-1.0, 1.0)) + shift
        return x_mod, torch.tanh(gate)


class _GestureMixerLayer(nn.Module):
    """Self-attention mixer across the 96 gesture families for cross-family transfer."""

    def __init__(self, d_cond: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_cond)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_cond,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_cond)
        self.ffn = nn.Sequential(
            nn.Linear(d_cond, d_cond * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_cond * 2, d_cond),
        )

    def forward(self, tokens: torch.Tensor, global_bias: torch.Tensor) -> torch.Tensor:
        h = self.norm1(tokens + global_bias.unsqueeze(1))
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens


class WriterConditioning(nn.Module):
    """Uncertainty-aware conditioning module over Frozen Contract WriterPosterior."""

    def __init__(self, config: Optional[WriterConditioningConfig] = None) -> None:
        super().__init__()
        self.config = config or WriterConditioningConfig.from_preset("full")
        d = self.config.d_cond

        # Global posterior encoder: [mean, std, precision_weight, rhythm, constraint_style, quality]
        global_in = (
            self.config.global_dim * 2
            + self.config.rhythm_dim
            + self.config.constraint_style_dim
            + 1
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(global_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        self.rhythm_encoder = nn.Sequential(
            nn.Linear(self.config.rhythm_dim + self.config.global_dim + 1, d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.constraint_encoder = nn.Sequential(
            nn.Linear(self.config.constraint_style_dim + self.config.global_dim + 1, d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Learned population gesture prototype embeddings (fallback when evidence == 0)
        self.family_prior_emb = nn.Parameter(
            torch.randn(1, self.config.num_gesture_families, d) * 0.02
        )
        # Per-gesture posterior projection: [mean(32), std(32), log1p(ev)(1), ev_gate(1)]
        self.gesture_obs_proj = nn.Sequential(
            nn.Linear(self.config.gesture_dim * 2 + 2, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Learnable evidence gate parameters (sigmoid(scale * log1p(ev) + bias))
        self.ev_scale = nn.Parameter(torch.tensor(1.5))
        self.ev_bias = nn.Parameter(torch.tensor(-0.5))

        self.global_to_gesture = nn.Linear(d, d)
        self.mixer_layers = nn.ModuleList(
            [
                _GestureMixerLayer(d, self.config.n_heads, self.config.dropout)
                for _ in range(self.config.n_mixer_layers)
            ]
        )
        self.gesture_out_norm = nn.LayerNorm(d)

    def forward(self, writer: Any) -> WriterCondition:
        """Encode WriterPosterior into uncertainty-aware conditioning tensors."""
        param = next(self.parameters())
        tensors = extract_writer_tensors(writer, device=param.device, dtype=param.dtype)

        g_mean = tensors["global_mean"]
        g_logvar = tensors["global_logvar"].clamp(-8.0, 4.0)
        g_std = torch.exp(0.5 * g_logvar)

        gest_mean = tensors["gesture_mean"]
        gest_logvar = tensors["gesture_logvar"].clamp(-8.0, 4.0)
        gest_std = torch.exp(0.5 * gest_logvar)
        gest_ev = tensors["gesture_evidence"].clamp_min(0.0)

        rhythm = tensors["rhythm"]
        c_style = tensors["constraint_style"]
        quality = tensors["quality"].clamp(0.0, 1.0)

        # Global uncertainty dampening: high variance attenuates extreme mean shifts
        g_precision = 1.0 / (1.0 + g_std * g_std)
        g_mean_eff = g_mean * g_precision

        global_in = torch.cat([g_mean_eff, g_std, rhythm, c_style, quality], dim=-1)
        global_cond = self.global_encoder(global_in)

        rhythm_cond = self.rhythm_encoder(torch.cat([rhythm, g_mean_eff, quality], dim=-1))
        constraint_cond = self.constraint_encoder(
            torch.cat([c_style, g_mean_eff, quality], dim=-1)
        )

        # Per-gesture evidence gating: when gesture_evidence == 0, gate is small and
        # token stays close to learned family prior + inferred cross-family transfer.
        log_ev = torch.log1p(gest_ev)
        ev_gate = torch.sigmoid(self.ev_scale * log_ev + self.ev_bias)
        # Strictly zero out evidence contribution when raw evidence == 0
        has_ev = (gest_ev > 0.0).to(param.dtype)
        effective_gate = ev_gate * has_ev

        gest_in = torch.cat(
            [
                gest_mean,
                gest_std,
                log_ev.unsqueeze(-1),
                effective_gate.unsqueeze(-1),
            ],
            dim=-1,
        )
        obs_tokens = self.gesture_obs_proj(gest_in)
        prior_tokens = self.family_prior_emb.expand(g_mean.shape[0], -1, -1)
        tokens = prior_tokens + effective_gate.unsqueeze(-1) * obs_tokens

        g_bias = self.global_to_gesture(global_cond)
        for layer in self.mixer_layers:
            tokens = layer(tokens, g_bias)
        gesture_tokens = self.gesture_out_norm(tokens)

        # Scalar epistemic uncertainty in [0, 1]
        mean_var = torch.exp(g_logvar).mean(dim=-1, keepdim=True)
        missing_ev = 1.0 - effective_gate.mean(dim=-1, keepdim=True)
        epistemic_uncertainty = torch.sigmoid(
            0.5 * torch.log1p(mean_var) + 1.5 * missing_ev - 0.8
        )

        return WriterCondition(
            global_cond=global_cond,
            rhythm_cond=rhythm_cond,
            constraint_cond=constraint_cond,
            gesture_tokens=gesture_tokens,
            gesture_gate=effective_gate,
            epistemic_uncertainty=epistemic_uncertainty,
            raw_global_mean=g_mean,
            raw_rhythm=rhythm,
            raw_constraint_style=c_style,
        )
