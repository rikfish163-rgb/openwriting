"""Kinematic Dynamics Head for MotorField.

Given deformed cubic Bézier segments `[S, 4, 2]` and stroke context features,
predicts physically valid MotorIR kinematic channels:
- duration_ms [S]: strictly positive, anchored to stroke arc-length & writer speed
- time_warp [S, 4]: strictly monotonic in [0, 1] with endpoints (0.0, ..., 1.0)
- pressure [S, 4]: bounded in [0, 1] with natural entry/exit (顿笔) modulation,
  and EXACT 0.0 enforced on pen-up operations (LIFT, AIR_MOVE)!
- tilt_xy [S, 4, 2]: realistic pen tilt in radians
- nib_angle [S, 4]: pen nib angle in [-pi, pi]
- observation [S, 7]: explicit Observation.GENERATED (3) or Observation.INFERRED (2)
- confidence [S, 7]: calibrated channel confidences in [0, 1]
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts.motor_ir import NUM_CHANNELS, Observation, Operation
from openwriting.models.shared.writer_conditioning import WriterCondition

OP_LIFT = int(Operation.LIFT)
OP_AIR_MOVE = int(Operation.AIR_MOVE)
OP_DOT = int(Operation.DOT)


@dataclass
class DynamicsHeadConfig:
    """Configuration for KinematicDynamicsHead."""

    d_stroke: int = 512
    d_cond: int = 512
    d_state: int = 384
    d_dyn: int = 512
    n_layers: int = 2
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.05

    @classmethod
    def from_preset(cls, preset: str = "full") -> "DynamicsHeadConfig":
        if preset == "tiny":
            return cls(
                d_stroke=128,
                d_cond=128,
                d_state=128,
                d_dyn=128,
                n_layers=1,
                n_heads=4,
                d_ff=256,
                dropout=0.0,
            )
        if preset == "medium":
            return cls(
                d_stroke=256,
                d_cond=256,
                d_state=256,
                d_dyn=256,
                n_layers=2,
                n_heads=4,
                d_ff=768,
                dropout=0.05,
            )
        if preset == "full":
            return cls(
                d_stroke=512,
                d_cond=512,
                d_state=384,
                d_dyn=512,
                n_layers=2,
                n_heads=8,
                d_ff=1536,
                dropout=0.05,
            )
        raise ValueError(f"Unknown DynamicsHeadConfig preset: {preset!r}")


def compute_bezier_kinematic_geometry(bezier_mm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute arc-length estimate `[S]` and 12-dim geometric feature vector `[S, 12]`."""
    p0, p1, p2, p3 = bezier_mm[:, 0], bezier_mm[:, 1], bezier_mm[:, 2], bezier_mm[:, 3]
    d01 = p1 - p0
    d12 = p2 - p1
    d23 = p3 - p2
    chord = p3 - p0

    l01 = torch.norm(d01, dim=-1)
    l12 = torch.norm(d12, dim=-1)
    l23 = torch.norm(d23, dim=-1)
    l_chord = torch.norm(chord, dim=-1)
    poly_len = l01 + l12 + l23
    # Accurate cubic Bézier arc-length approximation: average of chord and control polygon
    arc_len = 0.5 * (l_chord + poly_len)

    # Curvature / turning proxy: cross product magnitude normalized by length
    cross_start = (d01[:, 0] * d12[:, 1] - d01[:, 1] * d12[:, 0]).abs() / (l01 * l12 + 1e-3)
    cross_end = (d12[:, 0] * d23[:, 1] - d12[:, 1] * d23[:, 0]).abs() / (l12 * l23 + 1e-3)

    # Travel distance from previous segment endpoint
    travel = torch.zeros_like(arc_len)
    if bezier_mm.shape[0] > 1:
        travel[1:] = torch.norm(p0[1:] - p3[:-1], dim=-1)

    angle = torch.atan2(chord[:, 1], chord[:, 0])
    feats = torch.stack(
        [
            torch.log1p(arc_len),
            torch.log1p(l_chord),
            torch.log1p(poly_len),
            (poly_len / l_chord.clamp_min(1e-2)).clamp(1.0, 5.0),
            torch.sin(angle),
            torch.cos(angle),
            cross_start.clamp(0.0, 2.0),
            cross_end.clamp(0.0, 2.0),
            torch.log1p(travel),
            (chord[:, 0] / 20.0).clamp(-3.0, 3.0),
            (chord[:, 1] / 20.0).clamp(-3.0, 3.0),
            (arc_len / 20.0).clamp(0.0, 5.0),
        ],
        dim=-1,
    )
    return arc_len, feats


class _DynamicsTransformerLayer(nn.Module):
    """Pre-LN sequence layer modeling inter-stroke kinematic rhythm & pressure continuity."""

    def __init__(self, d_dyn: int, n_heads: int, d_ff: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_dyn)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_dyn,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(d_dyn)
        self.ffn = nn.Sequential(
            nn.Linear(d_dyn, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_dyn),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        out, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + out
        x = x + self.ffn(self.norm2(x))
        return x


class KinematicDynamicsHead(nn.Module):
    """Predicts positive duration, monotonic time_warp, bounded pressure, tilt, and nib_angle."""

    def __init__(self, config: Optional[DynamicsHeadConfig] = None) -> None:
        super().__init__()
        self.config = config or DynamicsHeadConfig.from_preset("full")
        d = self.config.d_dyn

        self.op_emb = nn.Embedding(8, 32)
        in_dim = 12 + 32 + self.config.d_stroke + self.config.d_cond * 2 + self.config.d_state + 1
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.layers = nn.ModuleList(
            [
                _DynamicsTransformerLayer(d, self.config.n_heads, self.config.d_ff, self.config.dropout)
                for _ in range(self.config.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)

        # Dedicated physical channel heads
        self.duration_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.time_warp_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 3))
        self.pressure_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 4))
        self.tilt_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 8))
        self.nib_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 4))
        self.conf_head = nn.Sequential(
            nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, NUM_CHANNELS)
        )

        # Physically realistic baseline biases (natural gel/fountain writing profile)
        nn.init.zeros_(self.duration_head[-1].bias)
        nn.init.zeros_(self.time_warp_head[-1].bias)
        with torch.no_grad():
            # Entry/mid/exit pressure profile (~0.56, 0.68, 0.66, 0.54)
            self.pressure_head[-1].bias.copy_(torch.tensor([0.25, 0.75, 0.68, 0.16]))
            # Mild natural right-handed pen tilt (~0.18, -0.12 rad)
            self.tilt_head[-1].bias.copy_(
                torch.tensor([0.24, -0.16, 0.24, -0.16, 0.24, -0.16, 0.24, -0.16])
            )
            self.nib_head[-1].bias.fill_(0.15)
            self.conf_head[-1].bias.fill_(1.5)

    def forward(
        self,
        *,
        bezier_mm: torch.Tensor,  # [S, 4, 2]
        operation: torch.Tensor,  # [S] long
        stroke_features: torch.Tensor,  # [S, d_stroke]
        state_seg: torch.Tensor,  # [S, d_state]
        speed_scale: torch.Tensor,  # [S]
        writer_cond: WriterCondition,
        mode: str = "generate",
    ) -> Dict[str, torch.Tensor]:
        """Predict all MotorIR kinematic channels and explicit Observation/confidence tags.

        Args:
            mode: "generate" tags channels Observation.GENERATED (3);
                  "infer" tags geometry MEASURED/INFERRED and dynamics Observation.INFERRED (2).
        """
        n_seg = bezier_mm.shape[0]
        device = bezier_mm.device
        dtype = bezier_mm.dtype
        if n_seg == 0:
            return {
                "duration_ms": bezier_mm.new_zeros((0,)),
                "time_warp": bezier_mm.new_zeros((0, 4)),
                "pressure": bezier_mm.new_zeros((0, 4)),
                "tilt_xy": bezier_mm.new_zeros((0, 4, 2)),
                "nib_angle": bezier_mm.new_zeros((0, 4)),
                "observation": torch.zeros((0, NUM_CHANNELS), dtype=torch.uint8, device=device),
                "confidence": bezier_mm.new_zeros((0, NUM_CHANNELS)),
            }

        arc_len, geom_feats = compute_bezier_kinematic_geometry(bezier_mm)
        w_glob = writer_cond.global_cond.expand(n_seg, -1)
        w_rhy = writer_cond.rhythm_cond.expand(n_seg, -1)

        inp = torch.cat(
            [
                geom_feats,
                self.op_emb(operation.clamp(0, 7)),
                stroke_features,
                w_glob,
                w_rhy,
                state_seg,
                speed_scale.unsqueeze(-1),
            ],
            dim=-1,
        )
        x = self.in_proj(inp).unsqueeze(0)  # [1, S, d_dyn]

        attn_mask = None
        if n_seg > 96:
            idx = torch.arange(n_seg, device=device)
            attn_mask = (idx[:, None] - idx[None, :]).abs() > 48

        for layer in self.layers:
            x = layer(x, attn_mask=attn_mask)
        h = self.out_norm(x).squeeze(0)  # [S, d_dyn]

        is_pen_up = (operation == OP_LIFT) | (operation == OP_AIR_MOVE)
        is_dot = operation == OP_DOT

        # 1. Strictly positive duration_ms anchored to physical arc-length & writing speed
        # Typical handwriting speed ~45 mm/s -> 22 ms/mm + contact inertia ~25 ms
        speed_eff = speed_scale.clamp(0.4, 2.5)
        base_dur = torch.where(
            is_dot,
            torch.full_like(arc_len, 32.0),
            torch.where(
                is_pen_up,
                18.0 + arc_len * (10.0 / speed_eff),
                24.0 + arc_len * (18.0 / speed_eff),
            ),
        )
        dur_mod = torch.exp(0.45 * torch.tanh(self.duration_head(h).squeeze(-1)))
        duration_ms = (base_dur * dur_mod).clamp(min=5.0, max=2500.0)

        # 2. Strictly monotonic time_warp [S, 4] with endpoints 0.0 and 1.0
        tw_logits = self.time_warp_head(h)  # [S, 3]
        deltas = F.softmax(tw_logits, dim=-1)
        # Keep interior steps strictly positive (>= 0.05) and sum to 1.0
        deltas = 0.05 + 0.85 * deltas
        deltas = deltas / deltas.sum(dim=-1, keepdim=True)
        c1 = deltas[:, 0]
        c2 = (deltas[:, 0] + deltas[:, 1]).clamp(max=0.999)
        time_warp = torch.stack(
            [torch.zeros_like(c1), c1, c2, torch.ones_like(c1)], dim=-1
        )

        # 3. Bounded pressure in [0, 1], strictly 0.0 for LIFT and AIR_MOVE!
        raw_p = torch.sigmoid(self.pressure_head(h))  # [S, 4] in (0, 1)
        # Keep contact strokes visibly inked (0.15..0.98) while strictly zeroing pen-up
        contact_p = 0.15 + 0.83 * raw_p
        pressure = torch.where(is_pen_up.unsqueeze(-1), torch.zeros_like(contact_p), contact_p)

        # 4. Pen tilt_xy [S, 4, 2] in [-0.75, 0.75] rad & nib_angle [S, 4] in [-pi, pi]
        tilt_xy = 0.75 * torch.tanh(self.tilt_head(h)).view(n_seg, 4, 2)
        nib_angle = math.pi * torch.tanh(self.nib_head(h))

        # 5. Explicit Observation tags & calibrated confidences in [0, 1]
        if mode == "infer":
            obs = torch.full((n_seg, NUM_CHANNELS), int(Observation.INFERRED), dtype=torch.uint8, device=device)
        else:
            obs = torch.full((n_seg, NUM_CHANNELS), int(Observation.GENERATED), dtype=torch.uint8, device=device)

        # Modulate confidence slightly by writer epistemic certainty
        uncert = writer_cond.epistemic_uncertainty[0, 0].clamp(0.0, 1.0)
        confidence = (0.55 + 0.43 * torch.sigmoid(self.conf_head(h))) * (1.0 - 0.15 * uncert)
        confidence = confidence.clamp(0.0, 1.0).to(dtype=dtype)

        return {
            "duration_ms": duration_ms,
            "time_warp": time_warp,
            "pressure": pressure,
            "tilt_xy": tilt_xy,
            "nib_angle": nib_angle,
            "observation": obs,
            "confidence": confidence,
        }
