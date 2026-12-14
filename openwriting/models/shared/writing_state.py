"""Breakthrough II: Constraint-Response Policy & Multi-Timescale Writing State.

1. Constraint-Response Policy:
       delta_q = f_theta(z_w, phi(G), C)
   Modulates scale, aspect ratio, spacing, slant, baseline offset, join tendency,
   and writing speed in response to spatial constraints (narrow table cells,
   tight lines, superscripts/subscripts, plot labels).

2. Multi-Timescale Writing State:
       h_{j+1} = rho_j * h_j + B z_w + U phi(G_j, C_j) + eps_j
   Maintains coupled fast (glyph), medium (word/phrase), and slow (line/page)
   autocorrelated writing state across sequential document nodes, producing
   coherent natural variation across repeated occurrences of the same character
   without uncorrelated jitter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from openwriting.contracts.document_graph import NodeType
from openwriting.models.shared.graph_encoder import GraphEncoding
from openwriting.models.shared.writer_conditioning import WriterCondition

NODE_LINE = int(NodeType.LINE)
NODE_GLYPH = int(NodeType.GLYPH)
NODE_FORMULA = int(NodeType.FORMULA)
NODE_FRACTION = int(NodeType.FRACTION)
NODE_ROOT = int(NodeType.ROOT)
NODE_SUPERSCRIPT = int(NodeType.SUPERSCRIPT)
NODE_SUBSCRIPT = int(NodeType.SUBSCRIPT)
NODE_TABLE = int(NodeType.TABLE)
NODE_CELL = int(NodeType.CELL)
NODE_PLOT = int(NodeType.PLOT)
NODE_AXIS = int(NodeType.AXIS)
NODE_TICK = int(NodeType.TICK)
NODE_CURVE = int(NodeType.CURVE)
NODE_MARKER = int(NodeType.MARKER)
NODE_LABEL = int(NodeType.LABEL)

CONSTRAINT_FEATURE_DIM = 16


@dataclass
class WritingStateConfig:
    """Configuration for ConstraintResponsePolicy + MultiTimescaleWritingState."""

    d_graph: int = 384
    d_cond: int = 512
    d_state: int = 384
    d_hidden: int = 768
    dropout: float = 0.05

    @classmethod
    def from_preset(cls, preset: str = "full") -> "WritingStateConfig":
        if preset == "tiny":
            return cls(d_graph=128, d_cond=128, d_state=128, d_hidden=192, dropout=0.0)
        if preset == "medium":
            return cls(d_graph=256, d_cond=256, d_state=256, d_hidden=512, dropout=0.05)
        if preset == "full":
            return cls(d_graph=384, d_cond=512, d_state=384, d_hidden=768, dropout=0.05)
        raise ValueError(f"Unknown WritingStateConfig preset: {preset!r}")


@dataclass
class WritingPolicyOutput:
    """Physically interpretable policy modulations delta_q per node."""

    scale_x: torch.Tensor  # [B, N] positive multiplicative scale
    scale_y: torch.Tensor  # [B, N] positive multiplicative scale
    aspect_squeeze: torch.Tensor  # [B, N] in [-0.45, 0.25] (negative = squeeze x)
    spacing_scale: torch.Tensor  # [B, N] positive spacing multiplier
    slant_rad: torch.Tensor  # [B, N] radians in [-0.28, 0.28]
    baseline_offset_mm: torch.Tensor  # [B, N] vertical baseline shift in mm
    join_tendency: torch.Tensor  # [B, N] in [0, 1]
    speed_scale: torch.Tensor  # [B, N] positive speed multiplier
    policy_embed: torch.Tensor  # [B, N, d_state]
    constraint_features: torch.Tensor  # [B, N, 16]


@dataclass
class WritingStateOutput:
    """Combined output of ConstraintResponsePolicy and MultiTimescaleWritingState."""

    policy: WritingPolicyOutput
    state_seq: torch.Tensor  # [B, N, d_state]
    rho_seq: torch.Tensor  # [B, N, d_state]


def compute_constraint_features(graph_enc: GraphEncoding) -> torch.Tensor:
    """Extract physically normalized constraint vector C [B, N, 16] from GraphEncoding."""
    boxes = graph_enc.node_boxes_mm  # [B, N, 4]
    node_types = graph_enc.node_types  # [B, N]
    parent_ids = graph_enc.parent_ids  # [B, N]
    constraints = graph_enc.constraints  # [B, N]
    bsz, n_nodes, _ = boxes.shape
    device = boxes.device
    dtype = boxes.dtype

    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    w = (x2 - x1).clamp_min(0.25)
    h = (y2 - y1).clamp_min(0.25)
    aspect = (w / h).clamp(0.1, 10.0)

    # Parent box ratio & parent type lookup
    safe_parent = parent_ids.clamp(0, max(n_nodes - 1, 0))
    has_parent = (parent_ids >= 0) & (parent_ids < n_nodes)
    p_boxes = torch.gather(boxes, 1, safe_parent.unsqueeze(-1).expand(-1, -1, 4))
    p_types = torch.gather(node_types, 1, safe_parent)
    p_w = (p_boxes[..., 2] - p_boxes[..., 0]).clamp_min(0.5)
    p_h = (p_boxes[..., 3] - p_boxes[..., 1]).clamp_min(0.5)

    w_ratio = torch.where(has_parent, (w / p_w).clamp(0.0, 2.0), torch.ones_like(w))
    h_ratio = torch.where(has_parent, (h / p_h).clamp(0.0, 2.0), torch.ones_like(h))

    # Contextual structural flags
    in_cell = (has_parent & (p_types == NODE_CELL)) | (node_types == NODE_CELL)
    is_sup = (node_types == NODE_SUPERSCRIPT) | (has_parent & (p_types == NODE_SUPERSCRIPT))
    is_sub = (node_types == NODE_SUBSCRIPT) | (has_parent & (p_types == NODE_SUBSCRIPT))
    is_frac = (node_types == NODE_FRACTION) | (has_parent & (p_types == NODE_FRACTION))
    is_math = (
        is_sup
        | is_sub
        | is_frac
        | (node_types == NODE_FORMULA)
        | (node_types == NODE_ROOT)
        | (has_parent & ((p_types == NODE_FORMULA) | (p_types == NODE_ROOT)))
    )
    is_plot = (
        (node_types == NODE_PLOT)
        | (node_types == NODE_AXIS)
        | (node_types == NODE_TICK)
        | (node_types == NODE_CURVE)
        | (node_types == NODE_MARKER)
        | (node_types == NODE_LABEL)
        | (has_parent & (p_types == NODE_PLOT))
    )

    # Narrowness / cramping heuristics in mm (standard Chinese glyph ~5-8mm)
    narrow_box = torch.relu(1.0 - w / 5.5).clamp(0.0, 1.0)
    short_box = torch.relu(1.0 - h / 5.5).clamp(0.0, 1.0)
    cramped = torch.clamp(narrow_box + 0.5 * short_box + 0.4 * in_cell.to(dtype), 0.0, 1.5)
    has_constraint_bits = (constraints > 0).to(dtype)

    # Line break indicator: detect large jump in y or jump back in x from previous node
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    dx_prev = torch.zeros_like(cx)
    dy_prev = torch.zeros_like(cy)
    if n_nodes > 1:
        dx_prev[:, 1:] = cx[:, 1:] - cx[:, :-1]
        dy_prev[:, 1:] = cy[:, 1:] - cy[:, :-1]
    line_jump = ((dy_prev.abs() > 3.5) | (dx_prev < -15.0)).to(dtype)

    return torch.stack(
        [
            (w / 10.0).clamp(0.0, 5.0),
            (h / 10.0).clamp(0.0, 5.0),
            torch.log(aspect),
            w_ratio,
            h_ratio,
            narrow_box,
            short_box,
            cramped,
            in_cell.to(dtype),
            is_sup.to(dtype),
            is_sub.to(dtype),
            is_frac.to(dtype),
            is_math.to(dtype),
            is_plot.to(dtype),
            has_constraint_bits,
            line_jump,
        ],
        dim=-1,
    ).to(device=device, dtype=dtype)


class ConstraintResponsePolicy(nn.Module):
    """Predicts physically grounded writing adaptation delta_q = f_theta(z_w, phi(G), C)."""

    def __init__(self, config: WritingStateConfig) -> None:
        super().__init__()
        self.config = config
        in_dim = config.d_graph + config.d_cond * 2 + CONSTRAINT_FEATURE_DIM
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, config.d_hidden),
            nn.LayerNorm(config.d_hidden),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_hidden, config.d_hidden),
            nn.LayerNorm(config.d_hidden),
            nn.SiLU(),
            nn.Linear(config.d_hidden, config.d_state),
            nn.LayerNorm(config.d_state),
        )
        # 8 scalar policy channels
        self.policy_head = nn.Linear(config.d_state, 8)
        nn.init.zeros_(self.policy_head.bias)
        nn.init.normal_(self.policy_head.weight, std=0.02)

    def forward(
        self,
        graph_enc: GraphEncoding,
        writer_cond: WriterCondition,
        imperfections: Optional[Dict[str, float]] = None,
    ) -> WritingPolicyOutput:
        imp = imperfections or {}
        cell_squeeze_knob = float(imp.get("cell_squeeze", 0.15))
        baseline_wobble_knob = float(imp.get("baseline_wobble", 0.15))

        c_feat = compute_constraint_features(graph_enc)  # [B, N, 16]
        bsz, n_nodes, _ = graph_enc.node_embeddings.shape

        zw_global = writer_cond.global_cond.unsqueeze(1).expand(bsz, n_nodes, -1)
        zw_cons = writer_cond.constraint_cond.unsqueeze(1).expand(bsz, n_nodes, -1)

        inp = torch.cat([graph_enc.node_embeddings, zw_global, zw_cons, c_feat], dim=-1)
        policy_embed = self.trunk(inp)
        raw = self.policy_head(policy_embed)  # [B, N, 8]

        boxes = graph_enc.node_boxes_mm
        box_h = (boxes[..., 3] - boxes[..., 1]).clamp_min(0.5)
        narrow = c_feat[..., 5]
        in_cell = c_feat[..., 8]
        is_sup = c_feat[..., 9]
        is_sub = c_feat[..., 10]
        is_math = c_feat[..., 12]
        is_plot = c_feat[..., 13]

        # Physics-guided inductive priors combined with learned residuals
        squeeze_prior = -(0.12 * narrow + 0.10 * cell_squeeze_knob * in_cell)
        aspect_squeeze = (0.18 * torch.tanh(raw[..., 2]) + squeeze_prior).clamp(-0.40, 0.20)

        script_shrink = 1.0 - 0.08 * (is_sup + is_sub).clamp(0.0, 1.0)
        scale_x = torch.exp(0.18 * torch.tanh(raw[..., 0])) * (1.0 + aspect_squeeze).clamp(0.55, 1.2) * script_shrink
        scale_y = torch.exp(0.16 * torch.tanh(raw[..., 1])) * script_shrink
        spacing_scale = torch.exp(0.18 * torch.tanh(raw[..., 3]) - 0.10 * in_cell)
        slant_rad = 0.24 * torch.tanh(raw[..., 4]) * (1.0 - 0.65 * is_plot)

        # Baseline offset bounded tightly inside boxes, zeroed on plot anchors
        wobble_scale = (0.04 + 0.06 * baseline_wobble_knob) * (1.0 - 0.9 * is_plot)
        baseline_offset_mm = wobble_scale * box_h * torch.tanh(raw[..., 5])

        # Cursive join tendency suppressed in table cells, math, and plots
        join_suppress = 1.0 - 0.75 * torch.clamp(in_cell + is_math + is_plot, 0.0, 1.0)
        join_tendency = torch.sigmoid(raw[..., 6] - 0.5) * join_suppress

        # Writing speed slows down under tight precision constraints
        speed_scale = torch.exp(
            0.25 * torch.tanh(raw[..., 7]) - 0.12 * in_cell - 0.15 * is_plot
        )

        return WritingPolicyOutput(
            scale_x=scale_x,
            scale_y=scale_y,
            aspect_squeeze=aspect_squeeze,
            spacing_scale=spacing_scale,
            slant_rad=slant_rad,
            baseline_offset_mm=baseline_offset_mm,
            join_tendency=join_tendency,
            speed_scale=speed_scale,
            policy_embed=policy_embed,
            constraint_features=c_feat,
        )


class MultiTimescaleWritingState(nn.Module):
    """Multi-timescale recurrent writing state:
        h_{j+1} = rho_j * h_j + B z_w + U phi(G_j, C_j) + eps_j
    """

    def __init__(self, config: WritingStateConfig) -> None:
        super().__init__()
        self.config = config
        d_s = config.d_state

        # Partition state dimensions into fast / medium / slow persistence bands
        n_fast = d_s // 3
        n_med = d_s // 3
        n_slow = d_s - n_fast - n_med
        init_logits = torch.cat(
            [
                torch.full((n_fast,), -0.6),  # sigmoid ~ 0.35 (fast glyph scale)
                torch.full((n_med,), 1.4),  # sigmoid ~ 0.80 (medium word scale)
                torch.full((n_slow,), 3.1),  # sigmoid ~ 0.96 (slow line/page scale)
            ]
        )
        self.rho_base = nn.Parameter(init_logits)

        # Writer-modulated persistence & line-break partial reset
        self.rho_writer_proj = nn.Linear(config.d_cond, d_s)
        self.rho_break_proj = nn.Linear(1, d_s)
        nn.init.zeros_(self.rho_writer_proj.weight)
        nn.init.zeros_(self.rho_writer_proj.bias)

        # State transition maps B (writer) and U (graph + constraint policy)
        self.B_proj = nn.Sequential(
            nn.Linear(config.d_cond, config.d_hidden),
            nn.SiLU(),
            nn.Linear(config.d_hidden, d_s),
        )
        self.U_proj = nn.Sequential(
            nn.Linear(config.d_graph + d_s + CONSTRAINT_FEATURE_DIM, config.d_hidden),
            nn.SiLU(),
            nn.Linear(config.d_hidden, d_s),
        )
        self.init_state_proj = nn.Linear(config.d_cond, d_s)

        # Low-rank correlated innovation matrix for natural (non-jittery) motor variation
        self.noise_rank = min(32, d_s)
        self.eps_factor = nn.Linear(self.noise_rank, d_s, bias=False)
        self.eps_scale_proj = nn.Sequential(
            nn.Linear(config.d_cond + CONSTRAINT_FEATURE_DIM, d_s),
            nn.Sigmoid(),
        )
        self.out_norm = nn.LayerNorm(d_s)

    def forward(
        self,
        graph_enc: GraphEncoding,
        writer_cond: WriterCondition,
        policy: WritingPolicyOutput,
        generator: Optional[torch.Generator] = None,
        state_noise: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, n_nodes, _ = graph_enc.node_embeddings.shape
        d_s = self.config.d_state
        device = graph_enc.node_embeddings.device
        dtype = graph_enc.node_embeddings.dtype

        c_feat = policy.constraint_features  # [B, N, 16]
        line_jump = c_feat[..., 15:16]  # [B, N, 1]
        is_plot = c_feat[..., 13:14]

        # Precompute B z_w and U phi(G_j, C_j) in parallel across nodes
        b_zw = 0.25 * torch.tanh(self.B_proj(writer_cond.global_cond))  # [B, d_s]
        u_in = torch.cat([graph_enc.node_embeddings, policy.policy_embed, c_feat], dim=-1)
        u_all = 0.35 * torch.tanh(self.U_proj(u_in))  # [B, N, d_s]

        rho_w = 0.3 * torch.tanh(self.rho_writer_proj(writer_cond.rhythm_cond))  # [B, d_s]
        rho_logits = (
            self.rho_base.view(1, 1, d_s)
            + rho_w.unsqueeze(1)
            - torch.relu(self.rho_break_proj(line_jump))
        )
        rho_seq = torch.sigmoid(rho_logits).clamp(0.05, 0.985)  # [B, N, d_s]

        # Correlated low-rank innovation eps_j scaled by sqrt(1 - rho_j^2)
        if state_noise > 0.0:
            z_eps = torch.randn(
                (bsz, n_nodes, self.noise_rank),
                generator=generator,
                device=device,
                dtype=dtype,
            )
            eps_raw = self.eps_factor(z_eps)  # [B, N, d_s]
            eps_gate = self.eps_scale_proj(
                torch.cat(
                    [writer_cond.rhythm_cond.unsqueeze(1).expand(bsz, n_nodes, -1), c_feat],
                    dim=-1,
                )
            )
            # Suppress random innovation on precision plot elements
            plot_damp = 1.0 - 0.85 * is_plot
            eps_scale = (
                0.35
                * float(state_noise)
                * plot_damp
                * eps_gate
                * torch.sqrt((1.0 - rho_seq * rho_seq).clamp_min(1e-4))
            )
            eps_all = eps_scale * eps_raw
        else:
            eps_all = torch.zeros((bsz, n_nodes, d_s), device=device, dtype=dtype)

        # Sequential recurrence: h_{j+1} = rho_j * h_j + (1 - rho_j) * (B z_w + U_j) + eps_j
        # Keeping (1 - rho_j) damping on steady inputs guarantees bounded stationary variance
        # while maintaining exact linear AR(1) form h_{j+1} = rho_j h_j + B' z_w + U' phi + eps_j.
        h = 0.25 * torch.tanh(self.init_state_proj(writer_cond.global_cond))  # [B, d_s]
        states = []
        for j in range(n_nodes):
            rho_j = rho_seq[:, j, :]
            drive_j = (1.0 - rho_j) * (b_zw + u_all[:, j, :])
            h = rho_j * h + drive_j + eps_all[:, j, :]
            # Soft saturation keeps long documents stable without hard clipping
            h = 3.0 * torch.tanh(h / 3.0)
            states.append(h)

        state_seq = self.out_norm(torch.stack(states, dim=1))
        state_seq = state_seq * graph_enc.node_mask.unsqueeze(-1).to(dtype)
        return state_seq, rho_seq


class WritingStateAndPolicy(nn.Module):
    """Combined Breakthrough II module: ConstraintResponsePolicy + MultiTimescaleWritingState."""

    def __init__(self, config: Optional[WritingStateConfig] = None) -> None:
        super().__init__()
        self.config = config or WritingStateConfig.from_preset("full")
        self.policy = ConstraintResponsePolicy(self.config)
        self.state = MultiTimescaleWritingState(self.config)

    def forward(
        self,
        graph_enc: GraphEncoding,
        writer_cond: WriterCondition,
        generator: Optional[torch.Generator] = None,
        imperfections: Optional[Dict[str, float]] = None,
    ) -> WritingStateOutput:
        imp = imperfections or {}
        state_noise = float(imp.get("state_noise", 1.0))
        policy_out = self.policy(graph_enc, writer_cond, imperfections=imp)
        state_seq, rho_seq = self.state(
            graph_enc,
            writer_cond,
            policy_out,
            generator=generator,
            state_noise=state_noise,
        )
        return WritingStateOutput(
            policy=policy_out,
            state_seq=state_seq,
            rho_seq=rho_seq,
        )
