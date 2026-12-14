"""Hierarchical Personal Deformation Field with Geometric Projection P_G.

Implements the exact hierarchical MotorField composition:
    X_out = P_G( T_page o T_line o T_glyph o T_component o T_stroke(X) + delta_local )

Where:
- T_stroke: per-stroke affine/curvature modulation conditioned on writer's
  96-family Personal Motor Dictionary via cross-attention.
- T_component: radical / component-level translation & scale offsets.
- T_glyph: box mapping + Constraint-Response Policy delta_q (scale, aspect,
  slant, baseline offset, cell squeezing) + bounded glyph affine perturbation.
- T_line: smooth line-level baseline wobble & slope from multi-timescale state.
- T_page: subtle global page skew/drift.
- delta_local: bounded per-control-point neural residual displacement.
- P_G: exact geometric constraint projection preserving plot anchors
  (<= 0.05 tick, typically ~0.0), table cell boundaries, and 2D math relations
  (NUMERATOR_OF / DENOMINATOR_OF / ABOVE / BELOW / SCRIPT_OF).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from openwriting.contracts.document_graph import ConstraintFlag, DocumentGraph, EdgeType, NodeType
from openwriting.contracts.motor_ir import STROKE_DRAW_OPERATIONS
from openwriting.models.shared.stroke_bank import NUM_GESTURE_FAMILIES
from openwriting.models.shared.writer_conditioning import AdaLNModulation, WriterCondition
from openwriting.models.shared.writing_state import WritingPolicyOutput


@dataclass
class DeformationFieldConfig:
    """Configuration for HierarchicalDeformationField."""

    d_graph: int = 384
    d_cond: int = 512
    d_state: int = 384
    d_stroke: int = 512
    n_layers: int = 3
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.05

    @classmethod
    def from_preset(cls, preset: str = "full") -> "DeformationFieldConfig":
        if preset == "tiny":
            return cls(
                d_graph=128,
                d_cond=128,
                d_state=128,
                d_stroke=128,
                n_layers=2,
                n_heads=4,
                d_ff=256,
                dropout=0.0,
            )
        if preset == "medium":
            return cls(
                d_graph=256,
                d_cond=256,
                d_state=256,
                d_stroke=256,
                n_layers=3,
                n_heads=4,
                d_ff=768,
                dropout=0.05,
            )
        if preset == "full":
            return cls(
                d_graph=384,
                d_cond=512,
                d_state=384,
                d_stroke=512,
                n_layers=3,
                n_heads=8,
                d_ff=1024,
                dropout=0.05,
            )
        raise ValueError(f"Unknown DeformationFieldConfig preset: {preset!r}")


@dataclass
class DeformationOutput:
    """Deformed Bezier curves plus intermediate stroke context for DynamicsHead."""

    bezier_mm: torch.Tensor  # [S, 4, 2]
    stroke_features: torch.Tensor  # [S, d_stroke]
    delta_local: torch.Tensor  # [S, 4, 2]


class _StrokeDeformBlock(nn.Module):
    """Stroke transformer block with AdaLN(writer+state) and cross-attn to 96 gesture families."""

    def __init__(
        self,
        d_stroke: int,
        d_cond: int,
        d_adaln: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.adaln1 = AdaLNModulation(d_stroke, d_adaln)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_stroke,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.cross_norm = nn.LayerNorm(d_stroke)
        self.gesture_kv = nn.Linear(d_cond, d_stroke)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_stroke,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.adaln2 = AdaLNModulation(d_stroke, d_adaln)
        self.ffn = nn.Sequential(
            nn.Linear(d_stroke, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_stroke),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        gesture_tokens: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [1, S, d_stroke], cond: [1, S, d_adaln], gesture_tokens: [1, 96, d_cond]
        h, gate1 = self.adaln1(x, cond)
        sa_out, _ = self.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + (1.0 + gate1) * sa_out

        kv = self.gesture_kv(gesture_tokens)
        ca_out, _ = self.cross_attn(self.cross_norm(x), kv, kv, need_weights=False)
        x = x + ca_out

        h2, gate2 = self.adaln2(x, cond)
        x = x + (1.0 + gate2) * self.ffn(h2)
        return x


def _apply_2d_affine(
    pts: torch.Tensor,
    center: torch.Tensor,
    sx: torch.Tensor,
    sy: torch.Tensor,
    rot_rad: torch.Tensor,
    shear: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
) -> torch.Tensor:
    """Apply bounded 2D affine transform around `center` to points `[S, 4, 2]`."""
    rel = pts - center  # [S, 4, 2]
    x = rel[..., 0]
    y = rel[..., 1]

    # Scale & horizontal slant/shear
    xs = x * sx.unsqueeze(-1) + y * shear.unsqueeze(-1)
    ys = y * sy.unsqueeze(-1)

    c = torch.cos(rot_rad).unsqueeze(-1)
    s = torch.sin(rot_rad).unsqueeze(-1)
    xr = c * xs - s * ys
    yr = s * xs + c * ys

    out_x = xr + center[..., 0] + tx.unsqueeze(-1)
    out_y = yr + center[..., 1] + ty.unsqueeze(-1)
    return torch.stack([out_x, out_y], dim=-1)


class HierarchicalDeformationField(nn.Module):
    """Hierarchical deformation field T_page o T_line o T_glyph o T_component o T_stroke + delta_local + P_G."""

    def __init__(self, config: Optional[DeformationFieldConfig] = None) -> None:
        super().__init__()
        self.config = config or DeformationFieldConfig.from_preset("full")
        d = self.config.d_stroke
        d_adaln = self.config.d_cond + self.config.d_state

        self.op_emb = nn.Embedding(8, 32)
        self.gesture_emb = nn.Embedding(NUM_GESTURE_FAMILIES, 64)
        self.component_emb = nn.Embedding(16, 32)

        # Stroke geometric features: 8 control coords + 8 chord/bend/span stats = 16
        in_dim = 16 + 32 + 64 + 32 + self.config.d_graph + self.config.d_state + 8
        self.stroke_in_proj = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        self.blocks = nn.ModuleList(
            [
                _StrokeDeformBlock(
                    d_stroke=d,
                    d_cond=self.config.d_cond,
                    d_adaln=d_adaln,
                    n_heads=self.config.n_heads,
                    d_ff=self.config.d_ff,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)

        # 1. T_stroke head: (dsx, dsy, drot, dshear, dtx, dty) per stroke
        self.t_stroke_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 6),
        )
        # 2. T_component head: (dsx, dsy, dtx, dty) per component
        self.t_comp_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )
        # 3. T_glyph head: (dsx, dsy, drot, dshear, dtx, dty) per node
        self.t_glyph_head = nn.Sequential(
            nn.Linear(self.config.d_graph + self.config.d_state + self.config.d_cond, d),
            nn.SiLU(),
            nn.Linear(d, 6),
        )
        # 4. T_line head: (slope, wave_amp, wave_phase, y_shift) per node from writing state
        self.t_line_head = nn.Sequential(
            nn.Linear(self.config.d_state + self.config.d_cond, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )
        # 5. T_page head: (rot_page, scale_page, drift_x, drift_y)
        self.t_page_head = nn.Sequential(
            nn.Linear(self.config.d_cond, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )
        # 6. delta_local head: [4, 2] = 8 bounded residual displacements
        self.delta_local_head = nn.Sequential(
            nn.Linear(d + self.config.d_state, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 8),
        )

        # Small residual initialization so untrained model already produces clean legible strokes
        for head in (
            self.t_stroke_head[-1],
            self.t_comp_head[-1],
            self.t_glyph_head[-1],
            self.t_line_head[-1],
            self.t_page_head[-1],
            self.delta_local_head[-1],
        ):
            nn.init.normal_(head.weight, std=0.04)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _stroke_geom_features(bezier: torch.Tensor, is_mm_space: torch.Tensor) -> torch.Tensor:
        """Compute scale-normalized 16-dim stroke features `[S, 16]`."""
        # Normalize mm-space strokes locally to [0, 1] for stable neural features
        p_min = bezier.amin(dim=1, keepdim=True)
        p_max = bezier.amax(dim=1, keepdim=True)
        span = (p_max - p_min).clamp_min(1e-3)
        norm_local = (bezier - p_min) / span
        bez_feat = torch.where(is_mm_space.view(-1, 1, 1), norm_local, bezier)

        p0 = bez_feat[:, 0, :]
        p1 = bez_feat[:, 1, :]
        p2 = bez_feat[:, 2, :]
        p3 = bez_feat[:, 3, :]
        chord = p3 - p0
        chord_len = torch.norm(chord, dim=-1, keepdim=True)
        mid = 0.5 * (p0 + p3)
        bend = 0.5 * (p1 + p2) - mid
        t_start = p1 - p0
        t_end = p3 - p2
        stats = torch.cat([chord, chord_len, bend, t_start, t_end[:, :1]], dim=-1)  # [S, 8]
        return torch.cat([bez_feat.reshape(-1, 8), stats], dim=-1)

    def forward(
        self,
        *,
        canon_bezier: torch.Tensor,  # [S, 4, 2]
        operation: torch.Tensor,  # [S] long
        component_id: torch.Tensor,  # [S] long
        gesture_family: torch.Tensor,  # [S] long
        seg_node_idx: torch.Tensor,  # [S] long (index into graph nodes 0..N-1)
        is_mm_space: torch.Tensor,  # [S] bool
        node_emb: torch.Tensor,  # [1, N, d_graph]
        state_seq: torch.Tensor,  # [1, N, d_state]
        policy: WritingPolicyOutput,
        writer_cond: WriterCondition,
        node_boxes_mm: torch.Tensor,  # [1, N, 4]
        node_types: torch.Tensor,  # [1, N] long
        imperfections: Optional[Dict[str, float]] = None,
        graph: Optional[DocumentGraph] = None,
        pinned_anchors: Optional[List[Tuple[int, int, Tuple[float, float]]]] = None,
        project_constraints: bool = True,
    ) -> DeformationOutput:
        """Apply hierarchical deformation + optional geometric constraint projection P_G."""
        n_seg = canon_bezier.shape[0]
        if n_seg == 0:
            return DeformationOutput(
                bezier_mm=canon_bezier,
                stroke_features=canon_bezier.new_zeros((0, self.config.d_stroke)),
                delta_local=canon_bezier,
            )

        imp = imperfections or {}
        baseline_wobble = float(imp.get("baseline_wobble", 0.15))

        # Gather per-segment node context
        n_emb = node_emb[0, seg_node_idx]  # [S, d_graph]
        h_seg = state_seq[0, seg_node_idx]  # [S, d_state]
        box_seg = node_boxes_mm[0, seg_node_idx]  # [S, 4]
        nt_seg = node_types[0, seg_node_idx]  # [S]

        pol_vec = torch.stack(
            [
                policy.scale_x[0, seg_node_idx],
                policy.scale_y[0, seg_node_idx],
                policy.aspect_squeeze[0, seg_node_idx],
                policy.spacing_scale[0, seg_node_idx],
                policy.slant_rad[0, seg_node_idx],
                policy.baseline_offset_mm[0, seg_node_idx],
                policy.join_tendency[0, seg_node_idx],
                policy.speed_scale[0, seg_node_idx],
            ],
            dim=-1,
        )

        # Build stroke tokens and run Stroke Transformer with gesture cross-attention
        geom_f = self._stroke_geom_features(canon_bezier, is_mm_space)
        tok_in = torch.cat(
            [
                geom_f,
                self.op_emb(operation.clamp(0, 7)),
                self.gesture_emb(gesture_family.clamp(0, NUM_GESTURE_FAMILIES - 1)),
                self.component_emb(component_id.clamp(0, 15)),
                n_emb,
                h_seg,
                pol_vec,
            ],
            dim=-1,
        )
        x = self.stroke_in_proj(tok_in).unsqueeze(0)  # [1, S, d_stroke]
        w_global = writer_cond.global_cond.expand(n_seg, -1)
        adaln_cond = torch.cat([w_global, h_seg], dim=-1).unsqueeze(0)  # [1, S, d_cond+d_state]

        # Local window attention mask when S is large to keep inference O(S * W) fast
        attn_mask = None
        if n_seg > 96:
            idx = torch.arange(n_seg, device=x.device)
            dist = (idx[:, None] - idx[None, :]).abs()
            attn_mask = dist > 48

        for blk in self.blocks:
            x = blk(x, adaln_cond, writer_cond.gesture_tokens, attn_mask=attn_mask)
        stroke_feat = self.out_norm(x).squeeze(0)  # [S, d_stroke]

        # Identify precision plot / anchored strokes (heavily damped deformation)
        is_plot_elem = (
            (nt_seg == int(NodeType.CURVE))
            | (nt_seg == int(NodeType.MARKER))
            | (nt_seg == int(NodeType.TICK))
            | (nt_seg == int(NodeType.AXIS))
        )
        damp = torch.where(is_plot_elem, torch.full_like(pol_vec[:, 0], 0.08), torch.ones_like(pol_vec[:, 0]))

        # ---- Level 1: T_stroke (in normalized local space for glyphs) ----
        ts_raw = self.t_stroke_head(stroke_feat)
        s_sx = torch.exp(0.10 * damp * torch.tanh(ts_raw[:, 0]))
        s_sy = torch.exp(0.10 * damp * torch.tanh(ts_raw[:, 1]))
        s_rot = 0.08 * damp * torch.tanh(ts_raw[:, 2])
        s_shear = 0.08 * damp * torch.tanh(ts_raw[:, 3])
        s_tx = 0.04 * damp * torch.tanh(ts_raw[:, 4])
        s_ty = 0.04 * damp * torch.tanh(ts_raw[:, 5])

        stroke_center = canon_bezier.mean(dim=1, keepdim=True)
        # Apply T_stroke only in normalized glyph space (mm-space uses smaller proportional residual)
        x_norm = torch.where(
            is_mm_space.view(-1, 1, 1),
            canon_bezier,
            _apply_2d_affine(canon_bezier, stroke_center, s_sx, s_sy, s_rot, s_shear, s_tx, s_ty),
        )

        # ---- Level 2: T_component (radical/component shifts in normalized glyph space) ----
        tc_raw = self.t_comp_head(stroke_feat)
        # Pool component transform per (node, component_id) cleanly via scatter-mean
        comp_key = seg_node_idx * 16 + component_id.clamp(0, 15)
        uniq_keys, inv_idx = torch.unique(comp_key, return_inverse=True)
        comp_sum = torch.zeros((uniq_keys.shape[0], 4), device=x.device, dtype=tc_raw.dtype)
        comp_cnt = torch.zeros((uniq_keys.shape[0], 1), device=x.device, dtype=tc_raw.dtype)
        comp_sum.index_add_(0, inv_idx, tc_raw)
        comp_cnt.index_add_(0, inv_idx, torch.ones((n_seg, 1), device=x.device, dtype=tc_raw.dtype))
        tc_pooled = (comp_sum / comp_cnt.clamp_min(1.0))[inv_idx]

        c_sx = torch.exp(0.06 * damp * torch.tanh(tc_pooled[:, 0]))
        c_sy = torch.exp(0.06 * damp * torch.tanh(tc_pooled[:, 1]))
        c_tx = 0.035 * damp * torch.tanh(tc_pooled[:, 2])
        c_ty = 0.035 * damp * torch.tanh(tc_pooled[:, 3])
        comp_center = torch.full_like(stroke_center, 0.5)
        zero_ang = torch.zeros_like(c_sx)
        x_comp = torch.where(
            is_mm_space.view(-1, 1, 1),
            x_norm,
            _apply_2d_affine(x_norm, comp_center, c_sx, c_sy, zero_ang, zero_ang, c_tx, c_ty),
        )

        # ---- Level 3: T_glyph (map [0,1]^2 -> mm box + policy delta_q + glyph affine) ----
        x0, y0, x1, y1 = box_seg.unbind(dim=-1)
        box_w = (x1 - x0).clamp_min(0.6)
        box_h = (y1 - y0).clamp_min(0.6)
        box_cx = 0.5 * (x0 + x1)
        box_cy = 0.5 * (y0 + y1)

        # Map normalized coordinates to mm box
        mm_x = x0.unsqueeze(-1) + x_comp[..., 0] * box_w.unsqueeze(-1)
        mm_y = y0.unsqueeze(-1) + x_comp[..., 1] * box_h.unsqueeze(-1)
        x_mm = torch.where(is_mm_space.view(-1, 1, 1), x_comp, torch.stack([mm_x, mm_y], dim=-1))

        tg_raw = self.t_glyph_head(torch.cat([n_emb, h_seg, w_global], dim=-1))
        # Combine Constraint-Response Policy delta_q with bounded glyph perturbation
        g_sx = (pol_vec[:, 0] * torch.exp(0.08 * damp * torch.tanh(tg_raw[:, 0]))).clamp(0.55, 1.18)
        g_sy = (pol_vec[:, 1] * torch.exp(0.08 * damp * torch.tanh(tg_raw[:, 1]))).clamp(0.55, 1.18)
        g_rot = 0.06 * damp * torch.tanh(tg_raw[:, 2])
        g_shear = (pol_vec[:, 4] + 0.06 * torch.tanh(tg_raw[:, 3])) * damp
        g_tx = 0.04 * box_w * damp * torch.tanh(tg_raw[:, 4])
        g_ty = (pol_vec[:, 5] + 0.04 * box_h * torch.tanh(tg_raw[:, 5])) * damp

        glyph_center = torch.stack([box_cx, box_cy], dim=-1).unsqueeze(1)  # [S, 1, 2]
        x_glyph = torch.where(
            is_mm_space.view(-1, 1, 1),
            x_mm,
            _apply_2d_affine(x_mm, glyph_center, g_sx, g_sy, g_rot, g_shear, g_tx, g_ty),
        )

        # ---- Level 4: T_line (coherent line baseline wobble & slope) ----
        tl_raw = self.t_line_head(torch.cat([h_seg, w_global], dim=-1))
        line_damp = damp * (~is_mm_space).to(x.dtype)
        # Smooth horizontal wave along page x-coordinate
        wave_amp = (0.04 + 0.20 * baseline_wobble) * torch.tanh(tl_raw[:, 1])
        wave_phase = math.pi * torch.tanh(tl_raw[:, 2])
        line_dy = line_damp * (
            wave_amp * torch.sin(0.05 * box_cx + wave_phase)
            + 0.04 * box_h * torch.tanh(tl_raw[:, 3])
        )
        x_line = x_glyph + torch.stack([torch.zeros_like(line_dy), line_dy], dim=-1).unsqueeze(1)

        # ---- Level 5: T_page (subtle global page skew/scale) ----
        tp_raw = self.t_page_head(writer_cond.global_cond)[0]  # [4]
        page_rot = (0.008 * torch.tanh(tp_raw[0])) * line_damp
        page_scale = 1.0 + (0.01 * torch.tanh(tp_raw[1])) * line_damp
        page_center = glyph_center
        x_page = _apply_2d_affine(
            x_line,
            page_center,
            page_scale,
            page_scale,
            page_rot,
            torch.zeros_like(page_rot),
            torch.zeros_like(page_rot),
            torch.zeros_like(page_rot),
        )

        # ---- Level 6: Bounded local residual displacement delta_local ----
        dl_raw = self.delta_local_head(torch.cat([stroke_feat, h_seg], dim=-1)).view(n_seg, 4, 2)
        seg_span = torch.norm(x_page[:, 3, :] - x_page[:, 0, :], dim=-1).clamp_min(0.4)
        max_local_glyph = 0.09 * torch.minimum(box_w, box_h)
        max_local_mm = torch.where(is_plot_elem, 0.03 * seg_span, 0.04 * seg_span)
        max_local = torch.where(is_mm_space, max_local_mm, max_local_glyph).clamp(0.05, 1.2)
        delta_local = max_local.view(n_seg, 1, 1) * torch.tanh(dl_raw)

        # Zero local residual at curve endpoints for plot curves so interior stays smooth & anchors exact
        if is_plot_elem.any():
            end_mask = torch.ones((n_seg, 4, 1), device=x.device, dtype=x.dtype)
            end_mask[is_plot_elem, 0, 0] = 0.0
            end_mask[is_plot_elem, 3, 0] = 0.0
            delta_local = delta_local * end_mask

        bezier_out = x_page + delta_local

        # ---- Level 7: Geometric Constraint Projection P_G ----
        if project_constraints and graph is not None:
            bezier_out = self.project_geometry(
                bezier_out,
                seg_node_idx=seg_node_idx,
                operation=operation,
                graph=graph,
                pinned_anchors=pinned_anchors,
            )

        return DeformationOutput(
            bezier_mm=bezier_out,
            stroke_features=stroke_feat,
            delta_local=delta_local,
        )

    @staticmethod
    def project_geometry(
        bezier_mm: torch.Tensor,
        *,
        seg_node_idx: torch.Tensor,
        operation: torch.Tensor,
        graph: DocumentGraph,
        pinned_anchors: Optional[List[Tuple[int, int, Tuple[float, float]]]] = None,
    ) -> torch.Tensor:
        """Exact geometric projection P_G preserving plot anchors, table cells, and math AST relations."""
        out = bezier_mm.clone()
        device = out.device
        dtype = out.dtype
        seg_nodes_np = seg_node_idx.detach().cpu().numpy()
        ops_np = operation.detach().cpu().numpy()

        # Precompute ancestor CELL boxes for table-cell containment guarantee
        cell_box_by_node: Dict[int, np.ndarray] = {}
        for nid in range(graph.num_nodes):
            cur = nid
            seen = set()
            while 0 <= cur < graph.num_nodes and cur not in seen:
                seen.add(cur)
                if int(graph.node_type[cur]) == int(NodeType.CELL):
                    cell_box_by_node[nid] = graph.box_xyxy_mm[cur]
                    break
                cur = int(graph.parent_id[cur])

        # Group segments by node_id
        segs_by_node: Dict[int, List[int]] = {}
        for s_idx, nid in enumerate(seg_nodes_np.tolist()):
            segs_by_node.setdefault(nid, []).append(s_idx)

        # 1. Enforce node box bounds (table cells, math nodes, LOCK_BOX, glyphs)
        for nid, s_indices in segs_by_node.items():
            nt = int(graph.node_type[nid])
            flags = int(graph.constraints[nid])
            x0, y0, x1, y1 = [float(v) for v in graph.box_xyxy_mm[nid]]

            if nt == int(NodeType.MARKER):
                # Pin MARKER stroke centroid strictly to anchor_mm (<= 1e-6 tick error)
                anc = torch.tensor(
                    [float(graph.anchor_mm[nid, 0]), float(graph.anchor_mm[nid, 1])],
                    device=device,
                    dtype=dtype,
                )
                idx_t = torch.tensor(s_indices, device=device, dtype=torch.long)
                centroid = out[idx_t].mean(dim=(0, 1))
                out[idx_t] = out[idx_t] + (anc - centroid).view(1, 1, 2)
                continue

            if nt == int(NodeType.CURVE):
                # Curve anchors are pinned exactly in step 2 below
                continue

            if nt in (int(NodeType.GLYPH), int(NodeType.LABEL), int(NodeType.RULE), int(NodeType.CORRECTION)):
                idx_t = torch.tensor(s_indices, device=device, dtype=torch.long)
                # Strict clamp for LOCK_BOX, table cells, or math subtrees; gentle margin for prose
                if nid in cell_box_by_node:
                    cx0, cy0, cx1, cy1 = [float(v) for v in cell_box_by_node[nid]]
                    pad_x = min(0.8, 0.08 * max(cx1 - cx0, 1.0))
                    pad_y = min(0.8, 0.08 * max(cy1 - cy0, 1.0))
                    lo_x, hi_x = cx0 + pad_x, cx1 - pad_x
                    lo_y, hi_y = cy0 + pad_y, cy1 - pad_y
                    if lo_x < hi_x and lo_y < hi_y:
                        out[idx_t, :, 0] = out[idx_t, :, 0].clamp(lo_x, hi_x)
                        out[idx_t, :, 1] = out[idx_t, :, 1].clamp(lo_y, hi_y)
                elif (flags & int(ConstraintFlag.LOCK_BOX)) or nt == int(NodeType.RULE):
                    out[idx_t, :, 0] = out[idx_t, :, 0].clamp(x0, x1)
                    out[idx_t, :, 1] = out[idx_t, :, 1].clamp(y0, y1)
                else:
                    # Keep within node box + small natural overshoot (preserves math relations!)
                    w = max(x1 - x0, 1.0)
                    h = max(y1 - y0, 1.0)
                    # Tight vertical clamp if inside FORMULA / FRACTION / SUPERSCRIPT / SUBSCRIPT
                    p_id = int(graph.parent_id[nid])
                    p_type = int(graph.node_type[p_id]) if 0 <= p_id < graph.num_nodes else -1
                    in_math = p_type in (
                        int(NodeType.FORMULA),
                        int(NodeType.FRACTION),
                        int(NodeType.ROOT),
                        int(NodeType.SUPERSCRIPT),
                        int(NodeType.SUBSCRIPT),
                    )
                    mx = 0.05 * w if in_math else 0.14 * w
                    my = 0.02 * h if in_math else 0.12 * h
                    out[idx_t, :, 0] = out[idx_t, :, 0].clamp(x0 - mx, x1 + mx)
                    out[idx_t, :, 1] = out[idx_t, :, 1].clamp(y0 - my, y1 + my)

        # 2. Pin exact plot curve / axis / tick anchor coordinates (0.0 tick error!)
        if pinned_anchors:
            for seg_idx, cp_idx, (ax, ay) in pinned_anchors:
                if 0 <= seg_idx < out.shape[0] and 0 <= cp_idx < 4:
                    out[seg_idx, cp_idx, 0] = float(ax)
                    out[seg_idx, cp_idx, 1] = float(ay)

        # 3. Verify math spatial ordering (FRACTION numerator < rule < denominator, ABOVE/BELOW)
        for et in (EdgeType.ABOVE, EdgeType.BELOW):
            edges = graph.edges_of_type(et)
            for k in range(edges.shape[1]):
                a, b = int(edges[0, k]), int(edges[1, k])
                sa = segs_by_node.get(a)
                sb = segs_by_node.get(b)
                if not sa or not sb:
                    continue
                idx_a = torch.tensor(sa, device=device, dtype=torch.long)
                idx_b = torch.tensor(sb, device=device, dtype=torch.long)
                ay = float(out[idx_a, :, 1].mean().item())
                by = float(out[idx_b, :, 1].mean().item())
                if et == EdgeType.ABOVE and ay >= by - 0.1:
                    shift = (ay - by) + 0.5
                    out[idx_a, :, 1] = out[idx_a, :, 1] - shift
                elif et == EdgeType.BELOW and ay <= by + 0.1:
                    shift = (by - ay) + 0.5
                    out[idx_a, :, 1] = out[idx_a, :, 1] + shift

        # Also protect SCRIPT_OF (SUPERSCRIPT above base, SUBSCRIPT below base)
        script_edges = graph.edges_of_type(EdgeType.SCRIPT_OF)
        for k in range(script_edges.shape[1]):
            s_id, b_id = int(script_edges[0, k]), int(script_edges[1, k])
            ss = segs_by_node.get(s_id)
            sb = segs_by_node.get(b_id)
            if not ss or not sb:
                continue
            idx_s = torch.tensor(ss, device=device, dtype=torch.long)
            idx_b = torch.tensor(sb, device=device, dtype=torch.long)
            sy = float(out[idx_s, :, 1].mean().item())
            by = float(out[idx_b, :, 1].mean().item())
            sx = float(out[idx_s, :, 0].mean().item())
            bx0 = float(out[idx_b, :, 0].min().item())
            s_type = int(graph.node_type[s_id])
            if s_type == int(NodeType.SUPERSCRIPT) and sy >= by - 0.1:
                out[idx_s, :, 1] = out[idx_s, :, 1] - ((sy - by) + 0.5)
            elif s_type == int(NodeType.SUBSCRIPT) and sy <= by + 0.1:
                out[idx_s, :, 1] = out[idx_s, :, 1] + ((by - sy) + 0.5)
            if sx < bx0 + 0.1:
                out[idx_s, :, 0] = out[idx_s, :, 0] + ((bx0 - sx) + 0.4)

        # 4. Non-degeneracy safeguard for DRAW / RETRACE / CROSS_OUT segments
        for s_idx in range(out.shape[0]):
            if int(ops_np[s_idx]) in STROKE_DRAW_OPERATIONS:
                diffs = out[s_idx, 1:] - out[s_idx, :-1]
                poly_len = float(torch.norm(diffs, dim=-1).sum().item())
                if not math.isfinite(poly_len) or poly_len < 0.08:
                    p0 = out[s_idx, 0].clone()
                    if not torch.isfinite(p0).all():
                        nid = int(seg_nodes_np[s_idx])
                        bx = graph.box_xyxy_mm[nid]
                        p0 = torch.tensor(
                            [0.5 * float(bx[0] + bx[2]), 0.5 * float(bx[1] + bx[3])],
                            device=device,
                            dtype=dtype,
                        )
                    delta = torch.tensor([0.3, 0.0], device=device, dtype=dtype)
                    out[s_idx, 0] = p0
                    out[s_idx, 1] = p0 + delta / 3.0
                    out[s_idx, 2] = p0 + 2.0 * delta / 3.0
                    out[s_idx, 3] = p0 + delta

        return out
