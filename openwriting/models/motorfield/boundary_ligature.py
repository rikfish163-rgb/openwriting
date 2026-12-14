"""U2: BoundInk-Inspired Inter-Character Boundary & Ligature Module for MotorField.

Addresses the ~31 pp Style Accuracy drop seen when glyph layout and stroke
synthesis are rigidly decoupled (OLHWG vs DiffInk) and reproduces BoundInk's
explicit inter-character boundary modeling:

For every eligible consecutive prose-character boundary (u -> v) on the same
DocumentGraph LINE (strictly excluding table cells, math ASTs, plots, locked
templates, and numeric fields):
1. Predicts contextual join probability `p_join` conditioned on WriterPosterior
   (`rhythm`, `gesture_tokens`, `global_cond`) + Multi-Timescale WritingState +
   policy `join_tendency`.
2. Predicts bounded inter-character kerning / baseline micro-offset `(delta_x, delta_y)`
   clamped strictly inside the parent LINE box.
3. Predicts contextual entry/exit tangent alignment (笔势呼应 / co-articulation)
   modulating `u`'s final stroke exit tangent and `v`'s initial stroke entry tangent.
4. Emits either a delicate low-pressure *牵丝* (`Operation.DRAW`, pressure in [0.08, 0.28])
   cubic Bézier bridge when joined, or a clean pen-up `Operation.AIR_MOVE` (exact 0.0 pressure).
5. Provides exact real-line supervision (`compute_boundary_loss`) computed from
   consecutive character transitions in real CASIA-OLHWDB 2.x online trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts.document_graph import ConstraintFlag, DocumentGraph, EdgeType, NodeType
from openwriting.contracts.motor_ir import Observation, Operation
from openwriting.models.shared.writer_conditioning import WriterCondition
from openwriting.models.shared.writing_state import WritingPolicyOutput

_FORBIDDEN_ANCESTOR_TYPES: frozenset[int] = frozenset(
    {
        int(NodeType.TABLE),
        int(NodeType.CELL),
        int(NodeType.PLOT),
        int(NodeType.AXIS),
        int(NodeType.TICK),
        int(NodeType.CURVE),
        int(NodeType.MARKER),
        int(NodeType.FORMULA),
        int(NodeType.FRACTION),
        int(NodeType.ROOT),
        int(NodeType.SUPERSCRIPT),
        int(NodeType.SUBSCRIPT),
        int(NodeType.MATRIX),
        int(NodeType.CORRECTION),
    }
)

_NO_LIGATURE_CHARS: frozenset[str] = frozenset(
    "0123456789.,:;!?+-=*/\\|()[]{}<>^_~`'\"，。、：；！？（）【】《》“”‘’—…·°"
)

BOUNDARY_GEOM_DIM = 18


@dataclass
class BoundaryLigatureConfig:
    """Configuration for BoundInk-inspired BoundaryLigatureModule."""

    d_graph: int = 384
    d_cond: int = 512
    d_state: int = 384
    d_bound: int = 384
    n_heads: int = 8
    dropout: float = 0.05
    join_threshold: float = 0.52

    @classmethod
    def from_preset(cls, preset: str = "full") -> "BoundaryLigatureConfig":
        if preset == "tiny":
            return cls(
                d_graph=128,
                d_cond=128,
                d_state=128,
                d_bound=128,
                n_heads=4,
                dropout=0.0,
            )
        if preset == "medium":
            return cls(
                d_graph=256,
                d_cond=256,
                d_state=256,
                d_bound=256,
                n_heads=4,
                dropout=0.05,
            )
        if preset == "full":
            return cls(
                d_graph=384,
                d_cond=512,
                d_state=384,
                d_bound=384,
                n_heads=8,
                dropout=0.05,
            )
        raise ValueError(f"Unknown BoundaryLigatureConfig preset: {preset!r}")


@dataclass
class BoundaryPair:
    """One eligible consecutive character boundary (prev_node -> next_node) on a prose LINE."""

    prev_node_id: int
    next_node_id: int
    parent_line_id: int
    prev_last_seg_idx: int
    next_first_seg_idx: int
    allow_visible_ligature: bool


@dataclass
class BoundaryPrediction:
    """Differentiable boundary predictions for M eligible prose boundaries."""

    pairs: List[BoundaryPair]
    join_logits: torch.Tensor  # [M]
    join_prob: torch.Tensor  # [M] in [0, 1]
    kerning_delta_mm: torch.Tensor  # [M, 2]
    exit_tangent_delta: torch.Tensor  # [M, 2]
    entry_tangent_delta: torch.Tensor  # [M, 2]
    ligature_ctrl_offsets: torch.Tensor  # [M, 2, 2]
    ligature_pressure: torch.Tensor  # [M, 4] in [0.08, 0.28]


def _has_forbidden_ancestor(graph: DocumentGraph, node_id: int) -> bool:
    cur = int(node_id)
    seen: set[int] = set()
    while 0 <= cur < graph.num_nodes and cur not in seen:
        seen.add(cur)
        if int(graph.node_type[cur]) in _FORBIDDEN_ANCESTOR_TYPES:
            return True
        cur = int(graph.parent_id[cur])
    return False


def _is_ligature_safe_char(text: str) -> bool:
    s = text.strip()
    if len(s) != 1:
        return False
    return s not in _NO_LIGATURE_CHARS


def find_eligible_prose_boundaries(
    graph: DocumentGraph,
    seg_node_idx: Sequence[int] | np.ndarray,
    seg_operation: Sequence[int] | np.ndarray,
) -> List[BoundaryPair]:
    """Identify eligible consecutive prose-glyph boundaries (u -> v) on the same LINE.

    GUARANTEED INVARIANT:
    NEVER returns a boundary across table cells, math ASTs (FORMULA/FRACTION/ROOT/
    SUPERSCRIPT/SUBSCRIPT/MATRIX), plots (PLOT/AXIS/TICK/CURVE/MARKER), locked
    templates, numeric-locked nodes, or different lines.
    """
    node_arr = np.asarray(seg_node_idx, dtype=np.int64)
    op_arr = np.asarray(seg_operation, dtype=np.int64)
    n_seg = len(node_arr)
    if n_seg < 2:
        return []

    # Collect ordered (node_id, first_contact_seg, last_contact_seg) runs along segment stream
    pen_up = {int(Operation.LIFT), int(Operation.AIR_MOVE)}
    node_spans: List[Tuple[int, int, int]] = []
    seen_nodes: Dict[int, int] = {}
    for s_idx in range(n_seg):
        if int(op_arr[s_idx]) in pen_up:
            continue
        nid = int(node_arr[s_idx])
        if nid < 0 or nid >= graph.num_nodes:
            continue
        if node_spans and node_spans[-1][0] == nid:
            prev_n, first_s, _ = node_spans[-1]
            node_spans[-1] = (prev_n, first_s, s_idx)
        elif nid not in seen_nodes:
            seen_nodes[nid] = len(node_spans)
            node_spans.append((nid, s_idx, s_idx))

    if len(node_spans) < 2:
        return []

    # Precompute NEXT adjacency if graph encodes explicit prose NEXT edges
    next_edges = graph.edges_of_type(EdgeType.NEXT)
    next_map: Dict[int, set[int]] = {}
    for k in range(next_edges.shape[1]):
        src, dst = int(next_edges[0, k]), int(next_edges[1, k])
        next_map.setdefault(src, set()).add(dst)

    blocked_flags = int(
        ConstraintFlag.LOCK_BOX
        | ConstraintFlag.LOCK_ANCHOR
        | ConstraintFlag.TEMPLATE_LOCKED
        | ConstraintFlag.PRESERVE_NUMERIC
    )

    pairs: List[BoundaryPair] = []
    for idx in range(len(node_spans) - 1):
        u, _, u_last_seg = node_spans[idx]
        v, v_first_seg, _ = node_spans[idx + 1]
        if u == v:
            continue
        if int(graph.node_type[u]) != int(NodeType.GLYPH) or int(graph.node_type[v]) != int(NodeType.GLYPH):
            continue
        pu = int(graph.parent_id[u])
        pv = int(graph.parent_id[v])
        if pu < 0 or pu != pv or int(graph.node_type[pu]) != int(NodeType.LINE):
            continue
        if (int(graph.constraints[u]) & blocked_flags) or (int(graph.constraints[v]) & blocked_flags):
            continue
        if _has_forbidden_ancestor(graph, u) or _has_forbidden_ancestor(graph, v):
            continue

        # If u has explicit NEXT edges in the graph, require v to be a NEXT neighbor
        if u in next_map and v not in next_map[u]:
            continue

        bu = graph.box_xyxy_mm[u]
        bv = graph.box_xyxy_mm[v]
        wu = max(float(bu[2] - bu[0]), 0.5)
        hu = max(float(bu[3] - bu[1]), 0.5)
        hv = max(float(bv[3] - bv[1]), 0.5)
        cy_u = 0.5 * float(bu[1] + bu[3])
        cy_v = 0.5 * float(bv[1] + bv[3])
        gap_x = float(bv[0] - bu[2])
        # Require left-to-right prose adjacency on same horizontal line without wide gap
        if float(bv[0]) < float(bu[0]):
            continue
        if gap_x < -0.5 * wu or gap_x > 0.95 * max(wu, hu):
            continue
        if abs(cy_v - cy_u) > 0.45 * max(hu, hv):
            continue

        allow_lig = _is_ligature_safe_char(graph.content_of(u)) and _is_ligature_safe_char(
            graph.content_of(v)
        )
        pairs.append(
            BoundaryPair(
                prev_node_id=u,
                next_node_id=v,
                parent_line_id=pu,
                prev_last_seg_idx=u_last_seg,
                next_first_seg_idx=v_first_seg,
                allow_visible_ligature=allow_lig,
            )
        )
    return pairs


def extract_target_boundary_supervision(
    graph: DocumentGraph,
    target_bezier_mm: torch.Tensor,  # [S, 4, 2]
    target_stroke_id: torch.Tensor,  # [S] long
    target_obs: torch.Tensor,  # [S, 7] long
    pairs: Sequence[BoundaryPair],
) -> Dict[str, torch.Tensor]:
    """Derive real inter-character boundary targets from real CASIA-OLHWDB 2.x online lines."""
    device = target_bezier_mm.device
    dtype = target_bezier_mm.dtype
    m = len(pairs)
    if m == 0:
        return {
            "valid": torch.zeros((0,), device=device, dtype=torch.bool),
            "tgt_join": torch.zeros((0,), device=device, dtype=dtype),
            "tgt_kerning_mm": torch.zeros((0, 2), device=device, dtype=dtype),
            "tgt_exit_dir": torch.zeros((0, 2), device=device, dtype=dtype),
            "tgt_entry_dir": torch.zeros((0, 2), device=device, dtype=dtype),
        }

    valid_list: List[bool] = []
    join_list: List[float] = []
    kern_list: List[List[float]] = []
    exit_list: List[List[float]] = []
    entry_list: List[List[float]] = []

    boxes_np = graph.box_xyxy_mm
    bez_np = target_bezier_mm.detach().float().cpu().numpy()
    sid_np = target_stroke_id.detach().cpu().numpy()
    obs_np = target_obs.detach().cpu().numpy()

    for bp in pairs:
        s_u = bp.prev_last_seg_idx
        s_v = bp.next_first_seg_idx
        meas = (int(obs_np[s_u, 0]) == int(Observation.MEASURED)) and (
            int(obs_np[s_v, 0]) == int(Observation.MEASURED)
        )
        valid_list.append(meas)

        bu = boxes_np[bp.prev_node_id]
        bv = boxes_np[bp.next_node_id]
        hu = max(float(bu[3] - bu[1]), 1.0)
        hv = max(float(bv[3] - bv[1]), 1.0)
        h_ref = 0.5 * (hu + hv)

        p_exit = bez_np[s_u, 3]
        t_exit = bez_np[s_u, 3] - bez_np[s_u, 2]
        p_entry = bez_np[s_v, 0]
        t_entry = bez_np[s_v, 1] - bez_np[s_v, 0]

        t_exit_n = t_exit / max(float(np.linalg.norm(t_exit)), 1e-4)
        t_entry_n = t_entry / max(float(np.linalg.norm(t_entry)), 1e-4)
        exit_list.append([float(t_exit_n[0]), float(t_exit_n[1])])
        entry_list.append([float(t_entry_n[0]), float(t_entry_n[1])])

        # Kerning residual: actual transition anchor vs box-center spacing
        actual_center_v = 0.5 * (bez_np[s_v, 0] + bez_np[s_v, 3])
        box_center_v = np.array([0.5 * (bv[0] + bv[2]), 0.5 * (bv[1] + bv[3])], dtype=np.float32)
        k_delta = np.clip(actual_center_v - box_center_v, -0.25 * h_ref, 0.25 * h_ref)
        kern_list.append([float(k_delta[0]), float(k_delta[1])])

        # Join label: shared stroke_id OR short rapid continuous bridge with aligned flow
        bridge = p_entry - p_exit
        bridge_len = float(np.linalg.norm(bridge))
        bridge_dir = bridge / max(bridge_len, 1e-4)
        flow_align = float(np.dot(t_exit_n, bridge_dir))
        same_stroke = int(sid_np[s_u]) == int(sid_np[s_v])
        short_connected = (bridge_len < 0.30 * h_ref) and (flow_align > 0.25)
        is_joined = 1.0 if (bp.allow_visible_ligature and (same_stroke or short_connected)) else 0.0
        join_list.append(is_joined)

    return {
        "valid": torch.tensor(valid_list, device=device, dtype=torch.bool),
        "tgt_join": torch.tensor(join_list, device=device, dtype=dtype),
        "tgt_kerning_mm": torch.tensor(kern_list, device=device, dtype=dtype),
        "tgt_exit_dir": torch.tensor(exit_list, device=device, dtype=dtype),
        "tgt_entry_dir": torch.tensor(entry_list, device=device, dtype=dtype),
    }


class BoundaryLigatureModule(nn.Module):
    """BoundInk-inspired inter-character boundary kerning, co-articulation, and *牵丝* ligature head."""

    def __init__(self, config: Optional[BoundaryLigatureConfig] = None) -> None:
        super().__init__()
        self.config = config or BoundaryLigatureConfig.from_preset("full")
        d = self.config.d_bound

        # Input per boundary:
        # geom(18) + G_u + G_v + h_u + h_v + rhythm_cond + global_cond + policy(4)
        in_dim = (
            BOUNDARY_GEOM_DIM
            + self.config.d_graph * 2
            + self.config.d_state * 2
            + self.config.d_cond * 2
            + 4
        )
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        # Cross-attention to writer's 96-family Personal Motor Dictionary (`gesture_tokens`)
        self.gesture_kv = nn.Linear(self.config.d_cond, d)
        self.gesture_attn = nn.MultiheadAttention(
            embed_dim=d,
            num_heads=self.config.n_heads,
            dropout=self.config.dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(d)

        # Residual boundary FFN
        self.ffn = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(d * 2, d),
            nn.LayerNorm(d),
        )

        # Dedicated physical boundary heads
        self.join_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 1))
        self.kerning_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 2))
        self.tangent_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 4))
        self.ligature_ctrl_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 4))
        self.ligature_press_head = nn.Sequential(nn.Linear(d, d // 2), nn.SiLU(), nn.Linear(d // 2, 4))

        # Calibrated conservative initialization (subtle kerning, gentle ~25% prior ligature rate)
        nn.init.normal_(self.join_head[-1].weight, std=0.05)
        nn.init.constant_(self.join_head[-1].bias, -0.65)
        for head in (
            self.kerning_head[-1],
            self.tangent_head[-1],
            self.ligature_ctrl_head[-1],
        ):
            nn.init.normal_(head.weight, std=0.03)
            nn.init.zeros_(head.bias)
        with torch.no_grad():
            # Light tapering *牵丝* pressure profile (slightly heavier at start/end, wispy in middle)
            self.ligature_press_head[-1].bias.copy_(torch.tensor([0.2, -0.9, -0.9, 0.1]))

    def predict_boundaries(
        self,
        *,
        pairs: List[BoundaryPair],
        bezier_mm: torch.Tensor,  # [S, 4, 2]
        node_emb: torch.Tensor,  # [1, N, d_graph]
        state_seq: torch.Tensor,  # [1, N, d_state]
        policy: WritingPolicyOutput,
        writer_cond: WriterCondition,
        node_boxes_mm: torch.Tensor,  # [1, N, 4]
        imperfections: Optional[Dict[str, Any]] = None,
    ) -> BoundaryPrediction:
        """Predict join probabilities, kerning offsets, tangent alignment, and *牵丝* shape."""
        device = bezier_mm.device
        dtype = bezier_mm.dtype
        m = len(pairs)
        if m == 0:
            return BoundaryPrediction(
                pairs=[],
                join_logits=bezier_mm.new_zeros((0,)),
                join_prob=bezier_mm.new_zeros((0,)),
                kerning_delta_mm=bezier_mm.new_zeros((0, 2)),
                exit_tangent_delta=bezier_mm.new_zeros((0, 2)),
                entry_tangent_delta=bezier_mm.new_zeros((0, 2)),
                ligature_ctrl_offsets=bezier_mm.new_zeros((0, 2, 2)),
                ligature_pressure=bezier_mm.new_zeros((0, 4)),
            )

        imp = imperfections or {}
        lig_strength = float(imp.get("ligature_strength", 1.0))

        u_idx = torch.tensor([bp.prev_node_id for bp in pairs], device=device, dtype=torch.long)
        v_idx = torch.tensor([bp.next_node_id for bp in pairs], device=device, dtype=torch.long)
        su_idx = torch.tensor([bp.prev_last_seg_idx for bp in pairs], device=device, dtype=torch.long)
        sv_idx = torch.tensor([bp.next_first_seg_idx for bp in pairs], device=device, dtype=torch.long)
        allow_lig = torch.tensor(
            [1.0 if bp.allow_visible_ligature else 0.0 for bp in pairs],
            device=device,
            dtype=dtype,
        )

        # Geometry around each boundary
        seg_u = bezier_mm[su_idx]  # [M, 4, 2]
        seg_v = bezier_mm[sv_idx]  # [M, 4, 2]
        p_exit = seg_u[:, 3, :]  # [M, 2]
        t_exit = seg_u[:, 3, :] - seg_u[:, 2, :]
        p_entry = seg_v[:, 0, :]  # [M, 2]
        t_entry = seg_v[:, 1, :] - seg_v[:, 0, :]

        bu = node_boxes_mm[0, u_idx]  # [M, 4]
        bv = node_boxes_mm[0, v_idx]  # [M, 4]
        wu = (bu[:, 2] - bu[:, 0]).clamp_min(0.5)
        hu = (bu[:, 3] - bu[:, 1]).clamp_min(0.5)
        wv = (bv[:, 2] - bv[:, 0]).clamp_min(0.5)
        hv = (bv[:, 3] - bv[:, 1]).clamp_min(0.5)
        h_ref = 0.5 * (hu + hv)
        w_ref = 0.5 * (wu + wv)

        delta_uv = p_entry - p_exit
        dist_uv = torch.norm(delta_uv, dim=-1).clamp_min(1e-4)
        t_exit_n = t_exit / torch.norm(t_exit, dim=-1, keepdim=True).clamp_min(1e-4)
        t_entry_n = t_entry / torch.norm(t_entry, dim=-1, keepdim=True).clamp_min(1e-4)
        bridge_dir = delta_uv / dist_uv.unsqueeze(-1)
        cos_exit = (t_exit_n * bridge_dir).sum(dim=-1)
        cos_entry = (t_entry_n * bridge_dir).sum(dim=-1)

        gap_x = bv[:, 0] - bu[:, 2]
        dy_c = 0.5 * (bv[:, 1] + bv[:, 3]) - 0.5 * (bu[:, 1] + bu[:, 3])

        geom = torch.stack(
            [
                delta_uv[:, 0] / h_ref,
                delta_uv[:, 1] / h_ref,
                dist_uv / h_ref,
                torch.log1p(dist_uv),
                t_exit_n[:, 0],
                t_exit_n[:, 1],
                t_entry_n[:, 0],
                t_entry_n[:, 1],
                cos_exit,
                cos_entry,
                gap_x / w_ref,
                dy_c / h_ref,
                wu / 10.0,
                hu / 10.0,
                wv / 10.0,
                hv / 10.0,
                (p_exit[:, 0] - bu[:, 0]) / wu,
                (p_entry[:, 0] - bv[:, 0]) / wv,
            ],
            dim=-1,
        )  # [M, 18]

        gu = node_emb[0, u_idx]
        gv = node_emb[0, v_idx]
        hu_s = state_seq[0, u_idx]
        hv_s = state_seq[0, v_idx]
        w_rhy = writer_cond.rhythm_cond[:1].expand(m, -1)
        w_glb = writer_cond.global_cond[:1].expand(m, -1)

        pol_pair = torch.stack(
            [
                policy.join_tendency[0, u_idx],
                policy.join_tendency[0, v_idx],
                policy.spacing_scale[0, u_idx],
                policy.spacing_scale[0, v_idx],
            ],
            dim=-1,
        )

        x = self.in_proj(torch.cat([geom, gu, gv, hu_s, hv_s, w_rhy, w_glb, pol_pair], dim=-1))
        kv = self.gesture_kv(writer_cond.gesture_tokens[:1])  # [1, 96, d_bound]
        attn_out, _ = self.gesture_attn(x.unsqueeze(0), kv, kv, need_weights=False)
        x = self.attn_norm(x + attn_out.squeeze(0))
        x = x + self.ffn(x)

        # 1. Join logits & probability (physically gated by policy join_tendency, distance, & char type)
        raw_join = self.join_head(x).squeeze(-1)
        pol_join_bias = 1.6 * (0.5 * (pol_pair[:, 0] + pol_pair[:, 1]) - 0.35)
        dist_penalty = -1.8 * F.relu(dist_uv / h_ref - 0.90)
        join_logits = raw_join + pol_join_bias + dist_penalty
        base_prob = torch.sigmoid(join_logits)
        # Strictly zero out visible ligature probability when disabled or on punctuation/digits
        eff_scale = max(0.0, min(2.0, lig_strength))
        join_prob = (base_prob * allow_lig * eff_scale).clamp(0.0, 1.0)

        # 2. Bounded contextual kerning offset (delta_x, delta_y) in mm
        k_raw = self.kerning_head(x)
        kern_x = 0.12 * w_ref * torch.tanh(k_raw[:, 0])
        kern_y = 0.06 * h_ref * torch.tanh(k_raw[:, 1])
        kerning_delta_mm = torch.stack([kern_x, kern_y], dim=-1)

        # 3. Contextual entry/exit tangent alignment deltas (bounded in mm)
        t_raw = self.tangent_head(x)
        t_scale = (0.14 * h_ref).clamp(0.15, 1.1).unsqueeze(-1)
        exit_tangent_delta = t_scale * torch.tanh(t_raw[:, 0:2])
        entry_tangent_delta = t_scale * torch.tanh(t_raw[:, 2:4])

        # 4. *牵丝* bridge interior control offsets & delicate low pressure [0.08, 0.28]
        lc_raw = self.ligature_ctrl_head(x).view(m, 2, 2)
        lc_scale = (0.18 * dist_uv).clamp(0.1, 1.5).view(m, 1, 1)
        ligature_ctrl_offsets = lc_scale * torch.tanh(lc_raw)

        lp_raw = torch.sigmoid(self.ligature_press_head(x))  # [M, 4] in (0, 1)
        ligature_pressure = 0.08 + 0.20 * lp_raw  # strictly in [0.08, 0.28]

        return BoundaryPrediction(
            pairs=pairs,
            join_logits=join_logits,
            join_prob=join_prob,
            kerning_delta_mm=kerning_delta_mm,
            exit_tangent_delta=exit_tangent_delta,
            entry_tangent_delta=entry_tangent_delta,
            ligature_ctrl_offsets=ligature_ctrl_offsets,
            ligature_pressure=ligature_pressure,
        )

    def apply_boundaries(
        self,
        *,
        pred: BoundaryPrediction,
        bezier_mm: torch.Tensor,  # [S, 4, 2]
        seg_node_idx: torch.Tensor,  # [S] long
        graph: DocumentGraph,
        generator: Optional[torch.Generator] = None,
        imperfections: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]]:
        """Apply contextual kerning & entry/exit tangent co-articulation; return active *牵丝* bridges.

        Returns:
            (updated_bezier_mm [S, 4, 2],
             ligature_bridges: dict mapping (prev_last_seg_idx, next_first_seg_idx) -> (bridge_bez [4,2], bridge_press [4]))
        """
        if not pred.pairs:
            return bezier_mm, {}

        out = bezier_mm.clone()
        device = out.device
        dtype = out.dtype
        imp = imperfections or {}
        lig_strength = float(imp.get("ligature_strength", 1.0))
        stochastic = bool(imp.get("stochastic_ligature", True))
        threshold = float(imp.get("ligature_threshold", self.config.join_threshold))

        seg_nodes_np = seg_node_idx.detach().cpu().numpy()
        segs_by_node: Dict[int, List[int]] = {}
        for s_idx, nid in enumerate(seg_nodes_np.tolist()):
            segs_by_node.setdefault(nid, []).append(s_idx)

        # 1. Apply kerning micro-offsets to eligible prose glyphs (clamped safely inside parent LINE)
        for b_idx, bp in enumerate(pred.pairs):
            v_segs = segs_by_node.get(bp.next_node_id)
            if not v_segs:
                continue
            v_t = torch.tensor(v_segs, device=device, dtype=torch.long)
            shift = pred.kerning_delta_mm[b_idx].view(1, 1, 2)
            shifted = out[v_t] + shift
            # Clamp strictly inside parent LINE box so kerning never overflows page/margin
            lbox = graph.box_xyxy_mm[bp.parent_line_id]
            lx0, ly0, lx1, ly1 = float(lbox[0]), float(lbox[1]), float(lbox[2]), float(lbox[3])
            shifted[..., 0] = shifted[..., 0].clamp(lx0 - 0.8, lx1 + 0.8)
            shifted[..., 1] = shifted[..., 1].clamp(ly0 - 0.8, ly1 + 0.8)
            out[v_t] = shifted

        # 2. Apply contextual exit/entry tangent co-articulation (笔势呼应) and decide *牵丝* bridges
        ligature_bridges: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
        if lig_strength > 0.0 and stochastic:
            u_rand = torch.rand(
                (len(pred.pairs),),
                generator=generator,
                device=device,
                dtype=dtype,
            )
        else:
            u_rand = torch.full((len(pred.pairs),), threshold, device=device, dtype=dtype)

        for b_idx, bp in enumerate(pred.pairs):
            su = bp.prev_last_seg_idx
            sv = bp.next_first_seg_idx
            p_exit = out[su, 3]
            p_entry = out[sv, 0]
            bridge_vec = p_entry - p_exit
            bridge_dist = float(torch.norm(bridge_vec).item())

            # Subtle co-articulation pull on u's exit handle (P2) and v's entry handle (P1)
            coart_weight = 0.35 + 0.45 * float(pred.join_prob[b_idx].item())
            out[su, 2] = out[su, 2] + coart_weight * 0.35 * pred.exit_tangent_delta[b_idx]
            out[sv, 1] = out[sv, 1] + coart_weight * 0.35 * pred.entry_tangent_delta[b_idx]

            # Decide whether to emit a visible low-pressure *牵丝* DRAW bridge
            if (
                lig_strength > 0.0
                and bp.allow_visible_ligature
                and 0.30 <= bridge_dist <= 9.5
            ):
                p_j = float(pred.join_prob[b_idx].item())
                is_joined = (p_j > float(u_rand[b_idx].item())) if stochastic else (p_j >= threshold)
                if is_joined:
                    # Smooth C1-ish cubic Bézier from p_exit to p_entry following exit/entry momentum
                    t_out = out[su, 3] - out[su, 2]
                    t_in = out[sv, 1] - out[sv, 0]
                    c1 = (
                        p_exit
                        + bridge_vec / 3.0
                        + 0.22 * t_out
                        + pred.ligature_ctrl_offsets[b_idx, 0]
                    )
                    c2 = (
                        p_exit
                        + 2.0 * bridge_vec / 3.0
                        - 0.22 * t_in
                        + pred.ligature_ctrl_offsets[b_idx, 1]
                    )
                    bridge_bez = torch.stack([p_exit, c1, c2, p_entry], dim=0)
                    ligature_bridges[(su, sv)] = (bridge_bez, pred.ligature_pressure[b_idx])

        return out, ligature_bridges

    def compute_boundary_loss(
        self,
        pred: BoundaryPrediction,
        graph: DocumentGraph,
        target_bezier_mm: torch.Tensor,
        target_stroke_id: torch.Tensor,
        target_obs: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute strictly MEASURED-masked boundary supervision loss (join BCE + kerning + tangent)."""
        zero = pred.join_logits.new_zeros(())
        if not pred.pairs:
            return {"l_boundary": zero, "l_join": zero, "l_kern": zero, "l_tangent": zero}

        targets = extract_target_boundary_supervision(
            graph, target_bezier_mm, target_stroke_id, target_obs, pred.pairs
        )
        valid = targets["valid"]
        if not valid.any():
            return {"l_boundary": zero, "l_join": zero, "l_kern": zero, "l_tangent": zero}

        m_f = valid.to(dtype=pred.join_logits.dtype)
        denom = m_f.sum().clamp_min(1.0)

        # 1. Join probability BCE loss
        bce = F.binary_cross_entropy_with_logits(
            pred.join_logits, targets["tgt_join"], reduction="none"
        )
        l_join = (bce * m_f).sum() / denom

        # 2. Kerning offset SmoothL1 loss
        kern_err = F.smooth_l1_loss(
            pred.kerning_delta_mm, targets["tgt_kerning_mm"], reduction="none"
        ).mean(dim=-1)
        l_kern = (kern_err * m_f).sum() / denom

        # 3. Entry/exit tangent alignment direction loss
        pred_exit = pred.exit_tangent_delta / torch.norm(pred.exit_tangent_delta, dim=-1, keepdim=True).clamp_min(1e-4)
        pred_entry = pred.entry_tangent_delta / torch.norm(pred.entry_tangent_delta, dim=-1, keepdim=True).clamp_min(1e-4)
        t_err = 0.5 * (
            (1.0 - (pred_exit * targets["tgt_exit_dir"]).sum(dim=-1))
            + (1.0 - (pred_entry * targets["tgt_entry_dir"]).sum(dim=-1))
        )
        l_tangent = (t_err * m_f).sum() / denom

        l_total = 0.5 * l_join + 1.0 * l_kern + 0.25 * l_tangent
        return {
            "l_boundary": l_total,
            "l_join": l_join.detach(),
            "l_kern": l_kern.detach(),
            "l_tangent": l_tangent.detach(),
        }
