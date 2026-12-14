"""Route C — MotorField (~50M full budget) primary handwriting generator.

Combines:
- Shared Typed2DGraphEncoder (~8.5M)
- Shared Uncertainty-Aware WriterConditioning (~6.2M)
- Shared Breakthrough II WritingStateAndPolicy (~4.2M)
- Contextual Structural VariantSelector (~4.7M)
- HierarchicalDeformationField + Geometric Projection P_G (~18.4M)
- KinematicDynamicsHead (~8.0M)
Total at `full` preset: ~50.0M parameters!

Public API:
    model.generate(
        graph: DocumentGraph,
        writer: WriterPosterior,
        seed: int = 42,
        imperfections: dict | None = None,
    ) -> MotorIR
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts.document_graph import ConstraintFlag, DocumentGraph, EdgeType, NodeType
from openwriting.contracts.motor_ir import (
    NUM_CHANNELS,
    MotorIR,
    Observation,
    Operation,
    default_motor_metadata,
)
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.models.motorfield.boundary_ligature import (
    BoundaryLigatureConfig,
    BoundaryLigatureModule,
    find_eligible_prose_boundaries,
)
from openwriting.models.motorfield.deformation_field import (
    DeformationFieldConfig,
    HierarchicalDeformationField,
)
from openwriting.models.motorfield.dynamics_head import DynamicsHeadConfig, KinematicDynamicsHead
from openwriting.models.motorfield.variant_selector import VariantSelector, VariantSelectorConfig
from openwriting.models.shared.graph_encoder import (
    GraphEncoderConfig,
    GraphEncoding,
    Typed2DGraphEncoder,
)
from openwriting.models.shared.losses import LossWeights, MaskedMotorLoss, bezier_sample_points
from openwriting.models.shared.stroke_bank import (
    OP_AIR_MOVE,
    OP_CROSS_OUT,
    OP_DRAW,
    StrokeBank,
    StrokePrototype,
    classify_gesture_family,
)
from openwriting.models.shared.writer_conditioning import (
    WriterConditioning,
    WriterConditioningConfig,
)
from openwriting.models.shared.writing_state import WritingStateAndPolicy, WritingStateConfig


@dataclass
class MotorFieldConfig:
    """Top-level configuration for Route C MotorField."""

    preset: str = "full"
    num_variants: int = 4
    graph_encoder: GraphEncoderConfig = field(default_factory=lambda: GraphEncoderConfig.from_preset("full"))
    writer_conditioning: WriterConditioningConfig = field(
        default_factory=lambda: WriterConditioningConfig.from_preset("full")
    )
    writing_state: WritingStateConfig = field(default_factory=lambda: WritingStateConfig.from_preset("full"))
    variant_selector: VariantSelectorConfig = field(
        default_factory=lambda: VariantSelectorConfig.from_preset("full")
    )
    deformation_field: DeformationFieldConfig = field(
        default_factory=lambda: DeformationFieldConfig.from_preset("full")
    )
    boundary_ligature: BoundaryLigatureConfig = field(
        default_factory=lambda: BoundaryLigatureConfig.from_preset("full")
    )
    dynamics_head: DynamicsHeadConfig = field(default_factory=lambda: DynamicsHeadConfig.from_preset("full"))
    loss_weights: LossWeights = field(default_factory=LossWeights)

    @classmethod
    def from_preset(cls, preset: str = "full", num_variants: int = 4) -> "MotorFieldConfig":
        if preset not in ("tiny", "medium", "full"):
            raise ValueError(f"Unknown MotorFieldConfig preset: {preset!r}")
        vs_cfg = VariantSelectorConfig.from_preset(preset)
        vs_cfg.num_variants = num_variants
        return cls(
            preset=preset,
            num_variants=num_variants,
            graph_encoder=GraphEncoderConfig.from_preset(preset),
            writer_conditioning=WriterConditioningConfig.from_preset(preset),
            writing_state=WritingStateConfig.from_preset(preset),
            variant_selector=vs_cfg,
            deformation_field=DeformationFieldConfig.from_preset(preset),
            boundary_ligature=BoundaryLigatureConfig.from_preset(preset),
            dynamics_head=DynamicsHeadConfig.from_preset(preset),
        )


def _make_seeded_generator(seed: int, device: torch.device) -> torch.Generator:
    """Create a deterministic torch.Generator on `device` (CPU fallback if needed)."""
    if device.type == "cuda":
        gen = torch.Generator(device=device)
    else:
        gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    return gen


def _order_nodes_for_writing(graph: DocumentGraph, node_indices: List[int]) -> List[int]:
    """Order writable nodes strictly line-by-line (top-to-bottom, left-to-right).

    Grouping prose glyphs by their parent LINE prevents dense-line interleaving
    (e.g., 6.2mm line spacing on full university physics lab reports) and keeps
    every consecutive prose character pair strictly adjacent for BoundaryLigatureModule.
    """
    if len(node_indices) <= 1:
        return list(node_indices)

    def sort_key(nid: int) -> Tuple[float, int, int, float, int]:
        box = graph.box_xyxy_mm[nid]
        nt = int(graph.node_type[nid])
        is_corr = 1 if nt == int(NodeType.CORRECTION) else 0
        pid = int(graph.parent_id[nid])
        if 0 <= pid < graph.num_nodes and int(graph.node_type[pid]) == int(NodeType.LINE):
            pbox = graph.box_xyxy_mm[pid]
            group_y = round(0.5 * float(pbox[1] + pbox[3]), 2)
            group_id = pid
        else:
            group_y = round(0.5 * float(box[1] + box[3]) / 4.0) * 4.0
            group_id = pid if pid >= 0 else -1
        return (group_y, group_id, is_corr, float(box[0]), nid)

    return sorted(node_indices, key=sort_key)


class MotorFieldModel(nn.Module):
    """Route C — MotorField generative model mapping (DocumentGraph, WriterPosterior) -> MotorIR."""

    def __init__(
        self,
        config: Optional[MotorFieldConfig] = None,
        stroke_bank: Optional[StrokeBank] = None,
    ) -> None:
        super().__init__()
        self.config = config or MotorFieldConfig.from_preset("full")
        self.stroke_bank = stroke_bank or StrokeBank(num_variants=self.config.num_variants)

        self.graph_encoder = Typed2DGraphEncoder(self.config.graph_encoder)
        self.writer_conditioning = WriterConditioning(self.config.writer_conditioning)
        self.writing_state = WritingStateAndPolicy(self.config.writing_state)
        self.variant_selector = VariantSelector(self.config.variant_selector)
        self.deformation_field = HierarchicalDeformationField(self.config.deformation_field)
        self.boundary_ligature = BoundaryLigatureModule(self.config.boundary_ligature)
        self.dynamics_head = KinematicDynamicsHead(self.config.dynamics_head)
        self.criterion = MaskedMotorLoss(self.config.loss_weights)

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return exact parameter counts per component and total."""
        parts = {
            "graph_encoder": sum(p.numel() for p in self.graph_encoder.parameters()),
            "writer_conditioning": sum(p.numel() for p in self.writer_conditioning.parameters()),
            "writing_state": sum(p.numel() for p in self.writing_state.parameters()),
            "variant_selector": sum(p.numel() for p in self.variant_selector.parameters()),
            "deformation_field": sum(p.numel() for p in self.deformation_field.parameters()),
            "boundary_ligature": sum(p.numel() for p in self.boundary_ligature.parameters()),
            "dynamics_head": sum(p.numel() for p in self.dynamics_head.parameters()),
        }
        parts["total"] = sum(parts.values())
        return parts

    def _build_node_candidates(
        self,
        graph: DocumentGraph,
        node_idx: int,
        cross_out_style: str = "double_strike",
    ) -> List[StrokePrototype]:
        """Build structural variant candidates V_c for a single DocumentGraph node."""
        nt = int(graph.node_type[node_idx])
        box = graph.box_xyxy_mm[node_idx]
        anc = graph.anchor_mm[node_idx]
        payload = graph.payload[node_idx]
        content = graph.content_of(node_idx)

        if nt == int(NodeType.CURVE):
            curve_payload = dict(payload)
            if not any(curve_payload.get(k) for k in ("curve_mm", "points_mm", "sample_points_mm", "anchors_mm", "waypoints_mm")):
                anc_edges = graph.edges_of_type(EdgeType.ANCHORED_TO)
                edge_pts = [
                    graph.anchor_mm[int(anc_edges[1, k])].tolist()
                    for k in range(anc_edges.shape[1])
                    if int(anc_edges[0, k]) == node_idx
                ]
                if len(edge_pts) >= 2:
                    curve_payload["anchors_mm"] = edge_pts
            return [self.stroke_bank.make_curve_stroke(box, anc, curve_payload)]
        if nt == int(NodeType.MARKER):
            return [self.stroke_bank.make_marker_stroke(box, anc, payload)]
        if nt == int(NodeType.AXIS):
            return [self.stroke_bank.make_axis_stroke(box, payload)]
        if nt == int(NodeType.TICK):
            return [self.stroke_bank.make_tick_stroke(box, anc, payload)]
        if nt == int(NodeType.RULE):
            return [self.stroke_bank.make_rule_stroke(box, payload)]
        if nt == int(NodeType.FRACTION):
            return [self.stroke_bank.make_fraction_bar(box)]
        if nt == int(NodeType.ROOT):
            return [self.stroke_bank.make_root_radical(box)]
        if nt == int(NodeType.CORRECTION):
            style = str(payload.get("cross_out_style", cross_out_style))
            return [self.stroke_bank.make_cross_out_stroke(box, style=style)]

        # Default: GLYPH / LABEL / ANNOTATION / RADICAL -> K structural variants from StrokeBank
        return self.stroke_bank.get_variants(content)

    def _select_writable_nodes(self, graph: DocumentGraph) -> List[int]:
        """Return ordered writable node indices respecting Contract v1.0 invariants."""
        mandatory = set(graph.mandatory_node_indices().tolist())
        # Also include any non-template CORRECTION nodes so explicit corrections always render
        for cid in graph.nodes_of_type(NodeType.CORRECTION).tolist():
            if not graph.has_flag(cid, ConstraintFlag.TEMPLATE_LOCKED):
                mandatory.add(cid)
        return _order_nodes_for_writing(graph, list(mandatory))

    def _assemble_prototype_batch(
        self,
        writable_nodes: List[int],
        chosen_protos: List[StrokePrototype],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[Dict[str, torch.Tensor], List[Tuple[int, int, Tuple[float, float]]]]:
        """Pack selected prototypes across all writable nodes into unified segment tensors."""
        all_bez: List[np.ndarray] = []
        all_op: List[np.ndarray] = []
        all_sid: List[np.ndarray] = []
        all_cid: List[np.ndarray] = []
        all_gf: List[np.ndarray] = []
        all_nid: List[np.ndarray] = []
        all_mm: List[np.ndarray] = []
        pinned_anchors: List[Tuple[int, int, Tuple[float, float]]] = []

        seg_offset = 0
        stroke_offset = 0
        for nid, proto in zip(writable_nodes, chosen_protos):
            n_s = proto.bezier.shape[0]
            all_bez.append(proto.bezier)
            all_op.append(proto.operation)
            all_sid.append(proto.stroke_id + stroke_offset)
            all_cid.append(proto.component_id)
            all_gf.append(proto.gesture_family)
            all_nid.append(np.full((n_s,), nid, dtype=np.int64))
            all_mm.append(np.full((n_s,), proto.is_mm_space, dtype=np.bool_))

            for local_s, cp_idx, pt_xy in proto.anchor_indices:
                pinned_anchors.append((seg_offset + local_s, cp_idx, pt_xy))

            seg_offset += n_s
            stroke_offset += int(proto.stroke_id.max()) + 1 if n_s > 0 else 0

        if not all_bez:
            empty_f = torch.zeros((0, 4, 2), device=device, dtype=dtype)
            return {
                "canon_bezier": empty_f,
                "operation": torch.zeros((0,), device=device, dtype=torch.long),
                "stroke_id": torch.zeros((0,), device=device, dtype=torch.long),
                "component_id": torch.zeros((0,), device=device, dtype=torch.long),
                "gesture_family": torch.zeros((0,), device=device, dtype=torch.long),
                "seg_node_idx": torch.zeros((0,), device=device, dtype=torch.long),
                "is_mm_space": torch.zeros((0,), device=device, dtype=torch.bool),
            }, []

        return {
            "canon_bezier": torch.from_numpy(np.concatenate(all_bez, axis=0)).to(device=device, dtype=dtype),
            "operation": torch.from_numpy(np.concatenate(all_op, axis=0).astype(np.int64)).to(device=device),
            "stroke_id": torch.from_numpy(np.concatenate(all_sid, axis=0).astype(np.int64)).to(device=device),
            "component_id": torch.from_numpy(np.concatenate(all_cid, axis=0).astype(np.int64)).to(device=device),
            "gesture_family": torch.from_numpy(np.concatenate(all_gf, axis=0).astype(np.int64)).to(device=device),
            "seg_node_idx": torch.from_numpy(np.concatenate(all_nid, axis=0)).to(device=device),
            "is_mm_space": torch.from_numpy(np.concatenate(all_mm, axis=0)).to(device=device),
        }, pinned_anchors

    @staticmethod
    def _insert_air_moves(
        bezier_mm: torch.Tensor,
        operation: torch.Tensor,
        stroke_id: torch.Tensor,
        seg_node_idx: torch.Tensor,
        stroke_features: torch.Tensor,
        state_seg: torch.Tensor,
        speed_scale: torch.Tensor,
        ligature_bridges: Optional[Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Dict[str, Any]:
        """Insert pen-up AIR_MOVE or visible low-pressure *牵丝* ligature DRAW transitions."""
        n_seg = bezier_mm.shape[0]
        if n_seg <= 1:
            return {
                "bezier_mm": bezier_mm,
                "operation": operation,
                "stroke_id": stroke_id,
                "seg_node_idx": seg_node_idx,
                "stroke_features": stroke_features,
                "state_seg": state_seg,
                "speed_scale": speed_scale,
                "ligature_overrides": {},
            }

        bridges = ligature_bridges or {}
        out_bez: List[torch.Tensor] = []
        out_op: List[torch.Tensor] = []
        out_sid: List[torch.Tensor] = []
        out_nid: List[torch.Tensor] = []
        out_feat: List[torch.Tensor] = []
        out_state: List[torch.Tensor] = []
        out_speed: List[torch.Tensor] = []
        ligature_overrides: Dict[int, torch.Tensor] = {}

        next_sid = 0
        prev_orig_sid = -1
        cur_sid = 0
        prev_end: Optional[torch.Tensor] = None

        for i in range(n_seg):
            orig_sid = int(stroke_id[i].item())
            if i > 0 and orig_sid != prev_orig_sid and prev_end is not None:
                bridge_entry = bridges.get((i - 1, i))
                if bridge_entry is not None:
                    # Emit visible light *牵丝* DRAW bridge owned by originating prose glyph
                    b_bez, b_press = bridge_entry
                    lig_out_idx = len(out_bez)
                    out_bez.append(b_bez)
                    out_op.append(operation.new_tensor(OP_DRAW))
                    out_sid.append(stroke_id.new_tensor(cur_sid))
                    out_nid.append(seg_node_idx[i - 1])
                    out_feat.append(0.5 * (stroke_features[i - 1] + stroke_features[i]))
                    out_state.append(0.5 * (state_seg[i - 1] + state_seg[i]))
                    out_speed.append(1.15 * speed_scale[i])
                    ligature_overrides[lig_out_idx] = b_press
                    # Keep continuous stroke_id into the joined next character's first stroke
                else:
                    p0 = prev_end
                    p3 = bezier_mm[i, 0]
                    dist = float(torch.norm(p3 - p0).item())
                    if dist > 0.25:
                        p1 = p0 + (p3 - p0) / 3.0
                        p2 = p0 + 2.0 * (p3 - p0) / 3.0
                        air_bez = torch.stack([p0, p1, p2, p3], dim=0)
                        out_bez.append(air_bez)
                        out_op.append(operation.new_tensor(OP_AIR_MOVE))
                        out_sid.append(stroke_id.new_tensor(next_sid))
                        out_nid.append(seg_node_idx[i])
                        out_feat.append(0.5 * (stroke_features[i - 1] + stroke_features[i]))
                        out_state.append(state_seg[i])
                        out_speed.append(speed_scale[i])
                        next_sid += 1
                    cur_sid = next_sid
                    next_sid += 1
            elif i == 0:
                cur_sid = next_sid
                next_sid += 1

            out_bez.append(bezier_mm[i])
            out_op.append(operation[i])
            out_sid.append(stroke_id.new_tensor(cur_sid))
            out_nid.append(seg_node_idx[i])
            out_feat.append(stroke_features[i])
            out_state.append(state_seg[i])
            out_speed.append(speed_scale[i])
            prev_orig_sid = orig_sid
            prev_end = bezier_mm[i, 3]

        return {
            "bezier_mm": torch.stack(out_bez, dim=0),
            "operation": torch.stack(out_op, dim=0),
            "stroke_id": torch.stack(out_sid, dim=0),
            "seg_node_idx": torch.stack(out_nid, dim=0),
            "stroke_features": torch.stack(out_feat, dim=0),
            "state_seg": torch.stack(out_state, dim=0),
            "speed_scale": torch.stack(out_speed, dim=0),
            "ligature_overrides": ligature_overrides,
        }

    def forward_graph(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        *,
        seed: int = 42,
        imperfections: Optional[Dict[str, Any]] = None,
        include_air_moves: bool = True,
        project_constraints: bool = True,
    ) -> Dict[str, Any]:
        """Differentiable forward pass from (DocumentGraph, WriterPosterior) to MotorIR tensors."""
        param = next(self.parameters())
        device = param.device
        dtype = param.dtype
        imp = dict(imperfections or {})
        force_canonical = bool(imp.get("force_canonical", False))
        temperature = float(imp.get("variant_temperature", 0.75))
        cross_out_style = str(imp.get("cross_out_style", "double_strike"))

        gen = _make_seeded_generator(seed, device)

        # 1. Shared DocumentGraph encoding & WriterPosterior conditioning
        graph_enc: GraphEncoding = self.graph_encoder(graph)
        writer_cond = self.writer_conditioning(writer)
        # Slice batch element 0 if caller passed B > 1 WriterPosterior for single graph
        if writer_cond.global_cond.shape[0] > 1:
            writer_cond = type(writer_cond)(
                global_cond=writer_cond.global_cond[:1],
                rhythm_cond=writer_cond.rhythm_cond[:1],
                constraint_cond=writer_cond.constraint_cond[:1],
                gesture_tokens=writer_cond.gesture_tokens[:1],
                gesture_gate=writer_cond.gesture_gate[:1],
                epistemic_uncertainty=writer_cond.epistemic_uncertainty[:1],
                raw_global_mean=writer_cond.raw_global_mean[:1],
                raw_rhythm=writer_cond.raw_rhythm[:1],
                raw_constraint_style=writer_cond.raw_constraint_style[:1],
            )

        # 2. Breakthrough II: Constraint-Response Policy & Multi-Timescale Writing State
        ws_out = self.writing_state(
            graph_enc, writer_cond, generator=gen, imperfections=imp
        )

        # 3. Select writable nodes & structural variants V_c
        writable_nodes = self._select_writable_nodes(graph)
        if not writable_nodes:
            return {
                "empty": True,
                "variant_logits": None,
                "delta_local": None,
                "selected_variants": [],
            }

        candidates = [
            self._build_node_candidates(graph, nid, cross_out_style=cross_out_style)
            for nid in writable_nodes
        ]
        w_idx_t = torch.tensor(writable_nodes, device=device, dtype=torch.long)
        w_node_emb = graph_enc.node_embeddings[:, w_idx_t, :]
        w_state_emb = ws_out.state_seq[:, w_idx_t, :]

        selected_k, variant_logits = self.variant_selector.select(
            w_node_emb,
            w_state_emb,
            writer_cond,
            candidates,
            generator=gen,
            temperature=temperature,
            force_canonical=force_canonical,
        )
        chosen_protos = [candidates[i][k] for i, k in enumerate(selected_k)]

        # Optional extra CROSS_OUT on explicitly annotated correction targets if requested
        # (Invariant 9 strictly guarantees every CROSS_OUT belongs to a CORRECTION or its target!)
        corr_targets: set[int] = set()
        for cid in graph.nodes_of_type(NodeType.CORRECTION).tolist():
            tid = graph.payload[cid].get("target_node_id")
            if isinstance(tid, int) and 0 <= tid < graph.num_nodes:
                corr_targets.add(tid)
        for k in range(graph.edges_of_type(EdgeType.ANCHORED_TO).shape[1]):
            src = int(graph.edges_of_type(EdgeType.ANCHORED_TO)[0, k])
            dst = int(graph.edges_of_type(EdgeType.ANCHORED_TO)[1, k])
            if int(graph.node_type[src]) == int(NodeType.CORRECTION):
                corr_targets.add(dst)

        if bool(imp.get("double_cross_targets", False)) and corr_targets:
            for tid in sorted(corr_targets):
                writable_nodes.append(tid)
                chosen_protos.append(
                    self.stroke_bank.make_cross_out_stroke(
                        graph.box_xyxy_mm[tid], style=cross_out_style
                    )
                )

        # 4. Hierarchical Personal Deformation + Geometric Projection P_G
        packed, pinned_anchors = self._assemble_prototype_batch(
            writable_nodes, chosen_protos, device=device, dtype=dtype
        )
        deform_out = self.deformation_field(
            canon_bezier=packed["canon_bezier"],
            operation=packed["operation"],
            component_id=packed["component_id"],
            gesture_family=packed["gesture_family"],
            seg_node_idx=packed["seg_node_idx"],
            is_mm_space=packed["is_mm_space"],
            node_emb=graph_enc.node_embeddings,
            state_seq=ws_out.state_seq,
            policy=ws_out.policy,
            writer_cond=writer_cond,
            node_boxes_mm=graph_enc.node_boxes_mm,
            node_types=graph_enc.node_types,
            imperfections=imp,
            graph=graph,
            pinned_anchors=pinned_anchors,
            project_constraints=project_constraints,
        )

        seg_node_idx = packed["seg_node_idx"]
        state_seg = ws_out.state_seq[0, seg_node_idx]
        speed_seg = ws_out.policy.speed_scale[0, seg_node_idx]

        # 4b. U2 BoundInk-inspired Inter-Character Boundary & Ligature Module (prose lines only!)
        boundary_pairs = find_eligible_prose_boundaries(
            graph,
            seg_node_idx.detach().cpu().numpy(),
            packed["operation"].detach().cpu().numpy(),
        )
        b_pred = self.boundary_ligature.predict_boundaries(
            pairs=boundary_pairs,
            bezier_mm=deform_out.bezier_mm,
            node_emb=graph_enc.node_embeddings,
            state_seq=ws_out.state_seq,
            policy=ws_out.policy,
            writer_cond=writer_cond,
            node_boxes_mm=graph_enc.node_boxes_mm,
            imperfections=imp,
        )
        bezier_with_bounds, ligature_bridges = self.boundary_ligature.apply_boundaries(
            pred=b_pred,
            bezier_mm=deform_out.bezier_mm,
            seg_node_idx=seg_node_idx,
            graph=graph,
            generator=gen,
            imperfections=imp,
        )

        # 5. Insert natural AIR_MOVE / light *牵丝* ligature transitions & predict kinematic dynamics
        if include_air_moves:
            seq = self._insert_air_moves(
                bezier_mm=bezier_with_bounds,
                operation=packed["operation"],
                stroke_id=packed["stroke_id"],
                seg_node_idx=seg_node_idx,
                stroke_features=deform_out.stroke_features,
                state_seg=state_seg,
                speed_scale=speed_seg,
                ligature_bridges=ligature_bridges,
            )
        else:
            seq = {
                "bezier_mm": bezier_with_bounds,
                "operation": packed["operation"],
                "stroke_id": packed["stroke_id"],
                "seg_node_idx": seg_node_idx,
                "stroke_features": deform_out.stroke_features,
                "state_seg": state_seg,
                "speed_scale": speed_seg,
                "ligature_overrides": {},
            }

        dyn = self.dynamics_head(
            bezier_mm=seq["bezier_mm"],
            operation=seq["operation"],
            stroke_features=seq["stroke_features"],
            state_seg=seq["state_seg"],
            speed_scale=seq["speed_scale"],
            writer_cond=writer_cond,
            mode="generate",
        )

        # Apply delicate low-pressure *牵丝* profile to visible ligature bridge segments
        pressure_out = dyn["pressure"]
        if seq["ligature_overrides"]:
            pressure_out = pressure_out.clone()
            for seg_i, lig_p in seq["ligature_overrides"].items():
                pressure_out[seg_i] = lig_p.to(device=pressure_out.device, dtype=pressure_out.dtype).clamp(0.05, 0.35)

        return {
            "empty": False,
            "node_id": seq["seg_node_idx"],
            "stroke_id": seq["stroke_id"],
            "operation": seq["operation"],
            "bezier_mm": seq["bezier_mm"],
            "duration_ms": dyn["duration_ms"],
            "time_warp": dyn["time_warp"],
            "pressure": pressure_out,
            "tilt_xy": dyn["tilt_xy"],
            "nib_angle": dyn["nib_angle"],
            "observation": dyn["observation"],
            "confidence": dyn["confidence"],
            "variant_logits": variant_logits,
            "delta_local": deform_out.delta_local,
            "selected_variants": selected_k,
            "boundary_stats": {
                "eligible_boundaries": len(boundary_pairs),
                "visible_ligatures": len(seq["ligature_overrides"]),
                "mean_join_prob": float(b_pred.join_prob.mean().item()) if len(boundary_pairs) > 0 else 0.0,
            },
        }

    def compute_loss(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        target_motor_ir: MotorIR,
        *,
        seed: int = 42,
    ) -> Dict[str, torch.Tensor]:
        """Compute differentiable MaskedMotorLoss on a (graph, writer, target_motor_ir) sample.

        Uses teacher-forced target segment alignment (node_id, operation, gesture family)
        so training gradients flow directly through GraphEncoder, WriterConditioning,
        WritingStateAndPolicy, VariantSelector, HierarchicalDeformationField, and
        KinematicDynamicsHead with strict `Observation == MEASURED` masking!
        """
        param = next(self.parameters())
        device = param.device
        dtype = param.dtype
        gen = _make_seeded_generator(seed, device)

        graph_enc = self.graph_encoder(graph)
        writer_cond = self.writer_conditioning(writer)
        if writer_cond.global_cond.shape[0] > 1:
            writer_cond = type(writer_cond)(
                global_cond=writer_cond.global_cond[:1],
                rhythm_cond=writer_cond.rhythm_cond[:1],
                constraint_cond=writer_cond.constraint_cond[:1],
                gesture_tokens=writer_cond.gesture_tokens[:1],
                gesture_gate=writer_cond.gesture_gate[:1],
                epistemic_uncertainty=writer_cond.epistemic_uncertainty[:1],
                raw_global_mean=writer_cond.raw_global_mean[:1],
                raw_rhythm=writer_cond.raw_rhythm[:1],
                raw_constraint_style=writer_cond.raw_constraint_style[:1],
            )
        ws_out = self.writing_state(graph_enc, writer_cond, generator=gen)

        # Score candidate variants on writable nodes so VariantSelector always gets gradients
        writable_nodes = self._select_writable_nodes(graph)
        variant_logits = None
        if writable_nodes:
            candidates = [self._build_node_candidates(graph, nid) for nid in writable_nodes]
            w_idx_t = torch.tensor(writable_nodes, device=device, dtype=torch.long)
            _, variant_logits = self.variant_selector.select(
                graph_enc.node_embeddings[:, w_idx_t, :],
                ws_out.state_seq[:, w_idx_t, :],
                writer_cond,
                candidates,
                generator=gen,
                force_canonical=False,
            )

        # Build canonical normalized input geometry aligned 1-to-1 with target segments
        tgt = target_motor_ir.to_torch(device=device)
        n_seg = int(target_motor_ir.num_segments)
        seg_node_idx = tgt["node_id"].long().clamp(0, max(graph.num_nodes - 1, 0))
        op_t = tgt["operation"].long()

        # Construct smooth canonical chord prototype per target segment inside its node box
        boxes = graph_enc.node_boxes_mm[0, seg_node_idx]  # [S, 4]
        x0, y0, x1, y1 = boxes.unbind(dim=-1)
        bw = (x1 - x0).clamp_min(0.5)
        bh = (y1 - y0).clamp_min(0.5)
        tgt_bez = tgt["bezier_mm"].to(dtype=dtype)

        # Normalized canonical chord from target start/end inside box (teaches deformation residual)
        p0_norm = torch.stack(
            [(tgt_bez[:, 0, 0] - x0) / bw, (tgt_bez[:, 0, 1] - y0) / bh], dim=-1
        ).clamp(0.0, 1.0)
        p3_norm = torch.stack(
            [(tgt_bez[:, 3, 0] - x0) / bw, (tgt_bez[:, 3, 1] - y0) / bh], dim=-1
        ).clamp(0.0, 1.0)
        canon_bez = torch.stack(
            [
                p0_norm,
                p0_norm + (p3_norm - p0_norm) / 3.0,
                p0_norm + 2.0 * (p3_norm - p0_norm) / 3.0,
                p3_norm,
            ],
            dim=1,
        )

        # Classify gesture families from normalized canonical strokes
        canon_np = canon_bez.detach().float().cpu().numpy()
        gf_arr = np.array([classify_gesture_family(canon_np[i]) for i in range(n_seg)], dtype=np.int64)
        gf_t = torch.from_numpy(gf_arr).to(device=device)
        comp_t = (tgt["stroke_id"].long() % 4).clamp(0, 15)
        is_mm_t = torch.zeros((n_seg,), dtype=torch.bool, device=device)

        deform_out = self.deformation_field(
            canon_bezier=canon_bez,
            operation=op_t,
            component_id=comp_t,
            gesture_family=gf_t,
            seg_node_idx=seg_node_idx,
            is_mm_space=is_mm_t,
            node_emb=graph_enc.node_embeddings,
            state_seq=ws_out.state_seq,
            policy=ws_out.policy,
            writer_cond=writer_cond,
            node_boxes_mm=graph_enc.node_boxes_mm,
            node_types=graph_enc.node_types,
            graph=graph,
            project_constraints=False,  # Keep raw gradients clean during training
        )
        dyn = self.dynamics_head(
            bezier_mm=deform_out.bezier_mm,
            operation=op_t,
            stroke_features=deform_out.stroke_features,
            state_seg=ws_out.state_seq[0, seg_node_idx],
            speed_scale=ws_out.policy.speed_scale[0, seg_node_idx],
            writer_cond=writer_cond,
            mode="generate",
        )

        pred_dict = {
            "bezier_mm": deform_out.bezier_mm,
            "duration_ms": dyn["duration_ms"],
            "time_warp": dyn["time_warp"],
            "pressure": dyn["pressure"],
            "tilt_xy": dyn["tilt_xy"],
            "nib_angle": dyn["nib_angle"],
            "operation": op_t,
        }
        tgt_dict = {
            "bezier_mm": tgt_bez,
            "duration_ms": tgt["duration_ms"].to(dtype=dtype),
            "time_warp": tgt["time_warp"].to(dtype=dtype),
            "pressure": tgt["pressure"].to(dtype=dtype),
            "tilt_xy": tgt["tilt_xy"].to(dtype=dtype),
            "nib_angle": tgt["nib_angle"].to(dtype=dtype),
            "observation": tgt["observation"].long(),
            "operation": op_t,
        }
        loss_out = self.criterion(
            pred_dict,
            tgt_dict,
            aux_prior={
                "delta_local": deform_out.delta_local,
                "variant_logits": variant_logits,
            },
        )

        # U2 Boundary & Ligature supervision on consecutive prose characters (MEASURED-masked)
        b_pairs = find_eligible_prose_boundaries(
            graph,
            seg_node_idx.detach().cpu().numpy(),
            op_t.detach().cpu().numpy(),
        )
        b_pred = self.boundary_ligature.predict_boundaries(
            pairs=b_pairs,
            bezier_mm=deform_out.bezier_mm,
            node_emb=graph_enc.node_embeddings,
            state_seq=ws_out.state_seq,
            policy=ws_out.policy,
            writer_cond=writer_cond,
            node_boxes_mm=graph_enc.node_boxes_mm,
        )
        b_losses = self.boundary_ligature.compute_boundary_loss(
            b_pred,
            graph,
            tgt_bez,
            tgt["stroke_id"].long(),
            tgt["observation"].long(),
        )
        loss_out["loss"] = loss_out["loss"] + 0.35 * b_losses["l_boundary"]
        loss_out["l_boundary"] = b_losses["l_boundary"].detach()
        loss_out["l_join"] = b_losses["l_join"]
        loss_out["l_kern"] = b_losses["l_kern"]
        loss_out["l_tangent"] = b_losses["l_tangent"]
        return loss_out

    @staticmethod
    def _symmetric_chamfer_curves(
        pred_bez: torch.Tensor,
        tgt_bez: torch.Tensor,
        num_samples: int = 7,
    ) -> torch.Tensor:
        """Differentiable symmetric Chamfer distance between predicted & target Bezier sets."""
        p_pts = bezier_sample_points(pred_bez, num_samples=num_samples).reshape(-1, 2)
        t_pts = bezier_sample_points(tgt_bez, num_samples=num_samples).reshape(-1, 2)
        if p_pts.shape[0] == 0 or t_pts.shape[0] == 0:
            return pred_bez.new_zeros(())
        # Pairwise Euclidean distance with smooth eps for finite gradients at 0
        diff = p_pts[:, None, :] - t_pts[None, :, :]
        dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-6)
        return 0.5 * (dist.min(dim=1).values.mean() + dist.min(dim=0).values.mean())

    def compute_variant_loss(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        target_motor_ir: MotorIR,
        *,
        seed: int = 42,
        ablation_canonical_only: bool = False,
        lambda_variant: float = 0.25,
        lambda_chamfer: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Full real-data MotorField loss with StrokeBank variant supervision & E04 ablation support.

        Trains:
        1. `VariantSelector` via cross-entropy against the closest structural variant k* in V_c
           (disabled when `ablation_canonical_only=True` for E04 ablation).
        2. `HierarchicalDeformationField` directly on selected StrokeBank prototypes via
           strictly MEASURED-masked per-node symmetric curve-point Chamfer loss.
        3. `KinematicDynamicsHead` + all shared modules via strictly `Observation == MEASURED`
           masked physical-channel supervision (`MaskedMotorLoss`).
        """
        param = next(self.parameters())
        device = param.device
        dtype = param.dtype
        gen = _make_seeded_generator(seed, device)

        graph_enc = self.graph_encoder(graph)
        writer_cond = self.writer_conditioning(writer)
        if writer_cond.global_cond.shape[0] > 1:
            writer_cond = type(writer_cond)(
                global_cond=writer_cond.global_cond[:1],
                rhythm_cond=writer_cond.rhythm_cond[:1],
                constraint_cond=writer_cond.constraint_cond[:1],
                gesture_tokens=writer_cond.gesture_tokens[:1],
                gesture_gate=writer_cond.gesture_gate[:1],
                epistemic_uncertainty=writer_cond.epistemic_uncertainty[:1],
                raw_global_mean=writer_cond.raw_global_mean[:1],
                raw_rhythm=writer_cond.raw_rhythm[:1],
                raw_constraint_style=writer_cond.raw_constraint_style[:1],
            )
        ws_out = self.writing_state(graph_enc, writer_cond, generator=gen)

        tgt = target_motor_ir.to_torch(device=device)
        tgt_obs = tgt["observation"].long()
        tgt_node_id = tgt["node_id"].long().clamp(0, max(graph.num_nodes - 1, 0))
        tgt_op = tgt["operation"].long()
        tgt_bez = tgt["bezier_mm"].to(dtype=dtype)

        # Identify contact target segments with MEASURED geometry per node
        is_contact_tgt = (tgt_op != int(Operation.LIFT)) & (tgt_op != int(Operation.AIR_MOVE))
        has_meas_geom = (tgt_obs[:, 0] == int(Observation.MEASURED)) & is_contact_tgt
        node_to_tgt_segs: Dict[int, torch.Tensor] = {}
        for nid in self._select_writable_nodes(graph):
            idx = torch.nonzero((tgt_node_id == nid) & has_meas_geom, as_tuple=False).squeeze(-1)
            if idx.numel() > 0:
                node_to_tgt_segs[nid] = idx

        writable_nodes = list(node_to_tgt_segs.keys())
        l_variant = param.new_zeros(())
        l_chamfer = param.new_zeros(())
        variant_acc = param.new_zeros(())
        variant_logits = None
        delta_local_proto = None

        if writable_nodes:
            candidates = [self._build_node_candidates(graph, nid) for nid in writable_nodes]
            w_idx_t = torch.tensor(writable_nodes, device=device, dtype=torch.long)
            _, variant_logits = self.variant_selector.select(
                graph_enc.node_embeddings[:, w_idx_t, :],
                ws_out.state_seq[:, w_idx_t, :],
                writer_cond,
                candidates,
                generator=gen,
                force_canonical=ablation_canonical_only,
            )

            # Determine closest real structural variant k* per node (detached geometry match)
            best_k_list: List[int] = []
            with torch.no_grad():
                for i, nid in enumerate(writable_nodes):
                    v_list = candidates[i]
                    if ablation_canonical_only or len(v_list) <= 1:
                        best_k_list.append(0)
                        continue
                    box = graph.box_xyxy_mm[nid]
                    x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                    bw, bh = max(x1 - x0, 0.5), max(y1 - y0, 0.5)
                    t_seg_bez = tgt_bez[node_to_tgt_segs[nid]]
                    best_k = 0
                    best_d = float("inf")
                    for k_idx, proto in enumerate(v_list):
                        p_arr = proto.bezier.copy()
                        if not proto.is_mm_space:
                            p_arr[..., 0] = x0 + p_arr[..., 0] * bw
                            p_arr[..., 1] = y0 + p_arr[..., 1] * bh
                        p_t = torch.from_numpy(p_arr).to(device=device, dtype=dtype)
                        d_val = float(self._symmetric_chamfer_curves(p_t, t_seg_bez, num_samples=5).item())
                        if d_val < best_d:
                            best_d = d_val
                            best_k = k_idx
                    best_k_list.append(best_k)

            chosen_protos = [candidates[i][best_k_list[i]] for i in range(len(writable_nodes))]

            if not ablation_canonical_only and variant_logits is not None and variant_logits.shape[-1] > 1:
                # Only compute CE over nodes that actually have >= 2 valid candidate variants
                multi_mask = [len(c) > 1 for c in candidates]
                if any(multi_mask):
                    m_idx = torch.tensor(
                        [i for i, flg in enumerate(multi_mask) if flg],
                        device=device,
                        dtype=torch.long,
                    )
                    target_k = torch.tensor(
                        [best_k_list[i] for i, flg in enumerate(multi_mask) if flg],
                        device=device,
                        dtype=torch.long,
                    )
                    sel_logits = variant_logits[0, m_idx]
                    l_variant = F.cross_entropy(sel_logits, target_k)
                    variant_acc = (sel_logits.argmax(dim=-1) == target_k).float().mean().detach()

            # Deform chosen StrokeBank prototypes and measure normalized symmetric Chamfer distance
            packed, _ = self._assemble_prototype_batch(
                writable_nodes, chosen_protos, device=device, dtype=dtype
            )
            deform_proto = self.deformation_field(
                canon_bezier=packed["canon_bezier"],
                operation=packed["operation"],
                component_id=packed["component_id"],
                gesture_family=packed["gesture_family"],
                seg_node_idx=packed["seg_node_idx"],
                is_mm_space=packed["is_mm_space"],
                node_emb=graph_enc.node_embeddings,
                state_seq=ws_out.state_seq,
                policy=ws_out.policy,
                writer_cond=writer_cond,
                node_boxes_mm=graph_enc.node_boxes_mm,
                node_types=graph_enc.node_types,
                graph=graph,
                project_constraints=False,
            )
            delta_local_proto = deform_proto.delta_local

            chamfer_terms: List[torch.Tensor] = []
            for nid in writable_nodes:
                p_mask = packed["seg_node_idx"] == nid
                if not p_mask.any():
                    continue
                p_bez = deform_proto.bezier_mm[p_mask]
                t_bez = tgt_bez[node_to_tgt_segs[nid]]
                box = graph.box_xyxy_mm[nid]
                norm_scale = max(float(box[3] - box[1]), float(box[2] - box[0]), 2.0)
                chamfer_terms.append(self._symmetric_chamfer_curves(p_bez, t_bez, num_samples=7) / norm_scale)
            if chamfer_terms:
                l_chamfer = torch.stack(chamfer_terms).mean()

        # Aligned physical-channel supervision (strictly Observation == MEASURED!)
        base_out = self.compute_loss(graph, writer, target_motor_ir, seed=seed)
        total = (
            base_out["loss"]
            + float(lambda_chamfer) * l_chamfer
            + float(lambda_variant) * l_variant
        )
        if delta_local_proto is not None:
            total = total + 0.005 * (delta_local_proto ** 2).mean()

        out = dict(base_out)
        out["loss"] = total
        out["l_chamfer"] = l_chamfer.detach()
        out["l_variant"] = l_variant.detach()
        out["variant_acc"] = variant_acc
        return out

    @torch.no_grad()
    def generate(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        seed: int = 42,
        imperfections: Optional[Dict[str, Any]] = None,
    ) -> MotorIR:
        """Public Contract v1.0 API: synthesize a validated MotorIR from (DocumentGraph, WriterPosterior)."""
        was_training = self.training
        self.eval()
        try:
            out = self.forward_graph(
                graph,
                writer,
                seed=seed,
                imperfections=imperfections,
                include_air_moves=True,
                project_constraints=True,
            )
            if out.get("empty", False):
                return MotorIR.empty(
                    metadata=default_motor_metadata(
                        {
                            "source_provenance": "motorfield_v1",
                            "seed": int(seed),
                            "model_preset": self.config.preset,
                        }
                    )
                )

            return MotorIR(
                node_id=out["node_id"].detach().cpu().numpy().astype(np.int32),
                stroke_id=out["stroke_id"].detach().cpu().numpy().astype(np.int32),
                operation=out["operation"].detach().cpu().numpy().astype(np.uint8),
                bezier_mm=out["bezier_mm"].detach().float().cpu().numpy().astype(np.float32),
                duration_ms=out["duration_ms"].detach().float().cpu().numpy().astype(np.float32),
                time_warp=out["time_warp"].detach().float().cpu().numpy().astype(np.float32),
                pressure=out["pressure"].detach().float().cpu().numpy().astype(np.float32),
                tilt_xy=out["tilt_xy"].detach().float().cpu().numpy().astype(np.float32),
                nib_angle=out["nib_angle"].detach().float().cpu().numpy().astype(np.float32),
                observation=out["observation"].detach().cpu().numpy().astype(np.uint8),
                confidence=out["confidence"].detach().float().cpu().numpy().astype(np.float32),
                metadata=default_motor_metadata(
                    {
                        "source_provenance": "motorfield_v1",
                        "device_calibration": {"generator": "RouteC_MotorField", "preset": self.config.preset},
                        "seed": int(seed),
                        "imperfections": dict(imperfections or {}),
                        "selected_variants": [int(k) for k in out["selected_variants"]],
                        "boundary_ligature": dict(out.get("boundary_stats", {})),
                    }
                ),
            )
        finally:
            if was_training:
                self.train()
