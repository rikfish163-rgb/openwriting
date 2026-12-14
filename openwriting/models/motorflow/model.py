"""Route A — MotorFlow generative model: DocumentGraph + WriterPosterior -> MotorIR.

Combines:
- Shared Typed2DGraphEncoder & WriterConditioning (`openwriting.models.shared`)
- Structure-anchored MotorVAE (~13.5M at full preset)
- Rectified Flow Diffusion Transformer FlowDiT (12 layers, d=640, 10 heads at full)
- Fast 4-8 step Euler/Heun ODE sampler + geometric constraint projection
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from openwriting.contracts.document_graph import ConstraintFlag, DocumentGraph, NodeType
from openwriting.contracts.motor_ir import (
    NUM_CHANNELS,
    MotorIR,
    Observation,
    Operation,
    default_motor_metadata,
)
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.models.shared import (
    GraphEncoderConfig,
    StrokeBank,
    StrokePrototype,
    Typed2DGraphEncoder,
    WriterConditioning,
    WriterConditioningConfig,
)

from .flow_dit import FlowDiT, FlowDiTConfig
from .motor_vae import MotorVAE, MotorVAEConfig
from .sampler import (
    enforce_physical_dynamics,
    project_motor_ir_constraints,
    sample_rectified_flow_ode,
)


@dataclass
class MotorFlowConfig:
    """Full or tiny preset configuration for Route A (MotorFlow)."""

    preset: str = "full"
    graph_encoder: GraphEncoderConfig = field(
        default_factory=lambda: GraphEncoderConfig.from_preset("full")
    )
    writer_conditioning: WriterConditioningConfig = field(
        default_factory=lambda: WriterConditioningConfig.from_preset("medium")
    )
    vae: MotorVAEConfig = field(default_factory=MotorVAEConfig.full)
    flow_dit: FlowDiTConfig = field(default_factory=FlowDiTConfig.full)
    num_variants: int = 4
    default_steps: int = 4
    default_solver: str = "heun"
    residual_scale: float = 0.08

    @classmethod
    def tiny(cls) -> "MotorFlowConfig":
        ge = GraphEncoderConfig.from_preset("tiny")
        wc = WriterConditioningConfig.from_preset("tiny")
        vae = MotorVAEConfig.tiny()
        dit = FlowDiTConfig.tiny(
            d_latent=vae.d_latent,
            d_graph=ge.d_model,
            d_writer=wc.d_cond,
        )
        return cls(
            preset="tiny",
            graph_encoder=ge,
            writer_conditioning=wc,
            vae=vae,
            flow_dit=dit,
            num_variants=4,
            default_steps=4,
            default_solver="heun",
        )

    @classmethod
    def full(cls) -> "MotorFlowConfig":
        ge = GraphEncoderConfig.from_preset("full")
        wc = WriterConditioningConfig.from_preset("medium")
        vae = MotorVAEConfig.full()
        dit = FlowDiTConfig.full(
            d_latent=vae.d_latent,
            d_graph=ge.d_model,
            d_writer=wc.d_cond,
        )
        return cls(
            preset="full",
            graph_encoder=ge,
            writer_conditioning=wc,
            vae=vae,
            flow_dit=dit,
            num_variants=4,
            default_steps=4,
            default_solver="heun",
        )

    @classmethod
    def from_preset(cls, preset: str = "full") -> "MotorFlowConfig":
        if preset == "tiny":
            return cls.tiny()
        if preset == "full":
            return cls.full()
        raise ValueError(f"Unknown MotorFlowConfig preset: {preset!r}")


def _map_normalized_bezier_to_box(
    bez_norm: np.ndarray, box_xyxy_mm: np.ndarray
) -> np.ndarray:
    """Map [K, 4, 2] Bezier control points from [0, 1]^2 into box_xyxy_mm."""
    x0, y0, x1, y1 = [float(v) for v in box_xyxy_mm]
    w = max(x1 - x0, 0.5)
    h = max(y1 - y0, 0.5)
    out = np.empty_like(bez_norm, dtype=np.float32)
    out[..., 0] = x0 + bez_norm[..., 0] * w
    out[..., 1] = y0 + bez_norm[..., 1] * h
    return out


def _normalize_bezier_to_node_boxes(
    bezier_mm: np.ndarray, node_id: np.ndarray, graph: DocumentGraph
) -> np.ndarray:
    """Normalize absolute mm Bezier points [S, 4, 2] relative to each node's box."""
    s = bezier_mm.shape[0]
    norm = np.zeros_like(bezier_mm, dtype=np.float32)
    n_nodes = graph.num_nodes
    for i in range(s):
        nid = int(np.clip(node_id[i], 0, max(n_nodes - 1, 0)))
        x0, y0, x1, y1 = [float(v) for v in graph.box_xyxy_mm[nid]]
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        w = max(x1 - x0, 1.0)
        h = max(y1 - y0, 1.0)
        norm[i, :, 0] = (bezier_mm[i, :, 0] - cx) / (0.5 * w)
        norm[i, :, 1] = (bezier_mm[i, :, 1] - cy) / (0.5 * h)
    return np.clip(norm, -3.0, 3.0)


def _ensure_non_degenerate_draw(
    bez: np.ndarray, box_xyxy_mm: np.ndarray
) -> np.ndarray:
    """Ensure a single DRAW/RETRACE/CROSS_OUT segment [4, 2] has polygon length > 1e-3 mm."""
    poly_len = float(np.sum(np.linalg.norm(np.diff(bez, axis=0), axis=-1)))
    if poly_len > 1e-3:
        return bez
    x0, y0, x1, y1 = [float(v) for v in box_xyxy_mm]
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    dx = max(0.25 * (x1 - x0), 0.15)
    p0 = np.array([cx - dx, cy], dtype=np.float32)
    p3 = np.array([cx + dx, cy], dtype=np.float32)
    return np.stack([p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3], axis=0)


def _node_prototype(
    stroke_bank: StrokeBank,
    graph: DocumentGraph,
    nid: int,
    variant_idx: int,
) -> StrokePrototype:
    """Resolve the structural anchor StrokePrototype for a single DocumentGraph node."""
    nt = int(graph.node_type[nid])
    box = graph.box_xyxy_mm[nid]
    anchor = graph.anchor_mm[nid]
    payload = graph.payload[nid] if nid < len(graph.payload) else {}
    text = graph.content_of(nid)

    if nt == int(NodeType.CURVE):
        return stroke_bank.make_curve_stroke(box, anchor, payload)
    if nt == int(NodeType.MARKER):
        return stroke_bank.make_marker_stroke(box, anchor, payload)
    if nt == int(NodeType.AXIS):
        return stroke_bank.make_axis_stroke(box, payload)
    if nt == int(NodeType.TICK):
        return stroke_bank.make_tick_stroke(box, anchor, payload)
    if nt == int(NodeType.RULE):
        return stroke_bank.make_rule_stroke(box, payload)
    if nt == int(NodeType.FRACTION):
        return stroke_bank.make_fraction_bar(box)
    if nt == int(NodeType.ROOT):
        return stroke_bank.make_root_radical(box)
    if nt == int(NodeType.CORRECTION):
        return stroke_bank.make_cross_out_stroke(box)

    variants = stroke_bank.get_variants(text if text else "-")
    return variants[variant_idx % len(variants)]


def _hash_glyph_class(text: str, vocab_size: int) -> int:
    """Deterministically hash glyph/symbol text into [1, vocab_size - 1] (0 = blank)."""
    clean = text.strip()
    if not clean:
        return 0
    digest = hashlib.blake2b(clean.encode("utf-8"), digest_size=4).digest()
    return 1 + (int.from_bytes(digest, "little") % max(vocab_size - 1, 1))


def _extract_vae_aux_targets(
    graph: DocumentGraph,
    motor_ir: MotorIR,
    block_stride: int,
    content_vocab_size: int,
    num_struct_classes: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Build block-aligned glyph/struct targets and collapsed CTC sequence targets."""
    s = motor_ir.num_segments
    n_blk = (s + block_stride - 1) // block_stride
    blk_glyph = np.zeros((1, n_blk), dtype=np.int64)
    blk_struct = np.full((1, n_blk), -1, dtype=np.int64)
    ctc_seq: List[int] = []

    contact_mask = motor_ir.is_contact_mask()
    n_nodes = graph.num_nodes
    prev_nid = -1
    for i in range(s):
        if not contact_mask[i]:
            continue
        nid = int(motor_ir.node_id[i])
        if not (0 <= nid < n_nodes):
            continue
        gid_cls = _hash_glyph_class(graph.content_of(nid), content_vocab_size)
        nt_cls = int(np.clip(int(graph.node_type[nid]), 0, num_struct_classes - 1))
        b_idx = i // block_stride
        if blk_glyph[0, b_idx] == 0 and gid_cls > 0:
            blk_glyph[0, b_idx] = gid_cls
        if blk_struct[0, b_idx] < 0:
            blk_struct[0, b_idx] = nt_cls
        if nid != prev_nid and gid_cls > 0:
            ctc_seq.append(gid_cls)
            prev_nid = nid

    t_blk_glyph = torch.from_numpy(blk_glyph).to(device=device)
    t_blk_struct = torch.from_numpy(blk_struct).to(device=device)

    # Cap CTC target length <= max(1, n_blk // 2) so alignment is strictly feasible
    max_ctc = max(1, n_blk // 2)
    if ctc_seq and n_blk >= 2:
        ctc_trimmed = ctc_seq[:max_ctc]
        t_ctc = torch.tensor(ctc_trimmed, dtype=torch.long, device=device)
        t_ctc_len = torch.tensor([len(ctc_trimmed)], dtype=torch.long, device=device)
    else:
        t_ctc = None
        t_ctc_len = None
    return t_blk_glyph, t_blk_struct, t_ctc, t_ctc_len


def _extract_writer_style_target(
    writer: WriterPosterior, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract normalized writer target embedding [1, 256] and stable integer writer ID."""
    gm = writer.global_mean
    if isinstance(gm, torch.Tensor):
        t_gm = gm[:1].detach().to(device=device, dtype=torch.float32)
    else:
        t_gm = torch.as_tensor(np.asarray(gm)[:1], device=device, dtype=torch.float32)
    raw_wid = writer.metadata.get("writer_id") if isinstance(writer.metadata, dict) else None
    if raw_wid is None or writer.metadata.get("prior_only"):
        wid_int = -1
    else:
        d = hashlib.blake2b(str(raw_wid).encode("utf-8"), digest_size=4).digest()
        wid_int = int.from_bytes(d, "little") % 2_000_000_000
    t_wid = torch.tensor([wid_int], dtype=torch.long, device=device)
    return t_gm, t_wid


class MotorFlowModel(nn.Module):
    """Route A (MotorFlow) generator: structure-anchored MotorVAE + Rectified Flow DiT."""

    def __init__(self, config: Optional[MotorFlowConfig] = None) -> None:
        super().__init__()
        self.config = config or MotorFlowConfig.full()
        c = self.config

        # Keep FlowDiT dims strictly synchronized with shared encoders & MotorVAE
        c.flow_dit.d_latent = c.vae.d_latent
        c.flow_dit.d_graph = c.graph_encoder.d_model
        c.flow_dit.d_writer = c.writer_conditioning.d_cond

        self.graph_encoder = Typed2DGraphEncoder(c.graph_encoder)
        self.writer_conditioning = WriterConditioning(c.writer_conditioning)
        self.motor_vae = MotorVAE(c.vae)
        self.flow_dit = FlowDiT(c.flow_dit)
        self.stroke_bank = StrokeBank(num_variants=c.num_variants)

        # Lightweight variant logit scorer conditioned on graph node + writer style
        self.variant_scorer = nn.Linear(
            c.graph_encoder.d_model + c.writer_conditioning.d_cond, c.num_variants
        )

    @classmethod
    def from_preset(cls, preset: str = "full") -> "MotorFlowModel":
        return cls(MotorFlowConfig.from_preset(preset))

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Enable/disable activation checkpointing on MotorVAE & FlowDiT for <=36GB VRAM."""
        self.motor_vae.gradient_checkpointing = bool(enabled)
        self.flow_dit.gradient_checkpointing = bool(enabled)

    def count_parameters(self) -> Dict[str, int]:
        """Return exact parameter counts per component and total."""
        def _n(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        breakdown = {
            "graph_encoder": _n(self.graph_encoder),
            "writer_conditioning": _n(self.writer_conditioning),
            "motor_vae": _n(self.motor_vae),
            "flow_dit": _n(self.flow_dit),
            "variant_scorer": _n(self.variant_scorer),
        }
        breakdown["total"] = sum(breakdown.values())
        return breakdown

    def _encode_writer_vec(self, writer: WriterPosterior) -> torch.Tensor:
        w_cond = self.writer_conditioning(writer)
        # Fuse global, rhythm, and constraint-style conditioning into [B, d_writer]
        return w_cond.global_cond + 0.25 * w_cond.rhythm_cond + 0.25 * w_cond.constraint_cond

    def _build_anchor_plan(
        self,
        graph: DocumentGraph,
        node_embeddings: torch.Tensor,
        writer_vec: torch.Tensor,
        seed: int,
    ) -> Dict[str, Any]:
        """Construct structure-anchored base segments for all mandatory graph nodes."""
        mandatory = graph.mandatory_node_indices().tolist()
        if not mandatory:
            return {"num_segments": 0}

        rng = np.random.default_rng(int(seed))
        node_ids: List[int] = []
        stroke_ids: List[int] = []
        ops: List[int] = []
        base_beziers: List[np.ndarray] = []
        is_precision: List[bool] = []
        box_scales: List[Tuple[float, float]] = []

        stroke_counter = 0
        last_end: Optional[np.ndarray] = None
        w0 = writer_vec[0]

        for nid in mandatory:
            nt = int(graph.node_type[nid])
            box = graph.box_xyxy_mm[nid]
            w = max(float(box[2] - box[0]), 0.5)
            h = max(float(box[3] - box[1]), 0.5)

            # Contextual writer-dependent variant selection
            with torch.no_grad():
                n_emb = node_embeddings[0, nid]
                v_logits = self.variant_scorer(torch.cat([n_emb, w0], dim=-1))
                v_probs = torch.softmax(v_logits.float(), dim=-1).cpu().numpy()
            variant_idx = int(rng.choice(len(v_probs), p=v_probs))

            proto = _node_prototype(self.stroke_bank, graph, nid, variant_idx)
            bez_mm = (
                proto.bezier.copy()
                if proto.is_mm_space
                else _map_normalized_bezier_to_box(proto.bezier, box)
            )
            precision_node = nt in (
                int(NodeType.CURVE),
                int(NodeType.MARKER),
                int(NodeType.AXIS),
                int(NodeType.TICK),
                int(NodeType.RULE),
            )

            prev_proto_sid: Optional[int] = None
            cur_sid = stroke_counter

            for k in range(bez_mm.shape[0]):
                p_sid = int(proto.stroke_id[k])
                seg_op = int(proto.operation[k])
                seg_bez = bez_mm[k]

                if prev_proto_sid is None or p_sid != prev_proto_sid:
                    # Insert pen-up AIR_MOVE between disconnected strokes
                    if last_end is not None:
                        p0 = last_end.copy()
                        p3 = seg_bez[0].copy()
                        air_bez = np.stack(
                            [p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3],
                            axis=0,
                        ).astype(np.float32)
                        node_ids.append(nid)
                        stroke_ids.append(stroke_counter)
                        ops.append(int(Operation.AIR_MOVE))
                        base_beziers.append(air_bez)
                        is_precision.append(True)
                        box_scales.append((w, h))
                        stroke_counter += 1

                    cur_sid = stroke_counter
                    stroke_counter += 1
                    prev_proto_sid = p_sid

                if nt == int(NodeType.CORRECTION):
                    seg_op = int(Operation.CROSS_OUT)

                node_ids.append(nid)
                stroke_ids.append(cur_sid)
                ops.append(seg_op)
                base_beziers.append(seg_bez.astype(np.float32))
                is_precision.append(precision_node)
                box_scales.append((w, h))
                last_end = seg_bez[3].astype(np.float32)

        return {
            "num_segments": len(node_ids),
            "node_id": np.asarray(node_ids, dtype=np.int32),
            "stroke_id": np.asarray(stroke_ids, dtype=np.int32),
            "operation": np.asarray(ops, dtype=np.uint8),
            "base_bezier_mm": np.stack(base_beziers, axis=0).astype(np.float32),
            "is_precision": np.asarray(is_precision, dtype=np.bool_),
            "box_scales": np.asarray(box_scales, dtype=np.float32),
        }

    @torch.no_grad()
    def generate(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        seed: int = 42,
        *,
        steps: Optional[int] = None,
        solver: Optional[str] = None,
        cfg_scale: float = 1.0,
        imperfections: Optional[Dict[str, float]] = None,
    ) -> MotorIR:
        """Generate a Contract-v1.0-compliant MotorIR via 4-8 step Rectified Flow ODE sampling."""
        was_training = self.training
        self.eval()
        try:
            ode_steps = int(steps if steps is not None else self.config.default_steps)
            ode_solver = str(solver if solver is not None else self.config.default_solver)
            imp = imperfections or {}

            graph_enc = self.graph_encoder(graph)
            writer_vec = self._encode_writer_vec(writer)[:1]  # [1, d_writer]

            plan = self._build_anchor_plan(
                graph=graph,
                node_embeddings=graph_enc.node_embeddings,
                writer_vec=writer_vec,
                seed=seed,
            )
            num_seg = int(plan["num_segments"])
            if num_seg == 0:
                return MotorIR.empty(
                    metadata={
                        "source_provenance": "motorflow_v1",
                        "seed": int(seed),
                    }
                )

            stride = self.config.vae.block_stride
            num_blocks = (num_seg + stride - 1) // stride

            # 1. Sample continuous kinematic latent blocks via fast 4-8 step Rectified Flow ODE
            z_1 = sample_rectified_flow_ode(
                flow_dit=self.flow_dit,
                shape=(1, num_blocks, self.config.vae.d_latent),
                graph_tokens=graph_enc.node_embeddings,
                writer_cond=writer_vec,
                steps=ode_steps,
                solver=ode_solver,
                cfg_scale=cfg_scale,
                seed=seed,
                graph_mask=graph_enc.node_mask,
            )

            # 2. Decode local kinematic deformations + physical dynamics via MotorVAE
            decoded = self.motor_vae.decode(
                z_1, target_seq_len=num_seg, anchor_mode=True
            )

            bez_delta = decoded["bezier_local"][0].float().cpu().numpy()  # [S, 4, 2]
            duration_ms = decoded["duration_ms"][0].float().cpu().numpy()
            time_warp = decoded["time_warp"][0].float().cpu().numpy()
            pressure = decoded["pressure"][0].float().cpu().numpy()
            tilt_xy = decoded["tilt_xy"][0].float().cpu().numpy()
            nib_angle = decoded["nib_angle"][0].float().cpu().numpy()

            # 3. Compose structure-anchored Bezier geometry + writer kinematic residuals
            base_bez = plan["base_bezier_mm"].copy()
            node_ids = plan["node_id"]
            stroke_ids = plan["stroke_id"]
            ops = plan["operation"]
            is_precision = plan["is_precision"]
            box_scales = plan["box_scales"]

            wobble = float(imp.get("baseline_wobble", 0.0))
            res_scale = self.config.residual_scale * (1.0 + 0.5 * wobble)

            for i in range(num_seg):
                if is_precision[i] or ops[i] in (int(Operation.LIFT), int(Operation.AIR_MOVE)):
                    continue
                scale_xy = np.minimum(box_scales[i], 12.0) * res_scale
                base_bez[i] = base_bez[i] + bez_delta[i] * scale_xy[None, :]
                if ops[i] in (
                    int(Operation.DRAW),
                    int(Operation.RETRACE),
                    int(Operation.CROSS_OUT),
                ):
                    base_bez[i] = _ensure_non_degenerate_draw(
                        base_bez[i], graph.box_xyxy_mm[int(node_ids[i])]
                    )

            # Reconnect AIR_MOVE endpoints to deformed neighboring strokes
            for i in range(num_seg):
                if ops[i] == int(Operation.AIR_MOVE):
                    p0 = base_bez[i - 1, 3] if i > 0 else base_bez[i, 0]
                    p3 = base_bez[i + 1, 0] if i + 1 < num_seg else base_bez[i, 3]
                    base_bez[i] = np.stack(
                        [p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3],
                        axis=0,
                    )

            duration_ms, time_warp, pressure = enforce_physical_dynamics(
                duration_ms, time_warp, pressure, ops
            )
            obs = np.full((num_seg, NUM_CHANNELS), int(Observation.GENERATED), dtype=np.uint8)
            conf = np.full((num_seg, NUM_CHANNELS), 0.90, dtype=np.float32)

            motor_ir = MotorIR(
                node_id=node_ids,
                stroke_id=stroke_ids,
                operation=ops,
                bezier_mm=base_bez.astype(np.float32),
                duration_ms=duration_ms.astype(np.float32),
                time_warp=time_warp.astype(np.float32),
                pressure=pressure.astype(np.float32),
                tilt_xy=tilt_xy.astype(np.float32),
                nib_angle=nib_angle.astype(np.float32),
                observation=obs,
                confidence=conf,
                metadata=default_motor_metadata(
                    {
                        "source_provenance": "motorflow_v1",
                        "seed": int(seed),
                        "route": "motorflow",
                        "preset": self.config.preset,
                        "ode_steps": ode_steps,
                        "ode_solver": ode_solver,
                    }
                ),
            )

            # 4. Enforce exact geometric & physical contract invariants
            motor_ir = project_motor_ir_constraints(motor_ir, graph)
            # Final safeguard against degenerate draw segments after projection
            for i in range(motor_ir.num_segments):
                if int(motor_ir.operation[i]) in (
                    int(Operation.DRAW),
                    int(Operation.RETRACE),
                    int(Operation.CROSS_OUT),
                ):
                    motor_ir.bezier_mm[i] = _ensure_non_degenerate_draw(
                        motor_ir.bezier_mm[i],
                        graph.box_xyxy_mm[int(motor_ir.node_id[i])],
                    )
            return motor_ir
        finally:
            if was_training:
                self.train()

    def compute_training_loss(
        self,
        graph: DocumentGraph,
        motor_ir: MotorIR,
        writer: WriterPosterior,
        *,
        stage: str = "joint",
        vae_weight: float = 1.0,
        flow_weight: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute differentiable training loss for MotorVAE, FlowDiT, or joint stage."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        graph_enc = self.graph_encoder(graph)
        writer_vec = self._encode_writer_vec(writer)[:1]

        bez_norm = _normalize_bezier_to_node_boxes(
            motor_ir.bezier_mm, motor_ir.node_id, graph
        )
        t_bez = torch.from_numpy(bez_norm).unsqueeze(0).to(device=device, dtype=dtype)
        t_dur = (
            torch.from_numpy(motor_ir.duration_ms)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
        )
        t_tw = (
            torch.from_numpy(motor_ir.time_warp)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
        )
        t_press = (
            torch.from_numpy(motor_ir.pressure)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
        )
        t_tilt = (
            torch.from_numpy(motor_ir.tilt_xy)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
        )
        t_nib = (
            torch.from_numpy(motor_ir.nib_angle)
            .unsqueeze(0)
            .to(device=device, dtype=dtype)
        )
        t_obs = (
            torch.from_numpy(motor_ir.observation.astype(np.int64))
            .unsqueeze(0)
            .to(device=device)
        )
        t_ops = (
            torch.from_numpy(motor_ir.operation.astype(np.int64))
            .unsqueeze(0)
            .to(device=device)
        )

        blk_glyph, blk_struct, ctc_tgt, ctc_len = _extract_vae_aux_targets(
            graph=graph,
            motor_ir=motor_ir,
            block_stride=self.config.vae.block_stride,
            content_vocab_size=self.config.vae.content_vocab_size,
            num_struct_classes=self.config.vae.num_struct_classes,
            device=device,
        )
        writer_style_tgt, writer_id_t = _extract_writer_style_target(writer, device)

        vae_out = self.motor_vae.compute_loss(
            target_bezier=t_bez,
            target_duration_ms=t_dur,
            target_time_warp=t_tw,
            target_pressure=t_press,
            target_tilt_xy=t_tilt,
            target_nib_angle=t_nib,
            observation=t_obs,
            operations=t_ops,
            generator=generator,
            block_glyph_targets=blk_glyph,
            block_struct_targets=blk_struct,
            ctc_targets=ctc_tgt,
            ctc_target_lengths=ctc_len,
            writer_target_emb=writer_style_tgt,
            writer_ids=writer_id_t,
            update_style_queue=(stage != "flow"),
        )

        if stage == "vae":
            return {
                "loss": vae_out["loss"],
                "loss_vae": vae_out["loss"].detach(),
                "loss_flow": vae_out["loss"].new_zeros(()),
                "loss_geom": vae_out["loss_geom"].detach(),
                "loss_dyn": vae_out["loss_dyn"].detach(),
                "loss_content_reg": vae_out["loss_content_reg"].detach(),
                "loss_style_reg": vae_out["loss_style_reg"].detach(),
            }

        z_1 = vae_out["mu"].detach() if stage == "flow" else vae_out["z"]
        flow_out = self.flow_dit.compute_flow_loss(
            z_1=z_1,
            graph_tokens=graph_enc.node_embeddings,
            writer_cond=writer_vec,
            latent_mask=vae_out["block_mask"],
            graph_mask=graph_enc.node_mask,
            generator=generator,
        )

        if stage == "flow":
            total = flow_out["loss"]
        else:
            total = vae_weight * vae_out["loss"] + flow_weight * flow_out["loss"]

        return {
            "loss": total,
            "loss_vae": vae_out["loss"].detach(),
            "loss_flow": flow_out["loss"].detach(),
            "loss_geom": vae_out["loss_geom"].detach(),
            "loss_dyn": vae_out["loss_dyn"].detach(),
            "loss_content_reg": vae_out["loss_content_reg"].detach(),
            "loss_style_reg": vae_out["loss_style_reg"].detach(),
        }
