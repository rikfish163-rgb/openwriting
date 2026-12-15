"""Route A — MotorFlow generative model: DocumentGraph + WriterPosterior -> MotorIR.

Combines:
- Shared Typed2DGraphEncoder & WriterConditioning (`openwriting.models.shared`)
- Structure-anchored MotorVAE (~13.5M at full preset)
- Rectified Flow Diffusion Transformer FlowDiT (12 layers, d=640, 10 heads at full)
- Fast 4-8 step Euler/Heun ODE sampler + geometric constraint projection
"""

from __future__ import annotations

import hashlib
import math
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
    build_time_schedule,
    enforce_physical_dynamics,
    project_motor_ir_constraints,
    sample_rectified_flow_ode,
)

# Calibrated biometric slot offset matching Frozen Contract / Enrollment (#144)
BIOMETRIC_SLOT_OFFSET = 24


class MotorFlowBiometricBridge(nn.Module):
    """Lightweight (~4.6K params, zero enrollment imports) biometric style & spacing decoder.

    Decodes physiological handwriting parameters from BOTH:
    1. Calibrated tensor slots ``writer.rhythm[:, 24:32]`` + ``writer.constraint_style[:, 24:32]``
       (differentiable even when ``metadata`` is stripped; strictly neutral at zero-evidence prior).
    2. Optional ``writer.metadata["biometrics"]`` physical measurements.
    """

    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(64, 64, bias=False),
            nn.SiLU(),
            nn.Linear(64, 6, bias=False),
        )
        # Zero-init residual projection -> 100% smooth Phase 1 warm-start & zero-evidence neutrality
        nn.init.zeros_(self.mlp[-1].weight)

    @staticmethod
    def _to_1d_tensor(val: Any, device: torch.device) -> torch.Tensor:
        if isinstance(val, torch.Tensor):
            t = val.to(device=device, dtype=torch.float32)
        else:
            t = torch.as_tensor(np.asarray(val), device=device, dtype=torch.float32)
        return t[0] if t.ndim >= 2 else t

    def decode(
        self,
        writer: WriterPosterior,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode differentiable scalar physiological priors for a single writer."""
        dev = device or next(self.parameters()).device
        rhythm = self._to_1d_tensor(writer.rhythm, dev)
        cstyle = self._to_1d_tensor(writer.constraint_style, dev)

        # Calibrated slots [24:32]:
        # rhythm[24:32] = [slant_deg/15, log(aspect), (spacing-0.30)/0.30,
        #                  baseline_slope_deg/10, baseline_jitter/0.15,
        #                  (swr-0.06)/0.04, 2*neatness-1, size_cv/0.25]
        # constraint_style[24:32] = [spacing, aspect, neatness, slope, jitter, size_cv, slant, swr]
        r_bio = rhythm[BIOMETRIC_SLOT_OFFSET : BIOMETRIC_SLOT_OFFSET + 8]
        c_bio_raw = cstyle[BIOMETRIC_SLOT_OFFSET : BIOMETRIC_SLOT_OFFSET + 8]
        # Unpermute constraint_style biometric slots to match rhythm order
        c_bio = torch.stack(
            [
                c_bio_raw[6],
                c_bio_raw[1],
                c_bio_raw[0],
                c_bio_raw[3],
                c_bio_raw[4],
                c_bio_raw[7],
                c_bio_raw[2],
                c_bio_raw[5],
            ],
            dim=0,
        )

        # Agreement gate: detects populated calibrated slots vs zero/random uncalibrated vectors
        r_norm = torch.sqrt((r_bio * r_bio).sum() + 1e-8)
        c_norm = torch.sqrt((c_bio * c_bio).sum() + 1e-8)
        cos_agree = ((r_bio * c_bio).sum() / (r_norm * c_norm)).clamp(0.0, 1.0)
        slot_energy = torch.tanh(12.0 * (r_norm + c_norm))
        slot_gate = (cos_agree.pow(2) * slot_energy).clamp(0.0, 1.0)

        bio_avg = 0.5 * (r_bio + c_bio) * slot_gate
        slant_deg = (bio_avg[0] * 15.0).clamp(-14.0, 14.0)
        aspect_ratio = torch.exp(bio_avg[1].clamp(-0.22, 0.22))
        spacing_ratio = (0.30 + bio_avg[2] * 0.30).clamp(0.10, 0.70)
        baseline_slope_deg = (bio_avg[3] * 10.0).clamp(-4.5, 4.5)
        baseline_jitter = (bio_avg[4] * 0.15).clamp(0.0, 0.22)
        neatness = (0.5 + 0.5 * bio_avg[6]).clamp(0.0, 1.0)

        # Blend exact physical metadata biometrics when supplied (e.g. live photo enrollment)
        meta = writer.metadata if isinstance(writer.metadata, dict) else {}
        mb = meta.get("biometrics")
        if isinstance(mb, dict) and mb:
            ev_gate = float(mb.get("evidence_gate", 1.0))
            if "n_valid" in mb and "evidence_gate" not in mb:
                ev_gate = 1.0 - math.exp(-0.25 * max(float(mb["n_valid"]), 0.0))
            ev_gate = max(0.0, min(ev_gate, 1.0))
            if ev_gate > 0.0:
                if "slant_deg" in mb:
                    slant_deg = slant_deg * (1.0 - ev_gate) + ev_gate * max(
                        -14.0, min(14.0, float(mb["slant_deg"]))
                    )
                if "aspect_ratio" in mb:
                    aspect_ratio = aspect_ratio * (1.0 - ev_gate) + ev_gate * max(
                        0.80, min(1.25, float(mb["aspect_ratio"]))
                    )
                if "spacing_ratio" in mb:
                    spacing_ratio = spacing_ratio * (1.0 - ev_gate) + ev_gate * max(
                        0.10, min(0.70, float(mb["spacing_ratio"]))
                    )
                if "baseline_slope_deg" in mb:
                    baseline_slope_deg = baseline_slope_deg * (1.0 - ev_gate) + ev_gate * max(
                        -4.5, min(4.5, float(mb["baseline_slope_deg"]))
                    )
                if "baseline_jitter" in mb:
                    baseline_jitter = baseline_jitter * (1.0 - ev_gate) + ev_gate * max(
                        0.0, min(0.22, float(mb["baseline_jitter"]))
                    )
                neat_val = mb.get("neatness", mb.get("neatness_index", mb.get("neatness_score")))
                if neat_val is not None:
                    neatness = neatness * (1.0 - ev_gate) + ev_gate * max(
                        0.0, min(1.0, float(neat_val))
                    )

        # Learned bounded residual refinement over full [rhythm(32), constraint_style(32)]
        raw_feat = torch.cat([rhythm, cstyle], dim=0).to(
            device=dev, dtype=next(self.parameters()).dtype
        )
        delta = self.mlp(raw_feat).float()
        slant_rad = (slant_deg * (math.pi / 180.0) + 0.08 * torch.tanh(delta[0])).clamp(
            -0.25, 0.25
        )
        aspect_x = (torch.sqrt(aspect_ratio.clamp(0.75, 1.35)) * torch.exp(0.06 * torch.tanh(delta[1]))).clamp(
            0.82, 1.22
        )
        aspect_y = (1.0 / aspect_x).clamp(0.84, 1.20)
        spacing_shift = ((spacing_ratio - 0.30) + 0.08 * torch.tanh(delta[2])).clamp(-0.18, 0.36)
        slope_rad = (baseline_slope_deg * (math.pi / 180.0) + 0.02 * torch.tanh(delta[3])).clamp(
            -0.08, 0.08
        )
        jitter = (baseline_jitter + 0.05 * torch.tanh(delta[4])).clamp(0.0, 0.24)
        neat_out = (neatness + 0.15 * torch.tanh(delta[5])).clamp(0.0, 1.0)

        return {
            "slant_rad": slant_rad,
            "aspect_x": aspect_x,
            "aspect_y": aspect_y,
            "spacing_shift": spacing_shift,
            "slope_rad": slope_rad,
            "baseline_jitter": jitter,
            "neatness": neat_out,
            "slot_gate": slot_gate,
        }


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
        # Phase 3 Biometric Style & Spacing Bridge (~4.6K params, strict=False compatible)
        self.biometric_bridge = MotorFlowBiometricBridge()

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
            "biometric_bridge": _n(self.biometric_bridge),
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
        *,
        neatness: float = 0.5,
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
        target_curs = float(np.clip(((1.0 - float(neatness)) ** 2) * 0.85, 0.0, 0.85))
        has_curs_vec = hasattr(self.stroke_bank, "get_cursiveness_vector")
        has_aes_vec = hasattr(self.stroke_bank, "get_aesthetic_vector")

        for nid in mandatory:
            nt = int(graph.node_type[nid])
            box = graph.box_xyxy_mm[nid]
            w = max(float(box[2] - box[0]), 0.5)
            h = max(float(box[3] - box[1]), 0.5)

            # Contextual writer- and neatness-matched variant selection
            with torch.no_grad():
                n_emb = node_embeddings[0, nid]
                v_logits = self.variant_scorer(torch.cat([n_emb, w0], dim=-1)).float()
                if nt == int(NodeType.GLYPH):
                    ch = graph.content_of(nid).strip()
                    if has_curs_vec and ch:
                        c_vec = np.asarray(
                            self.stroke_bank.get_cursiveness_vector(ch, v_logits.shape[-1]),
                            dtype=np.float32,
                        )
                        c_t = torch.from_numpy(c_vec).to(device=v_logits.device)
                        v_logits = v_logits - 4.0 * (c_t - target_curs).abs()
                        if neatness >= 0.35:
                            too_curs = c_t > (target_curs + 0.22)
                            if not bool(too_curs.all().item()):
                                v_logits = v_logits.masked_fill(too_curs, -1e4)
                    elif neatness >= 0.50:
                        # Clean canonical preference when stroke_bank has no cursiveness API
                        v_logits[0] = v_logits[0] + 2.0 * (float(neatness) - 0.45)
                    if has_aes_vec and ch:
                        a_vec = np.asarray(
                            self.stroke_bank.get_aesthetic_vector(ch, v_logits.shape[-1]),
                            dtype=np.float32,
                        )
                        a_t = torch.from_numpy(a_vec).to(device=v_logits.device)
                        v_logits = v_logits + 2.8 * (a_t - 0.5) - 3.0 * torch.clamp(0.45 - a_t, min=0.0)
                v_probs = torch.softmax(v_logits, dim=-1).cpu().numpy()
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
                int(NodeType.FRACTION),
            ) or graph.has_flag(nid, ConstraintFlag.LOCK_ANCHOR) or graph.has_flag(
                nid, ConstraintFlag.TEMPLATE_LOCKED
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

    @staticmethod
    def _is_prose_line_glyph(graph: DocumentGraph, nid: int) -> bool:
        """True only for non-locked prose GLYPH nodes inside a LINE (never TABLE/CELL/PLOT/MATH)."""
        if int(graph.node_type[nid]) != int(NodeType.GLYPH):
            return False
        if (
            graph.has_flag(nid, ConstraintFlag.LOCK_ANCHOR)
            or graph.has_flag(nid, ConstraintFlag.LOCK_BOX)
            or graph.has_flag(nid, ConstraintFlag.TEMPLATE_LOCKED)
            or graph.has_flag(nid, ConstraintFlag.PRESERVE_NUMERIC)
        ):
            return False
        forbidden = {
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
        cur = int(graph.parent_id[nid])
        in_line = False
        depth = 0
        while 0 <= cur < graph.num_nodes and depth < 6:
            pnt = int(graph.node_type[cur])
            if pnt in forbidden:
                return False
            if pnt == int(NodeType.LINE):
                in_line = True
            cur = int(graph.parent_id[cur])
            depth += 1
        return in_line

    def _apply_biometric_style_np(
        self,
        bez_mm: np.ndarray,
        node_ids: np.ndarray,
        ops: np.ndarray,
        is_precision: np.ndarray,
        graph: DocumentGraph,
        bio: Dict[str, torch.Tensor],
        *,
        casualness: float,
        seed: int,
    ) -> np.ndarray:
        """Apply physiological slant shear, aspect scaling, prose spacing, and AR(1) wander.

        Strictly preserves zero displacement on locked plot/axis/tick/curve/rule/table anchors.
        """
        out = bez_mm.copy()
        num_seg = out.shape[0]
        if num_seg == 0:
            return out

        cas = max(0.0, float(casualness))
        slant_rad = float(bio["slant_rad"].item())
        tan_slant = math.tan(slant_rad)
        aspect_x = float(bio["aspect_x"].item())
        aspect_y = float(bio["aspect_y"].item())
        spacing_shift = float(bio["spacing_shift"].item())
        slope_rad = float(bio["slope_rad"].item())
        base_jitter = float(bio["baseline_jitter"].item())

        # Group prose LINE glyphs in reading order for organic AR(1) baseline wander & airy spacing
        line_groups: Dict[int, List[int]] = {}
        seen_prose: set[int] = set()
        for i in range(num_seg):
            if is_precision[i] or ops[i] in (int(Operation.LIFT), int(Operation.AIR_MOVE)):
                continue
            nid = int(node_ids[i])
            if nid not in seen_prose and self._is_prose_line_glyph(graph, nid):
                seen_prose.add(nid)
                pid = int(graph.parent_id[nid])
                line_groups.setdefault(pid, []).append(nid)

        rng = np.random.default_rng((int(seed) + 9187) & 0xFFFFFFFF)
        node_dx: Dict[int, float] = {}
        node_dy: Dict[int, float] = {}
        page_w = float(graph.metadata.get("page_width_mm", 210.0)) if isinstance(graph.metadata, dict) else 210.0
        margin_r = page_w - 14.0

        for lid, nids in line_groups.items():
            nids.sort(key=lambda n: float(graph.box_xyxy_mm[n][0]))
            if not nids:
                continue
            x_anchor = float(graph.box_xyxy_mm[nids[0]][0])
            line_box = graph.box_xyxy_mm[lid] if 0 <= lid < graph.num_nodes else graph.box_xyxy_mm[nids[0]]
            max_x_allowed = min(float(line_box[2]), margin_r)
            # Compute bounded airy/tight spacing scale along this line without overflowing right margin
            orig_span = max(float(graph.box_xyxy_mm[nids[-1]][2]) - x_anchor, 1.0)
            avail_span = max(max_x_allowed - x_anchor, orig_span)
            desired_scale = 1.0 + 0.35 * spacing_shift
            safe_scale = min(desired_scale, avail_span / orig_span)
            safe_scale = float(np.clip(safe_scale, 0.88, 1.20))

            ar_y = 0.0
            rho = 0.72
            sigma_y = min(max(base_jitter, 0.025) * 1.4, 0.35) * cas
            for nid in nids:
                b = graph.box_xyxy_mm[nid]
                cx = 0.5 * float(b[0] + b[2])
                bh = max(float(b[3] - b[1]), 1.0)
                ar_y = rho * ar_y + math.sqrt(max(1.0 - rho * rho, 1e-4)) * float(rng.normal(0.0, sigma_y))
                slope_y = math.tan(slope_rad) * (cx - x_anchor) * 0.35
                # Keep vertical shift gently bounded inside line pitch
                dy = float(np.clip(ar_y + slope_y, -0.14 * bh, 0.14 * bh))
                dx = (cx - x_anchor) * (safe_scale - 1.0)
                node_dx[nid] = dx
                node_dy[nid] = dy

        for i in range(num_seg):
            if is_precision[i] or ops[i] in (int(Operation.LIFT), int(Operation.AIR_MOVE)):
                continue
            nid = int(node_ids[i])
            b = graph.box_xyxy_mm[nid]
            cx = 0.5 * float(b[0] + b[2])
            cy = 0.5 * float(b[1] + b[3])
            bw = max(float(b[2] - b[0]), 0.5)
            bh = max(float(b[3] - b[1]), 0.5)

            # Avoid distorting tiny punctuation dots
            if min(bw, bh) < 2.2 or ops[i] == int(Operation.DOT):
                dx = node_dx.get(nid, 0.0)
                dy = node_dy.get(nid, 0.0)
                out[i, :, 0] += dx
                out[i, :, 1] += dy
                continue

            # Physiological aspect + slant shear (-tan(slant_rad) in +Y-down coords)
            rel_x = (out[i, :, 0] - cx) * aspect_x
            rel_y = (out[i, :, 1] - cy) * aspect_y
            # Clamp slant/aspect contribution conservatively inside structured cells/math
            is_prose = nid in node_dx
            shear_gain = 1.0 if is_prose else 0.55
            sh_x = rel_x - (tan_slant * shear_gain) * rel_y
            out[i, :, 0] = cx + sh_x + node_dx.get(nid, 0.0)
            out[i, :, 1] = cy + rel_y + node_dy.get(nid, 0.0)

        return out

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
        casualness: float = 1.0,
        imperfections: Optional[Dict[str, float]] = None,
    ) -> MotorIR:
        """Generate a Contract-v1.0-compliant MotorIR via 4-8 step Rectified Flow ODE sampling."""
        was_training = self.training
        self.eval()
        try:
            ode_steps = int(steps if steps is not None else self.config.default_steps)
            ode_solver = str(solver if solver is not None else self.config.default_solver)
            imp = imperfections or {}
            cas = max(0.0, float(casualness))

            graph_enc = self.graph_encoder(graph)
            writer_vec = self._encode_writer_vec(writer)[:1]  # [1, d_writer]
            bio = self.biometric_bridge.decode(writer, device=writer_vec.device)

            plan = self._build_anchor_plan(
                graph=graph,
                node_embeddings=graph_enc.node_embeddings,
                writer_vec=writer_vec,
                seed=seed,
                neatness=float(bio["neatness"].item()),
            )
            num_seg = int(plan["num_segments"])
            if num_seg == 0:
                return MotorIR.empty(
                    metadata={
                        "source_provenance": "motorflow_v1",
                        "seed": int(seed),
                        "casualness": cas,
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
            res_scale = self.config.residual_scale * (1.0 + 0.5 * wobble) * cas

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

            # 3b. Phase 3 Biometric Style & Spacing Transform (slant, aspect, airy spacing, AR(1))
            base_bez = self._apply_biometric_style_np(
                base_bez,
                node_ids,
                ops,
                is_precision,
                graph,
                bio,
                casualness=cas,
                seed=seed,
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
                        "source_provenance": "motorflow_v3",
                        "seed": int(seed),
                        "route": "motorflow",
                        "preset": self.config.preset,
                        "ode_steps": ode_steps,
                        "ode_solver": ode_solver,
                        "casualness": cas,
                        "biometric_slant_deg": float(bio["slant_rad"].item() * 180.0 / math.pi),
                        "biometric_neatness": float(bio["neatness"].item()),
                    }
                ),
            )

            # 4. Enforce exact geometric & physical contract invariants
            motor_ir = project_motor_ir_constraints(motor_ir, graph)
            return motor_ir
        finally:
            if was_training:
                self.train()

    def rollout_differentiable(
        self,
        graph: DocumentGraph,
        target_motor_ir: MotorIR,
        writer: WriterPosterior,
        *,
        ode_steps: int = 2,
        casualness: float = 1.0,
        seed: int = 42,
    ) -> Dict[str, torch.Tensor]:
        """Differentiable 2-step rectified-flow ODE rollout -> MotorVAE.decode -> physical mm Beziers.

        Used during Phase 3 training for leak-free frozen-Enrollment cycle-style loss
        (`l_cycle_style`) and amplified Human-vs-AI critic guidance (`l_human`), with
        live autograd gradients flowing directly into `FlowDiT`, `WriterConditioning`,
        `GraphEncoder`, and `MotorFlowBiometricBridge`.
        """
        param = next(self.flow_dit.parameters())
        device = param.device
        dtype = param.dtype
        num_seg = int(target_motor_ir.num_segments)
        if num_seg == 0:
            return {
                "bezier_mm": torch.zeros((0, 4, 2), device=device, dtype=torch.float32),
                "pressure": torch.zeros((0, 4), device=device, dtype=torch.float32),
                "operation": torch.zeros((0,), device=device, dtype=torch.long),
                "node_id": torch.zeros((0,), device=device, dtype=torch.long),
                "stroke_id": torch.zeros((0,), device=device, dtype=torch.long),
            }

        graph_enc = self.graph_encoder(graph)
        writer_vec = self._encode_writer_vec(writer)[:1]
        bio = self.biometric_bridge.decode(writer, device=device)

        stride = self.config.vae.block_stride
        num_blocks = (num_seg + stride - 1) // stride
        steps = max(1, int(ode_steps))

        cpu_gen = torch.Generator(device="cpu").manual_seed((int(seed) + 5151) & 0xFFFFFFFFFFFFFFFF)
        z = torch.randn(
            (1, num_blocks, self.config.vae.d_latent),
            generator=cpu_gen,
            dtype=torch.float32,
        ).to(device=device, dtype=dtype)

        ts = build_time_schedule(steps, schedule="uniform", device=device)
        for i in range(steps):
            t0 = ts[i]
            t1 = ts[i + 1]
            dt = (t1 - t0).to(dtype=dtype)
            v = self.flow_dit(
                z_t=z,
                t=t0.expand(1).to(dtype=dtype),
                graph_tokens=graph_enc.node_embeddings,
                writer_cond=writer_vec,
                graph_mask=graph_enc.node_mask,
            )
            z = z + dt * v

        decoded = self.motor_vae.decode(z, target_seq_len=num_seg, anchor_mode=True)
        bez_delta = decoded["bezier_local"][0].float()  # [S, 4, 2]
        press_pred = decoded["pressure"][0].float()  # [S, 4]

        # Build differentiable anchor chords + biometric slant/aspect transform aligned to target segments
        nid_t = torch.from_numpy(target_motor_ir.node_id.astype(np.int64)).to(device=device).clamp(
            0, max(graph.num_nodes - 1, 0)
        )
        op_t = torch.from_numpy(target_motor_ir.operation.astype(np.int64)).to(device=device)
        boxes_t = torch.from_numpy(graph.box_xyxy_mm.astype(np.float32)).to(device=device)[nid_t]
        x0, y0, x1, y1 = boxes_t.unbind(dim=-1)
        bw = (x1 - x0).clamp(min=0.5)
        bh = (y1 - y0).clamp(min=0.5)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)

        # Clean linear chord anchor from target endpoints so gradients focus on writer style & residual curve
        tgt_bez = torch.from_numpy(target_motor_ir.bezier_mm.astype(np.float32)).to(device=device)
        p0 = tgt_bez[:, 0, :]
        p3 = tgt_bez[:, 3, :]
        base_bez = torch.stack(
            [p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3], dim=1
        )

        cas = max(0.0, float(casualness))
        scale_x = bw.clamp(max=12.0) * (self.config.residual_scale * cas)
        scale_y = bh.clamp(max=12.0) * (self.config.residual_scale * cas)
        scale_xy = torch.stack([scale_x, scale_y], dim=-1).unsqueeze(1)  # [S, 1, 2]

        is_air = (op_t == int(Operation.AIR_MOVE)) | (op_t == int(Operation.LIFT))
        contact_f = (~is_air).float().view(num_seg, 1, 1)
        pred_bez = base_bez + bez_delta * scale_xy * contact_f

        # Apply differentiable biometric aspect + slant shear around each node center
        rel_x = (pred_bez[:, :, 0] - cx.unsqueeze(1)) * bio["aspect_x"]
        rel_y = (pred_bez[:, :, 1] - cy.unsqueeze(1)) * bio["aspect_y"]
        sh_x = rel_x - torch.tan(bio["slant_rad"]) * rel_y
        styled_bez = torch.stack([cx.unsqueeze(1) + sh_x, cy.unsqueeze(1) + rel_y], dim=-1)
        pred_bez = torch.where(is_air.view(num_seg, 1, 1), base_bez, styled_bez)

        pred_press = torch.where(
            is_air.unsqueeze(-1), torch.zeros_like(press_pred), press_pred.clamp(0.05, 1.0)
        )
        sid_t = torch.from_numpy(target_motor_ir.stroke_id.astype(np.int64)).to(device=device)
        return {
            "bezier_mm": pred_bez,
            "pressure": pred_press,
            "operation": op_t,
            "node_id": nid_t,
            "stroke_id": sid_t,
        }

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
