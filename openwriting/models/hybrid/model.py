"""Route C+A Consensus Architecture — MotorHybridModel.

Combines Route C (`MotorFieldModel`, topology-guaranteed readable base trajectories)
with a compact (~20M full) Constrained Residual Rectified Flow Transformer
(`ResidualFlowDiT`):

    X = T_theta(G_{c,k}, z_w, h) + P_G * delta_phi(G, z_w, h, eps)

Exposes the exact Frozen Contract v1.0 public API:
    model.generate(graph: DocumentGraph, writer: WriterPosterior, seed: int = 42, ...) -> MotorIR
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts.document_graph import DocumentGraph
from openwriting.contracts.motor_ir import (
    MotorIR,
    Observation,
    Operation,
)
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.models.motorfield.model import (
    MotorFieldConfig,
    MotorFieldModel,
    _make_seeded_generator,
)
from openwriting.models.motorflow.sampler import (
    build_time_schedule,
    enforce_physical_dynamics,
    project_motor_ir_constraints,
)
from openwriting.models.shared.stroke_bank import StrokeBank, classify_gesture_family

from .residual_flow import (
    RESIDUAL_DIM,
    ResidualFlowConfig,
    ResidualFlowDiT,
    apply_bounded_c0_residual,
    apply_bounded_c0_residual_torch,
    build_base_segment_context,
    compute_segment_safety_and_scale,
    extract_bounded_target_residual,
    split_segments_into_chunks,
)


@dataclass
class MotorHybridConfig:
    """Configuration for MotorHybridModel (Route C MotorField + ResidualFlowDiT)."""

    preset: str = "full"
    motorfield: MotorFieldConfig = field(
        default_factory=lambda: MotorFieldConfig.from_preset("full")
    )
    residual_flow: ResidualFlowConfig = field(
        default_factory=lambda: ResidualFlowConfig.from_preset("full")
    )
    default_ode_steps: int = 4
    default_solver: str = "heun"
    default_cfg_scale: float = 1.5
    default_residual_scale: float = 1.0
    freeze_backbone: bool = True

    @classmethod
    def tiny(cls) -> "MotorHybridConfig":
        mf = MotorFieldConfig.from_preset("tiny")
        rf = ResidualFlowConfig.tiny(d_graph=mf.graph_encoder.d_model)
        return cls(
            preset="tiny",
            motorfield=mf,
            residual_flow=rf,
            default_ode_steps=4,
            default_solver="heun",
            default_cfg_scale=1.5,
            default_residual_scale=1.0,
            freeze_backbone=True,
        )

    @classmethod
    def full(cls) -> "MotorHybridConfig":
        mf = MotorFieldConfig.from_preset("full")
        rf = ResidualFlowConfig.full(d_graph=mf.graph_encoder.d_model)
        return cls(
            preset="full",
            motorfield=mf,
            residual_flow=rf,
            default_ode_steps=4,
            default_solver="heun",
            default_cfg_scale=1.5,
            default_residual_scale=1.0,
            freeze_backbone=True,
        )

    @classmethod
    def from_preset(cls, preset: str = "full") -> "MotorHybridConfig":
        if preset == "tiny":
            return cls.tiny()
        if preset == "full":
            return cls.full()
        raise ValueError(f"Unknown MotorHybridConfig preset: {preset!r}")


def _extract_state_dict_flexible(ckpt: Any) -> Dict[str, torch.Tensor]:
    if isinstance(ckpt, dict):
        for key in ("model_state_dict", "model", "state_dict"):
            sub = ckpt.get(key)
            if isinstance(sub, dict) and any(isinstance(v, torch.Tensor) for v in sub.values()):
                return {str(k): v for k, v in sub.items() if isinstance(v, torch.Tensor)}
        if any(isinstance(v, torch.Tensor) for v in ckpt.values()):
            return {str(k): v for k, v in ckpt.items() if isinstance(v, torch.Tensor)}
    raise ValueError("Unsupported checkpoint structure: no tensor state_dict found.")


def _build_local_graph_slice(
    graph: DocumentGraph,
    node_ids_in_chunk: np.ndarray,
) -> List[int]:
    """Return compact sorted list of local graph context node indices for one segment chunk."""
    seen: set[int] = set()
    ctx: List[int] = []
    for raw_nid in node_ids_in_chunk.tolist():
        cur = int(raw_nid)
        depth = 0
        while 0 <= cur < graph.num_nodes and cur not in seen and depth < 3:
            seen.add(cur)
            ctx.append(cur)
            cur = int(graph.parent_id[cur])
            depth += 1
    if not ctx and graph.num_nodes > 0:
        ctx.append(0)
    return sorted(ctx)


def _classify_gesture_families_mm(
    graph: DocumentGraph,
    bezier_mm: np.ndarray,
    node_id: np.ndarray,
) -> np.ndarray:
    """Classify each segment into one of 96 gesture families in local normalized node coords."""
    n_seg = bezier_mm.shape[0]
    gf = np.zeros((n_seg,), dtype=np.int64)
    for i in range(n_seg):
        nid = int(node_id[i])
        if 0 <= nid < graph.num_nodes:
            box = graph.box_xyxy_mm[nid]
            x0, y0 = float(box[0]), float(box[1])
            bw = max(float(box[2] - box[0]), 0.5)
            bh = max(float(box[3] - box[1]), 0.5)
        else:
            x0, y0, bw, bh = 0.0, 0.0, 5.0, 5.0
        norm = np.empty((4, 2), dtype=np.float32)
        norm[:, 0] = (bezier_mm[i, :, 0] - x0) / bw
        norm[:, 1] = (bezier_mm[i, :, 1] - y0) / bh
        gf[i] = classify_gesture_family(norm)
    return gf


class MotorHybridModel(nn.Module):
    """Route C+A consensus generator: MotorField backbone + Constrained ResidualFlowDiT."""

    def __init__(
        self,
        config: Optional[MotorHybridConfig] = None,
        stroke_bank: Optional[StrokeBank] = None,
    ) -> None:
        super().__init__()
        self.config = config or MotorHybridConfig.full()
        self.config.residual_flow.d_graph = self.config.motorfield.graph_encoder.d_model

        self.backbone = MotorFieldModel(self.config.motorfield, stroke_bank=stroke_bank)
        self.residual_flow = ResidualFlowDiT(self.config.residual_flow)
        if self.config.freeze_backbone:
            self.set_backbone_trainable(False)

    @classmethod
    def from_preset(
        cls,
        preset: str = "full",
        *,
        stroke_bank: Optional[StrokeBank] = None,
        freeze_backbone: bool = True,
    ) -> "MotorHybridModel":
        cfg = MotorHybridConfig.from_preset(preset)
        cfg.freeze_backbone = bool(freeze_backbone)
        return cls(cfg, stroke_bank=stroke_bank)

    @property
    def stroke_bank(self) -> StrokeBank:
        return self.backbone.stroke_bank

    @stroke_bank.setter
    def stroke_bank(self, bank: StrokeBank) -> None:
        self.backbone.stroke_bank = bank

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze the MotorField backbone parameters."""
        self.config.freeze_backbone = not bool(trainable)
        for p in self.backbone.parameters():
            p.requires_grad_(bool(trainable))

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Enable/disable activation checkpointing on ResidualFlowDiT for low VRAM."""
        self.residual_flow.gradient_checkpointing = bool(enabled)

    def load_motorfield_checkpoint(
        self,
        ckpt_path: str | Path,
        *,
        map_location: str | torch.device = "cpu",
        strict: bool = False,
    ) -> Tuple[List[str], List[str]]:
        """Load trained Route C MotorField weights into `self.backbone` cleanly."""
        raw = torch.load(Path(ckpt_path), map_location=map_location, weights_only=False)
        sd = _extract_state_dict_flexible(raw)
        # Support both direct MotorField checkpoints and MotorHybrid checkpoints
        if any(k.startswith("backbone.") for k in sd):
            sd = {k[len("backbone.") :]: v for k, v in sd.items() if k.startswith("backbone.")}
        res = self.backbone.load_state_dict(sd, strict=strict)
        return list(res.missing_keys), list(res.unexpected_keys)

    def load_stroke_bank(self, path: str | Path) -> int:
        """Load real dataset StrokeBank cache (`stroke_bank_real.npz`) into backbone."""
        stats = self.backbone.stroke_bank.load_cache(Path(path))
        if isinstance(stats, dict):
            return int(
                stats.get("real_cluster_variants")
                or stats.get("builtin_and_canonical_chars")
                or sum(int(v) for v in stats.values() if isinstance(v, (int, float)))
            )
        return int(stats)

    def parameter_breakdown(self) -> Dict[str, int]:
        """Return exact parameter counts for backbone, residual_flow, total, and trainable."""
        bb = sum(p.numel() for p in self.backbone.parameters())
        rf = self.residual_flow.count_parameters()
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "backbone": bb,
            "residual_flow": rf,
            "total": bb + rf,
            "trainable": trainable,
        }

    def count_parameters(self) -> Dict[str, int]:
        """Alias matching MotorFlowModel / MotorCodeModel parameter reporting API."""
        return self.parameter_breakdown()

    @torch.no_grad()
    def _sample_residual_ode(
        self,
        graph: DocumentGraph,
        graph_node_emb: torch.Tensor,
        base_ctx: np.ndarray,
        node_id: np.ndarray,
        stroke_id: np.ndarray,
        operation: np.ndarray,
        gesture_family: np.ndarray,
        writer: WriterPosterior,
        *,
        seed: int,
        ode_steps: int,
        solver: str,
        cfg_scale: float,
    ) -> np.ndarray:
        """Run batched chunked 4-8 step Euler/Heun Rectified Flow ODE on ResidualFlowDiT."""
        n_seg = len(node_id)
        if n_seg == 0:
            return np.zeros((0, RESIDUAL_DIM), dtype=np.float32)

        param = next(self.residual_flow.parameters())
        device = param.device
        dtype = param.dtype

        chunks = split_segments_into_chunks(
            node_id, stroke_id, max_chunk_segs=self.config.residual_flow.max_chunk_segs
        )
        num_c = len(chunks)
        max_l = max(e - s for s, e in chunks)
        d_g = int(graph_node_emb.shape[-1])

        # Build local graph context slice per chunk so cross-attn stays O(L * G_local)
        ctx_lists = [_build_local_graph_slice(graph, node_id[s:e]) for s, e in chunks]
        max_g = max(len(c) for c in ctx_lists)

        ctx_t = torch.zeros((num_c, max_l, base_ctx.shape[-1]), device=device, dtype=dtype)
        op_t = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        gf_t = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        seg_node_emb_t = torch.zeros((num_c, max_l, d_g), device=device, dtype=dtype)
        seg_mask_t = torch.zeros((num_c, max_l), device=device, dtype=torch.bool)
        g_ctx_t = torch.zeros((num_c, max_g, d_g), device=device, dtype=dtype)
        g_mask_t = torch.zeros((num_c, max_g), device=device, dtype=torch.bool)

        base_ctx_full = torch.from_numpy(base_ctx).to(device=device, dtype=dtype)
        op_full = torch.from_numpy(operation.astype(np.int64)).to(device=device)
        gf_full = torch.from_numpy(gesture_family.astype(np.int64)).to(device=device)
        nid_full = torch.from_numpy(node_id.astype(np.int64)).to(device=device).clamp(
            0, max(graph.num_nodes - 1, 0)
        )
        g_nodes = graph_node_emb[0].to(device=device, dtype=dtype)

        for ci, ((s, e), c_nodes) in enumerate(zip(chunks, ctx_lists)):
            ln = e - s
            ctx_t[ci, :ln] = base_ctx_full[s:e]
            op_t[ci, :ln] = op_full[s:e]
            gf_t[ci, :ln] = gf_full[s:e]
            seg_node_emb_t[ci, :ln] = g_nodes.index_select(0, nid_full[s:e])
            seg_mask_t[ci, :ln] = True

            c_idx = torch.tensor(c_nodes, dtype=torch.long, device=device)
            g_ctx_t[ci, : len(c_nodes)] = g_nodes.index_select(0, c_idx)
            g_mask_t[ci, : len(c_nodes)] = True

        writer_vec, gesture_tokens, _ = self.residual_flow.encode_writer(
            writer, device=device, dtype=dtype
        )
        writer_vec = writer_vec[:1]
        gesture_tokens = gesture_tokens[:1]

        # Deterministic CPU-seeded noise for strict cross-device reproducibility
        cpu_gen = torch.Generator(device="cpu").manual_seed((int(seed) + 1337) & 0xFFFFFFFFFFFFFFFF)
        z = torch.randn(
            (num_c, max_l, RESIDUAL_DIM), generator=cpu_gen, dtype=torch.float32
        ).to(device=device, dtype=dtype)
        z = z * seg_mask_t.unsqueeze(-1).to(dtype=dtype)

        ts = build_time_schedule(ode_steps, schedule="uniform", device=device)

        def _velocity(z_curr: torch.Tensor, t_scalar: torch.Tensor) -> torch.Tensor:
            t_batch = t_scalar.expand(num_c).to(dtype=dtype)
            v_cond = self.residual_flow(
                z_t=z_curr,
                t=t_batch,
                base_ctx=ctx_t,
                operation=op_t,
                gesture_family=gf_t,
                seg_node_emb=seg_node_emb_t,
                graph_tokens=g_ctx_t,
                writer_vec=writer_vec,
                gesture_tokens=gesture_tokens,
                seg_mask=seg_mask_t,
                graph_mask=g_mask_t,
            )
            if cfg_scale != 1.0:
                v_uncond = self.residual_flow(
                    z_t=z_curr,
                    t=t_batch,
                    base_ctx=ctx_t,
                    operation=op_t,
                    gesture_family=gf_t,
                    seg_node_emb=seg_node_emb_t,
                    graph_tokens=g_ctx_t,
                    writer_vec=None,
                    gesture_tokens=None,
                    seg_mask=seg_mask_t,
                    graph_mask=g_mask_t,
                )
                return v_uncond + float(cfg_scale) * (v_cond - v_uncond)
            return v_cond

        for step_i in range(ode_steps):
            t0 = ts[step_i]
            t1 = ts[step_i + 1]
            dt = (t1 - t0).to(dtype=dtype)
            v0 = _velocity(z, t0)
            if solver == "euler" or ode_steps == 1:
                z = z + dt * v0
            else:
                z_pred = z + dt * v0
                v1 = _velocity(z_pred, t1)
                z = z + 0.5 * dt * (v0 + v1)
            z = z * seg_mask_t.unsqueeze(-1).to(dtype=dtype)

        # Unpack batched chunks back into [S, RESIDUAL_DIM]
        z_cpu = z.detach().float().cpu().numpy()
        out = np.zeros((n_seg, RESIDUAL_DIM), dtype=np.float32)
        for ci, (s, e) in enumerate(chunks):
            out[s:e] = z_cpu[ci, : e - s]
        return out

    @torch.no_grad()
    def generate(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        seed: int = 42,
        *,
        ode_steps: Optional[int] = None,
        solver: Optional[str] = None,
        cfg_scale: Optional[float] = None,
        residual_scale: Optional[float] = None,
        casualness: float = 1.0,
        imperfections: Optional[Dict[str, Any]] = None,
    ) -> MotorIR:
        """Generate a Contract-v1.0-compliant MotorIR via X = T_theta + P_G * delta_phi.

        Guarantees all 9 Frozen Contract v1.0 invariants, C0-welded topology-safe
        residuals (<= 0.048 * glyph_size), natural human casualness modulation, and
        bit-exact fixed-seed determinism.
        """
        was_training = self.training
        self.eval()
        try:
            steps = self.config.default_ode_steps if ode_steps is None else int(ode_steps)
            slv = self.config.default_solver if solver is None else str(solver)
            cfg = self.config.default_cfg_scale if cfg_scale is None else float(cfg_scale)
            r_scale = (
                self.config.default_residual_scale
                if residual_scale is None
                else float(residual_scale)
            )
            cas = max(0.0, float(casualness))
            eff_scale = r_scale * cas

            # 1. Topology-guaranteed readable base trajectories X_base from MotorField
            # Forward `casualness` whenever backbone MotorFieldModel supports it
            bb_kwargs: Dict[str, Any] = {"seed": seed, "imperfections": imperfections}
            if "casualness" in inspect.signature(self.backbone.generate).parameters:
                bb_kwargs["casualness"] = cas
            base_ir = self.backbone.generate(graph, writer, **bb_kwargs)
            if base_ir.num_segments == 0:
                meta = dict(base_ir.metadata)
                meta.update(
                    {
                        "source_provenance": "motorhybrid_v1",
                        "route": "motorhybrid",
                        "preset": self.config.preset,
                        "seed": int(seed),
                        "residual_scale": r_scale,
                        "casualness": cas,
                    }
                )
                return MotorIR.empty(metadata=meta)

            glyph_size, safety_gate = compute_segment_safety_and_scale(
                graph, base_ir.node_id, base_ir.operation
            )

            if eff_scale > 0.0:
                graph_enc = self.backbone.graph_encoder(graph)
                base_ctx = build_base_segment_context(
                    graph,
                    base_ir.bezier_mm,
                    base_ir.node_id,
                    base_ir.stroke_id,
                    base_ir.operation,
                    safety_gate,
                )
                gesture_family = _classify_gesture_families_mm(
                    graph, base_ir.bezier_mm, base_ir.node_id
                )
                raw_res = self._sample_residual_ode(
                    graph=graph,
                    graph_node_emb=graph_enc.node_embeddings,
                    base_ctx=base_ctx,
                    node_id=base_ir.node_id,
                    stroke_id=base_ir.stroke_id,
                    operation=base_ir.operation,
                    gesture_family=gesture_family,
                    writer=writer,
                    seed=seed,
                    ode_steps=steps,
                    solver=slv,
                    cfg_scale=cfg,
                )
                new_bez, new_press, new_dur, res_stats = apply_bounded_c0_residual(
                    raw_residual=raw_res,
                    base_bezier_mm=base_ir.bezier_mm,
                    base_pressure=base_ir.pressure,
                    base_duration_ms=base_ir.duration_ms,
                    node_id=base_ir.node_id,
                    stroke_id=base_ir.stroke_id,
                    operation=base_ir.operation,
                    glyph_size_mm=glyph_size,
                    safety_gate=safety_gate,
                    max_residual_ratio=self.config.residual_flow.max_residual_ratio,
                    max_pressure_delta=self.config.residual_flow.max_pressure_delta,
                    max_log_dur_delta=self.config.residual_flow.max_log_dur_delta,
                    residual_scale=eff_scale,
                )
            else:
                new_bez = base_ir.bezier_mm.copy()
                new_press = base_ir.pressure.copy()
                new_dur = base_ir.duration_ms.copy()
                res_stats = {"max_ratio": 0.0, "mean_ratio": 0.0, "max_c0_gap_mm": 0.0}

            meta = dict(base_ir.metadata)
            meta.update(
                {
                    "source_provenance": "motorhybrid_v1",
                    "route": "motorhybrid",
                    "preset": self.config.preset,
                    "seed": int(seed),
                    "ode_steps": steps,
                    "solver": slv,
                    "cfg_scale": cfg,
                    "residual_scale": r_scale,
                    "casualness": cas,
                    "effective_residual_scale": eff_scale,
                    "max_residual_ratio": float(self.config.residual_flow.max_residual_ratio),
                    "residual_max_ratio": res_stats["max_ratio"],
                    "residual_mean_ratio": res_stats["mean_ratio"],
                    "residual_max_c0_gap_mm": res_stats["max_c0_gap_mm"],
                }
            )
            dur_clean, tw_clean, press_clean = enforce_physical_dynamics(
                new_dur, base_ir.time_warp, new_press, base_ir.operation
            )
            ir = MotorIR(
                node_id=base_ir.node_id.copy(),
                stroke_id=base_ir.stroke_id.copy(),
                operation=base_ir.operation.copy(),
                bezier_mm=new_bez,
                duration_ms=dur_clean,
                time_warp=tw_clean,
                pressure=press_clean,
                tilt_xy=base_ir.tilt_xy.copy(),
                nib_angle=base_ir.nib_angle.copy(),
                observation=base_ir.observation.copy(),
                confidence=base_ir.confidence.copy(),
                metadata=meta,
            )

            # 2. Geometric & physical constraint projection P_G (ironclad 9/9 invariants)
            ir = project_motor_ir_constraints(ir, graph)
            return ir
        finally:
            if was_training:
                self.train()

    def _compute_aligned_base_tensors(
        self,
        graph: DocumentGraph,
        target_motor_ir: MotorIR,
        writer: WriterPosterior,
        *,
        seed: int,
        require_grad: bool,
    ) -> Dict[str, Any]:
        """Compute backbone base predictions aligned 1-to-1 with target_motor_ir segments."""
        param = next(self.backbone.parameters())
        device = param.device
        dtype = param.dtype

        ctx_mgr = torch.enable_grad() if require_grad else torch.no_grad()
        with ctx_mgr:
            gen = _make_seeded_generator(seed, device)
            graph_enc = self.backbone.graph_encoder(graph)
            writer_cond = self.backbone.writer_conditioning(writer)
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
            ws_out = self.backbone.writing_state(graph_enc, writer_cond, generator=gen)

            tgt = target_motor_ir.to_torch(device=device)
            n_seg = int(target_motor_ir.num_segments)
            seg_node_idx = tgt["node_id"].long().clamp(0, max(graph.num_nodes - 1, 0))
            op_t = tgt["operation"].long()

            boxes = graph_enc.node_boxes_mm[0, seg_node_idx]
            x0, y0, x1, y1 = boxes.unbind(dim=-1)
            bw = (x1 - x0).clamp_min(0.5)
            bh = (y1 - y0).clamp_min(0.5)
            tgt_bez = tgt["bezier_mm"].to(dtype=dtype)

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

            canon_np = canon_bez.detach().float().cpu().numpy()
            gf_arr = np.array(
                [classify_gesture_family(canon_np[i]) for i in range(n_seg)], dtype=np.int64
            )
            gf_t = torch.from_numpy(gf_arr).to(device=device)
            comp_t = (tgt["stroke_id"].long() % 4).clamp(0, 15)
            is_mm_t = torch.zeros((n_seg,), dtype=torch.bool, device=device)

            deform_out = self.backbone.deformation_field(
                canon_bezier=canon_bez,
                operation=op_t,
                component_id=comp_t,
                gesture_family=gf_t,
                seg_node_idx=seg_node_idx,
                is_mm_space=is_mm_t,
                stroke_id=tgt["stroke_id"].long(),
                node_emb=graph_enc.node_embeddings,
                state_seq=ws_out.state_seq,
                policy=ws_out.policy,
                writer_cond=writer_cond,
                node_boxes_mm=graph_enc.node_boxes_mm,
                node_types=graph_enc.node_types,
                graph=graph,
                project_constraints=False,
            )
            dyn = self.backbone.dynamics_head(
                bezier_mm=deform_out.bezier_mm,
                operation=op_t,
                stroke_features=deform_out.stroke_features,
                state_seg=ws_out.state_seq[0, seg_node_idx],
                speed_scale=ws_out.policy.speed_scale[0, seg_node_idx],
                writer_cond=writer_cond,
                mode="generate",
            )

        return {
            "graph_enc": graph_enc,
            "base_bezier_mm": deform_out.bezier_mm.detach(),
            "base_pressure": dyn["pressure"].detach(),
            "base_duration_ms": dyn["duration_ms"].detach(),
            "gesture_family": gf_t,
            "tgt": tgt,
        }

    def rollout_differentiable_residual(
        self,
        graph: DocumentGraph,
        target_motor_ir: MotorIR,
        writer: WriterPosterior,
        *,
        ode_steps: int = 2,
        residual_scale: float = 1.0,
        casualness: float = 1.0,
        seed: int = 42,
        base_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Differentiable 2-step rectified-flow rollout -> C0-welded Bezier & pressure tensors.

        Designed for end-to-end differentiable Human-vs-AI authenticity critic
        supervision through GPU Tier-R0 line-strip rasterization, preserving live
        gradients directly into `self.residual_flow`.
        """
        param = next(self.residual_flow.parameters())
        device = param.device
        dtype = param.dtype

        if base_info is None:
            base_info = self._compute_aligned_base_tensors(
                graph, target_motor_ir, writer, seed=seed, require_grad=False
            )
        graph_enc = base_info["graph_enc"]
        tgt = base_info["tgt"]
        base_bez = base_info["base_bezier_mm"]
        base_press = base_info["base_pressure"]
        base_dur = base_info["base_duration_ms"]
        gf_t = base_info["gesture_family"]
        n_seg = int(target_motor_ir.num_segments)

        glyph_size_np, safety_gate_np = compute_segment_safety_and_scale(
            graph, target_motor_ir.node_id, target_motor_ir.operation
        )
        glyph_size_t = torch.from_numpy(glyph_size_np).to(device=device, dtype=torch.float32)
        safety_gate_t = torch.from_numpy(safety_gate_np).to(device=device, dtype=torch.float32)

        if n_seg == 0:
            return {
                "bezier_mm": base_bez,
                "pressure": base_press,
                "duration_ms": base_dur,
                "operation": tgt["operation"].long(),
                "node_id": tgt["node_id"].long(),
                "stroke_id": tgt["stroke_id"].long(),
                "raw_residual": torch.zeros((0, RESIDUAL_DIM), device=device, dtype=torch.float32),
            }

        base_bez_np = base_bez.detach().float().cpu().numpy()
        base_ctx_np = build_base_segment_context(
            graph,
            base_bez_np,
            target_motor_ir.node_id,
            target_motor_ir.stroke_id,
            target_motor_ir.operation,
            safety_gate_np,
        )
        chunks = split_segments_into_chunks(
            target_motor_ir.node_id,
            target_motor_ir.stroke_id,
            max_chunk_segs=self.config.residual_flow.max_chunk_segs,
        )
        num_c = len(chunks)
        max_l = max(e - s for s, e in chunks)
        d_g = int(graph_enc.node_embeddings.shape[-1])
        ctx_lists = [
            _build_local_graph_slice(graph, target_motor_ir.node_id[s:e]) for s, e in chunks
        ]
        max_g = max(len(c) for c in ctx_lists)

        ctx_t = torch.zeros((num_c, max_l, base_ctx_np.shape[-1]), device=device, dtype=dtype)
        op_t = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        gf_bat = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        seg_node_emb_t = torch.zeros((num_c, max_l, d_g), device=device, dtype=dtype)
        seg_mask_t = torch.zeros((num_c, max_l), device=device, dtype=torch.bool)
        g_ctx_t = torch.zeros((num_c, max_g, d_g), device=device, dtype=dtype)
        g_mask_t = torch.zeros((num_c, max_g), device=device, dtype=torch.bool)

        base_ctx_full = torch.from_numpy(base_ctx_np).to(device=device, dtype=dtype)
        op_full = tgt["operation"].long()
        nid_full = tgt["node_id"].long().clamp(0, max(graph.num_nodes - 1, 0))
        g_nodes = graph_enc.node_embeddings[0].detach().to(device=device, dtype=dtype)

        for ci, ((s, e), c_nodes) in enumerate(zip(chunks, ctx_lists)):
            ln = e - s
            ctx_t[ci, :ln] = base_ctx_full[s:e]
            op_t[ci, :ln] = op_full[s:e]
            gf_bat[ci, :ln] = gf_t[s:e]
            seg_node_emb_t[ci, :ln] = g_nodes.index_select(0, nid_full[s:e])
            seg_mask_t[ci, :ln] = True
            c_idx = torch.tensor(c_nodes, dtype=torch.long, device=device)
            g_ctx_t[ci, : len(c_nodes)] = g_nodes.index_select(0, c_idx)
            g_mask_t[ci, : len(c_nodes)] = True

        writer_vec, gesture_tokens, _ = self.residual_flow.encode_writer(
            writer, device=device, dtype=dtype
        )
        writer_vec = writer_vec[:1]
        gesture_tokens = gesture_tokens[:1]

        steps = max(1, int(ode_steps))
        cpu_gen = torch.Generator(device="cpu").manual_seed((int(seed) + 4242) & 0xFFFFFFFFFFFFFFFF)
        z = torch.randn(
            (num_c, max_l, RESIDUAL_DIM), generator=cpu_gen, dtype=torch.float32
        ).to(device=device, dtype=dtype)
        z = z * seg_mask_t.unsqueeze(-1).to(dtype=dtype)

        ts = build_time_schedule(steps, schedule="uniform", device=device)
        for step_i in range(steps):
            t0 = ts[step_i]
            t1 = ts[step_i + 1]
            dt = (t1 - t0).to(dtype=dtype)
            v = self.residual_flow(
                z_t=z,
                t=t0.expand(num_c).to(dtype=dtype),
                base_ctx=ctx_t,
                operation=op_t,
                gesture_family=gf_bat,
                seg_node_emb=seg_node_emb_t,
                graph_tokens=g_ctx_t,
                writer_vec=writer_vec,
                gesture_tokens=gesture_tokens,
                seg_mask=seg_mask_t,
                graph_mask=g_mask_t,
            )
            z = (z + dt * v) * seg_mask_t.unsqueeze(-1).to(dtype=dtype)

        # Unpack differentiable chunk tensors without breaking autograd
        parts = [z[ci, : e - s].float() for ci, (s, e) in enumerate(chunks)]
        raw_res = torch.cat(parts, dim=0)  # [S, RESIDUAL_DIM]

        eff_scale = max(0.0, float(residual_scale) * float(casualness))
        new_bez, new_press, new_dur = apply_bounded_c0_residual_torch(
            raw_residual=raw_res,
            base_bezier_mm=base_bez,
            base_pressure=base_press,
            base_duration_ms=base_dur,
            node_id=target_motor_ir.node_id,
            stroke_id=target_motor_ir.stroke_id,
            operation=target_motor_ir.operation,
            glyph_size_mm=glyph_size_t,
            safety_gate=safety_gate_t,
            max_residual_ratio=self.config.residual_flow.max_residual_ratio,
            max_pressure_delta=self.config.residual_flow.max_pressure_delta,
            max_log_dur_delta=self.config.residual_flow.max_log_dur_delta,
            residual_scale=eff_scale,
        )
        return {
            "bezier_mm": new_bez,
            "pressure": new_press,
            "duration_ms": new_dur,
            "operation": op_full,
            "node_id": nid_full,
            "stroke_id": tgt["stroke_id"].long(),
            "raw_residual": raw_res,
        }

    def compute_training_loss(
        self,
        graph: DocumentGraph,
        target_motor_ir: MotorIR,
        writer: WriterPosterior,
        *,
        seed: int = 42,
        cfg_drop_prob: float = 0.1,
        c0_weight: float = 0.15,
        var_weight: float = 0.05,
        repeat_var_weight: float = 0.25,
        train_backbone: bool = False,
        backbone_loss_weight: float = 0.25,
        return_base_info: bool = False,
    ) -> Dict[str, Any]:
        """Compute strictly Observation-masked Rectified Flow residual training loss.

        Trains `ResidualFlowDiT` on bounded smooth residuals `X_real - X_base`
        with strict `Observation == MEASURED` masking across geometry, pressure,
        and duration channels, C0 knot continuity, variance matching, and explicit
        two-draw real-human repeat-occurrence diversity loss (`l_repeat_var`).
        """
        param = next(self.residual_flow.parameters())
        device = param.device
        dtype = param.dtype

        n_seg = int(target_motor_ir.num_segments)
        zero = torch.zeros((), device=device, dtype=torch.float32)
        if n_seg == 0:
            out_empty: Dict[str, Any] = {
                "loss": zero.requires_grad_(True),
                "loss_flow_geom": zero,
                "loss_flow_press": zero,
                "loss_flow_dur": zero,
                "loss_c0_smooth": zero,
                "loss_var_match": zero,
                "loss_repeat_var": zero,
                "l_repeat_var": zero,
                "loss_backbone": zero,
            }
            if return_base_info:
                out_empty["base_info"] = None
            return out_empty

        # 1. Aligned base prediction X_base from MotorField backbone
        base_info = self._compute_aligned_base_tensors(
            graph, target_motor_ir, writer, seed=seed, require_grad=False
        )
        graph_enc = base_info["graph_enc"]
        tgt = base_info["tgt"]
        base_bez = base_info["base_bezier_mm"]
        base_press = base_info["base_pressure"]
        base_dur = base_info["base_duration_ms"]
        gf_t = base_info["gesture_family"]

        glyph_size_np, safety_gate_np = compute_segment_safety_and_scale(
            graph, target_motor_ir.node_id, target_motor_ir.operation
        )
        glyph_size_t = torch.from_numpy(glyph_size_np).to(device=device, dtype=torch.float32)
        safety_gate_t = torch.from_numpy(safety_gate_np).to(device=device, dtype=torch.float32)

        # 2. Extract bounded smooth target residuals R_target [S, 8]
        r_target = extract_bounded_target_residual(
            target_bezier_mm=tgt["bezier_mm"],
            base_bezier_mm=base_bez,
            target_pressure=tgt["pressure"],
            base_pressure=base_press,
            target_duration_ms=tgt["duration_ms"],
            base_duration_ms=base_dur,
            glyph_size_mm=glyph_size_t,
            safety_gate=safety_gate_t,
            max_residual_ratio=self.config.residual_flow.max_residual_ratio,
            max_pressure_delta=self.config.residual_flow.max_pressure_delta,
            max_log_dur_delta=self.config.residual_flow.max_log_dur_delta,
        )  # [S, 8] float32

        # 3. Build base geometric context and chunk if sequence exceeds max_chunk_segs
        base_bez_np = base_bez.detach().float().cpu().numpy()
        base_ctx_np = build_base_segment_context(
            graph,
            base_bez_np,
            target_motor_ir.node_id,
            target_motor_ir.stroke_id,
            target_motor_ir.operation,
            safety_gate_np,
        )
        chunks = split_segments_into_chunks(
            target_motor_ir.node_id,
            target_motor_ir.stroke_id,
            max_chunk_segs=self.config.residual_flow.max_chunk_segs,
        )
        num_c = len(chunks)
        max_l = max(e - s for s, e in chunks)
        d_g = int(graph_enc.node_embeddings.shape[-1])
        ctx_lists = [
            _build_local_graph_slice(graph, target_motor_ir.node_id[s:e]) for s, e in chunks
        ]
        max_g = max(len(c) for c in ctx_lists)

        ctx_t = torch.zeros((num_c, max_l, base_ctx_np.shape[-1]), device=device, dtype=dtype)
        op_t = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        gf_bat = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        seg_node_emb_t = torch.zeros((num_c, max_l, d_g), device=device, dtype=dtype)
        seg_mask_t = torch.zeros((num_c, max_l), device=device, dtype=torch.bool)
        g_ctx_t = torch.zeros((num_c, max_g, d_g), device=device, dtype=dtype)
        g_mask_t = torch.zeros((num_c, max_g), device=device, dtype=torch.bool)
        r_bat = torch.zeros((num_c, max_l, RESIDUAL_DIM), device=device, dtype=torch.float32)
        obs_bat = torch.zeros((num_c, max_l, 7), device=device, dtype=torch.long)
        gate_bat = torch.zeros((num_c, max_l), device=device, dtype=torch.float32)

        base_ctx_full = torch.from_numpy(base_ctx_np).to(device=device, dtype=dtype)
        op_full = tgt["operation"].long()
        nid_full = tgt["node_id"].long().clamp(0, max(graph.num_nodes - 1, 0))
        obs_full = tgt["observation"].long()
        g_nodes = graph_enc.node_embeddings[0].detach().to(device=device, dtype=dtype)

        for ci, ((s, e), c_nodes) in enumerate(zip(chunks, ctx_lists)):
            ln = e - s
            ctx_t[ci, :ln] = base_ctx_full[s:e]
            op_t[ci, :ln] = op_full[s:e]
            gf_bat[ci, :ln] = gf_t[s:e]
            seg_node_emb_t[ci, :ln] = g_nodes.index_select(0, nid_full[s:e])
            seg_mask_t[ci, :ln] = True
            r_bat[ci, :ln] = r_target[s:e]
            obs_bat[ci, :ln] = obs_full[s:e]
            gate_bat[ci, :ln] = safety_gate_t[s:e]

            c_idx = torch.tensor(c_nodes, dtype=torch.long, device=device)
            g_ctx_t[ci, : len(c_nodes)] = g_nodes.index_select(0, c_idx)
            g_mask_t[ci, : len(c_nodes)] = True

        # 4. Rectified Flow forward pass with optional CFG dropout & paired two-draw diversity
        writer_vec, gesture_tokens, _ = self.residual_flow.encode_writer(
            writer, device=device, dtype=dtype
        )
        writer_vec = writer_vec[:1]
        gesture_tokens = gesture_tokens[:1]
        if cfg_drop_prob > 0.0 and self.training and torch.rand((), device=device).item() < cfg_drop_prob:
            w_in: Optional[torch.Tensor] = None
            g_tok_in: Optional[torch.Tensor] = None
        else:
            w_in = writer_vec
            g_tok_in = gesture_tokens

        t = torch.rand((num_c,), device=device, dtype=torch.float32).clamp(1e-3, 1.0 - 1e-3)
        eps = torch.randn_like(r_bat)
        t_view = t.view(num_c, 1, 1)
        z_t = ((1.0 - t_view) * eps + t_view * r_bat) * seg_mask_t.unsqueeze(-1).float()
        v_target = r_bat - eps

        use_two_draw = float(repeat_var_weight) > 0.0
        if use_two_draw:
            eps_2 = torch.randn_like(r_bat)
            z_t2 = ((1.0 - t_view) * eps_2 + t_view * r_bat) * seg_mask_t.unsqueeze(-1).float()
            z_cat = torch.cat([z_t, z_t2], dim=0).to(dtype=dtype)
            t_cat = torch.cat([t, t], dim=0).to(dtype=dtype)
            v_cat = self.residual_flow(
                z_t=z_cat,
                t=t_cat,
                base_ctx=torch.cat([ctx_t, ctx_t], dim=0),
                operation=torch.cat([op_t, op_t], dim=0),
                gesture_family=torch.cat([gf_bat, gf_bat], dim=0),
                seg_node_emb=torch.cat([seg_node_emb_t, seg_node_emb_t], dim=0),
                graph_tokens=torch.cat([g_ctx_t, g_ctx_t], dim=0),
                writer_vec=w_in,
                gesture_tokens=g_tok_in,
                seg_mask=torch.cat([seg_mask_t, seg_mask_t], dim=0),
                graph_mask=torch.cat([g_mask_t, g_mask_t], dim=0),
            ).float()
            v_pred, v_pred_2 = v_cat[:num_c], v_cat[num_c:]
        else:
            z_t2 = None
            v_pred_2 = None
            v_pred = self.residual_flow(
                z_t=z_t.to(dtype=dtype),
                t=t.to(dtype=dtype),
                base_ctx=ctx_t,
                operation=op_t,
                gesture_family=gf_bat,
                seg_node_emb=seg_node_emb_t,
                graph_tokens=g_ctx_t,
                writer_vec=w_in,
                gesture_tokens=g_tok_in,
                seg_mask=seg_mask_t,
                graph_mask=g_mask_t,
            ).float()

        # 5. Strictly Observation == MEASURED channel-masked losses (FP32 for BF16 stability)
        active = seg_mask_t & (gate_bat > 0.0)
        meas_geom = active & (obs_bat[..., 0] == int(Observation.MEASURED))
        meas_dur = active & (obs_bat[..., 1] == int(Observation.MEASURED))
        meas_press = active & (obs_bat[..., 3] == int(Observation.MEASURED))

        def _masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            if not mask.any():
                return pred.new_zeros(())
            sq = (pred - target).pow(2)
            if sq.ndim > mask.ndim:
                sq = sq.mean(dim=-1)
            return sq[mask].mean()

        loss_geom = _masked_mse(v_pred[..., 0:6], v_target[..., 0:6], meas_geom)
        loss_press = _masked_mse(v_pred[..., 6], v_target[..., 6], meas_press)
        loss_dur = _masked_mse(v_pred[..., 7], v_target[..., 7], meas_dur)

        # 6. C0 continuity regularizer on 1-step denoised estimate z1_hat = z_t + (1-t)*v_pred
        z1_hat = z_t + (1.0 - t_view) * v_pred
        c0_terms: List[torch.Tensor] = []
        contact_ops = (
            int(Operation.CONTACT),
            int(Operation.DRAW),
            int(Operation.RETRACE),
            int(Operation.CROSS_OUT),
        )
        for ci, (s, e) in enumerate(chunks):
            for local_i in range(1, e - s):
                gi = s + local_i
                if (
                    int(target_motor_ir.node_id[gi]) == int(target_motor_ir.node_id[gi - 1])
                    and int(target_motor_ir.stroke_id[gi]) == int(target_motor_ir.stroke_id[gi - 1])
                    and int(target_motor_ir.operation[gi]) in contact_ops
                    and int(target_motor_ir.operation[gi - 1]) in contact_ops
                    and bool(meas_geom[ci, local_i].item())
                    and bool(meas_geom[ci, local_i - 1].item())
                ):
                    c0_terms.append(
                        (z1_hat[ci, local_i - 1, 2:4] - z1_hat[ci, local_i, 0:2]).pow(2).mean()
                    )
        loss_c0 = torch.stack(c0_terms).mean() if c0_terms else zero

        # 7. Writer-style variance matching & Real-Human Repeat-Occurrence Diversity Loss (l_repeat_var)
        n_meas_geom = int(meas_geom.sum().item())
        if n_meas_geom >= 4:
            pred_std = z1_hat[..., 0:6][meas_geom].std(unbiased=False)
            tgt_std = r_bat[..., 0:6][meas_geom].std(unbiased=False)
            loss_var = (pred_std - tgt_std).abs()
            if use_two_draw and z_t2 is not None and v_pred_2 is not None:
                z1_hat_2 = z_t2 + (1.0 - t_view) * v_pred_2
                pair_diff = (z1_hat[..., 0:6] - z1_hat_2[..., 0:6])[meas_geom]
                pred_pair_rms = torch.sqrt(pair_diff.pow(2).mean() + 1e-6)
                # Expected pairwise RMS of two independent draws from writer's real residual distribution
                # with a gentle human non-zero diversity floor preventing robotic mean collapse
                target_pair_rms = (math.sqrt(2.0) * tgt_std).clamp(min=0.25, max=1.50)
                loss_repeat_var = F.smooth_l1_loss(pred_pair_rms, target_pair_rms)
            else:
                loss_repeat_var = zero
        else:
            loss_var = zero
            loss_repeat_var = zero

        total = (
            loss_geom
            + 0.25 * loss_press
            + 0.25 * loss_dur
            + float(c0_weight) * loss_c0
            + float(var_weight) * loss_var
            + float(repeat_var_weight) * loss_repeat_var
        )

        loss_bb = zero
        if train_backbone and not self.config.freeze_backbone:
            bb_out = self.backbone.compute_loss(graph, writer, target_motor_ir, seed=seed)
            loss_bb = bb_out["loss"].float()
            total = total + float(backbone_loss_weight) * loss_bb

        result: Dict[str, Any] = {
            "loss": total,
            "loss_flow_geom": loss_geom.detach(),
            "loss_flow_press": loss_press.detach(),
            "loss_flow_dur": loss_dur.detach(),
            "loss_c0_smooth": loss_c0.detach(),
            "loss_var_match": loss_var.detach(),
            "loss_repeat_var": loss_repeat_var.detach(),
            "l_repeat_var": loss_repeat_var.detach(),
            "loss_backbone": loss_bb.detach(),
        }
        if return_base_info:
            result["base_info"] = base_info
        return result
