#!/usr/bin/env python3
"""Colab A100 BF16 real-data training script for Route A — MotorFlow (97.41M).

Two-stage (or joint) training pipeline:
- Stage 1 (MotorVAE, 14.00M): geometry reconstruction + strictly masked dynamics
  (``Observation == MEASURED`` only) + KL regularization on real CASIA-OLHWDB &
  MathWriting Bezier+time segments.
- Stage 2 (FlowDiT, 12L, d=640, 10H): Rectified Flow velocity matching on
  ``z_t = (1-t)*eps + t*z_1`` conditioned on ``DocumentGraph`` + ``WriterPosterior``
  with CFG dropout, BF16, AdamW (lr=2e-4), cosine schedule, activation
  checkpointing + gradient accumulation (enforcing peak VRAM <= 36 GB),
  4-8 step ODE validation sampling, and 15-minute atomic resumable checkpointing
  to ``/content/openwriting/runs/motorflow/``.

Usage:
  # Local fast verification (<10s on CPU or local GPU):
  python scripts/train_motorflow_colab.py --smoke

  # Colab A100 full two-stage training:
  python scripts/train_motorflow_colab.py \
      --preset full --stage all \
      --data-root /content/openwriting \
      --output-dir /content/openwriting/runs/motorflow \
      --stage1-steps 3000 --stage2-steps 8000 \
      --grad-accum 4 --grad-checkpointing --auto-resume
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.optim import AdamW

# Ensure repository root is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.compiler import compile_full_physics_lab_report
from openwriting.contracts import ReferenceBatch
from openwriting.contracts.document_graph import DocumentGraph, NodeType
from openwriting.contracts.motor_ir import MotorIR, Operation
from openwriting.contracts.validation import validate
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.enrollment.pipeline import EnrollmentPipeline
from openwriting.models.motorflow import (
    AestheticTierSampler,
    MotorFlowConfig,
    MotorFlowModel,
    MotorFlowTrainConfig,
    VRAMProfiler,
    compute_stroke_jerk_loss,
)
from openwriting.models.motorflow.colab_data import (
    ManifestTrainingCorpus,
    TrainingExample,
    build_smoke_manifest_corpus,
)
from openwriting.models.motorflow.train import (
    build_cosine_scheduler,
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from openwriting.renderer.r0_coverage import render_r0_motor_ir

DEFAULT_OUTPUT_DIR = Path("/content/openwriting/runs/motorflow")
DEFAULT_DATA_ROOT = Path("/content/openwriting")
LINE_STRIP_H = 96
LINE_STRIP_W = 512


@dataclass
class MotorFlowColabArgs:
    preset: str = "full"
    stage: str = "all"  # "vae", "flow", "joint", or "all" (Stage 1 -> Stage 2)
    data_root: str = str(DEFAULT_DATA_ROOT)
    manifest_dir: Optional[str] = None
    train_manifest: Optional[str] = None
    val_manifest: Optional[str] = None
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    init_from: Optional[str] = None
    stroke_bank: Optional[str] = None
    enrollment_ckpt: Optional[str] = None
    ref_patches_per_writer: int = 8
    cycle_style_weight: float = 0.50
    cycle_ref_patches: int = 6
    human_critic_ckpt: Optional[str] = None
    human_loss_weight: float = 0.80
    human_critic_warmup_steps: int = 150
    jerk_weight: float = 0.15
    aesthetic_manifest: Optional[str] = None
    tier_s_weight: float = 3.0
    tier_a_weight: float = 1.0
    tier_b_weight: float = 0.15
    rollout_ode_steps: int = 2
    device: str = "auto"
    stage1_steps: int = 2000
    stage2_steps: int = 6000
    warmup_steps: int = 200
    lr: float = 2e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    grad_accum: int = 4
    cfg_drop_prob: float = 0.1
    content_reg_weight: float = 0.15
    style_reg_weight: float = 0.15
    grad_checkpointing: bool = True
    use_bf16: bool = True
    vram_limit_gb: float = 36.0
    max_train_samples: int = 8000
    max_val_samples: int = 400
    max_segments: int = 192
    mixed_doc_ratio: float = 0.15
    eval_every_steps: int = 500
    eval_samples: int = 4
    save_every_steps: int = 500
    save_every_minutes: float = 15.0
    resume: Optional[str] = None
    auto_resume: bool = False
    seed: int = 42
    smoke: bool = False


def _save_colab_checkpoint(
    path: Path,
    *,
    model: MotorFlowModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    stage: str,
    step: int,
    global_step: int,
    gpu_hours: float,
    args_dict: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "route": "motorflow",
        "preset": model.config.preset,
        "stage": stage,
        "step": int(step),
        "global_step": int(global_step),
        "gpu_hours": float(gpu_hours),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_config": args_dict,
        "rng_state": capture_rng_state(),
        "metrics": metrics,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def _load_colab_checkpoint(
    path: Path,
    *,
    model: MotorFlowModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
    strict: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(sd, strict=strict)
    if optimizer is not None and isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and isinstance(ckpt, dict) and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng and isinstance(ckpt, dict) and "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return ckpt if isinstance(ckpt, dict) else {}


def _load_frozen_enrollment(
    ckpt_path: Optional[str],
    *,
    preset: str,
    device: torch.device,
) -> Tuple[Optional[EnrollmentPipeline], str]:
    """Load EnrollmentPipeline strictly FROZEN (requires_grad=False, eval) to protect E02 logvar."""
    if not ckpt_path:
        return None, "disabled"
    p = Path(ckpt_path)
    if not p.exists():
        return None, f"missing:{p}"
    raw = torch.load(p, map_location="cpu", weights_only=False)
    sd = None
    if isinstance(raw, dict):
        for key in ("pipeline", "pipeline_state_dict", "model_state_dict", "state_dict", "model"):
            sub = raw.get(key)
            if isinstance(sub, dict) and any(isinstance(v, torch.Tensor) for v in sub.values()):
                sd = sub
                break
        if sd is None and any(isinstance(v, torch.Tensor) for v in raw.values()):
            sd = {k: v for k, v in raw.items() if isinstance(v, torch.Tensor)}
    if sd is None:
        return None, f"unreadable:{p}"

    enroll_preset = str(raw.get("preset", preset)) if isinstance(raw, dict) else preset
    if enroll_preset not in ("tiny", "small", "full"):
        enroll_preset = preset if preset in ("tiny", "small", "full") else "full"

    pipe = EnrollmentPipeline(preset=enroll_preset, device=device)
    res = pipe.load_state_dict(sd, strict=False)
    pipe.eval()
    for param in pipe.parameters():
        param.requires_grad_(False)
    return pipe, f"loaded_frozen:{p} (preset={enroll_preset}, missing={len(res.missing_keys)})"


def _load_human_critic_lazy(
    ckpt_path: Optional[str],
    device: torch.device,
) -> Tuple[Optional[Any], str]:
    """Lazily load frozen HumanVsAICritic via the frozen verification contract."""
    if not ckpt_path:
        return None, "disabled"
    p = Path(ckpt_path)
    if not p.exists():
        return None, f"missing:{p}"
    try:
        from openwriting.verification.human_critic import load_human_critic
    except Exception as exc:
        return None, f"unavailable:{exc}"
    critic = load_human_critic(p, device=device)
    critic.eval()
    for param in critic.parameters():
        param.requires_grad_(False)
    return critic, f"loaded:{p}"


def render_differentiable_line_strip(
    bezier_mm: torch.Tensor,
    pressure: torch.Tensor,
    operation: torch.Tensor,
    *,
    strip_h: int = LINE_STRIP_H,
    strip_w: int = LINE_STRIP_W,
    samples_per_segment: int = 8,
    width_mm: float = 0.28,
) -> torch.Tensor:
    """Differentiable GPU Tier-R0 rasterizer -> `(1, 1, 96, 512)` ink-absorption strip."""
    device = bezier_mm.device
    op_l = operation.long()
    contact = (op_l != int(Operation.AIR_MOVE)) & (op_l != int(Operation.LIFT))
    if not bool(contact.any().item()):
        return torch.zeros((1, 1, strip_h, strip_w), device=device, dtype=torch.float32)

    c_bez = bezier_mm[contact].float()
    c_press = pressure[contact].float()
    c_op = op_l[contact]

    with torch.no_grad():
        pts = c_bez.detach().reshape(-1, 2)
        x0 = float(pts[:, 0].min().item())
        x1 = float(pts[:, 0].max().item())
        y0 = float(pts[:, 1].min().item())
        y1 = float(pts[:, 1].max().item())
        span_x = max(x1 - x0, 4.0)
        span_y = max(y1 - y0, 2.5)
        mm_per_px = max(span_x / (float(strip_w) * 0.90), span_y / (float(strip_h) * 0.72), 0.04)
        dpi = 25.4 / mm_per_px
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        origin = (cx - 0.5 * float(strip_w) * mm_per_px, cy - 0.5 * float(strip_h) * mm_per_px)

    r0 = render_r0_motor_ir(
        {"bezier_mm": c_bez, "pressure": c_press, "operation": c_op},
        tile_origin_mm=origin,
        tile_size_px=(strip_h, strip_w),
        dpi=dpi,
        width_mm=width_mm,
        samples_per_segment=samples_per_segment,
        dtype=torch.float32,
        device=device,
    )
    return r0.coverage.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)


def render_differentiable_reference_batch(
    graph: DocumentGraph,
    bezier_mm: torch.Tensor,
    pressure: torch.Tensor,
    operation: torch.Tensor,
    node_id: torch.Tensor,
    *,
    max_patches: int = 6,
    patch_px: int = 96,
    samples_per_segment: int = 8,
    width_mm: float = 0.28,
) -> Optional[ReferenceBatch]:
    """Differentiable GPU Tier-R0 glyph crops -> ReferenceBatch for frozen-Enrollment cycle loss."""
    device = bezier_mm.device
    op_l = operation.long()
    contact = (op_l != int(Operation.AIR_MOVE)) & (op_l != int(Operation.LIFT))
    if not bool(contact.any().item()):
        return None

    nid_np = node_id.detach().cpu().numpy()
    contact_np = contact.detach().cpu().numpy()
    seen: set[int] = set()
    node_ids: List[int] = []
    for i in range(len(nid_np)):
        if not contact_np[i]:
            continue
        ni = int(nid_np[i])
        if ni not in seen and 0 <= ni < graph.num_nodes:
            seen.add(ni)
            node_ids.append(ni)

    if not node_ids:
        return None
    cap = min(max(int(max_patches), 1), 16)
    if len(node_ids) > cap:
        idxs = np.linspace(0, len(node_ids) - 1, cap, dtype=int)
        node_ids = [node_ids[int(i)] for i in idxs]

    rgb_list: List[torch.Tensor] = []
    hw_list: List[torch.Tensor] = []
    box_list: List[torch.Tensor] = []

    for ni in node_ids:
        seg_mask = contact & (node_id.long() == ni)
        if not bool(seg_mask.any().item()):
            continue
        c_bez = bezier_mm[seg_mask].float()
        c_press = pressure[seg_mask].float()
        c_op = op_l[seg_mask]

        with torch.no_grad():
            pts = c_bez.detach().reshape(-1, 2)
            x0 = float(pts[:, 0].min().item())
            y0 = float(pts[:, 1].min().item())
            x1 = float(pts[:, 0].max().item())
            y1 = float(pts[:, 1].max().item())
            span = max(x1 - x0, y1 - y0, 2.0)
            tile_span = span * 1.36
            cx = 0.5 * (x0 + x1)
            cy = 0.5 * (y0 + y1)
            origin = (cx - 0.5 * tile_span, cy - 0.5 * tile_span)
            dpi = float(patch_px * 25.4 / max(tile_span, 1.0))

        r0 = render_r0_motor_ir(
            {"bezier_mm": c_bez, "pressure": c_press, "operation": c_op},
            tile_origin_mm=origin,
            tile_size_px=(patch_px, patch_px),
            dpi=dpi,
            width_mm=width_mm,
            samples_per_segment=samples_per_segment,
            dtype=torch.float32,
            device=device,
        )
        cov = r0.coverage.clamp(0.0, 1.0).unsqueeze(0)
        hw_list.append(cov)
        rgb_list.append(r0.rgb_linear.clamp(0.0, 1.0))
        box_list.append(
            torch.tensor(
                [x0 / 210.0, y0 / 297.0, x1 / 210.0, y1 / 297.0],
                device=device,
                dtype=torch.float32,
            ).clamp(0.0, 1.0)
        )

    if not hw_list:
        return None
    k = len(hw_list)
    hw_t = torch.stack(hw_list, dim=0).unsqueeze(0)
    rgb_t = torch.stack(rgb_list, dim=0).unsqueeze(0)
    return ReferenceBatch(
        rgb=rgb_t,
        handwriting=hw_t,
        occlusion=torch.zeros((1, k, 1, patch_px, patch_px), device=device, dtype=torch.float32),
        valid=torch.ones((1, k), device=device, dtype=torch.bool),
        box_xyxy=torch.stack(box_list, dim=0).unsqueeze(0),
        line_id=torch.zeros((1, k), device=device, dtype=torch.int32),
        content_id=torch.full((1, k), -1, device=device, dtype=torch.int32),
        content_conf=torch.zeros((1, k), device=device, dtype=torch.float32),
        skeleton=hw_t,
        line_features=torch.zeros((1, 1, 128), device=device, dtype=torch.float32),
        line_valid=torch.ones((1, 1), device=device, dtype=torch.bool),
    )


def compute_cycle_style_loss(
    enrollment: EnrollmentPipeline,
    ref_batch_pred: Optional[ReferenceBatch],
    target_writer: WriterPosterior,
) -> Tuple[torch.Tensor, float]:
    """Leak-free cycle-consistent style loss via strictly frozen EnrollmentPipeline."""
    dev = next(enrollment.reference_encoder.parameters()).device
    if ref_batch_pred is None:
        return torch.zeros((), device=dev, dtype=torch.float32), 0.0
    pred_post = enrollment.reference_encoder(ref_batch_pred)
    pred_g = pred_post.global_mean[:1].float()
    ref_g = (
        target_writer.global_mean[:1].detach().float().to(dev)
        if isinstance(target_writer.global_mean, torch.Tensor)
        else torch.as_tensor(np.asarray(target_writer.global_mean)[:1], device=dev, dtype=torch.float32)
    )
    cos = torch.nn.functional.cosine_similarity(pred_g, ref_g, dim=-1).mean()
    l_cos = 1.0 - cos
    l_mean = torch.nn.functional.smooth_l1_loss(pred_g, ref_g)
    pred_r = pred_post.rhythm[:1, :24].float()
    ref_r = (
        target_writer.rhythm[:1, :24].detach().float().to(dev)
        if isinstance(target_writer.rhythm, torch.Tensor)
        else torch.as_tensor(np.asarray(target_writer.rhythm)[:1, :24], device=dev, dtype=torch.float32)
    )
    l_rhy = torch.nn.functional.smooth_l1_loss(pred_r, ref_r)
    return l_cos + 0.25 * l_mean + 0.15 * l_rhy, float(cos.detach().item())


class FrozenEnrollmentRefProvider:
    """Encodes disjoint same-writer reference crops through strictly frozen EnrollmentPipeline."""

    def __init__(
        self,
        examples: List[TrainingExample],
        enrollment: Optional[EnrollmentPipeline],
        *,
        max_patches: int = 8,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.examples = examples
        self.enrollment = enrollment
        self.max_patches = max(1, int(max_patches))
        self.device = device
        self.by_writer: Dict[str, List[int]] = {}
        for idx, ex in enumerate(examples):
            if ex.writer_id:
                self.by_writer.setdefault(ex.writer_id, []).append(idx)
        self._post_cache: Dict[int, WriterPosterior] = {}

    @torch.no_grad()
    def get_writer_posterior(
        self, target_idx: int, rng: np.random.Generator
    ) -> WriterPosterior:
        ex = self.examples[target_idx]
        if self.enrollment is None:
            return ex.writer.to_torch(device=self.device)

        ref_idx = target_idx
        if ex.writer_id and ex.writer_id in self.by_writer:
            pool = [i for i in self.by_writer[ex.writer_id] if i != target_idx]
            if pool:
                ref_idx = int(pool[int(rng.integers(0, len(pool)))])

        cached = self._post_cache.get(ref_idx)
        if cached is not None:
            return cached

        ref_ex = self.examples[ref_idx]
        bez_t = torch.from_numpy(ref_ex.motor_ir.bezier_mm.astype(np.float32)).to(self.device)
        press_t = torch.from_numpy(ref_ex.motor_ir.pressure.astype(np.float32)).to(self.device)
        op_t = torch.from_numpy(ref_ex.motor_ir.operation.astype(np.int64)).to(self.device)
        nid_t = torch.from_numpy(ref_ex.motor_ir.node_id.astype(np.int64)).to(self.device)
        ref_batch = render_differentiable_reference_batch(
            ref_ex.graph,
            bez_t,
            press_t,
            op_t,
            nid_t,
            max_patches=self.max_patches,
            patch_px=96,
            samples_per_segment=10,
        )
        if ref_batch is None:
            return ex.writer.to_torch(device=self.device)
        writer_post, _ = self.enrollment.encode(ref_batch, seed=None)
        if len(self._post_cache) < 256:
            self._post_cache[ref_idx] = writer_post
        return writer_post


def _measure_repeat_diversity(graph: DocumentGraph, motor_ir: MotorIR) -> float:
    by_char: Dict[str, List[np.ndarray]] = {}
    contact = motor_ir.is_contact_mask()
    for nid in range(graph.num_nodes):
        if int(graph.node_type[nid]) != int(NodeType.GLYPH):
            continue
        ch = graph.content_of(nid).strip()
        if not ch:
            continue
        mask = contact & (motor_ir.node_id == nid)
        if not np.any(mask):
            continue
        box = graph.box_xyxy_mm[nid]
        bw = max(float(box[2] - box[0]), 0.5)
        bh = max(float(box[3] - box[1]), 0.5)
        pts = motor_ir.bezier_mm[mask].reshape(-1, 2).copy()
        pts[:, 0] = (pts[:, 0] - float(box[0])) / bw
        pts[:, 1] = (pts[:, 1] - float(box[1])) / bh
        by_char.setdefault(ch, []).append(pts)
    dists: List[float] = []
    for pts_list in by_char.values():
        if len(pts_list) < 2:
            continue
        a = pts_list[0]
        for b in pts_list[1:4]:
            diff = a[:, None, :] - b[None, :, :]
            dmat = np.sqrt(np.sum(diff * diff, axis=-1) + 1e-8)
            dists.append(0.5 * (float(dmat.min(axis=1).mean()) + float(dmat.min(axis=0).mean())))
    return float(np.mean(dists)) if dists else 0.0


@torch.no_grad()
def evaluate_motorflow_ode(
    model: MotorFlowModel,
    corpus: ManifestTrainingCorpus,
    *,
    device: torch.device,
    num_samples: int = 4,
    ode_steps_list: Tuple[int, ...] = (4, 8),
    seed: int = 42,
    val_provider: Optional[FrozenEnrollmentRefProvider] = None,
    enrollment: Optional[EnrollmentPipeline] = None,
    human_critic: Optional[Any] = None,
) -> Dict[str, float]:
    """Run 4-8 step ODE validation sampling and verify all 9 Contract v1.0 invariants."""
    was_training = model.training
    model.eval()
    val_items = corpus.iter_val(max_items=num_samples, device=device)
    rng = np.random.default_rng(seed + 701)

    metrics: Dict[str, float] = {}
    max_anchor_err = 0.0
    total_mse = 0.0
    n_vae_eval = 0
    p_human_vals: List[float] = []
    cyc_cos_vals: List[float] = []

    try:
        resolved_writers: List[WriterPosterior] = []
        for idx, (graph, motor_ir, fallback_w) in enumerate(val_items):
            w = (
                val_provider.get_writer_posterior(idx % len(val_provider.examples), rng)
                if (val_provider is not None and val_provider.examples)
                else fallback_w
            )
            resolved_writers.append(w)
            vae_res = model.compute_training_loss(graph, motor_ir, w, stage="vae")
            total_mse += float(vae_res["loss_geom"].item())
            n_vae_eval += 1

        metrics["val_vae_geom_mse"] = total_mse / max(n_vae_eval, 1)

        for steps in ode_steps_list:
            passed = 0
            t0 = time.perf_counter()
            for idx, (graph, _, _) in enumerate(val_items):
                writer = resolved_writers[idx]
                ir_gen = model.generate(
                    graph,
                    writer,
                    seed=seed + idx,
                    steps=steps,
                    solver="heun",
                    cfg_scale=1.25,
                )
                rep = validate(graph, ir_gen)
                if rep.passed:
                    passed += 1
                err = float(rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0)
                max_anchor_err = max(max_anchor_err, err)

                if steps == ode_steps_list[0] and ir_gen.num_segments > 0:
                    bez_t = torch.from_numpy(ir_gen.bezier_mm.astype(np.float32)).to(device)
                    press_t = torch.from_numpy(ir_gen.pressure.astype(np.float32)).to(device)
                    op_t = torch.from_numpy(ir_gen.operation.astype(np.int64)).to(device)
                    nid_t = torch.from_numpy(ir_gen.node_id.astype(np.int64)).to(device)
                    if human_critic is not None:
                        strip = render_differentiable_line_strip(bez_t, press_t, op_t)
                        p_human_vals.append(float(human_critic(strip)["prob_human"].mean().item()))
                    if enrollment is not None:
                        rb = render_differentiable_reference_batch(
                            graph, bez_t, press_t, op_t, nid_t, max_patches=6
                        )
                        _, c_cos = compute_cycle_style_loss(enrollment, rb, writer)
                        cyc_cos_vals.append(c_cos)

            dt = time.perf_counter() - t0
            metrics[f"val_ode_{steps}step_pass_rate"] = passed / max(len(val_items), 1)
            metrics[f"val_ode_{steps}step_ms"] = (dt / max(len(val_items), 1)) * 1000.0

        # Full 586-node physics lab report 9/9 contract + D_repeat validation
        ref_w = resolved_writers[0]
        f_graph = compile_full_physics_lab_report()
        f_ir = model.generate(f_graph, ref_w, seed=seed, steps=4, solver="heun", cfg_scale=1.25)
        f_rep = validate(f_graph, f_ir)
        metrics["val_full_report_passed"] = 1.0 if f_rep.passed else 0.0
        metrics["val_d_repeat"] = _measure_repeat_diversity(f_graph, f_ir)
        max_anchor_err = max(
            max_anchor_err, float(f_rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0)
        )
        metrics["val_max_anchor_err_ticks"] = max_anchor_err
        if p_human_vals:
            metrics["val_p_human"] = float(np.mean(p_human_vals))
        if cyc_cos_vals:
            metrics["val_cycle_cosine"] = float(np.mean(cyc_cos_vals))
    finally:
        if was_training:
            model.train()

    return metrics


def _set_stage_trainability(model: MotorFlowModel, stage: str) -> List[torch.nn.Parameter]:
    """Select trainable parameters per stage (Stage 1: MotorVAE; Stage 2: FlowDiT+encoders)."""
    if stage == "vae":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.motor_vae.parameters():
            p.requires_grad = True
    elif stage == "flow":
        for p in model.parameters():
            p.requires_grad = True
        for p in model.motor_vae.parameters():
            p.requires_grad = False
    else:  # joint
        for p in model.parameters():
            p.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def _run_stage(
    *,
    model: MotorFlowModel,
    corpus: ManifestTrainingCorpus,
    stage: str,
    total_steps: int,
    cfg: MotorFlowColabArgs,
    device: torch.device,
    output_dir: Path,
    log_path: Path,
    resume_ckpt: Optional[Dict[str, Any]],
    global_step_offset: int,
    prior_gpu_hours: float,
    train_provider: Optional[FrozenEnrollmentRefProvider] = None,
    val_provider: Optional[FrozenEnrollmentRefProvider] = None,
    enrollment: Optional[EnrollmentPipeline] = None,
    human_critic: Optional[Any] = None,
    tier_sampler: Optional[AestheticTierSampler] = None,
) -> Dict[str, Any]:
    trainable = _set_stage_trainability(model, stage)
    model.train()
    if stage == "flow":
        model.motor_vae.eval()
    model.set_gradient_checkpointing(cfg.grad_checkpointing)
    model.flow_dit.config.cfg_drop_prob = cfg.cfg_drop_prob
    model.motor_vae.config.content_reg_weight = cfg.content_reg_weight
    model.motor_vae.config.style_reg_weight = cfg.style_reg_weight

    optimizer = AdamW(
        trainable,
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )
    warmup = min(cfg.warmup_steps, max(1, total_steps // 10))
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=warmup,
        total_steps=total_steps,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    start_step = 0
    if resume_ckpt is not None and resume_ckpt.get("stage") == stage:
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if "rng_state" in resume_ckpt:
            restore_rng_state(resume_ckpt["rng_state"])
        start_step = int(resume_ckpt.get("step", 0))

    profiler = VRAMProfiler(device)
    use_bf16 = bool(
        cfg.use_bf16
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    vram_limit_mb = cfg.vram_limit_gb * 1024.0
    grad_accum = max(1, int(cfg.grad_accum))

    t_stage_start = time.perf_counter()
    last_save_wall = t_stage_start
    best_loss = float("inf")
    history: List[Dict[str, Any]] = []
    last_val: Dict[str, float] = {}
    samples_seen = 0

    for step in range(start_step, total_steps):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_vae = 0.0
        accum_flow = 0.0
        accum_content_reg = 0.0
        accum_style_reg = 0.0
        accum_cycle = 0.0
        accum_cycle_cos = 0.0
        cycle_micros = 0
        accum_human = 0.0
        accum_p_human = 0.0
        human_micros = 0
        accum_jerk = 0.0
        jerk_micros = 0

        # Cycle-style, Human-vs-AI critic & stroke jerk smoothness run during FlowDiT / joint stages
        w_cycle = (
            float(cfg.cycle_style_weight)
            if (stage in ("flow", "joint") and enrollment is not None and cfg.cycle_style_weight > 0.0)
            else 0.0
        )
        w_jerk = float(cfg.jerk_weight) if (stage in ("flow", "joint") and cfg.jerk_weight > 0.0) else 0.0
        w_human = 0.0
        if stage in ("flow", "joint") and human_critic is not None and cfg.human_loss_weight > 0.0:
            if cfg.human_critic_warmup_steps <= 0:
                w_human = float(cfg.human_loss_weight)
            else:
                w_human = float(cfg.human_loss_weight) * min(
                    1.0, float(step + 1) / float(cfg.human_critic_warmup_steps)
                )

        for micro in range(grad_accum):
            sample_idx = (global_step_offset + step) * grad_accum + micro
            rng = np.random.default_rng(cfg.seed + sample_idx * 7919)
            use_mixed = (not corpus.train_examples) or (
                cfg.mixed_doc_ratio > 0.0 and float(rng.random()) < cfg.mixed_doc_ratio
            )
            if use_mixed or train_provider is None:
                if (not use_mixed) and corpus.train_examples and tier_sampler is not None:
                    ex_idx = tier_sampler.sample_index(rng)
                    ex = corpus.train_examples[ex_idx]
                    graph = ex.graph
                    motor_ir = ex.motor_ir
                    writer = ex.writer.to_torch(device=device)
                else:
                    graph, motor_ir, writer = corpus.sample_train(sample_idx, device=device)
            else:
                ex_idx = (
                    tier_sampler.sample_index(rng)
                    if tier_sampler is not None
                    else int(rng.integers(0, len(corpus.train_examples)))
                )
                ex = corpus.train_examples[ex_idx]
                graph = ex.graph
                motor_ir = ex.motor_ir
                writer = train_provider.get_writer_posterior(ex_idx, rng)

            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    losses = model.compute_training_loss(
                        graph, motor_ir, writer, stage=stage
                    )
            else:
                losses = model.compute_training_loss(
                    graph, motor_ir, writer, stage=stage
                )

            step_loss = losses["loss"]

            # Phase 3/4 differentiable 2-step rollout -> Frozen Enrollment cycle-style + HumanCritic + Jerk reg
            do_cycle = (
                w_cycle > 0.0
                and enrollment is not None
                and (not use_mixed)
                and train_provider is not None
            )
            do_human = (w_human > 0.0 and human_critic is not None)
            do_jerk = (w_jerk > 0.0)
            if (do_cycle or do_human or do_jerk) and motor_ir.num_segments > 0:
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        rollout = model.rollout_differentiable(
                            graph,
                            motor_ir,
                            writer,
                            ode_steps=cfg.rollout_ode_steps,
                            seed=cfg.seed + sample_idx,
                        )
                else:
                    rollout = model.rollout_differentiable(
                        graph,
                        motor_ir,
                        writer,
                        ode_steps=cfg.rollout_ode_steps,
                        seed=cfg.seed + sample_idx,
                    )
                with torch.amp.autocast("cuda", enabled=False):
                    if do_jerk:
                        l_jerk = compute_stroke_jerk_loss(
                            rollout["bezier_mm"],
                            rollout["stroke_id"],
                            rollout["operation"],
                            rollout["node_id"],
                        )
                        step_loss = step_loss + w_jerk * l_jerk.float()
                        accum_jerk += float(l_jerk.detach().item())
                        jerk_micros += 1
                    if do_cycle:
                        pred_ref = render_differentiable_reference_batch(
                            graph,
                            rollout["bezier_mm"],
                            rollout["pressure"],
                            rollout["operation"],
                            rollout["node_id"],
                            max_patches=cfg.cycle_ref_patches,
                        )
                        l_cyc, cyc_cos = compute_cycle_style_loss(enrollment, pred_ref, writer)
                        step_loss = step_loss + w_cycle * l_cyc.float()
                        accum_cycle += float(l_cyc.detach().item())
                        accum_cycle_cos += cyc_cos
                        cycle_micros += 1
                    if do_human:
                        strip = render_differentiable_line_strip(
                            rollout["bezier_mm"],
                            rollout["pressure"],
                            rollout["operation"],
                        )
                        l_human, h_metrics = human_critic.authenticity_loss(strip)
                        step_loss = step_loss + w_human * l_human.float()
                        accum_human += float(l_human.detach().item())
                        accum_p_human += float(
                            h_metrics.get("p_human", h_metrics.get("prob_human", 0.0))
                        )
                        human_micros += 1

            scaled_loss = step_loss / float(grad_accum)
            scaled_loss.backward()

            accum_loss += float(step_loss.detach().item()) / float(grad_accum)
            accum_vae += float(losses["loss_vae"].item()) / float(grad_accum)
            accum_flow += float(losses["loss_flow"].item()) / float(grad_accum)
            accum_content_reg += float(losses["loss_content_reg"].item()) / float(grad_accum)
            accum_style_reg += float(losses["loss_style_reg"].item()) / float(grad_accum)
            samples_seen += 1

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip).item()
        )
        optimizer.step()
        scheduler.step()

        elapsed_sec = max(time.perf_counter() - t_stage_start, 1e-6)
        steps_done = step - start_step + 1
        steps_per_sec = steps_done / elapsed_sec
        samples_per_sec = samples_seen / elapsed_sec
        gpu_hours = prior_gpu_hours + elapsed_sec / 3600.0
        vram = profiler.snapshot()

        if vram["peak_allocated_mb"] > vram_limit_mb:
            raise RuntimeError(
                f"MotorFlow peak VRAM {vram['peak_allocated_mb']:.1f} MB exceeded "
                f"limit {vram_limit_mb:.1f} MB ({cfg.vram_limit_gb} GB)"
            )

        rec: Dict[str, Any] = {
            "route": "motorflow",
            "stage": stage,
            "step": step + 1,
            "global_step": global_step_offset + step + 1,
            "loss": accum_loss,
            "loss_vae": accum_vae,
            "loss_flow": accum_flow,
            "loss_content_reg": accum_content_reg,
            "loss_style_reg": accum_style_reg,
            "loss_cycle_style": accum_cycle / float(max(cycle_micros, 1)),
            "cycle_style_cos": accum_cycle_cos / float(max(cycle_micros, 1)),
            "loss_human": accum_human / float(max(human_micros, 1)),
            "p_human_train": accum_p_human / float(max(human_micros, 1)),
            "loss_jerk": accum_jerk / float(max(jerk_micros, 1)),
            "w_human": w_human,
            "lr": float(scheduler.get_last_lr()[0]),
            "grad_norm": grad_norm,
            "steps_per_sec": steps_per_sec,
            "samples_per_sec": samples_per_sec,
            "gpu_hours": gpu_hours,
            "peak_vram_mb": vram["peak_allocated_mb"],
        }

        eval_due = cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0
        if eval_due:
            last_val = evaluate_motorflow_ode(
                model,
                corpus,
                device=device,
                num_samples=cfg.eval_samples,
                ode_steps_list=(4, 8),
                seed=cfg.seed + step,
                val_provider=val_provider,
                enrollment=enrollment,
                human_critic=human_critic,
            )
            rec.update(last_val)

        history.append(rec)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        if (step + 1) == 1 or (step + 1) % 25 == 0 or eval_due or (step + 1) == total_steps:
            val_str = ""
            if eval_due and last_val:
                val_str = (
                    f" | val_4st={last_val.get('val_ode_4step_pass_rate', 0.0):.2f}"
                    f" full_ok={bool(last_val.get('val_full_report_passed', 0.0))}"
                    f" d_rep={last_val.get('val_d_repeat', 0.0):.4f}"
                    f" p_hum={last_val.get('val_p_human', -1.0):.3f}"
                    f" cyc_cos={last_val.get('val_cycle_cosine', -1.0):.3f}"
                )
            print(
                f"[MotorFlow {stage} step {step + 1}/{total_steps}] "
                f"loss={accum_loss:.4f} flow={accum_flow:.4f} vae={accum_vae:.4f} "
                f"cyc={rec['loss_cycle_style']:.4f}(cos={rec['cycle_style_cos']:.3f}) "
                f"l_hum={rec['loss_human']:.4f}(p={rec['p_human_train']:.3f}) "
                f"jerk={rec['loss_jerk']:.4f} "
                f"lr={rec['lr']:.2e} vram={vram['peak_allocated_mb']:.0f}MB "
                f"sps={steps_per_sec:.2f}{val_str}",
                flush=True,
            )

        now_wall = time.perf_counter()
        time_due = (
            cfg.save_every_minutes > 0.0
            and (now_wall - last_save_wall) >= cfg.save_every_minutes * 60.0
        )
        step_due = cfg.save_every_steps > 0 and (step + 1) % cfg.save_every_steps == 0
        if step_due or time_due:
            _save_colab_checkpoint(
                output_dir / "motorflow_latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                stage=stage,
                step=step + 1,
                global_step=global_step_offset + step + 1,
                gpu_hours=gpu_hours,
                args_dict=asdict(cfg),
                metrics=rec,
            )
            last_save_wall = now_wall

        if accum_loss < best_loss:
            best_loss = accum_loss
            if (step_due or (cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0)) and (
                stage in ("flow", "joint") or cfg.stage == stage
            ):
                _save_colab_checkpoint(
                    output_dir / "motorflow_best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    stage=stage,
                    step=step + 1,
                    global_step=global_step_offset + step + 1,
                    gpu_hours=gpu_hours,
                    args_dict=asdict(cfg),
                    metrics=rec,
                )

    # Final validation & stage checkpoint
    if not last_val:
        last_val = evaluate_motorflow_ode(
            model,
            corpus,
            device=device,
            num_samples=cfg.eval_samples,
            ode_steps_list=(4, 8),
            seed=cfg.seed + 777,
            val_provider=val_provider,
            enrollment=enrollment,
            human_critic=human_critic,
        )

    elapsed_sec = max(time.perf_counter() - t_stage_start, 1e-6)
    steps_done = max(total_steps - start_step, 1)
    gpu_hours = prior_gpu_hours + elapsed_sec / 3600.0
    vram = profiler.snapshot()

    stage_summary = {
        "stage": stage,
        "final_step": total_steps,
        "global_step": global_step_offset + total_steps,
        "final_loss": history[-1]["loss"] if history else best_loss,
        "final_loss_content_reg": history[-1]["loss_content_reg"] if history else 0.0,
        "final_loss_style_reg": history[-1]["loss_style_reg"] if history else 0.0,
        "final_loss_cycle_style": history[-1]["loss_cycle_style"] if history else 0.0,
        "final_loss_human": history[-1]["loss_human"] if history else 0.0,
        "final_loss_jerk": history[-1]["loss_jerk"] if history else 0.0,
        "best_loss": best_loss,
        "steps_per_sec": steps_done / elapsed_sec,
        "samples_per_sec": samples_seen / elapsed_sec,
        "elapsed_sec": elapsed_sec,
        "gpu_hours": gpu_hours,
        "peak_vram_mb": vram["peak_allocated_mb"],
        "use_bf16": use_bf16,
        **last_val,
    }

    ckpt_stage = output_dir / f"motorflow_stage_{stage}.pt"
    _save_colab_checkpoint(
        ckpt_stage,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        stage=stage,
        step=total_steps,
        global_step=global_step_offset + total_steps,
        gpu_hours=gpu_hours,
        args_dict=asdict(cfg),
        metrics=stage_summary,
    )
    _save_colab_checkpoint(
        output_dir / "motorflow_latest.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        stage=stage,
        step=total_steps,
        global_step=global_step_offset + total_steps,
        gpu_hours=gpu_hours,
        args_dict=asdict(cfg),
        metrics=stage_summary,
    )
    best_path = output_dir / "motorflow_best.pt"
    if stage in ("flow", "joint") or cfg.stage == stage or not best_path.exists():
        if not best_path.exists() or stage_summary["final_loss"] <= best_loss + 1e-6:
            _save_colab_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                stage=stage,
                step=total_steps,
                global_step=global_step_offset + total_steps,
                gpu_hours=gpu_hours,
                args_dict=asdict(cfg),
                metrics=stage_summary,
            )
    return stage_summary


def _resolve_train_device(requested: str, *, smoke: bool = False) -> torch.device:
    req = str(requested or "auto").strip().lower()
    if req == "cpu":
        return torch.device("cpu")
    if req == "cuda":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        if smoke:
            try:
                free_b, _ = torch.cuda.mem_get_info()
                if free_b < 1_000_000_000:
                    return torch.device("cpu")
            except Exception:
                pass
        return torch.device("cuda")
    return torch.device("cpu")


def run_motorflow_colab(cfg: MotorFlowColabArgs) -> Dict[str, Any]:
    """Execute full or smoke MotorFlow training with resumable checkpointing."""
    seed_everything(cfg.seed)
    device = _resolve_train_device(cfg.device, smoke=cfg.smoke)

    tmp_ctx = None
    if cfg.smoke:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ow_motorflow_smoke_")
        smoke_root = Path(tmp_ctx.name)
        output_dir = smoke_root / "runs" / "motorflow"
        corpus = build_smoke_manifest_corpus(smoke_root / "data", num_train=4, num_val=2, seed=cfg.seed)
        cfg.preset = "tiny"
        cfg.stage1_steps = min(cfg.stage1_steps, 2)
        cfg.stage2_steps = min(cfg.stage2_steps, 2)
        cfg.warmup_steps = 1
        cfg.grad_accum = 2
        cfg.eval_every_steps = 2
        cfg.eval_samples = 2
        cfg.save_every_steps = 2
        cfg.ref_patches_per_writer = 4
        cfg.cycle_ref_patches = 4
        cfg.mixed_doc_ratio = 0.0
        cfg.human_critic_warmup_steps = 0
        # Exercise --init-from (strict=False), strictly frozen --enrollment-ckpt, and --human-critic-ckpt
        if cfg.init_from is None:
            init_p = smoke_root / "motorflow_p1_init.pt"
            tmp_mf = MotorFlowModel.from_preset("tiny")
            # Drop biometric_bridge keys to simulate Phase 1 warm-start compatibility
            sd_p1 = {k: v for k, v in tmp_mf.state_dict().items() if not k.startswith("biometric_bridge.")}
            torch.save({"model_state_dict": sd_p1, "stage": "flow"}, init_p)
            cfg.init_from = str(init_p)
        if cfg.enrollment_ckpt is None:
            en_p = smoke_root / "enrollment_p2_smoke.pt"
            tmp_en = EnrollmentPipeline(preset="tiny")
            torch.save({"preset": "tiny", "pipeline": tmp_en.state_dict()}, en_p)
            cfg.enrollment_ckpt = str(en_p)
        if cfg.human_critic_ckpt is None:
            try:
                from openwriting.verification.human_critic import HumanVsAICritic

                hc_p = smoke_root / "human_critic_smoke.pt"
                HumanVsAICritic(preset="smoke").save_checkpoint(hc_p)
                cfg.human_critic_ckpt = str(hc_p)
            except Exception:
                pass
        if cfg.aesthetic_manifest is None and corpus.train_examples:
            tiers_cycle = ("Tier-S", "Tier-A", "Tier-A", "Tier-B")
            w_tiers: Dict[str, str] = {}
            w_weights: Dict[str, float] = {}
            w_map = {"Tier-S": cfg.tier_s_weight, "Tier-A": cfg.tier_a_weight, "Tier-B": cfg.tier_b_weight}
            for idx_e, ex in enumerate(corpus.train_examples):
                wid = str(ex.writer_id or f"smoke_w_{idx_e}")
                t_lbl = tiers_cycle[idx_e % len(tiers_cycle)]
                w_tiers[wid] = t_lbl
                w_weights[wid] = float(w_map[t_lbl])
            aes_p = smoke_root / "aesthetic_tiers_smoke.json"
            aes_p.write_text(
                json.dumps(
                    {
                        "schema_version": "openwriting.aesthetic_tiers.v1",
                        "writer_tiers": w_tiers,
                        "writer_weights": w_weights,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            cfg.aesthetic_manifest = str(aes_p)
    else:
        output_dir = Path(cfg.output_dir)
        corpus = ManifestTrainingCorpus.from_manifests_or_raw(
            data_root=cfg.data_root,
            manifest_dir=cfg.manifest_dir,
            train_manifest=cfg.train_manifest,
            val_manifest=cfg.val_manifest,
            max_train_samples=cfg.max_train_samples,
            max_val_samples=cfg.max_val_samples,
            max_segments=cfg.max_segments,
            mixed_doc_ratio=cfg.mixed_doc_ratio,
            seed=cfg.seed,
        )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "train_log.jsonl"

        model = MotorFlowModel.from_preset(cfg.preset).to(device)
        param_counts = model.count_parameters()

        # Optional real train-writers-only StrokeBank cache
        stroke_bank_entries = 0
        if cfg.stroke_bank and Path(cfg.stroke_bank).exists():
            sb_stats = model.stroke_bank.load_cache(Path(cfg.stroke_bank))
            stroke_bank_entries = (
                int(
                    sb_stats.get("real_cluster_variants")
                    or sb_stats.get("builtin_and_canonical_chars")
                    or 0
                )
                if isinstance(sb_stats, dict)
                else int(sb_stats)
            )

        # Optional clean strict=False warm-start from Phase 1 checkpoint
        init_from_status = "fresh"
        if cfg.init_from and Path(cfg.init_from).exists():
            raw_init = torch.load(Path(cfg.init_from), map_location=device, weights_only=False)
            sd_init = (
                raw_init.get("model_state_dict", raw_init)
                if isinstance(raw_init, dict)
                else raw_init
            )
            res_init = model.load_state_dict(sd_init, strict=False)
            init_from_status = (
                f"loaded:{cfg.init_from} "
                f"(missing={len(res_init.missing_keys)}, unexpected={len(res_init.unexpected_keys)})"
            )

        # Strictly FROZEN EnrollmentPipeline for real-photo conditioning + leak-free cycle-style
        enrollment, enrollment_status = _load_frozen_enrollment(
            cfg.enrollment_ckpt, preset=cfg.preset, device=device
        )
        en_snapshot = (
            [p.detach().clone() for p in enrollment.parameters()]
            if (cfg.smoke and enrollment is not None)
            else None
        )
        human_critic, human_critic_status = _load_human_critic_lazy(
            cfg.human_critic_ckpt, device=device
        )
        train_provider = (
            FrozenEnrollmentRefProvider(
                corpus.train_examples,
                enrollment,
                max_patches=cfg.ref_patches_per_writer,
                device=device,
            )
            if enrollment is not None
            else None
        )
        val_provider = (
            FrozenEnrollmentRefProvider(
                corpus.val_examples if corpus.val_examples else corpus.train_examples,
                enrollment,
                max_patches=cfg.ref_patches_per_writer,
                device=device,
            )
            if enrollment is not None
            else None
        )

        tier_sampler = AestheticTierSampler(
            corpus.train_examples,
            cfg.aesthetic_manifest,
            tier_s_weight=cfg.tier_s_weight,
            tier_a_weight=cfg.tier_a_weight,
            tier_b_weight=cfg.tier_b_weight,
        )

        print(
            f"[MotorFlow P4] preset={cfg.preset} stage={cfg.stage} device={device} "
            f"init_from={init_from_status} stroke_bank_entries={stroke_bank_entries} "
            f"enrollment={enrollment_status} human_critic={human_critic_status} "
            f"aesthetic_tiers={tier_sampler.summary()['tier_counts']} "
            f"jerk_weight={cfg.jerk_weight:.3f} corpus={corpus.summary()}",
            flush=True,
        )

        # Resolve optional resume checkpoint
        resume_ckpt: Optional[Dict[str, Any]] = None
        resume_path: Optional[Path] = None
        if cfg.resume:
            resume_path = Path(cfg.resume)
        elif cfg.auto_resume and (output_dir / "motorflow_latest.pt").exists():
            resume_path = output_dir / "motorflow_latest.pt"

        if resume_path is not None and resume_path.exists():
            resume_ckpt = _load_colab_checkpoint(
                resume_path, model=model, map_location=device, restore_rng=True, strict=False
            )

        stages_to_run: List[Tuple[str, int]]
        if cfg.stage == "all":
            stages_to_run = [("vae", cfg.stage1_steps), ("flow", cfg.stage2_steps)]
        elif cfg.stage == "vae":
            stages_to_run = [("vae", cfg.stage1_steps)]
        elif cfg.stage == "flow":
            stages_to_run = [("flow", cfg.stage2_steps)]
        elif cfg.stage == "joint":
            stages_to_run = [("joint", cfg.stage2_steps)]
        else:
            raise ValueError(f"Unsupported stage: {cfg.stage!r}")

        stage_results: Dict[str, Any] = {}
        global_step_offset = 0
        gpu_hours = float(resume_ckpt.get("gpu_hours", 0.0)) if resume_ckpt else 0.0
        resume_stage = resume_ckpt.get("stage") if resume_ckpt else None
        skip_prior_stage = False

        if resume_stage == "flow" and cfg.stage == "all":
            skip_prior_stage = True
            global_step_offset = cfg.stage1_steps

        for st_name, st_steps in stages_to_run:
            if skip_prior_stage and st_name == "vae":
                continue
            res = _run_stage(
                model=model,
                corpus=corpus,
                stage=st_name,
                total_steps=st_steps,
                cfg=cfg,
                device=device,
                output_dir=output_dir,
                log_path=log_path,
                resume_ckpt=resume_ckpt if resume_stage == st_name else None,
                global_step_offset=global_step_offset,
                prior_gpu_hours=gpu_hours,
                train_provider=train_provider,
                val_provider=val_provider,
                enrollment=enrollment,
                human_critic=human_critic,
                tier_sampler=tier_sampler,
            )
            stage_results[st_name] = res
            global_step_offset += st_steps
            gpu_hours = float(res["gpu_hours"])

        # Smoke test explicit resume & strictly-frozen enrollment verification
        resume_verified = False
        enrollment_frozen_verified = False
        if cfg.smoke:
            ckpt_file = output_dir / "motorflow_latest.pt"
            assert (output_dir / "motorflow_best.pt").exists(), "Missing motorflow_best.pt!"
            fresh = MotorFlowModel.from_preset(cfg.preset).to(device)
            _load_colab_checkpoint(ckpt_file, model=fresh, map_location=device, restore_rng=False)
            for p1, p2 in zip(model.parameters(), fresh.parameters()):
                assert torch.allclose(p1, p2), "Smoke resume weight mismatch!"
            resume_verified = True
            if en_snapshot is not None and enrollment is not None:
                for p0, p1 in zip(en_snapshot, enrollment.parameters()):
                    assert torch.equal(p0, p1), "Frozen enrollment parameter mutated during training!"
                enrollment_frozen_verified = True

        summary = {
            "route": "motorflow",
            "preset": cfg.preset,
            "device": str(device),
            "smoke": cfg.smoke,
            "parameters": param_counts,
            "init_from_status": init_from_status,
            "stroke_bank_entries": stroke_bank_entries,
            "enrollment_status": enrollment_status,
            "enrollment_frozen_verified": enrollment_frozen_verified,
            "human_critic_status": human_critic_status,
            "aesthetic_tiers": tier_sampler.summary(),
            "jerk_weight": float(cfg.jerk_weight),
            "corpus": corpus.summary(),
            "stages": stage_results,
            "total_gpu_hours": gpu_hours,
            "peak_vram_mb": max(
                (float(r.get("peak_vram_mb", 0.0)) for r in stage_results.values()),
                default=0.0,
            ),
            "vram_limit_gb": cfg.vram_limit_gb,
            "resume_verified": resume_verified,
            "checkpoint_path": str(output_dir / "motorflow_latest.pt"),
            "best_checkpoint_path": str(output_dir / "motorflow_best.pt"),
        }
        (output_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Optional[List[str]] = None) -> MotorFlowColabArgs:
    p = argparse.ArgumentParser(description="Colab A100 BF16 trainer for Route A (MotorFlow)")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--stage", choices=("vae", "flow", "joint", "all"), default="all")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--manifest-dir", type=str, default=None)
    p.add_argument("--train-manifest", type=str, default=None)
    p.add_argument("--val-manifest", type=str, default=None)
    p.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--init-from", type=str, default=None)
    p.add_argument("--stroke-bank", type=str, default=None)
    p.add_argument("--enrollment-ckpt", type=str, default=None)
    p.add_argument("--ref-patches-per-writer", type=int, default=8)
    p.add_argument("--cycle-style-weight", type=float, default=0.50)
    p.add_argument("--cycle-ref-patches", type=int, default=6)
    p.add_argument("--human-critic-ckpt", type=str, default=None)
    p.add_argument("--human-loss-weight", type=float, default=0.80)
    p.add_argument("--human-critic-warmup-steps", type=int, default=150)
    p.add_argument("--jerk-weight", type=float, default=0.15)
    p.add_argument("--aesthetic-manifest", type=str, default=None)
    p.add_argument("--tier-s-weight", type=float, default=3.0)
    p.add_argument("--tier-a-weight", type=float, default=1.0)
    p.add_argument("--tier-b-weight", type=float, default=0.15)
    p.add_argument("--rollout-ode-steps", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--stage1-steps", type=int, default=2000)
    p.add_argument("--stage2-steps", type=int, default=6000)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--cfg-drop-prob", type=float, default=0.1)
    p.add_argument("--content-reg-weight", type=float, default=0.15)
    p.add_argument("--style-reg-weight", type=float, default=0.15)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false", default=True)
    p.add_argument("--vram-limit-gb", type=float, default=36.0)
    p.add_argument("--max-train-samples", type=int, default=8000)
    p.add_argument("--max-val-samples", type=int, default=400)
    p.add_argument("--max-segments", type=int, default=192)
    p.add_argument("--mixed-doc-ratio", type=float, default=0.15)
    p.add_argument("--eval-every-steps", type=int, default=500)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--save-every-steps", type=int, default=500)
    p.add_argument("--save-every-minutes", type=float, default=15.0)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--auto-resume", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", default=False)
    ns = p.parse_args(argv)
    return MotorFlowColabArgs(**vars(ns))


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_args(argv)
    summary = run_motorflow_colab(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
