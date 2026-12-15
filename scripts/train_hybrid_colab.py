#!/usr/bin/env python3
"""Colab A100 BF16 real-data training script for Route C+A — MotorHybrid.

Trains the compact (~20M full) Constrained Residual Rectified Flow Transformer
(`ResidualFlowDiT`) on top of a trained Route C `MotorFieldModel` backbone
(`--motorfield-ckpt`) conditioned on a real trained `EnrollmentPipeline`
(`--enrollment-ckpt`) encoding unseen same-writer reference tiles from
CASIA-OLHWDB 2.x + Google MathWriting writer-disjoint manifests.

Pipeline:
1. Loads trained `MotorFieldModel` (`--motorfield-ckpt`) and train-writers-only
   `StrokeBank` (`--stroke-bank`).
2. Loads trained `EnrollmentPipeline` (`--enrollment-ckpt`) and renders disjoint
   same-writer reference patches via fast GPU Tier-R0 rasterization to eliminate
   latent mismatch between online training and real casual photo enrollment.
3. Optionally inspects/warm-starts compatible weights from `--diffink-dir`
   (`/content/openwriting/raw/diffink_drive/`) via `try_load_diffink_priors`.
4. Trains `ResidualFlowDiT` in BF16 with strict `Observation == MEASURED` loss
   masking, C0 knot smoothness, and variance matching (`<= 36 GB` VRAM).
5. Periodically validates 9/9 Contract v1.0 invariants on BOTH vertical slice
   and the full 586-node physics lab report, tracking `D_repeat`, residual max
   ratio (`<= 0.045`), plot anchor error (`<= 0.05` tick), latency, and atomic
   resumable checkpoints (`hybrid_latest.pt`, `hybrid_best.pt`).

Usage:
  # Fast local verification (<10s on CPU or local GPU):
  python scripts/train_hybrid_colab.py --smoke

  # Colab A100 full training:
  python scripts/train_hybrid_colab.py \
      --preset full \
      --data-root /content/openwriting \
      --motorfield-ckpt /content/openwriting/runs/motorfield/best.pt \
      --enrollment-ckpt /content/openwriting/runs/enrollment/best.pt \
      --stroke-bank /content/openwriting/processed/stroke_bank_real.npz \
      --output-dir /content/openwriting/runs/motorhybrid \
      --total-steps 2000 --grad-accum 4 --grad-checkpointing --auto-resume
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

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.compiler import (
    compile_full_physics_lab_report,
    compile_physics_lab_report,
)
from openwriting.contracts import ReferenceBatch
from openwriting.contracts.document_graph import DocumentGraph, NodeType
from openwriting.contracts.motor_ir import MotorIR, Operation
from openwriting.contracts.validation import validate
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.enrollment.pipeline import EnrollmentPipeline
from openwriting.models.hybrid import (
    MotorHybridModel,
    inspect_diffink_directory,
    try_load_diffink_priors,
)
from openwriting.models.motorflow.aesthetic import (
    AestheticTierSampler,
    compute_stroke_jerk_loss,
)
from openwriting.models.motorflow.colab_data import (
    ManifestTrainingCorpus,
    TrainingExample,
    build_smoke_manifest_corpus,
)
from openwriting.models.motorflow.train import (
    VRAMProfiler,
    build_cosine_scheduler,
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from openwriting.renderer.r0_coverage import render_r0_motor_ir

DEFAULT_DATA_ROOT = Path("/content/openwriting")
DEFAULT_OUTPUT_DIR = Path("/content/openwriting/runs/motorhybrid")
DEFAULT_MOTORFIELD_CKPT = Path("/content/openwriting/runs/motorfield/best.pt")
DEFAULT_ENROLLMENT_CKPT = Path("/content/openwriting/runs/enrollment/best.pt")
DEFAULT_STROKE_BANK = Path("/content/openwriting/processed/stroke_bank_real.npz")
DEFAULT_DIFFINK_DIR = Path("/content/openwriting/raw/diffink_drive")
LINE_STRIP_H = 96
LINE_STRIP_W = 512


@dataclass
class HybridColabArgs:
    preset: str = "full"
    data_root: str = str(DEFAULT_DATA_ROOT)
    manifest_dir: Optional[str] = None
    train_manifest: Optional[str] = None
    val_manifest: Optional[str] = None
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    motorfield_ckpt: Optional[str] = str(DEFAULT_MOTORFIELD_CKPT)
    enrollment_ckpt: Optional[str] = str(DEFAULT_ENROLLMENT_CKPT)
    stroke_bank: Optional[str] = str(DEFAULT_STROKE_BANK)
    diffink_dir: Optional[str] = str(DEFAULT_DIFFINK_DIR)
    use_diffink_priors: bool = True
    human_critic_ckpt: Optional[str] = None
    human_loss_weight: float = 0.80
    human_critic_warmup_steps: int = 150
    cycle_style_weight: float = 0.40
    cycle_ref_patches: int = 6
    jerk_weight: float = 0.15
    aesthetic_manifest: Optional[str] = None
    tier_s_weight: float = 3.0
    tier_a_weight: float = 1.0
    tier_b_weight: float = 0.15
    repeat_var_weight: float = 0.25
    critic_ode_steps: int = 2
    device: str = "auto"
    total_steps: int = 2000
    warmup_steps: int = 150
    lr: float = 2e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    grad_accum: int = 4
    cfg_drop_prob: float = 0.1
    c0_weight: float = 0.15
    var_weight: float = 0.05
    freeze_backbone: bool = True
    unfreeze_backbone_after_steps: int = -1
    backbone_lr_scale: float = 0.1
    backbone_loss_weight: float = 0.2
    freeze_enrollment: bool = True
    unfreeze_enrollment_after_steps: int = -1
    enrollment_lr_scale: float = 0.1
    use_enrollment_conditioning: bool = True
    ref_patches_per_writer: int = 8
    grad_checkpointing: bool = True
    use_bf16: bool = True
    vram_limit_gb: float = 36.0
    max_train_samples: int = 6000
    max_val_samples: int = 300
    max_segments: int = 192
    mixed_doc_ratio: float = 0.10
    eval_every_steps: int = 250
    eval_samples: int = 4
    save_every_steps: int = 250
    save_every_minutes: float = 15.0
    resume: Optional[str] = None
    auto_resume: bool = False
    seed: int = 42
    smoke: bool = False


def _save_hybrid_checkpoint(
    path: Path,
    *,
    model: MotorHybridModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    gpu_hours: float,
    args_dict: Dict[str, Any],
    metrics: Dict[str, Any],
    enrollment: Optional[EnrollmentPipeline] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "route": "motorhybrid",
        "preset": model.config.preset,
        "step": int(step),
        "gpu_hours": float(gpu_hours),
        "model_state_dict": model.state_dict(),
        "residual_flow_state_dict": model.residual_flow.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_config": args_dict,
        "rng_state": capture_rng_state(),
        "metrics": metrics,
    }
    if enrollment is not None and any(p.requires_grad for p in enrollment.parameters()):
        payload["enrollment_state_dict"] = enrollment.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def _load_hybrid_checkpoint(
    path: Path,
    *,
    model: MotorHybridModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    enrollment: Optional[EnrollmentPipeline] = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
    elif "residual_flow_state_dict" in ckpt:
        model.residual_flow.load_state_dict(ckpt["residual_flow_state_dict"], strict=False)
    if enrollment is not None and "enrollment_state_dict" in ckpt:
        enrollment.load_state_dict(ckpt["enrollment_state_dict"], strict=False)
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng and "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return ckpt


def _load_enrollment_pipeline(
    ckpt_path: Optional[str],
    *,
    preset: str,
    device: torch.device,
) -> Tuple[Optional[EnrollmentPipeline], str]:
    """Load trained EnrollmentPipeline checkpoint cleanly (or tiny pipeline in smoke)."""
    if ckpt_path is None:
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
    return pipe, f"loaded:{p} (preset={enroll_preset}, missing={len(res.missing_keys)})"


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
    """Differentiable GPU Tier-R0 rasterizer -> `(1, 1, 96, 512)` ink-absorption strip in `[0, 1]`."""
    device = bezier_mm.device
    op_l = operation.long()
    contact = (op_l != int(Operation.AIR_MOVE)) & (op_l != int(Operation.LIFT))
    if not bool(contact.any().item()):
        return torch.zeros((1, 1, strip_h, strip_w), device=device, dtype=torch.float32)

    c_bez = bezier_mm[contact].float()
    c_press = pressure[contact].float()
    c_op = op_l[contact]

    # Detached tight physical bounding box keeps scale well-conditioned while strokes carry grads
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
        tile_w_mm = float(strip_w) * mm_per_px
        tile_h_mm = float(strip_h) * mm_per_px
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        origin = (cx - 0.5 * tile_w_mm, cy - 0.5 * tile_h_mm)

    sub_dict = {
        "bezier_mm": c_bez,
        "pressure": c_press,
        "operation": c_op,
    }
    r0 = render_r0_motor_ir(
        sub_dict,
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
        cov = r0.coverage.clamp(0.0, 1.0).unsqueeze(0)  # [1, H, W]
        hw_list.append(cov)
        rgb_list.append(r0.rgb_linear.clamp(0.0, 1.0))  # [3, H, W]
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
    hw_t = torch.stack(hw_list, dim=0).unsqueeze(0)  # [1, K, 1, H, W]
    rgb_t = torch.stack(rgb_list, dim=0).unsqueeze(0)  # [1, K, 3, H, W]
    occ_t = torch.zeros((1, k, 1, patch_px, patch_px), device=device, dtype=torch.float32)
    valid_t = torch.ones((1, k), device=device, dtype=torch.bool)
    box_t = torch.stack(box_list, dim=0).unsqueeze(0)  # [1, K, 4]
    line_id_t = torch.zeros((1, k), device=device, dtype=torch.int32)
    content_id_t = torch.full((1, k), -1, device=device, dtype=torch.int32)
    content_conf_t = torch.zeros((1, k), device=device, dtype=torch.float32)
    line_feat_t = torch.zeros((1, 1, 128), device=device, dtype=torch.float32)
    line_valid_t = torch.ones((1, 1), device=device, dtype=torch.bool)
    return ReferenceBatch(
        rgb=rgb_t,
        handwriting=hw_t,
        occlusion=occ_t,
        valid=valid_t,
        box_xyxy=box_t,
        line_id=line_id_t,
        content_id=content_id_t,
        content_conf=content_conf_t,
        skeleton=hw_t,
        line_features=line_feat_t,
        line_valid=line_valid_t,
    )


def compute_cycle_style_loss(
    enrollment: EnrollmentPipeline,
    ref_batch_pred: Optional[ReferenceBatch],
    target_writer: WriterPosterior,
) -> Tuple[torch.Tensor, float]:
    """Leak-free cycle-consistent style loss via frozen EnrollmentPipeline.reference_encoder."""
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
    total = l_cos + 0.25 * l_mean + 0.15 * l_rhy
    return total, float(cos.detach().item())


@torch.no_grad()
def render_motor_ir_line_strip(
    motor_ir: MotorIR,
    graph: Optional[DocumentGraph] = None,
    *,
    device: torch.device = torch.device("cpu"),
    strip_h: int = LINE_STRIP_H,
    strip_w: int = LINE_STRIP_W,
) -> torch.Tensor:
    """Render one representative handwritten line from a MotorIR into `(1, 1, 96, 512)`."""
    contact = motor_ir.is_contact_mask()
    if not np.any(contact):
        return torch.zeros((1, 1, strip_h, strip_w), device=device, dtype=torch.float32)

    sel_mask = contact
    # If full-page graph with multiple LINE nodes, pick the densest prose LINE
    if graph is not None:
        line_nodes = graph.nodes_of_type(NodeType.LINE).tolist()
        best_line_mask: Optional[np.ndarray] = None
        best_count = 0
        for lid in line_nodes:
            child_nids = {
                nid for nid in range(graph.num_nodes) if int(graph.parent_id[nid]) == int(lid)
            }
            if not child_nids:
                continue
            m = contact & np.isin(motor_ir.node_id, list(child_nids))
            cnt = int(m.sum())
            if cnt > best_count:
                best_count = cnt
                best_line_mask = m
        if best_line_mask is not None and best_count >= 4:
            sel_mask = best_line_mask

    bez = torch.from_numpy(motor_ir.bezier_mm[sel_mask]).to(device=device, dtype=torch.float32)
    press = torch.from_numpy(motor_ir.pressure[sel_mask]).to(device=device, dtype=torch.float32)
    op = torch.from_numpy(motor_ir.operation[sel_mask].astype(np.int64)).to(device=device)
    return render_differentiable_line_strip(
        bez, press, op, strip_h=strip_h, strip_w=strip_w, samples_per_segment=8
    )


@torch.no_grad()
def render_motor_ir_to_reference_batch(
    graph: DocumentGraph,
    motor_ir: MotorIR,
    *,
    max_patches: int = 8,
    patch_px: int = 96,
    device: torch.device = torch.device("cpu"),
) -> ReferenceBatch:
    """Fast GPU Tier-R0 render of glyph crops from a same-writer MotorIR into a ReferenceBatch."""
    contact_mask = motor_ir.is_contact_mask()
    if not np.any(contact_mask):
        return ReferenceBatch(
            rgb=torch.ones((1, 1, 3, patch_px, patch_px), device=device, dtype=torch.float32) * 0.97,
            handwriting=torch.zeros((1, 1, 1, patch_px, patch_px), device=device, dtype=torch.float32),
            occlusion=torch.zeros((1, 1, 1, patch_px, patch_px), device=device, dtype=torch.float32),
            valid=torch.zeros((1, 1), device=device, dtype=torch.bool),
            box_xyxy=torch.zeros((1, 1, 4), device=device, dtype=torch.float32),
            line_id=torch.zeros((1, 1), device=device, dtype=torch.int32),
            content_id=torch.full((1, 1), -1, device=device, dtype=torch.int32),
            content_conf=torch.zeros((1, 1), device=device, dtype=torch.float32),
            skeleton=torch.zeros((1, 1, 1, patch_px, patch_px), device=device, dtype=torch.float32),
            line_features=torch.zeros((1, 1, 128), device=device, dtype=torch.float32),
            line_valid=torch.zeros((1, 1), device=device, dtype=torch.bool),
        )

    # Collect unique glyph nodes present in motor_ir
    seen: set[int] = set()
    node_ids: List[int] = []
    for nid in motor_ir.node_id[contact_mask].tolist():
        ni = int(nid)
        if ni not in seen and 0 <= ni < graph.num_nodes:
            seen.add(ni)
            node_ids.append(ni)

    # Subsample evenly up to max_patches (<= 64 per Frozen Contract v1.0)
    cap = min(max(int(max_patches), 1), 64)
    if len(node_ids) > cap:
        idxs = np.linspace(0, len(node_ids) - 1, cap, dtype=int)
        node_ids = [node_ids[int(i)] for i in idxs]

    k = max(len(node_ids), 1)
    rgb = torch.ones((1, k, 3, patch_px, patch_px), device=device, dtype=torch.float32) * 0.97
    hw = torch.zeros((1, k, 1, patch_px, patch_px), device=device, dtype=torch.float32)
    occ = torch.zeros((1, k, 1, patch_px, patch_px), device=device, dtype=torch.float32)
    valid = torch.zeros((1, k), device=device, dtype=torch.bool)
    box_xyxy = torch.zeros((1, k, 4), device=device, dtype=torch.float32)
    line_id = torch.zeros((1, k), device=device, dtype=torch.int32)
    content_id = torch.full((1, k), -1, device=device, dtype=torch.int32)
    content_conf = torch.zeros((1, k), device=device, dtype=torch.float32)

    for pi, nid in enumerate(node_ids):
        seg_mask = contact_mask & (motor_ir.node_id == nid)
        if not np.any(seg_mask):
            continue
        sub_bez = motor_ir.bezier_mm[seg_mask]
        pts = sub_bez.reshape(-1, 2)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        span = max(x1 - x0, y1 - y0, 2.0)
        pad = 0.18 * span
        tile_span = span + 2.0 * pad
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        origin = (cx - 0.5 * tile_span, cy - 0.5 * tile_span)
        dpi = float(patch_px * 25.4 / max(tile_span, 1.0))

        sub_dict = {
            "bezier_mm": torch.from_numpy(sub_bez).to(device=device, dtype=torch.float32),
            "pressure": torch.from_numpy(motor_ir.pressure[seg_mask]).to(
                device=device, dtype=torch.float32
            ),
            "operation": torch.from_numpy(motor_ir.operation[seg_mask].astype(np.int64)).to(
                device=device
            ),
        }
        r0 = render_r0_motor_ir(
            sub_dict,
            tile_origin_mm=origin,
            tile_size_px=(patch_px, patch_px),
            dpi=dpi,
            width_mm=0.28,
            samples_per_segment=12,
            dtype=torch.float32,
            device=device,
        )
        cov = r0.coverage.clamp(0.0, 1.0)
        hw[0, pi, 0] = cov
        rgb[0, pi] = r0.rgb_linear.clamp(0.0, 1.0)
        valid[0, pi] = True
        box_xyxy[0, pi] = torch.tensor(
            [x0 / 210.0, y0 / 297.0, x1 / 210.0, y1 / 297.0],
            device=device,
            dtype=torch.float32,
        ).clamp(0.0, 1.0)

    has_any = bool(valid.any().item())
    line_features = torch.zeros((1, 1, 128), device=device, dtype=torch.float32)
    line_valid = torch.tensor([[has_any]], device=device, dtype=torch.bool)
    return ReferenceBatch(
        rgb=rgb,
        handwriting=hw,
        occlusion=occ,
        valid=valid,
        box_xyxy=box_xyxy,
        line_id=line_id,
        content_id=content_id,
        content_conf=content_conf,
        skeleton=hw.clone(),
        line_features=line_features,
        line_valid=line_valid,
    )


class SameWriterReferenceProvider:
    """Pairs each training sample with an unseen same-writer ReferenceBatch -> EnrollmentPipeline."""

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
        self._ref_cache: Dict[int, ReferenceBatch] = {}

    def get_writer_posterior(
        self,
        target_idx: int,
        rng: np.random.Generator,
        *,
        allow_grad: bool = False,
    ) -> WriterPosterior:
        ex = self.examples[target_idx]
        if self.enrollment is None:
            return ex.writer.to_torch(device=self.device)

        # Pick a disjoint reference line of the SAME writer when available
        ref_idx = target_idx
        if ex.writer_id and ex.writer_id in self.by_writer:
            pool = [i for i in self.by_writer[ex.writer_id] if i != target_idx]
            if pool:
                ref_idx = int(pool[int(rng.integers(0, len(pool)))])

        ref_batch = self._ref_cache.get(ref_idx)
        if ref_batch is None:
            ref_ex = self.examples[ref_idx]
            ref_batch = render_motor_ir_to_reference_batch(
                ref_ex.graph,
                ref_ex.motor_ir,
                max_patches=self.max_patches,
                patch_px=96,
                device=self.device,
            )
            # Cap RAM/VRAM cache to 256 writer references
            if len(self._ref_cache) < 256:
                self._ref_cache[ref_idx] = ref_batch

        if allow_grad:
            writer_post = self.enrollment.reference_encoder(ref_batch)
        else:
            with torch.no_grad():
                writer_post = self.enrollment.reference_encoder(ref_batch)
        return writer_post


def _measure_repeat_diversity(graph: DocumentGraph, motor_ir: MotorIR) -> float:
    """Compute mean normalized Chamfer distance across repeated instances of identical characters."""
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
            cd = 0.5 * (float(dmat.min(axis=1).mean()) + float(dmat.min(axis=0).mean()))
            dists.append(cd)
    return float(np.mean(dists)) if dists else 0.0


@torch.no_grad()
def evaluate_hybrid(
    model: MotorHybridModel,
    corpus: ManifestTrainingCorpus,
    *,
    device: torch.device,
    num_samples: int = 4,
    seed: int = 42,
    val_provider: Optional[SameWriterReferenceProvider] = None,
    human_critic: Optional[Any] = None,
) -> Dict[str, float]:
    """Validate MotorHybrid on held-out split + vertical slice + full 586-node physics lab report."""
    was_training = model.training
    model.eval()
    val_items = corpus.iter_val(max_items=num_samples, device=device)
    rng = np.random.default_rng(seed + 555)

    flow_losses: List[float] = []
    p_human_hybrid_list: List[float] = []
    p_human_base_list: List[float] = []
    val_pass = 0
    max_anchor = 0.0
    max_res_ratio = 0.0
    ode_times_ms: List[float] = []

    try:
        for i, (graph, gt_ir, fallback_writer) in enumerate(val_items):
            writer = (
                val_provider.get_writer_posterior(i % len(val_provider.examples), rng, allow_grad=False)
                if (val_provider is not None and val_provider.examples)
                else fallback_writer
            )
            loss_out = model.compute_training_loss(
                graph, gt_ir, writer, seed=seed + i, cfg_drop_prob=0.0, train_backbone=False
            )
            flow_losses.append(float(loss_out["loss"].item()))

            t0 = time.perf_counter()
            gen_ir = model.generate(graph, writer, seed=seed + i, ode_steps=4)
            ode_times_ms.append((time.perf_counter() - t0) * 1000.0)

            rep = validate(graph, gen_ir)
            if rep.passed:
                val_pass += 1
            max_anchor = max(
                max_anchor, float(rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0)
            )
            max_res_ratio = max(
                max_res_ratio, float(gen_ir.metadata.get("residual_max_ratio", 0.0))
            )

            if human_critic is not None:
                base_ir = model.generate(
                    graph, writer, seed=seed + i, ode_steps=4, residual_scale=0.0
                )
                strip_h = render_motor_ir_line_strip(gen_ir, graph, device=device)
                strip_b = render_motor_ir_line_strip(base_ir, graph, device=device)
                p_human_hybrid_list.append(float(human_critic(strip_h)["prob_human"].mean().item()))
                p_human_base_list.append(float(human_critic(strip_b)["prob_human"].mean().item()))

        # Contract v1.0 & repeat-diversity check on vertical slice + full physics lab report
        ref_writer = val_items[0][2]
        v_graph = compile_physics_lab_report()
        v_ir_hybrid = model.generate(v_graph, ref_writer, seed=seed, ode_steps=4, residual_scale=1.0)
        v_rep = validate(v_graph, v_ir_hybrid)
        max_anchor = max(
            max_anchor, float(v_rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0)
        )
        max_res_ratio = max(
            max_res_ratio, float(v_ir_hybrid.metadata.get("residual_max_ratio", 0.0))
        )

        f_graph = compile_full_physics_lab_report()
        t_f0 = time.perf_counter()
        f_ir = model.generate(f_graph, ref_writer, seed=seed, ode_steps=4, residual_scale=1.0)
        full_ms = (time.perf_counter() - t_f0) * 1000.0
        f_rep = validate(f_graph, f_ir)
        max_anchor = max(
            max_anchor, float(f_rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0)
        )
        max_res_ratio = max(
            max_res_ratio, float(f_ir.metadata.get("residual_max_ratio", 0.0))
        )

        f_ir_base = model.generate(f_graph, ref_writer, seed=seed, ode_steps=4, residual_scale=0.0)
        d_rep_hybrid = _measure_repeat_diversity(f_graph, f_ir)
        d_rep_base = _measure_repeat_diversity(f_graph, f_ir_base)

        if human_critic is not None:
            strip_fh = render_motor_ir_line_strip(f_ir, f_graph, device=device)
            strip_fb = render_motor_ir_line_strip(f_ir_base, f_graph, device=device)
            p_human_hybrid_list.append(float(human_critic(strip_fh)["prob_human"].mean().item()))
            p_human_base_list.append(float(human_critic(strip_fb)["prob_human"].mean().item()))
    finally:
        if was_training:
            model.train()

    n = max(len(val_items), 1)
    out = {
        "val_flow_loss": float(np.mean(flow_losses)) if flow_losses else 0.0,
        "val_9of9_pass_rate": float(val_pass) / float(n),
        "val_vertical_slice_passed": 1.0 if v_rep.passed else 0.0,
        "val_full_report_passed": 1.0 if f_rep.passed else 0.0,
        "val_ode_4step_ms": float(np.mean(ode_times_ms)) if ode_times_ms else 0.0,
        "val_full_report_ms": full_ms,
        "val_max_anchor_err_ticks": max_anchor,
        "val_max_residual_ratio": max_res_ratio,
        "val_d_repeat_hybrid": d_rep_hybrid,
        "val_d_repeat_base": d_rep_base,
    }
    if p_human_hybrid_list:
        out["val_p_human_hybrid"] = float(np.mean(p_human_hybrid_list))
        out["val_p_human_base"] = float(np.mean(p_human_base_list))
    return out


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


def run_hybrid_colab(cfg: HybridColabArgs) -> Dict[str, Any]:
    """Execute full or smoke BF16 MotorHybrid training with enrollment conditioning."""
    seed_everything(cfg.seed)
    device = _resolve_train_device(cfg.device, smoke=cfg.smoke)

    tmp_ctx = None
    if cfg.smoke:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ow_hybrid_smoke_")
        smoke_root = Path(tmp_ctx.name)
        output_dir = smoke_root / "runs" / "motorhybrid"
        corpus = build_smoke_manifest_corpus(
            smoke_root / "data", num_train=4, num_val=2, seed=cfg.seed
        )
        cfg.preset = "tiny"
        cfg.total_steps = min(cfg.total_steps, 4)
        cfg.warmup_steps = 1
        cfg.grad_accum = 2
        cfg.eval_every_steps = 2
        cfg.eval_samples = 2
        cfg.save_every_steps = 2
        cfg.ref_patches_per_writer = 4
        cfg.mixed_doc_ratio = 0.0
        # Create tiny temporary motorfield & enrollment checkpoints to verify real reload path
        mf_smoke_path = smoke_root / "motorfield_smoke.pt"
        en_smoke_path = smoke_root / "enrollment_smoke.pt"
        tmp_mf = MotorHybridModel.from_preset("tiny")
        torch.save({"model_state_dict": tmp_mf.backbone.state_dict()}, mf_smoke_path)
        tmp_en = EnrollmentPipeline(preset="tiny")
        torch.save({"preset": "tiny", "pipeline": tmp_en.state_dict()}, en_smoke_path)
        cfg.motorfield_ckpt = str(mf_smoke_path)
        cfg.enrollment_ckpt = str(en_smoke_path)
        cfg.stroke_bank = None
        cfg.diffink_dir = str(smoke_root / "diffink_empty")
        cfg.human_critic_warmup_steps = 0
        # If HumanVsAICritic is available, exercise differentiable critic guidance in --smoke
        if cfg.human_critic_ckpt is None:
            try:
                from openwriting.verification.human_critic import HumanVsAICritic

                hc_smoke_path = smoke_root / "human_critic_smoke.pt"
                tmp_hc = HumanVsAICritic(preset="smoke")
                tmp_hc.save_checkpoint(hc_smoke_path)
                cfg.human_critic_ckpt = str(hc_smoke_path)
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
            aes_smoke_path = smoke_root / "aesthetic_tiers_smoke.json"
            aes_smoke_path.write_text(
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
            cfg.aesthetic_manifest = str(aes_smoke_path)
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

        model = MotorHybridModel.from_preset(
            cfg.preset, freeze_backbone=cfg.freeze_backbone
        ).to(device)
        model.set_gradient_checkpointing(cfg.grad_checkpointing)

        # 1. Load trained Route C MotorField backbone checkpoint
        backbone_load_status = "fresh"
        if cfg.motorfield_ckpt and Path(cfg.motorfield_ckpt).exists():
            miss, unexp = model.load_motorfield_checkpoint(
                cfg.motorfield_ckpt, map_location=device, strict=False
            )
            backbone_load_status = (
                f"loaded:{cfg.motorfield_ckpt} (missing={len(miss)}, unexpected={len(unexp)})"
            )

        # 2. Load real train-writers-only StrokeBank cache
        stroke_bank_entries = 0
        if cfg.stroke_bank and Path(cfg.stroke_bank).exists():
            stroke_bank_entries = model.load_stroke_bank(cfg.stroke_bank)

        # 3. Optional DiffInk pretrained weight inspection / adapter hook
        diffink_report: Dict[str, Any] = {}
        if cfg.diffink_dir:
            if cfg.use_diffink_priors:
                rep = try_load_diffink_priors(model.residual_flow, cfg.diffink_dir)
            else:
                rep = inspect_diffink_directory(cfg.diffink_dir)
            diffink_report = rep.to_dict()

        # 4. Load trained EnrollmentPipeline for real same-writer reference conditioning
        enrollment: Optional[EnrollmentPipeline] = None
        enrollment_status = "disabled"
        if cfg.use_enrollment_conditioning:
            enrollment, enrollment_status = _load_enrollment_pipeline(
                cfg.enrollment_ckpt, preset=cfg.preset, device=device
            )
            if enrollment is not None:
                for p in enrollment.parameters():
                    p.requires_grad_(not cfg.freeze_enrollment)
                if cfg.freeze_enrollment:
                    enrollment.eval()
        en_snapshot = (
            [p.detach().clone() for p in enrollment.parameters()]
            if (cfg.smoke and enrollment is not None and cfg.freeze_enrollment and cfg.unfreeze_enrollment_after_steps < 0)
            else None
        )

        # 5. Lazily load frozen HumanVsAICritic for amplified casualness guidance
        human_critic, human_critic_status = _load_human_critic_lazy(
            cfg.human_critic_ckpt, device=device
        )
        tier_sampler = AestheticTierSampler(
            corpus.train_examples,
            cfg.aesthetic_manifest,
            tier_s_weight=cfg.tier_s_weight,
            tier_a_weight=cfg.tier_a_weight,
            tier_b_weight=cfg.tier_b_weight,
        )
        print(
            f"[MotorHybrid P4] preset={cfg.preset} device={device} "
            f"backbone={backbone_load_status} stroke_bank_entries={stroke_bank_entries} "
            f"enrollment={enrollment_status} human_critic={human_critic_status} "
            f"aesthetic_tiers={tier_sampler.summary()['tier_counts']} "
            f"jerk_weight={cfg.jerk_weight:.3f} corpus={corpus.summary()}",
            flush=True,
        )

        train_ref_provider = SameWriterReferenceProvider(
            corpus.train_examples,
            enrollment,
            max_patches=cfg.ref_patches_per_writer,
            device=device,
        )
        val_ref_provider = SameWriterReferenceProvider(
            corpus.val_examples if corpus.val_examples else corpus.train_examples,
            enrollment,
            max_patches=cfg.ref_patches_per_writer,
            device=device,
        )

        # Build parameter groups (ResidualFlow full LR + optional low-LR backbone/enrollment)
        param_groups: List[Dict[str, Any]] = [
            {
                "params": list(model.residual_flow.parameters()),
                "lr": cfg.lr,
                "name": "residual_flow",
            }
        ]
        if not cfg.freeze_backbone or cfg.unfreeze_backbone_after_steps >= 0:
            param_groups.append(
                {
                    "params": list(model.backbone.parameters()),
                    "lr": cfg.lr * cfg.backbone_lr_scale,
                    "name": "backbone",
                }
            )
        if enrollment is not None and (
            not cfg.freeze_enrollment or cfg.unfreeze_enrollment_after_steps >= 0
        ):
            param_groups.append(
                {
                    "params": list(enrollment.reference_encoder.parameters()),
                    "lr": cfg.lr * cfg.enrollment_lr_scale,
                    "name": "enrollment",
                }
            )

        optimizer = AdamW(
            param_groups,
            lr=cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=cfg.weight_decay,
        )
        warmup = min(cfg.warmup_steps, max(1, cfg.total_steps // 10))
        scheduler = build_cosine_scheduler(
            optimizer,
            warmup_steps=warmup,
            total_steps=cfg.total_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )

        resume_path: Optional[Path] = None
        if cfg.resume:
            resume_path = Path(cfg.resume)
        elif cfg.auto_resume and (output_dir / "hybrid_latest.pt").exists():
            resume_path = output_dir / "hybrid_latest.pt"

        start_step = 0
        prior_gpu_hours = 0.0
        if resume_path is not None and resume_path.exists():
            ckpt = _load_hybrid_checkpoint(
                resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                enrollment=enrollment,
                map_location=device,
                restore_rng=True,
            )
            start_step = int(ckpt.get("step", 0))
            prior_gpu_hours = float(ckpt.get("gpu_hours", 0.0))

        profiler = VRAMProfiler(device)
        use_bf16 = bool(
            cfg.use_bf16
            and device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        vram_limit_mb = cfg.vram_limit_gb * 1024.0
        grad_accum = max(1, int(cfg.grad_accum))

        model.train()
        if cfg.freeze_backbone:
            model.backbone.eval()

        t_start = time.perf_counter()
        last_save_wall = t_start
        history: List[Dict[str, Any]] = []
        last_val: Dict[str, float] = {}
        samples_seen = 0
        best_loss = float("inf")
        best_val_loss = float("inf")
        best_ckpt = output_dir / "hybrid_best.pt"

        for step in range(start_step, cfg.total_steps):
            # Optional scheduled unfreezing
            if (
                cfg.unfreeze_backbone_after_steps >= 0
                and step == cfg.unfreeze_backbone_after_steps
                and model.config.freeze_backbone
            ):
                model.set_backbone_trainable(True)
                model.backbone.train()
            if (
                enrollment is not None
                and cfg.unfreeze_enrollment_after_steps >= 0
                and step == cfg.unfreeze_enrollment_after_steps
            ):
                for p in enrollment.reference_encoder.parameters():
                    p.requires_grad_(True)
                enrollment.reference_encoder.train()

            train_bb_now = not model.config.freeze_backbone
            train_en_now = (
                enrollment is not None
                and any(p.requires_grad for p in enrollment.reference_encoder.parameters())
            )

            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_geom = 0.0
            accum_c0 = 0.0
            accum_var = 0.0
            accum_rep_var = 0.0
            accum_human = 0.0
            accum_p_human = 0.0
            human_micros = 0
            accum_cycle = 0.0
            accum_cycle_cos = 0.0
            cycle_micros = 0
            accum_jerk = 0.0
            jerk_micros = 0

            # Warmup ramp for amplified Human-vs-AI critic supervision
            w_human = 0.0
            if human_critic is not None and cfg.human_loss_weight > 0.0:
                if cfg.human_critic_warmup_steps <= 0:
                    w_human = float(cfg.human_loss_weight)
                else:
                    w_human = float(cfg.human_loss_weight) * min(
                        1.0, float(step + 1) / float(cfg.human_critic_warmup_steps)
                    )
            w_cycle = (
                float(cfg.cycle_style_weight)
                if (enrollment is not None and cfg.cycle_style_weight > 0.0)
                else 0.0
            )
            need_rollout = (w_human > 0.0 or w_cycle > 0.0)

            for micro in range(grad_accum):
                sample_idx = step * grad_accum + micro
                rng = np.random.default_rng(cfg.seed + sample_idx * 7919)
                use_mixed = (not corpus.train_examples) or (
                    cfg.mixed_doc_ratio > 0.0 and float(rng.random()) < cfg.mixed_doc_ratio
                )
                if use_mixed:
                    graph, motor_ir, writer = corpus.sample_train(sample_idx, device=device)
                else:
                    ex_idx = tier_sampler.sample_index(rng)
                    ex = corpus.train_examples[ex_idx]
                    graph = ex.graph
                    motor_ir = ex.motor_ir
                    writer = train_ref_provider.get_writer_posterior(
                        ex_idx, rng, allow_grad=train_en_now
                    )

                do_human = (w_human > 0.0 and human_critic is not None)
                do_cycle = (
                    w_cycle > 0.0
                    and enrollment is not None
                    and (not use_mixed)
                    and (not train_en_now)
                )
                do_jerk = float(cfg.jerk_weight) > 0.0
                micro_rollout = do_human or do_cycle or do_jerk

                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        losses = model.compute_training_loss(
                            graph,
                            motor_ir,
                            writer,
                            seed=cfg.seed + sample_idx,
                            cfg_drop_prob=cfg.cfg_drop_prob,
                            c0_weight=cfg.c0_weight,
                            var_weight=cfg.var_weight,
                            repeat_var_weight=cfg.repeat_var_weight,
                            train_backbone=train_bb_now,
                            backbone_loss_weight=cfg.backbone_loss_weight,
                            return_base_info=micro_rollout,
                        )
                else:
                    losses = model.compute_training_loss(
                        graph,
                        motor_ir,
                        writer,
                        seed=cfg.seed + sample_idx,
                        cfg_drop_prob=cfg.cfg_drop_prob,
                        c0_weight=cfg.c0_weight,
                        var_weight=cfg.var_weight,
                        repeat_var_weight=cfg.repeat_var_weight,
                        train_backbone=train_bb_now,
                        backbone_loss_weight=cfg.backbone_loss_weight,
                        return_base_info=micro_rollout,
                    )

                step_loss = losses["loss"]

                # Differentiable 2-step rollout shared by Human-vs-AI critic + Cycle-Style loss
                if micro_rollout and motor_ir.num_segments > 0:
                    if use_bf16:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            rollout = model.rollout_differentiable_residual(
                                graph,
                                motor_ir,
                                writer,
                                ode_steps=cfg.critic_ode_steps,
                                seed=cfg.seed + sample_idx,
                                base_info=losses.get("base_info"),
                            )
                    else:
                        rollout = model.rollout_differentiable_residual(
                            graph,
                            motor_ir,
                            writer,
                            ode_steps=cfg.critic_ode_steps,
                            seed=cfg.seed + sample_idx,
                            base_info=losses.get("base_info"),
                        )
                    with torch.amp.autocast("cuda", enabled=False):
                        if do_jerk:
                            l_jerk = compute_stroke_jerk_loss(
                                rollout["bezier_mm"],
                                rollout["stroke_id"],
                                rollout["operation"],
                                rollout["node_id"],
                            )
                            step_loss = step_loss + float(cfg.jerk_weight) * l_jerk.float()
                            accum_jerk += float(l_jerk.detach().item())
                            jerk_micros += 1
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
                        if do_cycle:
                            pred_ref = render_differentiable_reference_batch(
                                graph,
                                rollout["bezier_mm"],
                                rollout["pressure"],
                                rollout["operation"],
                                rollout["node_id"],
                                max_patches=cfg.cycle_ref_patches,
                            )
                            l_cyc, cyc_cos = compute_cycle_style_loss(
                                enrollment, pred_ref, writer
                            )
                            step_loss = step_loss + w_cycle * l_cyc.float()
                            accum_cycle += float(l_cyc.detach().item())
                            accum_cycle_cos += cyc_cos
                            cycle_micros += 1

                (step_loss / float(grad_accum)).backward()
                accum_loss += float(step_loss.detach().item()) / float(grad_accum)
                accum_geom += float(losses["loss_flow_geom"].item()) / float(grad_accum)
                accum_c0 += float(losses["loss_c0_smooth"].item()) / float(grad_accum)
                accum_var += float(losses["loss_var_match"].item()) / float(grad_accum)
                accum_rep_var += float(losses["loss_repeat_var"].item()) / float(grad_accum)
                samples_seen += 1

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if enrollment is not None and train_en_now:
                trainable_params.extend(
                    p for p in enrollment.reference_encoder.parameters() if p.requires_grad
                )
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip).item()
            )
            optimizer.step()
            scheduler.step()

            elapsed_sec = max(time.perf_counter() - t_start, 1e-6)
            steps_done = step - start_step + 1
            gpu_hours = prior_gpu_hours + elapsed_sec / 3600.0
            vram = profiler.snapshot()

            if vram["peak_allocated_mb"] > vram_limit_mb:
                raise RuntimeError(
                    f"MotorHybrid peak VRAM {vram['peak_allocated_mb']:.1f} MB exceeded "
                    f"limit {vram_limit_mb:.1f} MB ({cfg.vram_limit_gb} GB)"
                )

            rec: Dict[str, Any] = {
                "route": "motorhybrid",
                "step": step + 1,
                "loss": accum_loss,
                "loss_flow_geom": accum_geom,
                "loss_c0_smooth": accum_c0,
                "loss_var_match": accum_var,
                "loss_repeat_var": accum_rep_var,
                "loss_human": accum_human / float(max(human_micros, 1)),
                "p_human_train": accum_p_human / float(max(human_micros, 1)),
                "w_human": w_human,
                "loss_cycle_style": accum_cycle / float(max(cycle_micros, 1)),
                "cycle_style_cos": accum_cycle_cos / float(max(cycle_micros, 1)),
                "loss_jerk": accum_jerk / float(max(jerk_micros, 1)),
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm": grad_norm,
                "steps_per_sec": steps_done / elapsed_sec,
                "samples_per_sec": samples_seen / elapsed_sec,
                "gpu_hours": gpu_hours,
                "peak_vram_mb": vram["peak_allocated_mb"],
            }

            eval_due = cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0
            if eval_due:
                last_val = evaluate_hybrid(
                    model,
                    corpus,
                    device=device,
                    num_samples=cfg.eval_samples,
                    seed=cfg.seed + step * 13,
                    val_provider=val_ref_provider,
                    human_critic=human_critic,
                )
                rec.update(last_val)
                if last_val["val_flow_loss"] < best_val_loss:
                    best_val_loss = last_val["val_flow_loss"]
                    _save_hybrid_checkpoint(
                        best_ckpt,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step + 1,
                        gpu_hours=gpu_hours,
                        args_dict=asdict(cfg),
                        metrics=rec,
                        enrollment=enrollment,
                    )

            history.append(rec)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            if (step + 1) == 1 or (step + 1) % 25 == 0 or eval_due or (step + 1) == cfg.total_steps:
                val_str = ""
                if eval_due and last_val:
                    val_str = (
                        f" | val_loss={last_val.get('val_flow_loss', 0.0):.4f}"
                        f" d_rep={last_val.get('val_d_repeat_hybrid', 0.0):.4f}"
                        f"(base={last_val.get('val_d_repeat_base', 0.0):.4f})"
                        f" p_hum={last_val.get('val_p_human_hybrid', -1.0):.3f}"
                        f" full_ok={bool(last_val.get('val_full_report_passed', 0.0))}"
                    )
                print(
                    f"[MotorHybrid step {step + 1}/{cfg.total_steps}] "
                    f"loss={accum_loss:.4f} geom={accum_geom:.4f} c0={accum_c0:.4f} "
                    f"rep_var={accum_rep_var:.4f} l_hum={rec['loss_human']:.4f} "
                    f"p_hum={rec['p_human_train']:.3f} w_hum={w_human:.2f} "
                    f"jerk={rec['loss_jerk']:.4f} "
                    f"lr={rec['lr']:.2e} vram={vram['peak_allocated_mb']:.0f}MB "
                    f"sps={rec['steps_per_sec']:.2f}{val_str}",
                    flush=True,
                )

            if accum_loss < best_loss:
                best_loss = accum_loss

            now_wall = time.perf_counter()
            time_due = (
                cfg.save_every_minutes > 0.0
                and (now_wall - last_save_wall) >= cfg.save_every_minutes * 60.0
            )
            step_due = cfg.save_every_steps > 0 and (step + 1) % cfg.save_every_steps == 0
            if step_due or time_due:
                _save_hybrid_checkpoint(
                    output_dir / "hybrid_latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step + 1,
                    gpu_hours=gpu_hours,
                    args_dict=asdict(cfg),
                    metrics=rec,
                    enrollment=enrollment,
                )
                last_save_wall = now_wall

        if not last_val:
            last_val = evaluate_hybrid(
                model,
                corpus,
                device=device,
                num_samples=cfg.eval_samples,
                seed=cfg.seed + 999,
                val_provider=val_ref_provider,
                human_critic=human_critic,
            )

        elapsed_sec = max(time.perf_counter() - t_start, 1e-6)
        steps_done = max(cfg.total_steps - start_step, 1)
        gpu_hours = prior_gpu_hours + elapsed_sec / 3600.0
        vram = profiler.snapshot()

        final_metrics = {
            **last_val,
            "final_loss": history[-1]["loss"] if history else best_loss,
        }
        final_ckpt = _save_hybrid_checkpoint(
            output_dir / "hybrid_latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            step=cfg.total_steps,
            gpu_hours=gpu_hours,
            args_dict=asdict(cfg),
            metrics=final_metrics,
            enrollment=enrollment,
        )
        if not best_ckpt.exists():
            _save_hybrid_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=cfg.total_steps,
                gpu_hours=gpu_hours,
                args_dict=asdict(cfg),
                metrics=final_metrics,
                enrollment=enrollment,
            )

        resume_verified = False
        enrollment_frozen_verified = False
        if cfg.smoke:
            assert best_ckpt.exists(), "Missing hybrid_best.pt!"
            fresh = MotorHybridModel.from_preset(
                cfg.preset, freeze_backbone=cfg.freeze_backbone
            ).to(device)
            _load_hybrid_checkpoint(final_ckpt, model=fresh, map_location=device, restore_rng=False)
            for p1, p2 in zip(model.parameters(), fresh.parameters()):
                assert torch.allclose(p1, p2), "Smoke resume weight mismatch!"
            assert last_val.get("val_9of9_pass_rate", 0.0) == 1.0
            assert last_val.get("val_vertical_slice_passed", 0.0) == 1.0
            assert last_val.get("val_full_report_passed", 0.0) == 1.0
            assert last_val.get("val_max_anchor_err_ticks", 1.0) <= 0.05
            assert (
                last_val.get("val_max_residual_ratio", 1.0)
                <= model.config.residual_flow.max_residual_ratio + 1e-5
            )
            resume_verified = True
            if en_snapshot is not None and enrollment is not None:
                for p0, p1 in zip(en_snapshot, enrollment.parameters()):
                    assert torch.equal(p0, p1), "Frozen enrollment parameter mutated during hybrid training!"
                enrollment_frozen_verified = True

        summary = {
            "route": "motorhybrid",
            "preset": cfg.preset,
            "device": str(device),
            "smoke": cfg.smoke,
            "parameters": model.parameter_breakdown(),
            "backbone_load_status": backbone_load_status,
            "enrollment_status": enrollment_status,
            "enrollment_frozen_verified": enrollment_frozen_verified,
            "human_critic_status": human_critic_status,
            "aesthetic_tiers": tier_sampler.summary(),
            "jerk_weight": float(cfg.jerk_weight),
            "stroke_bank_entries": stroke_bank_entries,
            "diffink_report": diffink_report,
            "corpus": corpus.summary(),
            "final_step": cfg.total_steps,
            "final_loss": history[-1]["loss"] if history else best_loss,
            "final_loss_repeat_var": history[-1]["loss_repeat_var"] if history else 0.0,
            "final_loss_human": history[-1]["loss_human"] if history else 0.0,
            "final_loss_cycle_style": history[-1]["loss_cycle_style"] if history else 0.0,
            "final_loss_jerk": history[-1]["loss_jerk"] if history else 0.0,
            "best_loss": best_loss,
            "steps_per_sec": steps_done / elapsed_sec,
            "samples_per_sec": samples_seen / elapsed_sec,
            "elapsed_sec": elapsed_sec,
            "total_gpu_hours": gpu_hours,
            "peak_vram_mb": vram["peak_allocated_mb"],
            "vram_limit_gb": cfg.vram_limit_gb,
            "use_bf16": use_bf16,
            "validation": last_val,
            "resume_verified": resume_verified,
            "checkpoint_path": str(final_ckpt),
            "best_checkpoint_path": str(best_ckpt),
        }
        (output_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Optional[List[str]] = None) -> HybridColabArgs:
    p = argparse.ArgumentParser(
        description="Colab A100 BF16 trainer for Route C+A (MotorHybrid)"
    )
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--manifest-dir", type=str, default=None)
    p.add_argument("--train-manifest", type=str, default=None)
    p.add_argument("--val-manifest", type=str, default=None)
    p.add_argument("--output-dir", "--out-dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--motorfield-ckpt", type=str, default=str(DEFAULT_MOTORFIELD_CKPT))
    p.add_argument("--enrollment-ckpt", type=str, default=str(DEFAULT_ENROLLMENT_CKPT))
    p.add_argument("--stroke-bank", type=str, default=str(DEFAULT_STROKE_BANK))
    p.add_argument("--diffink-dir", type=str, default=str(DEFAULT_DIFFINK_DIR))
    p.add_argument("--no-diffink-priors", dest="use_diffink_priors", action="store_false", default=True)
    p.add_argument("--human-critic-ckpt", type=str, default=None)
    p.add_argument("--human-loss-weight", type=float, default=0.80)
    p.add_argument("--human-critic-warmup-steps", type=int, default=150)
    p.add_argument("--cycle-style-weight", type=float, default=0.40)
    p.add_argument("--cycle-ref-patches", type=int, default=6)
    p.add_argument("--jerk-weight", type=float, default=0.15)
    p.add_argument("--aesthetic-manifest", type=str, default=None)
    p.add_argument("--tier-s-weight", type=float, default=3.0)
    p.add_argument("--tier-a-weight", type=float, default=1.0)
    p.add_argument("--tier-b-weight", type=float, default=0.15)
    p.add_argument("--repeat-var-weight", type=float, default=0.25)
    p.add_argument("--critic-ode-steps", type=int, default=2)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--total-steps", type=int, default=2000)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--cfg-drop-prob", type=float, default=0.1)
    p.add_argument("--c0-weight", type=float, default=0.15)
    p.add_argument("--var-weight", type=float, default=0.05)
    p.add_argument("--freeze-backbone", action="store_true", default=True)
    p.add_argument("--unfreeze-backbone", dest="freeze_backbone", action="store_false")
    p.add_argument("--unfreeze-backbone-after-steps", type=int, default=-1)
    p.add_argument("--backbone-lr-scale", type=float, default=0.1)
    p.add_argument("--backbone-loss-weight", type=float, default=0.2)
    p.add_argument("--freeze-enrollment", action="store_true", default=True)
    p.add_argument("--unfreeze-enrollment", dest="freeze_enrollment", action="store_false")
    p.add_argument("--unfreeze-enrollment-after-steps", type=int, default=-1)
    p.add_argument("--enrollment-lr-scale", type=float, default=0.1)
    p.add_argument("--no-enrollment-conditioning", dest="use_enrollment_conditioning", action="store_false", default=True)
    p.add_argument("--ref-patches-per-writer", type=int, default=8)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false", default=True)
    p.add_argument("--vram-limit-gb", type=float, default=36.0)
    p.add_argument("--max-train-samples", type=int, default=6000)
    p.add_argument("--max-val-samples", type=int, default=300)
    p.add_argument("--max-segments", type=int, default=192)
    p.add_argument("--mixed-doc-ratio", type=float, default=0.10)
    p.add_argument("--eval-every-steps", type=int, default=250)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--save-every-steps", type=int, default=250)
    p.add_argument("--save-every-minutes", type=float, default=15.0)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--auto-resume", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", default=False)
    ns = p.parse_args(argv)
    return HybridColabArgs(**vars(ns))


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_args(argv)
    summary = run_hybrid_colab(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
