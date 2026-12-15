#!/usr/bin/env python3
"""Single-A100 Online Flow-GRPO / Flow-DPO Preference Alignment Trainer (Phase 4).

Aligns continuous Route A (``MotorFlow``) or Route C+A (``MotorHybrid``) from an
Aesthetic-Tiered SFT checkpoint (``--sft-ckpt``) against the locked dual-axis
preference objective:

    R_total = 0.65 * R_human_aesthetic + 0.35 * R_writer_style - hard_contract_penalty

using SDE-converted Rectified Flow group rollouts (``G = 4..6`` candidates per
real writer line prompt), fast GPU Tier-R0 line-strip rendering, lazy-loaded
``DualAxisPreferenceRM`` + frozen ``HumanVsAICritic`` + strictly frozen
``EnrollmentPipeline`` + strict 9/9 Contract v1.0 checking, group-relative
advantages ``A_i = (R_i - mean) / (std + 1e-6)``, clipped GRPO surrogate (or
Flow-DPO best-vs-worst) velocity-field updates, and exact analytical KL
anchoring to a frozen SFT reference policy ``pi_ref`` (``--kl-beta 0.04``).

Architectural boundaries:
- ``openwriting.verification.preference_rm`` and ``openwriting.verification.human_critic``
  are imported LAZILY inside this training script only (zero dependency from
  ``openwriting/models/`` to ``openwriting/verification/``).
- ``EnrollmentPipeline`` and ``pi_ref`` remain strictly frozen (``requires_grad=False``).

Usage:
  # Fast local verification (<20s on RTX 3070 or CPU):
  python scripts/train_flow_grpo_colab.py --smoke

  # Single-A100 40GB Online Flow-GRPO on MotorFlow:
  python scripts/train_flow_grpo_colab.py \
      --route motorflow --mode grpo --preset full \
      --sft-ckpt /content/openwriting/runs/motorflow_p4_sft/motorflow_best.pt \
      --enrollment-ckpt /content/openwriting/runs/enrollment_p2/best.pt \
      --preference-rm-ckpt /content/openwriting/runs/preference_rm_p4/preference_rm_best.pt \
      --human-critic-ckpt /content/openwriting/runs/human_critic_p2/human_critic_best.pt \
      --stroke-bank /content/openwriting/processed/stroke_bank_real.npz \
      --output-dir /content/openwriting/runs/motorflow_p4_grpo \
      --group-size 6 --kl-beta 0.04 --total-steps 400
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.compiler import compile_full_physics_lab_report
from openwriting.contracts import ReferenceBatch
from openwriting.contracts.document_graph import DocumentGraph
from openwriting.contracts.motor_ir import MotorIR, Observation, Operation
from openwriting.contracts.validation import validate
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.enrollment.pipeline import EnrollmentPipeline
from openwriting.models.hybrid import (
    RESIDUAL_DIM,
    MotorHybridModel,
    apply_bounded_c0_residual,
    build_base_segment_context,
    compute_segment_safety_and_scale,
    split_segments_into_chunks,
)
from openwriting.models.hybrid.model import (
    _build_local_graph_slice,
    _classify_gesture_families_mm,
)
from openwriting.models.motorflow import (
    AestheticTierSampler,
    MotorFlowModel,
    VRAMProfiler,
    build_smoke_manifest_corpus,
    build_time_schedule,
    compute_stroke_jerk_numpy,
    enforce_physical_dynamics,
    project_motor_ir_constraints,
)
from openwriting.models.motorflow.colab_data import (
    ManifestTrainingCorpus,
    TrainingExample,
)
from openwriting.models.motorflow.train import (
    build_cosine_scheduler,
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)
from openwriting.renderer.r0_coverage import render_r0_motor_ir

DEFAULT_DATA_ROOT = Path("/content/openwriting")
DEFAULT_OUTPUT_DIR = Path("/content/openwriting/runs/flow_grpo")
DEFAULT_W_HUMAN: float = 0.65
DEFAULT_W_STYLE: float = 0.35
LINE_STRIP_H: int = 96
LINE_STRIP_W: int = 512


@dataclass
class FlowGRPOArgs:
    route: str = "motorflow"  # "motorflow" | "motorhybrid"
    mode: str = "grpo"  # "grpo" | "dpo"
    preset: str = "full"  # "tiny" | "full"
    data_root: str = str(DEFAULT_DATA_ROOT)
    manifest_dir: Optional[str] = None
    train_manifest: Optional[str] = None
    val_manifest: Optional[str] = None
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    sft_ckpt: Optional[str] = None
    motorfield_ckpt: Optional[str] = None
    stroke_bank: Optional[str] = None
    enrollment_ckpt: Optional[str] = None
    preference_rm_ckpt: Optional[str] = None
    human_critic_ckpt: Optional[str] = None
    aesthetic_manifest: Optional[str] = None
    tier_s_weight: float = 3.0
    tier_a_weight: float = 1.0
    tier_b_weight: float = 0.15
    w_human: float = DEFAULT_W_HUMAN
    w_style: float = DEFAULT_W_STYLE
    kl_beta: float = 0.04
    clip_eps: float = 0.20
    dpo_beta: float = 1.0
    contract_penalty: float = 2.0
    group_size: int = 4
    ode_steps: int = 4
    sde_noise_scale: float = 0.18
    ppo_epochs: int = 2
    casualness: float = 1.0
    total_steps: int = 400
    warmup_steps: int = 20
    lr: float = 3e-5
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ref_patches_per_writer: int = 6
    grad_checkpointing: bool = True
    use_bf16: bool = True
    vram_limit_gb: float = 36.0
    max_train_samples: int = 4000
    max_val_samples: int = 200
    max_segments: int = 192
    eval_every_steps: int = 50
    eval_samples: int = 3
    save_every_steps: int = 50
    device: str = "auto"
    seed: int = 42
    smoke: bool = False


def _resolve_device(requested: str, *, smoke: bool = False) -> torch.device:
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


# ---------------------------------------------------------------------------
# Lazy Loaders (Enrollment, DualAxisPreferenceRM, HumanVsAICritic)
# ---------------------------------------------------------------------------


def _load_frozen_enrollment(
    ckpt_path: Optional[str],
    *,
    preset: str,
    device: torch.device,
) -> Tuple[Optional[EnrollmentPipeline], str]:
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

    en_preset = str(raw.get("preset", preset)) if isinstance(raw, dict) else preset
    if en_preset not in ("tiny", "small", "full"):
        en_preset = preset if preset in ("tiny", "small", "full") else "full"

    pipe = EnrollmentPipeline(preset=en_preset, device=device)
    res = pipe.load_state_dict(sd, strict=False)
    pipe.eval()
    for param in pipe.parameters():
        param.requires_grad_(False)
    return pipe, f"loaded_frozen:{p} (preset={en_preset}, missing={len(res.missing_keys)})"


def _load_preference_rm_lazy(
    ckpt_path: Optional[str],
    device: torch.device,
) -> Tuple[Optional[Any], str]:
    """Lazily import & load frozen DualAxisPreferenceRM (scripts-only boundary)."""
    if not ckpt_path:
        return None, "disabled"
    p = Path(ckpt_path)
    if not p.exists():
        return None, f"missing:{p}"
    try:
        from openwriting.verification.preference_rm import load_preference_rm
    except Exception as exc:
        return None, f"unavailable:{exc}"
    rm = load_preference_rm(p, device=device, freeze=True)
    return rm, f"loaded_frozen:{p}"


def _load_human_critic_lazy(
    ckpt_path: Optional[str],
    device: torch.device,
) -> Tuple[Optional[Any], str]:
    """Lazily import & load frozen HumanVsAICritic (scripts-only boundary)."""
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
    return critic, f"loaded_frozen:{p}"


# ---------------------------------------------------------------------------
# Fast Tier-R0 Rendering for Reward Scoring & Frozen Enrollment Conditioning
# ---------------------------------------------------------------------------


@torch.no_grad()
def render_motor_ir_line_strip(
    motor_ir: MotorIR,
    *,
    device: torch.device,
    strip_h: int = LINE_STRIP_H,
    strip_w: int = LINE_STRIP_W,
    samples_per_segment: int = 8,
    width_mm: float = 0.34,
) -> torch.Tensor:
    """Fast GPU/CPU Tier-R0 render of a MotorIR into a ``(1, 1, 96, 512)`` ink-absorption strip."""
    contact = motor_ir.is_contact_mask()
    if not np.any(contact):
        return torch.zeros((1, 1, strip_h, strip_w), device=device, dtype=torch.float32)

    c_bez_np = motor_ir.bezier_mm[contact].astype(np.float32)
    pts = c_bez_np.reshape(-1, 2)
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
    span_x = max(x1 - x0, 4.0)
    span_y = max(y1 - y0, 2.5)
    mm_per_px = max(span_x / (float(strip_w) * 0.90), span_y / (float(strip_h) * 0.72), 0.04)
    dpi = 25.4 / mm_per_px
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    origin = (cx - 0.5 * float(strip_w) * mm_per_px, cy - 0.5 * float(strip_h) * mm_per_px)

    r0 = render_r0_motor_ir(
        {
            "bezier_mm": torch.from_numpy(c_bez_np).to(device=device, dtype=torch.float32),
            "pressure": torch.from_numpy(motor_ir.pressure[contact].astype(np.float32)).to(
                device=device, dtype=torch.float32
            ),
            "operation": torch.from_numpy(motor_ir.operation[contact].astype(np.int64)).to(
                device=device
            ),
        },
        tile_origin_mm=origin,
        tile_size_px=(strip_h, strip_w),
        dpi=dpi,
        width_mm=width_mm,
        samples_per_segment=samples_per_segment,
        dtype=torch.float32,
        device=device,
    )
    return r0.coverage.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)


@torch.no_grad()
def render_motor_ir_reference_batch(
    graph: DocumentGraph,
    motor_ir: MotorIR,
    *,
    device: torch.device,
    max_patches: int = 6,
    patch_px: int = 96,
    samples_per_segment: int = 8,
    width_mm: float = 0.34,
) -> Optional[ReferenceBatch]:
    """Fast GPU/CPU Tier-R0 glyph-crop render -> ReferenceBatch for frozen Enrollment scoring."""
    contact = motor_ir.is_contact_mask()
    if not np.any(contact):
        return None
    seen: set[int] = set()
    node_ids: List[int] = []
    for nid in motor_ir.node_id[contact].tolist():
        ni = int(nid)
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
        seg_mask = contact & (motor_ir.node_id == ni)
        if not np.any(seg_mask):
            continue
        sub_bez = motor_ir.bezier_mm[seg_mask].astype(np.float32)
        pts = sub_bez.reshape(-1, 2)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        span = max(x1 - x0, y1 - y0, 2.0)
        tile_span = span * 1.36
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        origin = (cx - 0.5 * tile_span, cy - 0.5 * tile_span)
        dpi = float(patch_px * 25.4 / max(tile_span, 1.0))

        r0 = render_r0_motor_ir(
            {
                "bezier_mm": torch.from_numpy(sub_bez).to(device=device, dtype=torch.float32),
                "pressure": torch.from_numpy(motor_ir.pressure[seg_mask].astype(np.float32)).to(
                    device=device, dtype=torch.float32
                ),
                "operation": torch.from_numpy(motor_ir.operation[seg_mask].astype(np.int64)).to(
                    device=device
                ),
            },
            tile_origin_mm=origin,
            tile_size_px=(patch_px, patch_px),
            dpi=dpi,
            width_mm=width_mm,
            samples_per_segment=samples_per_segment,
            dtype=torch.float32,
            device=device,
        )
        hw_list.append(r0.coverage.clamp(0.0, 1.0).unsqueeze(0))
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


class FrozenWriterProvider:
    """Provides strictly frozen EnrollmentPipeline WriterPosteriors for online GRPO prompts."""

    def __init__(
        self,
        examples: List[TrainingExample],
        enrollment: Optional[EnrollmentPipeline],
        *,
        max_patches: int = 6,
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
        self._cache: Dict[int, WriterPosterior] = {}

    @torch.no_grad()
    def get_writer(self, ex_idx: int, rng: np.random.Generator) -> WriterPosterior:
        ex = self.examples[ex_idx]
        if self.enrollment is None:
            return ex.writer.to_torch(device=self.device)
        ref_idx = ex_idx
        if ex.writer_id and ex.writer_id in self.by_writer:
            others = [i for i in self.by_writer[ex.writer_id] if i != ex_idx]
            if others:
                ref_idx = int(others[int(rng.integers(0, len(others)))])
        if ref_idx in self._cache:
            return self._cache[ref_idx]
        ref_ex = self.examples[ref_idx]
        rb = render_motor_ir_reference_batch(
            ref_ex.graph,
            ref_ex.motor_ir,
            device=self.device,
            max_patches=self.max_patches,
        )
        if rb is None:
            return ex.writer.to_torch(device=self.device)
        wp, _ = self.enrollment.encode(rb, seed=None)
        if len(self._cache) < 256:
            self._cache[ref_idx] = wp
        return wp


# ---------------------------------------------------------------------------
# Locked Dual-Axis Reward Scorer (0.65 Human+Aesthetic : 0.35 Writer-Style)
# ---------------------------------------------------------------------------


@dataclass
class CandidateRewardBreakdown:
    r_total: float
    r_human_aesthetic: float
    r_writer_style: float
    contract_passed: bool
    contract_penalty: float
    jerk: float
    p_human: float
    style_cosine: float


class DualAxisRewardScorer:
    """Scores candidate MotorIR rollouts with locked ``0.65 / 0.35`` weights + 9/9 contract gate."""

    def __init__(
        self,
        *,
        preference_rm: Optional[Any] = None,
        human_critic: Optional[Any] = None,
        enrollment: Optional[EnrollmentPipeline] = None,
        w_human: float = DEFAULT_W_HUMAN,
        w_style: float = DEFAULT_W_STYLE,
        contract_penalty: float = 2.0,
        ref_patches: int = 6,
        device: torch.device = torch.device("cpu"),
    ) -> None:
        self.preference_rm = preference_rm
        self.human_critic = human_critic
        self.enrollment = enrollment
        self.w_human = float(w_human)
        self.w_style = float(w_style)
        self.contract_penalty = float(contract_penalty)
        self.ref_patches = max(1, int(ref_patches))
        self.device = device

    @torch.no_grad()
    def score_candidates(
        self,
        graph: DocumentGraph,
        candidates: List[MotorIR],
        writer: WriterPosterior,
    ) -> List[CandidateRewardBreakdown]:
        """Score a group of ``G`` MotorIR candidates in batched GPU inference."""
        if not candidates:
            return []

        ref_emb = (
            writer.global_mean[:1].detach().float().to(self.device)
            if isinstance(writer.global_mean, torch.Tensor)
            else torch.as_tensor(
                np.asarray(writer.global_mean)[:1], device=self.device, dtype=torch.float32
            )
        )
        g_size = len(candidates)

        strips = torch.cat(
            [render_motor_ir_line_strip(ir, device=self.device) for ir in candidates], dim=0
        )  # [G, 1, 96, 512]
        ref_emb_g = ref_emb.expand(g_size, -1)

        # 1. DualAxisPreferenceRM (if available)
        rm_h_arr: Optional[np.ndarray] = None
        rm_s_arr: Optional[np.ndarray] = None
        rm_cos_arr: Optional[np.ndarray] = None
        if self.preference_rm is not None:
            rm_out = self.preference_rm(
                strips, ref_emb_g, w_human=self.w_human, w_style=self.w_style
            )
            rm_h_arr = rm_out["r_human_aesthetic"].detach().float().cpu().numpy()
            rm_s_arr = rm_out["r_writer_style"].detach().float().cpu().numpy()
            if "style_cosine" in rm_out:
                rm_cos_arr = rm_out["style_cosine"].detach().float().cpu().numpy()

        # 2. Frozen HumanVsAICritic (if available)
        p_hum_arr: Optional[np.ndarray] = None
        if self.human_critic is not None:
            hc_out = self.human_critic(strips)
            p_hum_arr = hc_out["prob_human"].detach().float().cpu().numpy()

        results: List[CandidateRewardBreakdown] = []
        for idx, cand_ir in enumerate(candidates):
            rep = validate(graph, cand_ir)
            passed = bool(rep.passed)
            pen = 0.0 if passed else self.contract_penalty

            jerk_val = compute_stroke_jerk_numpy(cand_ir)
            smooth_centered = 2.0 * math.exp(-1.5 * jerk_val) - 1.0  # (-1, 1]

            p_hum = float(p_hum_arr[idx]) if p_hum_arr is not None else 0.5
            hum_centered = 2.0 * p_hum - 1.0  # [-1, 1]

            # Primary Axis: Human + Aesthetic (locked weight 0.65)
            if rm_h_arr is not None:
                if p_hum_arr is not None:
                    r_h = 0.65 * float(rm_h_arr[idx]) + 0.25 * hum_centered + 0.10 * smooth_centered
                else:
                    r_h = 0.85 * float(rm_h_arr[idx]) + 0.15 * smooth_centered
            elif p_hum_arr is not None:
                r_h = 0.60 * hum_centered + 0.40 * smooth_centered
            else:
                r_h = smooth_centered

            # Secondary Axis: Writer-Style (locked weight 0.35)
            en_cos: Optional[float] = None
            if self.enrollment is not None:
                rb = render_motor_ir_reference_batch(
                    graph, cand_ir, device=self.device, max_patches=self.ref_patches
                )
                if rb is not None:
                    pred_post = self.enrollment.reference_encoder(rb)
                    pred_g = pred_post.global_mean[:1].float()
                    en_cos = float(
                        F.cosine_similarity(pred_g, ref_emb, dim=-1).mean().item()
                    )

            if rm_s_arr is not None and en_cos is not None:
                r_s = 0.60 * float(rm_s_arr[idx]) + 0.40 * (2.0 * en_cos)
                style_cos = en_cos
            elif rm_s_arr is not None:
                r_s = float(rm_s_arr[idx])
                style_cos = float(rm_cos_arr[idx]) if rm_cos_arr is not None else 0.0
            elif en_cos is not None:
                r_s = 2.0 * en_cos
                style_cos = en_cos
            else:
                r_s = 0.0
                style_cos = 0.0

            r_tot = self.w_human * r_h + self.w_style * r_s - pen
            results.append(
                CandidateRewardBreakdown(
                    r_total=float(r_tot),
                    r_human_aesthetic=float(r_h),
                    r_writer_style=float(r_s),
                    contract_passed=passed,
                    contract_penalty=pen,
                    jerk=float(jerk_val),
                    p_human=p_hum,
                    style_cosine=float(style_cos),
                )
            )
        return results


# ---------------------------------------------------------------------------
# SDE-Converted Rectified Flow Group Rollout & GRPO / DPO Policy Step
# ---------------------------------------------------------------------------


@dataclass
class StoredTransition:
    z_t: torch.Tensor
    z_next: torch.Tensor
    t_val: float
    dt: float
    sigma: float
    v_ref: torch.Tensor
    logp_old: torch.Tensor  # [G]
    logp_ref: torch.Tensor  # [G]


def _step_gaussian_logp(
    z_next: torch.Tensor,
    mu: torch.Tensor,
    sigma: float,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-candidate normalized Gaussian transition log-prob ``[G]`` (up to const)."""
    sq = ((z_next.float() - mu.float()) / max(float(sigma), 1e-4)).pow(2)
    if mask is not None:
        m = mask.unsqueeze(-1).float()
        return -0.5 * (sq * m).sum(dim=tuple(range(1, sq.ndim))) / (
            m.sum(dim=tuple(range(1, sq.ndim))).clamp(min=1.0) * sq.shape[-1]
        )
    return -0.5 * sq.mean(dim=tuple(range(1, sq.ndim)))


def _step_analytical_kl(
    v_theta: torch.Tensor,
    v_ref: torch.Tensor,
    dt: float,
    sigma: float,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact zero-variance analytical Gaussian KL ``KL(p_theta || p_ref) >= 0`` per candidate ``[G]``."""
    scale = (float(dt) / max(float(sigma), 1e-4)) ** 2
    sq = (v_theta.float() - v_ref.float()).pow(2)
    if mask is not None:
        m = mask.unsqueeze(-1).float()
        return 0.5 * scale * (sq * m).sum(dim=tuple(range(1, sq.ndim))) / (
            m.sum(dim=tuple(range(1, sq.ndim))).clamp(min=1.0) * sq.shape[-1]
        )
    return 0.5 * scale * sq.mean(dim=tuple(range(1, sq.ndim)))


@torch.no_grad()
def _rollout_motorflow_group(
    model: MotorFlowModel,
    ref_flow_dit: nn.Module,
    graph: DocumentGraph,
    writer: WriterPosterior,
    *,
    group_size: int,
    ode_steps: int,
    sde_noise_scale: float,
    casualness: float,
    seed: int,
    use_bf16: bool,
) -> Tuple[List[MotorIR], List[StoredTransition], Dict[str, Any]]:
    """Generate ``G`` stochastic SDE candidate MotorIRs for Route A (MotorFlow)."""
    device = next(model.flow_dit.parameters()).device
    dtype = next(model.flow_dit.parameters()).dtype
    was_training = model.training
    model.eval()
    try:
        graph_enc = model.graph_encoder(graph)
        writer_vec = model._encode_writer_vec(writer)[:1]
        bio = model.biometric_bridge.decode(writer, device=device)
        plan = model._build_anchor_plan(
            graph,
            graph_enc.node_embeddings,
            writer_vec,
            seed=seed,
            neatness=float(bio["neatness"].item()),
        )
        num_seg = int(plan["num_segments"])
        if num_seg == 0:
            return [], [], {}

        stride = model.config.vae.block_stride
        num_blocks = (num_seg + stride - 1) // stride
        d_lat = model.config.vae.d_latent
        g = max(2, int(group_size))
        steps = max(1, int(ode_steps))

        g_tokens = graph_enc.node_embeddings.expand(g, -1, -1).detach()
        g_mask = graph_enc.node_mask.expand(g, -1).detach()
        w_vec = writer_vec.expand(g, -1).detach()

        cpu_gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        z = torch.randn((g, num_blocks, d_lat), generator=cpu_gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        ts = build_time_schedule(steps, schedule="uniform", device=device)

        transitions: List[StoredTransition] = []
        for k in range(steps):
            t0 = float(ts[k].item())
            t1 = float(ts[k + 1].item())
            dt = t1 - t0
            t_batch = torch.full((g,), t0, device=device, dtype=dtype)
            sigma = (
                float(sde_noise_scale)
                * math.sqrt(max(1.0 - t0, 0.15))
                * math.sqrt(max(dt, 1e-4))
            )

            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_old = model.flow_dit(
                        z_t=z, t=t_batch, graph_tokens=g_tokens, writer_cond=w_vec, graph_mask=g_mask
                    )
                    v_ref = ref_flow_dit(
                        z_t=z, t=t_batch, graph_tokens=g_tokens, writer_cond=w_vec, graph_mask=g_mask
                    )
            else:
                v_old = model.flow_dit(
                    z_t=z, t=t_batch, graph_tokens=g_tokens, writer_cond=w_vec, graph_mask=g_mask
                )
                v_ref = ref_flow_dit(
                    z_t=z, t=t_batch, graph_tokens=g_tokens, writer_cond=w_vec, graph_mask=g_mask
                )

            mu_old = z.float() + dt * v_old.float()
            mu_ref = z.float() + dt * v_ref.float()
            eps = torch.randn((g, num_blocks, d_lat), generator=cpu_gen, dtype=torch.float32).to(
                device=device
            )
            z_next = (mu_old + sigma * eps).to(dtype=dtype)

            transitions.append(
                StoredTransition(
                    z_t=z.detach(),
                    z_next=z_next.detach(),
                    t_val=t0,
                    dt=dt,
                    sigma=sigma,
                    v_ref=v_ref.detach(),
                    logp_old=_step_gaussian_logp(z_next, mu_old, sigma).detach(),
                    logp_ref=_step_gaussian_logp(z_next, mu_ref, sigma).detach(),
                )
            )
            z = z_next

        # Decode all G final latents into Contract-v1.0-compliant MotorIR candidates
        decoded = model.motor_vae.decode(z, target_seq_len=num_seg, anchor_mode=True)
        bez_delta_all = decoded["bezier_local"].float().cpu().numpy()  # [G, S, 4, 2]
        dur_all = decoded["duration_ms"].float().cpu().numpy()
        tw_all = decoded["time_warp"].float().cpu().numpy()
        press_all = decoded["pressure"].float().cpu().numpy()
        tilt_all = decoded["tilt_xy"].float().cpu().numpy()
        nib_all = decoded["nib_angle"].float().cpu().numpy()

        cas = max(0.0, float(casualness))
        base_bez = plan["base_bezier_mm"]
        ops = plan["operation"]
        is_prec = plan["is_precision"]
        scales = plan["box_scales"]
        candidates: List[MotorIR] = []

        for gi in range(g):
            bez_mm = base_bez.copy()
            for s_idx in range(num_seg):
                op = int(ops[s_idx])
                if op in (int(Operation.AIR_MOVE), int(Operation.LIFT)) or is_prec[s_idx]:
                    continue
                bw, bh = scales[s_idx]
                sx = min(float(bw), 12.0) * (model.config.residual_scale * cas)
                sy = min(float(bh), 12.0) * (model.config.residual_scale * cas)
                bez_mm[s_idx, :, 0] += bez_delta_all[gi, s_idx, :, 0] * sx
                bez_mm[s_idx, :, 1] += bez_delta_all[gi, s_idx, :, 1] * sy

            bez_mm = model._apply_biometric_style_np(
                bez_mm,
                plan["node_id"],
                ops,
                is_prec,
                graph,
                bio,
                casualness=cas,
                seed=seed + gi * 31,
            )
            dur_clean, tw_clean, press_clean = enforce_physical_dynamics(
                dur_all[gi], tw_all[gi], press_all[gi], ops
            )
            obs = np.full((num_seg, 7), int(Observation.GENERATED), dtype=np.uint8)
            conf = np.full((num_seg, 7), 0.90, dtype=np.float32)
            ir = MotorIR(
                node_id=plan["node_id"].copy(),
                stroke_id=plan["stroke_id"].copy(),
                operation=ops.copy(),
                bezier_mm=bez_mm.astype(np.float32),
                duration_ms=dur_clean,
                time_warp=tw_clean,
                pressure=press_clean,
                tilt_xy=tilt_all[gi].astype(np.float32),
                nib_angle=nib_all[gi].astype(np.float32),
                observation=obs,
                confidence=conf,
                metadata={
                    "source_provenance": "motorflow_p4_grpo",
                    "route": "motorflow",
                    "preset": model.config.preset,
                    "seed": int(seed + gi),
                    "casualness": cas,
                },
            )
            candidates.append(project_motor_ir_constraints(ir, graph))

        ctx = {
            "graph_tokens": g_tokens,
            "graph_mask": g_mask,
            "writer_cond": w_vec,
        }
        return candidates, transitions, ctx
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def _rollout_motorhybrid_group(
    model: MotorHybridModel,
    ref_res_flow: nn.Module,
    graph: DocumentGraph,
    writer: WriterPosterior,
    *,
    group_size: int,
    ode_steps: int,
    sde_noise_scale: float,
    casualness: float,
    seed: int,
    use_bf16: bool,
) -> Tuple[List[MotorIR], List[StoredTransition], Dict[str, Any]]:
    """Generate ``G`` stochastic SDE candidate MotorIRs for Route C+A (MotorHybrid)."""
    device = next(model.residual_flow.parameters()).device
    dtype = next(model.residual_flow.parameters()).dtype
    was_training = model.training
    model.eval()
    try:
        cas = max(0.0, float(casualness))
        base_ir = model.backbone.generate(graph, writer, seed=seed, casualness=cas)
        n_seg = int(base_ir.num_segments)
        if n_seg == 0:
            return [], [], {}

        glyph_size, safety_gate = compute_segment_safety_and_scale(
            graph, base_ir.node_id, base_ir.operation
        )
        graph_enc = model.backbone.graph_encoder(graph)
        base_ctx_np = build_base_segment_context(
            graph, base_ir.bezier_mm, base_ir.node_id, base_ir.stroke_id, base_ir.operation, safety_gate
        )
        gf_np = _classify_gesture_families_mm(graph, base_ir.bezier_mm, base_ir.node_id)
        chunks = split_segments_into_chunks(
            base_ir.node_id,
            base_ir.stroke_id,
            max_chunk_segs=model.config.residual_flow.max_chunk_segs,
        )
        num_c = len(chunks)
        max_l = max(e - s for s, e in chunks)
        d_g = int(graph_enc.node_embeddings.shape[-1])
        ctx_lists = [_build_local_graph_slice(graph, base_ir.node_id[s:e]) for s, e in chunks]
        max_g = max(len(c) for c in ctx_lists)

        ctx_1 = torch.zeros((num_c, max_l, base_ctx_np.shape[-1]), device=device, dtype=dtype)
        op_1 = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        gf_1 = torch.zeros((num_c, max_l), device=device, dtype=torch.long)
        seg_emb_1 = torch.zeros((num_c, max_l, d_g), device=device, dtype=dtype)
        seg_mask_1 = torch.zeros((num_c, max_l), device=device, dtype=torch.bool)
        g_ctx_1 = torch.zeros((num_c, max_g, d_g), device=device, dtype=dtype)
        g_mask_1 = torch.zeros((num_c, max_g), device=device, dtype=torch.bool)

        base_ctx_full = torch.from_numpy(base_ctx_np).to(device=device, dtype=dtype)
        op_full = torch.from_numpy(base_ir.operation.astype(np.int64)).to(device=device)
        gf_full = torch.from_numpy(gf_np.astype(np.int64)).to(device=device)
        nid_full = torch.from_numpy(base_ir.node_id.astype(np.int64)).to(device=device).clamp(
            0, max(graph.num_nodes - 1, 0)
        )
        g_nodes = graph_enc.node_embeddings[0].detach().to(device=device, dtype=dtype)

        for ci, ((s, e), c_nodes) in enumerate(zip(chunks, ctx_lists)):
            ln = e - s
            ctx_1[ci, :ln] = base_ctx_full[s:e]
            op_1[ci, :ln] = op_full[s:e]
            gf_1[ci, :ln] = gf_full[s:e]
            seg_emb_1[ci, :ln] = g_nodes.index_select(0, nid_full[s:e])
            seg_mask_1[ci, :ln] = True
            c_idx = torch.tensor(c_nodes, dtype=torch.long, device=device)
            g_ctx_1[ci, : len(c_nodes)] = g_nodes.index_select(0, c_idx)
            g_mask_1[ci, : len(c_nodes)] = True

        g = max(2, int(group_size))
        steps = max(1, int(ode_steps))
        w_vec, g_tok, _ = model.residual_flow.encode_writer(writer, device=device, dtype=dtype)
        w_vec = w_vec[:1].detach()
        g_tok = g_tok[:1].detach()

        # Tile across G candidates -> batch dim = G * num_c
        ctx_b = ctx_1.unsqueeze(0).expand(g, -1, -1, -1).reshape(g * num_c, max_l, -1)
        op_b = op_1.unsqueeze(0).expand(g, -1, -1).reshape(g * num_c, max_l)
        gf_b = gf_1.unsqueeze(0).expand(g, -1, -1).reshape(g * num_c, max_l)
        seg_emb_b = seg_emb_1.unsqueeze(0).expand(g, -1, -1, -1).reshape(g * num_c, max_l, d_g)
        seg_mask_b = seg_mask_1.unsqueeze(0).expand(g, -1, -1).reshape(g * num_c, max_l)
        g_ctx_b = g_ctx_1.unsqueeze(0).expand(g, -1, -1, -1).reshape(g * num_c, max_g, d_g)
        g_mask_b = g_mask_1.unsqueeze(0).expand(g, -1, -1).reshape(g * num_c, max_g)
        seg_mask_g = seg_mask_1.unsqueeze(0).expand(g, -1, -1)  # [G, C, L]

        cpu_gen = torch.Generator(device="cpu").manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        z = torch.randn((g, num_c, max_l, RESIDUAL_DIM), generator=cpu_gen, dtype=torch.float32).to(
            device=device, dtype=dtype
        )
        z = z * seg_mask_g.unsqueeze(-1).to(dtype=dtype)
        ts = build_time_schedule(steps, schedule="uniform", device=device)

        transitions: List[StoredTransition] = []
        for k in range(steps):
            t0 = float(ts[k].item())
            t1 = float(ts[k + 1].item())
            dt = t1 - t0
            t_batch = torch.full((g * num_c,), t0, device=device, dtype=dtype)
            sigma = (
                float(sde_noise_scale)
                * math.sqrt(max(1.0 - t0, 0.15))
                * math.sqrt(max(dt, 1e-4))
            )

            z_flat = z.reshape(g * num_c, max_l, RESIDUAL_DIM)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_old_f = model.residual_flow(
                        z_t=z_flat,
                        t=t_batch,
                        base_ctx=ctx_b,
                        operation=op_b,
                        gesture_family=gf_b,
                        seg_node_emb=seg_emb_b,
                        graph_tokens=g_ctx_b,
                        writer_vec=w_vec,
                        gesture_tokens=g_tok,
                        seg_mask=seg_mask_b,
                        graph_mask=g_mask_b,
                    )
                    v_ref_f = ref_res_flow(
                        z_t=z_flat,
                        t=t_batch,
                        base_ctx=ctx_b,
                        operation=op_b,
                        gesture_family=gf_b,
                        seg_node_emb=seg_emb_b,
                        graph_tokens=g_ctx_b,
                        writer_vec=w_vec,
                        gesture_tokens=g_tok,
                        seg_mask=seg_mask_b,
                        graph_mask=g_mask_b,
                    )
            else:
                v_old_f = model.residual_flow(
                    z_t=z_flat,
                    t=t_batch,
                    base_ctx=ctx_b,
                    operation=op_b,
                    gesture_family=gf_b,
                    seg_node_emb=seg_emb_b,
                    graph_tokens=g_ctx_b,
                    writer_vec=w_vec,
                    gesture_tokens=g_tok,
                    seg_mask=seg_mask_b,
                    graph_mask=g_mask_b,
                )
                v_ref_f = ref_res_flow(
                    z_t=z_flat,
                    t=t_batch,
                    base_ctx=ctx_b,
                    operation=op_b,
                    gesture_family=gf_b,
                    seg_node_emb=seg_emb_b,
                    graph_tokens=g_ctx_b,
                    writer_vec=w_vec,
                    gesture_tokens=g_tok,
                    seg_mask=seg_mask_b,
                    graph_mask=g_mask_b,
                )

            v_old = v_old_f.reshape(g, num_c, max_l, RESIDUAL_DIM)
            v_ref = v_ref_f.reshape(g, num_c, max_l, RESIDUAL_DIM)
            mu_old = z.float() + dt * v_old.float()
            mu_ref = z.float() + dt * v_ref.float()
            eps = torch.randn(
                (g, num_c, max_l, RESIDUAL_DIM), generator=cpu_gen, dtype=torch.float32
            ).to(device=device)
            z_next = ((mu_old + sigma * eps) * seg_mask_g.unsqueeze(-1).float()).to(dtype=dtype)

            transitions.append(
                StoredTransition(
                    z_t=z.detach(),
                    z_next=z_next.detach(),
                    t_val=t0,
                    dt=dt,
                    sigma=sigma,
                    v_ref=v_ref.detach(),
                    logp_old=_step_gaussian_logp(z_next, mu_old, sigma, seg_mask_g).detach(),
                    logp_ref=_step_gaussian_logp(z_next, mu_ref, sigma, seg_mask_g).detach(),
                )
            )
            z = z_next

        z_np = z.detach().float().cpu().numpy()
        eff_scale = float(model.config.default_residual_scale) * cas
        candidates: List[MotorIR] = []
        for gi in range(g):
            raw_res = np.zeros((n_seg, RESIDUAL_DIM), dtype=np.float32)
            for ci, (s, e) in enumerate(chunks):
                raw_res[s:e] = z_np[gi, ci, : e - s]
            new_bez, new_press, new_dur, _ = apply_bounded_c0_residual(
                raw_residual=raw_res,
                base_bezier_mm=base_ir.bezier_mm,
                base_pressure=base_ir.pressure,
                base_duration_ms=base_ir.duration_ms,
                node_id=base_ir.node_id,
                stroke_id=base_ir.stroke_id,
                operation=base_ir.operation,
                glyph_size_mm=glyph_size,
                safety_gate=safety_gate,
                max_residual_ratio=model.config.residual_flow.max_residual_ratio,
                max_pressure_delta=model.config.residual_flow.max_pressure_delta,
                max_log_dur_delta=model.config.residual_flow.max_log_dur_delta,
                residual_scale=eff_scale,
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
                metadata={
                    **base_ir.metadata,
                    "source_provenance": "motorhybrid_p4_grpo",
                    "route": "motorhybrid",
                    "casualness": cas,
                },
            )
            candidates.append(project_motor_ir_constraints(ir, graph))

        ctx = {
            "num_c": num_c,
            "max_l": max_l,
            "ctx_b": ctx_b,
            "op_b": op_b,
            "gf_b": gf_b,
            "seg_emb_b": seg_emb_b,
            "seg_mask_b": seg_mask_b,
            "g_ctx_b": g_ctx_b,
            "g_mask_b": g_mask_b,
            "seg_mask_g": seg_mask_g,
            "writer_vec": w_vec,
            "gesture_tokens": g_tok,
        }
        return candidates, transitions, ctx
    finally:
        if was_training:
            model.train()


def _compute_policy_update_loss(
    *,
    route: str,
    mode: str,
    model: nn.Module,
    transitions: List[StoredTransition],
    ctx: Dict[str, Any],
    rewards: torch.Tensor,  # [G]
    kl_beta: float,
    clip_eps: float,
    dpo_beta: float,
    use_bf16: bool,
) -> Dict[str, torch.Tensor]:
    """Compute clipped Flow-GRPO or Flow-DPO loss + exact analytical KL to frozen ``pi_ref``."""
    device = rewards.device
    g = int(rewards.shape[0])
    dtype = (
        next(model.flow_dit.parameters()).dtype  # type: ignore[union-attr]
        if route == "motorflow"
        else next(model.residual_flow.parameters()).dtype  # type: ignore[union-attr]
    )

    logp_theta = torch.zeros((g,), device=device, dtype=torch.float32)
    logp_old = torch.zeros((g,), device=device, dtype=torch.float32)
    logp_ref = torch.zeros((g,), device=device, dtype=torch.float32)
    kl_total = torch.zeros((g,), device=device, dtype=torch.float32)

    for tr in transitions:
        if route == "motorflow":
            t_batch = torch.full((g,), tr.t_val, device=device, dtype=dtype)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_theta = model.flow_dit(  # type: ignore[union-attr]
                        z_t=tr.z_t,
                        t=t_batch,
                        graph_tokens=ctx["graph_tokens"],
                        writer_cond=ctx["writer_cond"],
                        graph_mask=ctx["graph_mask"],
                    )
            else:
                v_theta = model.flow_dit(  # type: ignore[union-attr]
                    z_t=tr.z_t,
                    t=t_batch,
                    graph_tokens=ctx["graph_tokens"],
                    writer_cond=ctx["writer_cond"],
                    graph_mask=ctx["graph_mask"],
                )
            mu_theta = tr.z_t.float() + tr.dt * v_theta.float()
            logp_theta = logp_theta + _step_gaussian_logp(tr.z_next, mu_theta, tr.sigma)
            kl_total = kl_total + _step_analytical_kl(v_theta, tr.v_ref, tr.dt, tr.sigma)
        else:
            num_c = int(ctx["num_c"])
            max_l = int(ctx["max_l"])
            z_flat = tr.z_t.reshape(g * num_c, max_l, RESIDUAL_DIM)
            t_batch = torch.full((g * num_c,), tr.t_val, device=device, dtype=dtype)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    v_f = model.residual_flow(  # type: ignore[union-attr]
                        z_t=z_flat,
                        t=t_batch,
                        base_ctx=ctx["ctx_b"],
                        operation=ctx["op_b"],
                        gesture_family=ctx["gf_b"],
                        seg_node_emb=ctx["seg_emb_b"],
                        graph_tokens=ctx["g_ctx_b"],
                        writer_vec=ctx["writer_vec"],
                        gesture_tokens=ctx["gesture_tokens"],
                        seg_mask=ctx["seg_mask_b"],
                        graph_mask=ctx["g_mask_b"],
                    )
            else:
                v_f = model.residual_flow(  # type: ignore[union-attr]
                    z_t=z_flat,
                    t=t_batch,
                    base_ctx=ctx["ctx_b"],
                    operation=ctx["op_b"],
                    gesture_family=ctx["gf_b"],
                    seg_node_emb=ctx["seg_emb_b"],
                    graph_tokens=ctx["g_ctx_b"],
                    writer_vec=ctx["writer_vec"],
                    gesture_tokens=ctx["gesture_tokens"],
                    seg_mask=ctx["seg_mask_b"],
                    graph_mask=ctx["g_mask_b"],
                )
            v_theta = v_f.reshape(g, num_c, max_l, RESIDUAL_DIM)
            mu_theta = tr.z_t.float() + tr.dt * v_theta.float()
            seg_mask_g = ctx["seg_mask_g"]
            logp_theta = logp_theta + _step_gaussian_logp(tr.z_next, mu_theta, tr.sigma, seg_mask_g)
            kl_total = kl_total + _step_analytical_kl(
                v_theta, tr.v_ref, tr.dt, tr.sigma, seg_mask_g
            )

        logp_old = logp_old + tr.logp_old.float()
        logp_ref = logp_ref + tr.logp_ref.float()

    n_tr = float(max(len(transitions), 1))
    kl_mean = kl_total.mean() / n_tr
    logp_theta = logp_theta / n_tr
    logp_old = logp_old / n_tr
    logp_ref = logp_ref / n_tr
    r_mean = rewards.mean()
    r_std = rewards.std(unbiased=False)

    if mode == "dpo":
        win_idx = int(torch.argmax(rewards).item())
        lose_idx = int(torch.argmin(rewards).item())
        if win_idx == lose_idx or float((rewards[win_idx] - rewards[lose_idx]).item()) < 1e-6:
            policy_loss = torch.zeros((), device=device, dtype=torch.float32)
        else:
            margin = float(dpo_beta) * (
                (logp_theta[win_idx] - logp_ref[win_idx])
                - (logp_theta[lose_idx] - logp_ref[lose_idx])
            )
            policy_loss = F.softplus(-margin)
    else:
        # Clipped Flow-GRPO surrogate over group-relative advantages
        adv = ((rewards - r_mean) / (r_std + 1e-6)).clamp(-3.0, 3.0).detach()
        log_ratio = (logp_theta - logp_old).clamp(-4.0, 4.0)
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv
        policy_loss = -torch.minimum(surr1, surr2).mean()

    total_loss = policy_loss + float(kl_beta) * kl_mean
    return {
        "loss": total_loss,
        "policy_loss": policy_loss.detach(),
        "kl_to_sft": kl_mean.detach(),
    }


# ---------------------------------------------------------------------------
# Atomic Checkpointing & Validation
# ---------------------------------------------------------------------------


def _save_grpo_checkpoint(
    path: Path,
    *,
    route: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    step: int,
    args_dict: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "route": route,
        "preset": getattr(model.config, "preset", "full"),  # type: ignore[union-attr]
        "stage": "flow_grpo",
        "step": int(step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_config": args_dict,
        "rng_state": capture_rng_state(),
        "metrics": metrics,
    }
    if route == "motorhybrid" and hasattr(model, "residual_flow"):
        payload["residual_flow_state_dict"] = model.residual_flow.state_dict()  # type: ignore[union-attr]
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


@torch.no_grad()
def evaluate_grpo_policy(
    *,
    route: str,
    model: nn.Module,
    val_items: List[Tuple[DocumentGraph, WriterPosterior]],
    scorer: DualAxisRewardScorer,
    casualness: float,
    seed: int,
    check_full_report: bool = True,
) -> Dict[str, float]:
    """Evaluate policy on fixed validation prompts + full 586-node physics lab report."""
    was_training = model.training
    model.eval()
    try:
        r_tots: List[float] = []
        r_hums: List[float] = []
        r_stys: List[float] = []
        passes: List[float] = []
        jerks: List[float] = []
        for idx, (graph, writer) in enumerate(val_items):
            if route == "motorflow":
                ir = model.generate(  # type: ignore[union-attr]
                    graph, writer, seed=seed + idx * 17, steps=4, solver="heun", casualness=casualness
                )
            else:
                ir = model.generate(  # type: ignore[union-attr]
                    graph, writer, seed=seed + idx * 17, ode_steps=4, casualness=casualness
                )
            bd = scorer.score_candidates(graph, [ir], writer)[0]
            r_tots.append(bd.r_total)
            r_hums.append(bd.r_human_aesthetic)
            r_stys.append(bd.r_writer_style)
            passes.append(1.0 if bd.contract_passed else 0.0)
            jerks.append(bd.jerk)

        out: Dict[str, float] = {
            "val_mean_reward": float(np.mean(r_tots)) if r_tots else 0.0,
            "val_r_human_aesthetic": float(np.mean(r_hums)) if r_hums else 0.0,
            "val_r_writer_style": float(np.mean(r_stys)) if r_stys else 0.0,
            "val_9of9_pass_rate": float(np.mean(passes)) if passes else 1.0,
            "val_mean_jerk": float(np.mean(jerks)) if jerks else 0.0,
        }
        if check_full_report and val_items:
            f_graph = compile_full_physics_lab_report()
            ref_w = val_items[0][1]
            if route == "motorflow":
                f_ir = model.generate(  # type: ignore[union-attr]
                    f_graph, ref_w, seed=seed, steps=4, solver="heun", casualness=casualness
                )
            else:
                f_ir = model.generate(  # type: ignore[union-attr]
                    f_graph, ref_w, seed=seed, ode_steps=4, casualness=casualness
                )
            f_rep = validate(f_graph, f_ir)
            out["val_full_report_passed"] = 1.0 if f_rep.passed else 0.0
            out["val_max_anchor_err_ticks"] = float(
                f_rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0
            )
        return out
    finally:
        if was_training:
            model.train()


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def run_flow_grpo_colab(cfg: FlowGRPOArgs) -> Dict[str, Any]:
    """Execute full or --smoke Single-A100 Online Flow-GRPO / Flow-DPO training."""
    seed_everything(cfg.seed)
    device = _resolve_device(cfg.device, smoke=cfg.smoke)
    route = cfg.route.strip().lower()
    mode = cfg.mode.strip().lower()
    if route not in ("motorflow", "motorhybrid"):
        raise ValueError(f"Unsupported route: {route!r}")
    if mode not in ("grpo", "dpo"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    tmp_ctx = None
    if cfg.smoke:
        tmp_ctx = tempfile.TemporaryDirectory(prefix=f"ow_grpo_{route}_smoke_")
        smoke_root = Path(tmp_ctx.name)
        output_dir = smoke_root / "runs" / f"{route}_grpo"
        corpus = build_smoke_manifest_corpus(
            smoke_root / "data", num_train=4, num_val=2, seed=cfg.seed
        )
        cfg.preset = "tiny"
        cfg.group_size = min(max(int(cfg.group_size), 4), 4)
        cfg.ode_steps = min(max(int(cfg.ode_steps), 2), 2)
        cfg.total_steps = min(cfg.total_steps, 4)
        cfg.warmup_steps = 1
        cfg.ppo_epochs = 2
        cfg.lr = 3e-4
        cfg.eval_every_steps = 2
        cfg.eval_samples = 1
        cfg.save_every_steps = 2
        cfg.ref_patches_per_writer = 4
        # Create realistic tiny SFT warm-start (non-zero final projection weights)
        if cfg.sft_ckpt is None:
            sft_p = smoke_root / f"{route}_sft_smoke.pt"
            if route == "motorflow":
                tmp_m = MotorFlowModel.from_preset("tiny")
                with torch.no_grad():
                    nn.init.normal_(tmp_m.flow_dit.x_out.weight, mean=0.0, std=0.05)
                torch.save({"model_state_dict": tmp_m.state_dict(), "preset": "tiny"}, sft_p)
            else:
                tmp_m = MotorHybridModel.from_preset("tiny")
                with torch.no_grad():
                    nn.init.normal_(tmp_m.residual_flow.out_proj.weight, mean=0.0, std=0.08)
                torch.save({"model_state_dict": tmp_m.state_dict(), "preset": "tiny"}, sft_p)
            cfg.sft_ckpt = str(sft_p)
        if cfg.enrollment_ckpt is None:
            en_p = smoke_root / "enrollment_smoke.pt"
            tmp_en = EnrollmentPipeline(preset="tiny")
            torch.save({"preset": "tiny", "pipeline": tmp_en.state_dict()}, en_p)
            cfg.enrollment_ckpt = str(en_p)
        if cfg.preference_rm_ckpt is None:
            try:
                from openwriting.verification.preference_rm import DualAxisPreferenceRM

                rm_p = smoke_root / "preference_rm_smoke.pt"
                DualAxisPreferenceRM(preset="smoke").save_checkpoint(rm_p)
                cfg.preference_rm_ckpt = str(rm_p)
            except Exception:
                pass
        if cfg.human_critic_ckpt is None:
            try:
                from openwriting.verification.human_critic import HumanVsAICritic

                hc_p = smoke_root / "human_critic_smoke.pt"
                HumanVsAICritic(preset="smoke").save_checkpoint(hc_p)
                cfg.human_critic_ckpt = str(hc_p)
            except Exception:
                pass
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
            mixed_doc_ratio=0.0,
            seed=cfg.seed,
        )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "grpo_log.jsonl"

        # 1. Build active policy & load SFT warm-start
        if route == "motorflow":
            model: nn.Module = MotorFlowModel.from_preset(cfg.preset).to(device)
        else:
            model = MotorHybridModel.from_preset(cfg.preset, freeze_backbone=True).to(device)
            if cfg.motorfield_ckpt and Path(cfg.motorfield_ckpt).exists():
                model.load_motorfield_checkpoint(cfg.motorfield_ckpt, map_location=device, strict=False)

        if cfg.stroke_bank and Path(cfg.stroke_bank).exists():
            if route == "motorflow":
                model.stroke_bank.load_cache(Path(cfg.stroke_bank))
            else:
                model.load_stroke_bank(Path(cfg.stroke_bank))

        sft_status = "fresh"
        if cfg.sft_ckpt and Path(cfg.sft_ckpt).exists():
            raw = torch.load(Path(cfg.sft_ckpt), map_location=device, weights_only=False)
            sd = raw.get("model_state_dict", raw) if isinstance(raw, dict) else raw
            res = model.load_state_dict(sd, strict=False)
            sft_status = (
                f"loaded:{cfg.sft_ckpt} (missing={len(res.missing_keys)}, unexpected={len(res.unexpected_keys)})"
            )

        # Freeze non-policy components & clone strictly frozen reference policy pi_ref
        for p in model.parameters():
            p.requires_grad_(False)
        if route == "motorflow":
            model.set_gradient_checkpointing(cfg.grad_checkpointing)
            for p in model.flow_dit.parameters():
                p.requires_grad_(True)
            ref_policy: nn.Module = copy.deepcopy(model.flow_dit).to(device).eval()
            trainable = list(model.flow_dit.parameters())
        else:
            model.set_gradient_checkpointing(cfg.grad_checkpointing)
            for p in model.residual_flow.parameters():
                p.requires_grad_(True)
            ref_policy = copy.deepcopy(model.residual_flow).to(device).eval()
            trainable = list(model.residual_flow.parameters())
        for p in ref_policy.parameters():
            p.requires_grad_(False)

        ref_snapshot = (
            [p.detach().clone() for p in ref_policy.parameters()] if cfg.smoke else None
        )

        # 2. Load strictly frozen Enrollment, lazy DualAxisPreferenceRM, and lazy HumanVsAICritic
        enrollment, enrollment_status = _load_frozen_enrollment(
            cfg.enrollment_ckpt, preset=cfg.preset, device=device
        )
        en_snapshot = (
            [p.detach().clone() for p in enrollment.parameters()]
            if (cfg.smoke and enrollment is not None)
            else None
        )
        preference_rm, pref_rm_status = _load_preference_rm_lazy(cfg.preference_rm_ckpt, device=device)
        human_critic, hc_status = _load_human_critic_lazy(cfg.human_critic_ckpt, device=device)

        scorer = DualAxisRewardScorer(
            preference_rm=preference_rm,
            human_critic=human_critic,
            enrollment=enrollment,
            w_human=cfg.w_human,
            w_style=cfg.w_style,
            contract_penalty=cfg.contract_penalty,
            ref_patches=cfg.ref_patches_per_writer,
            device=device,
        )

        train_examples = corpus.train_examples
        val_examples = corpus.val_examples if corpus.val_examples else corpus.train_examples
        tier_sampler = AestheticTierSampler(
            train_examples,
            cfg.aesthetic_manifest,
            tier_s_weight=cfg.tier_s_weight,
            tier_a_weight=cfg.tier_a_weight,
            tier_b_weight=cfg.tier_b_weight,
        )
        train_provider = FrozenWriterProvider(
            train_examples, enrollment, max_patches=cfg.ref_patches_per_writer, device=device
        )
        val_provider = FrozenWriterProvider(
            val_examples, enrollment, max_patches=cfg.ref_patches_per_writer, device=device
        )

        # Build deterministic validation prompt set
        val_rng = np.random.default_rng(cfg.seed + 909)
        val_prompts: List[Tuple[DocumentGraph, WriterPosterior]] = []
        for vi in range(min(cfg.eval_samples, len(val_examples))):
            ex_v = val_examples[vi]
            val_prompts.append((ex_v.graph, val_provider.get_writer(vi, val_rng)))

        optimizer = AdamW(trainable, lr=cfg.lr, betas=(0.9, 0.95), weight_decay=cfg.weight_decay)
        warmup = min(cfg.warmup_steps, max(1, cfg.total_steps // 10))
        scheduler = build_cosine_scheduler(
            optimizer, warmup_steps=warmup, total_steps=cfg.total_steps, min_lr_ratio=cfg.min_lr_ratio
        )

        profiler = VRAMProfiler(device)
        use_bf16 = bool(
            cfg.use_bf16
            and device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        vram_limit_mb = cfg.vram_limit_gb * 1024.0

        print(
            f"[Flow-GRPO] route={route} mode={mode} preset={cfg.preset} device={device} "
            f"G={cfg.group_size} K={cfg.ode_steps} w=({cfg.w_human:.2f},{cfg.w_style:.2f}) "
            f"kl_beta={cfg.kl_beta:.3f} sft={sft_status} rm={pref_rm_status} "
            f"critic={hc_status} enrollment={enrollment_status}",
            flush=True,
        )

        # Baseline evaluation on frozen SFT starting point
        init_val = evaluate_grpo_policy(
            route=route,
            model=model,
            val_items=val_prompts,
            scorer=scorer,
            casualness=cfg.casualness,
            seed=cfg.seed + 500,
            check_full_report=False,
        )
        best_reward = float(init_val["val_mean_reward"])
        best_ckpt = output_dir / "grpo_best.pt"
        latest_ckpt = output_dir / "grpo_latest.pt"

        t_start = time.perf_counter()
        history: List[Dict[str, Any]] = []
        last_val: Dict[str, float] = dict(init_val)
        initial_online_reward: Optional[float] = None
        best_online_reward = -1e9

        for step in range(cfg.total_steps):
            rng = np.random.default_rng(cfg.seed + step * 7919)
            ex_idx = tier_sampler.sample_index(rng)
            ex = train_examples[ex_idx]
            writer = train_provider.get_writer(ex_idx, rng)

            # 1. Online SDE group rollout (G candidates, no_grad)
            if route == "motorflow":
                candidates, transitions, ctx = _rollout_motorflow_group(
                    model,  # type: ignore[arg-type]
                    ref_policy,
                    ex.graph,
                    writer,
                    group_size=cfg.group_size,
                    ode_steps=cfg.ode_steps,
                    sde_noise_scale=cfg.sde_noise_scale,
                    casualness=cfg.casualness,
                    seed=cfg.seed + step * 131,
                    use_bf16=use_bf16,
                )
            else:
                candidates, transitions, ctx = _rollout_motorhybrid_group(
                    model,  # type: ignore[arg-type]
                    ref_policy,
                    ex.graph,
                    writer,
                    group_size=cfg.group_size,
                    ode_steps=cfg.ode_steps,
                    sde_noise_scale=cfg.sde_noise_scale,
                    casualness=cfg.casualness,
                    seed=cfg.seed + step * 131,
                    use_bf16=use_bf16,
                )

            if not candidates or not transitions:
                continue

            # 2. Score all G candidates with locked 0.65/0.35 + 9/9 contract gate
            breakdowns = scorer.score_candidates(ex.graph, candidates, writer)
            r_list = [b.r_total for b in breakdowns]
            mean_r = float(np.mean(r_list))
            mean_rh = float(np.mean([b.r_human_aesthetic for b in breakdowns]))
            mean_rs = float(np.mean([b.r_writer_style for b in breakdowns]))
            pass_rate = float(np.mean([1.0 if b.contract_passed else 0.0 for b in breakdowns]))
            mean_jerk = float(np.mean([b.jerk for b in breakdowns]))
            mean_phum = float(np.mean([b.p_human for b in breakdowns]))
            if initial_online_reward is None:
                initial_online_reward = mean_r
            best_online_reward = max(best_online_reward, mean_r)

            rewards_t = torch.tensor(r_list, device=device, dtype=torch.float32)

            # 3. Inner clipped GRPO / Flow-DPO policy updates with exact KL anchor to pi_ref
            model.train()
            if route == "motorflow":
                model.motor_vae.eval()  # type: ignore[union-attr]
            else:
                model.backbone.eval()  # type: ignore[union-attr]

            last_loss = 0.0
            last_policy_loss = 0.0
            last_kl = 0.0
            grad_norm = 0.0
            for _ep in range(max(1, int(cfg.ppo_epochs))):
                optimizer.zero_grad(set_to_none=True)
                loss_dict = _compute_policy_update_loss(
                    route=route,
                    mode=mode,
                    model=model,
                    transitions=transitions,
                    ctx=ctx,
                    rewards=rewards_t,
                    kl_beta=cfg.kl_beta,
                    clip_eps=cfg.clip_eps,
                    dpo_beta=cfg.dpo_beta,
                    use_bf16=use_bf16,
                )
                loss_dict["loss"].backward()
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip).item())
                optimizer.step()
                last_loss = float(loss_dict["loss"].detach().item())
                last_policy_loss = float(loss_dict["policy_loss"].item())
                last_kl = float(loss_dict["kl_to_sft"].item())
            scheduler.step()

            vram = profiler.snapshot()
            if vram["peak_allocated_mb"] > vram_limit_mb:
                raise RuntimeError(
                    f"Flow-GRPO peak VRAM {vram['peak_allocated_mb']:.1f} MB exceeded "
                    f"limit {vram_limit_mb:.1f} MB ({cfg.vram_limit_gb} GB)"
                )

            rec: Dict[str, Any] = {
                "route": route,
                "mode": mode,
                "step": step + 1,
                "mean_reward": mean_r,
                "max_reward": float(max(r_list)),
                "min_reward": float(min(r_list)),
                "r_human_aesthetic": mean_rh,
                "r_writer_style": mean_rs,
                "kl_to_sft": last_kl,
                "9of9_pass_rate": pass_rate,
                "mean_jerk": mean_jerk,
                "mean_p_human": mean_phum,
                "loss_grpo": last_loss,
                "policy_loss": last_policy_loss,
                "grad_norm": grad_norm,
                "lr": float(scheduler.get_last_lr()[0]),
                "peak_vram_mb": vram["peak_allocated_mb"],
            }

            eval_due = (
                cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0
            ) or (step + 1) == cfg.total_steps
            if eval_due:
                last_val = evaluate_grpo_policy(
                    route=route,
                    model=model,
                    val_items=val_prompts,
                    scorer=scorer,
                    casualness=cfg.casualness,
                    seed=cfg.seed + 500,
                    check_full_report=((step + 1) == cfg.total_steps),
                )
                rec.update(last_val)
                if (
                    last_val["val_9of9_pass_rate"] >= 1.0
                    and last_val["val_mean_reward"] >= best_reward - 1e-6
                ):
                    best_reward = float(last_val["val_mean_reward"])
                    _save_grpo_checkpoint(
                        best_ckpt,
                        route=route,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step + 1,
                        args_dict=asdict(cfg),
                        metrics=rec,
                    )

            history.append(rec)
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            if (step + 1) == 1 or (step + 1) % 10 == 0 or eval_due:
                val_str = ""
                if eval_due:
                    full_part = (
                        f" full_ok={bool(last_val['val_full_report_passed'])}"
                        if "val_full_report_passed" in last_val
                        else ""
                    )
                    val_str = (
                        f" | val_R={last_val['val_mean_reward']:.4f}"
                        f" val_9/9={last_val['val_9of9_pass_rate']:.2f}{full_part}"
                    )
                print(
                    f"[Flow-GRPO {route} step {step + 1}/{cfg.total_steps}] "
                    f"R={mean_r:.4f}(h={mean_rh:.3f},s={mean_rs:.3f}) "
                    f"kl={last_kl:.5f} 9/9={pass_rate:.2f} jerk={mean_jerk:.4f} "
                    f"loss={last_loss:.4f} vram={vram['peak_allocated_mb']:.0f}MB{val_str}",
                    flush=True,
                )

            save_due = (
                cfg.save_every_steps > 0 and (step + 1) % cfg.save_every_steps == 0
            ) or (step + 1) == cfg.total_steps
            if save_due:
                _save_grpo_checkpoint(
                    latest_ckpt,
                    route=route,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step + 1,
                    args_dict=asdict(cfg),
                    metrics=rec,
                )

        if not best_ckpt.exists():
            _save_grpo_checkpoint(
                best_ckpt,
                route=route,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                step=cfg.total_steps,
                args_dict=asdict(cfg),
                metrics=history[-1] if history else {},
            )

        elapsed_sec = max(time.perf_counter() - t_start, 1e-6)
        vram = profiler.snapshot()

        ref_frozen_verified = False
        enrollment_frozen_verified = False
        ckpt_reload_verified = False
        if cfg.smoke:
            assert best_ckpt.exists() and latest_ckpt.exists(), "Missing grpo checkpoints!"
            if ref_snapshot is not None:
                for p0, p1 in zip(ref_snapshot, ref_policy.parameters()):
                    assert torch.equal(p0, p1), "Frozen pi_ref mutated during Flow-GRPO!"
                ref_frozen_verified = True
            if en_snapshot is not None and enrollment is not None:
                for p0, p1 in zip(en_snapshot, enrollment.parameters()):
                    assert torch.equal(p0, p1), "Frozen enrollment mutated during Flow-GRPO!"
                enrollment_frozen_verified = True
            # Verify atomic checkpoint loads cleanly back into a fresh model
            if route == "motorflow":
                fresh = MotorFlowModel.from_preset(cfg.preset).to(device)
            else:
                fresh = MotorHybridModel.from_preset(cfg.preset, freeze_backbone=True).to(device)
            ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
            fresh.load_state_dict(ck["model_state_dict"], strict=True)
            ckpt_reload_verified = True

        summary: Dict[str, Any] = {
            "route": route,
            "mode": mode,
            "preset": cfg.preset,
            "device": str(device),
            "smoke": cfg.smoke,
            "w_human": float(cfg.w_human),
            "w_style": float(cfg.w_style),
            "kl_beta": float(cfg.kl_beta),
            "group_size": int(cfg.group_size),
            "sft_status": sft_status,
            "enrollment_status": enrollment_status,
            "preference_rm_status": pref_rm_status,
            "human_critic_status": hc_status,
            "aesthetic_tiers": tier_sampler.summary(),
            "steps_completed": len(history),
            "initial_val_reward": float(init_val["val_mean_reward"]),
            "final_val_reward": float(last_val["val_mean_reward"]),
            "best_val_reward": float(best_reward),
            "val_reward_delta": float(last_val["val_mean_reward"] - init_val["val_mean_reward"]),
            "best_val_reward_delta": float(best_reward - init_val["val_mean_reward"]),
            "initial_online_reward": float(initial_online_reward or 0.0),
            "best_online_reward": float(best_online_reward),
            "final_mean_reward": float(history[-1]["mean_reward"]) if history else 0.0,
            "final_r_human_aesthetic": float(history[-1]["r_human_aesthetic"]) if history else 0.0,
            "final_r_writer_style": float(history[-1]["r_writer_style"]) if history else 0.0,
            "final_kl_to_sft": float(history[-1]["kl_to_sft"]) if history else 0.0,
            "max_kl_to_sft": float(max((h["kl_to_sft"] for h in history), default=0.0)),
            "final_9of9_pass_rate": float(history[-1]["9of9_pass_rate"]) if history else 1.0,
            "validation": last_val,
            "elapsed_sec": elapsed_sec,
            "peak_vram_mb": vram["peak_allocated_mb"],
            "vram_limit_gb": cfg.vram_limit_gb,
            "ref_frozen_verified": ref_frozen_verified,
            "enrollment_frozen_verified": enrollment_frozen_verified,
            "ckpt_reload_verified": ckpt_reload_verified,
            "best_checkpoint_path": str(best_ckpt),
            "latest_checkpoint_path": str(latest_ckpt),
        }
        (output_dir / "grpo_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Optional[List[str]] = None) -> FlowGRPOArgs:
    p = argparse.ArgumentParser(
        description="Single-A100 Online Flow-GRPO / Flow-DPO trainer for MotorFlow & MotorHybrid"
    )
    p.add_argument("--route", choices=("motorflow", "motorhybrid"), default="motorflow")
    p.add_argument("--mode", choices=("grpo", "dpo"), default="grpo")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--manifest-dir", type=str, default=None)
    p.add_argument("--train-manifest", type=str, default=None)
    p.add_argument("--val-manifest", type=str, default=None)
    p.add_argument(
        "--output-dir", "--out-dir", dest="output_dir", type=str, default=str(DEFAULT_OUTPUT_DIR)
    )
    p.add_argument("--sft-ckpt", type=str, default=None)
    p.add_argument("--motorfield-ckpt", type=str, default=None)
    p.add_argument("--stroke-bank", type=str, default=None)
    p.add_argument("--enrollment-ckpt", type=str, default=None)
    p.add_argument("--preference-rm-ckpt", type=str, default=None)
    p.add_argument("--human-critic-ckpt", type=str, default=None)
    p.add_argument("--aesthetic-manifest", type=str, default=None)
    p.add_argument("--tier-s-weight", type=float, default=3.0)
    p.add_argument("--tier-a-weight", type=float, default=1.0)
    p.add_argument("--tier-b-weight", type=float, default=0.15)
    p.add_argument("--w-human", type=float, default=DEFAULT_W_HUMAN)
    p.add_argument("--w-style", type=float, default=DEFAULT_W_STYLE)
    p.add_argument("--kl-beta", type=float, default=0.04)
    p.add_argument("--clip-eps", type=float, default=0.20)
    p.add_argument("--dpo-beta", type=float, default=1.0)
    p.add_argument("--contract-penalty", type=float, default=2.0)
    p.add_argument("--group-size", type=int, default=4)
    p.add_argument("--ode-steps", type=int, default=4)
    p.add_argument("--sde-noise-scale", type=float, default=0.18)
    p.add_argument("--ppo-epochs", type=int, default=2)
    p.add_argument("--casualness", type=float, default=1.0)
    p.add_argument("--total-steps", type=int, default=400)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--ref-patches-per-writer", type=int, default=6)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false", default=True)
    p.add_argument("--vram-limit-gb", type=float, default=36.0)
    p.add_argument("--max-train-samples", type=int, default=4000)
    p.add_argument("--max-val-samples", type=int, default=200)
    p.add_argument("--max-segments", type=int, default=192)
    p.add_argument("--eval-every-steps", type=int, default=50)
    p.add_argument("--eval-samples", type=int, default=3)
    p.add_argument("--save-every-steps", type=int, default=50)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", default=False)
    ns = p.parse_args(argv)
    return FlowGRPOArgs(**vars(ns))


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_args(argv)
    summary = run_flow_grpo_colab(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
