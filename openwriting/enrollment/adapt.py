"""Constrained latent Test-Time Adaptation (TTA) for OpenWriting enrollment.

Optimizes ``WriterPosterior`` style anchors under a strict wall-clock budget
(default 15 seconds) with:
- Deterministic 80/20 enrollment holdout validation split.
- Exact analytical KL regularization ``D_KL(q_w || p_w)`` toward the amortized posterior.
- Strictly frozen generator (and renderer) weights throughout adaptation.
- Optional rank-2/4 LoRA forward hook strictly gated behind held-out improvement.
"""

from __future__ import annotations

import inspect
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts import (
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    GestureEvidence,
    MaterialPosterior,
    NodeType,
    Operation,
    ReferenceBatch,
    WriterPosterior,
)
from openwriting.enrollment.motor_dictionary import _as_tensor, writer_posterior_kl
from openwriting.enrollment.preprocess import (
    BIOMETRIC_SLOT_OFFSET,
    LINE_FEATURE_DIM,
    PATCH_SIZE,
    compute_soft_skeleton,
)


@dataclass
class AdaptationConfig:
    """Hyperparameters for constrained latent Test-Time Adaptation."""

    budget_seconds: float = 15.0
    max_steps: int = 40
    lr: float = 0.05
    kl_weight: float = 0.1
    holdout_ratio: float = 0.2
    seed: int = 42
    eval_every: int = 4
    logvar_delta_bound: float = 1.0
    enable_lora: bool = False
    lora_rank: int = 2
    lora_alpha: float = 1.0
    lora_lr: float = 1e-3
    lora_max_steps: int = 12
    lora_max_modules: int = 8
    min_lora_improvement: float = 1e-4
    verbose: bool = False
    # Phase 3 Closed-Loop Analysis-by-Synthesis TTA settings
    probe_text: str = "日照香炉飞流直下"
    biometrics_weight: float = 0.25
    max_kl_budget: float = 25.0
    closed_loop_ode_steps: int = 2
    r0_tile_px: int = 48
    r0_samples_per_segment: int = 8
    r0_stroke_width_mm: float = 0.36
    closed_loop_lr: Optional[float] = None
    closed_loop_kl_weight: Optional[float] = None

    def __post_init__(self) -> None:
        if self.budget_seconds < 0.0:
            raise ValueError(f"budget_seconds must be >= 0, got {self.budget_seconds}")
        if self.enable_lora and self.lora_rank not in (2, 4):
            raise ValueError(f"lora_rank must be 2 or 4 when enable_lora=True, got {self.lora_rank}")


@dataclass
class AdaptationReport:
    """Machine-readable diagnostics from a constrained TTA run."""

    steps_run: int
    train_patches: int
    val_patches: int
    initial_val_loss: Optional[float]
    best_val_loss: Optional[float]
    final_kl: float
    accepted: bool
    lora_enabled: bool
    lora_accepted: bool
    lora_val_loss: Optional[float]
    elapsed_seconds: float
    skipped_reason: Optional[str] = None
    initial_train_loss: Optional[float] = None
    final_train_loss: Optional[float] = None
    val_loss_delta: Optional[float] = None
    mode: str = "evidence"
    initial_cosine: Optional[float] = None
    best_cosine: Optional[float] = None
    val_initial_cosine: Optional[float] = None
    val_best_cosine: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mode": self.mode,
            "steps_run": self.steps_run,
            "train_patches": self.train_patches,
            "val_patches": self.val_patches,
            "initial_val_loss": self.initial_val_loss,
            "best_val_loss": self.best_val_loss,
            "val_loss_delta": self.val_loss_delta,
            "initial_train_loss": self.initial_train_loss,
            "final_train_loss": self.final_train_loss,
            "initial_cosine": self.initial_cosine,
            "best_cosine": self.best_cosine,
            "val_initial_cosine": self.val_initial_cosine,
            "val_best_cosine": self.val_best_cosine,
            "final_kl": self.final_kl,
            "accepted": self.accepted,
            "lora_enabled": self.lora_enabled,
            "lora_accepted": self.lora_accepted,
            "lora_val_loss": self.lora_val_loss,
            "elapsed_seconds": self.elapsed_seconds,
            "skipped_reason": self.skipped_reason,
        }


class LoRALinearHook(nn.Module):
    """Non-destructive rank-2/4 LoRA adapter attached via forward hook to a frozen Linear layer."""

    def __init__(self, target: nn.Linear, rank: int = 2, alpha: float = 1.0) -> None:
        super().__init__()
        if rank not in (2, 4):
            raise ValueError(f"LoRA rank must be 2 or 4, got {rank}")
        self.rank = rank
        self.scaling = float(alpha) / float(rank)
        device = target.weight.device
        dtype = target.weight.dtype
        self.lora_a = nn.Parameter(
            torch.randn(rank, target.in_features, device=device, dtype=dtype)
            * (1.0 / max(target.in_features, 1) ** 0.5)
        )
        # Zero init guarantees exact identity at step 0 before optimization.
        self.lora_b = nn.Parameter(torch.zeros(target.out_features, rank, device=device, dtype=dtype))
        self._handle = target.register_forward_hook(self._forward_hook)

    def _forward_hook(
        self,
        _module: nn.Module,
        inputs: Tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> torch.Tensor:
        x = inputs[0]
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return output + delta

    def remove(self) -> None:
        """Detach hook cleanly from the frozen target module."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class LoRAAdapterGroup(nn.Module):
    """Manages a set of non-destructive rank-2/4 LoRA hooks on a frozen generator."""

    def __init__(
        self,
        generator: nn.Module,
        rank: int = 2,
        alpha: float = 1.0,
        max_modules: int = 8,
    ) -> None:
        super().__init__()
        hooks: List[LoRALinearHook] = []
        linears = [m for m in generator.modules() if isinstance(m, nn.Linear)]
        # Prefer the last `max_modules` linear projections (closest to style/output heads).
        selected = linears[-max_modules:] if len(linears) > max_modules else linears
        for lin in selected:
            hooks.append(LoRALinearHook(lin, rank=rank, alpha=alpha))
        self.hooks = nn.ModuleList(hooks)
        self.active = len(hooks) > 0

    def remove(self) -> None:
        for hook in self.hooks:
            assert isinstance(hook, LoRALinearHook)
            hook.remove()
        self.active = False


def split_reference_batch(
    reference: ReferenceBatch,
    holdout_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[ReferenceBatch, Optional[ReferenceBatch], int, int]:
    """Deterministically split valid patches into 80% train and 20% holdout validation.

    Returns ``(train_ref, val_ref, total_train_valid, total_val_valid)``.
    When no batch item has at least 2 valid patches, ``val_ref`` is ``None``.
    """
    ref_t = reference.to_torch() if not reference.is_torch else reference
    valid = ref_t.valid
    assert isinstance(valid, torch.Tensor)
    b, n = valid.shape
    device = valid.device

    train_valid = torch.zeros_like(valid)
    val_valid = torch.zeros_like(valid)

    for bi in range(b):
        idx = torch.nonzero(valid[bi], as_tuple=False).squeeze(-1)
        k = int(idx.numel())
        if k == 0:
            continue
        if k == 1:
            train_valid[bi, idx[0]] = True
            continue
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(seed) + bi * 9973)
        perm = torch.randperm(k, generator=gen).to(device=device)
        idx_perm = idx[perm]
        n_val = max(1, int(round(k * holdout_ratio)))
        n_val = min(n_val, k - 1)
        val_idx = idx_perm[:n_val]
        train_idx = idx_perm[n_val:]
        train_valid[bi, train_idx] = True
        val_valid[bi, val_idx] = True

    n_train_total = int(train_valid.sum().item())
    n_val_total = int(val_valid.sum().item())

    def _masked_batch(mask: torch.Tensor) -> ReferenceBatch:
        # Update line_valid to keep only lines that still have >= 1 valid patch (or keep original if none).
        lv = ref_t.line_valid.clone()  # type: ignore[union-attr]
        return ReferenceBatch(
            rgb=ref_t.rgb,
            handwriting=ref_t.handwriting,
            occlusion=ref_t.occlusion,
            valid=mask,
            box_xyxy=ref_t.box_xyxy,
            line_id=ref_t.line_id,
            content_id=ref_t.content_id,
            content_conf=ref_t.content_conf,
            skeleton=ref_t.skeleton,
            line_features=ref_t.line_features,
            line_valid=lv,
        )

    train_ref = _masked_batch(train_valid)
    val_ref = _masked_batch(val_valid) if n_val_total > 0 else None
    return train_ref, val_ref, n_train_total, n_val_total


def _expected_evidence_nll(
    writer_q: WriterPosterior,
    evidence: GestureEvidence,
    global_obs_mean: Optional[torch.Tensor] = None,
    global_obs_logvar: Optional[torch.Tensor] = None,
    global_rel: Optional[torch.Tensor] = None,
    global_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Differentiable expected negative log-likelihood of reference evidence under ``q_w`` (FP32)."""
    device = writer_q.gesture_mean.device
    work_dtype = torch.float64 if writer_q.gesture_mean.dtype == torch.float64 else torch.float32

    with torch.amp.autocast(device_type=device.type, enabled=False):
        q_gmean = _as_tensor(writer_q.gesture_mean, device, work_dtype)  # [B, 96, 32]
        q_gvar = torch.exp(_as_tensor(writer_q.gesture_logvar, device, work_dtype).clamp(-6.0, 6.0))

        fam_prob = _as_tensor(evidence.family_prob, device, work_dtype).detach()  # [B, M, 96]
        obs_mean = _as_tensor(evidence.mean, device, work_dtype).detach()  # [B, M, 32]
        obs_lv = _as_tensor(evidence.logvar, device, work_dtype).detach().clamp(-6.0, 6.0)
        obs_prec = torch.exp(-obs_lv)  # [B, M, 32]
        rel = _as_tensor(evidence.reliability, device, work_dtype).detach()
        valid = _as_tensor(evidence.valid, device, torch.bool).detach()

        w = torch.where(valid, rel, torch.zeros_like(rel)).clamp(0.0, 1.0).unsqueeze(-1) * fam_prob  # [B, M, 96]
        w_sum = w.sum().clamp(min=1e-6)

        # Direct non-negative expected squared error E_{z~q}[(z_f - y_m)^2] = (mu_q[f] - y_m)^2 + var_q[f]
        # Computed directly in FP32 to guarantee zero BF16 catastrophic cancellation.
        diff_sq = (q_gmean.unsqueeze(1) - obs_mean.unsqueeze(2)).pow(2) + q_gvar.unsqueeze(1)  # [B, M, 96, 32]
        weighted_err = (diff_sq * obs_prec.unsqueeze(2)).mean(dim=-1)  # [B, M, 96]
        gest_nll = 0.5 * (w * weighted_err).sum() / w_sum

        if (
            global_obs_mean is not None
            and global_obs_logvar is not None
            and global_rel is not None
            and global_valid is not None
        ):
            q_glob_m = _as_tensor(writer_q.global_mean, device, work_dtype).unsqueeze(1)  # [B, 1, 256]
            q_glob_v = torch.exp(
                _as_tensor(writer_q.global_logvar, device, work_dtype).clamp(-6.0, 6.0)
            ).unsqueeze(1)
            g_m = _as_tensor(global_obs_mean, device, work_dtype).detach()
            g_prec = torch.exp(-_as_tensor(global_obs_logvar, device, work_dtype).detach().clamp(-6.0, 6.0))
            g_rel_t = _as_tensor(global_rel, device, work_dtype).detach()
            g_val_t = _as_tensor(global_valid, device, torch.bool).detach()
            g_w = torch.where(g_val_t, g_rel_t, torch.zeros_like(g_rel_t)).unsqueeze(-1)
            g_denom = g_w.sum().clamp(min=1e-6) * float(q_glob_m.shape[-1])
            glob_nll = 0.5 * (g_w * g_prec * ((q_glob_m - g_m).pow(2) + q_glob_v)).sum() / g_denom
            return gest_nll + glob_nll

        return gest_nll


def _build_default_evidence_loss(
    reference_encoder: Any,
    train_ref: ReferenceBatch,
    val_ref: ReferenceBatch,
) -> Tuple[Callable[[WriterPosterior], torch.Tensor], Callable[[WriterPosterior], torch.Tensor]]:
    """Precompute detached train/val evidence from ``reference_encoder`` for fast MAP/ELBO TTA."""
    with torch.no_grad():
        train_ev, train_aux = reference_encoder.extract_evidence(train_ref)
        val_ev, val_aux = reference_encoder.extract_evidence(val_ref)

    def _style_align(q: WriterPosterior, aux: Dict[str, Any]) -> torch.Tensor:
        with torch.amp.autocast(device_type=q.rhythm.device.type, enabled=False):
            qr = _as_tensor(q.rhythm, q.rhythm.device, torch.float32)
            qc = _as_tensor(q.constraint_style, q.constraint_style.device, torch.float32)
            tr = _as_tensor(aux["rhythm"], q.rhythm.device, torch.float32).detach()
            tc = _as_tensor(aux["constraint_style"], q.constraint_style.device, torch.float32).detach()
            return 0.15 * ((qr - tr).pow(2).mean() + (qc - tc).pow(2).mean())

    def train_loss_fn(q: WriterPosterior) -> torch.Tensor:
        return _expected_evidence_nll(
            q,
            train_ev,
            train_aux["global_obs_mean"],
            train_aux["global_obs_logvar"],
            train_aux["global_reliability"],
            train_aux["global_valid"],
        ) + _style_align(q, train_aux)

    def val_loss_fn(q: WriterPosterior) -> torch.Tensor:
        return _expected_evidence_nll(
            q,
            val_ev,
            val_aux["global_obs_mean"],
            val_aux["global_obs_logvar"],
            val_aux["global_reliability"],
            val_aux["global_valid"],
        ) + _style_align(q, val_aux)

    return train_loss_fn, val_loss_fn


def _build_patch_surrogate_loss(
    train_ref: ReferenceBatch,
    val_ref: ReferenceBatch,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Callable[[WriterPosterior], torch.Tensor], Callable[[WriterPosterior], torch.Tensor]]:
    """Fallback self-contained alignment loss when neither encoder nor generator is supplied."""

    def _summarize(ref: ReferenceBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        hw = _as_tensor(ref.handwriting, device, dtype).detach()
        valid = _as_tensor(ref.valid, device, torch.bool).detach()
        b, n = valid.shape
        # Pool 96x96 handwriting masks to 16x16 = 256-D deterministic structural signature.
        pooled = F.adaptive_avg_pool2d(hw.reshape(b * n, 1, 96, 96), (16, 16)).reshape(b, n, 256)
        v_f = valid.to(dtype).unsqueeze(-1)
        denom = v_f.sum(dim=1).clamp(min=1.0)
        mean_sig = (pooled * v_f).sum(dim=1) / denom  # [B, 256]
        # Gesture target summary [B, 96, 32] via deterministic pooling across spatial tiles.
        g_pool = F.adaptive_avg_pool2d(hw.reshape(b * n, 1, 96, 96), (8, 4)).reshape(b, n, 32)
        g_mean = ((g_pool * v_f).sum(dim=1) / denom).unsqueeze(1).expand(b, 96, 32)
        return mean_sig, g_mean

    tr_glob, tr_gest = _summarize(train_ref)
    va_glob, va_gest = _summarize(val_ref)

    def _loss(q: WriterPosterior, tgt_glob: torch.Tensor, tgt_gest: torch.Tensor) -> torch.Tensor:
        gm = _as_tensor(q.global_mean, device, dtype)
        glv = _as_tensor(q.global_logvar, device, dtype).clamp(-6.0, 6.0)
        gestm = _as_tensor(q.gesture_mean, device, dtype)
        gestlv = _as_tensor(q.gesture_logvar, device, dtype).clamp(-6.0, 6.0)
        return (
            0.5 * ((gm - tgt_glob) ** 2 + torch.exp(glv)).mean()
            + 0.5 * ((gestm - tgt_gest) ** 2 + torch.exp(gestlv)).mean()
        )

    return (
        lambda q: _loss(q, tr_glob, tr_gest),
        lambda q: _loss(q, va_glob, va_gest),
    )


def build_probe_document_graph(
    probe_text: str = "日照香炉飞流直下",
    *,
    char_size_mm: float = 7.0,
    pitch_mm: float = 9.0,
    margin_mm: float = 8.0,
) -> DocumentGraph:
    """Build a compact 6-10 character Chinese probe strip ``DocumentGraph`` for closed-loop TTA.

    Default probe covers horizontal, vertical, enclosure, top-bottom, and left-right
    complex Chinese radicals so generator strokes expose rich personal style geometry.
    """
    chars = [ch for ch in str(probe_text).strip() if not ch.isspace()]
    if not chars:
        chars = list("日照香炉飞流直下")
    chars = chars[:10]

    n_chars = len(chars)
    line_w = max(char_size_mm, (n_chars - 1) * pitch_mm + char_size_mm)
    page_w = line_w + 2.0 * margin_mm
    page_h = char_size_mm + 2.0 * margin_mm

    builder = DocumentGraphBuilder(
        metadata={
            "page_width_mm": float(page_w),
            "page_height_mm": float(page_h),
            "source": "enrollment_closed_loop_probe",
            "probe_text": "".join(chars),
        }
    )
    page_id = builder.add_node(NodeType.PAGE, [0.0, 0.0, page_w, page_h])
    reg_id = builder.add_node(
        NodeType.REGION,
        [margin_mm, margin_mm, page_w - margin_mm, page_h - margin_mm],
        parent_id=page_id,
    )
    line_id = builder.add_node(
        NodeType.LINE,
        [margin_mm, margin_mm, margin_mm + line_w, margin_mm + char_size_mm],
        parent_id=reg_id,
        constraints=ConstraintFlag.ALIGN_BASELINE,
        payload={"text": "".join(chars)},
    )

    prev_gid: Optional[int] = None
    for idx, ch in enumerate(chars):
        x0 = margin_mm + idx * pitch_mm
        y0 = margin_mm
        x1 = x0 + char_size_mm
        y1 = y0 + char_size_mm
        gid = builder.add_node(
            NodeType.GLYPH,
            [x0, y0, x1, y1],
            parent_id=line_id,
            content=ch,
            anchor_mm=[0.5 * (x0 + x1), y1],
            constraints=(
                ConstraintFlag.MANDATORY
                | ConstraintFlag.HANDWRITTEN
                | ConstraintFlag.ALIGN_BASELINE
            ),
            payload={"char": ch, "probe_index": idx},
        )
        if prev_gid is not None:
            builder.add_edge(prev_gid, gid, EdgeType.NEXT)
        prev_gid = gid

    return builder.build()


def _is_trajectory_generator(generator: Any) -> bool:
    """Return True if ``generator`` is an OpenWriting stroke generator (MotorField/MotorFlow/MotorHybrid)."""
    if generator is None:
        return False
    if hasattr(generator, "rollout_differentiable_probe") and callable(generator.rollout_differentiable_probe):
        return True
    if hasattr(generator, "differentiable_generate") and callable(generator.differentiable_generate):
        return True
    if hasattr(generator, "forward_graph") and callable(generator.forward_graph):
        return True
    if (
        hasattr(generator, "backbone")
        and hasattr(generator.backbone, "forward_graph")
        and hasattr(generator, "residual_flow")
    ):
        return True
    if (
        hasattr(generator, "flow_dit")
        and hasattr(generator, "motor_vae")
        and hasattr(generator, "graph_encoder")
        and hasattr(generator, "_encode_writer_vec")
    ):
        return True
    return False


def _extract_enrollment_style_embedding(writer: WriterPosterior) -> torch.Tensor:
    """Compute FP32 L2-normalized writer style embedding ``[B, D]`` from ``WriterPosterior``."""
    gm = writer.global_mean
    assert isinstance(gm, torch.Tensor)
    device = gm.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        gm_f = _as_tensor(writer.global_mean, device, torch.float32)          # [B, 256]
        gest_m = _as_tensor(writer.gesture_mean, device, torch.float32)       # [B, 96, 32]
        gest_ev = _as_tensor(writer.gesture_evidence, device, torch.float32)  # [B, 96]
        rh = _as_tensor(writer.rhythm, device, torch.float32)                 # [B, 32]
        cs = _as_tensor(writer.constraint_style, device, torch.float32)       # [B, 32]

        ev_w = gest_ev.clamp(min=0.0)
        ev_sum = ev_w.sum(dim=-1, keepdim=True)
        ev_norm = torch.where(
            ev_sum > 1e-6,
            ev_w / ev_sum.clamp(min=1e-6),
            torch.full_like(ev_w, 1.0 / float(gest_ev.shape[-1])),
        )
        gest_pool = (gest_m * ev_norm.unsqueeze(-1)).sum(dim=1)               # [B, 32]
        raw = torch.cat(
            [
                gm_f,
                gest_pool,
                rh[:, :BIOMETRIC_SLOT_OFFSET],
                cs[:, :BIOMETRIC_SLOT_OFFSET],
            ],
            dim=-1,
        )
        return F.normalize(raw, dim=-1, eps=1e-6)


def _compute_differentiable_patch_forensics(
    hw: torch.Tensor,
    valid: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute differentiable slant, ink-moment aspect, stroke width ratio, density & centroid jitter."""
    device = hw.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        hw_f = hw.float().clamp(0.0, 1.0)  # [B, N, 1, H, W]
        val_b = valid.to(device=device, dtype=torch.bool)
        b, n, _, ph, pw = hw_f.shape
        v_mask = val_b[:, :, None, None, None].to(torch.float32)
        safe_hw = hw_f * v_mask

        flat_hw = safe_hw.reshape(b * n, 1, ph, pw)
        sx_k = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=device,
            dtype=torch.float32,
        ).reshape(1, 1, 3, 3) / 8.0
        sy_k = sx_k.transpose(-1, -2)
        pad_hw = F.pad(flat_hw, (1, 1, 1, 1), mode="reflect")
        gx = F.conv2d(pad_hw, sx_k).reshape(b, n, ph, pw)
        gy = F.conv2d(pad_hw, sy_k).reshape(b, n, ph, pw)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        abs_gx = gx.abs()

        # 1. Differentiable signed slant (normalized by 15 deg) via smooth vertical edge weight
        vert_w = torch.sigmoid(8.0 * (abs_gx - 0.45 * gy.abs())) * safe_hw.squeeze(2) * abs_gx
        slant_num = (vert_w * torch.tanh(20.0 * gx) * gy).sum(dim=(1, 2, 3))
        slant_den = (vert_w * abs_gx).sum(dim=(1, 2, 3)).clamp(min=1e-4)
        slant_norm = (torch.atan2(slant_num, slant_den) * (180.0 / math.pi) / 15.0).clamp(-2.0, 2.0)

        # 2. Differentiable ink spatial-moment aspect ratio log(std_x / std_y) & baseline centroid std
        ys = torch.linspace(0.0, 1.0, ph, device=device, dtype=torch.float32).view(1, 1, ph, 1)
        xs = torch.linspace(0.0, 1.0, pw, device=device, dtype=torch.float32).view(1, 1, 1, pw)
        hw_sq = safe_hw.squeeze(2)  # [B, N, H, W]
        mass = hw_sq.sum(dim=(-2, -1))  # [B, N]
        v_f = (val_b & (mass > 1e-3)).to(torch.float32)
        v_cnt = v_f.sum(dim=1).clamp(min=1.0)
        safe_mass = mass.clamp(min=1e-4)

        cx = (hw_sq * xs).sum(dim=(-2, -1)) / safe_mass
        cy = (hw_sq * ys).sum(dim=(-2, -1)) / safe_mass
        var_x = (hw_sq * (xs - cx[:, :, None, None]).pow(2)).sum(dim=(-2, -1)) / safe_mass
        var_y = (hw_sq * (ys - cy[:, :, None, None]).pow(2)).sum(dim=(-2, -1)) / safe_mass
        std_x = torch.sqrt(var_x.clamp(min=1e-5))
        std_y = torch.sqrt(var_y.clamp(min=1e-5))

        log_aspect = (torch.log((std_x / std_y).clamp(0.25, 4.0)) * v_f).sum(dim=1) / v_cnt

        # 3. Differentiable stroke-width-to-height ratio (2 * area / edge_grad) / effective height
        edge_sum = gmag.sum(dim=(-2, -1)).clamp(min=1e-4)
        w_stroke_px = (2.0 * mass / edge_sum).clamp(0.5, 28.0)
        eff_h_px = (std_y * float(ph) * 3.464).clamp(min=8.0)
        swr = ((w_stroke_px / eff_h_px).clamp(0.01, 0.30) * v_f).sum(dim=1) / v_cnt

        # 4. Ink coverage density & vertical centroid jitter
        density = ((mass / float(ph * pw)) * v_f).sum(dim=1) / v_cnt
        cy_mean = (cy * v_f).sum(dim=1, keepdim=True) / v_cnt.unsqueeze(-1)
        cy_jitter = torch.sqrt((((cy - cy_mean).pow(2) * v_f).sum(dim=1) / v_cnt) + 1e-6)

        return {
            "slant_norm": slant_norm,
            "log_aspect": log_aspect,
            "swr": swr,
            "density": density,
            "cy_jitter": cy_jitter,
        }


class _ClosedLoopProbeObjective:
    """Differentiable Analysis-by-Synthesis TTA objective connecting generator -> R0 -> frozen encoder."""

    def __init__(
        self,
        generator: Any,
        reference_encoder: Any,
        train_ref: ReferenceBatch,
        val_ref: ReferenceBatch,
        *,
        config: AdaptationConfig,
        device: torch.device,
    ) -> None:
        self.generator = generator
        self.reference_encoder = reference_encoder
        self.config = config
        self.device = device
        self.probe_graph = build_probe_document_graph(probe_text=config.probe_text)
        self.glyph_nodes = [
            nid
            for nid in range(self.probe_graph.num_nodes)
            if int(self.probe_graph.node_type[nid]) == int(NodeType.GLYPH)
        ]

        # Precompute frozen target style embeddings & forensic biometrics for 80% train and 20% holdout.
        with torch.no_grad():
            tr_w = reference_encoder(train_ref)
            va_w = reference_encoder(val_ref)
            assert isinstance(tr_w, WriterPosterior) and isinstance(va_w, WriterPosterior)
            self.train_target_emb = _extract_enrollment_style_embedding(tr_w)[:1].detach()
            self.val_target_emb = _extract_enrollment_style_embedding(va_w)[:1].detach()

            self.train_target_bio = {
                k: v[:1].detach()
                for k, v in _compute_differentiable_patch_forensics(
                    _as_tensor(train_ref.handwriting, device, torch.float32),
                    _as_tensor(train_ref.valid, device, torch.bool),
                ).items()
            }
            self.val_target_bio = {
                k: v[:1].detach()
                for k, v in _compute_differentiable_patch_forensics(
                    _as_tensor(val_ref.handwriting, device, torch.float32),
                    _as_tensor(val_ref.valid, device, torch.bool),
                ).items()
            }

        # Cache static graph encoding & prototype plan across TTA steps (3x faster & C^inf smooth).
        self._motorfield_cache: Optional[Dict[str, Any]] = None
        self._motorflow_cache: Optional[Dict[str, Any]] = None

        mf_mod = None
        if hasattr(generator, "forward_graph") and hasattr(generator, "deformation_field"):
            mf_mod = generator
        elif (
            hasattr(generator, "backbone")
            and hasattr(generator.backbone, "forward_graph")
            and hasattr(generator.backbone, "deformation_field")
        ):
            mf_mod = generator.backbone

        if mf_mod is not None:
            with torch.no_grad():
                mf_param = next(mf_mod.parameters())
                mf_dev, mf_dt = mf_param.device, mf_param.dtype
                g_enc = mf_mod.graph_encoder(self.probe_graph)
                w_cond0 = mf_mod.writer_conditioning(tr_w)
                if w_cond0.global_cond.shape[0] > 1:
                    w_cond0 = type(w_cond0)(
                        global_cond=w_cond0.global_cond[:1],
                        rhythm_cond=w_cond0.rhythm_cond[:1],
                        constraint_cond=w_cond0.constraint_cond[:1],
                        gesture_tokens=w_cond0.gesture_tokens[:1],
                        gesture_gate=w_cond0.gesture_gate[:1],
                        epistemic_uncertainty=w_cond0.epistemic_uncertainty[:1],
                        raw_global_mean=w_cond0.raw_global_mean[:1],
                        raw_rhythm=w_cond0.raw_rhythm[:1],
                        raw_constraint_style=w_cond0.raw_constraint_style[:1],
                    )
                gen_rng = torch.Generator(device=mf_dev if mf_dev.type == "cuda" else "cpu")
                gen_rng.manual_seed(int(config.seed) & 0xFFFFFFFFFFFFFFFF)
                ws0 = mf_mod.writing_state(g_enc, w_cond0, generator=gen_rng)
                writable_nodes = mf_mod._select_writable_nodes(self.probe_graph)
                candidates = [mf_mod._build_node_candidates(self.probe_graph, nid) for nid in writable_nodes]
                if writable_nodes:
                    w_idx_t = torch.tensor(writable_nodes, device=mf_dev, dtype=torch.long)
                    sel_kwargs: Dict[str, Any] = {
                        "generator": gen_rng,
                        "force_canonical": False,
                    }
                    sel_sig = inspect.signature(mf_mod.variant_selector.select).parameters
                    if "neatness" in sel_sig and hasattr(mf_mod.deformation_field, "biometric_bridge"):
                        meta0 = tr_w.metadata if isinstance(tr_w.metadata, dict) else {}
                        exp_bio0 = meta0.get("biometrics") if isinstance(meta0.get("biometrics"), dict) else None
                        bio_prev = mf_mod.deformation_field.biometric_bridge(
                            w_cond0, explicit_biometrics=exp_bio0
                        )
                        sel_kwargs["neatness"] = float(bio_prev["neatness"].detach().item())
                    if "cursiveness_scores" in sel_sig and hasattr(mf_mod.stroke_bank, "get_cursiveness_vector"):
                        curs_scores: List[List[float]] = []
                        for nid, cands in zip(writable_nodes, candidates):
                            nt = int(self.probe_graph.node_type[nid])
                            if nt in (
                                int(NodeType.GLYPH),
                                int(NodeType.LABEL),
                                int(NodeType.ANNOTATION),
                                int(NodeType.RADICAL),
                            ):
                                curs_scores.append(
                                    mf_mod.stroke_bank.get_cursiveness_vector(
                                        self.probe_graph.content_of(nid), len(cands)
                                    )
                                )
                            else:
                                curs_scores.append([0.0] * len(cands))
                        sel_kwargs["cursiveness_scores"] = curs_scores
                    selected_k, _ = mf_mod.variant_selector.select(
                        g_enc.node_embeddings[:, w_idx_t, :],
                        ws0.state_seq[:, w_idx_t, :],
                        w_cond0,
                        candidates,
                        **sel_kwargs,
                    )
                    chosen_protos = [candidates[i][k] for i, k in enumerate(selected_k)]
                    packed, pinned_anchors = mf_mod._assemble_prototype_batch(
                        writable_nodes, chosen_protos, device=mf_dev, dtype=mf_dt
                    )
                else:
                    packed, pinned_anchors = None, None
                self._motorfield_cache = {
                    "graph_enc": g_enc,
                    "packed": packed,
                    "pinned_anchors": pinned_anchors,
                }
        elif (
            hasattr(generator, "flow_dit")
            and hasattr(generator, "motor_vae")
            and hasattr(generator, "graph_encoder")
        ):
            with torch.no_grad():
                g_enc = generator.graph_encoder(self.probe_graph)
                w_vec0 = generator._encode_writer_vec(tr_w)[:1]
                plan_kwargs: Dict[str, Any] = {
                    "graph": self.probe_graph,
                    "node_embeddings": g_enc.node_embeddings,
                    "writer_vec": w_vec0,
                    "seed": config.seed,
                }
                plan_sig = inspect.signature(generator._build_anchor_plan).parameters
                if "neatness" in plan_sig and hasattr(generator, "biometric_bridge"):
                    bio0 = generator.biometric_bridge.decode(tr_w, device=w_vec0.device)
                    plan_kwargs["neatness"] = float(bio0["neatness"].detach().item())
                plan = generator._build_anchor_plan(**plan_kwargs)
            self._motorflow_cache = {"graph_enc": g_enc, "plan": plan}

    def _rollout_motorfield_cached(
        self,
        mf_mod: Any,
        q_writer: WriterPosterior,
        *,
        seed: int,
    ) -> Dict[str, Any]:
        """Differentiable MotorField probe forward using cached graph/prototypes (zero inplace ops)."""
        cache = self._motorfield_cache
        assert cache is not None
        packed = cache["packed"]
        if packed is None:
            return {"empty": True}

        mf_param = next(mf_mod.parameters())
        mf_dev = mf_param.device
        g_enc = cache["graph_enc"]
        w_cond = mf_mod.writer_conditioning(q_writer)
        if w_cond.global_cond.shape[0] > 1:
            w_cond = type(w_cond)(
                global_cond=w_cond.global_cond[:1],
                rhythm_cond=w_cond.rhythm_cond[:1],
                constraint_cond=w_cond.constraint_cond[:1],
                gesture_tokens=w_cond.gesture_tokens[:1],
                gesture_gate=w_cond.gesture_gate[:1],
                epistemic_uncertainty=w_cond.epistemic_uncertainty[:1],
                raw_global_mean=w_cond.raw_global_mean[:1],
                raw_rhythm=w_cond.raw_rhythm[:1],
                raw_constraint_style=w_cond.raw_constraint_style[:1],
            )
        gen_rng = torch.Generator(device=mf_dev if mf_dev.type == "cuda" else "cpu")
        gen_rng.manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        ws_out = mf_mod.writing_state(g_enc, w_cond, generator=gen_rng)

        meta = q_writer.metadata if isinstance(q_writer.metadata, dict) else {}
        explicit_bio = meta.get("biometrics") if isinstance(meta.get("biometrics"), dict) else None

        deform_out = mf_mod.deformation_field(
            canon_bezier=packed["canon_bezier"],
            operation=packed["operation"],
            component_id=packed["component_id"],
            gesture_family=packed["gesture_family"],
            seg_node_idx=packed["seg_node_idx"],
            is_mm_space=packed["is_mm_space"],
            stroke_id=packed["stroke_id"],
            node_emb=g_enc.node_embeddings.detach(),
            state_seq=ws_out.state_seq,
            policy=ws_out.policy,
            writer_cond=w_cond,
            node_boxes_mm=g_enc.node_boxes_mm.detach(),
            node_types=g_enc.node_types.detach(),
            graph=self.probe_graph,
            pinned_anchors=cache["pinned_anchors"],
            project_constraints=False,
            biometric_priors=explicit_bio,
            generator=gen_rng,
        )
        seg_node_idx = packed["seg_node_idx"]
        dyn = mf_mod.dynamics_head(
            bezier_mm=deform_out.bezier_mm,
            operation=packed["operation"],
            stroke_features=deform_out.stroke_features,
            state_seg=ws_out.state_seq[0, seg_node_idx],
            speed_scale=ws_out.policy.speed_scale[0, seg_node_idx],
            writer_cond=w_cond,
            mode="generate",
        )
        return {
            "empty": False,
            "bezier_mm": deform_out.bezier_mm,
            "pressure": dyn["pressure"],
            "duration_ms": dyn["duration_ms"],
            "operation": packed["operation"],
            "node_id": seg_node_idx,
            "stroke_id": packed["stroke_id"],
        }

    def _rollout_strokes(self, q_writer: WriterPosterior) -> Dict[str, torch.Tensor]:
        """Run differentiable stroke generation on ``self.probe_graph`` conditioned on ``q_writer``."""
        gen = self.generator
        seed = int(self.config.seed)

        if hasattr(gen, "rollout_differentiable_probe") and callable(gen.rollout_differentiable_probe):
            return gen.rollout_differentiable_probe(self.probe_graph, q_writer, seed=seed)
        if hasattr(gen, "differentiable_generate") and callable(gen.differentiable_generate):
            return gen.differentiable_generate(self.probe_graph, q_writer, seed=seed)

        # Case 1: MotorFieldModel (differentiable cached probe forward)
        if hasattr(gen, "forward_graph") and callable(gen.forward_graph):
            out = (
                self._rollout_motorfield_cached(gen, q_writer, seed=seed)
                if self._motorfield_cache is not None
                else gen.forward_graph(
                    self.probe_graph,
                    q_writer,
                    seed=seed,
                    include_air_moves=False,
                    project_constraints=False,
                )
            )
            return {
                "bezier_mm": out["bezier_mm"],
                "pressure": out["pressure"],
                "operation": out["operation"],
                "node_id": out["node_id"],
            }

        # Case 2: MotorHybridModel (backbone MotorField + differentiable ResidualFlowDiT)
        if hasattr(gen, "backbone") and hasattr(gen.backbone, "forward_graph") and hasattr(gen, "residual_flow"):
            base_out = (
                self._rollout_motorfield_cached(gen.backbone, q_writer, seed=seed)
                if self._motorfield_cache is not None
                else gen.backbone.forward_graph(
                    self.probe_graph,
                    q_writer,
                    seed=seed,
                    include_air_moves=False,
                    project_constraints=False,
                )
            )
            if base_out.get("empty", False):
                return {
                    "bezier_mm": torch.zeros((0, 4, 2), device=self.device),
                    "pressure": torch.zeros((0, 4), device=self.device),
                    "operation": torch.zeros((0,), dtype=torch.long, device=self.device),
                    "node_id": torch.zeros((0,), dtype=torch.long, device=self.device),
                }
            bez = base_out["bezier_mm"]
            press = base_out["pressure"]
            ops = base_out["operation"]
            nids = base_out["node_id"]
            sids = base_out["stroke_id"]
            dur = base_out["duration_ms"]

            try:
                from openwriting.models.hybrid.model import (
                    _build_local_graph_slice,
                    _classify_gesture_families_mm,
                )
                from openwriting.models.hybrid.residual_flow import (
                    RESIDUAL_DIM,
                    apply_bounded_c0_residual_torch,
                    build_base_segment_context,
                    compute_segment_safety_and_scale,
                )
                from openwriting.models.motorflow.sampler import build_time_schedule

                rf = gen.residual_flow
                rf_param = next(rf.parameters())
                rf_dev, rf_dt = rf_param.device, rf_param.dtype
                nid_np = nids.detach().cpu().numpy().astype(np.int32)
                sid_np = sids.detach().cpu().numpy().astype(np.int32)
                op_np = ops.detach().cpu().numpy().astype(np.uint8)
                bez_np = bez.detach().float().cpu().numpy()
                glyph_sz_np, safety_np = compute_segment_safety_and_scale(self.probe_graph, nid_np, op_np)
                base_ctx_np = build_base_segment_context(
                    self.probe_graph, bez_np, nid_np, sid_np, op_np, safety_np
                )
                gf_np = _classify_gesture_families_mm(self.probe_graph, bez_np, nid_np)
                g_enc = gen.backbone.graph_encoder(self.probe_graph)
                g_nodes = g_enc.node_embeddings[0].detach().to(device=rf_dev, dtype=rf_dt)
                c_nodes = _build_local_graph_slice(self.probe_graph, nid_np)
                c_idx = torch.tensor(c_nodes, dtype=torch.long, device=rf_dev)

                n_seg = len(nid_np)
                ctx_t = torch.from_numpy(base_ctx_np).unsqueeze(0).to(device=rf_dev, dtype=rf_dt)
                op_t = ops.long().unsqueeze(0).to(device=rf_dev)
                gf_t = torch.from_numpy(gf_np).long().unsqueeze(0).to(device=rf_dev)
                nid_clamped = nids.long().clamp(0, max(self.probe_graph.num_nodes - 1, 0)).to(device=rf_dev)
                seg_node_emb_t = g_nodes.index_select(0, nid_clamped).unsqueeze(0)
                g_ctx_t = g_nodes.index_select(0, c_idx).unsqueeze(0)
                seg_mask_t = torch.ones((1, n_seg), dtype=torch.bool, device=rf_dev)
                g_mask_t = torch.ones((1, len(c_nodes)), dtype=torch.bool, device=rf_dev)

                w_vec, g_toks, _ = rf.encode_writer(q_writer, device=rf_dev, dtype=rf_dt)
                w_vec = w_vec[:1]
                g_toks = g_toks[:1]

                cpu_g = torch.Generator(device="cpu").manual_seed((seed + 1337) & 0xFFFFFFFFFFFFFFFF)
                z = torch.randn((1, n_seg, RESIDUAL_DIM), generator=cpu_g, dtype=torch.float32).to(
                    device=rf_dev, dtype=rf_dt
                )
                steps = max(1, int(self.config.closed_loop_ode_steps))
                ts = build_time_schedule(steps, schedule="uniform", device=rf_dev)
                for si in range(steps):
                    dt = (ts[si + 1] - ts[si]).to(dtype=rf_dt)
                    v = rf(
                        z_t=z,
                        t=ts[si].expand(1).to(dtype=rf_dt),
                        base_ctx=ctx_t,
                        operation=op_t,
                        gesture_family=gf_t,
                        seg_node_emb=seg_node_emb_t,
                        graph_tokens=g_ctx_t,
                        writer_vec=w_vec,
                        gesture_tokens=g_toks,
                        seg_mask=seg_mask_t,
                        graph_mask=g_mask_t,
                    )
                    z = z + dt * v

                new_bez, new_press, _ = apply_bounded_c0_residual_torch(
                    raw_residual=z[0].float(),
                    base_bezier_mm=bez.to(device=rf_dev, dtype=torch.float32),
                    base_pressure=press.to(device=rf_dev, dtype=torch.float32),
                    base_duration_ms=dur.to(device=rf_dev, dtype=torch.float32),
                    node_id=nid_np,
                    stroke_id=sid_np,
                    operation=op_np,
                    glyph_size_mm=torch.from_numpy(glyph_sz_np).to(device=rf_dev, dtype=torch.float32),
                    safety_gate=torch.from_numpy(safety_np).to(device=rf_dev, dtype=torch.float32),
                    max_residual_ratio=float(gen.config.residual_flow.max_residual_ratio),
                    max_pressure_delta=float(gen.config.residual_flow.max_pressure_delta),
                    max_log_dur_delta=float(gen.config.residual_flow.max_log_dur_delta),
                    residual_scale=float(gen.config.default_residual_scale),
                )
                bez, press = new_bez, new_press
            except Exception:
                # Gracefully fall back to live backbone forward_graph tensors if hybrid helper differs.
                pass

            return {"bezier_mm": bez, "pressure": press, "operation": ops, "node_id": nids}

        # Case 3: MotorFlowModel (differentiable 2-step Euler FlowDiT + MotorVAE.decode)
        assert self._motorflow_cache is not None
        g_enc = self._motorflow_cache["graph_enc"]
        plan = self._motorflow_cache["plan"]
        num_seg = int(plan["num_segments"])
        param = next(gen.parameters())
        m_dev, m_dt = param.device, param.dtype
        if num_seg == 0:
            return {
                "bezier_mm": torch.zeros((0, 4, 2), device=m_dev, dtype=torch.float32),
                "pressure": torch.zeros((0, 4), device=m_dev, dtype=torch.float32),
                "operation": torch.zeros((0,), dtype=torch.long, device=m_dev),
                "node_id": torch.zeros((0,), dtype=torch.long, device=m_dev),
            }

        writer_vec = gen._encode_writer_vec(q_writer)[:1]  # [1, d_writer], LIVE grad!
        stride = int(gen.config.vae.block_stride)
        num_blocks = (num_seg + stride - 1) // stride
        d_lat = int(gen.config.vae.d_latent)

        cpu_g = torch.Generator(device="cpu").manual_seed(seed & 0xFFFFFFFFFFFFFFFF)
        z = torch.randn((1, num_blocks, d_lat), generator=cpu_g, dtype=torch.float32).to(
            device=m_dev, dtype=m_dt
        )
        steps = max(1, int(self.config.closed_loop_ode_steps))
        ts = torch.linspace(0.0, 1.0, steps + 1, device=m_dev, dtype=m_dt)
        for si in range(steps):
            dt = ts[si + 1] - ts[si]
            v = gen.flow_dit(
                z_t=z,
                t=ts[si].expand(1),
                graph_tokens=g_enc.node_embeddings.detach().to(device=m_dev, dtype=m_dt),
                writer_cond=writer_vec.to(device=m_dev, dtype=m_dt),
                graph_mask=g_enc.node_mask.detach().to(device=m_dev),
            )
            z = z + dt * v

        decoded = gen.motor_vae.decode(z, target_seq_len=num_seg, anchor_mode=True)
        bez_delta = decoded["bezier_local"][0].float()  # [S, 4, 2]
        press_out = decoded["pressure"][0].float()      # [S, 4]

        base_bez_t = torch.from_numpy(plan["base_bezier_mm"]).to(device=m_dev, dtype=torch.float32)
        ops_t = torch.from_numpy(plan["operation"].astype(np.int64)).to(device=m_dev)
        nids_t = torch.from_numpy(plan["node_id"].astype(np.int64)).to(device=m_dev)
        is_prec = torch.from_numpy(plan["is_precision"]).to(device=m_dev)
        box_sc = torch.from_numpy(plan["box_scales"]).to(device=m_dev, dtype=torch.float32).clamp(max=12.0)

        active_deform = (~is_prec) & (ops_t != int(Operation.LIFT)) & (ops_t != int(Operation.AIR_MOVE))
        res_scale = float(getattr(gen.config, "residual_scale", 0.08))
        scale_xy = (box_sc * res_scale).unsqueeze(1) * active_deform.to(torch.float32).view(-1, 1, 1)
        bez_mm = base_bez_t + bez_delta * scale_xy

        # Mirror Phase 3 MotorFlowBiometricBridge differentiable slant & aspect shear when present.
        if hasattr(gen, "biometric_bridge") and hasattr(gen.biometric_bridge, "decode"):
            bio = gen.biometric_bridge.decode(q_writer, device=m_dev)
            boxes_t = torch.from_numpy(self.probe_graph.box_xyxy_mm.astype(np.float32)).to(device=m_dev)
            nid_clamped = nids_t.clamp(0, max(self.probe_graph.num_nodes - 1, 0))
            seg_boxes = boxes_t[nid_clamped]
            cx = 0.5 * (seg_boxes[:, 0] + seg_boxes[:, 2])
            cy = 0.5 * (seg_boxes[:, 1] + seg_boxes[:, 3])
            rel_x = (bez_mm[:, :, 0] - cx.unsqueeze(1)) * bio["aspect_x"]
            rel_y = (bez_mm[:, :, 1] - cy.unsqueeze(1)) * bio["aspect_y"]
            sh_x = rel_x - torch.tan(bio["slant_rad"]) * rel_y
            styled_bez = torch.stack([cx.unsqueeze(1) + sh_x, cy.unsqueeze(1) + rel_y], dim=-1)
            bez_mm = torch.where(active_deform.view(-1, 1, 1), styled_bez, bez_mm)

        return {
            "bezier_mm": bez_mm,
            "pressure": press_out,
            "operation": ops_t,
            "node_id": nids_t,
        }

    def _rasterize_probe_reference_batch(
        self,
        strokes: Dict[str, torch.Tensor],
    ) -> ReferenceBatch:
        """Differentiably rasterize generated probe strokes into a ``ReferenceBatch`` via Tier-R0."""
        from openwriting.renderer.r0_coverage import render_r0_tile

        bez_mm = strokes["bezier_mm"].to(device=self.device, dtype=torch.float32)
        press = strokes["pressure"].to(device=self.device, dtype=torch.float32)
        ops = strokes["operation"].to(device=self.device, dtype=torch.long)
        nids = strokes["node_id"].to(device=self.device, dtype=torch.long)

        tile_px = max(24, min(PATCH_SIZE, int(self.config.r0_tile_px)))
        n_samples = max(4, int(self.config.r0_samples_per_segment))
        stroke_w = float(self.config.r0_stroke_width_mm)

        hw_patches: List[torch.Tensor] = []
        boxes_px: List[List[float]] = []
        valid_flags: List[bool] = []
        px_per_mm = 10.0

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            for gid in self.glyph_nodes:
                box = self.probe_graph.box_xyxy_mm[gid]
                x0, y0, x1, y1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
                bw = max(x1 - x0, 1.0)
                bh = max(y1 - y0, 1.0)
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                side_mm = max(bw, bh) * 1.18
                ox = cx - 0.5 * side_mm
                oy = cy - 0.5 * side_mm
                dpi = float(tile_px) * 25.4 / side_mm

                seg_idx = torch.nonzero(nids == gid, as_tuple=False).squeeze(-1)
                if seg_idx.numel() == 0:
                    cov_96 = torch.zeros((1, PATCH_SIZE, PATCH_SIZE), device=self.device, dtype=torch.float32)
                    valid_flags.append(False)
                else:
                    r0 = render_r0_tile(
                        bezier_mm=bez_mm[seg_idx],
                        pressure=press[seg_idx],
                        width_mm=stroke_w,
                        operation=ops[seg_idx],
                        tile_origin_mm=(ox, oy),
                        tile_size_px=(tile_px, tile_px),
                        dpi=dpi,
                        samples_per_segment=n_samples,
                        cull_to_tile=True,
                    )
                    cov = r0.coverage.unsqueeze(0).unsqueeze(0)  # [1, 1, tile_px, tile_px]
                    if tile_px != PATCH_SIZE:
                        cov = F.interpolate(
                            cov, size=(PATCH_SIZE, PATCH_SIZE), mode="bilinear", align_corners=False
                        )
                    cov_96 = cov.squeeze(0).clamp(0.0, 1.0)  # [1, 96, 96]
                    valid_flags.append(True)
                hw_patches.append(cov_96)
                boxes_px.append([x0 * px_per_mm, y0 * px_per_mm, x1 * px_per_mm, y1 * px_per_mm])

            hw_t = torch.stack(hw_patches, dim=0).unsqueeze(0)  # [1, K, 1, 96, 96], LIVE grad!
            k = hw_t.shape[1]
            rgb_t = (0.95 * (1.0 - hw_t) + 0.08 * hw_t).expand(1, k, 3, PATCH_SIZE, PATCH_SIZE)
            occ_t = torch.zeros_like(hw_t)
            skel_t = compute_soft_skeleton(hw_t)
            val_t = torch.tensor([valid_flags], dtype=torch.bool, device=self.device)
            box_t = torch.tensor([boxes_px], dtype=torch.float32, device=self.device)
            lid_t = torch.zeros((1, k), dtype=torch.int32, device=self.device)
            cid_t = torch.full((1, k), -1, dtype=torch.int32, device=self.device)
            cconf_t = torch.zeros((1, k), dtype=torch.float32, device=self.device)
            lfeat_t = torch.zeros((1, 1, LINE_FEATURE_DIM), dtype=torch.float32, device=self.device)
            lval_t = torch.ones((1, 1), dtype=torch.bool, device=self.device)

        return ReferenceBatch(
            rgb=rgb_t,
            handwriting=hw_t,
            occlusion=occ_t,
            valid=val_t,
            box_xyxy=box_t,
            line_id=lid_t,
            content_id=cid_t,
            content_conf=cconf_t,
            skeleton=skel_t,
            line_features=lfeat_t,
            line_valid=lval_t,
        )

    def _score_against_target(
        self,
        gen_emb: torch.Tensor,
        gen_bio: Dict[str, torch.Tensor],
        *,
        split: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        tgt_emb = self.train_target_emb if split == "train" else self.val_target_emb
        tgt_bio = self.train_target_bio if split == "train" else self.val_target_bio
        cos_sim = (gen_emb * tgt_emb).sum(dim=-1).mean()
        l_cos = 1.0 - cos_sim
        l_bio = (
            (gen_bio["slant_norm"] - tgt_bio["slant_norm"]).pow(2).mean()
            + (gen_bio["log_aspect"] - tgt_bio["log_aspect"]).pow(2).mean()
            + 4.0 * (gen_bio["swr"] - tgt_bio["swr"]).pow(2).mean()
            + 2.0 * (gen_bio["density"] - tgt_bio["density"]).pow(2).mean()
            + 2.0 * (gen_bio["cy_jitter"] - tgt_bio["cy_jitter"]).pow(2).mean()
        )
        loss = l_cos + float(self.config.biometrics_weight) * l_bio
        return loss, cos_sim

    def evaluate(
        self,
        q_writer: WriterPosterior,
        *,
        split: str = "train",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return ``(closed_loop_loss, cosine_similarity)`` for ``split`` in ``('train', 'val')``."""
        strokes = self._rollout_strokes(q_writer)
        gen_ref = self._rasterize_probe_reference_batch(strokes)
        gen_w = self.reference_encoder(gen_ref)
        assert isinstance(gen_w, WriterPosterior)

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            gen_emb = _extract_enrollment_style_embedding(gen_w)[:1]
            gen_bio = _compute_differentiable_patch_forensics(gen_ref.handwriting, gen_ref.valid)
            return self._score_against_target(gen_emb, gen_bio, split=split)

    def evaluate_both(
        self,
        q_writer: WriterPosterior,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(train_loss, train_cos, val_loss, val_cos)`` in a single rollout pass."""
        strokes = self._rollout_strokes(q_writer)
        gen_ref = self._rasterize_probe_reference_batch(strokes)
        gen_w = self.reference_encoder(gen_ref)
        assert isinstance(gen_w, WriterPosterior)

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            gen_emb = _extract_enrollment_style_embedding(gen_w)[:1]
            gen_bio = _compute_differentiable_patch_forensics(gen_ref.handwriting, gen_ref.valid)
            tr_l, tr_c = self._score_against_target(gen_emb, gen_bio, split="train")
            va_l, va_c = self._score_against_target(gen_emb, gen_bio, split="val")
            return tr_l, tr_c, va_l, va_c


def save_profile(
    path: Union[str, Path],
    writer: WriterPosterior,
    material: Optional[MaterialPosterior] = None,
    *,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save a compact ``< 50 KB`` reusable personal ``.owprofile.pt`` profile."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    w_t = writer.to_torch(device="cpu") if not writer.is_torch else writer.to("cpu")

    payload: Dict[str, Any] = {
        "schema": "openwriting_profile_v1",
        "writer": {
            "global_mean": w_t.global_mean.detach().to(torch.float32).cpu(),
            "global_logvar": w_t.global_logvar.detach().to(torch.float32).cpu(),
            "gesture_mean": w_t.gesture_mean.detach().to(torch.float32).cpu(),
            "gesture_logvar": w_t.gesture_logvar.detach().to(torch.float32).cpu(),
            "gesture_evidence": w_t.gesture_evidence.detach().to(torch.float32).cpu(),
            "rhythm": w_t.rhythm.detach().to(torch.float32).cpu(),
            "constraint_style": w_t.constraint_style.detach().to(torch.float32).cpu(),
            "quality": w_t.quality.detach().to(torch.float32).cpu(),
            "metadata": dict(w_t.metadata),
        },
        "material": None,
        "extra_metadata": dict(extra_metadata) if extra_metadata else {},
    }
    if material is not None:
        m_t = material.to_torch(device="cpu") if not material.is_torch else material.to("cpu")
        payload["material"] = {
            "pen_logits": m_t.pen_logits.detach().to(torch.float32).cpu(),
            "ink_rgb_linear": m_t.ink_rgb_linear.detach().to(torch.float32).cpu(),
            "params": m_t.params.detach().to(torch.float32).cpu(),
            "logvar": m_t.logvar.detach().to(torch.float32).cpu(),
            "metadata": dict(m_t.metadata),
        }

    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, target)
    return target


def load_profile(
    path: Union[str, Path],
    *,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[WriterPosterior, Optional[MaterialPosterior]]:
    """Load a personal ``.owprofile.pt`` profile saved by ``save_profile``."""
    target = Path(path)
    map_loc = torch.device(device) if device is not None else torch.device("cpu")
    raw = torch.load(target, map_location=map_loc, weights_only=False)
    if not isinstance(raw, dict) or "writer" not in raw:
        raise ValueError(f"Invalid OpenWriting profile file: {target}")

    w_d = raw["writer"]
    writer = WriterPosterior(
        global_mean=w_d["global_mean"].to(device=map_loc, dtype=torch.float32),
        global_logvar=w_d["global_logvar"].to(device=map_loc, dtype=torch.float32),
        gesture_mean=w_d["gesture_mean"].to(device=map_loc, dtype=torch.float32),
        gesture_logvar=w_d["gesture_logvar"].to(device=map_loc, dtype=torch.float32),
        gesture_evidence=w_d["gesture_evidence"].to(device=map_loc, dtype=torch.float32),
        rhythm=w_d["rhythm"].to(device=map_loc, dtype=torch.float32),
        constraint_style=w_d["constraint_style"].to(device=map_loc, dtype=torch.float32),
        quality=w_d["quality"].to(device=map_loc, dtype=torch.float32),
        metadata=dict(w_d.get("metadata", {})),
    )

    material: Optional[MaterialPosterior] = None
    m_d = raw.get("material")
    if isinstance(m_d, dict):
        material = MaterialPosterior(
            pen_logits=m_d["pen_logits"].to(device=map_loc, dtype=torch.float32),
            ink_rgb_linear=m_d["ink_rgb_linear"].to(device=map_loc, dtype=torch.float32),
            params=m_d["params"].to(device=map_loc, dtype=torch.float32),
            logvar=m_d["logvar"].to(device=map_loc, dtype=torch.float32),
            metadata=dict(m_d.get("metadata", {})),
        )
    return writer, material


def _wrap_generator_renderer_objective(
    generator: Any,
    renderer: Any,
    train_ref: ReferenceBatch,
    val_ref: ReferenceBatch,
) -> Optional[Tuple[Callable[[WriterPosterior], torch.Tensor], Callable[[WriterPosterior], torch.Tensor]]]:
    """Adapt an arbitrary generator/renderer pair into differentiable ``(train_fn, val_fn)``."""
    if generator is None:
        return None

    # Convention 1: generator exposes explicit differentiable `adaptation_loss(writer, ref, renderer=...)`.
    if hasattr(generator, "adaptation_loss") and callable(generator.adaptation_loss):
        return (
            lambda q: generator.adaptation_loss(q, train_ref, renderer=renderer),
            lambda q: generator.adaptation_loss(q, val_ref, renderer=renderer),
        )

    # Convention 2: generator is a PyTorch module / callable `(writer, ref) -> pred_patches`
    # optionally followed by `renderer(pred)`.
    if callable(generator):
        def _eval_split(q: WriterPosterior, ref: ReferenceBatch) -> torch.Tensor:
            out = generator(q, ref)
            if renderer is not None and callable(renderer):
                out = renderer(out)
            if isinstance(out, torch.Tensor):
                if out.ndim == 0:
                    return out
                hw = _as_tensor(ref.handwriting, out.device, out.dtype)
                valid = _as_tensor(ref.valid, out.device, torch.bool)
                if out.shape == hw.shape:
                    mask = valid[:, :, None, None, None].to(out.dtype)
                    denom = mask.sum().clamp(min=1.0) * float(hw.shape[-2] * hw.shape[-1])
                    return (((out - hw) ** 2) * mask).sum() / denom
                if out.shape == _as_tensor(ref.rgb, out.device, out.dtype).shape:
                    rgb = _as_tensor(ref.rgb, out.device, out.dtype)
                    mask = valid[:, :, None, None, None].to(out.dtype)
                    denom = mask.sum().clamp(min=1.0) * float(3 * rgb.shape[-2] * rgb.shape[-1])
                    return (((out - rgb) ** 2) * mask).sum() / denom
                return (out ** 2).mean()
            raise TypeError(
                "generator(writer, ref) did not return a Tensor; provide loss_fn or adaptation_loss."
            )

        return (
            lambda q: _eval_split(q, train_ref),
            lambda q: _eval_split(q, val_ref),
        )

    return None


def adapt_writer(
    reference: ReferenceBatch,
    writer: WriterPosterior,
    *,
    budget_seconds: float = 15.0,
    generator: Any = None,
    renderer: Any = None,
    reference_encoder: Any = None,
    loss_fn: Optional[Callable[[WriterPosterior, ReferenceBatch], torch.Tensor]] = None,
    config: Optional[AdaptationConfig] = None,
    seed: Optional[int] = None,
    enable_lora: Optional[bool] = None,
    lora_rank: Optional[int] = None,
    verbose: Optional[bool] = None,
    return_details: bool = False,
) -> WriterPosterior | Tuple[WriterPosterior, AdaptationReport, Optional[LoRAAdapterGroup]]:
    """Constrained latent TTA refining ``WriterPosterior`` with 80/20 holdout & KL regularization.

    Generator weights remain strictly frozen throughout. When ``enable_lora=True`` and
    a ``nn.Module`` generator is supplied, an optional rank-2/4 LoRA forward hook is
    tried after latent optimization and retained ONLY if 20% holdout loss improves.
    """
    t0 = time.monotonic()
    cfg = config if config is not None else AdaptationConfig(budget_seconds=budget_seconds)
    if config is not None and budget_seconds != 15.0:
        cfg = AdaptationConfig(
            budget_seconds=budget_seconds,
            max_steps=cfg.max_steps,
            lr=cfg.lr,
            kl_weight=cfg.kl_weight,
            holdout_ratio=cfg.holdout_ratio,
            seed=cfg.seed,
            eval_every=cfg.eval_every,
            logvar_delta_bound=cfg.logvar_delta_bound,
            enable_lora=cfg.enable_lora,
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
            lora_lr=cfg.lora_lr,
            lora_max_steps=cfg.lora_max_steps,
            lora_max_modules=cfg.lora_max_modules,
            min_lora_improvement=cfg.min_lora_improvement,
            verbose=cfg.verbose,
            probe_text=cfg.probe_text,
            biometrics_weight=cfg.biometrics_weight,
            max_kl_budget=cfg.max_kl_budget,
            closed_loop_ode_steps=cfg.closed_loop_ode_steps,
            r0_tile_px=cfg.r0_tile_px,
            r0_samples_per_segment=cfg.r0_samples_per_segment,
            r0_stroke_width_mm=cfg.r0_stroke_width_mm,
            closed_loop_lr=cfg.closed_loop_lr,
            closed_loop_kl_weight=cfg.closed_loop_kl_weight,
        )
    if seed is not None:
        cfg.seed = int(seed)
    if enable_lora is not None:
        cfg.enable_lora = bool(enable_lora)
    if lora_rank is not None:
        cfg.lora_rank = int(lora_rank)
        if cfg.enable_lora and cfg.lora_rank not in (2, 4):
            raise ValueError(f"lora_rank must be 2 or 4 when enable_lora=True, got {cfg.lora_rank}")
    if verbose is not None:
        cfg.verbose = bool(verbose)

    orig_writer_t = (writer.to_torch() if not writer.is_torch else writer).detach().clone()
    orig_device = orig_writer_t.global_mean.device  # type: ignore[union-attr]

    # Align compute device to generator / reference_encoder if provided so closed-loop runs smoothly.
    work_device = orig_device
    if isinstance(generator, nn.Module):
        gen_params = list(generator.parameters())
        if gen_params:
            work_device = gen_params[0].device
    elif isinstance(reference_encoder, nn.Module):
        enc_params = list(reference_encoder.parameters())
        if enc_params:
            work_device = enc_params[0].device

    base_writer = orig_writer_t.to(work_device) if work_device != orig_device else orig_writer_t
    device = work_device
    dtype = base_writer.global_mean.dtype  # type: ignore[union-attr]
    ref_t = reference.to_torch(device=device) if not reference.is_torch else reference.to(device)

    train_ref, val_ref, n_train, n_val = split_reference_batch(
        ref_t, holdout_ratio=cfg.holdout_ratio, seed=cfg.seed
    )

    if val_ref is None or n_train == 0 or cfg.budget_seconds <= 0.0 or cfg.max_steps <= 0:
        report = AdaptationReport(
            steps_run=0,
            train_patches=n_train,
            val_patches=n_val,
            initial_val_loss=None,
            best_val_loss=None,
            final_kl=0.0,
            accepted=False,
            lora_enabled=cfg.enable_lora,
            lora_accepted=False,
            lora_val_loss=None,
            elapsed_seconds=time.monotonic() - t0,
            skipped_reason="insufficient_valid_patches_or_zero_budget",
            mode="skipped",
        )
        out = orig_writer_t.clone()
        out.metadata["adaptation"] = report.to_dict()
        return (out, report, None) if return_details else out

    # Freeze generator, renderer, and reference_encoder strictly; restore grad flags & train modes in finally.
    frozen_states: List[Tuple[nn.Parameter, bool]] = []
    mode_states: List[Tuple[nn.Module, bool]] = []
    for mod in (generator, renderer, reference_encoder):
        if isinstance(mod, nn.Module):
            mode_states.append((mod, mod.training))
            mod.eval()
            for p in mod.parameters():
                frozen_states.append((p, p.requires_grad))
                p.requires_grad_(False)

    lora_group: Optional[LoRAAdapterGroup] = None
    try:
        closed_loop_obj: Optional[_ClosedLoopProbeObjective] = None
        mode = "evidence"

        # Select differentiable objective.
        if loss_fn is not None:
            mode = "custom_loss"
            train_obj: Callable[[WriterPosterior], torch.Tensor] = lambda q: loss_fn(q, train_ref)
            val_obj: Callable[[WriterPosterior], torch.Tensor] = lambda q: loss_fn(q, val_ref)
        elif generator is not None and hasattr(generator, "adaptation_loss") and callable(generator.adaptation_loss):
            mode = "generator_loss"
            train_obj = lambda q: generator.adaptation_loss(q, train_ref, renderer=renderer)
            val_obj = lambda q: generator.adaptation_loss(q, val_ref, renderer=renderer)
        elif _is_trajectory_generator(generator) and reference_encoder is not None:
            # Phase 3 True Closed-Loop Analysis-by-Synthesis TTA:
            # generator -> differentiable R0 rasterization -> frozen enrollment encoder -> cosine + biometrics!
            mode = "closed_loop"
            closed_loop_obj = _ClosedLoopProbeObjective(
                generator=generator,
                reference_encoder=reference_encoder,
                train_ref=train_ref,
                val_ref=val_ref,
                config=cfg,
                device=device,
            )
            train_obj = lambda q: closed_loop_obj.evaluate(q, split="train")[0]
            val_obj = lambda q: closed_loop_obj.evaluate(q, split="val")[0]
        else:
            gen_objs = _wrap_generator_renderer_objective(generator, renderer, train_ref, val_ref)
            if gen_objs is not None:
                mode = "generator_callable"
                train_obj, val_obj = gen_objs
            elif reference_encoder is not None:
                mode = "evidence"
                train_obj, val_obj = _build_default_evidence_loss(reference_encoder, train_ref, val_ref)
            else:
                mode = "surrogate"
                train_obj, val_obj = _build_patch_surrogate_loss(train_ref, val_ref, device, dtype)

        # Anchor-parameterized latent posterior q_w initialized identically to p_w (KL == 0 at step 0).
        # Structurally lock measured biometric slots rhythm[:, 24:32] and constraint_style[:, 24:32]
        # so TTA NEVER overwrites exact calibrated user biometric measurements!
        p_gmean = base_writer.global_mean.detach()  # type: ignore[union-attr]
        p_glv = base_writer.global_logvar.detach()  # type: ignore[union-attr]
        p_gest_m = base_writer.gesture_mean.detach()  # type: ignore[union-attr]
        p_gest_lv = base_writer.gesture_logvar.detach()  # type: ignore[union-attr]
        p_rhythm = base_writer.rhythm.detach()  # type: ignore[union-attr]
        p_cstyle = base_writer.constraint_style.detach()  # type: ignore[union-attr]
        p_ev = base_writer.gesture_evidence.detach()  # type: ignore[union-attr]
        p_qual = base_writer.quality.detach()  # type: ignore[union-attr]

        bio_cut = min(BIOMETRIC_SLOT_OFFSET, int(p_rhythm.shape[-1]))
        delta_gmean = nn.Parameter(torch.zeros_like(p_gmean))
        delta_gest_m = nn.Parameter(torch.zeros_like(p_gest_m))
        delta_rhythm_learned = nn.Parameter(torch.zeros_like(p_rhythm[:, :bio_cut]))
        delta_cstyle_learned = nn.Parameter(torch.zeros_like(p_cstyle[:, :bio_cut]))

        if mode == "closed_loop":
            # In closed-loop TTA, optimize ONLY personal mean/style anchors while preserving
            # calibrated uncertainty (global_logvar, gesture_logvar) & biometric tail [:, 24:32].
            delta_glv: Optional[nn.Parameter] = None
            delta_gest_lv: Optional[nn.Parameter] = None
            latents: List[nn.Parameter] = [
                delta_gmean,
                delta_gest_m,
                delta_rhythm_learned,
                delta_cstyle_learned,
            ]
        else:
            delta_glv = nn.Parameter(torch.zeros_like(p_glv))
            delta_gest_lv = nn.Parameter(torch.zeros_like(p_gest_lv))
            latents = [
                delta_gmean,
                delta_glv,
                delta_gest_m,
                delta_gest_lv,
                delta_rhythm_learned,
                delta_cstyle_learned,
            ]

        def _make_q() -> WriterPosterior:
            lv_b = cfg.logvar_delta_bound
            glv_q = (
                p_glv
                if delta_glv is None
                else (p_glv + lv_b * torch.tanh(delta_glv)).clamp(-6.0, 6.0)
            )
            gest_lv_q = (
                p_gest_lv
                if delta_gest_lv is None
                else (p_gest_lv + lv_b * torch.tanh(delta_gest_lv)).clamp(-6.0, 6.0)
            )
            rhythm_q = torch.cat(
                [p_rhythm[:, :bio_cut] + delta_rhythm_learned, p_rhythm[:, bio_cut:]], dim=-1
            )
            cstyle_q = torch.cat(
                [p_cstyle[:, :bio_cut] + delta_cstyle_learned, p_cstyle[:, bio_cut:]], dim=-1
            )
            return WriterPosterior(
                global_mean=p_gmean + delta_gmean,
                global_logvar=glv_q,
                gesture_mean=p_gest_m + delta_gest_m,
                gesture_logvar=gest_lv_q,
                gesture_evidence=p_ev,
                rhythm=rhythm_q,
                constraint_style=cstyle_q,
                quality=p_qual,
                metadata=dict(base_writer.metadata),
            )

        initial_cos: Optional[float] = None
        best_cos: Optional[float] = None
        val_initial_cos: Optional[float] = None
        val_best_cos: Optional[float] = None

        with torch.no_grad():
            q0 = _make_q()
            if closed_loop_obj is not None:
                tr_l0, tr_c0, va_l0, va_c0 = closed_loop_obj.evaluate_both(q0)
                initial_train = float(tr_l0.detach().item())
                initial_val = float(va_l0.detach().item())
                initial_cos = float(tr_c0.detach().item())
                best_cos = initial_cos
                val_initial_cos = float(va_c0.detach().item())
                val_best_cos = val_initial_cos
            else:
                initial_train = float(train_obj(q0).detach().item())
                initial_val = float(val_obj(q0).detach().item())

        best_val = initial_val
        final_train = initial_train
        best_writer = base_writer.clone()
        best_kl = 0.0
        accepted = False

        eff_lr = (
            float(cfg.closed_loop_lr)
            if (mode == "closed_loop" and cfg.closed_loop_lr is not None)
            else (max(cfg.lr, 0.08) if mode == "closed_loop" else cfg.lr)
        )
        eff_kl_w = (
            float(cfg.closed_loop_kl_weight)
            if (mode == "closed_loop" and cfg.closed_loop_kl_weight is not None)
            else (min(cfg.kl_weight, 0.005) if mode == "closed_loop" else cfg.kl_weight)
        )

        optimizer = torch.optim.Adam(latents, lr=eff_lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.max_steps), eta_min=eff_lr * 0.15
        )
        # Reserve up to 25% of budget for optional LoRA gating if enabled.
        latent_budget = cfg.budget_seconds * (0.75 if cfg.enable_lora else 1.0)
        steps_run = 0

        for step in range(1, cfg.max_steps + 1):
            if (time.monotonic() - t0) >= latent_budget:
                break
            optimizer.zero_grad()
            q_w = _make_q()
            if closed_loop_obj is not None:
                data_loss, tr_cos_t = closed_loop_obj.evaluate(q_w, split="train")
            else:
                data_loss = train_obj(q_w)
                tr_cos_t = None
            kl_loss = writer_posterior_kl(q_w, base_writer).mean()
            total_loss = data_loss + eff_kl_w * kl_loss
            if not torch.isfinite(total_loss):
                break
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(latents, max_norm=2.0)
            optimizer.step()
            scheduler.step()
            final_train = float(data_loss.detach().item())
            steps_run = step

            if step % max(1, cfg.eval_every) == 0 or step == cfg.max_steps:
                with torch.no_grad():
                    q_eval = _make_q()
                    kl_val = float(writer_posterior_kl(q_eval, base_writer).mean().detach().item())
                    if closed_loop_obj is not None:
                        _, tr_c_eval, v_loss_t, v_cos_t = closed_loop_obj.evaluate_both(q_eval)
                        v_loss = float(v_loss_t.detach().item())
                        v_cos = float(v_cos_t.detach().item())
                        tr_c_val = float(tr_c_eval.detach().item())
                    else:
                        v_loss = float(val_obj(q_eval).detach().item())
                        v_cos = None
                        tr_c_val = None
                kl_ok = (mode != "closed_loop") or (kl_val <= float(cfg.max_kl_budget))
                if kl_ok and v_loss < best_val:
                    best_val = v_loss
                    best_writer = q_eval.detach().clone()
                    best_kl = kl_val
                    accepted = True
                    if v_cos is not None:
                        val_best_cos = v_cos
                    if tr_c_val is not None:
                        best_cos = tr_c_val

        # Final validation check if the last executed step was not an eval step.
        if steps_run > 0 and (steps_run % max(1, cfg.eval_every) != 0):
            with torch.no_grad():
                q_eval = _make_q()
                kl_val = float(writer_posterior_kl(q_eval, base_writer).mean().detach().item())
                if closed_loop_obj is not None:
                    _, tr_c_end, v_loss_t, v_cos_t = closed_loop_obj.evaluate_both(q_eval)
                    v_loss = float(v_loss_t.detach().item())
                    v_cos = float(v_cos_t.detach().item())
                else:
                    v_loss = float(val_obj(q_eval).detach().item())
                    v_cos = None
                    tr_c_end = None
            kl_ok = (mode != "closed_loop") or (kl_val <= float(cfg.max_kl_budget))
            if kl_ok and v_loss < best_val:
                best_val = v_loss
                best_writer = q_eval.detach().clone()
                best_kl = kl_val
                accepted = True
                if v_cos is not None:
                    val_best_cos = v_cos
                if tr_c_end is not None:
                    best_cos = float(tr_c_end.detach().item())

        # Optional rank-2/4 LoRA hook strictly gated behind 20% holdout validation improvement.
        lora_accepted = False
        lora_val_loss: Optional[float] = None
        if (
            cfg.enable_lora
            and isinstance(generator, nn.Module)
            and (time.monotonic() - t0) < cfg.budget_seconds
        ):
            torch.manual_seed(cfg.seed)
            candidate_lora = LoRAAdapterGroup(
                generator,
                rank=cfg.lora_rank,
                alpha=cfg.lora_alpha,
                max_modules=cfg.lora_max_modules,
            )
            if candidate_lora.active:
                lora_params = list(candidate_lora.parameters())
                lora_opt = torch.optim.Adam(lora_params, lr=cfg.lora_lr)
                q_fixed = best_writer.detach()
                best_lora_val = best_val
                best_lora_state: Optional[Dict[str, torch.Tensor]] = None

                for _ in range(cfg.lora_max_steps):
                    if (time.monotonic() - t0) >= cfg.budget_seconds:
                        break
                    lora_opt.zero_grad()
                    l_train = train_obj(q_fixed)
                    if not torch.isfinite(l_train) or not l_train.requires_grad:
                        break
                    l_train.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
                    lora_opt.step()

                    with torch.no_grad():
                        lv = float(val_obj(q_fixed).detach().item())
                    if lv < best_lora_val:
                        best_lora_val = lv
                        best_lora_state = {
                            k: v.detach().clone() for k, v in candidate_lora.state_dict().items()
                        }

                lora_val_loss = best_lora_val
                if (
                    best_lora_state is not None
                    and (best_val - best_lora_val) >= cfg.min_lora_improvement
                ):
                    candidate_lora.load_state_dict(best_lora_state)
                    lora_group = candidate_lora
                    lora_accepted = True
                    best_val = best_lora_val
                else:
                    candidate_lora.remove()
            else:
                candidate_lora.remove()

        report = AdaptationReport(
            steps_run=steps_run,
            train_patches=n_train,
            val_patches=n_val,
            initial_val_loss=initial_val,
            best_val_loss=best_val,
            final_kl=best_kl,
            accepted=accepted,
            lora_enabled=cfg.enable_lora,
            lora_accepted=lora_accepted,
            lora_val_loss=lora_val_loss,
            elapsed_seconds=time.monotonic() - t0,
            initial_train_loss=initial_train,
            final_train_loss=final_train,
            val_loss_delta=(initial_val - best_val),
            mode=mode,
            initial_cosine=initial_cos,
            best_cosine=best_cos,
            val_initial_cosine=val_initial_cos,
            val_best_cosine=val_best_cos,
        )
        if cfg.verbose:
            cos_msg = (
                f" cos_val={val_initial_cos:.4f}->{val_best_cos:.4f}"
                if (val_initial_cos is not None and val_best_cos is not None)
                else ""
            )
            print(
                f"[enrollment.adapt:{mode}] patches={n_train}/{n_val} steps={steps_run} "
                f"train={initial_train:.4f}->{final_train:.4f} "
                f"val={initial_val:.4f}->{best_val:.4f} (Δ={initial_val - best_val:+.4f}{cos_msg}, "
                f"KL={best_kl:.4f}, accepted={accepted}, dt={report.elapsed_seconds:.2f}s)",
                flush=True,
            )
        out_writer = best_writer.to(orig_device) if work_device != orig_device else best_writer
        out_writer.metadata["adaptation"] = report.to_dict()
        return (out_writer, report, lora_group) if return_details else out_writer
    finally:
        for param, orig_req in frozen_states:
            param.requires_grad_(orig_req)
        for mod, was_train in mode_states:
            mod.train(was_train)


def adapt_writer_closed_loop(
    reference: ReferenceBatch,
    writer: WriterPosterior,
    generator: Any,
    *,
    enrollment_pipeline: Any = None,
    reference_encoder: Any = None,
    budget_seconds: float = 15.0,
    config: Optional[AdaptationConfig] = None,
    seed: Optional[int] = None,
    verbose: Optional[bool] = None,
    return_details: bool = False,
) -> WriterPosterior | Tuple[WriterPosterior, AdaptationReport, Optional[LoRAAdapterGroup]]:
    """Phase 3 Closed-Loop Analysis-by-Synthesis TTA aligning generator strokes to user reference."""
    enc = reference_encoder
    if enc is None and enrollment_pipeline is not None:
        enc = getattr(enrollment_pipeline, "reference_encoder", None)
    if enc is None:
        raise ValueError("adapt_writer_closed_loop requires enrollment_pipeline or reference_encoder.")

    ref_batch = reference
    if not isinstance(reference, ReferenceBatch):
        if enrollment_pipeline is not None and hasattr(enrollment_pipeline, "preprocess"):
            ref_batch = enrollment_pipeline.preprocess(reference)
        else:
            raise TypeError(
                "Pass a ReferenceBatch or provide enrollment_pipeline to preprocess raw images."
            )

    return adapt_writer(
        ref_batch,
        writer,
        budget_seconds=budget_seconds,
        generator=generator,
        reference_encoder=enc,
        config=config,
        seed=seed,
        verbose=verbose,
        return_details=return_details,
    )


adapt_writer_posterior = adapt_writer


__all__ = [
    "AdaptationConfig",
    "AdaptationReport",
    "LoRALinearHook",
    "LoRAAdapterGroup",
    "build_probe_document_graph",
    "split_reference_batch",
    "adapt_writer",
    "adapt_writer_closed_loop",
    "adapt_writer_posterior",
    "save_profile",
    "load_profile",
]
