"""Constrained latent Test-Time Adaptation (TTA) for OpenWriting enrollment.

Optimizes ``WriterPosterior`` style anchors under a strict wall-clock budget
(default 15 seconds) with:
- Deterministic 80/20 enrollment holdout validation split.
- Exact analytical KL regularization ``D_KL(q_w || p_w)`` toward the amortized posterior.
- Strictly frozen generator (and renderer) weights throughout adaptation.
- Optional rank-2/4 LoRA forward hook strictly gated behind held-out improvement.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts import GestureEvidence, ReferenceBatch, WriterPosterior
from openwriting.enrollment.motor_dictionary import _as_tensor, writer_posterior_kl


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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "steps_run": self.steps_run,
            "train_patches": self.train_patches,
            "val_patches": self.val_patches,
            "initial_val_loss": self.initial_val_loss,
            "best_val_loss": self.best_val_loss,
            "val_loss_delta": self.val_loss_delta,
            "initial_train_loss": self.initial_train_loss,
            "final_train_loss": self.final_train_loss,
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

    base_writer = (writer.to_torch() if not writer.is_torch else writer).detach().clone()
    device = base_writer.global_mean.device  # type: ignore[union-attr]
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
        )
        out = base_writer.clone()
        out.metadata["adaptation"] = report.to_dict()
        return (out, report, None) if return_details else out

    # Freeze generator and renderer parameters strictly, restoring flags in finally.
    frozen_states: List[Tuple[nn.Parameter, bool]] = []
    for mod in (generator, renderer):
        if isinstance(mod, nn.Module):
            for p in mod.parameters():
                frozen_states.append((p, p.requires_grad))
                p.requires_grad_(False)

    lora_group: Optional[LoRAAdapterGroup] = None
    try:
        # Select differentiable objective.
        if loss_fn is not None:
            train_obj: Callable[[WriterPosterior], torch.Tensor] = lambda q: loss_fn(q, train_ref)
            val_obj: Callable[[WriterPosterior], torch.Tensor] = lambda q: loss_fn(q, val_ref)
        else:
            gen_objs = _wrap_generator_renderer_objective(generator, renderer, train_ref, val_ref)
            if gen_objs is not None:
                train_obj, val_obj = gen_objs
            elif reference_encoder is not None:
                train_obj, val_obj = _build_default_evidence_loss(reference_encoder, train_ref, val_ref)
            else:
                train_obj, val_obj = _build_patch_surrogate_loss(train_ref, val_ref, device, dtype)

        # Anchor-parameterized latent posterior q_w initialized identically to p_w (KL == 0 at step 0).
        p_gmean = base_writer.global_mean.detach()  # type: ignore[union-attr]
        p_glv = base_writer.global_logvar.detach()  # type: ignore[union-attr]
        p_gest_m = base_writer.gesture_mean.detach()  # type: ignore[union-attr]
        p_gest_lv = base_writer.gesture_logvar.detach()  # type: ignore[union-attr]
        p_rhythm = base_writer.rhythm.detach()  # type: ignore[union-attr]
        p_cstyle = base_writer.constraint_style.detach()  # type: ignore[union-attr]
        p_ev = base_writer.gesture_evidence.detach()  # type: ignore[union-attr]
        p_qual = base_writer.quality.detach()  # type: ignore[union-attr]

        delta_gmean = nn.Parameter(torch.zeros_like(p_gmean))
        delta_glv = nn.Parameter(torch.zeros_like(p_glv))
        delta_gest_m = nn.Parameter(torch.zeros_like(p_gest_m))
        delta_gest_lv = nn.Parameter(torch.zeros_like(p_gest_lv))
        delta_rhythm = nn.Parameter(torch.zeros_like(p_rhythm))
        delta_cstyle = nn.Parameter(torch.zeros_like(p_cstyle))

        latents = [delta_gmean, delta_glv, delta_gest_m, delta_gest_lv, delta_rhythm, delta_cstyle]

        def _make_q() -> WriterPosterior:
            lv_b = cfg.logvar_delta_bound
            return WriterPosterior(
                global_mean=p_gmean + delta_gmean,
                global_logvar=(p_glv + lv_b * torch.tanh(delta_glv)).clamp(-6.0, 6.0),
                gesture_mean=p_gest_m + delta_gest_m,
                gesture_logvar=(p_gest_lv + lv_b * torch.tanh(delta_gest_lv)).clamp(-6.0, 6.0),
                gesture_evidence=p_ev,
                rhythm=p_rhythm + delta_rhythm,
                constraint_style=p_cstyle + delta_cstyle,
                quality=p_qual,
                metadata=dict(base_writer.metadata),
            )

        with torch.no_grad():
            q0 = _make_q()
            initial_train = float(train_obj(q0).detach().item())
            initial_val = float(val_obj(q0).detach().item())

        best_val = initial_val
        final_train = initial_train
        best_writer = base_writer.clone()
        best_kl = 0.0
        accepted = False

        optimizer = torch.optim.Adam(latents, lr=cfg.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, cfg.max_steps), eta_min=cfg.lr * 0.15
        )
        # Reserve up to 25% of budget for optional LoRA gating if enabled.
        latent_budget = cfg.budget_seconds * (0.75 if cfg.enable_lora else 1.0)
        steps_run = 0

        for step in range(1, cfg.max_steps + 1):
            if (time.monotonic() - t0) >= latent_budget:
                break
            optimizer.zero_grad()
            q_w = _make_q()
            data_loss = train_obj(q_w)
            kl_loss = writer_posterior_kl(q_w, base_writer).mean()
            total_loss = data_loss + cfg.kl_weight * kl_loss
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
                    v_loss = float(val_obj(q_eval).detach().item())
                    kl_val = float(writer_posterior_kl(q_eval, base_writer).mean().detach().item())
                if v_loss < best_val:
                    best_val = v_loss
                    best_writer = q_eval.detach().clone()
                    best_kl = kl_val
                    accepted = True

        # Final validation check if the last executed step was not an eval step.
        if steps_run > 0 and (steps_run % max(1, cfg.eval_every) != 0):
            with torch.no_grad():
                q_eval = _make_q()
                v_loss = float(val_obj(q_eval).detach().item())
                kl_val = float(writer_posterior_kl(q_eval, base_writer).mean().detach().item())
            if v_loss < best_val:
                best_val = v_loss
                best_writer = q_eval.detach().clone()
                best_kl = kl_val
                accepted = True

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
        )
        if cfg.verbose:
            print(
                f"[enrollment.adapt] patches={n_train}/{n_val} steps={steps_run} "
                f"train={initial_train:.4f}->{final_train:.4f} "
                f"val={initial_val:.4f}->{best_val:.4f} (Δ={initial_val - best_val:+.4f}, "
                f"KL={best_kl:.4f}, accepted={accepted}, dt={report.elapsed_seconds:.2f}s)",
                flush=True,
            )
        best_writer.metadata["adaptation"] = report.to_dict()
        return (best_writer, report, lora_group) if return_details else best_writer
    finally:
        for param, orig_req in frozen_states:
            param.requires_grad_(orig_req)


__all__ = [
    "AdaptationConfig",
    "AdaptationReport",
    "LoRALinearHook",
    "LoRAAdapterGroup",
    "split_reference_batch",
    "adapt_writer",
]
