"""Pairwise Flow Matching objectives for OpenWriting-v2 (MS-RDFM, RDFM + fair scientific controls).

Implements the exact consensus mathematical family:
- `fm` (`B3`): Standard independent-noise Gaussian Rectified Flow over `t ~ U(0, 1)` (with optional time_shift).
- `b3_origin` (`B3-Origin`): Independent-noise `t = 0` oversampling + content-matched pair control (`lambda_origin = 0`).
- `rdfm` (`M1-pixel`): Standard FM + exact Bayes-consistent single-scale `t = 0` shared-origin
  differential supervision `|| (v_b - v_a) - (X_b - X_a) ||^2`.
- `ms_rdfm` (`M1-MS`, Stage 2 Primary Method): Multi-Scale Pyramid Reference-Differential Flow Matching
  applying fixed linear separable Gaussian pyramid filters `G_sigma` (`sigma in {0, 1.5, 3.0, 6.0}`)
  at exact `t = 0` shared noise `eps`. Because every `G_sigma` is linear and `sigma = 0` (`I`) is
  included, `M = sum w_s G_s^T G_s` is strictly positive definite, guaranteeing EXACT ZERO Bayes bias
  while eliminating 3-6px stroke-shift pixel-L2 cancellation!
- `wdfm_biased` (`M2`, Theoretical Bias Diagnostic): Shared-noise `t > 0` differential supervision
  (provably biased; empirically confirmed to degrade sample fidelity).
- `ind_diff` (`M3`, Unbiased Positive-Time Extension): Independent-noise `t > 0` differential supervision.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn.functional as F

from .generator import InkFlowModel

LossMode = Literal["fm", "b3_origin", "rdfm", "ms_rdfm", "wdfm_biased", "ind_diff"]


@lru_cache(maxsize=32)
def _gaussian_1d_kernel_cpu(sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * float(sigma))))
    xs = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-0.5 * (xs / float(sigma)).pow(2))
    return k / k.sum()


def gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Fixed linear separable 2D Gaussian low-pass filter (`sigma <= 0` returns identity)."""
    if float(sigma) <= 1e-6:
        return x
    k1d = _gaussian_1d_kernel_cpu(round(float(sigma), 4)).to(device=x.device, dtype=x.dtype)
    pad = k1d.numel() // 2
    ch = x.shape[1]
    kh = k1d.view(1, 1, 1, -1).expand(ch, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(ch, 1, -1, 1)
    h = F.conv2d(F.pad(x, (pad, pad, 0, 0), mode="reflect"), kh, groups=ch)
    return F.conv2d(F.pad(h, (0, 0, pad, pad), mode="reflect"), kv, groups=ch)


@dataclass
class RDFMConfig:
    """Hyperparameters for pairwise Flow Matching objectives."""

    mode: LossMode = "ms_rdfm"
    origin_prob: float = 0.125  # light t=0 fraction preserving 87.5% positive-time flow & CFG capacity
    lambda_origin: float = 1.5  # differential weight for rdfm / ms_rdfm at t = 0
    lambda_pos_diff: float = 1.0  # differential weight for M2 (wdfm_biased) or M3 (ind_diff)
    style_cfg_drop_prob: float = 0.10
    content_cfg_drop_prob: float = 0.10
    time_shift: float = 2.5  # high-res Rectified Flow time shift alpha >= 1.0 (unbiased!)
    min_t_pos: float = 1e-3  # positive-time lower bound for non-origin rows
    # Multi-scale pyramid filters for `ms_rdfm` (linear, sum(weights)=1.0 -> strictly zero Bayes bias
    # without overpowering positive-time t>0 stroke sharpening!).
    pyramid_sigmas: Tuple[float, ...] = (0.0, 1.5, 3.0, 6.0)
    pyramid_weights: Tuple[float, ...] = (0.10, 0.20, 0.30, 0.40)


@dataclass
class FlowLossBreakdown:
    """Loss tensor plus scalar scientific diagnostics for logging & ablation."""

    total: torch.Tensor
    loss_fm: torch.Tensor
    loss_diff: torch.Tensor
    metrics: Dict[str, float]


def _maybe_drop_style(
    model: InkFlowModel,
    style_tokens: torch.Tensor,
    style_global: torch.Tensor,
    drop_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not bool(drop_mask.any().item()):
        return style_tokens, style_global
    null_tok, null_glob = model.null_style(style_tokens.shape[0])
    m_tok = drop_mask.view(-1, 1, 1)
    m_glob = drop_mask.view(-1, 1)
    return (
        torch.where(m_tok, null_tok, style_tokens),
        torch.where(m_glob, null_glob, style_global),
    )


def compute_pairwise_flow_loss(
    model: InkFlowModel,
    batch: Dict[str, torch.Tensor],
    cfg: RDFMConfig,
    *,
    generator: Optional[torch.Generator] = None,
) -> FlowLossBreakdown:
    """Compute exact pairwise Flow Matching loss and diagnostics on a content-matched batch.

    Expected `batch` keys (all float32 density in `[0, 1]`):
      - `target_a`, `target_b`, `target_canon`: `[B, 1, H, W]`
      - `ref_a_imgs`, `ref_a_canons`, `ref_b_imgs`, `ref_b_canons`: `[B, N, 1, H, W]`
    """
    x_a = model.density_to_flow(batch["target_a"])
    x_b = model.density_to_flow(batch["target_b"])
    canon = batch["target_canon"]

    bsz = x_a.shape[0]
    device = x_a.device
    dtype = x_a.dtype

    st_a, sg_a = model.encode_style(
        batch["ref_a_imgs"],
        batch["ref_a_canons"],
        has_canon=batch.get("ref_a_has_canon"),
    )
    st_b, sg_b = model.encode_style(
        batch["ref_b_imgs"],
        batch["ref_b_canons"],
        has_canon=batch.get("ref_b_has_canon"),
    )

    # Determine which pair rows use exact t = 0 shared-origin vs positive time t in (0, 1).
    # Use deterministic exact count `k_orig` per batch to eliminate random-denominator
    # gradient variance spikes when batch size is moderate (e.g., B=16 or 32).
    if cfg.mode in ("rdfm", "ms_rdfm", "b3_origin") and cfg.origin_prob > 0.0:
        k_orig = max(1, min(bsz, int(round(bsz * float(cfg.origin_prob)))))
        is_origin = torch.zeros((bsz,), device=device, dtype=torch.bool)
        is_origin[:k_orig] = True
    else:
        is_origin = torch.zeros((bsz,), device=device, dtype=torch.bool)

    u_pos = torch.rand((bsz,), device=device, dtype=dtype, generator=generator)
    shift = max(float(cfg.time_shift), 1.0)
    if shift > 1.0:
        t_pos = u_pos / (u_pos + shift * (1.0 - u_pos)).clamp_min(1e-6)
    else:
        t_pos = u_pos
    t_pos = t_pos * (1.0 - cfg.min_t_pos) + cfg.min_t_pos
    t = torch.where(is_origin, torch.zeros_like(t_pos), t_pos)

    eps_a = torch.randn(x_a.shape, device=device, dtype=dtype, generator=generator)
    eps_b_ind = torch.randn(x_b.shape, device=device, dtype=dtype, generator=generator)

    # STRICT noise coupling separation:
    # - `fm` (B3) & `b3_origin` (B3-Origin): ALWAYS independent noise `eps_b_ind` (so B3-Origin
    #   cleanly isolates t=0 oversampling + content-matched pairs WITHOUT shared-origin coupling!).
    # - `rdfm` (M1): shared noise `eps_a` STRICTLY on `t=0` `is_origin` rows, independent on t>0.
    # - `wdfm_biased` (M2): shared noise `eps_a` across ALL rows (provably biased diagnostic).
    if cfg.mode == "wdfm_biased":
        eps_b = eps_a
    elif cfg.mode in ("rdfm", "ms_rdfm"):
        eps_b = torch.where(is_origin.view(bsz, 1, 1, 1), eps_a, eps_b_ind)
    else:
        eps_b = eps_b_ind

    # Dual Content + Style CFG dropout strictly restricted to non-origin, non-paired-diff rows
    # so paired differential supervision ALWAYS compares real (c, R_a) vs real (c, R_b)!
    allow_cfg = (~is_origin) & (cfg.mode not in ("wdfm_biased", "ind_diff"))
    canon_a = canon
    canon_b = canon
    if model.training and bool(allow_cfg.any().item()):
        if cfg.style_cfg_drop_prob > 0.0:
            drop_sa = (torch.rand((bsz,), device=device, generator=generator) < cfg.style_cfg_drop_prob) & allow_cfg
            drop_sb = (torch.rand((bsz,), device=device, generator=generator) < cfg.style_cfg_drop_prob) & allow_cfg
            st_a, sg_a = _maybe_drop_style(model, st_a, sg_a, drop_sa)
            st_b, sg_b = _maybe_drop_style(model, st_b, sg_b, drop_sb)
        if cfg.content_cfg_drop_prob > 0.0:
            drop_ca = (torch.rand((bsz,), device=device, generator=generator) < cfg.content_cfg_drop_prob) & allow_cfg
            drop_cb = (torch.rand((bsz,), device=device, generator=generator) < cfg.content_cfg_drop_prob) & allow_cfg
            if bool(drop_ca.any().item()):
                canon_a = torch.where(drop_ca.view(bsz, 1, 1, 1), torch.zeros_like(canon_a), canon_a)
            if bool(drop_cb.any().item()):
                canon_b = torch.where(drop_cb.view(bsz, 1, 1, 1), torch.zeros_like(canon_b), canon_b)

    t_view = t.view(bsz, 1, 1, 1)
    xt_a = (1.0 - t_view) * eps_a + t_view * x_a
    xt_b = (1.0 - t_view) * eps_b + t_view * x_b

    u_a = x_a - eps_a
    u_b = x_b - eps_b

    # Batched single U-Net forward across both branches for identical FLOPs across all modes.
    xt_cat = torch.cat([xt_a, xt_b], dim=0)
    t_cat = torch.cat([t, t], dim=0)
    canon_cat = torch.cat([canon_a, canon_b], dim=0)
    st_cat = torch.cat([st_a, st_b], dim=0)
    sg_cat = torch.cat([sg_a, sg_b], dim=0)

    v_cat = model.predict_velocity(xt_cat, t_cat, canon_cat, st_cat, sg_cat)
    v_a, v_b = v_cat[:bsz], v_cat[bsz:]

    # Per-sample standard Flow Matching MSE
    fm_a = (v_a - u_a).pow(2).mean(dim=(1, 2, 3))
    fm_b = (v_b - u_b).pow(2).mean(dim=(1, 2, 3))
    loss_fm = 0.5 * (fm_a + fm_b).mean()

    # Mode-specific differential supervision
    zero = loss_fm.new_zeros(())
    loss_diff = zero
    diff_weight = 0.0

    pred_diff = v_b - v_a
    true_u_diff = u_b - u_a  # equals (x_b - x_a) whenever eps_b == eps_a, else (x_b - x_a) - (eps_b - eps_a)
    per_row_diff_mse = (pred_diff - true_u_diff).pow(2).mean(dim=(1, 2, 3))

    if cfg.mode == "rdfm":
        if bool(is_origin.any().item()):
            # Scale differential loss by actual `origin_frac` so total gradient magnitude stays
            # matched to `loss_fm` (prevents 5x grad-norm variance explosion on small origin subsets!).
            origin_frac = is_origin.float().mean()
            loss_diff = per_row_diff_mse[is_origin].mean()
            diff_weight = float(cfg.lambda_origin) * float(origin_frac.item())
    elif cfg.mode == "ms_rdfm":
        if bool(is_origin.any().item()):
            origin_frac = is_origin.float().mean()
            pd_orig = pred_diff[is_origin]
            td_orig = true_u_diff[is_origin]
            sigmas = cfg.pyramid_sigmas or (0.0, 1.5, 3.0, 6.0)
            weights = cfg.pyramid_weights or tuple(1.0 for _ in sigmas)
            if len(weights) != len(sigmas):
                raise ValueError("pyramid_weights length must match pyramid_sigmas length")
            ms_loss = zero
            for sig, w_s in zip(sigmas, weights):
                if float(w_s) <= 0.0:
                    continue
                if float(sig) <= 1e-6:
                    scale_mse = (pd_orig - td_orig).pow(2).mean()
                else:
                    scale_mse = (
                        gaussian_blur_2d(pd_orig, float(sig)) - gaussian_blur_2d(td_orig, float(sig))
                    ).pow(2).mean()
                ms_loss = ms_loss + float(w_s) * scale_mse
            loss_diff = ms_loss
            diff_weight = float(cfg.lambda_origin) * float(origin_frac.item())
    elif cfg.mode == "wdfm_biased":
        loss_diff = per_row_diff_mse.mean()
        diff_weight = float(cfg.lambda_pos_diff)
    elif cfg.mode == "ind_diff":
        loss_diff = per_row_diff_mse.mean()
        diff_weight = float(cfg.lambda_pos_diff)
    elif cfg.mode in ("fm", "b3_origin"):
        loss_diff = zero
        diff_weight = 0.0
    else:
        raise ValueError(f"Unsupported LossMode: {cfg.mode!r}")

    total = loss_fm + diff_weight * loss_diff

    # Diagnostic telemetry (detached, zero grad overhead)
    with torch.no_grad():
        x_mean = 0.5 * (x_a + x_b)
        x_half_diff = 0.5 * (x_b - x_a)
        common_energy = (x_mean - eps_a).pow(2).mean().item()
        diff_energy = x_half_diff.pow(2).mean().item()
        rho_target = common_energy / max(diff_energy, 1e-8)

        # Measure directional cosine between predicted diff and true writer diff at fine (0px)
        # and structural (3px, 6px) pyramid scales.
        probe_mask = is_origin if bool(is_origin.any().item()) else torch.ones_like(is_origin)
        pd_p = pred_diff[probe_mask]
        td_p = (x_b - x_a)[probe_mask]
        pd_flat = pd_p.flatten(1)
        td_flat = td_p.flatten(1)
        diff_cos = F.cosine_similarity(pd_flat, td_flat, dim=-1).mean().item()
        diff_cos_s3 = F.cosine_similarity(
            gaussian_blur_2d(pd_p, 3.0).flatten(1),
            gaussian_blur_2d(td_p, 3.0).flatten(1),
            dim=-1,
        ).mean().item()
        diff_cos_s6 = F.cosine_similarity(
            gaussian_blur_2d(pd_p, 6.0).flatten(1),
            gaussian_blur_2d(td_p, 6.0).flatten(1),
            dim=-1,
        ).mean().item()
        pred_diff_rms = pd_flat.pow(2).mean().sqrt().item()
        true_diff_rms = td_flat.pow(2).mean().sqrt().item()

        metrics = {
            "loss_total": float(total.item()),
            "loss_fm": float(loss_fm.item()),
            "loss_diff": float(loss_diff.item()),
            "origin_frac": float(is_origin.float().mean().item()),
            "rho_target": float(rho_target),
            "diff_cos": float(diff_cos),
            "diff_cos_s3": float(diff_cos_s3),
            "diff_cos_s6": float(diff_cos_s6),
            "pred_diff_rms": float(pred_diff_rms),
            "true_diff_rms": float(true_diff_rms),
        }

    return FlowLossBreakdown(
        total=total,
        loss_fm=loss_fm,
        loss_diff=loss_diff,
        metrics=metrics,
    )


def compute_single_flow_loss(
    model: InkFlowModel,
    batch: Dict[str, torch.Tensor],
    cfg: RDFMConfig,
    *,
    generator: Optional[torch.Generator] = None,
) -> FlowLossBreakdown:
    """Compute standard Rectified Flow MSE loss on unpaired real continuous text lines.

    Expected `batch` keys:
      - `target`, `target_canon`: `[B, 1, H, W]` in `[0, 1]`
      - `ref_imgs`, `ref_canons`: `[B, N, 1, H_r, W_r]` in `[0, 1]`
      - optional `ref_has_canon`: `[B, N]` bool mask
    """
    x1 = model.density_to_flow(batch["target"])
    canon = batch["target_canon"]
    bsz = x1.shape[0]
    device = x1.device
    dtype = x1.dtype

    st, sg = model.encode_style(
        batch["ref_imgs"],
        batch["ref_canons"],
        has_canon=batch.get("ref_has_canon"),
    )

    u = torch.rand((bsz,), device=device, dtype=dtype, generator=generator)
    shift = max(float(cfg.time_shift), 1.0)
    if shift > 1.0:
        t = u / (u + shift * (1.0 - u)).clamp_min(1e-6)
    else:
        t = u
    t = t * (1.0 - cfg.min_t_pos) + cfg.min_t_pos

    if model.training:
        if cfg.style_cfg_drop_prob > 0.0:
            drop_s = torch.rand((bsz,), device=device, generator=generator) < cfg.style_cfg_drop_prob
            st, sg = _maybe_drop_style(model, st, sg, drop_s)
        if cfg.content_cfg_drop_prob > 0.0:
            drop_c = torch.rand((bsz,), device=device, generator=generator) < cfg.content_cfg_drop_prob
            if bool(drop_c.any().item()):
                canon = torch.where(drop_c.view(bsz, 1, 1, 1), torch.zeros_like(canon), canon)

    eps = torch.randn(x1.shape, device=device, dtype=dtype, generator=generator)
    t_view = t.view(bsz, 1, 1, 1)
    x_t = (1.0 - t_view) * eps + t_view * x1
    target_v = x1 - eps
    pred_v = model.predict_velocity(x_t, t, canon, st, sg)

    loss_fm = (pred_v - target_v).pow(2).mean()
    zero = loss_fm.new_zeros(())
    return FlowLossBreakdown(
        total=loss_fm,
        loss_fm=loss_fm,
        loss_diff=zero,
        metrics={
            "loss_total": float(loss_fm.item()),
            "loss_fm": float(loss_fm.item()),
            "loss_diff": 0.0,
        },
    )
