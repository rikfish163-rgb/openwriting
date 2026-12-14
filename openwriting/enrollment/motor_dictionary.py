"""Probabilistic Personal Motor Dictionary (Breakthrough I).

Implements exact precision-weighted hierarchical Bayesian Gaussian posterior
updates over 96 canonical gesture families (32-D each) with intra-patch
correlation downweighting.

Non-negotiable invariants:
1. Zero gesture evidence returns the exact learned population prior.
2. Padded observations (``valid == False``) contribute strictly zero evidence.
3. Correlated observations originating from the same patch are downweighted
   according to the equicorrelated design effect ``DEFF >= 1`` so a single patch
   cannot artificially inflate posterior confidence.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from openwriting.contracts import GestureEvidence, WriterPosterior

NUM_GESTURE_FAMILIES = 96
GESTURE_DIM = 32
GLOBAL_DIM = 256
RHYTHM_DIM = 32
CONSTRAINT_STYLE_DIM = 32


def _as_tensor(
    value: object,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype if dtype is not None else value.dtype)
    t = torch.as_tensor(value, device=device)
    if dtype is not None:
        t = t.to(dtype=dtype)
    return t


def _fp32_work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Keep FP64 when requested, otherwise promote low-precision dtypes (BF16/FP16) to FP32."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def gaussian_kl_divergence(
    q_mean: torch.Tensor,
    q_logvar: torch.Tensor,
    p_mean: torch.Tensor,
    p_logvar: torch.Tensor,
    reduce_dims: Tuple[int, ...] = (-1,),
) -> torch.Tensor:
    """Exact diagonal Gaussian KL divergence ``D_KL(N(q) || N(p))`` computed in FP32+."""
    work_dtype = _fp32_work_dtype(q_mean.dtype)
    with torch.amp.autocast(device_type=q_mean.device.type, enabled=False):
        qm = q_mean.to(dtype=work_dtype)
        qlv = q_logvar.to(dtype=work_dtype).clamp(-8.0, 8.0)
        pm = p_mean.to(dtype=work_dtype)
        plv = p_logvar.to(dtype=work_dtype).clamp(-8.0, 8.0)
        var_ratio = torch.exp(qlv - plv)
        diff_sq = (qm - pm).pow(2) * torch.exp(-plv)
        # Mathematically >= 0 (e^x - 1 - x >= 0); clamp guards against tiny float rounding.
        kl = (0.5 * (var_ratio + diff_sq - 1.0 + (plv - qlv))).clamp(min=0.0)
        return kl.sum(dim=reduce_dims)


def writer_posterior_kl(
    q: WriterPosterior,
    p: WriterPosterior,
    *,
    include_aux_l2: bool = True,
    aux_weight: float = 0.25,
) -> torch.Tensor:
    """Analytical KL divergence ``D_KL(q_w || p_w)`` between two ``WriterPosterior``s.

    Returns a per-batch FP32+ tensor of shape ``[B]``.
    """
    device = q.global_mean.device if isinstance(q.global_mean, torch.Tensor) else torch.device("cpu")
    raw_dtype = q.global_mean.dtype if isinstance(q.global_mean, torch.Tensor) else torch.float32
    dtype = _fp32_work_dtype(raw_dtype)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        qg_m = _as_tensor(q.global_mean, device, dtype)
        qg_lv = _as_tensor(q.global_logvar, device, dtype)
        pg_m = _as_tensor(p.global_mean, device, dtype)
        pg_lv = _as_tensor(p.global_logvar, device, dtype)

        qgest_m = _as_tensor(q.gesture_mean, device, dtype)
        qgest_lv = _as_tensor(q.gesture_logvar, device, dtype)
        pgest_m = _as_tensor(p.gesture_mean, device, dtype)
        pgest_lv = _as_tensor(p.gesture_logvar, device, dtype)

        kl_global = gaussian_kl_divergence(qg_m, qg_lv, pg_m, pg_lv, reduce_dims=(-1,))
        kl_gesture = gaussian_kl_divergence(qgest_m, qgest_lv, pgest_m, pgest_lv, reduce_dims=(-2, -1))
        total = kl_global + kl_gesture

        if include_aux_l2:
            qr = _as_tensor(q.rhythm, device, dtype)
            pr = _as_tensor(p.rhythm, device, dtype)
            qc = _as_tensor(q.constraint_style, device, dtype)
            pc = _as_tensor(p.constraint_style, device, dtype)
            total = total + aux_weight * (
                (qr - pr).pow(2).sum(dim=-1) + (qc - pc).pow(2).sum(dim=-1)
            )
        return total


class MotorDictionary(nn.Module):
    """Hierarchical Bayesian 96x32 Probabilistic Personal Motor Dictionary."""

    def __init__(
        self,
        num_families: int = NUM_GESTURE_FAMILIES,
        gesture_dim: int = GESTURE_DIM,
        global_dim: int = GLOBAL_DIM,
        rhythm_dim: int = RHYTHM_DIM,
        constraint_style_dim: int = CONSTRAINT_STYLE_DIM,
        initial_intra_patch_corr: float = 0.5,
        logvar_bounds: Tuple[float, float] = (-6.0, 6.0),
    ) -> None:
        super().__init__()
        self.num_families = num_families
        self.gesture_dim = gesture_dim
        self.global_dim = global_dim
        self.rhythm_dim = rhythm_dim
        self.constraint_style_dim = constraint_style_dim
        self.logvar_min, self.logvar_max = logvar_bounds

        # Learned population priors.
        self.prior_gesture_mean = nn.Parameter(torch.zeros(num_families, gesture_dim))
        self.prior_gesture_logvar = nn.Parameter(torch.zeros(num_families, gesture_dim))
        self.prior_global_mean = nn.Parameter(torch.zeros(global_dim))
        self.prior_global_logvar = nn.Parameter(torch.zeros(global_dim))
        self.prior_rhythm = nn.Parameter(torch.zeros(rhythm_dim))
        self.prior_constraint_style = nn.Parameter(torch.zeros(constraint_style_dim))

        # Learnable intra-patch equicorrelation rho in (0, 0.95).
        rho_clamped = min(max(initial_intra_patch_corr / 0.95, 1e-4), 1.0 - 1e-4)
        init_logit = float(torch.logit(torch.tensor(rho_clamped)).item())
        self.intra_patch_corr_logit = nn.Parameter(torch.tensor(init_logit))

    @property
    def intra_patch_correlation(self) -> torch.Tensor:
        """Equicorrelation coefficient ``rho`` in ``(0, 0.95)``."""
        return 0.95 * torch.sigmoid(self.intra_patch_corr_logit)

    def prior_posterior(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> WriterPosterior:
        """Return the exact learned population prior ``WriterPosterior`` (zero evidence)."""
        dev = device if device is not None else self.prior_gesture_mean.device
        dt = dtype if dtype is not None else self.prior_gesture_mean.dtype

        g_mean = self.prior_global_mean.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, -1).clone()
        g_lv = (
            self.prior_global_logvar.clamp(self.logvar_min, self.logvar_max)
            .to(device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone()
        )
        gest_mean = (
            self.prior_gesture_mean.to(device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .clone()
        )
        gest_lv = (
            self.prior_gesture_logvar.clamp(self.logvar_min, self.logvar_max)
            .to(device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(batch_size, -1, -1)
            .clone()
        )
        evidence = torch.zeros(batch_size, self.num_families, device=dev, dtype=dt)
        rhythm = self.prior_rhythm.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, -1).clone()
        cstyle = (
            self.prior_constraint_style.to(device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone()
        )
        quality = torch.zeros(batch_size, 1, device=dev, dtype=dt)
        return WriterPosterior(
            global_mean=g_mean,
            global_logvar=g_lv,
            gesture_mean=gest_mean,
            gesture_logvar=gest_lv,
            gesture_evidence=evidence,
            rhythm=rhythm,
            constraint_style=cstyle,
            quality=quality,
        )

    def update_gestures(
        self,
        evidence: GestureEvidence,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact conjugate precision-weighted Gaussian update over 96 gesture families (FP32+).

        Returns ``(gesture_mean [B,96,32], gesture_logvar [B,96,32], gesture_evidence [B,96])``.
        """
        device = self.prior_gesture_mean.device
        dtype = _fp32_work_dtype(self.prior_gesture_mean.dtype)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            family_prob = _as_tensor(evidence.family_prob, device, dtype)
            obs_mean = _as_tensor(evidence.mean, device, dtype)
            obs_logvar = _as_tensor(evidence.logvar, device, dtype)
            reliability = _as_tensor(evidence.reliability, device, dtype)
            patch_id = _as_tensor(evidence.patch_id, device, torch.long)
            valid = _as_tensor(evidence.valid, device, torch.bool)

            b, m = valid.shape
            prior_mu = self.prior_gesture_mean.to(dtype=dtype).unsqueeze(0).expand(b, -1, -1)
            prior_lv = (
                self.prior_gesture_logvar.to(dtype=dtype)
                .clamp(self.logvar_min, self.logvar_max)
                .unsqueeze(0)
                .expand(b, -1, -1)
            )

            if m == 0:
                zero_ev = torch.zeros(b, self.num_families, device=device, dtype=dtype)
                return prior_mu.clone(), prior_lv.clone(), zero_ev

            # Sanitize padded entries so even NaN/Inf in invalid slots cannot leak.
            valid_2d = valid.unsqueeze(-1)
            safe_prob = torch.where(valid_2d, family_prob, torch.zeros_like(family_prob)).clamp(0.0, 1.0)
            safe_rel = torch.where(valid, reliability, torch.zeros_like(reliability)).clamp(0.0, 1.0)
            safe_mean = torch.where(valid_2d, obs_mean, torch.zeros_like(obs_mean))
            safe_logvar = torch.where(valid_2d, obs_logvar, torch.zeros_like(obs_logvar)).clamp(
                self.logvar_min, self.logvar_max
            )

            # Raw per-observation, per-family weights; strictly 0 whenever valid == False.
            w = safe_prob * safe_rel.unsqueeze(-1)  # [B, M, 96]

            # Intra-patch correlation downweighting via equicorrelated design effect:
            # DEFF(p, f) = 1 + rho * (S^2 - Q) / (Q + eps), where S = sum w, Q = sum w^2
            # over valid observations sharing the same patch_id.
            # Negative patch_ids on valid slots are treated as unique singleton patches.
            unique_fallback = -(torch.arange(1, m + 1, device=device, dtype=torch.long).unsqueeze(0))
            effective_pid = torch.where(patch_id >= 0, patch_id, unique_fallback)
            same_patch = (
                (effective_pid.unsqueeze(2) == effective_pid.unsqueeze(1))
                & valid.unsqueeze(2)
                & valid.unsqueeze(1)
            ).to(dtype)  # [B, M, M]

            sum_w = torch.einsum("bmk,bkf->bmf", same_patch, w)
            sum_w2 = torch.einsum("bmk,bkf->bmf", same_patch, w * w)
            rho = self.intra_patch_correlation.to(device=device, dtype=dtype)
            excess = torch.clamp(sum_w * sum_w - sum_w2, min=0.0)
            deff = 1.0 + rho * excess / (sum_w2 + 1e-12)
            w_eff = torch.where(w > 0.0, w / deff, torch.zeros_like(w))  # [B, M, 96]

            gesture_evidence = w_eff.sum(dim=1)  # [B, 96]

            # Precision-weighted conjugate Gaussian update in FP32+:
            #   tau_post = tau_0 + sum_m w_eff[m,f] * obs_prec[m]
            #   mu_post  = mu_0 + (sum_m w_eff[m,f] * obs_prec[m] * (y_m - mu_0)) / tau_post
            #   lv_post  = lv_0 - log1p(delta_tau / tau_0)
            # At zero evidence, delta_tau == 0 and delta_num == 0 -> exact prior bitwise.
            tau_0 = torch.exp(-prior_lv)  # [B, 96, 32]
            obs_prec = torch.exp(-safe_logvar)  # [B, M, 32]

            delta_tau = torch.einsum("bmf,bmd->bfd", w_eff, obs_prec)
            weighted_y = torch.einsum("bmf,bmd->bfd", w_eff, obs_prec * safe_mean)
            delta_num = weighted_y - delta_tau * prior_mu

            tau_post = tau_0 + delta_tau
            gesture_mean = prior_mu + delta_num / tau_post
            gesture_logvar = (prior_lv - torch.log1p(delta_tau / tau_0)).clamp(
                self.logvar_min, self.logvar_max
            )
            return gesture_mean, gesture_logvar, gesture_evidence

    def update_global(
        self,
        obs_mean: torch.Tensor,
        obs_logvar: torch.Tensor,
        reliability: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact precision-weighted Gaussian update for ``global_mean/logvar [B, 256]`` (FP32+)."""
        device = self.prior_global_mean.device
        dtype = _fp32_work_dtype(self.prior_global_mean.dtype)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            obs_m = _as_tensor(obs_mean, device, dtype)
            obs_lv = _as_tensor(obs_logvar, device, dtype)
            rel = _as_tensor(reliability, device, dtype)
            val = _as_tensor(valid, device, torch.bool)

            b, n = val.shape
            prior_mu = self.prior_global_mean.to(dtype=dtype).unsqueeze(0).expand(b, -1)
            prior_lv = (
                self.prior_global_logvar.to(dtype=dtype)
                .clamp(self.logvar_min, self.logvar_max)
                .unsqueeze(0)
                .expand(b, -1)
            )

            if n == 0:
                return prior_mu.clone(), prior_lv.clone()

            val_2d = val.unsqueeze(-1)
            safe_m = torch.where(val_2d, obs_m, torch.zeros_like(obs_m))
            safe_lv = torch.where(val_2d, obs_lv, torch.zeros_like(obs_lv)).clamp(
                self.logvar_min, self.logvar_max
            )
            w = torch.where(val, rel, torch.zeros_like(rel)).clamp(0.0, 1.0).unsqueeze(-1)  # [B, N, 1]

            tau_0 = torch.exp(-prior_lv)
            obs_prec = torch.exp(-safe_lv)
            delta_tau = (w * obs_prec).sum(dim=1)
            weighted_y = (w * obs_prec * safe_m).sum(dim=1)
            delta_num = weighted_y - delta_tau * prior_mu

            tau_post = tau_0 + delta_tau
            post_mean = prior_mu + delta_num / tau_post
            post_logvar = (prior_lv - torch.log1p(delta_tau / tau_0)).clamp(
                self.logvar_min, self.logvar_max
            )
            return post_mean, post_logvar

    def kl_to_prior(self, posterior: WriterPosterior) -> torch.Tensor:
        """Compute ``D_KL(posterior || population_prior)`` per batch element."""
        b = int(posterior.global_mean.shape[0])
        device = (
            posterior.global_mean.device
            if isinstance(posterior.global_mean, torch.Tensor)
            else self.prior_global_mean.device
        )
        dtype = (
            posterior.global_mean.dtype
            if isinstance(posterior.global_mean, torch.Tensor)
            else self.prior_global_mean.dtype
        )
        prior = self.prior_posterior(batch_size=b, device=device, dtype=dtype)
        return writer_posterior_kl(posterior, prior)

    def forward(
        self,
        evidence: GestureEvidence,
        *,
        global_obs_mean: Optional[torch.Tensor] = None,
        global_obs_logvar: Optional[torch.Tensor] = None,
        global_reliability: Optional[torch.Tensor] = None,
        global_valid: Optional[torch.Tensor] = None,
        rhythm: Optional[torch.Tensor] = None,
        constraint_style: Optional[torch.Tensor] = None,
        quality: Optional[torch.Tensor] = None,
    ) -> WriterPosterior:
        """Assemble a calibrated ``WriterPosterior`` from gesture and global evidence."""
        gesture_mean, gesture_logvar, gesture_evidence = self.update_gestures(evidence)
        b = gesture_mean.shape[0]
        device, dtype = gesture_mean.device, gesture_mean.dtype

        if (
            global_obs_mean is not None
            and global_obs_logvar is not None
            and global_reliability is not None
            and global_valid is not None
        ):
            global_mean, global_logvar = self.update_global(
                global_obs_mean, global_obs_logvar, global_reliability, global_valid
            )
        else:
            global_mean = self.prior_global_mean.unsqueeze(0).expand(b, -1).clone()
            global_logvar = (
                self.prior_global_logvar.clamp(self.logvar_min, self.logvar_max)
                .unsqueeze(0)
                .expand(b, -1)
                .clone()
            )

        if rhythm is None:
            rhythm_out = self.prior_rhythm.unsqueeze(0).expand(b, -1).clone()
        else:
            rhythm_out = _as_tensor(rhythm, device, dtype)

        if constraint_style is None:
            cstyle_out = self.prior_constraint_style.unsqueeze(0).expand(b, -1).clone()
        else:
            cstyle_out = _as_tensor(constraint_style, device, dtype)

        if quality is None:
            total_ev = gesture_evidence.sum(dim=-1, keepdim=True)
            quality_out = (1.0 - torch.exp(-0.08 * total_ev)).clamp(0.0, 1.0)
        else:
            quality_out = _as_tensor(quality, device, dtype).clamp(0.0, 1.0)

        return WriterPosterior(
            global_mean=global_mean,
            global_logvar=global_logvar,
            gesture_mean=gesture_mean,
            gesture_logvar=gesture_logvar,
            gesture_evidence=gesture_evidence,
            rhythm=rhythm_out,
            constraint_style=cstyle_out,
            quality=quality_out,
        )


__all__ = [
    "NUM_GESTURE_FAMILIES",
    "GESTURE_DIM",
    "GLOBAL_DIM",
    "RHYTHM_DIM",
    "CONSTRAINT_STYLE_DIM",
    "MotorDictionary",
    "gaussian_kl_divergence",
    "writer_posterior_kl",
]
