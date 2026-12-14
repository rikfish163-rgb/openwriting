"""Physical material posterior estimation and E05 counterfactual disentanglement loss.

Infers ``MaterialPosterior`` (pen type logits across gel/ballpoint/fountain/pencil,
Beer-Lambert linear RGB ink color, 24-D physical material parameters, and
uncertainty log-variance) from reference patches while remaining strictly
padding-invariant and independent of writer geometry conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts import MaterialPosterior, ReferenceBatch, WriterPosterior
from openwriting.enrollment.motor_dictionary import (
    _as_tensor,
    gaussian_kl_divergence,
    writer_posterior_kl,
)

PEN_TYPES: Tuple[str, ...] = ("gel", "ballpoint", "fountain", "pencil")
NUM_PEN_TYPES = 4
MATERIAL_PARAM_DIM = 24


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    """Differentiable IEC 61966-2-1 sRGB -> linear RGB conversion."""
    x = srgb.clamp(0.0, 1.0)
    low = x / 12.92
    # Smooth clamp prevents infinite derivative at x == 0 during backward.
    high = ((x.clamp(min=0.04045) + 0.055) / 1.055) ** 2.4
    return torch.where(x <= 0.04045, low, high)


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Differentiable linear RGB -> sRGB conversion."""
    x = linear.clamp(0.0, 1.0)
    low = x * 12.92
    high = 1.055 * (x.clamp(min=0.0031308) ** (1.0 / 2.4)) - 0.055
    return torch.where(x <= 0.0031308, low, high)


def _gn(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    g = min(max_groups, channels)
    while channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, channels)


class MaterialEstimator(nn.Module):
    """Hybrid physics-grounded + neural material estimator producing ``MaterialPosterior``."""

    def __init__(
        self,
        hidden_dim: int = 64,
        param_dim: int = MATERIAL_PARAM_DIM,
        logvar_bounds: Tuple[float, float] = (-6.0, 4.0),
    ) -> None:
        super().__init__()
        self.param_dim = param_dim
        self.logvar_min, self.logvar_max = logvar_bounds

        # Population material priors (returned cleanly when zero valid patches exist).
        self.prior_pen_logits = nn.Parameter(torch.zeros(NUM_PEN_TYPES))
        self.prior_ink_rgb_logit = nn.Parameter(torch.tensor([-2.2, -2.2, -2.0]))  # dark ink
        self.prior_params_mean = nn.Parameter(torch.zeros(param_dim))
        self.prior_params_logvar = nn.Parameter(torch.zeros(param_dim))

        # Per-patch GroupNorm CNN (zero BatchNorm -> strict padding invariance).
        c1 = max(16, hidden_dim // 2)
        c2 = hidden_dim
        self.patch_cnn = nn.Sequential(
            nn.Conv2d(5, c1, kernel_size=3, stride=2, padding=1, bias=False),  # 48
            _gn(c1),
            nn.SiLU(),
            nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),  # 24
            _gn(c2),
            nn.SiLU(),
            nn.Conv2d(c2, c2, kernel_size=3, stride=2, padding=1, bias=False),  # 12
            _gn(c2),
            nn.SiLU(),
        )
        self.phys_proj = nn.Sequential(
            nn.Linear(10, c2),
            nn.SiLU(),
            nn.Linear(c2, c2),
        )
        self.pen_delta_head = nn.Linear(c2, NUM_PEN_TYPES)
        self.ink_delta_head = nn.Linear(c2, 3)
        self.param_mean_head = nn.Linear(c2, param_dim)
        self.param_logvar_head = nn.Linear(c2, param_dim)
        self.param_rel_head = nn.Linear(c2, 1)

        # Zero-init residual gates preserve calibrated analytical ink/pen estimates before training.
        self.pen_residual_scale = nn.Parameter(torch.zeros(1))
        self.ink_residual_scale = nn.Parameter(torch.zeros(1))

    def prior_posterior(
        self,
        batch_size: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> MaterialPosterior:
        """Return population prior ``MaterialPosterior``."""
        dev = device if device is not None else self.prior_params_mean.device
        dt = dtype if dtype is not None else self.prior_params_mean.dtype
        return MaterialPosterior(
            pen_logits=self.prior_pen_logits.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, -1).clone(),
            ink_rgb_linear=torch.sigmoid(self.prior_ink_rgb_logit.to(device=dev, dtype=dt))
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone(),
            params=self.prior_params_mean.to(device=dev, dtype=dt).unsqueeze(0).expand(batch_size, -1).clone(),
            logvar=self.prior_params_logvar.clamp(self.logvar_min, self.logvar_max)
            .to(device=dev, dtype=dt)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .clone(),
        )

    def _extract_physical_cues(
        self,
        rgb: torch.Tensor,
        hw: torch.Tensor,
        occ: torch.Tensor,
        valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract differentiable Beer-Lambert linear ink color & pen physical descriptors.

        Returns:
            ink_rgb_analytic: ``[B, 3]`` linear RGB in ``[0.01, 0.99]``
            pen_logits_analytic: ``[B, 4]``
            phys_feats_patch: ``[B, N, 10]``
            has_ink: ``[B]`` boolean mask
        """
        b, n, _, ph, pw = rgb.shape
        device = rgb.device
        dtype = torch.float64 if rgb.dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=device.type, enabled=False):
            rgb = rgb.to(dtype=dtype)
            hw = hw.to(dtype=dtype)
            occ = occ.to(dtype=dtype)
            v_mask = valid[:, :, None, None, None].to(dtype)

            rgb_lin = srgb_to_linear(rgb.clamp(0.0, 1.0))
            hw_c = hw.clamp(0.0, 1.0)
            clear = (1.0 - occ.clamp(0.0, 1.0))

            # Core ink weight emphasizes stroke center; paper weight emphasizes clean background.
            w_ink = v_mask * (hw_c * hw_c) * clear  # [B, N, 1, H, W]
            w_bg = v_mask * ((1.0 - hw_c) ** 2) * clear

            ink_mass_page = w_ink.sum(dim=(1, 3, 4))  # [B, 1]
            bg_mass_page = w_bg.sum(dim=(1, 3, 4))  # [B, 1]
            has_ink = (ink_mass_page.squeeze(-1) > 1e-4) & valid.any(dim=1)

            fg_lin = (rgb_lin * w_ink).sum(dim=(1, 3, 4)) / ink_mass_page.clamp(min=1e-6)  # [B, 3]
            bg_lin = (rgb_lin * w_bg).sum(dim=(1, 3, 4)) / bg_mass_page.clamp(min=1e-6)  # [B, 3]
            bg_lin = torch.where(bg_mass_page > 1e-4, bg_lin, torch.ones_like(bg_lin))

            # Beer-Lambert transmittance ratio T = fg / bg in linear RGB space.
            trans = (fg_lin / bg_lin.clamp(min=0.05)).clamp(0.01, 0.99)
            prior_ink = torch.sigmoid(self.prior_ink_rgb_logit.to(dtype=dtype)).unsqueeze(0).expand(b, -1)
            ink_rgb_analytic = torch.where(has_ink.unsqueeze(-1), trans, prior_ink)

            # Per-patch texture, optical density, anisotropy, and grain descriptors.
            lum_lin = (
                0.2126 * rgb_lin[:, :, 0:1]
                + 0.7152 * rgb_lin[:, :, 1:2]
                + 0.0722 * rgb_lin[:, :, 2:3]
            )
            bg_lum_page = (
                0.2126 * bg_lin[:, 0:1] + 0.7152 * bg_lin[:, 1:2] + 0.0722 * bg_lin[:, 2:3]
            ).view(b, 1, 1, 1, 1)
            opt_density = -torch.log((lum_lin / bg_lum_page.clamp(min=0.05)).clamp(0.01, 1.0))

            # High-frequency micro-texture (Laplacian) & directional gradients inside patches.
            flat_lum = lum_lin.reshape(b * n, 1, ph, pw) if n > 0 else torch.zeros(0, 1, ph, pw, device=device, dtype=dtype)
            if n > 0:
                lap_k = torch.tensor(
                    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
                    device=device,
                    dtype=dtype,
                ).reshape(1, 1, 3, 3)
                sx_k = torch.tensor(
                    [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
                    device=device,
                    dtype=dtype,
                ).reshape(1, 1, 3, 3)
                sy_k = sx_k.transpose(-1, -2)

                lum_pad = F.pad(flat_lum, (1, 1, 1, 1), mode="reflect")
                hf_energy = F.conv2d(lum_pad, lap_k).abs().reshape(b, n, 1, ph, pw)
                gx = F.conv2d(lum_pad, sx_k).abs().reshape(b, n, 1, ph, pw)
                gy = F.conv2d(lum_pad, sy_k).abs().reshape(b, n, 1, ph, pw)

                p_mass = w_ink.sum(dim=(-3, -2, -1)).clamp(min=1e-6)  # [B, N]
                d_mean = (opt_density * w_ink).sum(dim=(-3, -2, -1)) / p_mass
                d_var = (((opt_density - d_mean[:, :, None, None, None]) ** 2) * w_ink).sum(
                    dim=(-3, -2, -1)
                ) / p_mass
                d_std = torch.sqrt(d_var.clamp(min=0.0) + 1e-8)
                grain = (hf_energy * w_ink).sum(dim=(-3, -2, -1)) / p_mass
                ex = (gx * w_ink).sum(dim=(-3, -2, -1)) / p_mass
                ey = (gy * w_ink).sum(dim=(-3, -2, -1)) / p_mass
                aniso = (ex - ey).abs() / (ex + ey + 1e-4)
                coverage = (hw_c * v_mask).mean(dim=(-3, -2, -1))
                core_sat = ((opt_density > 1.2).to(dtype) * w_ink).sum(dim=(-3, -2, -1)) / p_mass
                rgb_p = (rgb_lin * w_ink).sum(dim=(-2, -1)) / p_mass.unsqueeze(-1)  # [B, N, 3]
                chroma_std = rgb_p.std(dim=-1, unbiased=False)

                phys_feats_patch = torch.stack(
                    [
                        d_mean,
                        d_std,
                        grain,
                        aniso,
                        coverage,
                        core_sat,
                        chroma_std,
                        rgb_p[:, :, 0],
                        rgb_p[:, :, 1],
                        rgb_p[:, :, 2],
                    ],
                    dim=-1,
                )
                phys_feats_patch = torch.where(
                    valid.unsqueeze(-1), phys_feats_patch, torch.zeros_like(phys_feats_patch)
                )

                # Page-level weighted averages across valid patches for analytical pen logits.
                pw_norm = (valid.to(dtype) * p_mass).clamp(min=0.0)
                pw_sum = pw_norm.sum(dim=1, keepdim=True).clamp(min=1e-6)
                w_avg = lambda t: (t * pw_norm).sum(dim=1) / pw_sum.squeeze(-1)

                D_p = w_avg(d_mean)
                S_p = w_avg(d_std)
                G_p = w_avg(grain)
                A_p = w_avg(aniso)
                C_p = w_avg(core_sat)
                Ch_p = w_avg(chroma_std)

                # Analytical physical signatures for [gel, ballpoint, fountain, pencil]:
                # - gel: high density, high core saturation, low grain, low anisotropy
                # - ballpoint: moderate density, low core saturation, low anisotropy, moderate grain
                # - fountain: high directional anisotropy + density shading variance
                # - pencil: lower density + high paper-grain texture + near-achromatic graphite
                gel_logit = 1.6 * (D_p - 1.0) + 1.5 * C_p - 4.0 * G_p - 1.5 * A_p
                ballpoint_logit = 1.2 - 1.2 * (D_p - 0.85).abs() - 3.0 * G_p - 1.2 * A_p - 0.8 * C_p
                fountain_logit = 4.2 * (A_p - 0.18) + 1.2 * S_p + 0.6 * D_p - 2.5 * G_p
                pencil_logit = 6.5 * (G_p - 0.06) + 1.4 * (0.95 - D_p) - 3.5 * Ch_p - 1.2 * C_p
                pen_logits_raw = torch.stack(
                    [gel_logit, ballpoint_logit, fountain_logit, pencil_logit], dim=-1
                )
                prior_pen = self.prior_pen_logits.to(dtype=dtype).unsqueeze(0).expand(b, -1)
                pen_logits_analytic = torch.where(has_ink.unsqueeze(-1), pen_logits_raw, prior_pen)
            else:
                phys_feats_patch = torch.zeros(b, 0, 10, device=device, dtype=dtype)
                pen_logits_analytic = self.prior_pen_logits.to(dtype=dtype).unsqueeze(0).expand(b, -1).clone()

            return ink_rgb_analytic, pen_logits_analytic, phys_feats_patch, has_ink

    def forward(self, reference: ReferenceBatch) -> MaterialPosterior:
        """Infer ``MaterialPosterior`` strictly from valid patches of ``ReferenceBatch``."""
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype

        rgb = _as_tensor(reference.rgb, device, dtype)
        hw = _as_tensor(reference.handwriting, device, dtype)
        occ = _as_tensor(reference.occlusion, device, dtype)
        valid = _as_tensor(reference.valid, device, torch.bool)

        b, n, _, ph, pw = rgb.shape
        v_img = valid[:, :, None, None, None]
        safe_rgb = torch.where(v_img, rgb, torch.zeros_like(rgb)).clamp(0.0, 1.0)
        safe_hw = torch.where(v_img, hw, torch.zeros_like(hw)).clamp(0.0, 1.0)
        safe_occ = torch.where(v_img, occ, torch.zeros_like(occ)).clamp(0.0, 1.0)

        ink_analytic, pen_analytic, phys_patch, has_ink = self._extract_physical_cues(
            safe_rgb, safe_hw, safe_occ, valid
        )

        prior_mu = self.prior_params_mean.unsqueeze(0).expand(b, -1)
        prior_lv = self.prior_params_logvar.clamp(self.logvar_min, self.logvar_max).unsqueeze(0).expand(b, -1)

        if n == 0:
            return MaterialPosterior(
                pen_logits=pen_analytic,
                ink_rgb_linear=ink_analytic,
                params=prior_mu.clone(),
                logvar=prior_lv.clone(),
            )

        cnn_in = torch.cat([safe_rgb, safe_hw, safe_occ], dim=2).reshape(b * n, 5, ph, pw)
        feat_map = self.patch_cnn(cnn_in)  # [B*N, C, H', W']
        # Weight spatial pooling by downsampled handwriting mask to focus on ink pixels.
        hw_small = F.interpolate(
            safe_hw.reshape(b * n, 1, ph, pw),
            size=feat_map.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        w_spatial = hw_small + 0.05
        pooled = (feat_map * w_spatial).sum(dim=(-2, -1)) / w_spatial.sum(dim=(-2, -1)).clamp(min=1e-6)
        patch_emb = pooled.reshape(b, n, -1) + self.phys_proj(phys_patch)
        patch_emb = torch.where(valid.unsqueeze(-1), patch_emb, torch.zeros_like(patch_emb))

        # Precision-weighted Bayesian fusion for 24-D material parameters in FP32+ (padding-invariant).
        work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        with torch.amp.autocast(device_type=device.type, enabled=False):
            p_emb_f = patch_emb.to(dtype=work_dtype)
            prior_mu_f = prior_mu.to(dtype=work_dtype)
            prior_lv_f = prior_lv.to(dtype=work_dtype)
            ink_an_f = ink_analytic.to(dtype=work_dtype)
            pen_an_f = pen_analytic.to(dtype=work_dtype)

            obs_mu = torch.where(
                valid.unsqueeze(-1),
                self.param_mean_head(patch_emb).to(dtype=work_dtype),
                torch.zeros(b, n, self.param_dim, device=device, dtype=work_dtype),
            )
            obs_lv = torch.where(
                valid.unsqueeze(-1),
                self.param_logvar_head(patch_emb).to(dtype=work_dtype).clamp(self.logvar_min, self.logvar_max),
                torch.zeros(b, n, self.param_dim, device=device, dtype=work_dtype),
            )
            obs_rel = torch.where(
                valid,
                torch.sigmoid(self.param_rel_head(patch_emb).to(dtype=work_dtype).squeeze(-1)),
                torch.zeros(b, n, device=device, dtype=work_dtype),
            )

            tau_0 = torch.exp(-prior_lv_f)
            obs_prec = torch.exp(-obs_lv)
            w_rel = obs_rel.unsqueeze(-1)
            delta_tau = (w_rel * obs_prec).sum(dim=1)
            weighted_y = (w_rel * obs_prec * obs_mu).sum(dim=1)
            delta_num = weighted_y - delta_tau * prior_mu_f
            tau_post = tau_0 + delta_tau
            params_post = prior_mu_f + delta_num / tau_post
            logvar_post = (prior_lv_f - torch.log1p(delta_tau / tau_0)).clamp(self.logvar_min, self.logvar_max)

            # Page-level masked mean embedding for neural residual refinements.
            v_f = valid.to(work_dtype)
            v_cnt = v_f.sum(dim=1, keepdim=True)
            page_emb = (p_emb_f * v_f.unsqueeze(-1)).sum(dim=1) / v_cnt.clamp(min=1.0)
            page_emb_head = page_emb.to(dtype=dtype)

            pen_delta = torch.where(
                has_ink.unsqueeze(-1),
                self.pen_delta_head(page_emb_head).to(dtype=work_dtype),
                torch.zeros_like(pen_an_f),
            )
            pen_logits = pen_an_f + self.pen_residual_scale.to(dtype=work_dtype) * pen_delta

            ink_base_logit = torch.logit(ink_an_f.clamp(1e-3, 1.0 - 1e-3))
            ink_delta = torch.where(
                has_ink.unsqueeze(-1),
                self.ink_delta_head(page_emb_head).to(dtype=work_dtype),
                torch.zeros_like(ink_an_f),
            )
            ink_rgb_linear = torch.sigmoid(ink_base_logit + self.ink_residual_scale.to(dtype=work_dtype) * ink_delta)

        mat_meta: Dict[str, object] = {}
        if bool(has_ink.any().item()):
            ink0 = ink_rgb_linear[0].detach().cpu().tolist()
            ink_sum = max(float(sum(ink0)), 1e-6)
            chrom0 = [round(float(c) / ink_sum, 4) for c in ink0]
            lum0 = 0.2126 * float(ink0[0]) + 0.7152 * float(ink0[1]) + 0.0722 * float(ink0[2])
            sat0 = (max(ink0) - min(ink0)) / max(max(ink0), 1e-4)
            dom_pen_idx = int(pen_logits[0].detach().argmax().item())
            mat_meta["biometrics"] = {
                "ink_rgb_linear": [round(float(c), 5) for c in ink0],
                "ink_chromaticity": chrom0,
                "ink_luminance_linear": round(lum0, 5),
                "ink_saturation": round(sat0, 4),
                "dominant_pen": PEN_TYPES[dom_pen_idx],
            }

        return MaterialPosterior(
            pen_logits=pen_logits,
            ink_rgb_linear=ink_rgb_linear,
            params=params_post,
            logvar=logvar_post,
            metadata=mat_meta,
        )


@dataclass
class DisentanglementLossOutput:
    """Structured E05 counterfactual disentanglement loss breakdown."""

    total: torch.Tensor
    l_inv: torch.Tensor
    l_swap: torch.Tensor
    l_ortho: torch.Tensor
    l_writer_inv: torch.Tensor
    l_material_match: torch.Tensor

    def as_dict(self) -> Dict[str, torch.Tensor]:
        return {
            "total": self.total,
            "l_inv": self.l_inv,
            "l_swap": self.l_swap,
            "l_ortho": self.l_ortho,
            "l_writer_inv": self.l_writer_inv,
            "l_material_match": self.l_material_match,
        }


def material_posterior_distance(
    pred: MaterialPosterior,
    target: MaterialPosterior,
    *,
    pen_weight: float = 1.0,
    ink_weight: float = 4.0,
    param_weight: float = 0.25,
) -> torch.Tensor:
    """Differentiable divergence between two ``MaterialPosterior``s (per-batch FP32+ ``[B]``)."""
    device = pred.pen_logits.device if isinstance(pred.pen_logits, torch.Tensor) else torch.device("cpu")
    raw_dtype = pred.pen_logits.dtype if isinstance(pred.pen_logits, torch.Tensor) else torch.float32
    dtype = torch.float64 if raw_dtype == torch.float64 else torch.float32

    with torch.amp.autocast(device_type=device.type, enabled=False):
        p_logits = _as_tensor(pred.pen_logits, device, dtype)
        t_logits = _as_tensor(target.pen_logits, device, dtype)
        p_ink = _as_tensor(pred.ink_rgb_linear, device, dtype)
        t_ink = _as_tensor(target.ink_rgb_linear, device, dtype)
        p_par = _as_tensor(pred.params, device, dtype)
        t_par = _as_tensor(target.params, device, dtype)
        p_lv = _as_tensor(pred.logvar, device, dtype)
        t_lv = _as_tensor(target.logvar, device, dtype)

        # Symmetric soft KL on pen type probabilities.
        p_prob = F.softmax(p_logits, dim=-1)
        t_prob = F.softmax(t_logits, dim=-1)
        p_logp = F.log_softmax(p_logits, dim=-1)
        t_logp = F.log_softmax(t_logits, dim=-1)
        pen_sym_kl = (
            0.5 * ((t_prob * (t_logp - p_logp)).sum(dim=-1) + (p_prob * (p_logp - t_logp)).sum(dim=-1))
        ).clamp(min=0.0)

        ink_err = (p_ink - t_ink).pow(2).mean(dim=-1) + (p_ink - t_ink).abs().mean(dim=-1)
        par_sym_kl = 0.5 * (
            gaussian_kl_divergence(p_par, p_lv, t_par, t_lv, reduce_dims=(-1,))
            + gaussian_kl_divergence(t_par, t_lv, p_par, p_lv, reduce_dims=(-1,))
        )
        return pen_weight * pen_sym_kl + ink_weight * ink_err + param_weight * par_sym_kl


def _cross_covariance_penalty(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Normalized squared Frobenius cross-covariance between ``a [B, Da]`` and ``b [B, Db]`` (FP32+)."""
    work_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    with torch.amp.autocast(device_type=a.device.type, enabled=False):
        af = a.to(dtype=work_dtype)
        bf = b.to(dtype=work_dtype)
        if af.shape[0] < 2:
            return torch.zeros((), device=af.device, dtype=work_dtype)
        a_c = af - af.mean(dim=0, keepdim=True)
        b_c = bf - bf.mean(dim=0, keepdim=True)
        a_n = a_c / (a_c.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
        b_n = b_c / (b_c.std(dim=0, keepdim=True, unbiased=False) + 1e-4)
        cov = (a_n.T @ b_n) / float(af.shape[0])
        return (cov * cov).mean()


class DisentanglementLoss(nn.Module):
    """Counterfactual re-rendering disentanglement loss (``L_inv + L_swap + L_ortho``) for E05.

    Enforces statistical and counterfactual separation among writer ``z_w``,
    material ``z_m``, and content ``z_c`` representations.
    """

    def __init__(
        self,
        lambda_inv: float = 1.0,
        lambda_swap: float = 1.0,
        lambda_ortho: float = 0.1,
    ) -> None:
        super().__init__()
        self.lambda_inv = lambda_inv
        self.lambda_swap = lambda_swap
        self.lambda_ortho = lambda_ortho

    @staticmethod
    def _symmetric_writer_kl(a: WriterPosterior, b: WriterPosterior) -> torch.Tensor:
        return 0.5 * (writer_posterior_kl(a, b) + writer_posterior_kl(b, a))

    def forward(
        self,
        *,
        writer_orig: WriterPosterior,
        material_orig: MaterialPosterior,
        writer_mat_cf: WriterPosterior,
        material_writer_cf: Optional[MaterialPosterior] = None,
        writer_swap: Optional[WriterPosterior] = None,
        material_swap: Optional[MaterialPosterior] = None,
        writer_swap_target: Optional[WriterPosterior] = None,
        material_swap_target: Optional[MaterialPosterior] = None,
        z_content: Optional[torch.Tensor] = None,
    ) -> DisentanglementLossOutput:
        """Compute ``L_inv``, ``L_swap``, and ``L_ortho`` across counterfactual pairs.

        Args:
            writer_orig: ``WriterPosterior`` inferred from original sample ``(w_A, m_A, c_A)``.
            material_orig: ``MaterialPosterior`` inferred from original sample ``(w_A, m_A, c_A)``.
            writer_mat_cf: ``WriterPosterior`` from same writer re-rendered under different material ``m'``.
            material_writer_cf: Optional ``MaterialPosterior`` from same material under different writer ``w'``.
            writer_swap: Optional ``WriterPosterior`` from swapped sample ``(w_target, m_target)``.
            material_swap: Optional ``MaterialPosterior`` from swapped sample ``(w_target, m_target)``.
            writer_swap_target: Target writer posterior (defaults to ``writer_orig``).
            material_swap_target: Target material posterior (defaults to ``material_orig``).
            z_content: Optional ``[B, Dc]`` content embedding for ``(z_w, z_m, z_c)`` orthogonality.
        """
        l_writer_inv = self._symmetric_writer_kl(writer_orig, writer_mat_cf).mean()
        if material_writer_cf is not None:
            l_mat_inv = material_posterior_distance(material_orig, material_writer_cf).mean()
        else:
            l_mat_inv = torch.zeros_like(l_writer_inv)
        l_inv = l_writer_inv + l_mat_inv

        if writer_swap is not None and material_swap is not None:
            w_tgt = writer_swap_target if writer_swap_target is not None else writer_orig
            m_tgt = material_swap_target if material_swap_target is not None else material_orig
            l_swap_w = self._symmetric_writer_kl(writer_swap, w_tgt).mean()
            l_material_match = material_posterior_distance(material_swap, m_tgt).mean()
            l_swap = l_swap_w + l_material_match
        else:
            l_material_match = torch.zeros_like(l_writer_inv)
            l_swap = torch.zeros_like(l_writer_inv)

        device = l_writer_inv.device
        dtype = l_writer_inv.dtype
        z_w = _as_tensor(writer_orig.global_mean, device, dtype)
        z_m = torch.cat(
            [
                _as_tensor(material_orig.pen_logits, device, dtype),
                _as_tensor(material_orig.ink_rgb_linear, device, dtype),
                _as_tensor(material_orig.params, device, dtype),
            ],
            dim=-1,
        )
        l_ortho = _cross_covariance_penalty(z_w, z_m)
        if z_content is not None:
            z_c = _as_tensor(z_content, device, dtype)
            l_ortho = l_ortho + _cross_covariance_penalty(z_w, z_c) + _cross_covariance_penalty(z_m, z_c)

        total = (
            self.lambda_inv * l_inv
            + self.lambda_swap * l_swap
            + self.lambda_ortho * l_ortho
        )
        return DisentanglementLossOutput(
            total=total,
            l_inv=l_inv,
            l_swap=l_swap,
            l_ortho=l_ortho,
            l_writer_inv=l_writer_inv,
            l_material_match=l_material_match,
        )


__all__ = [
    "PEN_TYPES",
    "NUM_PEN_TYPES",
    "MATERIAL_PARAM_DIM",
    "srgb_to_linear",
    "linear_to_srgb",
    "MaterialEstimator",
    "DisentanglementLossOutput",
    "DisentanglementLoss",
    "material_posterior_distance",
]
