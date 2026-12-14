"""Masked physical-channel training loss for OpenWriting MotorIR models.

Implements:
    L = L_geom
        + lambda_t * M_t * L_time
        + lambda_p * M_p * L_pressure
        + lambda_theta * M_theta * L_tilt
        + lambda_r * L_prior

STRICT INVARIANT:
Every supervision mask M_* is computed EXCLUSIVELY from
`observation[:, ch] == Observation.MEASURED` (int value 1).
Channels tagged UNAVAILABLE (0), INFERRED (2), or GENERATED (3) NEVER receive
supervised ground-truth loss!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.contracts.motor_ir import ChannelIndex, Observation, Operation

OBS_UNAVAILABLE = int(Observation.UNAVAILABLE)
OBS_MEASURED = int(Observation.MEASURED)
OBS_INFERRED = int(Observation.INFERRED)
OBS_GENERATED = int(Observation.GENERATED)

CH_GEOMETRY = int(ChannelIndex.GEOMETRY)
CH_DURATION = int(ChannelIndex.DURATION)
CH_TIME_WARP = int(ChannelIndex.TIME_WARP)
CH_PRESSURE = int(ChannelIndex.PRESSURE)
CH_TILT_X = int(ChannelIndex.TILT_X)
CH_TILT_Y = int(ChannelIndex.TILT_Y)
CH_NIB_ANGLE = int(ChannelIndex.NIB_ANGLE)

OP_LIFT = int(Operation.LIFT)
OP_AIR_MOVE = int(Operation.AIR_MOVE)


@dataclass
class LossWeights:
    """Loss weights matching L_geom + lambda_t + lambda_p + lambda_theta + lambda_r."""

    lambda_geom: float = 1.0
    lambda_curve: float = 1.0
    lambda_t: float = 0.5
    lambda_p: float = 0.5
    lambda_theta: float = 0.25
    lambda_r: float = 0.1


def bezier_sample_points(bezier_mm: torch.Tensor, num_samples: int = 9) -> torch.Tensor:
    """Evaluate cubic Bézier curves `[..., 4, 2]` at `num_samples` points in `[0, 1]`."""
    t = torch.linspace(0.0, 1.0, num_samples, device=bezier_mm.device, dtype=bezier_mm.dtype)
    omt = 1.0 - t
    b0 = omt**3
    b1 = 3.0 * (omt**2) * t
    b2 = 3.0 * omt * (t**2)
    b3 = t**3
    basis = torch.stack([b0, b1, b2, b3], dim=-1)  # [M, 4]
    return torch.einsum("mc,...cd->...md", basis, bezier_mm)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute mean over mask > 0 without NaN when mask is empty."""
    m = mask.to(dtype=values.dtype)
    denom = m.sum()
    if denom.item() <= 0.0:
        return values.new_zeros(())
    return (values * m).sum() / denom


class MaskedMotorLoss(nn.Module):
    """Strictly MEASURED-masked physical channel loss for MotorIR prediction."""

    def __init__(self, weights: Optional[LossWeights] = None) -> None:
        super().__init__()
        self.weights = weights or LossWeights()

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        target: Dict[str, torch.Tensor],
        aux_prior: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute masked physical loss and per-channel diagnostics.

        Args:
            pred: dict with keys `bezier_mm [..., S, 4, 2]`, `duration_ms [..., S]`,
                `time_warp [..., S, 4]`, `pressure [..., S, 4]`,
                `tilt_xy [..., S, 4, 2]`, `nib_angle [..., S, 4]`,
                and optional `operation [..., S]`.
            target: dict with same keys PLUS `observation [..., S, 7]` (uint8/long)
                and optional `segment_mask [..., S]` (bool).
            aux_prior: optional dict with `delta_local`, `variant_logits`.
        """
        obs = target["observation"]  # [..., S, 7]
        seg_valid = target.get("segment_mask")
        if seg_valid is None:
            seg_valid = torch.ones(obs.shape[:-1], dtype=torch.bool, device=obs.device)
        else:
            seg_valid = seg_valid.bool()

        # STRICTLY mask by Observation == MEASURED (1)
        m_geom = (obs[..., CH_GEOMETRY] == OBS_MEASURED) & seg_valid
        m_dur = (obs[..., CH_DURATION] == OBS_MEASURED) & seg_valid
        m_tw = (obs[..., CH_TIME_WARP] == OBS_MEASURED) & seg_valid
        m_press = (obs[..., CH_PRESSURE] == OBS_MEASURED) & seg_valid
        m_tilt_x = (obs[..., CH_TILT_X] == OBS_MEASURED) & seg_valid
        m_tilt_y = (obs[..., CH_TILT_Y] == OBS_MEASURED) & seg_valid
        m_nib = (obs[..., CH_NIB_ANGLE] == OBS_MEASURED) & seg_valid

        # 1. Geometry loss: control-point SmoothL1 + dense curve-point SmoothL1
        cp_err = F.smooth_l1_loss(pred["bezier_mm"], target["bezier_mm"], reduction="none").mean(dim=(-2, -1))
        pts_pred = bezier_sample_points(pred["bezier_mm"], num_samples=9)
        pts_tgt = bezier_sample_points(target["bezier_mm"], num_samples=9)
        curve_err = F.smooth_l1_loss(pts_pred, pts_tgt, reduction="none").mean(dim=(-2, -1))
        l_geom = _masked_mean(cp_err + self.weights.lambda_curve * curve_err, m_geom)

        # 2. Timing loss: log-duration + monotonic time_warp
        pred_log_dur = torch.log(pred["duration_ms"].clamp_min(1e-2))
        tgt_log_dur = torch.log(target["duration_ms"].clamp_min(1e-2))
        dur_err = F.smooth_l1_loss(pred_log_dur, tgt_log_dur, reduction="none")
        tw_err = F.smooth_l1_loss(pred["time_warp"], target["time_warp"], reduction="none").mean(dim=-1)
        l_time = _masked_mean(dur_err, m_dur) + _masked_mean(tw_err, m_tw)

        # 3. Pressure loss (strictly masked by MEASURED)
        p_err = F.smooth_l1_loss(pred["pressure"], target["pressure"], reduction="none").mean(dim=-1)
        l_pressure = _masked_mean(p_err, m_press)

        # 4. Tilt & nib_angle loss (strictly masked by MEASURED)
        tx_err = F.smooth_l1_loss(pred["tilt_xy"][..., 0], target["tilt_xy"][..., 0], reduction="none").mean(dim=-1)
        ty_err = F.smooth_l1_loss(pred["tilt_xy"][..., 1], target["tilt_xy"][..., 1], reduction="none").mean(dim=-1)
        # Circular sin/cos loss on nib_angle
        nib_err = (
            (torch.sin(pred["nib_angle"]) - torch.sin(target["nib_angle"])) ** 2
            + (torch.cos(pred["nib_angle"]) - torch.cos(target["nib_angle"])) ** 2
        ).mean(dim=-1)
        l_tilt = (
            0.5 * (_masked_mean(tx_err, m_tilt_x) + _masked_mean(ty_err, m_tilt_y))
            + 0.5 * _masked_mean(nib_err, m_nib)
        )

        # 5. Physical prior regularization L_prior (always active on valid segments)
        tw = pred["time_warp"]
        mono_viol = F.relu(tw[..., :-1] - tw[..., 1:]).mean(dim=-1)
        endpoint_viol = (tw[..., 0] ** 2) + ((tw[..., -1] - 1.0) ** 2)
        dur_viol = F.relu(1.0 - pred["duration_ms"]) ** 2
        l_prior = _masked_mean(mono_viol + endpoint_viol + 0.1 * dur_viol, seg_valid)

        # Pen-up zero-ink physical prior
        op = pred.get("operation", target.get("operation"))
        if op is not None:
            is_pen_up = ((op == OP_LIFT) | (op == OP_AIR_MOVE)) & seg_valid
            pen_up_p = (pred["pressure"] ** 2).mean(dim=-1)
            l_prior = l_prior + _masked_mean(pen_up_p, is_pen_up)

        if aux_prior:
            if "delta_local" in aux_prior and aux_prior["delta_local"] is not None:
                l_prior = l_prior + 0.05 * (aux_prior["delta_local"] ** 2).mean()
            if "variant_logits" in aux_prior and aux_prior["variant_logits"] is not None:
                # Mild entropy bonus prevents mode collapse across variants
                probs = torch.softmax(aux_prior["variant_logits"], dim=-1)
                ent = -(probs * torch.log(probs.clamp_min(1e-7))).sum(dim=-1).mean()
                l_prior = l_prior - 0.01 * ent

        total = (
            self.weights.lambda_geom * l_geom
            + self.weights.lambda_t * l_time
            + self.weights.lambda_p * l_pressure
            + self.weights.lambda_theta * l_tilt
            + self.weights.lambda_r * l_prior
        )

        return {
            "loss": total,
            "l_geom": l_geom.detach(),
            "l_time": l_time.detach(),
            "l_pressure": l_pressure.detach(),
            "l_tilt": l_tilt.detach(),
            "l_prior": l_prior.detach(),
            "measured_frac_geom": m_geom.float().mean().detach(),
            "measured_frac_time": (m_dur | m_tw).float().mean().detach(),
            "measured_frac_pressure": m_press.float().mean().detach(),
            "measured_frac_tilt": (m_tilt_x | m_tilt_y | m_nib).float().mean().detach(),
        }
