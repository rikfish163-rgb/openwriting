"""Deterministic ODE samplers and time-sensitivity probes for InkFlow v2."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

from .generator import InkFlowModel


@torch.no_grad()
def sample_ink_ode(
    model: InkFlowModel,
    target_canon: torch.Tensor,
    style_tokens: torch.Tensor,
    style_global: torch.Tensor,
    *,
    steps: int = 16,
    solver: str = "heun",
    cfg_scale: float = 1.0,
    content_cfg_scale: float = 1.0,
    noise: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
    t_start: float = 0.0,
    time_shift: float = 2.5,
) -> torch.Tensor:
    """Integrate the learned Rectified Flow ODE from Gaussian noise to calibrated ink density.

    Args:
        model: `InkFlowModel` in eval mode.
        target_canon: `[B, 1, H, W]` canonical printed glyph density in `[0, 1]`.
        style_tokens: `[B, K, d_style]` from `model.encode_style(...)`.
        style_global: `[B, d_style]` from `model.encode_style(...)`.
        steps: number of ODE integration steps (PoC tests 8, 16, 32).
        solver: `"euler"` or `"heun"` (2nd-order midpoint/Heun).
        cfg_scale: classifier-free style guidance (`1.0` disables CFG).
        noise: optional explicit `[B, 1, H, W]` starting noise (for paired swap tests!).
        seed: optional deterministic RNG seed if `noise` is None.
        t_start: starting time (default `0.0`; pass small positive e.g. `0.01` to test
                 whether `t=0` supervision genuinely propagates into `t > 0`!).

    Returns:
        Calibrated ink density `[B, 1, H, W]` in `[0, 1]` (`0=bg, 1=full ink`).
    """
    was_training = model.training
    model.eval()
    try:
        bsz, _, h, w = target_canon.shape
        device = target_canon.device
        dtype = target_canon.dtype

        if noise is not None:
            x = noise.to(device=device, dtype=dtype).clone()
        else:
            gen = torch.Generator(device=device)
            if seed is not None:
                gen.manual_seed(int(seed))
            x = torch.randn((bsz, 1, h, w), device=device, dtype=dtype, generator=gen)

        use_s_cfg = abs(float(cfg_scale) - 1.0) > 1e-5
        use_c_cfg = abs(float(content_cfg_scale) - 1.0) > 1e-5
        null_tok, null_glob = model.null_style(bsz) if (use_s_cfg or use_c_cfg) else (None, None)
        null_can = torch.zeros_like(target_canon) if use_c_cfg else None

        def _vel(x_cur: torch.Tensor, t_scalar: float) -> torch.Tensor:
            t_vec = torch.full((bsz,), float(t_scalar), device=device, dtype=dtype)
            if not use_s_cfg and not use_c_cfg:
                return model.predict_velocity(x_cur, t_vec, target_canon, style_tokens, style_global)
            assert null_tok is not None and null_glob is not None
            if not use_c_cfg:
                x_cat = torch.cat([x_cur, x_cur], dim=0)
                t_cat = torch.cat([t_vec, t_vec], dim=0)
                c_cat = torch.cat([target_canon, target_canon], dim=0)
                st_cat = torch.cat([null_tok, style_tokens], dim=0)
                sg_cat = torch.cat([null_glob, style_global], dim=0)
                v_all = model.predict_velocity(x_cat, t_cat, c_cat, st_cat, sg_cat)
                v_uncond, v_cond = v_all[:bsz], v_all[bsz:]
                return v_uncond + float(cfg_scale) * (v_cond - v_uncond)
            # Dual Content + Style CFG (InstructPix2Pix decomposition):
            # v = v(0, 0) + s_c * (v(c, 0) - v(0, 0)) + s_s * (v(c, R) - v(c, 0))
            assert null_can is not None
            x_cat = torch.cat([x_cur, x_cur, x_cur], dim=0)
            t_cat = torch.cat([t_vec, t_vec, t_vec], dim=0)
            c_cat = torch.cat([null_can, target_canon, target_canon], dim=0)
            st_cat = torch.cat([null_tok, null_tok, style_tokens], dim=0)
            sg_cat = torch.cat([null_glob, null_glob, style_global], dim=0)
            v_all = model.predict_velocity(x_cat, t_cat, c_cat, st_cat, sg_cat)
            v_uu, v_cu, v_cs = v_all[:bsz], v_all[bsz : 2 * bsz], v_all[2 * bsz :]
            return v_uu + float(content_cfg_scale) * (v_cu - v_uu) + float(cfg_scale) * (v_cs - v_cu)

        n_steps = max(1, int(steps))
        us = torch.linspace(0.0, 1.0, n_steps + 1).tolist()
        shift = max(float(time_shift), 1.0)
        if shift > 1.0:
            ts_unit = [u / max(u + shift * (1.0 - u), 1e-6) for u in us]
        else:
            ts_unit = us
        t0_base = float(t_start)
        ts = [t0_base + (1.0 - t0_base) * tv for tv in ts_unit]

        for i in range(n_steps):
            t0 = ts[i]
            t1 = ts[i + 1]
            dt = t1 - t0
            v0 = _vel(x, t0)
            if solver == "heun" and i < n_steps - 1:
                x_pred = x + dt * v0
                v1 = _vel(x_pred, t1)
                x = x + 0.5 * dt * (v0 + v1)
            else:
                x = x + dt * v0

        density = model.flow_to_density(x)
        # Clean sub-threshold background noise strictly to 0.0
        density = torch.where(density < 0.02, torch.zeros_like(density), density)
        return density
    finally:
        if was_training:
            model.train()


@torch.no_grad()
def measure_time_sensitivity(
    model: InkFlowModel,
    target_canon: torch.Tensor,
    st_a: torch.Tensor,
    sg_a: torch.Tensor,
    st_b: torch.Tensor,
    sg_b: torch.Tensor,
    *,
    target_a: Optional[torch.Tensor] = None,
    target_b: Optional[torch.Tensor] = None,
    times: Sequence[float] = (0.0, 0.01, 0.05, 0.1, 0.25, 0.5),
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Probe whether writer-reference dependence at `t = 0` propagates smoothly into `t > 0`.

    Directly tests Round 2 Reviewer 3's theoretical falsification condition:
    if sensitivity drops to near zero for `t >= 0.01`, `t = 0` supervision failed to generalize
    across the continuous ODE flow.
    """
    was_training = model.training
    model.eval()
    try:
        bsz = target_canon.shape[0]
        device = target_canon.device
        dtype = target_canon.dtype
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))
        eps = torch.randn(target_canon.shape, device=device, dtype=dtype, generator=gen)

        true_diff_flat = None
        if target_a is not None and target_b is not None:
            xa = model.density_to_flow(target_a)
            xb = model.density_to_flow(target_b)
            true_diff_flat = (xb - xa).flatten(1)

        out: Dict[str, Dict[str, float]] = {}
        for t_val in times:
            t_vec = torch.full((bsz,), float(t_val), device=device, dtype=dtype)
            # Evaluate BOTH writers on the SAME neutral state x_probe = (1-t)*eps + t*canon_flow
            # so any velocity difference is 100% due to R_b vs R_a!
            c_flow = model.density_to_flow(target_canon)
            x_probe = (1.0 - float(t_val)) * eps + float(t_val) * c_flow
            va = model.predict_velocity(x_probe, t_vec, target_canon, st_a, sg_a)
            vb = model.predict_velocity(x_probe, t_vec, target_canon, st_b, sg_b)
            dv = (vb - va).flatten(1)
            entry = {
                "delta_v_rms": float(dv.pow(2).mean().sqrt().item()),
                "delta_v_l2": float(dv.norm(dim=-1).mean().item()),
            }
            if true_diff_flat is not None:
                cos = torch.nn.functional.cosine_similarity(dv, true_diff_flat, dim=-1).mean().item()
                entry["cos_to_true_diff"] = float(cos)
            out[f"t={t_val:.2f}"] = entry
        return out
    finally:
        if was_training:
            model.train()
