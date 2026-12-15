"""Hierarchical Personal Deformation Field with Geometric Projection P_G.

Implements the exact hierarchical MotorField composition:
    X_out = P_G( T_page o T_line o T_glyph o T_component o T_stroke(X) + delta_local )

Where:
- T_stroke: per-stroke affine/curvature modulation conditioned on writer's
  96-family Personal Motor Dictionary via cross-attention.
- T_component: radical / component-level translation & scale offsets.
- T_glyph: box mapping + Constraint-Response Policy delta_q (scale, aspect,
  slant, baseline offset, cell squeezing) + bounded glyph affine perturbation.
- T_line: smooth line-level baseline wobble & slope from multi-timescale state.
- T_page: subtle global page skew/drift.
- delta_local: bounded per-control-point neural residual displacement.
- P_G: exact geometric constraint projection preserving plot anchors
  (<= 0.05 tick, typically ~0.0), table cell boundaries, and 2D math relations
  (NUMERATOR_OF / DENOMINATOR_OF / ABOVE / BELOW / SCRIPT_OF).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from openwriting.contracts.document_graph import ConstraintFlag, DocumentGraph, EdgeType, NodeType
from openwriting.contracts.motor_ir import Operation, STROKE_DRAW_OPERATIONS
from openwriting.models.shared.stroke_bank import NUM_GESTURE_FAMILIES
from openwriting.models.shared.writer_conditioning import AdaLNModulation, WriterCondition
from openwriting.models.shared.writing_state import WritingPolicyOutput


@dataclass
class DeformationFieldConfig:
    """Configuration for HierarchicalDeformationField."""

    d_graph: int = 384
    d_cond: int = 512
    d_state: int = 384
    d_stroke: int = 512
    n_layers: int = 3
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.05

    @classmethod
    def from_preset(cls, preset: str = "full") -> "DeformationFieldConfig":
        if preset == "tiny":
            return cls(
                d_graph=128,
                d_cond=128,
                d_state=128,
                d_stroke=128,
                n_layers=2,
                n_heads=4,
                d_ff=256,
                dropout=0.0,
            )
        if preset == "medium":
            return cls(
                d_graph=256,
                d_cond=256,
                d_state=256,
                d_stroke=256,
                n_layers=3,
                n_heads=4,
                d_ff=768,
                dropout=0.05,
            )
        if preset == "full":
            return cls(
                d_graph=384,
                d_cond=512,
                d_state=384,
                d_stroke=512,
                n_layers=3,
                n_heads=8,
                d_ff=1024,
                dropout=0.05,
            )
        raise ValueError(f"Unknown DeformationFieldConfig preset: {preset!r}")


@dataclass
class DeformationOutput:
    """Deformed Bezier curves plus intermediate stroke context for DynamicsHead."""

    bezier_mm: torch.Tensor  # [S, 4, 2]
    stroke_features: torch.Tensor  # [S, d_stroke]
    delta_local: torch.Tensor  # [S, 4, 2]
    biometric_priors: Optional[Dict[str, torch.Tensor]] = None


class BiometricStyleBridge(nn.Module):
    """Explicit biometric-style decoder bridge from WriterPosterior to bounded geometric priors.

    Consumes ONLY ``WriterCondition`` tensors (``raw_rhythm [B, 32]``,
    ``raw_constraint_style [B, 32]``, ``epistemic_uncertainty [B, 1]``) and optional
    explicit measured biometric scalars from ``WriterPosterior.metadata``.
    NEVER imports ``openwriting.enrollment``.

    Decodes 6 physiological, topology-safe style priors:
    - ``slant_rad`` in ``[-0.22, 0.22]`` (guides glyph shear/slant)
    - ``aspect_sx``, ``aspect_sy`` (guides width/height aspect ratio in ``[0.86, 1.16]``)
    - ``scale_mult`` (guides glyph fill scale in ``[0.89, 1.12]``)
    - ``spacing_shift`` in ``[-0.08, 0.08]`` (guides inter-char spacing / horizontal fill)
    - ``baseline_slope`` in ``[-0.004, 0.004]`` (guides line-level baseline tilt)
    - ``neatness`` in ``[0.0, 1.0]`` (modulates baseline wobble & local jitter strictly <= 1.0x)
    """

    def __init__(self, hidden_dim: int = 128, rhythm_dim: int = 32, constraint_dim: int = 32) -> None:
        super().__init__()
        self.rhythm_dim = int(rhythm_dim)
        self.constraint_dim = int(constraint_dim)
        in_dim = self.rhythm_dim + self.constraint_dim
        h = max(32, int(hidden_dim))
        # Bias-free MLP guarantees exact-zero neural offset at zero population prior,
        # while tiny non-zero output std ensures both layers receive gradients on step 1
        # and Phase 1 checkpoints loaded with strict=False preserve their baseline quality.
        self.net = nn.Sequential(
            nn.Linear(in_dim, h, bias=False),
            nn.SiLU(),
            nn.Linear(h, 6, bias=False),
        )
        nn.init.normal_(self.net[0].weight, std=0.05)
        nn.init.normal_(self.net[2].weight, std=0.01)

    @staticmethod
    def _explicit_offsets(
        explicit: Optional[Dict[str, float]],
        ref_tensor: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Convert optional explicit measured biometric dictionary into bounded scalar tensors."""
        z = ref_tensor.new_zeros(())
        if not explicit:
            return z, z, z, z, z, z, ref_tensor.new_tensor(0.30)

        def _get_float(*keys: str) -> Optional[float]:
            for k in keys:
                val = explicit.get(k)
                if val is not None:
                    try:
                        f = float(val)
                        if math.isfinite(f):
                            return f
                    except (TypeError, ValueError):
                        continue
            return None

        # Optional evidence gate from EnrollmentPipeline biometrics (default 1.0 if omitted)
        ev_gate = _get_float("evidence_gate")
        g = max(0.0, min(1.0, ev_gate)) if ev_gate is not None else 1.0

        # 1. Slant angle (+ = right-leaning '/' in +Y-down coordinates).
        # Note: in _apply_2d_affine (`xs = x * sx + rel_y * shear`, +Y down where top has rel_y < 0),
        # right-leaning '/' shifts top RIGHT (+x) via NEGATIVE shear = -tan(slant_rad)!
        slant_rad = _get_float("slant_rad")
        if slant_rad is None:
            slant_deg = _get_float("slant_deg", "slant_angle_deg")
            if slant_deg is not None:
                slant_rad = math.radians(slant_deg)
        if slant_rad is not None:
            shear_val = max(-0.22, min(0.22, -math.tan(max(-0.40, min(0.40, slant_rad))) * g))
            exp_slant = ref_tensor.new_tensor(shear_val)
        else:
            exp_slant = z

        # 2. Aspect ratio (log(width / height))
        log_aspect = _get_float("log_aspect")
        if log_aspect is None:
            ar_wh = _get_float("aspect_ratio", "width_height_ratio", "char_aspect_ratio")
            if ar_wh is not None and ar_wh > 0.0:
                log_aspect = math.log(max(0.65, min(1.55, ar_wh)))
            else:
                ar_hw = _get_float("height_width_ratio", "char_hw_ratio")
                if ar_hw is not None and ar_hw > 0.0:
                    log_aspect = -math.log(max(0.65, min(1.55, ar_hw)))
        exp_log_aspect = (
            ref_tensor.new_tensor(max(-0.14, min(0.14, log_aspect * g)))
            if log_aspect is not None
            else z
        )

        # 3. Glyph fill scale
        log_scale = _get_float("log_scale")
        if log_scale is None:
            sc = _get_float("scale", "height_scale", "char_scale")
            if sc is not None and sc > 0.0:
                log_scale = math.log(max(0.80, min(1.25, sc)))
        exp_log_scale = (
            ref_tensor.new_tensor(max(-0.10, min(0.10, log_scale * g)))
            if log_scale is not None
            else z
        )

        # 4. Inter-character spacing shift in [-0.08, 0.08] & direct target spacing ratio (neutral 0.30)
        sp_ratio = _get_float("spacing_ratio", "inter_char_spacing_ratio")
        sp_shift = _get_float("spacing_shift")
        if sp_shift is None and sp_ratio is not None:
            sp_shift = (sp_ratio - 0.30) * 0.16
        exp_spacing = (
            ref_tensor.new_tensor(max(-0.08, min(0.08, sp_shift * g)))
            if sp_shift is not None
            else z
        )
        if sp_ratio is not None:
            clamped_r = max(0.05, min(0.90, sp_ratio))
            exp_target_sp_ratio = ref_tensor.new_tensor(0.30 + (clamped_r - 0.30) * g)
        else:
            exp_target_sp_ratio = ref_tensor.new_tensor(0.30)

        # 5. Line baseline slope (dy/dx in mm/mm, + = downward right in +Y down)
        b_slope = _get_float("baseline_slope", "line_baseline_slope")
        if b_slope is None:
            b_slope_deg = _get_float("baseline_slope_deg")
            if b_slope_deg is not None:
                # Dampen gently to ~0.35x so full 160mm lines tilt naturally without colliding
                b_slope = 0.35 * math.tan(math.radians(max(-12.0, min(12.0, b_slope_deg))))
        exp_slope = (
            ref_tensor.new_tensor(max(-0.015, min(0.015, b_slope * g)))
            if b_slope is not None
            else z
        )

        # 6. Neatness / regularity index in [0, 1] -> logit offset around 0.5
        neat = _get_float("neatness_index", "neatness", "regularity")
        if neat is not None:
            neat_clamped = max(0.0, min(1.0, neat))
            exp_neat_logit = ref_tensor.new_tensor(3.0 * (neat_clamped - 0.5) * g)
        else:
            exp_neat_logit = z

        return exp_slant, exp_log_aspect, exp_log_scale, exp_spacing, exp_slope, exp_neat_logit, exp_target_sp_ratio

    _BIOMETRIC_SLOT_OFFSET = 24
    # Inverts Enrollment's constraint_style[:, 24:32] permutation [2, 1, 6, 3, 4, 7, 0, 5]
    # back to canonical rhythm[:, 24:32] order:
    # [slant_deg/15, log(aspect), (spacing-0.30)/0.30, baseline_slope_deg/10,
    #  baseline_jitter/0.15, (swr-0.06)/0.04, 2*neatness-1, size_cv/0.25]
    _CSTYLE_TO_RHYTHM_PERM = (6, 1, 0, 3, 4, 7, 2, 5)

    @classmethod
    def _calibrated_tensor_slot_offsets(
        cls,
        raw_rhythm: torch.Tensor,
        raw_cstyle: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Differentiably decode calibrated biometric slots from rhythm/constraint_style [:, 24:32].

        Activates smoothly via cosine agreement between ``raw_rhythm[:, 24:32]`` and the
        unpermuted ``raw_constraint_style[:, 24:32]`` so enrolled posteriors decode accurately
        even when ``metadata`` is stripped, while staying silent on uncorrelated noise or zero priors.
        """
        off = cls._BIOMETRIC_SLOT_OFFSET
        if raw_rhythm.shape[-1] < off + 8 or raw_cstyle.shape[-1] < off + 8:
            z = raw_rhythm.new_zeros(())
            return z, z, z, z, z, z, raw_rhythm.new_tensor(0.30)

        r_bio = raw_rhythm[0, off : off + 8]  # [8]
        perm = torch.tensor(cls._CSTYLE_TO_RHYTHM_PERM, device=raw_cstyle.device, dtype=torch.long)
        c_bio = raw_cstyle[0, off : off + 8].index_select(0, perm)  # [8]

        norm_r = torch.sqrt((r_bio * r_bio).sum() + 1e-12)
        norm_c = torch.sqrt((c_bio * c_bio).sum() + 1e-12)
        cos = (r_bio * c_bio).sum() / (norm_r * norm_c + 1e-6)
        has_mag = torch.sigmoid(10.0 * (torch.minimum(norm_r, norm_c) - 0.04))
        slot_agree = torch.sigmoid(8.0 * (cos - 0.55)) * has_mag

        s = 0.5 * (r_bio + c_bio)  # [8]
        slant_rad = (s[0] * (15.0 * math.pi / 180.0)).clamp(-0.40, 0.40)
        slot_shear = (-torch.tan(slant_rad)).clamp(-0.22, 0.22) * slot_agree
        slot_log_aspect = s[1].clamp(-0.14, 0.14) * slot_agree
        slot_log_scale = (0.04 * s[5].clamp(-1.5, 1.5)).clamp(-0.06, 0.06) * slot_agree
        slot_spacing = (s[2] * 0.30 * 0.16).clamp(-0.08, 0.08) * slot_agree
        slot_target_sp_ratio = (0.30 + (s[2] * 0.30).clamp(-0.25, 0.60) * slot_agree).clamp(0.05, 0.90)
        slope_rad = (s[3] * (10.0 * math.pi / 180.0)).clamp(-0.22, 0.22)
        slot_slope = (0.35 * torch.tan(slope_rad)).clamp(-0.015, 0.015) * slot_agree
        slot_neat_logit = (1.5 * s[6]).clamp(-2.0, 2.0) * slot_agree
        return (
            slot_shear,
            slot_log_aspect,
            slot_log_scale,
            slot_spacing,
            slot_slope,
            slot_neat_logit,
            slot_target_sp_ratio,
        )

    def forward(
        self,
        writer_cond: WriterCondition,
        explicit_biometrics: Optional[Dict[str, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Decode bounded biometric style priors from WriterCondition + optional explicit measurements."""
        raw_r = writer_cond.raw_rhythm[:1]
        raw_c = writer_cond.raw_constraint_style[:1]
        raw_in = torch.cat([raw_r, raw_c], dim=-1)
        conf = (1.0 - writer_cond.epistemic_uncertainty[0, 0]).clamp(0.15, 1.0)
        raw_out = self.net(raw_in)[0]  # [6]

        if explicit_biometrics:
            (
                exp_slant,
                exp_log_aspect,
                exp_log_scale,
                exp_spacing,
                exp_slope,
                exp_neat_logit,
                exp_target_sp_ratio,
            ) = self._explicit_offsets(explicit_biometrics, raw_out)
        else:
            (
                exp_slant,
                exp_log_aspect,
                exp_log_scale,
                exp_spacing,
                exp_slope,
                exp_neat_logit,
                exp_target_sp_ratio,
            ) = self._calibrated_tensor_slot_offsets(raw_r, raw_c)

        slant_rad = (0.18 * conf * torch.tanh(raw_out[0]) + exp_slant).clamp(-0.22, 0.22)
        log_aspect = (0.12 * conf * torch.tanh(raw_out[1]) + exp_log_aspect).clamp(-0.14, 0.14)
        log_scale = (0.09 * conf * torch.tanh(raw_out[2]) + exp_log_scale).clamp(-0.10, 0.10)
        spacing_shift = (0.07 * conf * torch.tanh(raw_out[3]) + exp_spacing).clamp(-0.08, 0.08)
        baseline_slope = (0.004 * conf * torch.tanh(raw_out[4]) + exp_slope).clamp(-0.015, 0.015)
        neatness = torch.sigmoid(1.5 * conf * torch.tanh(raw_out[5]) + exp_neat_logit)
        target_spacing_ratio = (exp_target_sp_ratio + 0.12 * conf * torch.tanh(raw_out[3])).clamp(0.05, 0.90)

        return {
            "slant_rad": slant_rad,
            "aspect_sx": torch.exp(0.5 * log_aspect),
            "aspect_sy": torch.exp(-0.5 * log_aspect),
            "scale_mult": torch.exp(log_scale),
            "spacing_shift": spacing_shift,
            "target_spacing_ratio": target_spacing_ratio,
            "baseline_slope": baseline_slope,
            "neatness": neatness,
        }


class _StrokeDeformBlock(nn.Module):
    """Stroke transformer block with AdaLN(writer+state) and cross-attn to 96 gesture families."""

    def __init__(
        self,
        d_stroke: int,
        d_cond: int,
        d_adaln: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.adaln1 = AdaLNModulation(d_stroke, d_adaln)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_stroke,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.cross_norm = nn.LayerNorm(d_stroke)
        self.gesture_kv = nn.Linear(d_cond, d_stroke)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_stroke,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.adaln2 = AdaLNModulation(d_stroke, d_adaln)
        self.ffn = nn.Sequential(
            nn.Linear(d_stroke, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_stroke),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        gesture_tokens: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x: [1, S, d_stroke], cond: [1, S, d_adaln], gesture_tokens: [1, 96, d_cond]
        h, gate1 = self.adaln1(x, cond)
        sa_out, _ = self.self_attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + (1.0 + gate1) * sa_out

        kv = self.gesture_kv(gesture_tokens)
        ca_out, _ = self.cross_attn(self.cross_norm(x), kv, kv, need_weights=False)
        x = x + ca_out

        h2, gate2 = self.adaln2(x, cond)
        x = x + (1.0 + gate2) * self.ffn(h2)
        return x


def _apply_2d_affine(
    pts: torch.Tensor,
    center: torch.Tensor,
    sx: torch.Tensor,
    sy: torch.Tensor,
    rot_rad: torch.Tensor,
    shear: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
) -> torch.Tensor:
    """Apply bounded 2D affine transform around `center` to points `[S, 4, 2]`."""
    rel = pts - center  # [S, 4, 2]
    x = rel[..., 0]
    y = rel[..., 1]

    # Scale & horizontal slant/shear
    xs = x * sx.unsqueeze(-1) + y * shear.unsqueeze(-1)
    ys = y * sy.unsqueeze(-1)

    c = torch.cos(rot_rad).unsqueeze(-1)
    s = torch.sin(rot_rad).unsqueeze(-1)
    xr = c * xs - s * ys
    yr = s * xs + c * ys

    out_x = xr + center[..., 0] + tx.unsqueeze(-1)
    out_y = yr + center[..., 1] + ty.unsqueeze(-1)
    return torch.stack([out_x, out_y], dim=-1)


class HierarchicalDeformationField(nn.Module):
    """Hierarchical deformation field T_page o T_line o T_glyph o T_component o T_stroke + delta_local + P_G."""

    def __init__(self, config: Optional[DeformationFieldConfig] = None) -> None:
        super().__init__()
        self.config = config or DeformationFieldConfig.from_preset("full")
        d = self.config.d_stroke
        d_adaln = self.config.d_cond + self.config.d_state

        self.op_emb = nn.Embedding(8, 32)
        self.gesture_emb = nn.Embedding(NUM_GESTURE_FAMILIES, 64)
        self.component_emb = nn.Embedding(16, 32)

        # Stroke geometric features: 8 control coords + 8 chord/bend/span stats = 16
        in_dim = 16 + 32 + 64 + 32 + self.config.d_graph + self.config.d_state + 8
        self.stroke_in_proj = nn.Sequential(
            nn.Linear(in_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        self.blocks = nn.ModuleList(
            [
                _StrokeDeformBlock(
                    d_stroke=d,
                    d_cond=self.config.d_cond,
                    d_adaln=d_adaln,
                    n_heads=self.config.n_heads,
                    d_ff=self.config.d_ff,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)

        # 1. T_stroke head: (dsx, dsy, drot, dshear, dtx, dty) per stroke
        self.t_stroke_head = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, 6),
        )
        # 2. T_component head: (dsx, dsy, dtx, dty) per component
        self.t_comp_head = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )
        # 3. T_glyph head: (dsx, dsy, drot, dshear, dtx, dty) per node
        self.t_glyph_head = nn.Sequential(
            nn.Linear(self.config.d_graph + self.config.d_state + self.config.d_cond, d),
            nn.SiLU(),
            nn.Linear(d, 6),
        )
        # 4. T_line head: (slope, wave_amp, wave_phase, y_shift) per node from writing state
        self.t_line_head = nn.Sequential(
            nn.Linear(self.config.d_state + self.config.d_cond, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )
        # 5. T_page head: (rot_page, scale_page, drift_x, drift_y)
        self.t_page_head = nn.Sequential(
            nn.Linear(self.config.d_cond, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 4),
        )
        # 6. delta_local head: [4, 2] = 8 bounded residual displacements
        self.delta_local_head = nn.Sequential(
            nn.Linear(d + self.config.d_state, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 8),
        )
        # 7. Explicit biometric-style decoder bridge (WriterPosterior rhythm/constraint -> layout/slant/aspect/neatness)
        self.biometric_bridge = BiometricStyleBridge(hidden_dim=min(128, max(64, d // 2)))
        # 8. Stroke-count-aware natural sizing head (simple low-stroke chars smaller than dense Hanzi)
        self.complexity_scale_head = nn.Sequential(
            nn.Linear(4 + self.config.d_cond, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        nn.init.normal_(self.complexity_scale_head[-1].weight, std=0.01)
        nn.init.zeros_(self.complexity_scale_head[-1].bias)

        # Small residual initialization so untrained model already produces clean legible strokes
        for head in (
            self.t_stroke_head[-1],
            self.t_comp_head[-1],
            self.t_glyph_head[-1],
            self.t_line_head[-1],
            self.t_page_head[-1],
            self.delta_local_head[-1],
        ):
            nn.init.normal_(head.weight, std=0.04)
            nn.init.zeros_(head.bias)

    @staticmethod
    def _stroke_geom_features(bezier: torch.Tensor, is_mm_space: torch.Tensor) -> torch.Tensor:
        """Compute scale-normalized 16-dim stroke features `[S, 16]`."""
        # Normalize mm-space strokes locally to [0, 1] for stable neural features
        p_min = bezier.amin(dim=1, keepdim=True)
        p_max = bezier.amax(dim=1, keepdim=True)
        span = (p_max - p_min).clamp_min(1e-3)
        norm_local = (bezier - p_min) / span
        bez_feat = torch.where(is_mm_space.view(-1, 1, 1), norm_local, bezier)

        p0 = bez_feat[:, 0, :]
        p1 = bez_feat[:, 1, :]
        p2 = bez_feat[:, 2, :]
        p3 = bez_feat[:, 3, :]
        chord = p3 - p0
        chord_len = torch.norm(chord, dim=-1, keepdim=True)
        mid = 0.5 * (p0 + p3)
        bend = 0.5 * (p1 + p2) - mid
        t_start = p1 - p0
        t_end = p3 - p2
        stats = torch.cat([chord, chord_len, bend, t_start, t_end[:, :1]], dim=-1)  # [S, 8]
        return torch.cat([bez_feat.reshape(-1, 8), stats], dim=-1)

    @staticmethod
    def _compute_per_segment_stroke_counts(
        seg_node_idx: torch.Tensor,
        stroke_id: Optional[torch.Tensor],
        operation: torch.Tensor,
    ) -> torch.Tensor:
        """Return float tensor `[S]` giving distinct contact stroke count of each segment's glyph node."""
        n_seg = seg_node_idx.shape[0]
        device = seg_node_idx.device
        is_draw = (operation != int(Operation.LIFT)) & (operation != int(Operation.AIR_MOVE))
        if stroke_id is None:
            # Fallback: count draw segments per node
            uniq_n, inv_n = torch.unique(seg_node_idx, return_inverse=True)
            cnt = torch.zeros((uniq_n.shape[0],), device=device, dtype=torch.float32)
            cnt.index_add_(0, inv_n, is_draw.to(torch.float32))
            return cnt[inv_n].clamp_min(1.0)

        # Count unique (node_id, stroke_id) pairs belonging to each node_id
        st_key = seg_node_idx * 4096 + (stroke_id.clamp(min=0) % 4096)
        uniq_st, _ = torch.unique(st_key, return_inverse=True)
        uniq_st_nodes = torch.div(uniq_st, 4096, rounding_mode="floor")
        uniq_n, inv_n = torch.unique(seg_node_idx, return_inverse=True)
        # Map each unique stroke's node_id to its index in uniq_n via searchsorted
        n_idx = torch.searchsorted(uniq_n, uniq_st_nodes)
        stroke_cnt = torch.zeros((uniq_n.shape[0],), device=device, dtype=torch.float32)
        stroke_cnt.index_add_(0, n_idx, torch.ones_like(n_idx, dtype=torch.float32))
        return stroke_cnt[inv_n].clamp_min(1.0)

    @staticmethod
    def _compute_prose_line_spacing_layout(
        seg_node_idx: torch.Tensor,
        node_boxes_mm: torch.Tensor,
        node_types: torch.Tensor,
        graph: Optional[DocumentGraph],
        target_spacing_ratio: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, float]]:
        """Transfer user's measured inter-char spacing ratio onto pure-prose LINE layouts safely.

        Expands airy writers' inter-char gaps cleanly within available horizontal slack
        (strictly enforcing page right margin ``<= 196.0 mm`` and zero effect on table cells,
        math subtrees, plots, or ``LOCK_BOX`` nodes), plus gentle complementary horizontal fill
        adjustment when full-width lines are margin-limited.

        Returns `(seg_tx_mm [S], seg_fill_sx [S], node_x_shifts_mm: dict[int, float])`.
        """
        n_nodes = int(node_boxes_mm.shape[1])
        zero_tx = torch.zeros((seg_node_idx.shape[0],), device=device, dtype=dtype)
        ones_sx = torch.ones((seg_node_idx.shape[0],), device=device, dtype=dtype)
        if graph is None or seg_node_idx.shape[0] == 0:
            return zero_tx, ones_sx, {}

        # Determine safe page right margin (<= 196.0 mm for A4)
        page_right = 196.0
        for pid in range(graph.num_nodes):
            if int(graph.node_type[pid]) == int(NodeType.PAGE):
                pw = float(graph.box_xyxy_mm[pid, 2])
                if pw > 40.0:
                    page_right = min(pw - 14.0, 196.0)
                break

        forbidden_anc = {
            int(NodeType.TABLE),
            int(NodeType.CELL),
            int(NodeType.FORMULA),
            int(NodeType.FRACTION),
            int(NodeType.ROOT),
            int(NodeType.SUPERSCRIPT),
            int(NodeType.SUBSCRIPT),
            int(NodeType.MATRIX),
            int(NodeType.PLOT),
            int(NodeType.AXIS),
            int(NodeType.CURVE),
            int(NodeType.CORRECTION),
        }
        boxes_np = node_boxes_mm[0].detach().float().cpu().numpy()
        present_nodes = sorted(set(seg_node_idx.detach().cpu().tolist()))
        prose_lines: Dict[int, List[int]] = {}
        for nid in present_nodes:
            if nid < 0 or nid >= graph.num_nodes:
                continue
            if int(graph.node_type[nid]) != int(NodeType.GLYPH):
                continue
            flags = int(graph.constraints[nid])
            if flags & (
                int(ConstraintFlag.LOCK_BOX)
                | int(ConstraintFlag.TEMPLATE_LOCKED)
                | int(ConstraintFlag.PRESERVE_NUMERIC)
            ):
                continue
            parent_line = -1
            blocked = False
            cur = int(graph.parent_id[nid])
            seen = set()
            while 0 <= cur < graph.num_nodes and cur not in seen:
                seen.add(cur)
                ct = int(graph.node_type[cur])
                if ct == int(NodeType.LINE) and parent_line < 0:
                    parent_line = cur
                if ct in forbidden_anc:
                    blocked = True
                    break
                cur = int(graph.parent_id[cur])
            if not blocked and parent_line >= 0:
                prose_lines.setdefault(parent_line, []).append(nid)

        if not prose_lines:
            return zero_tx, ones_sx, {}

        # Collect all leaf/subtree obstacle boxes (e.g. inline FORMULA/math/symbol/table/plot/locked
        # nodes) so prose spacing shifts NEVER push a glyph into an adjacent non-prose element!
        obstacle_types = {
            int(NodeType.GLYPH),
            int(NodeType.FORMULA),
            int(NodeType.FRACTION),
            int(NodeType.ROOT),
            int(NodeType.SUPERSCRIPT),
            int(NodeType.SUBSCRIPT),
            int(NodeType.MATRIX),
            int(NodeType.TABLE),
            int(NodeType.CELL),
            int(NodeType.PLOT),
            int(NodeType.AXIS),
            int(NodeType.CURVE),
            int(NodeType.MARKER),
            int(NodeType.TICK),
            int(NodeType.CORRECTION),
        }
        all_obstacles: List[Tuple[int, float, float, float, float]] = []
        for oid in range(graph.num_nodes):
            if int(graph.node_type[oid]) in obstacle_types:
                ob = graph.box_xyxy_mm[oid]
                all_obstacles.append((oid, float(ob[0]), float(ob[1]), float(ob[2]), float(ob[3])))

        node_tx = torch.zeros((n_nodes,), device=device, dtype=dtype)
        node_sx = torch.ones((n_nodes,), device=device, dtype=dtype)
        node_shifts_dict: Dict[int, float] = {}

        for line_id, nids in prose_lines.items():
            if len(nids) < 2:
                continue
            nids_sorted = sorted(nids, key=lambda i: (float(boxes_np[i, 0]), i))
            prose_set = set(nids_sorted)
            ws = np.array([max(float(boxes_np[i, 2] - boxes_np[i, 0]), 1.0) for i in nids_sorted], dtype=np.float32)
            med_w = float(np.median(ws))
            gaps = np.array(
                [float(boxes_np[nids_sorted[k + 1], 0] - boxes_np[nids_sorted[k], 2]) for k in range(len(nids_sorted) - 1)],
                dtype=np.float32,
            )
            med_gap = float(np.median(gaps))
            compiled_ratio = med_gap / max(med_w, 1.0)

            # Differentiable ratio delta relative to neutral 0.30 + compiled layout gap
            # Only apply meaningful expansion/compression when target diverges from compiled pitch
            raw_delta_t = (target_spacing_ratio - compiled_ratio).clamp(-0.18, 0.45) * 0.72
            delta_f = float(raw_delta_t.detach().item())
            m = len(nids_sorted)
            run_x0 = float(min(boxes_np[i, 0] for i in nids_sorted))
            run_y0 = float(min(boxes_np[i, 1] for i in nids_sorted))
            rightmost_x1 = float(max(boxes_np[i, 2] for i in nids_sorted))
            run_y1 = float(max(boxes_np[i, 3] for i in nids_sorted))
            run_h = max(run_y1 - run_y0, 1.0)

            line_right_lim = min(page_right, max(float(boxes_np[line_id, 2]), rightmost_x1))
            min_obstacle_gap = max(1.1, 0.18 * med_w)
            min_intra_gap = max(0.45, 0.08 * med_w)

            # Identify same-row obstacles outside this prose run (e.g. inline FORMULA `μ=0.002` after `实测环境参数：`)
            row_obstacles: List[Tuple[float, float]] = []
            for oid, ox0, oy0, ox1, oy1 in all_obstacles:
                if oid in prose_set:
                    continue
                y_ov = min(oy1, run_y1) - max(oy0, run_y0)
                if y_ov > 0.25 * run_h and ox0 >= run_x0 + 0.5:
                    row_obstacles.append((ox0, ox1))

            if delta_f > 0.01:
                # Airy writer: expand pitch cleanly inside available slack (<= 196.0 mm!)
                # Strict non-overlapping right-edge guard against page/line margin AND every
                # same-row non-prose obstacle (adjacent math/symbol/Greek/table/plot nodes).
                slack_mm = max(0.0, line_right_lim - rightmost_x1 - 0.5)
                max_step_mm = slack_mm / float(max(m - 1, 1))
                for pos_i, nid in enumerate(nids_sorted):
                    if pos_i == 0:
                        continue
                    gx1 = float(boxes_np[nid, 2])
                    # Guard against right boundary
                    max_step_mm = min(max_step_mm, max(0.0, (line_right_lim - 0.5 - gx1) / float(pos_i)))
                    # Guard against every same-row obstacle located to the right of this glyph
                    for ox0, _ in row_obstacles:
                        if ox0 >= gx1 - 0.5:
                            avail = max(0.0, ox0 - min_obstacle_gap - gx1)
                            max_step_mm = min(max_step_mm, avail / float(pos_i))

                desired_step_t = (raw_delta_t * med_w).clamp(0.0, max(0.0, max_step_mm))
                achieved_ratio = float(desired_step_t.detach().item()) / max(med_w, 1.0)
                # Complementary crisp horizontal fill breathing room when line is margin-limited
                fill_sx_t = torch.exp(-0.30 * (raw_delta_t - achieved_ratio).clamp(0.0, 0.45)).clamp(0.84, 1.0)
                for pos_i, nid in enumerate(nids_sorted):
                    shift_t = float(pos_i) * desired_step_t
                    node_tx[nid] = shift_t
                    node_sx[nid] = fill_sx_t
                    node_shifts_dict[nid] = float(shift_t.detach().item())
            elif delta_f < -0.02 and med_gap > min_intra_gap:
                # Tight writer: gently pull glyphs closer with strict non-overlapping right-edge guard
                # guaranteeing shifted_x1_k + min_intra_gap <= shifted_x0_{k+1} for EVERY adjacent pair!
                min_gap_in_line = float(np.min(gaps))
                max_pull_mm = min(0.28 * med_gap, 0.14 * med_w, max(0.0, min_gap_in_line - min_intra_gap))
                if max_pull_mm > 1e-4:
                    desired_step_t = (raw_delta_t * med_w).clamp(-max_pull_mm, 0.0)
                    for pos_i, nid in enumerate(nids_sorted):
                        shift_t = float(pos_i) * desired_step_t
                        node_tx[nid] = shift_t
                        node_shifts_dict[nid] = float(shift_t.detach().item())

        return node_tx[seg_node_idx], node_sx[seg_node_idx], node_shifts_dict

    @staticmethod
    def _compute_ar1_line_rhythm(
        seg_node_idx: torch.Tensor,
        node_boxes_mm: torch.Tensor,
        node_types: torch.Tensor,
        graph: Optional[DocumentGraph],
        generator: Optional[torch.Generator],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate deterministic AR(1) correlated pink-noise line rhythm walks per glyph node.

        Returns 6 per-segment tensors `[S]`:
        `(ar_base, ar_slant, ar_scale, ar_space, body_damp, prose_only_damp)`.
        Locked boxes, plot elements, and non-glyph anchors receive strict 0.0;
        table cells / math subtrees are heavily damped (0.20x) to preserve 9/9 invariants.
        """
        n_nodes = int(node_boxes_mm.shape[1])
        boxes_np = node_boxes_mm[0].detach().float().cpu().numpy()
        types_np = node_types[0].detach().cpu().numpy()

        # Identify prose vs math/table/locked nodes
        body_damp_n = np.ones((n_nodes,), dtype=np.float32)
        prose_only_n = np.ones((n_nodes,), dtype=np.float32)
        line_groups: Dict[int, List[Tuple[float, int]]] = {}

        math_table_types = {
            int(NodeType.TABLE),
            int(NodeType.CELL),
            int(NodeType.FORMULA),
            int(NodeType.FRACTION),
            int(NodeType.ROOT),
            int(NodeType.SUPERSCRIPT),
            int(NodeType.SUBSCRIPT),
            int(NodeType.MATRIX),
        }
        anchor_types = {
            int(NodeType.CURVE),
            int(NodeType.MARKER),
            int(NodeType.TICK),
            int(NodeType.AXIS),
            int(NodeType.RULE),
            int(NodeType.CORRECTION),
        }

        present_nodes = sorted(set(seg_node_idx.detach().cpu().tolist()))
        for nid in present_nodes:
            if nid < 0 or nid >= n_nodes:
                continue
            nt = int(types_np[nid])
            if nt in anchor_types:
                body_damp_n[nid] = 0.0
                prose_only_n[nid] = 0.0
                continue
            is_locked = False
            in_constrained = False
            line_key = int(round(0.5 * float(boxes_np[nid, 1] + boxes_np[nid, 3]) / 8.0)) - 10000
            if graph is not None and 0 <= nid < graph.num_nodes:
                flags = int(graph.constraints[nid])
                if flags & (int(ConstraintFlag.LOCK_BOX) | int(ConstraintFlag.TEMPLATE_LOCKED)):
                    is_locked = True
                if flags & int(ConstraintFlag.PRESERVE_NUMERIC):
                    in_constrained = True
                cur = int(graph.parent_id[nid])
                seen = set()
                while 0 <= cur < graph.num_nodes and cur not in seen:
                    seen.add(cur)
                    ct = int(graph.node_type[cur])
                    if ct == int(NodeType.LINE) and line_key < 0:
                        line_key = cur
                    if ct in math_table_types:
                        in_constrained = True
                    cur = int(graph.parent_id[cur])

            if is_locked:
                body_damp_n[nid] = 0.0
                prose_only_n[nid] = 0.0
            elif in_constrained:
                body_damp_n[nid] = 0.20
                prose_only_n[nid] = 0.0
            cx = 0.5 * float(boxes_np[nid, 0] + boxes_np[nid, 2])
            line_groups.setdefault(line_key, []).append((cx, nid))

        ar_base_n = torch.zeros((n_nodes,), device=device, dtype=dtype)
        ar_slant_n = torch.zeros((n_nodes,), device=device, dtype=dtype)
        ar_scale_n = torch.zeros((n_nodes,), device=device, dtype=dtype)
        ar_space_n = torch.zeros((n_nodes,), device=device, dtype=dtype)

        # Deterministic fallback generator if caller omitted one
        if generator is None:
            gen_local = torch.Generator(device=device if device.type == "cuda" else "cpu")
            gen_local.manual_seed(202607)
        else:
            gen_local = generator
        gen_dev = gen_local.device

        rho = 0.72
        innov = math.sqrt(1.0 - rho * rho)
        for line_key in sorted(line_groups.keys()):
            items = sorted(line_groups[line_key], key=lambda pair: (pair[0], pair[1]))
            m = len(items)
            if m == 0:
                continue
            eps = torch.randn((m, 4), generator=gen_local, device=gen_dev, dtype=torch.float32).to(
                device=device, dtype=dtype
            )
            walk = torch.zeros((m, 4), device=device, dtype=dtype)
            prev = eps[0]
            walk[0] = prev
            for t in range(1, m):
                prev = rho * prev + innov * eps[t]
                walk[t] = prev
            # Center baseline & spacing walks per line when >= 3 glyphs so lines stay balanced
            if m >= 3:
                walk[:, 0] = walk[:, 0] - walk[:, 0].mean()
                walk[:, 3] = walk[:, 3] - walk[:, 3].mean()
            walk = torch.tanh(walk * 0.85)
            nids_t = torch.tensor([nid for _, nid in items], device=device, dtype=torch.long)
            ar_base_n[nids_t] = walk[:, 0]
            ar_slant_n[nids_t] = walk[:, 1]
            ar_scale_n[nids_t] = walk[:, 2]
            ar_space_n[nids_t] = walk[:, 3]

        body_t = torch.from_numpy(body_damp_n).to(device=device, dtype=dtype)[seg_node_idx]
        prose_t = torch.from_numpy(prose_only_n).to(device=device, dtype=dtype)[seg_node_idx]
        return (
            ar_base_n[seg_node_idx],
            ar_slant_n[seg_node_idx],
            ar_scale_n[seg_node_idx],
            ar_space_n[seg_node_idx],
            body_t,
            prose_t,
        )

    def forward(
        self,
        *,
        canon_bezier: torch.Tensor,  # [S, 4, 2]
        operation: torch.Tensor,  # [S] long
        component_id: torch.Tensor,  # [S] long
        gesture_family: torch.Tensor,  # [S] long
        seg_node_idx: torch.Tensor,  # [S] long (index into graph nodes 0..N-1)
        is_mm_space: torch.Tensor,  # [S] bool
        stroke_id: Optional[torch.Tensor] = None,  # [S] long (coherent stroke grouping)
        node_emb: torch.Tensor,  # [1, N, d_graph]
        state_seq: torch.Tensor,  # [1, N, d_state]
        policy: WritingPolicyOutput,
        writer_cond: WriterCondition,
        node_boxes_mm: torch.Tensor,  # [1, N, 4]
        node_types: torch.Tensor,  # [1, N] long
        imperfections: Optional[Dict[str, float]] = None,
        graph: Optional[DocumentGraph] = None,
        pinned_anchors: Optional[List[Tuple[int, int, Tuple[float, float]]]] = None,
        project_constraints: bool = True,
        biometric_priors: Optional[Dict[str, float]] = None,
        casualness: float = 1.0,
        generator: Optional[torch.Generator] = None,
    ) -> DeformationOutput:
        """Apply smooth, stroke-coherent hierarchical deformation + geometric projection P_G."""
        n_seg = canon_bezier.shape[0]
        if n_seg == 0:
            return DeformationOutput(
                bezier_mm=canon_bezier,
                stroke_features=canon_bezier.new_zeros((0, self.config.d_stroke)),
                delta_local=canon_bezier,
                biometric_priors=None,
            )

        imp = imperfections or {}
        baseline_wobble = float(imp.get("baseline_wobble", 0.15))
        raw_casual = (
            float(imp["casualness"])
            if (casualness == 1.0 and "casualness" in imp)
            else float(casualness)
        )
        eff_casual = max(0.0, min(2.0, raw_casual))

        # Decode writer-level biometric priors (slant, aspect, scale, spacing, baseline slope, neatness)
        bio = self.biometric_bridge(writer_cond, explicit_biometrics=biometric_priors)
        # Higher neatness smoothly damps wobble & stroke jitter while strictly preserving <= 1.0x bounds!
        bio_jitter = (1.0 - 0.35 * bio["neatness"]).clamp(0.65, 1.0)
        bio_wobble = (1.40 - 0.80 * bio["neatness"]).clamp(0.60, 1.40)

        # Gather per-segment node context
        n_emb = node_emb[0, seg_node_idx]  # [S, d_graph]
        h_seg = state_seq[0, seg_node_idx]  # [S, d_state]
        box_seg = node_boxes_mm[0, seg_node_idx]  # [S, 4]
        nt_seg = node_types[0, seg_node_idx]  # [S]

        pol_vec = torch.stack(
            [
                policy.scale_x[0, seg_node_idx],
                policy.scale_y[0, seg_node_idx],
                policy.aspect_squeeze[0, seg_node_idx],
                policy.spacing_scale[0, seg_node_idx],
                policy.slant_rad[0, seg_node_idx],
                policy.baseline_offset_mm[0, seg_node_idx],
                policy.join_tendency[0, seg_node_idx],
                policy.speed_scale[0, seg_node_idx],
            ],
            dim=-1,
        )

        # Build stroke tokens and run Stroke Transformer with gesture cross-attention
        geom_f = self._stroke_geom_features(canon_bezier, is_mm_space)
        tok_in = torch.cat(
            [
                geom_f,
                self.op_emb(operation.clamp(0, 7)),
                self.gesture_emb(gesture_family.clamp(0, NUM_GESTURE_FAMILIES - 1)),
                self.component_emb(component_id.clamp(0, 15)),
                n_emb,
                h_seg,
                pol_vec,
            ],
            dim=-1,
        )
        x = self.stroke_in_proj(tok_in).unsqueeze(0)  # [1, S, d_stroke]
        w_global = writer_cond.global_cond.expand(n_seg, -1)
        adaln_cond = torch.cat([w_global, h_seg], dim=-1).unsqueeze(0)  # [1, S, d_cond+d_state]

        # Local window attention mask when S is large to keep inference O(S * W) fast
        attn_mask = None
        if n_seg > 96:
            idx = torch.arange(n_seg, device=x.device)
            dist = (idx[:, None] - idx[None, :]).abs()
            attn_mask = dist > 48

        for blk in self.blocks:
            x = blk(x, adaln_cond, writer_cond.gesture_tokens, attn_mask=attn_mask)
        stroke_feat = self.out_norm(x).squeeze(0)  # [S, d_stroke]

        # Identify precision plot / anchored strokes & tiny dot strokes
        is_plot_elem = (
            (nt_seg == int(NodeType.CURVE))
            | (nt_seg == int(NodeType.MARKER))
            | (nt_seg == int(NodeType.TICK))
            | (nt_seg == int(NodeType.AXIS))
        )
        is_dot = operation == int(Operation.DOT)
        damp = torch.where(is_plot_elem, torch.full_like(pol_vec[:, 0], 0.08), torch.ones_like(pol_vec[:, 0]))
        stroke_damp = torch.where(is_dot, 0.15 * damp, damp)

        # Compute AR(1) correlated line rhythm + locked/table/math safety damping + per-glyph stroke count
        ar_base, ar_slant, ar_scale, ar_space, body_damp, prose_only_damp = self._compute_ar1_line_rhythm(
            seg_node_idx=seg_node_idx,
            node_boxes_mm=node_boxes_mm,
            node_types=node_types,
            graph=graph,
            generator=generator,
            device=x.device,
            dtype=x.dtype,
        )
        # Direct user airy/tight prose spacing layout transfer (strictly <= 196.0 mm right margin!)
        prose_sp_tx, prose_sp_sx, node_x_shifts_mm = self._compute_prose_line_spacing_layout(
            seg_node_idx=seg_node_idx,
            node_boxes_mm=node_boxes_mm,
            node_types=node_types,
            graph=graph,
            target_spacing_ratio=bio["target_spacing_ratio"],
            device=x.device,
            dtype=x.dtype,
        )
        glyph_body_damp = body_damp * (~is_mm_space).to(x.dtype) * (~is_dot).to(x.dtype) * damp
        glyph_prose_damp = prose_only_damp * (~is_mm_space).to(x.dtype) * (~is_dot).to(x.dtype) * damp
        n_strokes_seg = self._compute_per_segment_stroke_counts(seg_node_idx, stroke_id, operation).to(x.dtype)

        # ---- Level 1: T_stroke (stroke-coherent affine + natural Chinese `扛肩` upward-right tilt) ----
        # Pool parameters, centroid, & horizontality across ALL segments sharing (node, stroke_id)
        # so multi-segment curved strokes (e.g. 横折) move coherently with 0.0 mm C0 gap!
        ts_raw = self.t_stroke_head(stroke_feat)
        seg_center = canon_bezier.mean(dim=1)  # [S, 2]
        seg_chord = canon_bezier[:, 3, :] - canon_bezier[:, 0, :]  # [S, 2]
        seg_horiz = (
            (seg_chord[:, 0].abs() / (seg_chord[:, 0].abs() + seg_chord[:, 1].abs() + 1e-4) - 0.58).clamp(0.0, 0.42)
            / 0.42
        )
        if stroke_id is not None:
            st_key = seg_node_idx * 1024 + (stroke_id.clamp(min=0) % 1024)
            uniq_st, st_inv = torch.unique(st_key, return_inverse=True)
            n_st = uniq_st.shape[0]
            st_ts_sum = torch.zeros((n_st, 6), device=x.device, dtype=ts_raw.dtype)
            st_c_sum = torch.zeros((n_st, 2), device=x.device, dtype=canon_bezier.dtype)
            st_h_sum = torch.zeros((n_st,), device=x.device, dtype=x.dtype)
            st_cnt = torch.zeros((n_st, 1), device=x.device, dtype=ts_raw.dtype)
            st_ts_sum.index_add_(0, st_inv, ts_raw)
            st_c_sum.index_add_(0, st_inv, seg_center)
            st_h_sum.index_add_(0, st_inv, seg_horiz.to(x.dtype))
            st_cnt.index_add_(0, st_inv, torch.ones((n_seg, 1), device=x.device, dtype=ts_raw.dtype))
            ts_pooled = (st_ts_sum / st_cnt.clamp_min(1.0))[st_inv]
            stroke_center = (st_c_sum / st_cnt.clamp_min(1.0).to(canon_bezier.dtype))[st_inv].unsqueeze(1)
            stroke_horiz = (st_h_sum / st_cnt.squeeze(-1).clamp_min(1.0).to(x.dtype))[st_inv]
            # Require whole stroke to be predominantly horizontal (prevents rotating 横折 corners)
            stroke_horiz = ((stroke_horiz - 0.60).clamp(0.0, 0.40) / 0.40)
        else:
            ts_pooled = ts_raw
            stroke_center = seg_center.unsqueeze(1)
            stroke_horiz = seg_horiz.to(x.dtype)

        # Strictly bounded stroke-level modulation so inner topology NEVER collapses or tangles:
        # s_tx, s_ty <= 0.035; combined with c_tx, c_ty <= 0.022 -> total stroke shift <= 0.057 < 0.06!
        s_amp = stroke_damp * bio_jitter
        # Natural Chinese `扛肩` tilt (+2° to +6° upward-right = negative rotation in +Y-down coords)
        kangjian_rad = (0.042 + 0.048 * (1.0 - bio["neatness"])) * min(eff_casual, 1.5)
        s_sx = torch.exp(0.055 * s_amp * torch.tanh(ts_pooled[:, 0]))
        s_sy = torch.exp(0.055 * s_amp * torch.tanh(ts_pooled[:, 1]))
        s_rot = 0.045 * s_amp * torch.tanh(ts_pooled[:, 2]) - kangjian_rad * stroke_horiz * glyph_body_damp * stroke_damp
        s_shear = 0.035 * s_amp * torch.tanh(ts_pooled[:, 3])
        s_tx = 0.035 * s_amp * torch.tanh(ts_pooled[:, 4])
        s_ty = 0.035 * s_amp * torch.tanh(ts_pooled[:, 5])

        x_norm = torch.where(
            is_mm_space.view(-1, 1, 1),
            canon_bezier,
            _apply_2d_affine(canon_bezier, stroke_center, s_sx, s_sy, s_rot, s_shear, s_tx, s_ty),
        )

        # ---- Level 2: T_component (radical/component shifts in normalized glyph space) ----
        tc_raw = self.t_comp_head(stroke_feat)
        # Pool component transform per (node, component_id) cleanly via scatter-mean
        comp_key = seg_node_idx * 16 + component_id.clamp(0, 15)
        uniq_keys, inv_idx = torch.unique(comp_key, return_inverse=True)
        comp_sum = torch.zeros((uniq_keys.shape[0], 4), device=x.device, dtype=tc_raw.dtype)
        comp_cnt = torch.zeros((uniq_keys.shape[0], 1), device=x.device, dtype=tc_raw.dtype)
        comp_sum.index_add_(0, inv_idx, tc_raw)
        comp_cnt.index_add_(0, inv_idx, torch.ones((n_seg, 1), device=x.device, dtype=tc_raw.dtype))
        tc_pooled = (comp_sum / comp_cnt.clamp_min(1.0))[inv_idx]

        c_sx = torch.exp(0.035 * s_amp * torch.tanh(tc_pooled[:, 0]))
        c_sy = torch.exp(0.035 * s_amp * torch.tanh(tc_pooled[:, 1]))
        c_tx = 0.022 * s_amp * torch.tanh(tc_pooled[:, 2])
        c_ty = 0.022 * s_amp * torch.tanh(tc_pooled[:, 3])
        comp_center = torch.full_like(stroke_center, 0.5)
        zero_ang = torch.zeros_like(c_sx)
        x_comp = torch.where(
            is_mm_space.view(-1, 1, 1),
            x_norm,
            _apply_2d_affine(x_norm, comp_center, c_sx, c_sy, zero_ang, zero_ang, c_tx, c_ty),
        )

        # ---- Level 3: T_glyph (map [0,1]^2 -> mm box + policy delta_q + biometric bridge + glyph affine) ----
        x0, y0, x1, y1 = box_seg.unbind(dim=-1)
        box_w = (x1 - x0).clamp_min(0.6)
        box_h = (y1 - y0).clamp_min(0.6)
        box_cx = 0.5 * (x0 + x1)
        box_cy = 0.5 * (y0 + y1)

        # Map normalized coordinates to mm box
        mm_x = x0.unsqueeze(-1) + x_comp[..., 0] * box_w.unsqueeze(-1)
        mm_y = y0.unsqueeze(-1) + x_comp[..., 1] * box_h.unsqueeze(-1)
        x_mm = torch.where(is_mm_space.view(-1, 1, 1), x_comp, torch.stack([mm_x, mm_y], dim=-1))

        tg_raw = self.t_glyph_head(torch.cat([n_emb, h_seg, w_global], dim=-1))
        # Stroke-count-aware natural sizing (low-stroke chars 一/二/十/人/了/口 naturally smaller/flatter
        # than dense Hanzi 瀑/验/测/量; 0 effect on locked boxes, plot anchors, and dots!)
        c_norm = (n_strokes_seg / 12.0).clamp(0.0, 2.0)
        c_log = torch.log1p(n_strokes_seg) / 3.0
        c_feat = torch.cat(
            [
                c_norm.unsqueeze(-1),
                c_log.unsqueeze(-1),
                ((c_norm - 0.5) ** 2).unsqueeze(-1),
                bio["neatness"].expand(n_seg).unsqueeze(-1),
                w_global,
            ],
            dim=-1,
        )
        comp_raw = self.complexity_scale_head(c_feat)  # [S, 2]
        u_strokes = ((n_strokes_seg - 6.0) / 6.0).clamp(-1.0, 1.0)
        casual_c = min(eff_casual, 1.5) * glyph_body_damp
        comp_sx = ((1.0 + 0.09 * u_strokes * casual_c) * torch.exp(0.10 * casual_c * torch.tanh(comp_raw[:, 0]))).clamp(
            0.76, 1.12
        )
        comp_sy = ((1.0 + 0.13 * u_strokes * casual_c) * torch.exp(0.10 * casual_c * torch.tanh(comp_raw[:, 1]))).clamp(
            0.76, 1.12
        )
        # Strictly identity (1.0) where glyph_body_damp == 0 (locked/plot/dot/mm)
        comp_sx = torch.where(glyph_body_damp > 1e-4, comp_sx, torch.ones_like(comp_sx))
        comp_sy = torch.where(glyph_body_damp > 1e-4, comp_sy, torch.ones_like(comp_sy))

        # AR(1) correlated organic scale breath, slant wander, and inter-char pitch jitter
        ar_scale_mult = torch.exp(
            (0.055 * (1.25 - 0.55 * bio["neatness"]) * eff_casual * glyph_body_damp * ar_scale).clamp(-0.14, 0.12)
        )
        ar_slant_delta = (0.028 + 0.032 * (1.0 - bio["neatness"])) * eff_casual * glyph_body_damp * ar_slant
        ar_space_tx = (0.085 * eff_casual * glyph_prose_damp * box_w * ar_space).clamp(-0.11 * box_w, 0.11 * box_w)

        # Natural human slant/height/aspect/spacing variation guided by BiometricStyleBridge + casualness;
        # damp rotation/shear/aspect on dots so decimal points stay round & centered on baseline.
        dot_g_damp = torch.where(is_dot, 0.20 * damp, damp)
        # Positive spacing_shift widens inter-char whitespace (slightly narrower fill + outward micro-shift)
        bio_sp_sx = torch.exp(-0.5 * bio["spacing_shift"] * dot_g_damp) * prose_sp_sx
        bio_sx = 1.0 + (bio["scale_mult"] * bio["aspect_sx"] - 1.0) * dot_g_damp
        bio_sy = 1.0 + (bio["scale_mult"] * bio["aspect_sy"] - 1.0) * dot_g_damp
        g_sx = (
            pol_vec[:, 0] * bio_sx * bio_sp_sx * comp_sx * ar_scale_mult * torch.exp(0.06 * dot_g_damp * torch.tanh(tg_raw[:, 0]))
        ).clamp(0.66, 1.16)
        g_sy = (
            pol_vec[:, 1] * bio_sy * comp_sy * ar_scale_mult * torch.exp(0.06 * dot_g_damp * torch.tanh(tg_raw[:, 1]))
        ).clamp(0.66, 1.16)
        g_rot = 0.045 * dot_g_damp * torch.tanh(tg_raw[:, 2])
        g_shear = ((pol_vec[:, 4] + bio["slant_rad"] + ar_slant_delta + 0.05 * torch.tanh(tg_raw[:, 3])) * dot_g_damp).clamp(
            -0.25, 0.25
        )
        cx_rel = torch.tanh((box_cx - box_cx.mean()) / 25.0)
        g_tx = (
            (0.035 * torch.tanh(tg_raw[:, 4]) + 0.65 * bio["spacing_shift"] * cx_rel) * box_w * dot_g_damp
            + ar_space_tx
            + prose_sp_tx
        )
        g_ty = (pol_vec[:, 5] + 0.035 * box_h * torch.tanh(tg_raw[:, 5])) * damp

        glyph_center = torch.stack([box_cx, box_cy], dim=-1).unsqueeze(1)  # [S, 1, 2]
        x_glyph = torch.where(
            is_mm_space.view(-1, 1, 1),
            x_mm,
            _apply_2d_affine(x_mm, glyph_center, g_sx, g_sy, g_rot, g_shear, g_tx, g_ty),
        )

        # ---- Level 4: T_line (smooth coherent line baseline drift + AR(1) correlated wander) ----
        tl_raw = self.t_line_head(torch.cat([h_seg, w_global], dim=-1))
        line_damp = damp * (~is_mm_space).to(x.dtype)
        # Coherent line-wide slope, wave amplitude & phase + AR(1) correlated wrist baseline drift
        line_slope = (0.002 * torch.tanh(tl_raw[:, 0]) + bio["baseline_slope"]) * (box_cx - box_cx.mean())
        wave_amp = (0.04 + 0.22 * baseline_wobble) * bio_wobble * (0.45 + 0.55 * min(eff_casual, 1.5)) * torch.tanh(
            tl_raw[:, 1].mean()
        )
        wave_phase = math.pi * torch.tanh(tl_raw[:, 2].mean())
        ar_base_dy = (
            (0.042 + 0.055 * (1.0 - bio["neatness"])) * eff_casual * glyph_body_damp * box_h * ar_base
        ).clamp(-0.11 * box_h, 0.11 * box_h)
        line_dy = line_damp * (
            line_slope
            + wave_amp * torch.sin(0.045 * box_cx + wave_phase)
            + 0.025 * box_h * bio_wobble * torch.tanh(tl_raw[:, 3])
        ) + ar_base_dy
        x_line = x_glyph + torch.stack([torch.zeros_like(line_dy), line_dy], dim=-1).unsqueeze(1)

        # ---- Level 5: T_page (subtle global page skew/scale) ----
        tp_raw = self.t_page_head(writer_cond.global_cond)[0]  # [4]
        page_rot = (0.008 * torch.tanh(tp_raw[0])) * line_damp
        page_scale = 1.0 + (0.01 * torch.tanh(tp_raw[1])) * line_damp
        page_center = glyph_center
        x_page = _apply_2d_affine(
            x_line,
            page_center,
            page_scale,
            page_scale,
            page_rot,
            torch.zeros_like(page_rot),
            torch.zeros_like(page_rot),
            torch.zeros_like(page_rot),
        )

        # ---- Level 6: Smooth, C0-continuous low-frequency residual delta_local ----
        # Projects raw 4-point residual onto endpoint translation + gentle single-arch quadratic
        # bowing (zero S-curve zig-zag/sawtooth!) and welds shared knots between consecutive
        # segments of the same stroke, strictly bounded <= 0.038 * glyph_size (< 0.04).
        dl_raw = self.delta_local_head(torch.cat([stroke_feat, h_seg], dim=-1)).view(n_seg, 4, 2)
        dl_norm = torch.tanh(dl_raw)  # [S, 4, 2] in (-1, 1)

        seg_span = torch.norm(x_page[:, 3, :] - x_page[:, 0, :], dim=-1).clamp_min(0.05)
        glyph_size = torch.minimum(box_w, box_h)
        dot_local_scale = torch.where(is_dot, torch.full_like(glyph_size, 0.12), torch.ones_like(glyph_size))
        casual_local_scale = 0.60 + 0.40 * min(eff_casual, 1.0)
        max_end_glyph = torch.minimum(0.028 * glyph_size, 0.12 * seg_span) * dot_local_scale * bio_jitter * casual_local_scale
        max_bow_glyph = torch.minimum(0.010 * glyph_size, 0.05 * seg_span) * dot_local_scale * bio_jitter * casual_local_scale
        max_end_mm = torch.where(is_plot_elem, 0.015 * seg_span, 0.025 * seg_span)
        max_bow_mm = torch.where(is_plot_elem, 0.008 * seg_span, 0.012 * seg_span)

        max_end = torch.where(is_mm_space, max_end_mm, max_end_glyph).clamp(0.0, 0.35)
        max_bow = torch.where(is_mm_space, max_bow_mm, max_bow_glyph).clamp(0.0, 0.14)

        m0 = max_end.unsqueeze(-1) * dl_norm[:, 0, :]  # [S, 2]
        m3 = max_end.unsqueeze(-1) * dl_norm[:, 3, :]  # [S, 2]
        raw_bow = 0.5 * (dl_norm[:, 1, :] + dl_norm[:, 2, :]) - 0.5 * (dl_norm[:, 0, :] + dl_norm[:, 3, :])
        mbow = max_bow.unsqueeze(-1) * torch.tanh(raw_bow)  # [S, 2]

        # Enforce exact C0 continuity across consecutive connected segments of the same stroke
        if stroke_id is not None and n_seg > 1:
            same_stroke_next = (
                (stroke_id[:-1] == stroke_id[1:])
                & (seg_node_idx[:-1] == seg_node_idx[1:])
                & (~is_mm_space[:-1])
                & (~is_mm_space[1:])
            )
            end_gap = torch.norm(x_page[:-1, 3, :] - x_page[1:, 0, :], dim=-1)
            connected = same_stroke_next & (end_gap < 0.25)
            if connected.any():
                shared = 0.5 * (m3[:-1] + m0[1:])
                c_mask = connected.unsqueeze(-1)
                m3 = torch.cat([torch.where(c_mask, shared, m3[:-1]), m3[-1:]], dim=0)
                m0 = torch.cat([m0[:1], torch.where(c_mask, shared, m0[1:])], dim=0)

        m1 = (2.0 / 3.0) * m0 + (1.0 / 3.0) * m3 + mbow
        m2 = (1.0 / 3.0) * m0 + (2.0 / 3.0) * m3 + mbow
        delta_local = torch.stack([m0, m1, m2, m3], dim=1)  # [S, 4, 2]

        # Zero local residual at curve endpoints for plot curves so interior stays smooth & anchors exact
        if is_plot_elem.any():
            end_mask = torch.ones((n_seg, 4, 1), device=x.device, dtype=x.dtype)
            end_mask[is_plot_elem, 0, 0] = 0.0
            end_mask[is_plot_elem, 3, 0] = 0.0
            delta_local = delta_local * end_mask

        bezier_out = x_page + delta_local

        # ---- Level 7: Geometric Constraint Projection P_G ----
        if project_constraints and graph is not None:
            bezier_out = self.project_geometry(
                bezier_out,
                seg_node_idx=seg_node_idx,
                operation=operation,
                graph=graph,
                pinned_anchors=pinned_anchors,
                node_x_shifts_mm=node_x_shifts_mm,
            )

        return DeformationOutput(
            bezier_mm=bezier_out,
            stroke_features=stroke_feat,
            delta_local=delta_local,
            biometric_priors=bio,
        )

    @staticmethod
    def project_geometry(
        bezier_mm: torch.Tensor,
        *,
        seg_node_idx: torch.Tensor,
        operation: torch.Tensor,
        graph: DocumentGraph,
        pinned_anchors: Optional[List[Tuple[int, int, Tuple[float, float]]]] = None,
        node_x_shifts_mm: Optional[Dict[int, float]] = None,
    ) -> torch.Tensor:
        """Exact geometric projection P_G preserving plot anchors, table cells, margins, and math AST relations."""
        out = bezier_mm.clone()
        device = out.device
        dtype = out.dtype
        seg_nodes_np = seg_node_idx.detach().cpu().numpy()
        ops_np = operation.detach().cpu().numpy()
        x_shifts = node_x_shifts_mm or {}

        # Determine page right margin ceiling (<= 196.0 mm on A4)
        page_right_lim = 196.0
        for pid in range(graph.num_nodes):
            if int(graph.node_type[pid]) == int(NodeType.PAGE):
                pw = float(graph.box_xyxy_mm[pid, 2])
                if pw > 40.0:
                    page_right_lim = min(pw - 14.0, 196.0)
                break

        # Precompute ancestor CELL boxes for table-cell containment guarantee
        cell_box_by_node: Dict[int, np.ndarray] = {}
        for nid in range(graph.num_nodes):
            cur = nid
            seen = set()
            while 0 <= cur < graph.num_nodes and cur not in seen:
                seen.add(cur)
                if int(graph.node_type[cur]) == int(NodeType.CELL):
                    cell_box_by_node[nid] = graph.box_xyxy_mm[cur]
                    break
                cur = int(graph.parent_id[cur])

        # Group segments by node_id
        segs_by_node: Dict[int, List[int]] = {}
        for s_idx, nid in enumerate(seg_nodes_np.tolist()):
            segs_by_node.setdefault(nid, []).append(s_idx)

        # 1. Enforce node box bounds (table cells, math nodes, LOCK_BOX, glyphs)
        for nid, s_indices in segs_by_node.items():
            nt = int(graph.node_type[nid])
            flags = int(graph.constraints[nid])
            x0, y0, x1, y1 = [float(v) for v in graph.box_xyxy_mm[nid]]

            if nt == int(NodeType.MARKER):
                # Pin MARKER stroke centroid strictly to anchor_mm (<= 1e-6 tick error)
                anc = torch.tensor(
                    [float(graph.anchor_mm[nid, 0]), float(graph.anchor_mm[nid, 1])],
                    device=device,
                    dtype=dtype,
                )
                idx_t = torch.tensor(s_indices, device=device, dtype=torch.long)
                centroid = out[idx_t].mean(dim=(0, 1))
                out[idx_t] = out[idx_t] + (anc - centroid).view(1, 1, 2)
                continue

            if nt == int(NodeType.CURVE):
                # Curve anchors are pinned exactly in step 2 below
                continue

            if nt in (int(NodeType.GLYPH), int(NodeType.LABEL), int(NodeType.RULE), int(NodeType.CORRECTION)):
                idx_t = torch.tensor(s_indices, device=device, dtype=torch.long)
                # Strict clamp for LOCK_BOX, table cells, or math subtrees; gentle margin for prose
                if nid in cell_box_by_node:
                    cx0, cy0, cx1, cy1 = [float(v) for v in cell_box_by_node[nid]]
                    pad_x = min(0.8, 0.08 * max(cx1 - cx0, 1.0))
                    pad_y = min(0.8, 0.08 * max(cy1 - cy0, 1.0))
                    lo_x, hi_x = cx0 + pad_x, cx1 - pad_x
                    lo_y, hi_y = cy0 + pad_y, cy1 - pad_y
                    if lo_x < hi_x and lo_y < hi_y:
                        out[idx_t, :, 0] = out[idx_t, :, 0].clamp(lo_x, hi_x)
                        out[idx_t, :, 1] = out[idx_t, :, 1].clamp(lo_y, hi_y)
                elif (flags & int(ConstraintFlag.LOCK_BOX)) or nt == int(NodeType.RULE):
                    out[idx_t, :, 0] = out[idx_t, :, 0].clamp(x0, x1)
                    out[idx_t, :, 1] = out[idx_t, :, 1].clamp(y0, y1)
                else:
                    # Keep within node box + small natural overshoot (preserves math relations!)
                    w = max(x1 - x0, 1.0)
                    h = max(y1 - y0, 1.0)
                    # Tight vertical clamp if inside FORMULA / FRACTION / SUPERSCRIPT / SUBSCRIPT
                    p_id = int(graph.parent_id[nid])
                    p_type = int(graph.node_type[p_id]) if 0 <= p_id < graph.num_nodes else -1
                    in_math = p_type in (
                        int(NodeType.FORMULA),
                        int(NodeType.FRACTION),
                        int(NodeType.ROOT),
                        int(NodeType.SUPERSCRIPT),
                        int(NodeType.SUBSCRIPT),
                    )
                    mx = 0.05 * w if in_math else 0.14 * w
                    my = 0.02 * h if in_math else 0.12 * h
                    dx_s = 0.0 if in_math else float(x_shifts.get(nid, 0.0))
                    lo_x = max(0.0, x0 + dx_s - mx)
                    hi_x = min(page_right_lim, x1 + dx_s + mx) if (not in_math and dx_s != 0.0) else (x1 + mx)
                    if lo_x < hi_x:
                        out[idx_t, :, 0] = out[idx_t, :, 0].clamp(lo_x, hi_x)
                    else:
                        out[idx_t, :, 0] = out[idx_t, :, 0].clamp(x0 - mx, x1 + mx)
                    out[idx_t, :, 1] = out[idx_t, :, 1].clamp(y0 - my, y1 + my)

        # 2. Pin exact plot curve / axis / tick anchor coordinates (0.0 tick error!)
        if pinned_anchors:
            for seg_idx, cp_idx, (ax, ay) in pinned_anchors:
                if 0 <= seg_idx < out.shape[0] and 0 <= cp_idx < 4:
                    out[seg_idx, cp_idx, 0] = float(ax)
                    out[seg_idx, cp_idx, 1] = float(ay)

        # 3. Verify math spatial ordering (FRACTION numerator < rule < denominator, ABOVE/BELOW)
        for et in (EdgeType.ABOVE, EdgeType.BELOW):
            edges = graph.edges_of_type(et)
            for k in range(edges.shape[1]):
                a, b = int(edges[0, k]), int(edges[1, k])
                sa = segs_by_node.get(a)
                sb = segs_by_node.get(b)
                if not sa or not sb:
                    continue
                idx_a = torch.tensor(sa, device=device, dtype=torch.long)
                idx_b = torch.tensor(sb, device=device, dtype=torch.long)
                ay = float(out[idx_a, :, 1].mean().item())
                by = float(out[idx_b, :, 1].mean().item())
                if et == EdgeType.ABOVE and ay >= by - 0.1:
                    shift = (ay - by) + 0.5
                    out[idx_a, :, 1] = out[idx_a, :, 1] - shift
                elif et == EdgeType.BELOW and ay <= by + 0.1:
                    shift = (by - ay) + 0.5
                    out[idx_a, :, 1] = out[idx_a, :, 1] + shift

        # Also protect SCRIPT_OF (SUPERSCRIPT above base, SUBSCRIPT below base)
        script_edges = graph.edges_of_type(EdgeType.SCRIPT_OF)
        for k in range(script_edges.shape[1]):
            s_id, b_id = int(script_edges[0, k]), int(script_edges[1, k])
            ss = segs_by_node.get(s_id)
            sb = segs_by_node.get(b_id)
            if not ss or not sb:
                continue
            idx_s = torch.tensor(ss, device=device, dtype=torch.long)
            idx_b = torch.tensor(sb, device=device, dtype=torch.long)
            sy = float(out[idx_s, :, 1].mean().item())
            by = float(out[idx_b, :, 1].mean().item())
            sx = float(out[idx_s, :, 0].mean().item())
            bx0 = float(out[idx_b, :, 0].min().item())
            s_type = int(graph.node_type[s_id])
            if s_type == int(NodeType.SUPERSCRIPT) and sy >= by - 0.1:
                out[idx_s, :, 1] = out[idx_s, :, 1] - ((sy - by) + 0.5)
            elif s_type == int(NodeType.SUBSCRIPT) and sy <= by + 0.1:
                out[idx_s, :, 1] = out[idx_s, :, 1] + ((by - sy) + 0.5)
            if sx < bx0 + 0.1:
                out[idx_s, :, 0] = out[idx_s, :, 0] + ((bx0 - sx) + 0.4)

        # 4. Non-degeneracy safeguard for DRAW / RETRACE / CROSS_OUT segments
        for s_idx in range(out.shape[0]):
            if int(ops_np[s_idx]) in STROKE_DRAW_OPERATIONS:
                diffs = out[s_idx, 1:] - out[s_idx, :-1]
                poly_len = float(torch.norm(diffs, dim=-1).sum().item())
                if not math.isfinite(poly_len) or poly_len < 0.08:
                    p0 = out[s_idx, 0].clone()
                    if not torch.isfinite(p0).all():
                        nid = int(seg_nodes_np[s_idx])
                        bx = graph.box_xyxy_mm[nid]
                        p0 = torch.tensor(
                            [0.5 * float(bx[0] + bx[2]), 0.5 * float(bx[1] + bx[3])],
                            device=device,
                            dtype=dtype,
                        )
                    delta = torch.tensor([0.3, 0.0], device=device, dtype=dtype)
                    out[s_idx, 0] = p0
                    out[s_idx, 1] = p0 + delta / 3.0
                    out[s_idx, 2] = p0 + 2.0 * delta / 3.0
                    out[s_idx, 3] = p0 + delta

        return out
