"""Phase 4 Aesthetic-Tiered SFT Sampling & Corner-Preserving Stroke Jerk Regularization.

Provides pure-PyTorch/NumPy primitives (zero imports from ``openwriting.enrollment``
or ``openwriting.verification``) shared by Route A (MotorFlow) and Route C+A
(MotorHybrid) training scripts:

1. ``AestheticTierSampler``: reads ``aesthetic_tiers_manifest.json`` (or ``.jsonl``)
   produced by ``scripts/datasets/curate_aesthetic_tier.py`` and constructs
   tier-weighted sampling probabilities (`Tier-S = 3.0x`, `Tier-A = 1.0x`,
   `Tier-B = 0.15x` by default) over writer-disjoint training examples.
2. ``compute_stroke_jerk_loss``: differentiable, scale-invariant, corner-preserving
   stroke smoothness regularizer penalizing jagged 2nd/3rd finite differences
   across cubic Bézier control polygons and non-corner inter-segment tangent kinks
   while leaving genuine calligraphic corners (`turn angle > 48 deg`) crisp.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from openwriting.contracts.motor_ir import MotorIR, Operation

DEFAULT_TIER_S_WEIGHT: float = 3.0
DEFAULT_TIER_A_WEIGHT: float = 1.0
DEFAULT_TIER_B_WEIGHT: float = 0.15


def normalize_tier_label(raw: Any) -> Optional[str]:
    """Normalize arbitrary tier strings ('S', 'tier_s', 'Tier-S', etc.) -> canonical tier."""
    if raw is None:
        return None
    s = str(raw).strip().lower().replace("_", "-").replace(" ", "-")
    if s in ("tier-s", "s", "tiers", "top", "gold"):
        return "Tier-S"
    if s in ("tier-a", "a", "tiera", "mid", "silver"):
        return "Tier-A"
    if s in ("tier-b", "b", "tierb", "low", "bronze"):
        return "Tier-B"
    return None


def _parse_tier_mapping(
    manifest_path: Path,
) -> Tuple[Dict[str, str], Dict[str, str], Dict[str, float], Dict[str, float]]:
    """Parse flexible aesthetic manifest JSON/JSONL -> (writer_tiers, sample_tiers, writer_w, sample_w)."""
    writer_tiers: Dict[str, str] = {}
    sample_tiers: Dict[str, str] = {}
    writer_explicit_w: Dict[str, float] = {}
    sample_explicit_w: Dict[str, float] = {}

    text = manifest_path.read_text(encoding="utf-8").strip()
    if not text:
        return writer_tiers, sample_tiers, writer_explicit_w, sample_explicit_w

    def _ingest_entry(key: Optional[str], val: Any, is_sample: bool = False) -> None:
        target_t = sample_tiers if is_sample else writer_tiers
        target_w = sample_explicit_w if is_sample else writer_explicit_w
        if isinstance(val, dict):
            w_id = val.get("writer_id")
            s_id = val.get("sample_id") or val.get("line_id")
            tier = normalize_tier_label(val.get("tier") or val.get("aesthetic_tier"))
            weight = val.get("weight", val.get("sample_weight"))
            if s_id is not None and tier is not None:
                sample_tiers[str(s_id)] = tier
                if weight is not None:
                    sample_explicit_w[str(s_id)] = float(weight)
            if w_id is not None and tier is not None:
                writer_tiers[str(w_id)] = tier
                if weight is not None:
                    writer_explicit_w[str(w_id)] = float(weight)
            if key is not None and tier is not None and w_id is None and s_id is None:
                target_t[str(key)] = tier
                if weight is not None:
                    target_w[str(key)] = float(weight)
        elif key is not None:
            tier = normalize_tier_label(val)
            if tier is not None:
                target_t[str(key)] = tier

    # Support JSONL as well as JSON objects/arrays
    if manifest_path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            _ingest_entry(None, obj)
        return writer_tiers, sample_tiers, writer_explicit_w, sample_explicit_w

    data = json.loads(text)
    if isinstance(data, list):
        for item in data:
            _ingest_entry(None, item)
        return writer_tiers, sample_tiers, writer_explicit_w, sample_explicit_w

    if not isinstance(data, dict):
        return writer_tiers, sample_tiers, writer_explicit_w, sample_explicit_w

    # 1. Nested list/dict under standard keys ("writers", "writer_tiers", "writer_weights", "samples", "lines", "tiers")
    consumed_structured = False
    ww_block = data.get("writer_weights")
    if isinstance(ww_block, dict):
        consumed_structured = True
        for k, v in ww_block.items():
            try:
                writer_explicit_w[str(k)] = float(v)
            except (TypeError, ValueError):
                pass
    for w_key in ("writers", "writer_tiers", "writer_scores"):
        sub = data.get(w_key)
        if isinstance(sub, dict):
            consumed_structured = True
            for k, v in sub.items():
                _ingest_entry(str(k), v, is_sample=False)
        elif isinstance(sub, list):
            consumed_structured = True
            for item in sub:
                _ingest_entry(None, item, is_sample=False)

    for s_key in ("samples", "sample_tiers", "lines", "records", "items"):
        sub = data.get(s_key)
        if isinstance(sub, dict):
            consumed_structured = True
            for k, v in sub.items():
                _ingest_entry(str(k), v, is_sample=True)
        elif isinstance(sub, list):
            consumed_structured = True
            for item in sub:
                _ingest_entry(None, item, is_sample=True)

    tiers_block = data.get("tiers")
    if isinstance(tiers_block, dict):
        consumed_structured = True
        for t_raw, members in tiers_block.items():
            tier = normalize_tier_label(t_raw)
            if tier is None:
                continue
            if isinstance(members, list):
                for m in members:
                    if isinstance(m, dict):
                        m_copy = dict(m)
                        m_copy.setdefault("tier", tier)
                        _ingest_entry(None, m_copy)
                    else:
                        writer_tiers[str(m)] = tier

    # 2. Direct flat mapping {"writer_001": "Tier-S", ...}
    if not consumed_structured:
        for k, v in data.items():
            if normalize_tier_label(v) is not None or (
                isinstance(v, dict) and ("tier" in v or "aesthetic_tier" in v)
            ):
                _ingest_entry(str(k), v, is_sample=False)

    return writer_tiers, sample_tiers, writer_explicit_w, sample_explicit_w


@dataclass
class AestheticTierStats:
    """Summary of aesthetic-tier coverage and sampling probability mass."""

    enabled: bool
    manifest_path: Optional[str]
    num_examples: int
    matched_examples: int
    tier_counts: Dict[str, int]
    tier_prob_mass: Dict[str, float]
    weights_used: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "manifest_path": self.manifest_path,
            "num_examples": self.num_examples,
            "matched_examples": self.matched_examples,
            "tier_counts": dict(self.tier_counts),
            "tier_prob_mass": {k: round(float(v), 6) for k, v in self.tier_prob_mass.items()},
            "weights_used": dict(self.weights_used),
        }


class AestheticTierSampler:
    """Tier-weighted categorical sampler over ``TrainingExample`` items.

    Samples ``Tier-S`` writers at ``3.0x``, ``Tier-A`` at ``1.0x``, and ``Tier-B``
    at ``0.15x`` by default, falling back cleanly to uniform ``1.0x`` for unlisted
    writers or when no aesthetic manifest is provided.
    """

    def __init__(
        self,
        examples: Sequence[Any],
        manifest_path: Optional[str | Path] = None,
        *,
        tier_s_weight: float = DEFAULT_TIER_S_WEIGHT,
        tier_a_weight: float = DEFAULT_TIER_A_WEIGHT,
        tier_b_weight: float = DEFAULT_TIER_B_WEIGHT,
    ) -> None:
        self.num_examples = len(examples)
        self.tier_weights = {
            "Tier-S": max(float(tier_s_weight), 1e-4),
            "Tier-A": max(float(tier_a_weight), 1e-4),
            "Tier-B": max(float(tier_b_weight), 1e-4),
        }
        self.manifest_path = str(manifest_path) if manifest_path else None
        self.example_tiers: List[str] = ["unmatched"] * self.num_examples
        raw_w = np.ones((max(self.num_examples, 1),), dtype=np.float64)

        enabled = False
        matched = 0
        if manifest_path and Path(manifest_path).exists() and self.num_examples > 0:
            p = Path(manifest_path)
            w_tiers, s_tiers, w_exp, s_exp = _parse_tier_mapping(p)
            enabled = True
            for i, ex in enumerate(examples):
                sid = str(getattr(ex, "sample_id", "") or "")
                wid = str(getattr(ex, "writer_id", "") or "")
                tier: Optional[str] = None
                explicit_weight: Optional[float] = None
                if sid and sid in s_tiers:
                    tier = s_tiers[sid]
                    explicit_weight = s_exp.get(sid)
                elif wid and wid in w_tiers:
                    tier = w_tiers[wid]
                    explicit_weight = w_exp.get(wid)
                if tier is not None:
                    matched += 1
                    self.example_tiers[i] = tier
                    w_val = self.tier_weights.get(tier, 1.0)
                    raw_w[i] = max(float(w_val), 1e-4)
                elif wid and wid in w_exp and w_exp[wid] > 0.0:
                    matched += 1
                    w_val = float(w_exp[wid])
                    self.example_tiers[i] = (
                        "Tier-S" if w_val >= 2.0 else ("Tier-B" if w_val <= 0.4 else "Tier-A")
                    )
                    raw_w[i] = max(w_val, 1e-4)
                else:
                    raw_w[i] = float(self.tier_weights["Tier-A"])

        if self.num_examples > 0:
            probs = raw_w[: self.num_examples]
            probs = probs / max(float(probs.sum()), 1e-12)
        else:
            probs = np.zeros((0,), dtype=np.float64)

        self.probs = probs
        self.cdf = np.cumsum(probs)
        if len(self.cdf) > 0:
            self.cdf[-1] = 1.0

        tier_counts: Dict[str, int] = {"Tier-S": 0, "Tier-A": 0, "Tier-B": 0, "unmatched": 0}
        tier_mass: Dict[str, float] = {"Tier-S": 0.0, "Tier-A": 0.0, "Tier-B": 0.0, "unmatched": 0.0}
        for i, t in enumerate(self.example_tiers):
            tier_counts[t] = tier_counts.get(t, 0) + 1
            tier_mass[t] = tier_mass.get(t, 0.0) + float(self.probs[i])

        self.stats = AestheticTierStats(
            enabled=enabled,
            manifest_path=self.manifest_path if enabled else None,
            num_examples=self.num_examples,
            matched_examples=matched,
            tier_counts=tier_counts,
            tier_prob_mass=tier_mass,
            weights_used=dict(self.tier_weights),
        )

    def sample_index(self, rng: np.random.Generator) -> int:
        """Draw one training example index according to tier-weighted probabilities."""
        if self.num_examples <= 1:
            return 0
        u = float(rng.random())
        idx = int(np.searchsorted(self.cdf, u, side="right"))
        return min(idx, self.num_examples - 1)

    def summary(self) -> Dict[str, Any]:
        return self.stats.to_dict()


def compute_stroke_jerk_loss(
    bezier_mm: torch.Tensor,
    stroke_id: torch.Tensor,
    operation: torch.Tensor,
    node_id: Optional[torch.Tensor] = None,
    *,
    corner_angle_deg: float = 48.0,
) -> torch.Tensor:
    """Corner-preserving, scale-invariant differentiable stroke smoothness (jerk) loss.

    Penalizes:
    1. Intra-segment cubic Bézier 3rd finite difference (constant Bézier jerk
       ``P3 - 3*P2 + 3*P1 - P0``) and 2nd-difference curvature oscillation
       normalized by detached segment chord length (so strokes never shrink).
    2. Inter-segment tangent-angle kinks and 2nd-derivative jumps across consecutive
       contact segments of the same stroke, strictly gated OFF whenever the turn
       angle exceeds ``corner_angle_deg`` (default 48 deg) so sharp calligraphic
       corners (横折, 竖勾, 4, 7, etc.) remain crisp.
    """
    device = bezier_mm.device
    zero = torch.zeros((), device=device, dtype=torch.float32)
    if bezier_mm.ndim != 3 or bezier_mm.shape[0] == 0:
        return zero

    bez = bezier_mm.float()
    op_l = operation.long()
    contact = (op_l != int(Operation.AIR_MOVE)) & (op_l != int(Operation.LIFT))
    if not bool(contact.any().item()):
        return zero

    p0 = bez[:, 0, :]
    p1 = bez[:, 1, :]
    p2 = bez[:, 2, :]
    p3 = bez[:, 3, :]

    # Detached chord length normalization prevents any incentive to shrink strokes
    chord_len = torch.sqrt(((p3 - p0) ** 2).sum(dim=-1) + 1e-6).detach().clamp(min=0.35)

    # 1. Intra-segment cubic jerk (3rd finite difference) & handle curvature asymmetry
    d2_a = p2 - 2.0 * p1 + p0  # [S, 2]
    d2_b = p3 - 2.0 * p2 + p1  # [S, 2]
    d3 = d2_b - d2_a  # P3 - 3*P2 + 3*P1 - P0 (exact cubic jerk vector)

    jerk_norm = d3 / chord_len.unsqueeze(-1)
    # Smooth quadratic/circular arcs have d3 ~ 0; zig-zag/wobbly handles have large |d3|
    intra_jerk = F.smooth_l1_loss(
        jerk_norm[contact], torch.zeros_like(jerk_norm[contact]), beta=0.15
    )

    # Gentle penalty on overly sharp intra-segment handle reversal (d2_a * d2_b < 0 -> S-kink)
    d2_a_n = d2_a / chord_len.unsqueeze(-1)
    d2_b_n = d2_b / chord_len.unsqueeze(-1)
    s_kink = F.relu(-(d2_a_n * d2_b_n).sum(dim=-1))[contact].mean()

    # 2. Corner-preserving inter-segment tangent continuity on same-stroke consecutive segments
    inter_loss = zero
    if bez.shape[0] >= 2:
        sid = stroke_id.long()
        same_stroke = contact[:-1] & contact[1:] & (sid[:-1] == sid[1:])
        if node_id is not None:
            nid = node_id.long()
            same_stroke = same_stroke & (nid[:-1] == nid[1:])

        if bool(same_stroke.any().item()):
            # Outgoing tangent of seg i (P3_i - P2_i) vs incoming tangent of seg i+1 (P1_{i+1} - P0_{i+1})
            t_out = p3[:-1] - p2[:-1]
            t_in = p1[1:] - p0[1:]
            # Fallback to chord tangent if handle coincides with endpoint
            out_n = torch.sqrt((t_out * t_out).sum(dim=-1, keepdim=True) + 1e-8)
            in_n = torch.sqrt((t_in * t_in).sum(dim=-1, keepdim=True) + 1e-8)
            t_out_use = torch.where(out_n < 1e-3, p3[:-1] - p0[:-1], t_out)
            t_in_use = torch.where(in_n < 1e-3, p3[1:] - p0[1:], t_in)

            u_out = t_out_use / torch.sqrt((t_out_use * t_out_use).sum(dim=-1, keepdim=True) + 1e-6)
            u_in = t_in_use / torch.sqrt((t_in_use * t_in_use).sum(dim=-1, keepdim=True) + 1e-6)
            cos_theta = (u_out * u_in).sum(dim=-1).clamp(-1.0, 1.0)

            # Corner gate (detached): genuine corners > corner_angle_deg receive 0.0 penalty!
            cos_thresh = math.cos(math.radians(float(corner_angle_deg)))
            cos_full = min(0.92, cos_thresh + 0.18)
            smooth_gate = (
                (cos_theta.detach() - cos_thresh) / max(cos_full - cos_thresh, 1e-4)
            ).clamp(0.0, 1.0)
            valid_gate = smooth_gate * same_stroke.float()
            denom = valid_gate.sum().clamp(min=1.0)

            # Tangent kink penalty (1 - cos_theta) + normalized 2nd-difference jump across knot
            tangent_kink = (1.0 - cos_theta) * valid_gate
            pair_scale = (0.5 * (chord_len[:-1] + chord_len[1:])).unsqueeze(-1)
            d2_jump = ((d2_b[:-1] - d2_a[1:]) / pair_scale).pow(2).sum(dim=-1) * valid_gate
            inter_loss = (tangent_kink.sum() + 0.25 * d2_jump.sum()) / denom

    return intra_jerk + 0.25 * s_kink + 0.50 * inter_loss


@torch.no_grad()
def compute_stroke_jerk_numpy(motor_ir: MotorIR, *, corner_angle_deg: float = 48.0) -> float:
    """Compute scalar corner-preserving stroke jerk score on a NumPy ``MotorIR``."""
    if motor_ir.num_segments == 0:
        return 0.0
    bez = torch.from_numpy(motor_ir.bezier_mm.astype(np.float32))
    sid = torch.from_numpy(motor_ir.stroke_id.astype(np.int64))
    op = torch.from_numpy(motor_ir.operation.astype(np.int64))
    nid = torch.from_numpy(motor_ir.node_id.astype(np.int64))
    return float(
        compute_stroke_jerk_loss(bez, sid, op, nid, corner_angle_deg=corner_angle_deg).item()
    )
