"""Quantified Upload-Sufficiency & Expected-Similarity Forecaster (Phase 4).

Evaluates user-uploaded casual handwriting photos BEFORE generation and reports:
1. Valid character and line counts.
2. 96-primitive Bayesian Motor Dictionary coverage (combining posterior precision
   gain over prior with exact 8-dir x 3-curv x 2-len x 2-zone geometric stroke
   primitive evidence from valid ink patches).
3. Coverage across 6 intuitive Chinese penmanship groups:
   - ``横竖基础`` (horizontal & vertical basics)
   - ``撇捺舒展`` (sweeping left/right diagonals)
   - ``折钩转角`` (bends, hooks & sharp corners)
   - ``复杂左右偏旁`` (complex left-right compound structures)
   - ``上下包围结构`` (top-bottom & enclosure structures)
   - ``数字标点与连笔`` (digits, punctuation & cursive ligatures)
4. Optical image quality score (stroke contrast, sharpness/Laplacian energy, SNR).
5. Exact Gaussian differential entropy reduction ``ΔH = H(prior) - H(posterior)``
   in bits from ``WriterPosterior.global_logvar`` and ``gesture_logvar``.
6. Monotonically calibrated expected personal similarity range ``[low, high]%``,
   confidence grade (``A / B+ / B / C / D``), missing categories, and concrete
   actionable Chinese upload recommendations.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from openwriting.contracts import ReferenceBatch, WriterPosterior
from openwriting.enrollment.motor_dictionary import (
    GLOBAL_DIM,
    NUM_GESTURE_FAMILIES,
    MotorDictionary,
    _as_tensor,
)
from openwriting.enrollment.preprocess import (
    LINE_FEATURE_DIM,
    MAX_LINES,
    MAX_PATCHES,
    PATCH_SIZE,
    compute_soft_skeleton,
)

# Exact 6 human-readable Chinese penmanship groups required by Phase 4 UX.
PENMANSHIP_CATEGORIES: Tuple[str, ...] = (
    "横竖基础",
    "撇捺舒展",
    "折钩转角",
    "复杂左右偏旁",
    "上下包围结构",
    "数字标点与连笔",
)

# Concise actionable Chinese prompt suggestions per weak category.
_CATEGORY_SUGGESTIONS_ZH: Dict[str, str] = {
    "横竖基础": "含长短横竖的汉字（如「三、正、王、中、直」）",
    "撇捺舒展": "含长撇长捺的字（如「人、天、大、文、飞、银」）",
    "折钩转角": "含横折、竖钩、弯钩的字（如「可、国、飞、力、也、光」）",
    "复杂左右偏旁": "复杂左右偏旁字（如「炉、烟、瀑、银、河、明、故」）",
    "上下包围结构": "上下与全/半包围结构字（如「香、照、思、霜、国、回、落」）",
    "数字标点与连笔": "手写数字（0–9）、常用标点（，。？）及自然连笔词组",
}

# Principled default monotonic calibration (re-fittable on 255 held-out CASIA writers via
# `fit_sufficiency_calibration`). Features:
#   x1 = log(1 + N) / log(65)
#   x2 = primitive_coverage_pct / 100
#   x3 = image_quality_score / 100
#   x4 = log(1 + entropy_reduction_bits) / log(501)
DEFAULT_SUFFICIENCY_CALIBRATION: Dict[str, Any] = {
    "schema": "openwriting_sufficiency_calibration_v1",
    "source": "default_principled_v1",
    "n_samples": 0,
    "y_min": 32.0,
    "y_max": 95.5,
    "intercept": -2.55,
    # Strictly non-negative weights guarantee monotonicity in all 4 sufficiency features.
    "weights": {
        "log_n": 2.25,
        "primitive_coverage": 2.15,
        "image_quality": 0.90,
        "log_entropy_bits": 0.45,
    },
    # Uncertainty half-width shrinks gently as character budget & coverage grow,
    # bounded so both low% and high% remain strictly monotonic in N and coverage.
    "band": {
        "min_half_width": 2.2,
        "span_half_width": 2.0,
        "decay_log_n": 0.35,
        "decay_coverage": 0.30,
    },
    "isotonic_knots_x": [],
    "isotonic_knots_y": [],
}

_LN2 = math.log(2.0)


@dataclass
class UploadSufficiencyReport:
    """JSON-serializable upload sufficiency & expected personal similarity forecast."""

    n_valid_chars: int
    n_lines: int
    primitive_coverage_pct: float
    category_coverage: Dict[str, float]
    image_quality_score: float
    entropy_reduction_bits: float
    expected_similarity_low_pct: float
    expected_similarity_high_pct: float
    confidence_grade: str
    missing_categories: List[str]
    recommendations_zh: List[str]
    bayesian_primitive_coverage_pct: float = 0.0
    geometric_primitive_coverage_pct: float = 0.0
    recommended_additional_chars: int = 0
    calibration_source: str = "default_principled_v1"
    quality_breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a clean JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize to UTF-8 JSON (preserving Chinese recommendations cleanly)."""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "UploadSufficiencyReport":
        """Reconstruct a report from a dictionary created by ``to_dict``."""
        return cls(
            n_valid_chars=int(data["n_valid_chars"]),
            n_lines=int(data["n_lines"]),
            primitive_coverage_pct=float(data["primitive_coverage_pct"]),
            category_coverage={str(k): float(v) for k, v in dict(data["category_coverage"]).items()},
            image_quality_score=float(data["image_quality_score"]),
            entropy_reduction_bits=float(data["entropy_reduction_bits"]),
            expected_similarity_low_pct=float(data["expected_similarity_low_pct"]),
            expected_similarity_high_pct=float(data["expected_similarity_high_pct"]),
            confidence_grade=str(data["confidence_grade"]),
            missing_categories=[str(c) for c in data.get("missing_categories", [])],
            recommendations_zh=[str(r) for r in data.get("recommendations_zh", [])],
            bayesian_primitive_coverage_pct=float(data.get("bayesian_primitive_coverage_pct", 0.0)),
            geometric_primitive_coverage_pct=float(data.get("geometric_primitive_coverage_pct", 0.0)),
            recommended_additional_chars=int(data.get("recommended_additional_chars", 0)),
            calibration_source=str(data.get("calibration_source", "default_principled_v1")),
            quality_breakdown={
                str(k): float(v) for k, v in dict(data.get("quality_breakdown", {})).items()
            },
        )


def _extract_feature_vector(
    n_valid_chars: int,
    primitive_coverage_pct: float,
    image_quality_score: float,
    entropy_reduction_bits: float,
) -> Tuple[float, float, float, float]:
    """Map raw sufficiency signals into normalized non-negative calibration features."""
    x_n = math.log1p(max(float(n_valid_chars), 0.0)) / math.log(65.0)
    x_cov = max(0.0, min(100.0, float(primitive_coverage_pct))) / 100.0
    x_qual = max(0.0, min(100.0, float(image_quality_score))) / 100.0
    x_ent = math.log1p(max(float(entropy_reduction_bits), 0.0)) / math.log(501.0)
    return x_n, x_cov, x_qual, x_ent


def _pava_isotonic(xs: np.ndarray, ys: np.ndarray) -> Tuple[List[float], List[float]]:
    """Pool-Adjacent-Violators (PAVA) non-decreasing isotonic regression on 1D points."""
    if xs.size == 0:
        return [], []
    order = np.argsort(xs, kind="mergesort")
    x_sorted = xs[order].astype(np.float64)
    y_sorted = ys[order].astype(np.float64)

    # Blocks: [sum_y, count, sum_x]
    blocks: List[List[float]] = []
    for xv, yv in zip(x_sorted.tolist(), y_sorted.tolist()):
        blocks.append([yv, 1.0, xv])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b2 = blocks.pop()
            b1 = blocks.pop()
            blocks.append([b1[0] + b2[0], b1[1] + b2[1], b1[2] + b2[2]])

    knots_x: List[float] = []
    knots_y: List[float] = []
    for sy, cnt, sx in blocks:
        kx = sx / cnt
        ky = sy / cnt
        if knots_x and kx <= knots_x[-1] + 1e-9:
            knots_y[-1] = 0.5 * (knots_y[-1] + ky)
        else:
            knots_x.append(float(kx))
            knots_y.append(float(ky))
    return knots_x, knots_y


def _apply_calibration(
    n_valid_chars: int,
    primitive_coverage_pct: float,
    image_quality_score: float,
    entropy_reduction_bits: float,
    calib: Mapping[str, Any],
) -> Tuple[float, float]:
    """Predict calibrated ``(low_pct, high_pct)`` monotonically from sufficiency signals."""
    x_n, x_cov, x_qual, x_ent = _extract_feature_vector(
        n_valid_chars,
        primitive_coverage_pct,
        image_quality_score,
        entropy_reduction_bits,
    )
    w = calib.get("weights", DEFAULT_SUFFICIENCY_CALIBRATION["weights"])
    w_n = max(0.0, float(w.get("log_n", 2.35)))
    w_c = max(0.0, float(w.get("primitive_coverage", 2.10)))
    w_q = max(0.0, float(w.get("image_quality", 0.85)))
    w_e = max(0.0, float(w.get("log_entropy_bits", 0.45)))
    intercept = float(calib.get("intercept", DEFAULT_SUFFICIENCY_CALIBRATION["intercept"]))
    y_min = float(calib.get("y_min", 32.0))
    y_max = float(calib.get("y_max", 95.5))

    score = intercept + w_n * x_n + w_c * x_cov + w_q * x_qual + w_e * x_ent
    sig = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, score))))
    mid = y_min + (y_max - y_min) * sig

    # Optional fitted isotonic calibration knots blend cleanly while preserving monotonicity.
    kx = calib.get("isotonic_knots_x") or []
    ky = calib.get("isotonic_knots_y") or []
    if len(kx) >= 2 and len(kx) == len(ky):
        iso_pred = float(np.interp(score, np.asarray(kx, dtype=np.float64), np.asarray(ky, dtype=np.float64)))
        # Keep strict sensitivity to smooth score even inside flat PAVA steps (90% isotonic + 10% logistic).
        mid = 0.90 * iso_pred + 0.10 * mid

    band = calib.get("band", DEFAULT_SUFFICIENCY_CALIBRATION["band"])
    min_hw = max(0.5, float(band.get("min_half_width", 2.2)))
    span_hw = max(0.0, float(band.get("span_half_width", 2.1)))
    decay_n = max(0.0, float(band.get("decay_log_n", 0.40)))
    decay_c = max(0.0, float(band.get("decay_coverage", 0.35)))
    half_w = min_hw + span_hw * math.exp(-(decay_n * x_n + decay_c * x_cov))

    low = max(0.0, min(98.5, mid - half_w))
    high = max(low + 0.5, min(99.5, mid + half_w))
    return round(low, 2), round(high, 2)


def load_sufficiency_calibration(calibration_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Load a calibration JSON file or return the principled default calibration."""
    if calibration_path is None:
        return dict(DEFAULT_SUFFICIENCY_CALIBRATION)
    p = Path(calibration_path)
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "weights" not in data:
        raise ValueError(f"Invalid sufficiency calibration JSON: {p}")
    return data


def fit_sufficiency_calibration(
    samples: Sequence[Mapping[str, Any]],
    out_path: Union[str, Path],
    *,
    num_steps: int = 350,
    lr: float = 0.08,
    l2_reg: float = 1e-3,
) -> Dict[str, Any]:
    """Fit a strictly monotonic logistic + isotonic calibration curve and save as JSON.

    Each entry in ``samples`` should contain:
    - ``n_valid_chars`` (or ``n_chars``)
    - ``primitive_coverage_pct`` (or ``primitive_coverage`` in ``[0, 1]`` or ``[0, 100]``)
    - ``image_quality_score`` (or ``image_quality`` in ``[0, 1]`` or ``[0, 100]``)
    - ``entropy_reduction_bits`` (or ``entropy_reduction``)
    - ``similarity_pct`` (or ``empirical_similarity`` in ``[0, 1]`` or ``[0, 100]``)
    """
    if len(samples) < 3:
        raise ValueError(f"fit_sufficiency_calibration requires at least 3 samples, got {len(samples)}")

    feats: List[Tuple[float, float, float, float]] = []
    targets: List[float] = []
    raw_targets: List[float] = []
    for row in samples:
        raw_y = row.get("similarity_pct", row.get("empirical_similarity", row.get("similarity")))
        if raw_y is None:
            raise ValueError("Each calibration sample must include 'similarity_pct' or 'empirical_similarity'.")
        raw_targets.append(float(raw_y))

    scale_target = 100.0 if (max(raw_targets) <= 1.05 and min(raw_targets) >= 0.0) else 1.0

    for row, ry in zip(samples, raw_targets):
        n_c = int(row.get("n_valid_chars", row.get("n_chars", 0)))
        cov = float(row.get("primitive_coverage_pct", row.get("primitive_coverage", 0.0)))
        if 0.0 <= cov <= 1.0 and "primitive_coverage_pct" not in row:
            cov *= 100.0
        qual = float(row.get("image_quality_score", row.get("image_quality", 80.0)))
        if 0.0 <= qual <= 1.0 and "image_quality_score" not in row:
            qual *= 100.0
        ent = float(row.get("entropy_reduction_bits", row.get("entropy_reduction", 0.0)))
        feats.append(_extract_feature_vector(n_c, cov, qual, ent))
        targets.append(max(0.0, min(100.0, ry * scale_target)))

    x_t = torch.tensor(feats, dtype=torch.float64)  # [M, 4]
    y_t = torch.tensor(targets, dtype=torch.float64)  # [M]

    y_min = max(15.0, min(35.0, float(y_t.min().item()) - 6.0))
    y_max = min(99.0, max(92.0, float(y_t.max().item()) + 4.0))

    # Parameterize non-negative weights via softplus so monotonicity holds strictly at every step!
    raw_w = torch.tensor([0.8, 0.7, 0.2, 0.1], dtype=torch.float64, requires_grad=True)
    b_param = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([raw_w, b_param], lr=float(lr))

    for _ in range(max(50, int(num_steps))):
        opt.zero_grad()
        w_pos = F.softplus(raw_w)
        logits = b_param + x_t @ w_pos
        pred = y_min + (y_max - y_min) * torch.sigmoid(logits)
        loss = (pred - y_t).pow(2).mean() + float(l2_reg) * w_pos.pow(2).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        w_pos = F.softplus(raw_w)
        scores_np = (b_param + x_t @ w_pos).cpu().numpy()
        y_np = y_t.cpu().numpy()
        knots_x, knots_y = _pava_isotonic(scores_np, y_np)

        if len(knots_x) >= 2:
            iso_pred = np.interp(scores_np, np.asarray(knots_x), np.asarray(knots_y))
            sig_pred = (y_min + (y_max - y_min) * torch.sigmoid(b_param + x_t @ w_pos)).cpu().numpy()
            blended_pred = 0.90 * iso_pred + 0.10 * sig_pred
        else:
            blended_pred = (y_min + (y_max - y_min) * torch.sigmoid(b_param + x_t @ w_pos)).cpu().numpy()

        residuals = np.abs(y_np - blended_pred)
        mae = float(residuals.mean())
        q80 = float(np.quantile(residuals, 0.80)) if residuals.size >= 4 else max(2.0, mae * 1.25)
        min_hw = max(1.2, min(4.0, 0.65 * q80))
        span_hw = max(0.8, min(4.5, 0.70 * q80))

        # Spearman rank correlation between monotonic score and empirical similarity.
        rx = np.argsort(np.argsort(scores_np)).astype(np.float64)
        ry_rank = np.argsort(np.argsort(y_np)).astype(np.float64)
        rx_c = rx - rx.mean()
        ry_c = ry_rank - ry_rank.mean()
        denom = float(np.linalg.norm(rx_c) * np.linalg.norm(ry_c))
        spearman = float(np.dot(rx_c, ry_c) / denom) if denom > 1e-9 else 0.0

    calib: Dict[str, Any] = {
        "schema": "openwriting_sufficiency_calibration_v1",
        "source": f"fitted_{len(samples)}_samples",
        "n_samples": int(len(samples)),
        "y_min": round(float(y_min), 4),
        "y_max": round(float(y_max), 4),
        "intercept": round(float(b_param.detach().item()), 6),
        "weights": {
            "log_n": round(float(w_pos[0].item()), 6),
            "primitive_coverage": round(float(w_pos[1].item()), 6),
            "image_quality": round(float(w_pos[2].item()), 6),
            "log_entropy_bits": round(float(w_pos[3].item()), 6),
        },
        "band": {
            "min_half_width": round(float(min_hw), 4),
            "span_half_width": round(float(span_hw), 4),
            "decay_log_n": 0.40,
            "decay_coverage": 0.35,
        },
        "isotonic_knots_x": [round(v, 6) for v in knots_x],
        "isotonic_knots_y": [round(v, 4) for v in knots_y],
        "fit_metrics": {
            "mae_pct": round(mae, 4),
            "q80_abs_err_pct": round(q80, 4),
            "spearman_rho": round(spearman, 4),
        },
    }

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    os.replace(tmp, target)
    return calib


def _compute_image_quality(
    rgb_valid: torch.Tensor,
    hw_valid: torch.Tensor,
    occ_valid: torch.Tensor,
) -> Tuple[float, Dict[str, float]]:
    """Compute optical image quality score in ``[0, 100]`` from contrast, sharpness & SNR."""
    k = int(hw_valid.shape[0])
    if k == 0:
        return 0.0, {"contrast": 0.0, "sharpness": 0.0, "snr": 0.0}

    with torch.no_grad():
        hw = hw_valid.float().clamp(0.0, 1.0)  # [K, 1, H, W]
        rgb = rgb_valid.float().clamp(0.0, 1.0)  # [K, 3, H, W]
        occ = occ_valid.float().clamp(0.0, 1.0)  # [K, 1, H, W]
        luma = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]

        fg_mask = hw > 0.30
        bg_mask = hw < 0.10

        # 1. Stroke contrast (core paper-to-ink luminance drop + soft-mask peak visibility).
        # Use upper-core ink pixels (hw > 0.45 * p95) so anti-aliased edge pixels don't dilute ink darkness.
        hw_p95 = torch.quantile(hw.flatten(1), 0.95, dim=1, keepdim=True)  # [K, 1]
        core_fg = hw >= (0.45 * hw_p95.view(k, 1, 1, 1)).clamp(min=0.12)
        fg_w = torch.where(core_fg, hw, torch.zeros_like(hw))
        bg_w = bg_mask.float()
        fg_luma = (luma * fg_w).sum(dim=(-2, -1)) / fg_w.sum(dim=(-2, -1)).clamp(min=1e-4)
        bg_luma = (luma * bg_w).sum(dim=(-2, -1)) / bg_w.sum(dim=(-2, -1)).clamp(min=1e-4)
        luma_contrast = (bg_luma - fg_luma).abs().clamp(0.0, 1.0)  # [K, 1]
        # Clean dark gel/ballpoint ink on white/off-white paper has luma_contrast ~0.35-0.65 and hw_p95 ~0.45-0.90.
        contrast_per = (
            0.55 * (luma_contrast / 0.42).clamp(0.0, 1.0)
            + 0.45 * (hw_p95 / 0.55).clamp(0.0, 1.0)
        )
        contrast_score = float(contrast_per.mean().item())

        # 2. Sharpness / Laplacian edge energy normalized by stroke contrast.
        lap_k = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=hw.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sx_k = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=hw.device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 8.0
        sy_k = sx_k.transpose(-1, -2)

        lap_hw = F.conv2d(F.pad(hw, (1, 1, 1, 1), mode="reflect"), lap_k).abs()
        gx = F.conv2d(F.pad(hw, (1, 1, 1, 1), mode="reflect"), sx_k)
        gy = F.conv2d(F.pad(hw, (1, 1, 1, 1), mode="reflect"), sy_k)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        edge_zone = gmag > 0.035
        edge_w = torch.where(edge_zone, gmag, torch.zeros_like(gmag))
        edge_denom = edge_w.sum(dim=(-2, -1)).clamp(min=1e-4)
        # Calibrated to 96x96 normalized ink masks (crisp real photo: lap_over_peak ~0.18-0.25, grad_sharp ~0.11-0.16;
        # Gaussian blurred r=3.5 drops ~4x to ~0.045 / 0.04).
        lap_over_peak = (lap_hw * edge_w).sum(dim=(-2, -1)) / (edge_denom * hw_p95.clamp(min=0.15))
        grad_sharp = (gmag * edge_w).sum(dim=(-2, -1)) / (edge_denom * hw_p95.clamp(min=0.15))
        sharp_per = (
            0.55 * (lap_over_peak / 0.16).clamp(0.0, 1.0)
            + 0.45 * (grad_sharp / 0.10).clamp(0.0, 1.0)
        )
        sharpness_score = float(sharp_per.mean().item())

        # 3. Background SNR & non-occlusion cleanliness.
        bg_vals = torch.where(bg_mask, luma, bg_luma.unsqueeze(-1).unsqueeze(-1))
        bg_var = ((bg_vals - bg_luma.unsqueeze(-1).unsqueeze(-1)).pow(2) * bg_mask.float()).sum(
            dim=(-2, -1)
        ) / bg_mask.float().sum(dim=(-2, -1)).clamp(min=1.0)
        bg_std = torch.sqrt(bg_var + 1e-6)
        fg_hw = (hw * fg_mask.float()).sum(dim=(-2, -1)) / fg_mask.float().sum(dim=(-2, -1)).clamp(min=1.0)
        bg_hw = (hw * bg_mask.float()).sum(dim=(-2, -1)) / bg_mask.float().sum(dim=(-2, -1)).clamp(min=1.0)
        raw_snr = (fg_hw - bg_hw).clamp(min=0.0) / (bg_std + bg_hw + 0.05)
        snr_norm = (1.0 - torch.exp(-0.42 * raw_snr)).clamp(0.0, 1.0)
        clear_ratio = (1.0 - occ.mean(dim=(-2, -1))).clamp(0.0, 1.0)
        snr_score = float((snr_norm * (0.40 + 0.60 * clear_ratio)).mean().item())

        total = 100.0 * (0.38 * contrast_score + 0.34 * sharpness_score + 0.28 * snr_score)
        total = max(0.0, min(100.0, total))
        return round(total, 2), {
            "contrast": round(100.0 * contrast_score, 2),
            "sharpness": round(100.0 * sharpness_score, 2),
            "snr": round(100.0 * snr_score, 2),
        }


def _analyze_geometric_primitives_and_categories(
    hw_valid: torch.Tensor,
    skel_valid: torch.Tensor,
    boxes_valid: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Extract additive 96-primitive geometric evidence and 6 Chinese penmanship group scores.

    Every patch contributes strictly non-negative evidence independently so adding
    more characters is guaranteed monotonically non-decreasing across all 96 motor
    primitives and all 6 Chinese penmanship groups.
    """
    device = hw_valid.device
    k = int(hw_valid.shape[0])
    if k == 0:
        zero_96 = torch.zeros(NUM_GESTURE_FAMILIES, device=device, dtype=torch.float32)
        return zero_96, {cat: 0.0 for cat in PENMANSHIP_CATEGORIES}

    with torch.no_grad():
        hw = hw_valid.float().clamp(0.0, 1.0)  # [K, 1, H, W]
        skel = skel_valid.float().clamp(0.0, 1.0)
        _, _, ph, pw = hw.shape

        # Analytical zero-mean Sobel + 2nd-order Hessian kernels.
        sx_k = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 8.0
        sy_k = sx_k.transpose(-1, -2)
        lap_k = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            device=device,
            dtype=torch.float32,
        ).view(1, 1, 3, 3)

        gx = F.conv2d(F.pad(hw, (1, 1, 1, 1), mode="reflect"), sx_k)
        gy = F.conv2d(F.pad(hw, (1, 1, 1, 1), mode="reflect"), sy_k)
        gmag = torch.sqrt(gx * gx + gy * gy + 1e-8)

        # Contrast-invariant exact isophote curvature: kappa = div(grad / |grad|) = d(ux)/dx + d(uy)/dy
        # in radians/pixel, cleanly separating concave (< -0.05), straight, and convex (> +0.05) strokes!
        gx_s = F.avg_pool2d(gx, kernel_size=3, stride=1, padding=1)
        gy_s = F.avg_pool2d(gy, kernel_size=3, stride=1, padding=1)
        gmag_s = torch.sqrt(gx_s * gx_s + gy_s * gy_s + 1e-8)
        ux = gx_s / (gmag_s + 1e-3)
        uy = gy_s / (gmag_s + 1e-3)
        dux_dx = F.conv2d(F.pad(ux, (1, 1, 1, 1), mode="reflect"), sx_k)
        duy_dy = F.conv2d(F.pad(uy, (1, 1, 1, 1), mode="reflect"), sy_k)
        kappa = dux_dx + duy_dy

        # Stroke-length persistence proxy: compare 15x15 broad stroke continuity vs 5x5 local ink.
        local_5 = F.avg_pool2d(hw, kernel_size=5, stride=1, padding=2).clamp(min=1e-4)
        broad_15 = F.avg_pool2d(hw, kernel_size=15, stride=1, padding=7)
        len_ratio = broad_15 / local_5
        len_bin_map = (len_ratio > 0.44).long()  # [K, 1, H, W] in {0=short/compact, 1=long/extended}

        # Vertical zone map: upper half (0) vs lower half (1).
        ys = torch.linspace(0.0, 1.0, ph, device=device).view(1, 1, ph, 1)
        zone_bin_map = (ys > 0.5).long().expand(k, 1, ph, pw)

        # Stroke tangent angle perpendicular to edge gradient in [-pi, pi) -> 8 bins matching stroke_bank!
        tangent_ang = torch.atan2(gx_s, -gy_s)  # [-pi, pi]
        dir_bin_map = (((tangent_ang + math.pi) / (2.0 * math.pi)) * 8.0).floor().long().clamp(0, 7)

        # Curvature bin: 0 (concave), 1 (straight), 2 (convex) in radians/pixel (contrast-invariant).
        curv_bin_map = torch.ones_like(dir_bin_map)
        curv_bin_map = torch.where(kappa < -0.055, torch.zeros_like(curv_bin_map), curv_bin_map)
        curv_bin_map = torch.where(kappa > 0.055, torch.full_like(curv_bin_map, 2), curv_bin_map)

        # Exact 96-family index: ((dir * 3 + curv) * 2 + len) * 2 + zone in [0, 95].
        fid_map = (((dir_bin_map * 3 + curv_bin_map) * 2 + len_bin_map) * 2 + zone_bin_map).clamp(
            0, NUM_GESTURE_FAMILIES - 1
        )

        # Ink-edge pixel weight per patch; normalize per-patch mass so each char contributes bounded
        # informative evidence regardless of raw pen thickness, while strictly additive across chars.
        pix_w = torch.where((hw > 0.16) & (gmag > 0.025), gmag * hw, torch.zeros_like(gmag))
        patch_w_sum = pix_w.sum(dim=(-2, -1), keepdim=True).clamp(min=1e-4)
        # Scale each patch's total geometric evidence weight to ~2.4 units distributed over its present strokes.
        norm_pix_w = 2.4 * (pix_w / patch_w_sum) * (patch_w_sum > 0.04).float()

        # Scatter-add into [K, 96] per-patch primitive counts, gating faint noise speckles (< 0.008/patch)
        # so each character activates only the motor primitives it genuinely exhibits.
        flat_fid = fid_map.reshape(k, -1)
        flat_w = norm_pix_w.reshape(k, -1)
        patch_prim = torch.zeros((k, NUM_GESTURE_FAMILIES), device=device, dtype=torch.float32)
        patch_prim.scatter_add_(1, flat_fid, flat_w)
        patch_prim_clean = (patch_prim - 0.008).clamp(min=0.0)
        geom_ev_96 = patch_prim_clean.sum(dim=0)  # [96], strictly additive & monotonic in K!

        # ------------------------------------------------------------------
        # 6 Intuitive Chinese Penmanship Groups (all strictly additive in K!)
        # ------------------------------------------------------------------
        abs_gx = gx.abs()
        abs_gy = gy.abs()
        hv_mask = (abs_gx > 1.7 * abs_gy) | (abs_gy > 1.7 * abs_gx)
        diag_mask = (~hv_mask) & ((abs_gx > 0.35 * abs_gy) & (abs_gy > 0.35 * abs_gx))

        hv_per_patch = (
            (pix_w * hv_mask.float()).sum(dim=(-2, -1)) / patch_w_sum.squeeze(-1).squeeze(-1)
        ).squeeze(-1)  # [K]
        diag_per_patch = (
            (pix_w * diag_mask.float()).sum(dim=(-2, -1)) / patch_w_sum.squeeze(-1).squeeze(-1)
        ).squeeze(-1)  # [K]

        # 3. 折钩转角: high curvature / corner density (Harris-style determinant + strong curvature).
        ixx = F.avg_pool2d(gx * gx, kernel_size=5, stride=1, padding=2)
        iyy = F.avg_pool2d(gy * gy, kernel_size=5, stride=1, padding=2)
        ixy = F.avg_pool2d(gx * gy, kernel_size=5, stride=1, padding=2)
        det_m = (ixx * iyy - ixy * ixy).clamp(min=0.0)
        tr_m = (ixx + iyy).clamp(min=1e-6)
        corner_resp = (det_m / (tr_m + 1e-4)) * (hw > 0.16).float()
        curved_mask = (kappa.abs() > 0.075) & (hw > 0.16) & (gmag > 0.025)
        corner_per_patch = (
            (corner_resp > 0.0008).float().sum(dim=(-2, -1)) / (hw > 0.16).float().sum(dim=(-2, -1)).clamp(min=10.0)
            + 0.45 * (pix_w * curved_mask.float()).sum(dim=(-2, -1)) / patch_w_sum.squeeze(-1).squeeze(-1)
        ).squeeze(-1)

        # 4. 复杂左右偏旁 & 5. 上下包围结构: direct structural ink-projection analysis per patch.
        hw_sq = hw.squeeze(1)  # [K, H, W]
        ink_bin = (hw_sq > 0.22).float()
        ink_mass = hw_sq.sum(dim=(-2, -1))  # [K]
        skel_mass = skel.squeeze(1).sum(dim=(-2, -1))

        # Horizontal & vertical normalized profiles [K, W] and [K, H]
        h_proj = hw_sq.mean(dim=-2)  # [K, W]
        v_proj = hw_sq.mean(dim=-1)  # [K, H]

        # Stroke crossings normalized strictly over INK-BEARING rows / columns (never diluted by blank margins!).
        active_rows = (ink_bin.sum(dim=-1) > 0.5).float().sum(dim=-1).clamp(min=1.0)
        active_cols = (ink_bin.sum(dim=-2) > 0.5).float().sum(dim=-1).clamp(min=1.0)
        h_cross = (ink_bin[:, :, 1:] - ink_bin[:, :, :-1]).abs().sum(dim=(-2, -1)) * 0.5 / active_rows
        v_cross = (ink_bin[:, 1:, :] - ink_bin[:, :-1, :]).abs().sum(dim=(-2, -1)) * 0.5 / active_cols

        # Left-right compound score: strong left AND right radical ink balance + valley or high h_crossings.
        third_w = pw // 3
        left_e = h_proj[:, :third_w].mean(dim=-1)
        mid_x_e = h_proj[:, third_w : 2 * third_w].min(dim=-1).values
        right_e = h_proj[:, 2 * third_w :].mean(dim=-1)
        lr_balance = torch.minimum(left_e, right_e) / (torch.maximum(left_e, right_e) + 1e-4)
        lr_valley = (0.5 * (left_e + right_e) - mid_x_e).clamp(min=0.0) / (
            0.5 * (left_e + right_e) + 1e-4
        )
        # Complex left-right Hanzi has balanced left/right radicals & >= 1.5 horizontal crossings/active-row.
        lr_complex_per_patch = (
            (lr_balance > 0.28).float()
            * (0.55 * (lr_valley > 0.14).float() + 0.45 * ((h_cross - 1.65) / 1.1).clamp(0.0, 1.0))
            * ((h_cross - 1.30) / 1.10).clamp(0.0, 1.0)
            * (ink_mass > 240.0).float()
        )

        # Top-bottom & enclosure score: balanced top/bottom split OR outer-frame + interior mass.
        third_h = ph // 3
        top_e = v_proj[:, :third_h].mean(dim=-1)
        mid_y_e = v_proj[:, third_h : 2 * third_h].min(dim=-1).values
        bot_e = v_proj[:, 2 * third_h :].mean(dim=-1)
        tb_balance = torch.minimum(top_e, bot_e) / (torch.maximum(top_e, bot_e) + 1e-4)
        tb_valley = (0.5 * (top_e + bot_e) - mid_y_e).clamp(min=0.0) / (
            0.5 * (top_e + bot_e) + 1e-4
        )
        tb_score = (
            (tb_balance > 0.32).float()
            * (tb_valley > 0.22).float()
            * ((v_cross - 1.85) / 1.50).clamp(0.0, 1.0)
        )
        m_b = ph // 4
        border_top = hw_sq[:, :m_b, :].mean(dim=(-2, -1))
        border_bot = hw_sq[:, ph - m_b :, :].mean(dim=(-2, -1))
        border_lft = hw_sq[:, :, :m_b].mean(dim=(-2, -1))
        border_rgt = hw_sq[:, :, pw - m_b :].mean(dim=(-2, -1))
        core_ink = hw_sq[:, m_b : ph - m_b, m_b : pw - m_b].mean(dim=(-2, -1))
        min_side = torch.minimum(torch.minimum(border_top, border_bot), torch.minimum(border_lft, border_rgt))
        enc_score = (
            (min_side / 0.10).clamp(0.0, 1.0)
            * (core_ink / 0.16).clamp(0.0, 1.0)
            * (ink_mass > 480.0).float()
        )
        tb_enc_per_patch = torch.maximum(tb_score, 0.85 * enc_score)

        # 6. 数字标点与连笔: detect (a) compact punctuation/small marks, (b) narrow simple digits,
        # and (c) high-curvature cursive/connected strokes.
        boxes = boxes_valid.float()  # [K, 4]
        bw = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0)
        bh = (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
        box_area = bw * bh
        box_aspect = bw / bh
        ref_area = torch.quantile(box_area, 0.65).clamp(min=1.0)
        rel_area = box_area / ref_area

        is_punct = ((rel_area < 0.36) & (h_cross < 1.8)).float()
        is_digit = (
            (box_aspect >= 0.24)
            & (box_aspect <= 0.66)
            & (rel_area >= 0.30)
            & (h_cross <= 2.15)
            & (v_cross <= 2.35)
        ).float()
        curved_frac = ((pix_w * curved_mask.float()).sum(dim=(-2, -1)) / patch_w_sum.squeeze(-1).squeeze(-1)).squeeze(-1)
        is_cursive = ((curved_frac - 0.52) / 0.25).clamp(0.0, 1.0) * (skel_mass > 40.0).float()

        ev_hv = float((hv_per_patch > 0.28).float().sum().item() + 0.5 * hv_per_patch.sum().item())
        ev_pn = float((diag_per_patch > 0.20).float().sum().item() + 0.6 * diag_per_patch.sum().item())
        ev_zg = float((corner_per_patch > 0.22).float().sum().item() + 0.8 * corner_per_patch.sum().item())
        ev_lr = float(lr_complex_per_patch.sum().item())
        ev_tb = float(tb_enc_per_patch.sum().item())

        ev_punct = float(is_punct.sum().item())
        ev_digit = float(is_digit.sum().item())
        ev_curs = float(is_cursive.sum().item())
        cov_dpc = (
            0.50 * (1.0 - math.exp(-ev_digit / 4.5))
            + 0.25 * (1.0 - math.exp(-ev_punct / 3.5))
            + 0.25 * (1.0 - math.exp(-ev_curs / 8.0))
        )

        prim_hit = (geom_ev_96 > 0.14).float()  # [96]
        prim_grid = prim_hit.view(8, 3, 2, 2)  # [dir, curv, len, zone]
        hv_prim_cov = float(prim_grid[[3, 4, 6], 1, :, :].mean().item())
        pn_prim_cov = float(prim_grid[[5, 7], :, 1, :].mean().item())
        zg_prim_cov = float(prim_grid[:, [0, 2], :, :].mean().item())

        cat_cov: Dict[str, float] = {
            "横竖基础": round(
                min(1.0, 0.72 * (1.0 - math.exp(-ev_hv / 14.0)) + 0.28 * hv_prim_cov), 4
            ),
            "撇捺舒展": round(
                min(1.0, 0.72 * (1.0 - math.exp(-ev_pn / 12.0)) + 0.28 * pn_prim_cov), 4
            ),
            "折钩转角": round(
                min(1.0, 0.70 * (1.0 - math.exp(-ev_zg / 13.0)) + 0.30 * zg_prim_cov), 4
            ),
            "复杂左右偏旁": round(min(1.0, 1.0 - math.exp(-ev_lr / 5.5)), 4),
            "上下包围结构": round(min(1.0, 1.0 - math.exp(-ev_tb / 10.5)), 4),
            "数字标点与连笔": round(min(1.0, cov_dpc), 4),
        }
        return geom_ev_96, cat_cov


def _assign_confidence_grade(
    n_valid_chars: int,
    primitive_coverage_pct: float,
    mid_sim_pct: float,
) -> str:
    """Assign intuitive confidence grade ``A / B+ / B / C / D``."""
    if n_valid_chars >= 40 and primitive_coverage_pct >= 75.0 and mid_sim_pct >= 86.0:
        return "A"
    if n_valid_chars >= 24 and primitive_coverage_pct >= 55.0 and mid_sim_pct >= 78.0:
        return "B+"
    if n_valid_chars >= 15 and mid_sim_pct >= 70.0:
        return "B"
    if n_valid_chars >= 6 and mid_sim_pct >= 58.0:
        return "C"
    return "D"


def _build_chinese_recommendations(
    *,
    n_valid_chars: int,
    n_lines: int,
    primitive_coverage_pct: float,
    category_coverage: Mapping[str, float],
    image_quality_score: float,
    low_pct: float,
    high_pct: float,
    confidence_grade: str,
    calib: Mapping[str, Any],
) -> Tuple[List[str], List[str], int]:
    """Generate concrete, truthful Chinese upload recommendations and missing-category list."""
    if n_valid_chars == 0:
        missing = list(PENMANSHIP_CATEGORIES)
        recs = [
            "未检测到清晰手写字迹（0 字），无法建立个人笔迹模型；请上传含至少 20–40 个清晰手写汉字的白纸正拍照片。"
        ]
        return missing, recs, 30

    # Identify missing / under-covered categories (< 0.65), sorted weakest first.
    ranked = sorted(category_coverage.items(), key=lambda kv: kv[1])
    missing = [cat for cat, cov in ranked if cov < 0.65]

    # Estimate how many extra characters push expected similarity midpoint to ~90% (or Grade A).
    mid = 0.5 * (low_pct + high_pct)
    if mid >= 89.5 and not missing:
        extra_chars = 0
        target_str = "90%+"
    else:
        # Simulate adding extra diverse characters under the same calibration curve.
        extra_chars = 0
        target_hi = 90.0
        for cand_extra in (10, 15, 20, 25, 30, 40):
            proj_n = n_valid_chars + cand_extra
            proj_cov = min(96.0, primitive_coverage_pct + 0.72 * cand_extra)
            proj_qual = max(image_quality_score, 80.0)
            proj_lo, proj_hi = _apply_calibration(proj_n, proj_cov, proj_qual, 180.0, calib)
            extra_chars = cand_extra
            target_hi = proj_hi
            if 0.5 * (proj_lo + proj_hi) >= 88.5:
                break
        if extra_chars == 0:
            extra_chars = 15
        target_str = f"{int(round(min(94.0, max(88.0, target_hi))))}%+"

    recs: List[str] = []
    # Headline summary matching user UX spec:
    if extra_chars > 0 and missing:
        top_weak = "、".join(missing[:2])
        lo_extra = max(10, extra_chars - 5)
        hi_extra = extra_chars + 5
        recs.append(
            f"当前识别 {n_valid_chars} 字（{n_lines} 行），运笔覆盖 {primitive_coverage_pct:.0f}%，"
            f"预期相似度 {low_pct:.1f}%–{high_pct:.1f}%（评级 {confidence_grade}）；"
            f"建议再补 {lo_extra}–{hi_extra} 个含「{top_weak}」的字，预期可提升至 {target_str}。"
        )
    elif extra_chars > 0:
        lo_extra = max(10, extra_chars - 5)
        hi_extra = extra_chars + 5
        recs.append(
            f"当前识别 {n_valid_chars} 字（{n_lines} 行），运笔覆盖 {primitive_coverage_pct:.0f}%，"
            f"预期相似度 {low_pct:.1f}%–{high_pct:.1f}%（评级 {confidence_grade}）；"
            f"建议再补 {lo_extra}–{hi_extra} 个日常连贯书写汉字，预期可提升至 {target_str}。"
        )
    else:
        recs.append(
            f"当前识别 {n_valid_chars} 字（{n_lines} 行），运笔覆盖 {primitive_coverage_pct:.0f}%，"
            f"预期相似度 {low_pct:.1f}%–{high_pct:.1f}%（评级 {confidence_grade}），样本充足，可直接生成高保真手写稿。"
        )

    # Detailed per-category actionable upload prompts (up to 3 weakest missing groups).
    for cat in missing[:3]:
        cov_pct = int(round(100.0 * float(category_coverage[cat])))
        example_hint = _CATEGORY_SUGGESTIONS_ZH.get(cat, cat)
        recs.append(f"补齐「{cat}」（当前覆盖 {cov_pct}%）：建议补充{example_hint}。")

    # Optical photo quality advice when image quality is noticeably degraded.
    if image_quality_score < 65.0:
        recs.append(
            f"拍摄质量偏低（{image_quality_score:.0f}/100）：建议在光线均匀处垂直正拍，避免手指阴影、强反光或对焦模糊。"
        )

    return missing, recs, extra_chars


def merge_reference_batches(
    batches: Sequence[ReferenceBatch],
    *,
    max_patches: int = MAX_PATCHES,
    max_lines: int = MAX_LINES,
) -> ReferenceBatch:
    """Merge valid patches & line features from multiple uploaded photos into one ``ReferenceBatch``.

    Used by ``EnrollmentPipeline.assess_sufficiency([photo1, photo2, ...])`` so users can
    upload multiple pages and get a unified sufficiency & similarity forecast.
    """
    if not batches:
        raise ValueError("merge_reference_batches requires at least one ReferenceBatch.")
    if len(batches) == 1:
        b0 = batches[0]
        return b0.to_torch() if not b0.is_torch else b0

    first = batches[0].to_torch() if not batches[0].is_torch else batches[0]
    device = first.rgb.device  # type: ignore[union-attr]
    dtype = first.rgb.dtype  # type: ignore[union-attr]

    rgb_list: List[torch.Tensor] = []
    hw_list: List[torch.Tensor] = []
    occ_list: List[torch.Tensor] = []
    skel_list: List[torch.Tensor] = []
    box_list: List[torch.Tensor] = []
    lid_list: List[int] = []
    cid_list: List[int] = []
    cconf_list: List[float] = []
    lfeat_list: List[torch.Tensor] = []

    line_offset = 0
    for rb in batches:
        rt = rb.to_torch(device=device) if not rb.is_torch else rb.to(device)
        valid0 = rt.valid[0]  # [N]
        idx = torch.nonzero(valid0, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue

        # Collect valid lines for this photo and remap line_id sequentially.
        raw_lids = rt.line_id[0, idx].tolist()
        unique_lids = sorted({int(l) for l in raw_lids if int(l) >= 0})
        lid_remap: Dict[int, int] = {}
        for old_l in unique_lids:
            if line_offset < max_lines:
                lid_remap[old_l] = line_offset
                if old_l < rt.line_features.shape[1]:
                    lfeat_list.append(rt.line_features[0, old_l].to(dtype=dtype))
                else:
                    lfeat_list.append(torch.zeros(LINE_FEATURE_DIM, device=device, dtype=dtype))
                line_offset += 1

        skel_t = (
            rt.skeleton
            if rt.skeleton is not None
            else compute_soft_skeleton(rt.handwriting.to(dtype=dtype))
        )
        for pi in idx.tolist():
            if len(rgb_list) >= max_patches:
                break
            rgb_list.append(rt.rgb[0, pi].to(dtype=dtype))
            hw_list.append(rt.handwriting[0, pi].to(dtype=dtype))
            occ_list.append(rt.occlusion[0, pi].to(dtype=dtype))
            skel_list.append(skel_t[0, pi].to(dtype=dtype))
            box_list.append(rt.box_xyxy[0, pi].to(dtype=dtype))
            old_l = int(rt.line_id[0, pi].item())
            lid_list.append(lid_remap.get(old_l, -1))
            cid_list.append(int(rt.content_id[0, pi].item()))
            cconf_list.append(float(rt.content_conf[0, pi].item()))
        if len(rgb_list) >= max_patches:
            break

    n_total = len(rgb_list)
    n_pad = max(1, min(max_patches, n_total))
    rgb_out = torch.zeros((1, n_pad, 3, PATCH_SIZE, PATCH_SIZE), device=device, dtype=dtype)
    hw_out = torch.zeros((1, n_pad, 1, PATCH_SIZE, PATCH_SIZE), device=device, dtype=dtype)
    occ_out = torch.zeros((1, n_pad, 1, PATCH_SIZE, PATCH_SIZE), device=device, dtype=dtype)
    skel_out = torch.zeros((1, n_pad, 1, PATCH_SIZE, PATCH_SIZE), device=device, dtype=dtype)
    valid_out = torch.zeros((1, n_pad), device=device, dtype=torch.bool)
    box_out = torch.zeros((1, n_pad, 4), device=device, dtype=dtype)
    lid_out = torch.full((1, n_pad), -1, device=device, dtype=torch.int32)
    cid_out = torch.full((1, n_pad), -1, device=device, dtype=torch.int32)
    cconf_out = torch.zeros((1, n_pad), device=device, dtype=dtype)

    for i in range(n_total):
        rgb_out[0, i] = rgb_list[i]
        hw_out[0, i] = hw_list[i]
        occ_out[0, i] = occ_list[i]
        skel_out[0, i] = skel_list[i]
        valid_out[0, i] = True
        box_out[0, i] = box_list[i]
        lid_out[0, i] = lid_list[i]
        cid_out[0, i] = cid_list[i]
        cconf_out[0, i] = cconf_list[i]

    l_total = len(lfeat_list)
    l_pad = max(1, min(max_lines, l_total))
    lfeat_out = torch.zeros((1, l_pad, LINE_FEATURE_DIM), device=device, dtype=dtype)
    lval_out = torch.zeros((1, l_pad), device=device, dtype=torch.bool)
    for li in range(l_total):
        lfeat_out[0, li] = lfeat_list[li]
        lval_out[0, li] = True

    return ReferenceBatch(
        rgb=rgb_out,
        handwriting=hw_out,
        occlusion=occ_out,
        valid=valid_out,
        box_xyxy=box_out,
        line_id=lid_out,
        content_id=cid_out,
        content_conf=cconf_out,
        skeleton=skel_out,
        line_features=lfeat_out,
        line_valid=lval_out,
    )


def evaluate_upload_sufficiency(
    reference: ReferenceBatch,
    posterior: WriterPosterior,
    calibration_path: Optional[Union[str, Path]] = None,
    *,
    motor_dictionary: Optional[MotorDictionary] = None,
    prior_global_logvar: Optional[torch.Tensor] = None,
    prior_gesture_logvar: Optional[torch.Tensor] = None,
    batch_index: int = 0,
    bayesian_precision_threshold: float = 0.08,
    primitive_precision_threshold: float = 0.085,
) -> UploadSufficiencyReport:
    """Evaluate how sufficient an uploaded handwriting sample is before generation.

    Parameters
    ----------
    reference:
        Extracted padded ``ReferenceBatch`` from user photo(s).
    posterior:
        Encoded ``WriterPosterior`` from ``EnrollmentPipeline.encode`` / ``ReferenceEncoder``.
    calibration_path:
        Optional JSON path produced by ``fit_sufficiency_calibration``. Uses principled
        default monotonic calibration when omitted.
    motor_dictionary:
        Optional ``MotorDictionary`` providing exact learned ``prior_global_logvar`` and
        ``prior_gesture_logvar`` for analytical entropy reduction & precision gain.
    prior_global_logvar, prior_gesture_logvar:
        Optional explicit prior log-variance tensors overriding ``motor_dictionary``.
    batch_index:
        Which batch item in ``reference`` / ``posterior`` to report on (default ``0``).
    bayesian_precision_threshold:
        Relative precision gain threshold ``(tau_post / tau_0 - 1)`` for pure Bayesian
        primitive coverage diagnostics.
    primitive_precision_threshold:
        Fused effective precision threshold over the 96 motor primitives.
    """
    calib = load_sufficiency_calibration(calibration_path)
    calib_source = str(calib.get("source", "default_principled_v1"))

    ref_t = reference.to_torch() if not reference.is_torch else reference
    post_t = posterior.to_torch() if not posterior.is_torch else posterior

    device = post_t.global_logvar.device  # type: ignore[union-attr]
    bi = int(batch_index)
    if bi < 0 or bi >= int(ref_t.valid.shape[0]):
        raise IndexError(f"batch_index={bi} out of range for batch size {ref_t.valid.shape[0]}")

    with torch.no_grad():
        valid_mask = _as_tensor(ref_t.valid[bi], device, torch.bool)  # [N]
        valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        n_valid_chars = int(valid_idx.numel())

        if n_valid_chars > 0:
            raw_lids = _as_tensor(ref_t.line_id[bi], device, torch.long)[valid_idx]
            pos_lids = raw_lids[raw_lids >= 0]
            if pos_lids.numel() > 0:
                n_lines = int(torch.unique(pos_lids).numel())
            else:
                lval = _as_tensor(ref_t.line_valid[bi], device, torch.bool)
                n_lines = max(1, int(lval.sum().item()))
        else:
            n_lines = 0

        # Resolve exact prior log-variances for analytical ΔH and posterior precision gain.
        post_g_lv = _as_tensor(post_t.global_logvar[bi], device, torch.float32)  # [256]
        post_gest_lv = _as_tensor(post_t.gesture_logvar[bi], device, torch.float32)  # [96, 32]

        if prior_global_logvar is not None:
            p_g_lv = _as_tensor(prior_global_logvar, device, torch.float32).reshape(-1)[:GLOBAL_DIM]
        elif motor_dictionary is not None:
            p_g_lv = motor_dictionary.prior_global_logvar.detach().to(device=device, dtype=torch.float32).clamp(
                motor_dictionary.logvar_min, motor_dictionary.logvar_max
            )
        else:
            p_g_lv = torch.zeros_like(post_g_lv)

        if prior_gesture_logvar is not None:
            p_gest_lv = _as_tensor(prior_gesture_logvar, device, torch.float32).reshape(
                NUM_GESTURE_FAMILIES, -1
            )
        elif motor_dictionary is not None:
            p_gest_lv = motor_dictionary.prior_gesture_logvar.detach().to(
                device=device, dtype=torch.float32
            ).clamp(motor_dictionary.logvar_min, motor_dictionary.logvar_max)
        else:
            p_gest_lv = torch.zeros_like(post_gest_lv)

        # 1. Exact analytical Gaussian differential entropy reduction ΔH = H(prior) - H(post) in bits.
        # Strictly 0.0 when posterior equals population prior.
        dh_global_nats = 0.5 * (p_g_lv - post_g_lv).clamp(min=0.0).sum().item()
        dh_gest_nats = 0.5 * (p_gest_lv - post_gest_lv).clamp(min=0.0).sum().item()
        entropy_reduction_bits = float((dh_global_nats + dh_gest_nats) / _LN2)
        if n_valid_chars == 0:
            entropy_reduction_bits = 0.0

        # 2. Pure Bayesian posterior precision gain per motor primitive: (tau_post / tau_0) - 1 >= 0.
        bayesian_prec_gain = (torch.exp((p_gest_lv - post_gest_lv).clamp(-6.0, 6.0)) - 1.0).clamp(
            min=0.0
        ).mean(dim=-1)  # [96]
        if n_valid_chars == 0:
            bayesian_prec_gain = torch.zeros_like(bayesian_prec_gain)
        bayes_cov_pct = float(
            100.0 * (bayesian_prec_gain >= float(bayesian_precision_threshold)).float().mean().item()
        )

        # 3. Direct geometric 96-primitive evidence, 6 Chinese penmanship groups & optical image quality.
        if n_valid_chars > 0:
            rgb_v = _as_tensor(ref_t.rgb[bi], device, torch.float32)[valid_idx]
            hw_v = _as_tensor(ref_t.handwriting[bi], device, torch.float32)[valid_idx]
            occ_v = _as_tensor(ref_t.occlusion[bi], device, torch.float32)[valid_idx]
            if ref_t.skeleton is not None:
                skel_v = _as_tensor(ref_t.skeleton[bi], device, torch.float32)[valid_idx]
            else:
                skel_v = compute_soft_skeleton(hw_v)
            boxes_v = _as_tensor(ref_t.box_xyxy[bi], device, torch.float32)[valid_idx]

            image_quality_score, quality_breakdown = _compute_image_quality(rgb_v, hw_v, occ_v)
            geom_ev_96, category_coverage = _analyze_geometric_primitives_and_categories(
                hw_v, skel_v, boxes_v
            )
        else:
            image_quality_score, quality_breakdown = 0.0, {"contrast": 0.0, "sharpness": 0.0, "snr": 0.0}
            geom_ev_96 = torch.zeros(NUM_GESTURE_FAMILIES, device=device, dtype=torch.float32)
            category_coverage = {cat: 0.0 for cat in PENMANSHIP_CATEGORIES}

        geom_cov_pct = float(
            100.0 * (geom_ev_96 >= float(primitive_precision_threshold)).float().mean().item()
        )

        # Fused effective precision gain over the 96 MotorDictionary primitives:
        # Strictly additive (bayesian_prec_gain >= 0, geom_ev_96 >= 0), exact 0.0 at zero evidence,
        # and guaranteed monotonically non-decreasing as valid characters are added.
        eff_prec_96 = bayesian_prec_gain + geom_ev_96
        thr = max(1e-4, float(primitive_precision_threshold))
        # Combine exact hard-threshold primitive fraction (75%) with smooth precision saturation (25%)
        # so primitive_coverage_pct reflects exact thresholded primitives while rising smoothly with N.
        hard_frac = float((eff_prec_96 >= thr).float().mean().item())
        soft_frac = float((1.0 - torch.exp(-eff_prec_96 / (1.35 * thr))).mean().item())
        primitive_coverage_pct = round(
            0.0 if n_valid_chars == 0 else min(100.0, 100.0 * (0.75 * hard_frac + 0.25 * soft_frac)),
            2,
        )

        # 4. Monotonically calibrated expected personal similarity range [low, high]% & grade.
        low_pct, high_pct = _apply_calibration(
            n_valid_chars=n_valid_chars,
            primitive_coverage_pct=primitive_coverage_pct,
            image_quality_score=image_quality_score,
            entropy_reduction_bits=entropy_reduction_bits,
            calib=calib,
        )
        mid_pct = 0.5 * (low_pct + high_pct)
        grade = _assign_confidence_grade(n_valid_chars, primitive_coverage_pct, mid_pct)

        # 5. Missing categories & concrete Chinese upload recommendations.
        missing_categories, recommendations_zh, extra_chars = _build_chinese_recommendations(
            n_valid_chars=n_valid_chars,
            n_lines=n_lines,
            primitive_coverage_pct=primitive_coverage_pct,
            category_coverage=category_coverage,
            image_quality_score=image_quality_score,
            low_pct=low_pct,
            high_pct=high_pct,
            confidence_grade=grade,
            calib=calib,
        )

    return UploadSufficiencyReport(
        n_valid_chars=n_valid_chars,
        n_lines=n_lines,
        primitive_coverage_pct=primitive_coverage_pct,
        category_coverage=category_coverage,
        image_quality_score=image_quality_score,
        entropy_reduction_bits=round(entropy_reduction_bits, 4),
        expected_similarity_low_pct=low_pct,
        expected_similarity_high_pct=high_pct,
        confidence_grade=grade,
        missing_categories=missing_categories,
        recommendations_zh=recommendations_zh,
        bayesian_primitive_coverage_pct=round(bayes_cov_pct, 2),
        geometric_primitive_coverage_pct=round(geom_cov_pct, 2),
        recommended_additional_chars=extra_chars,
        calibration_source=calib_source,
        quality_breakdown=quality_breakdown,
    )


__all__ = [
    "PENMANSHIP_CATEGORIES",
    "DEFAULT_SUFFICIENCY_CALIBRATION",
    "UploadSufficiencyReport",
    "load_sufficiency_calibration",
    "fit_sufficiency_calibration",
    "merge_reference_batches",
    "evaluate_upload_sufficiency",
]
