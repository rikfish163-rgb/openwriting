#!/usr/bin/env python3
"""Automatic Aesthetic Quality Curation (`Tier-S` / `Tier-A` / `Tier-B`) for CASIA Corpora.

Scores writers and text lines from:
  - ``CASIA-OLHWDB 2.x`` online HDF5 archives (``train_val_909_100/*.h5``)
  - ``CASIA-HWDB2-line`` offline Parquet shards (``casia_hwdb2_line/**/*.parquet``)

Using a deterministic 3-signal **Penmanship Quality Index (PQI)** in ``[0.0, 1.0]``:
  1. ``stroke_smoothness``: low trajectory jerk & smooth-stretch angle jitter while
     preserving genuine calligraphic corners (turning angle > 48°), or clean contour
     smoothness / low micro-speckle noise on offline line images.
  2. ``structural_balance``: healthy character aspect ratios, cohesive stroke/radical
     layout (penalizing tangled overlap/collapsed blobs), and natural human size/baseline
     rhythm (penalizing wild messy scrawl).
  3. ``ocr_car`` (optional via ``rapidocr_onnxruntime``): legibility Character Accuracy Rate
     ``clamp(1 - CER, 0, 1)`` against ground-truth text.

Ranks writers deterministically into three aesthetic tiers:
  - ``Tier-S`` (Top 30%): default sampling weight ``3.0``
  - ``Tier-A`` (Mid 40%): default sampling weight ``1.0``
  - ``Tier-B`` (Bottom 30% messy/ugly): default sampling weight ``0.15``

Writes ``aesthetic_tiers_manifest.json`` for direct consumption by Phase 4 Aesthetic SFT
(``train_motorflow_colab.py`` / ``train_hybrid_colab.py``) and Preference RM training
(``train_preference_rm_colab.py``).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.benchmark.metrics import character_error_rate
from openwriting.verification.human_critic import (
    LINE_STRIP_H,
    LINE_STRIP_W,
    _segment_strip_character_boxes,
    normalize_image_to_ink_strip,
)

DEFAULT_TIER_WEIGHTS: dict[str, float] = {
    "Tier-S": 3.0,
    "Tier-A": 1.0,
    "Tier-B": 0.15,
}

CORNER_ANGLE_DEG: float = 48.0


@dataclass(frozen=True)
class LineQualityScore:
    """Deterministic 3-signal Penmanship Quality Index for one text line."""

    line_id: str
    writer_id: str
    source: str
    stroke_smoothness: float
    structural_balance: float
    ocr_car: float | None
    pqi: float
    num_chars: int = 0
    text_len: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def combine_pqi(
    stroke_smoothness: float,
    structural_balance: float,
    ocr_car: float | None = None,
) -> float:
    """Combine the 3 PQI signals into a calibrated ``[0.0, 1.0]`` score."""
    s = float(np.clip(stroke_smoothness, 0.0, 1.0))
    b = float(np.clip(structural_balance, 0.0, 1.0))
    if ocr_car is None:
        return round(float(np.clip(0.55 * s + 0.45 * b, 0.0, 1.0)), 6)
    c = float(np.clip(ocr_car, 0.0, 1.0))
    return round(float(np.clip(0.40 * s + 0.35 * b + 0.25 * c, 0.0, 1.0)), 6)


# ---------------------------------------------------------------------------
# 1. Optional RapidOCR Helper (Honest Unavailable Fallback)
# ---------------------------------------------------------------------------


class _OptionalRapidOCR:
    def __init__(self, enabled: bool = True) -> None:
        self.backend_name = "unavailable"
        self._engine: Any = None
        if not enabled:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore

            self._engine = RapidOCR()
            self.backend_name = "rapidocr_onnxruntime"
        except Exception:
            self._engine = None

    @property
    def available(self) -> bool:
        return self._engine is not None

    def score_car(self, image_uint8: np.ndarray, gt_text: str) -> float | None:
        if not self.available:
            return None
        gt = re.sub(r"\s+", "", str(gt_text or "")).strip()
        if not gt:
            return None
        try:
            res, _ = self._engine(image_uint8)
            pred = "".join(str(r[1]) for r in (res or []) if len(r) >= 2)
            pred = re.sub(r"\s+", "", pred).strip()
            cer = float(character_error_rate(gt, pred))
            return float(np.clip(1.0 - cer, 0.0, 1.0))
        except Exception:
            return None


# ---------------------------------------------------------------------------
# 2. Online Trajectory PQI Scoring (CASIA-OLHWDB 2.x Polylines)
# ---------------------------------------------------------------------------


def _stroke_polyline_smoothness(xy: np.ndarray, corner_deg: float = CORNER_ANGLE_DEG) -> tuple[float, float]:
    """Compute (smoothness_score, corner_ratio) on one 2D stroke polyline ``(T, 2)``.

    Preserves genuine calligraphic corners (turning angle > ``corner_deg``) while
    penalizing jagged Wacom tremor, micro zig-zags, and high 2nd/3rd finite-difference jerk.
    """
    pts = np.asarray(xy, dtype=np.float64)
    if pts.ndim != 2 or len(pts) < 3:
        return 0.80, 0.0

    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=-1)
    keep = seg_lens > 1e-4
    if int(keep.sum()) < 2:
        return 0.78, 0.0

    # Rebuild cleaned non-duplicate polyline
    clean_pts = [pts[0]]
    for idx, ok in enumerate(keep):
        if ok:
            clean_pts.append(pts[idx + 1])
    cpts = np.asarray(clean_pts, dtype=np.float64)
    if len(cpts) < 3:
        return 0.78, 0.0

    v = np.diff(cpts, axis=0)
    v_len = np.linalg.norm(v, axis=-1)
    scale = max(float(np.median(v_len)), 1e-3)
    u = v / np.maximum(v_len[:, None], 1e-6)

    # Turning angles between consecutive steps
    dots = np.clip(np.sum(u[:-1] * u[1:], axis=-1), -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))

    # Genuine calligraphic corners (> 48 deg) are legitimate; count excessive corner density
    is_corner = angles_deg > corner_deg
    corner_ratio = float(is_corner.mean()) if angles_deg.size else 0.0

    # Smooth-interior angle jitter (excluding true corners)
    smooth_angles = angles_deg[~is_corner]
    if smooth_angles.size >= 2:
        angle_jitter = float(np.std(np.diff(smooth_angles))) / 25.0
        mean_bend = float(np.mean(smooth_angles)) / 30.0
    elif smooth_angles.size == 1:
        angle_jitter = float(smooth_angles[0]) / 45.0
        mean_bend = float(smooth_angles[0]) / 30.0
    else:
        angle_jitter = 1.0
        mean_bend = 1.0

    # Normalized discrete jerk (3rd finite difference when >=4 points, else 2nd diff)
    if len(cpts) >= 4:
        d3 = np.diff(cpts, n=3, axis=0)
        jerk = float(np.mean(np.linalg.norm(d3, axis=-1))) / max(scale * 1.6, 1e-3)
    else:
        d2 = np.diff(cpts, n=2, axis=0)
        jerk = float(np.mean(np.linalg.norm(d2, axis=-1))) / max(scale * 1.6, 1e-3)

    # Excess corner penalty: normal Chinese strokes have <= 18% sharp vertices; jagged tremor has >30%
    excess_corners = max(0.0, corner_ratio - 0.18) * 3.2
    penalty = 0.45 * jerk + 0.35 * angle_jitter + 0.15 * mean_bend + excess_corners
    smoothness = float(math.exp(-max(0.0, penalty)))
    return float(np.clip(smoothness, 0.0, 1.0)), corner_ratio


def score_online_char_strokes_quality(
    char_strokes: Sequence[Sequence[np.ndarray]],
) -> tuple[float, float]:
    """Compute ``(stroke_smoothness, structural_balance)`` across characters in an online line.

    ``char_strokes`` is a list of characters, each a list of ``(T_i, 2)`` stroke polylines.
    """
    smooth_vals: list[float] = []
    aspect_scores: list[float] = []
    cohesion_scores: list[float] = []
    char_heights: list[float] = []
    char_baselines: list[float] = []

    for strokes in char_strokes:
        valid_st = [np.asarray(st, dtype=np.float64) for st in strokes if len(st) >= 2]
        if not valid_st:
            continue
        for st in valid_st:
            sm, _ = _stroke_polyline_smoothness(st)
            smooth_vals.append(sm)

        all_pts = np.concatenate(valid_st, axis=0)
        mn = all_pts.min(axis=0)
        mx = all_pts.max(axis=0)
        cw = max(float(mx[0] - mn[0]), 1e-3)
        ch = max(float(mx[1] - mn[1]), 1e-3)
        char_heights.append(ch)
        char_baselines.append(float(mx[1]))

        # Aspect ratio health (graceful Chinese glyphs sit near w/h in [0.55, 1.45])
        log_ar = math.log(np.clip(cw / ch, 0.15, 6.0))
        aspect_scores.append(float(math.exp(-(log_ar**2) / 0.55)))

        # Structural cohesion: total ink path length vs bbox diagonal (excessive scribble tangle hurts)
        diag = max(math.hypot(cw, ch), 1e-3)
        total_len = sum(float(np.sum(np.linalg.norm(np.diff(st, axis=0), axis=-1))) for st in valid_st)
        density = total_len / diag
        # Normal Chinese glyphs have density ~ 1.5..6.5; wild overlapping scribble has > 8.5 or < 0.7
        if density < 0.7:
            coh = max(0.2, density / 0.7)
        elif density <= 6.8:
            coh = 1.0 - 0.04 * abs(density - 3.6)
        else:
            coh = math.exp(-0.28 * (density - 6.8))
        # Also penalize extreme stroke-box collapse (1 giant tangled stroke covering whole box)
        n_st = len(valid_st)
        if n_st == 1 and density > 4.2:
            coh *= 0.65
        cohesion_scores.append(float(np.clip(coh, 0.0, 1.0)))

    if not smooth_vals or not aspect_scores:
        return 0.0, 0.0

    stroke_smoothness = float(np.mean(smooth_vals))

    # Line-level scale consistency & organic baseline steadiness
    if len(char_heights) >= 3:
        h_arr = np.asarray(char_heights, dtype=np.float64)
        h_cv = float(np.std(h_arr) / max(float(np.mean(h_arr)), 1e-3))
        # Natural human height_cv is ~0.10..0.24; >0.35 looks unruly/messy
        scale_consistency = float(math.exp(-max(0.0, h_cv - 0.22) * 3.5))
        b_arr = np.asarray(char_baselines, dtype=np.float64)
        x_idx = np.linspace(-1.0, 1.0, len(b_arr))
        slope = float(np.cov(x_idx, b_arr)[0, 1] / max(float(np.var(x_idx)), 1e-4))
        b_resid = b_arr - (float(np.mean(b_arr)) + slope * x_idx)
        b_jitter = float(np.std(b_resid) / max(float(np.median(h_arr)), 1e-3))
        baseline_order = float(math.exp(-max(0.0, b_jitter - 0.20) * 3.0))
    else:
        scale_consistency = 0.85
        baseline_order = 0.85

    structural_balance = float(
        np.clip(
            0.35 * float(np.mean(aspect_scores))
            + 0.35 * float(np.mean(cohesion_scores))
            + 0.15 * scale_consistency
            + 0.15 * baseline_order,
            0.0,
            1.0,
        )
    )
    return float(np.clip(stroke_smoothness, 0.0, 1.0)), structural_balance


def _render_online_line_to_rgb_uint8(
    char_strokes: Sequence[Sequence[np.ndarray]],
    width_px: int = 512,
    height_px: int = 96,
) -> np.ndarray:
    """Render an online line cleanly onto white RGB paper for optional RapidOCR scoring."""
    all_pts_list = [
        np.asarray(st, dtype=np.float64)
        for ch in char_strokes
        for st in ch
        if len(st) > 0
    ]
    img = Image.new("RGB", (width_px, height_px), (255, 255, 255))
    if not all_pts_list:
        return np.asarray(img, dtype=np.uint8)
    all_pts = np.concatenate(all_pts_list, axis=0)
    mn = all_pts.min(axis=0)
    mx = all_pts.max(axis=0)
    span_x = max(float(mx[0] - mn[0]), 1e-3)
    span_y = max(float(mx[1] - mn[1]), 1e-3)
    scale = min((width_px - 20.0) / span_x, (height_px - 20.0) / span_y)
    ox = 10.0
    oy = 0.5 * (height_px - span_y * scale)
    draw = ImageDraw.Draw(img)
    for ch in char_strokes:
        for st in ch:
            arr = np.asarray(st, dtype=np.float64)
            if len(arr) == 1:
                px = ox + (arr[0, 0] - mn[0]) * scale
                py = oy + (arr[0, 1] - mn[1]) * scale
                draw.ellipse([px - 1, py - 1, px + 1, py + 1], fill=(20, 20, 20))
            elif len(arr) >= 2:
                coords = [
                    (float(ox + (p[0] - mn[0]) * scale), float(oy + (p[1] - mn[1]) * scale))
                    for p in arr
                ]
                draw.line(coords, fill=(20, 20, 20), width=2)
    return np.asarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 3. Offline Image Line PQI Scoring (CASIA-HWDB2-line Parquet)
# ---------------------------------------------------------------------------


def score_offline_line_image_quality(image: Image.Image | np.ndarray) -> tuple[float, float, int]:
    """Compute ``(stroke_smoothness, structural_balance, n_char_boxes)`` on an offline line image."""
    strip = normalize_image_to_ink_strip(image, already_ink_absorption=False)
    ink_mean = float(strip.mean())
    if ink_mean < 0.006:
        return 0.0, 0.0, 0

    # 1. Stroke smoothness: clean continuous edges vs jagged/speckled noise
    gy, gx = np.gradient(strip)
    gmag = np.sqrt(gx * gx + gy * gy + 1e-8)
    # 2nd-order Laplacian roughness along active ink pixels
    lap = (
        np.roll(strip, 1, axis=0)
        + np.roll(strip, -1, axis=0)
        + np.roll(strip, 1, axis=1)
        + np.roll(strip, -1, axis=1)
        - 4.0 * strip
    )
    active = strip > 0.14
    if not np.any(active):
        return 0.0, 0.0, 0

    edge_energy = float(gmag[active].mean())
    roughness = float(np.abs(lap[active]).mean()) / max(edge_energy, 0.05)
    # Smooth well-inked strokes have roughness ~0.45..1.10; jagged/noisy/scratchy strokes > 1.35
    smooth_from_lap = float(math.exp(-max(0.0, roughness - 0.70) * 1.4))

    # Ink density health (neither pale broken specks nor blotted dark mess)
    active_ink = float(strip[active].mean())
    contrast_health = float(np.clip((active_ink - 0.18) / 0.45, 0.0, 1.0))
    stroke_smoothness = float(np.clip(0.70 * smooth_from_lap + 0.30 * contrast_health, 0.0, 1.0))

    # 2. Structural balance via segmented character boxes
    boxes = _segment_strip_character_boxes(strip)
    if len(boxes) < 2:
        return stroke_smoothness, 0.25, len(boxes)

    hs = np.array([max(1, y1 - y0) for (_, y0, _, y1) in boxes], dtype=np.float64)
    ws = np.array([max(1, x1 - x0) for (x0, _, x1, _) in boxes], dtype=np.float64)
    ys_bot = np.array([y1 for (_, _, _, y1) in boxes], dtype=np.float64)

    log_ars = np.log(np.clip(ws / hs, 0.15, 6.0))
    aspect_health = float(np.mean(np.exp(-(log_ars**2) / 0.65)))
    h_cv = float(np.std(hs) / max(float(np.mean(hs)), 1.0))
    scale_health = float(math.exp(-max(0.0, h_cv - 0.24) * 3.0))

    # Detrended baseline order
    t_idx = np.linspace(-1.0, 1.0, len(ys_bot))
    slope = float(np.cov(t_idx, ys_bot)[0, 1] / max(float(np.var(t_idx)), 1e-4))
    b_resid = ys_bot - (float(np.mean(ys_bot)) + slope * t_idx)
    b_jitter = float(np.std(b_resid) / max(float(np.median(hs)), 1.0))
    base_health = float(math.exp(-max(0.0, b_jitter - 0.22) * 2.8))

    # Spacing balance (avoid collapsed overlapping tangle or huge broken gaps)
    gaps = np.array([boxes[i + 1][0] - boxes[i][2] for i in range(len(boxes) - 1)], dtype=np.float64)
    med_w = max(float(np.median(ws)), 4.0)
    norm_gaps = gaps / med_w
    gap_health = float(np.mean(np.exp(-np.maximum(0.0, np.abs(norm_gaps - 0.22) - 0.35) * 1.5)))

    structural_balance = float(
        np.clip(
            0.35 * aspect_health + 0.25 * scale_health + 0.20 * base_health + 0.20 * gap_health,
            0.0,
            1.0,
        )
    )
    return stroke_smoothness, structural_balance, len(boxes)


# ---------------------------------------------------------------------------
# 4. Writer Ranking into Tier-S (30%) / Tier-A (40%) / Tier-B (30%)
# ---------------------------------------------------------------------------


def rank_writers_into_aesthetic_tiers(
    line_scores: Sequence[LineQualityScore],
    *,
    tier_weights: Mapping[str, float] = DEFAULT_TIER_WEIGHTS,
    top_s_frac: float = 0.30,
    mid_a_frac: float = 0.40,
) -> dict[str, Any]:
    """Aggregate line scores per writer and rank writers into Tier-S / Tier-A / Tier-B."""
    by_writer: dict[str, list[LineQualityScore]] = {}
    for rec in line_scores:
        by_writer.setdefault(rec.writer_id, []).append(rec)

    writer_rows: list[dict[str, Any]] = []
    for wid, items in by_writer.items():
        pqis = [it.pqi for it in items]
        sms = [it.stroke_smoothness for it in items]
        bls = [it.structural_balance for it in items]
        cars = [it.ocr_car for it in items if it.ocr_car is not None]
        writer_rows.append(
            {
                "writer_id": wid,
                "source": items[0].source,
                "pqi": round(float(np.mean(pqis)), 6),
                "stroke_smoothness": round(float(np.mean(sms)), 6),
                "structural_balance": round(float(np.mean(bls)), 6),
                "ocr_car": None if not cars else round(float(np.mean(cars)), 6),
                "num_lines": len(items),
            }
        )

    # Deterministic descending PQI sort (tie-break by writer_id)
    writer_rows.sort(key=lambda r: (-float(r["pqi"]), str(r["writer_id"])))
    n_w = len(writer_rows)
    n_s = int(round(n_w * top_s_frac)) if n_w >= 3 else (1 if n_w >= 1 else 0)
    n_b = int(round(n_w * (1.0 - top_s_frac - mid_a_frac))) if n_w >= 3 else (1 if n_w >= 2 else 0)
    n_a = max(0, n_w - n_s - n_b)

    writers_map: dict[str, dict[str, Any]] = {}
    writer_tiers: dict[str, str] = {}
    writer_weights: dict[str, float] = {}
    tier_pqis: dict[str, list[float]] = {"Tier-S": [], "Tier-A": [], "Tier-B": []}

    for idx, row in enumerate(writer_rows):
        if idx < n_s:
            tier = "Tier-S"
        elif idx < n_s + n_a:
            tier = "Tier-A"
        else:
            tier = "Tier-B"
        w = float(tier_weights.get(tier, DEFAULT_TIER_WEIGHTS[tier]))
        row["tier"] = tier
        row["sample_weight"] = w
        row["rank"] = idx + 1
        wid = row["writer_id"]
        writers_map[wid] = row
        writer_tiers[wid] = tier
        writer_weights[wid] = w
        tier_pqis[tier].append(float(row["pqi"]))

    lines_out: list[dict[str, Any]] = []
    for it in line_scores:
        tier = writer_tiers[it.writer_id]
        lines_out.append(
            {
                **it.to_dict(),
                "tier": tier,
                "sample_weight": writer_weights[it.writer_id],
            }
        )

    return {
        "schema_version": "openwriting.aesthetic_tiers.v1",
        "tier_weights": {k: float(v) for k, v in tier_weights.items()},
        "split_ratios": {
            "Tier-S": round(top_s_frac, 4),
            "Tier-A": round(mid_a_frac, 4),
            "Tier-B": round(1.0 - top_s_frac - mid_a_frac, 4),
        },
        "summary": {
            "num_writers": n_w,
            "num_lines_scored": len(lines_out),
            "tier_counts": {t: len(tier_pqis[t]) for t in ("Tier-S", "Tier-A", "Tier-B")},
            "tier_pqi_means": {
                t: (round(float(np.mean(tier_pqis[t])), 6) if tier_pqis[t] else None)
                for t in ("Tier-S", "Tier-A", "Tier-B")
            },
        },
        "writer_tiers": writer_tiers,
        "writer_weights": writer_weights,
        "writers": writers_map,
        "lines": lines_out,
    }


def load_aesthetic_writer_weights(manifest_path: str | Path) -> dict[str, float]:
    """Convenience loader for Phase 4 Aesthetic SFT scripts (returns ``{writer_id: weight}``)."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if isinstance(data.get("writer_weights"), Mapping):
        return {str(k): float(v) for k, v in data["writer_weights"].items()}
    writers = data.get("writers", {})
    return {str(wid): float(rec.get("sample_weight", 1.0)) for wid, rec in writers.items()}


# ---------------------------------------------------------------------------
# 5. Real Corpus Scanners + Synthetic --smoke Fixture Builder
# ---------------------------------------------------------------------------


def _scan_diffink_h5(
    diffink_dir: Path,
    *,
    ocr: _OptionalRapidOCR,
    max_lines: int = 8000,
    max_lines_per_writer: int = 12,
    ocr_every_n: int = 4,
) -> list[LineQualityScore]:
    if not diffink_dir.exists():
        return []
    h5_files = sorted(
        p for p in diffink_dir.rglob("*.h5") if p.name in ("train.h5", "train_original.h5", "val.h5")
    )
    if not h5_files:
        return []

    from openwriting.data.casia_loader import iter_diffink_h5_lines

    out: list[LineQualityScore] = []
    per_writer_counts: dict[str, int] = {}
    for h5f in h5_files:
        for sample in iter_diffink_h5_lines(h5f):
            if len(out) >= max_lines:
                return out
            wid = sample.writer_id
            if per_writer_counts.get(wid, 0) >= max_lines_per_writer:
                continue
            char_pairs = sample.to_char_strokes(target_height_mm=10.0)
            if not char_pairs:
                continue
            char_polylines = [
                [np.asarray(rs.xy, dtype=np.float64) for rs in strokes if len(rs.xy) > 0]
                for _, strokes in char_pairs
            ]
            sm, bal = score_online_char_strokes_quality(char_polylines)
            ocr_car: float | None = None
            if ocr.available and (len(out) % max(1, ocr_every_n) == 0):
                rgb = _render_online_line_to_rgb_uint8(char_polylines)
                ocr_car = ocr.score_car(rgb, sample.text)
            pqi = combine_pqi(sm, bal, ocr_car)
            out.append(
                LineQualityScore(
                    line_id=f"{h5f.stem}:{sample.line_key}",
                    writer_id=wid,
                    source="casia_olhwdb2",
                    stroke_smoothness=round(sm, 6),
                    structural_balance=round(bal, 6),
                    ocr_car=None if ocr_car is None else round(ocr_car, 6),
                    pqi=pqi,
                    num_chars=len(char_polylines),
                    text_len=len(sample.text),
                )
            )
            per_writer_counts[wid] = per_writer_counts.get(wid, 0) + 1
    return out


def _scan_hwdb2_parquet(
    hwdb2_dir: Path,
    *,
    ocr: _OptionalRapidOCR,
    max_lines: int = 4000,
    ocr_every_n: int = 6,
) -> list[LineQualityScore]:
    if not hwdb2_dir.exists():
        return []
    pq_files = sorted(hwdb2_dir.rglob("*.parquet"))
    if not pq_files:
        return []
    try:
        import pyarrow.parquet as pq  # type: ignore
    except Exception:
        return []

    out: list[LineQualityScore] = []
    for pqf in pq_files:
        if len(out) >= max_lines:
            break
        pf = pq.ParquetFile(pqf)
        cols = set(pf.schema_arrow.names)
        img_col = next((c for c in ("image", "img", "png") if c in cols), None)
        if img_col is None:
            continue
        txt_col = next((c for c in ("text", "label", "transcription") if c in cols), None)
        wid_col = next((c for c in ("writer_id", "writer", "author", "page_id", "id") if c in cols), None)
        read_cols = [c for c in (img_col, txt_col, wid_col) if c is not None]

        for rg in range(pf.num_row_groups):
            if len(out) >= max_lines:
                break
            tbl = pf.read_row_group(rg, columns=read_cols)
            imgs = tbl.column(img_col).to_pylist()
            txts = tbl.column(txt_col).to_pylist() if txt_col else [""] * len(imgs)
            wids = tbl.column(wid_col).to_pylist() if wid_col else [None] * len(imgs)
            for idx, (raw_img, gt_txt, raw_wid) in enumerate(zip(imgs, txts, wids)):
                if len(out) >= max_lines:
                    break
                try:
                    if isinstance(raw_img, Mapping) and raw_img.get("bytes"):
                        im = Image.open(io.BytesIO(raw_img["bytes"])).convert("RGB")
                    elif isinstance(raw_img, (bytes, bytearray)):
                        im = Image.open(io.BytesIO(raw_img)).convert("RGB")
                    elif isinstance(raw_img, Mapping) and raw_img.get("path") and Path(str(raw_img["path"])).is_file():
                        im = Image.open(str(raw_img["path"])).convert("RGB")
                    else:
                        continue
                except Exception:
                    continue

                sm, bal, n_boxes = score_offline_line_image_quality(im)
                ocr_car: float | None = None
                if ocr.available and gt_txt and (len(out) % max(1, ocr_every_n) == 0):
                    ocr_car = ocr.score_car(np.asarray(im, dtype=np.uint8), str(gt_txt))
                pqi = combine_pqi(sm, bal, ocr_car)
                wid_str = f"casia_hwdb2:{raw_wid}" if raw_wid is not None else f"casia_hwdb2:{pqf.stem}_rg{rg}_{idx // 10:04d}"
                out.append(
                    LineQualityScore(
                        line_id=f"{pqf.stem}:rg{rg}:{idx}",
                        writer_id=wid_str,
                        source="casia_hwdb2_line",
                        stroke_smoothness=round(sm, 6),
                        structural_balance=round(bal, 6),
                        ocr_car=None if ocr_car is None else round(ocr_car, 6),
                        pqi=pqi,
                        num_chars=n_boxes,
                        text_len=len(str(gt_txt or "")),
                    )
                )
    return out


def build_smoke_synthetic_line_scores(seed: int = 42, num_writers: int = 15) -> list[LineQualityScore]:
    """Generate realistic smooth (Tier-S), normal (Tier-A), and jagged messy (Tier-B) writers for ``--smoke``."""
    rng = np.random.default_rng(seed)
    scores: list[LineQualityScore] = []

    n_clean = max(1, num_writers // 3)
    n_mid = max(1, num_writers // 3)

    for w_idx in range(num_writers):
        if w_idx < n_clean:
            archetype = "graceful"
            tremor = 0.012
            size_jitter = 0.08
            baseline_jitter = 0.06
            n_tangle = 0
        elif w_idx < n_clean + n_mid:
            archetype = "regular"
            tremor = 0.065
            size_jitter = 0.20
            baseline_jitter = 0.18
            n_tangle = 1
        else:
            archetype = "messy_scrawl"
            tremor = 0.24
            size_jitter = 0.45
            baseline_jitter = 0.45
            n_tangle = 5

        wid = f"smoke_writer_{w_idx:03d}_{archetype}"
        for l_idx in range(4):
            char_polylines: list[list[np.ndarray]] = []
            for c_idx in range(10):
                ch_h = max(3.5, 10.0 * (1.0 + float(rng.normal(0.0, size_jitter))))
                ch_w = ch_h * (0.95 if archetype != "messy_scrawl" else float(rng.uniform(0.35, 2.4)))
                ox = c_idx * 12.0
                oy = float(rng.normal(0.0, baseline_jitter * 10.0))
                strokes: list[np.ndarray] = []
                for s_idx in range(4 + n_tangle):
                    t = np.linspace(0.0, 1.0, 14, dtype=np.float64)
                    if s_idx % 2 == 0:
                        # Smooth gently bowed horizontal stroke with optional tremor
                        xs = ox + (0.1 + 0.8 * t) * ch_w
                        ys = oy + (0.2 + 0.2 * (s_idx % 3) - 0.05 * np.sin(math.pi * t)) * ch_h
                    else:
                        # Smooth vertical/pie curve
                        xs = ox + (0.25 + 0.25 * (s_idx % 3) - 0.08 * t * t) * ch_w
                        ys = oy + (0.1 + 0.8 * t) * ch_h
                    if tremor > 0.0:
                        # Alternating high-frequency zig-zag tremor for messy writers
                        alt = np.where(np.arange(len(t)) % 2 == 0, 1.0, -1.0)
                        xs = xs + (alt * tremor + rng.normal(0.0, tremor * 0.4, size=len(t))) * ch_w
                        ys = ys + (alt * tremor + rng.normal(0.0, tremor * 0.4, size=len(t))) * ch_h
                    strokes.append(np.stack([xs, ys], axis=-1))
                char_polylines.append(strokes)

            sm, bal = score_online_char_strokes_quality(char_polylines)
            pqi = combine_pqi(sm, bal, None)
            scores.append(
                LineQualityScore(
                    line_id=f"{wid}:line_{l_idx}",
                    writer_id=wid,
                    source="smoke_synthetic_online",
                    stroke_smoothness=round(sm, 6),
                    structural_balance=round(bal, 6),
                    ocr_car=None,
                    pqi=pqi,
                    num_chars=len(char_polylines),
                    text_len=len(char_polylines),
                )
            )
    return scores


def run_curation(args: argparse.Namespace) -> dict[str, Any]:
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ocr = _OptionalRapidOCR(enabled=(not args.no_ocr and not args.smoke))
    line_scores: list[LineQualityScore] = []

    if args.smoke:
        line_scores = build_smoke_synthetic_line_scores(seed=args.seed, num_writers=args.smoke_writers)
    else:
        raw_dir = Path(args.raw_dir)
        diffink_dir = Path(args.diffink_dir) if args.diffink_dir else (raw_dir / "diffink_drive")
        hwdb2_dir = Path(args.hwdb2_dir) if args.hwdb2_dir else (raw_dir / "casia_hwdb2_line")

        line_scores.extend(
            _scan_diffink_h5(
                diffink_dir,
                ocr=ocr,
                max_lines=args.max_online_lines,
                max_lines_per_writer=args.max_lines_per_writer,
            )
        )
        line_scores.extend(
            _scan_hwdb2_parquet(
                hwdb2_dir,
                ocr=ocr,
                max_lines=args.max_offline_lines,
            )
        )

    manifest = rank_writers_into_aesthetic_tiers(
        line_scores,
        tier_weights={
            "Tier-S": float(args.weight_s),
            "Tier-A": float(args.weight_a),
            "Tier-B": float(args.weight_b),
        },
        top_s_frac=float(args.top_s_frac),
        mid_a_frac=float(args.mid_a_frac),
    )
    manifest["smoke"] = bool(args.smoke)
    manifest["summary"]["ocr_backend"] = ocr.backend_name

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(out_path)
    return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Curate CASIA-OLHWDB 2.x & CASIA-HWDB2-line into Aesthetic Tiers (Tier-S / Tier-A / Tier-B)."
    )
    p.add_argument("--raw-dir", type=str, default="/content/openwriting/raw")
    p.add_argument("--diffink-dir", type=str, default=None, help="Override path to diffink_drive HDF5 directory.")
    p.add_argument("--hwdb2-dir", type=str, default=None, help="Override path to casia_hwdb2_line Parquet directory.")
    p.add_argument(
        "--output",
        type=str,
        default="/content/openwriting/processed/aesthetic_tiers_manifest.json",
        help="Destination path for aesthetic_tiers_manifest.json.",
    )
    p.add_argument("--max-online-lines", type=int, default=8000)
    p.add_argument("--max-offline-lines", type=int, default=4000)
    p.add_argument("--max-lines-per-writer", type=int, default=12)
    p.add_argument("--top-s-frac", type=float, default=0.30)
    p.add_argument("--mid-a-frac", type=float, default=0.40)
    p.add_argument("--weight-s", type=float, default=3.0)
    p.add_argument("--weight-a", type=float, default=1.0)
    p.add_argument("--weight-b", type=float, default=0.15)
    p.add_argument("--no-ocr", action="store_true", help="Disable RapidOCR legibility scoring.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Run fast local smoke curation on synthetic writers.")
    p.add_argument("--smoke-writers", type=int, default=15)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke and args.output == "/content/openwriting/processed/aesthetic_tiers_manifest.json":
        tmp_dir = Path(tempfile.mkdtemp(prefix="ow_aesthetic_tier_smoke_"))
        args.output = str(tmp_dir / "aesthetic_tiers_manifest.json")

    manifest = run_curation(args)
    print(
        json.dumps(
            {
                "output": args.output,
                "smoke": manifest["smoke"],
                **manifest["summary"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
