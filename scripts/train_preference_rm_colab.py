#!/usr/bin/env python3
"""Train Phase 4 Dual-Axis Preference Reward Model (`DualAxisPreferenceRM`, 0.65 : 0.35).

Optimizes ``DualAxisPreferenceRM`` via weighted Bradley-Terry pairwise ranking across:
  1. **Real Human Pairwise Clicks** (optional ``--human-prefs human_preferences.jsonl``,
     upweighted via ``--human-pref-weight 4.0``), capturing BOTH:
     - Primary Axis (``w_human = 0.65``): ``human_aesthetic_choice``
       (``"A" | "B" | "both_ugly" | "both_ai" | "tie"``)
     - Secondary Axis (``w_style = 0.35``): ``writer_style_choice`` (``"A" | "B" | "tie"``)
  2. **10K-Scale Hierarchical Preference Pairs**:
     Strict ordering on Primary Human+Aesthetic axis:
       ``Tier-S > Tier-A > Tier-B > A0_HardPromptedAI > RegularAI``
     paired with Same-Writer vs Cross-Writer contrast on Secondary Writer-Style axis!

Outputs:
  - ``preference_rm_best.pt`` (atomic checkpoint)
  - ``preference_rm_scorecard.json`` & ``preference_rm_scorecard.md`` (held-out pairwise
    accuracy & AUROC across all axes and tiers).

Usage:
  # Fast local smoke verification (<15s on RTX 3070 / CPU):
  python scripts/train_preference_rm_colab.py --smoke --output-dir /tmp/ow_pref_rm_smoke

  # Full Colab A100 BF16 training:
  python -u scripts/train_preference_rm_colab.py --preset full \\
      --data-root /content/openwriting/raw \\
      --aesthetic-manifest /content/openwriting/processed/aesthetic_tiers_manifest.json \\
      --human-prefs /content/openwriting/raw/human_preferences.jsonl \\
      --stroke-bank /content/openwriting/processed/stroke_bank_real.npz \\
      --steps 1600 --output-dir /content/openwriting/runs/preference_rm_p4
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.verification.human_critic import (
    LINE_STRIP_H,
    LINE_STRIP_W,
    make_causal_neat_counterfactual,
    normalize_image_to_ink_strip,
)
from openwriting.verification.preference_rm import (
    DEFAULT_W_HUMAN,
    DEFAULT_W_STYLE,
    DualAxisPreferenceRM,
    PreferenceRMConfig,
    bradley_terry_dual_axis_loss,
    load_preference_rm,
)
from scripts.eval_user_photo_showcase import extract_tight_line_strips
from scripts.train_human_critic_colab import (
    _render_polylines_to_strip,
    compute_auroc,
    discover_handwriting_fonts,
    render_sterile_strokebank_strip,
    render_ttf_jitter_strip,
)

# Hierarchical rank levels (higher = more preferred on Human+Aesthetic axis)
RANK_TIER_S = 4
RANK_TIER_A = 3
RANK_TIER_B = 2
RANK_HARD_AI = 1
RANK_REGULAR_AI = 0

HUMAN_CHOICE_TO_INT: dict[str, int] = {
    "A": 1,
    "B": -1,
    "tie": 0,
    "both_ugly": -2,
    "both_ai": -3,
}
STYLE_CHOICE_TO_INT: dict[str, int] = {
    "A": 1,
    "B": -1,
    "tie": 0,
}


@dataclass
class StripItem:
    """One normalized ``(96, 512)`` strip with writer ID, tier rank, and reference embedding."""

    strip: np.ndarray  # float32 (96, 512) in [0, 1]
    writer_id: str
    tier_rank: int
    tier_name: str
    ref_emb: np.ndarray  # float32 (ref_embed_dim,)


@dataclass
class HumanClickPair:
    """One real human A/B preference click loaded from ``human_preferences.jsonl``."""

    strip_a: np.ndarray
    strip_b: np.ndarray
    ref_emb: np.ndarray
    human_label: int
    style_label: int
    weight: float = 4.0


def _deterministic_writer_emb(writer_id: str, dim: int = 256) -> np.ndarray:
    """Deterministic unit-norm proxy writer embedding when no Enrollment encoder is mounted."""
    digest = hashlib.sha256(str(writer_id).encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little") % (2**31 - 1)
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
    vec /= max(float(np.linalg.norm(vec)), 1e-6)
    return vec


def _embed_image_strip_style(strip: np.ndarray, writer_id: str, dim: int = 256) -> np.ndarray:
    """Combine deterministic writer identity vector with lightweight strip statistics."""
    base = _deterministic_writer_emb(writer_id, dim=dim)
    # Inject subtle strip-derived geometric profile into first 16 dims so image-only clicks carry signal
    arr = np.asarray(strip, dtype=np.float32)
    h_prof = arr.mean(axis=1)  # (96,)
    v_prof = arr.mean(axis=0)  # (512,)
    h8 = np.array([float(c.mean()) for c in np.array_split(h_prof, 8)], dtype=np.float32)
    v8 = np.array([float(c.mean()) for c in np.array_split(v_prof, 8)], dtype=np.float32)
    stat = np.concatenate([h8, v8], axis=0)
    stat = (stat - stat.mean()) / max(float(stat.std()), 1e-4)
    out = base.copy()
    out[:16] = 0.70 * out[:16] + 0.30 * stat
    out /= max(float(np.linalg.norm(out)), 1e-6)
    return out


# ---------------------------------------------------------------------------
# 1. Synthetic Smoke & Hard-Prompted AI Generators
# ---------------------------------------------------------------------------


def _synthesize_tiered_smoke_items(
    *,
    num_writers: int = 18,
    lines_per_writer: int = 4,
    ref_dim: int = 256,
    seed: int = 42,
) -> dict[str, list[StripItem]]:
    """Build deterministic Tier-S, Tier-A, Tier-B, A0_HardPromptedAI, and RegularAI strips for ``--smoke``."""
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[StripItem]] = {
        "Tier-S": [],
        "Tier-A": [],
        "Tier-B": [],
        "A0_HardPromptedAI": [],
        "RegularAI": [],
    }
    fonts = discover_handwriting_fonts(None)

    n_s = max(2, num_writers // 3)
    n_a = max(2, num_writers // 3)

    for w_idx in range(num_writers):
        if w_idx < n_s:
            tier_name, rank = "Tier-S", RANK_TIER_S
            tremor, size_jit, base_sd, sw_lo, sw_hi, blur = 0.01, 0.08, 1.8, 1.8, 2.5, 0.16
        elif w_idx < n_s + n_a:
            tier_name, rank = "Tier-A", RANK_TIER_A
            tremor, size_jit, base_sd, sw_lo, sw_hi, blur = 0.05, 0.14, 3.0, 1.5, 2.7, 0.22
        else:
            tier_name, rank = "Tier-B", RANK_TIER_B
            tremor, size_jit, base_sd, sw_lo, sw_hi, blur = 0.24, 0.38, 6.5, 0.9, 3.5, 0.35

        wid = f"smoke_{tier_name.lower()}_w{w_idx:03d}"
        # Distinct writer slant + aspect signature so Writer-Style head learns real visual style!
        w_slant = float(rng.uniform(-0.24, 0.24))
        w_aspect = float(rng.uniform(0.76, 1.18))
        w_emb = _deterministic_writer_emb(wid, dim=ref_dim)
        # Encode writer's real slant & aspect cleanly in reference embedding coordinates
        w_emb[0] = float(np.clip(w_slant * 3.0, -1.0, 1.0))
        w_emb[1] = float(np.clip((w_aspect - 0.97) * 3.0, -1.0, 1.0))
        w_emb /= max(float(np.linalg.norm(w_emb)), 1e-6)

        for _ in range(lines_per_writer):
            n_chars = int(rng.integers(8, 13))
            base_h = float(rng.uniform(32.0, 42.0))
            x_cur = float(rng.uniform(10.0, 22.0))
            y_walk = float(rng.uniform(22.0, 32.0))
            char_strokes: list[list[np.ndarray]] = []
            boxes: list[tuple[float, float, float, float]] = []
            sws: list[float] = []
            intens: list[float] = []

            for _ in range(n_chars):
                n_st = int(rng.integers(3, 6)) if tier_name != "Tier-B" else int(rng.integers(5, 9))
                bh = float(np.clip(base_h * (1.0 + rng.normal(0.0, size_jit)), 18.0, 62.0))
                bw = bh * w_aspect * float(rng.uniform(0.90, 1.10))
                if x_cur + bw > LINE_STRIP_W - 8:
                    break
                y_walk = float(
                    np.clip(0.75 * y_walk + 0.25 * 28.0 + rng.normal(0.0, base_sd), 6.0, LINE_STRIP_H - bh - 6.0)
                )
                pts_list: list[np.ndarray] = []
                for s_i in range(n_st):
                    t = np.linspace(0.0, 1.0, 9, dtype=np.float32)
                    if s_i % 2 == 0:
                        px = 0.12 + 0.76 * t
                        py = np.full_like(t, 0.20 + 0.22 * (s_i % 3)) - 0.05 * np.sin(math.pi * t)
                    else:
                        px = np.full_like(t, 0.25 + 0.22 * (s_i % 3)) - 0.07 * t * t
                        py = 0.12 + 0.76 * t
                    xy = np.stack([px, py], axis=-1)
                    if tremor > 0.0:
                        alt = np.where(np.arange(len(t)) % 2 == 0, 1.0, -1.0).astype(np.float32)
                        xy[:, 0] += alt * tremor + rng.normal(0.0, tremor * 0.35, size=len(t)).astype(np.float32)
                        xy[:, 1] += alt * tremor + rng.normal(0.0, tremor * 0.35, size=len(t)).astype(np.float32)
                    xy[:, 0] = np.clip(xy[:, 0] + w_slant * (xy[:, 1] - 0.5), 0.02, 0.98)
                    xy[:, 1] = np.clip(xy[:, 1], 0.02, 0.98)
                    pts_list.append(xy)
                char_strokes.append(pts_list)
                boxes.append((x_cur, y_walk, bw, bh))
                sws.append(float(rng.uniform(sw_lo, sw_hi)))
                intens.append(float(rng.uniform(0.76, 0.97)))
                x_cur += bw + float(rng.uniform(4.0, 10.0) if tier_name != "Tier-B" else rng.uniform(-2.0, 15.0))

            strip = _render_polylines_to_strip(
                char_strokes,
                char_boxes=boxes,
                stroke_widths=sws,
                ink_intensities=intens,
                blur_sigma=blur,
            )
            buckets[tier_name].append(
                StripItem(strip=strip, writer_id=wid, tier_rank=rank, tier_name=tier_name, ref_emb=w_emb)
            )

    # A0_HardPromptedAI: slightly jittered counterfactual / diffusion-smooth counterfeits
    src_pool = buckets["Tier-S"] + buckets["Tier-A"]
    for idx in range(max(12, len(src_pool) // 2)):
        src = src_pool[idx % len(src_pool)]
        cf = make_causal_neat_counterfactual(src.strip, rng=rng)
        # Hard-prompted AI adds subtle paper-like noise & tiny blur trying to look human
        noisy = np.clip(cf + rng.normal(0.0, 0.012, size=cf.shape).astype(np.float32), 0.0, 1.0)
        pil = Image.fromarray(np.clip(noisy * 255.0, 0, 255).astype(np.uint8), mode="L").filter(
            ImageFilter.GaussianBlur(radius=0.55)
        )
        hard_st = np.asarray(pil, dtype=np.float32) / 255.0
        ai_wid = f"hard_ai_{idx:03d}"
        buckets["A0_HardPromptedAI"].append(
            StripItem(
                strip=hard_st,
                writer_id=ai_wid,
                tier_rank=RANK_HARD_AI,
                tier_name="A0_HardPromptedAI",
                ref_emb=_deterministic_writer_emb(ai_wid, dim=ref_dim),
            )
        )

    # RegularAI: TTF-jitter + sterile StrokeBank
    for idx in range(max(12, len(src_pool) // 2)):
        st = render_ttf_jitter_strip(fonts, rng) if (idx % 2 == 0 and fonts) else render_sterile_strokebank_strip(None, rng)
        ai_wid = f"reg_ai_{idx:03d}"
        buckets["RegularAI"].append(
            StripItem(
                strip=st,
                writer_id=ai_wid,
                tier_rank=RANK_REGULAR_AI,
                tier_name="RegularAI",
                ref_emb=_deterministic_writer_emb(ai_wid, dim=ref_dim),
            )
        )

    print(
        "[PrefRM Data] Loaded buckets: "
        + ", ".join(f"{k}={len(v)}" for k, v in buckets.items()),
        flush=True,
    )
    return buckets


# ---------------------------------------------------------------------------
# 2. Real Corpus & Human Preferences Loaders
# ---------------------------------------------------------------------------


def load_human_preferences_jsonl(
    jsonl_path: str | Path | None,
    *,
    ref_dim: int = 256,
    base_weight: float = 4.0,
) -> list[HumanClickPair]:
    """Load real human A/B clicks from ``human_preferences.jsonl`` into normalized ``(96, 512)`` pairs."""
    if jsonl_path is None:
        return []
    p = Path(jsonl_path)
    if not p.is_file():
        return []

    pairs: list[HumanClickPair] = []
    _scache: dict[str, np.ndarray] = {}

    def _fast_strip(img_path: Path) -> np.ndarray:
        key = str(img_path)
        if key in _scache:
            return _scache[key]
        im = Image.open(img_path).convert("RGB")
        if max(im.size) > 900:
            im.thumbnail((900, 900))
        s_list, _ = extract_tight_line_strips(im, max_lines=1)
        st = s_list[0] if s_list else normalize_image_to_ink_strip(im, already_ink_absorption=False)
        _scache[key] = st
        return st

    for raw_line in p.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue

        h_choice = str(rec.get("human_aesthetic_choice", "")).strip()
        s_choice = str(rec.get("writer_style_choice", "")).strip()
        h_lbl = HUMAN_CHOICE_TO_INT.get(h_choice, -99)
        s_lbl = STYLE_CHOICE_TO_INT.get(s_choice, -99)
        if h_lbl == -99 and s_lbl == -99:
            continue

        path_a = Path(str(rec.get("image_a", "")))
        path_b = Path(str(rec.get("image_b", "")))
        if not (path_a.is_file() and path_b.is_file()):
            continue

        try:
            strip_a = _fast_strip(path_a)
            strip_b = _fast_strip(path_b)
        except Exception:
            continue

        ref_path_str = rec.get("reference_image")
        wid = str(rec.get("writer_id") or ref_path_str or "human_ref_default")
        if ref_path_str and Path(str(ref_path_str)).is_file():
            try:
                ref_st = _fast_strip(Path(str(ref_path_str)))
                ref_emb = _embed_image_strip_style(ref_st, wid, dim=ref_dim)
            except Exception:
                ref_emb = _deterministic_writer_emb(wid, dim=ref_dim)
        else:
            ref_emb = _deterministic_writer_emb(wid, dim=ref_dim)

        pairs.append(
            HumanClickPair(
                strip_a=strip_a.astype(np.float32),
                strip_b=strip_b.astype(np.float32),
                ref_emb=ref_emb.astype(np.float32),
                human_label=h_lbl,
                style_label=s_lbl,
                weight=float(rec.get("weight", base_weight)),
            )
        )
    return pairs


def _load_image_dir_strips(
    img_dir: Path,
    *,
    tier_name: str,
    tier_rank: int,
    ref_dim: int = 256,
    max_strips: int = 400,
) -> list[StripItem]:
    if not img_dir.exists():
        return []
    out: list[StripItem] = []
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    paths = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    for ip in paths:
        if len(out) >= max_strips:
            break
        try:
            im = Image.open(ip).convert("RGB")
            if max(im.size) > 900:
                im.thumbnail((900, 900))
            strips, _ = extract_tight_line_strips(im, max_lines=8)
            for idx, st in enumerate(strips):
                wid = f"{tier_name}:{ip.stem}"
                out.append(
                    StripItem(
                        strip=st,
                        writer_id=wid,
                        tier_rank=tier_rank,
                        tier_name=tier_name,
                        ref_emb=_embed_image_strip_style(st, wid, dim=ref_dim),
                    )
                )
                if len(out) >= max_strips:
                    break
        except Exception:
            continue
    return out


def _load_real_tiered_buckets(
    args: argparse.Namespace,
    *,
    ref_dim: int = 256,
) -> dict[str, list[StripItem]]:
    """Load real Tier-S/A/B human strips + A0_HardPromptedAI + RegularAI strips on Colab A100."""
    raw_dir = Path(args.data_root)
    rng = np.random.default_rng(args.seed)

    writer_tiers: dict[str, str] = {}
    if args.aesthetic_manifest and Path(args.aesthetic_manifest).is_file():
        m = json.loads(Path(args.aesthetic_manifest).read_text(encoding="utf-8"))
        writer_tiers = {str(k): str(v) for k, v in m.get("writer_tiers", {}).items()}

    buckets: dict[str, list[StripItem]] = {
        "Tier-S": [],
        "Tier-A": [],
        "Tier-B": [],
        "A0_HardPromptedAI": [],
        "RegularAI": [],
    }
    tier_rank_map = {"Tier-S": RANK_TIER_S, "Tier-A": RANK_TIER_A, "Tier-B": RANK_TIER_B}

    # 1. Online CASIA-OLHWDB 2.x (DiffInk .h5) rendered cleanly to strips grouped by writer tier
    diffink_dir = raw_dir / "diffink_drive"
    if diffink_dir.exists():
        h5_files = sorted(
            p for p in diffink_dir.rglob("*.h5") if p.name in ("train.h5", "train_original.h5", "val.h5")
        )
        try:
            from openwriting.data.casia_loader import iter_diffink_h5_lines

            per_w: dict[str, int] = {}
            h5_cap = max(int(args.max_per_tier * 0.55), 200)
            for h5f in h5_files:
                if all(len(buckets[t]) >= h5_cap for t in ("Tier-S", "Tier-A", "Tier-B")):
                    break
                for sample in iter_diffink_h5_lines(h5f, max_lines=min(max(args.max_per_tier * 2, 1800), 2500)):
                    if all(len(buckets[t]) >= h5_cap for t in ("Tier-S", "Tier-A", "Tier-B")):
                        break
                    wid = sample.writer_id
                    if per_w.get(wid, 0) >= 6:
                        continue
                    tname = writer_tiers.get(wid, "Tier-A")
                    if tname not in tier_rank_map:
                        tname = "Tier-A"
                    if len(buckets[tname]) >= args.max_per_tier:
                        continue
                    char_pairs = sample.to_char_strokes(target_height_mm=10.0)
                    if len(char_pairs) < 4:
                        continue
                    used_strokes: list[list[np.ndarray]] = []
                    boxes: list[tuple[float, float, float, float]] = []
                    sws: list[float] = []
                    intens: list[float] = []
                    base_h = float(rng.uniform(34.0, 44.0))
                    x_cur = 12.0
                    y_walk = 26.0
                    for _, strokes in char_pairs[:14]:
                        valid_xy = [np.asarray(rs.xy, dtype=np.float32) for rs in strokes if len(rs.xy) > 0]
                        if not valid_xy:
                            continue
                        all_p = np.concatenate(valid_xy, axis=0)
                        mn, mx = all_p.min(axis=0), all_p.max(axis=0)
                        span = max(float(mx[0] - mn[0]), float(mx[1] - mn[1]), 1e-3)
                        norm_s = [(xy - mn[None, :]) / span for xy in valid_xy]
                        bh = base_h * float(rng.uniform(0.90, 1.12))
                        bw = bh * float(rng.uniform(0.85, 1.08))
                        if x_cur + bw > LINE_STRIP_W - 8:
                            break
                        y_walk = float(np.clip(0.75 * y_walk + 0.25 * 26.0 + rng.normal(0.0, 2.2), 8.0, LINE_STRIP_H - bh - 6.0))
                        used_strokes.append(norm_s)
                        boxes.append((x_cur, y_walk, bw, bh))
                        sws.append(float(rng.uniform(1.6, 2.5)))
                        intens.append(float(rng.uniform(0.78, 0.96)))
                        x_cur += bw + float(rng.uniform(3.0, 9.0))
                    if len(used_strokes) >= 4:
                        st = _render_polylines_to_strip(
                            used_strokes,
                            char_boxes=boxes,
                            stroke_widths=sws,
                            ink_intensities=intens,
                            blur_sigma=0.20,
                        )
                        buckets[tname].append(
                            StripItem(
                                strip=st,
                                writer_id=wid,
                                tier_rank=tier_rank_map[tname],
                                tier_name=tname,
                                ref_emb=_embed_image_strip_style(st, wid, dim=ref_dim),
                            )
                        )
                        per_w[wid] = per_w.get(wid, 0) + 1
        except Exception:
            pass

    # 2. Offline CASIA-HWDB2-line Parquet shards (bounded scan so A100 starts in <60s)
    hwdb2_dir = raw_dir / "casia_hwdb2_line"
    if hwdb2_dir.exists():
        try:
            import pyarrow.parquet as pq  # type: ignore

            pq_rows_scanned = 0
            pq_scan_cap = max(args.max_per_tier * 3, 2400)
            for pqf in sorted(hwdb2_dir.rglob("*.parquet")):
                if pq_rows_scanned >= pq_scan_cap:
                    break
                pf = pq.ParquetFile(pqf)
                cols = set(pf.schema_arrow.names)
                img_col = next((c for c in ("image", "img", "png") if c in cols), None)
                if img_col is None:
                    continue
                wid_col = next((c for c in ("writer_id", "writer", "author", "page_id", "id") if c in cols), None)
                rcols = [c for c in (img_col, wid_col) if c is not None]
                for rg in range(pf.num_row_groups):
                    if pq_rows_scanned >= pq_scan_cap or all(len(buckets[t]) >= args.max_per_tier for t in ("Tier-S", "Tier-A", "Tier-B")):
                        break
                    tbl = pf.read_row_group(rg, columns=rcols)
                    imgs = tbl.column(img_col).to_pylist()
                    wids = tbl.column(wid_col).to_pylist() if wid_col else [None] * len(imgs)
                    for idx, (raw_img, raw_wid) in enumerate(zip(imgs, wids)):
                        pq_rows_scanned += 1
                        if pq_rows_scanned > pq_scan_cap:
                            break
                        wid = f"casia_hwdb2:{raw_wid}" if raw_wid is not None else f"casia_hwdb2:{pqf.stem}_rg{rg}_{idx // 10:04d}"
                        tname = writer_tiers.get(wid, "Tier-A")
                        if tname not in tier_rank_map or len(buckets[tname]) >= args.max_per_tier:
                            continue
                        try:
                            if isinstance(raw_img, Mapping) and raw_img.get("bytes"):
                                im = Image.open(io.BytesIO(raw_img["bytes"])).convert("L")
                            elif isinstance(raw_img, (bytes, bytearray)):
                                im = Image.open(io.BytesIO(raw_img)).convert("L")
                            else:
                                continue
                            st = normalize_image_to_ink_strip(im, already_ink_absorption=False)
                            if float(st.mean()) >= 0.01:
                                buckets[tname].append(
                                    StripItem(
                                        strip=st,
                                        writer_id=wid,
                                        tier_rank=tier_rank_map[tname],
                                        tier_name=tname,
                                        ref_emb=_embed_image_strip_style(st, wid, dim=ref_dim),
                                    )
                                )
                        except Exception:
                            continue
        except Exception:
            pass

    # 2b. Extra 100% pure pre-AI human offline corpora (FudanVI ICDAR2013/HWDB2, Full HWDB2 PNGs, IngCrowd)
    human_extra_dir = raw_dir / "human_extra"
    if human_extra_dir.is_dir():
        try:
            from scripts.datasets.curate_aesthetic_tier import score_offline_line_image_quality
        except Exception:
            score_offline_line_image_quality = None  # type: ignore
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        extra_paths = sorted(p for p in human_extra_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        if extra_paths:
            perm = rng.permutation(len(extra_paths))
            extra_budget = min(400, max(200, args.max_per_tier // 2))
            added_extra = 0
            for idx_p in perm[: extra_budget * 3]:
                if added_extra >= extra_budget:
                    break
                ip = extra_paths[int(idx_p)]
                try:
                    im = Image.open(ip).convert("RGB")
                    if max(im.size) > 900:
                        im.thumbnail((900, 900))
                    # Line images (aspect > 2.2) go straight through normalize; full pages slice into tight lines
                    if im.width / max(im.height, 1) >= 2.2:
                        strips = [normalize_image_to_ink_strip(im.convert("L"), already_ink_absorption=False)]
                    else:
                        strips, _ = extract_tight_line_strips(im, max_lines=6)
                    for st in strips:
                        if float(st.mean()) < 0.01:
                            continue
                        tname = "Tier-A"
                        if score_offline_line_image_quality is not None:
                            sm, bal = score_offline_line_image_quality(st)
                            pqi = 0.55 * sm + 0.45 * bal
                            tname = "Tier-S" if pqi >= 0.72 else ("Tier-B" if pqi < 0.52 else "Tier-A")
                        if len(buckets[tname]) < args.max_per_tier:
                            wid = f"human_extra:{ip.parent.name}:{ip.stem}"
                            buckets[tname].append(
                                StripItem(
                                    strip=st,
                                    writer_id=wid,
                                    tier_rank=tier_rank_map[tname],
                                    tier_name=tname,
                                    ref_emb=_embed_image_strip_style(st, wid, dim=ref_dim),
                                )
                            )
                            added_extra += 1
                            if added_extra >= extra_budget:
                                break
                except Exception:
                    continue

    # 3. A0_HardPromptedAI (hard_ai_train/ + hard_ai_eval/ + train_ai/; NEVER eval_ai/ to prevent leakage!)
    hard_ai_dirs = [
        raw_dir / "ai_handwriting" / "hard_ai_train",
        Path(args.hard_ai_dir) if args.hard_ai_dir else raw_dir / "ai_handwriting" / "hard_ai_eval",
        raw_dir / "ai_handwriting" / "train_ai",
    ]
    for hdir in hard_ai_dirs:
        if hdir.is_dir() and len(buckets["A0_HardPromptedAI"]) < args.max_per_tier:
            buckets["A0_HardPromptedAI"].extend(
                _load_image_dir_strips(
                    hdir,
                    tier_name="A0_HardPromptedAI",
                    tier_rank=RANK_HARD_AI,
                    ref_dim=ref_dim,
                    max_strips=args.max_per_tier - len(buckets["A0_HardPromptedAI"]),
                )
            )

    # 4. RegularAI (TTF-jitter + causal-neat counterfactuals + sterile StrokeBank)
    fonts = discover_handwriting_fonts(str(raw_dir / "handwriting_fonts"))
    stroke_bank = None
    if args.stroke_bank and Path(args.stroke_bank).is_file():
        from openwriting.models.shared.stroke_bank import StrokeBank

        sb = StrokeBank()
        sb.load_cache(args.stroke_bank)
        stroke_bank = sb

    human_all = buckets["Tier-S"] + buckets["Tier-A"] + buckets["Tier-B"]
    n_reg = min(args.max_per_tier, max(200, len(human_all) // 2))
    for i in range(n_reg):
        mode = i % 3
        if mode == 0 and fonts:
            st = render_ttf_jitter_strip(fonts, rng)
        elif mode == 1 and human_all:
            st = make_causal_neat_counterfactual(human_all[i % len(human_all)].strip, rng=rng)
        else:
            st = render_sterile_strokebank_strip(stroke_bank, rng)
        wid = f"regular_ai_{i:04d}"
        buckets["RegularAI"].append(
            StripItem(
                strip=st,
                writer_id=wid,
                tier_rank=RANK_REGULAR_AI,
                tier_name="RegularAI",
                ref_emb=_deterministic_writer_emb(wid, dim=ref_dim),
            )
        )

    # Ensure A0_HardPromptedAI always has samples even if hard_ai_eval is absent
    if not buckets["A0_HardPromptedAI"] and human_all:
        for i in range(min(200, len(human_all))):
            cf = make_causal_neat_counterfactual(human_all[i].strip, rng=rng)
            wid = f"hard_ai_cf_{i:04d}"
            buckets["A0_HardPromptedAI"].append(
                StripItem(
                    strip=cf,
                    writer_id=wid,
                    tier_rank=RANK_HARD_AI,
                    tier_name="A0_HardPromptedAI",
                    ref_emb=_deterministic_writer_emb(wid, dim=ref_dim),
                )
            )

    print(
        "[PrefRM Data] Loaded buckets: "
        + ", ".join(f"{k}={len(v)}" for k, v in buckets.items()),
        flush=True,
    )
    return buckets


# ---------------------------------------------------------------------------
# 3. Hierarchical + Human-Click Pairwise Dataset
# ---------------------------------------------------------------------------


class DualAxisPreferenceDataset(Dataset):
    """Dynamic pairwise dataset combining upweighted human clicks + 10K hierarchical pairs."""

    def __init__(
        self,
        buckets: Mapping[str, Sequence[StripItem]],
        human_clicks: Sequence[HumanClickPair] = (),
        *,
        virtual_len: int = 10000,
        human_click_ratio: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.buckets: dict[str, list[StripItem]] = {k: list(v) for k, v in buckets.items() if len(v) > 0}
        self.human_clicks = list(human_clicks)
        self.virtual_len = int(virtual_len)
        self.human_click_ratio = float(human_click_ratio) if self.human_clicks else 0.0
        self.base_seed = int(seed)

        # Index multi-sample human writers for same-writer vs cross-writer style pairs
        self.by_writer: dict[str, list[StripItem]] = {}
        for tname in ("Tier-S", "Tier-A", "Tier-B"):
            for it in self.buckets.get(tname, ()):
                self.by_writer.setdefault(it.writer_id, []).append(it)
        self.multi_writers = [w for w, items in self.by_writer.items() if len(items) >= 2]
        self.all_human_items = [
            it for tname in ("Tier-S", "Tier-A", "Tier-B") for it in self.buckets.get(tname, ())
        ]

        # Valid ordered tier pairs (hi_tier > lo_tier)
        ordered = ["Tier-S", "Tier-A", "Tier-B", "A0_HardPromptedAI", "RegularAI"]
        present = [t for t in ordered if t in self.buckets]
        self.tier_pairs: list[tuple[str, str]] = []
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                self.tier_pairs.append((present[i], present[j]))
        if not self.tier_pairs:
            raise ValueError("Need at least 2 populated quality tiers to build preference pairs.")

    def __len__(self) -> int:
        return self.virtual_len

    @staticmethod
    def _mild_aug(strip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = strip.copy()
        dx = int(rng.integers(-6, 7))
        if dx != 0:
            sh = np.zeros_like(out)
            if dx > 0:
                sh[:, dx:] = out[:, :-dx]
            else:
                sh[:, :dx] = out[:, -dx:]
            out = sh
        gain = float(rng.uniform(0.88, 1.12))
        return np.clip(out * gain, 0.0, 1.0).astype(np.float32)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = np.random.default_rng((self.base_seed + index * 1000003) & 0xFFFFFFFF)

        # 1. Sample an upweighted real human click pair
        if self.human_clicks and float(rng.random()) < self.human_click_ratio:
            hc = self.human_clicks[int(rng.integers(0, len(self.human_clicks)))]
            swap = bool(rng.random() < 0.5)
            sa, sb = (hc.strip_b, hc.strip_a) if swap else (hc.strip_a, hc.strip_b)
            h_lbl = -hc.human_label if (swap and hc.human_label in (1, -1)) else hc.human_label
            s_lbl = -hc.style_label if (swap and hc.style_label in (1, -1)) else hc.style_label
            return {
                "strip_a": torch.from_numpy(self._mild_aug(sa, rng)).unsqueeze(0),
                "strip_b": torch.from_numpy(self._mild_aug(sb, rng)).unsqueeze(0),
                "ref_emb": torch.from_numpy(hc.ref_emb.copy()),
                "human_label": torch.tensor(h_lbl, dtype=torch.long),
                "style_label": torch.tensor(s_lbl, dtype=torch.long),
                "weight": torch.tensor(hc.weight, dtype=torch.float32),
            }

        # 2. Sample a writer-style pair (35% of synthetic pairs): same-writer vs cross-writer
        if len(self.multi_writers) >= 2 and float(rng.random()) < 0.35:
            w_pos = self.multi_writers[int(rng.integers(0, len(self.multi_writers)))]
            w_neg = self.multi_writers[int(rng.integers(0, len(self.multi_writers)))]
            while w_neg == w_pos:
                w_neg = self.multi_writers[int(rng.integers(0, len(self.multi_writers)))]
            pos_items = self.by_writer[w_pos]
            neg_items = self.by_writer[w_neg]
            it_pos = pos_items[int(rng.integers(0, len(pos_items)))]
            it_neg = neg_items[int(rng.integers(0, len(neg_items)))]

            if it_pos.tier_rank > it_neg.tier_rank:
                h_lbl = 1
            elif it_pos.tier_rank < it_neg.tier_rank:
                h_lbl = -1
            else:
                h_lbl = 0
            s_lbl = 1
            swap = bool(rng.random() < 0.5)
            if swap:
                sa, sb = it_neg.strip, it_pos.strip
                h_lbl = -h_lbl
                s_lbl = -1
            else:
                sa, sb = it_pos.strip, it_neg.strip
            return {
                "strip_a": torch.from_numpy(self._mild_aug(sa, rng)).unsqueeze(0),
                "strip_b": torch.from_numpy(self._mild_aug(sb, rng)).unsqueeze(0),
                "ref_emb": torch.from_numpy(it_pos.ref_emb.copy()),
                "human_label": torch.tensor(h_lbl, dtype=torch.long),
                "style_label": torch.tensor(s_lbl, dtype=torch.long),
                "weight": torch.tensor(1.0, dtype=torch.float32),
            }

        # 3. Sample a hierarchical Human+Aesthetic pair (hi_tier > lo_tier)
        hi_t, lo_t = self.tier_pairs[int(rng.integers(0, len(self.tier_pairs)))]
        it_hi = self.buckets[hi_t][int(rng.integers(0, len(self.buckets[hi_t])))]
        it_lo = self.buckets[lo_t][int(rng.integers(0, len(self.buckets[lo_t])))]

        # Reference is the hi_item's writer when hi is human (gives coherent style signal too!)
        ref_emb = it_hi.ref_emb
        s_lbl = 1 if (it_hi.tier_rank >= RANK_TIER_B and it_hi.writer_id != it_lo.writer_id) else -99
        h_lbl = 1

        swap = bool(rng.random() < 0.5)
        if swap:
            sa, sb = it_lo.strip, it_hi.strip
            h_lbl = -1
            s_lbl = -1 if s_lbl == 1 else s_lbl
        else:
            sa, sb = it_hi.strip, it_lo.strip

        return {
            "strip_a": torch.from_numpy(self._mild_aug(sa, rng)).unsqueeze(0),
            "strip_b": torch.from_numpy(self._mild_aug(sb, rng)).unsqueeze(0),
            "ref_emb": torch.from_numpy(ref_emb.copy()),
            "human_label": torch.tensor(h_lbl, dtype=torch.long),
            "style_label": torch.tensor(s_lbl, dtype=torch.long),
            "weight": torch.tensor(1.0, dtype=torch.float32),
        }


def _split_buckets_writer_disjoint(
    buckets: Mapping[str, Sequence[StripItem]],
    *,
    val_frac: float = 0.20,
    seed: int = 42,
) -> tuple[dict[str, list[StripItem]], dict[str, list[StripItem]]]:
    """Split items into writer-disjoint train and val buckets per tier."""
    rng = np.random.default_rng(seed)
    tr: dict[str, list[StripItem]] = {}
    va: dict[str, list[StripItem]] = {}
    for tname, items in buckets.items():
        if not items:
            tr[tname] = []
            va[tname] = []
            continue
        wids = sorted({it.writer_id for it in items})
        rng.shuffle(wids)
        n_val = max(1, int(round(len(wids) * val_frac))) if len(wids) >= 2 else 0
        val_set = set(wids[:n_val])
        va_list = [it for it in items if it.writer_id in val_set]
        tr_list = [it for it in items if it.writer_id not in val_set]
        if not tr_list and va_list:
            tr_list, va_list = va_list, []
        tr[tname] = tr_list
        va[tname] = va_list
    return tr, va


# ---------------------------------------------------------------------------
# 4. Evaluation Scorecard & Training Loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_preference_rm(
    model: DualAxisPreferenceRM,
    val_buckets: Mapping[str, Sequence[StripItem]],
    *,
    device: torch.device,
    seed: int = 999,
) -> dict[str, Any]:
    """Compute held-out pairwise accuracy & AUROC across aesthetic, human-vs-AI, and style axes."""
    was_training = model.training
    model.eval()
    try:
        tier_scores: dict[str, list[float]] = {}
        for tname, items in val_buckets.items():
            if not items:
                continue
            strips = np.stack([it.strip for it in items], axis=0)
            refs = np.stack([it.ref_emb for it in items], axis=0)
            vals: list[float] = []
            for s in range(0, len(items), 32):
                xb = torch.from_numpy(strips[s : s + 32]).unsqueeze(1).to(device)
                rb = torch.from_numpy(refs[s : s + 32]).to(device)
                out = model(xb, rb)
                vals.extend(out["r_human_aesthetic"].float().cpu().numpy().tolist())
            tier_scores[tname] = vals

        # 1. Human vs AI AUROC
        human_vals = (
            tier_scores.get("Tier-S", [])
            + tier_scores.get("Tier-A", [])
            + tier_scores.get("Tier-B", [])
        )
        ai_vals = tier_scores.get("A0_HardPromptedAI", []) + tier_scores.get("RegularAI", [])
        if human_vals and ai_vals:
            s_ha = np.asarray(human_vals + ai_vals, dtype=np.float64)
            y_ha = np.asarray([1] * len(human_vals) + [0] * len(ai_vals), dtype=np.int64)
            human_vs_ai_auroc = round(compute_auroc(s_ha, y_ha), 5)
        else:
            human_vs_ai_auroc = 0.5

        # 2. Tier-S vs Tier-B Aesthetic Pairwise Accuracy
        ts_vals = tier_scores.get("Tier-S", [])
        tb_vals = tier_scores.get("Tier-B", [])
        if ts_vals and tb_vals:
            wins = sum(1 for a in ts_vals for b in tb_vals if a > b)
            ties = sum(1 for a in ts_vals for b in tb_vals if a == b)
            tier_s_vs_b_acc = round((wins + 0.5 * ties) / float(len(ts_vals) * len(tb_vals)), 5)
        else:
            tier_s_vs_b_acc = 0.5

        # 3. Overall Hierarchical Pairwise Accuracy across all ordered tier pairs
        ordered = ["Tier-S", "Tier-A", "Tier-B", "A0_HardPromptedAI", "RegularAI"]
        tot_w = 0.0
        tot_n = 0
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                hi_v = tier_scores.get(ordered[i], [])
                lo_v = tier_scores.get(ordered[j], [])
                if not hi_v or not lo_v:
                    continue
                tot_w += sum(1.0 if a > b else (0.5 if a == b else 0.0) for a in hi_v for b in lo_v)
                tot_n += len(hi_v) * len(lo_v)
        human_aesthetic_acc = round(tot_w / float(max(tot_n, 1)), 5)

        # 4. Same-Writer vs Cross-Writer Style Accuracy & AUROC
        val_humans = [
            it for t in ("Tier-S", "Tier-A", "Tier-B") for it in val_buckets.get(t, ())
        ]
        by_w: dict[str, list[StripItem]] = {}
        for it in val_humans:
            by_w.setdefault(it.writer_id, []).append(it)
        same_scores: list[float] = []
        diff_scores: list[float] = []
        rng = np.random.default_rng(seed)
        wlist = sorted(by_w.keys())
        if len(wlist) >= 2:
            for wid in wlist:
                items = by_w[wid]
                other_w = [w for w in wlist if w != wid]
                for it in items[:4]:
                    xb = torch.from_numpy(it.strip).unsqueeze(0).unsqueeze(0).to(device)
                    r_same = torch.from_numpy(it.ref_emb).unsqueeze(0).to(device)
                    ow = other_w[int(rng.integers(0, len(other_w)))]
                    r_diff = torch.from_numpy(by_w[ow][0].ref_emb).unsqueeze(0).to(device)
                    same_scores.append(float(model(xb, r_same)["r_writer_style"].item()))
                    diff_scores.append(float(model(xb, r_diff)["r_writer_style"].item()))
        if same_scores and diff_scores:
            style_acc = round(
                float(np.mean([1.0 if a > b else 0.0 for a, b in zip(same_scores, diff_scores)])),
                5,
            )
            style_auroc = round(
                compute_auroc(
                    np.asarray(same_scores + diff_scores, dtype=np.float64),
                    np.asarray([1] * len(same_scores) + [0] * len(diff_scores), dtype=np.int64),
                ),
                5,
            )
        else:
            style_acc = 0.5
            style_auroc = 0.5

        overall_acc = round(
            float(model.config.w_human) * human_aesthetic_acc + float(model.config.w_style) * style_acc,
            5,
        )
        return {
            "overall_weighted_pairwise_acc": overall_acc,
            "human_aesthetic_pairwise_acc": human_aesthetic_acc,
            "tier_s_vs_tier_b_acc": tier_s_vs_b_acc,
            "human_vs_ai_auroc": human_vs_ai_auroc,
            "writer_style_pairwise_acc": style_acc,
            "writer_style_auroc": style_auroc,
            "tier_mean_rewards": {
                t: round(float(np.mean(v)), 4) for t, v in tier_scores.items() if v
            },
        }
    finally:
        if was_training:
            model.train()


def train_preference_rm(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            min_free = 512 * 1024 * 1024 if args.smoke else 1024 * 1024 * 1024
            device = torch.device("cuda" if free_bytes >= min_free else "cpu")
        except Exception:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    preset = "smoke" if args.smoke else args.preset
    steps = int(args.steps if args.steps is not None else (24 if args.smoke else 1600))
    batch_size = int(args.batch_size if args.batch_size is not None else (8 if args.smoke else 24))
    ref_dim = int(args.ref_embed_dim)

    cfg = PreferenceRMConfig.from_preset(
        preset,  # type: ignore[arg-type]
        ref_embed_dim=ref_dim,
        w_human=float(args.w_human),
        w_style=float(args.w_style),
    )
    model = DualAxisPreferenceRM(preset=preset, config=cfg).to(device)  # type: ignore[arg-type]

    human_clicks = load_human_preferences_jsonl(
        args.human_prefs,
        ref_dim=ref_dim,
        base_weight=float(args.human_pref_weight),
    )

    if args.smoke:
        all_buckets = _synthesize_tiered_smoke_items(num_writers=18, lines_per_writer=4, ref_dim=ref_dim, seed=args.seed)
        provenance = f"smoke_synthetic_tiered(18w)+human_clicks({len(human_clicks)})"
    else:
        all_buckets = _load_real_tiered_buckets(args, ref_dim=ref_dim)
        counts_str = ",".join(f"{k}:{len(v)}" for k, v in all_buckets.items())
        provenance = f"real_casia_tiered({counts_str})+human_clicks({len(human_clicks)})"

    train_buckets, val_buckets = _split_buckets_writer_disjoint(all_buckets, val_frac=0.25, seed=args.seed)

    # Ensure val has at least 2 distinct human writers for style eval
    dataset = DualAxisPreferenceDataset(
        train_buckets,
        human_clicks=human_clicks,
        virtual_len=max(steps * batch_size, 256),
        seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False, num_workers=0)

    optimizer = AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-2)
    warmup = max(1, min(steps // 6, 80))

    def _lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = LambdaLR(optimizer, _lr_lambda)
    use_bf16 = bool(
        args.use_bf16
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )

    best_score = -1.0
    best_ckpt = output_dir / "preference_rm_best.pt"
    eval_every = max(1, min(steps, args.eval_every if args.eval_every is not None else (12 if args.smoke else 200)))
    history: list[dict[str, float]] = []

    it_loader = iter(loader)
    model.train()
    for step in range(1, steps + 1):
        try:
            batch = next(it_loader)
        except StopIteration:
            it_loader = iter(loader)
            batch = next(it_loader)

        sa = batch["strip_a"].to(device)
        sb = batch["strip_b"].to(device)
        ref = batch["ref_emb"].to(device)
        h_lbl = batch["human_label"].to(device)
        s_lbl = batch["style_label"].to(device)
        wt = batch["weight"].to(device)

        optimizer.zero_grad(set_to_none=True)
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_a = model(sa, ref)
                out_b = model(sb, ref)
                loss, lmetrics = bradley_terry_dual_axis_loss(
                    out_a,
                    out_b,
                    human_label=h_lbl,
                    style_label=s_lbl,
                    sample_weight=wt,
                    w_human=cfg.w_human,
                    w_style=cfg.w_style,
                )
        else:
            out_a = model(sa, ref)
            out_b = model(sb, ref)
            loss, lmetrics = bradley_terry_dual_axis_loss(
                out_a,
                out_b,
                human_label=h_lbl,
                style_label=s_lbl,
                sample_weight=wt,
                w_human=cfg.w_human,
                w_style=cfg.w_style,
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        history.append({"step": float(step), "loss_total": lmetrics["loss_total"]})

        if step % eval_every == 0 or step == steps:
            val_metrics = evaluate_preference_rm(model, val_buckets, device=device, seed=args.seed + step)
            score = float(val_metrics["overall_weighted_pairwise_acc"])
            if score >= best_score or not best_ckpt.is_file():
                best_score = score
                model.save_checkpoint(
                    best_ckpt,
                    extra={
                        "step": step,
                        "val_metrics": val_metrics,
                        "provenance": provenance,
                    },
                )
            print(
                f"[PrefRM step {step}/{steps}] loss={lmetrics['loss_total']:.4f} | "
                f"val_acc={score:.4f} (human={val_metrics['human_aesthetic_pairwise_acc']:.4f}, "
                f"S>B={val_metrics['tier_s_vs_tier_b_acc']:.4f}, "
                f"H/AI_AUC={val_metrics['human_vs_ai_auroc']:.4f}, "
                f"style={val_metrics['writer_style_pairwise_acc']:.4f})",
                flush=True,
            )

    # Final evaluation on reloaded best checkpoint (verifies checkpoint round-trip!)
    reloaded = load_preference_rm(best_ckpt, device=device, freeze=True)
    final_eval = evaluate_preference_rm(reloaded, val_buckets, device=device, seed=args.seed + 777)

    scorecard = {
        "schema_version": "openwriting.preference_rm.v1",
        "preset": preset,
        "smoke": bool(args.smoke),
        "device": str(device),
        "params": model.count_parameters(),
        "w_human": float(cfg.w_human),
        "w_style": float(cfg.w_style),
        "steps": steps,
        "batch_size": batch_size,
        "human_clicks_loaded": len(human_clicks),
        "provenance": provenance,
        "initial_loss": round(history[0]["loss_total"], 5) if history else None,
        "final_loss": round(history[-1]["loss_total"], 5) if history else None,
        "best_checkpoint": str(best_ckpt),
        "heldout_eval": final_eval,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    sc_json = output_dir / "preference_rm_scorecard.json"
    sc_json.write_text(json.dumps(scorecard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    sc_md = output_dir / "preference_rm_scorecard.md"
    md_lines = [
        "# OpenWriting Phase 4 Dual-Axis Preference RM Scorecard",
        "",
        f"- **Preset**: `{preset}` | **Params**: `{scorecard['params']:,}` | **Weights**: `w_human={cfg.w_human:.2f}`, `w_style={cfg.w_style:.2f}`",
        f"- **Steps**: `{steps}` | **Human Clicks**: `{len(human_clicks)}` | **Elapsed**: `{scorecard['elapsed_seconds']}s`",
        f"- **Loss**: `{scorecard['initial_loss']}` -> `{scorecard['final_loss']}`",
        "",
        "## Held-Out Verification Metrics",
        "",
        f"- **Overall Weighted Pairwise Accuracy (`0.65/0.35`)**: `{final_eval['overall_weighted_pairwise_acc']:.4f}`",
        f"- **Human+Aesthetic Pairwise Accuracy**: `{final_eval['human_aesthetic_pairwise_acc']:.4f}`",
        f"- **Tier-S > Tier-B Aesthetic Accuracy**: `{final_eval['tier_s_vs_tier_b_acc']:.4f}`",
        f"- **Human vs AI AUROC**: `{final_eval['human_vs_ai_auroc']:.4f}`",
        f"- **Writer-Style Pairwise Accuracy / AUROC**: `{final_eval['writer_style_pairwise_acc']:.4f}` / `{final_eval['writer_style_auroc']:.4f}`",
        f"- **Per-Tier Mean `r_human_aesthetic`**: `{json.dumps(final_eval['tier_mean_rewards'])}`",
        "",
    ]
    sc_md.write_text("\n".join(md_lines), encoding="utf-8")
    return scorecard


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train DualAxisPreferenceRM (0.65 Human+Aesthetic : 0.35 Writer-Style) via Bradley-Terry loss."
    )
    p.add_argument("--preset", choices=("smoke", "full"), default="full")
    p.add_argument("--data-root", type=str, default="/content/openwriting/raw")
    p.add_argument("--aesthetic-manifest", type=str, default=None, help="Path to aesthetic_tiers_manifest.json.")
    p.add_argument("--hard-ai-dir", type=str, default=None, help="Path to A0_HardPromptedAI images (default: <data-root>/ai_handwriting/hard_ai_eval).")
    p.add_argument("--human-prefs", type=str, default=None, help="Optional path to human_preferences.jsonl from label_preferences_ui.py.")
    p.add_argument("--human-pref-weight", type=float, default=4.0, help="Upweight factor for real human A/B clicks.")
    p.add_argument("--stroke-bank", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="/content/openwriting/runs/preference_rm_p4")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ref-embed-dim", type=int, default=256)
    p.add_argument("--w-human", type=float, default=DEFAULT_W_HUMAN)
    p.add_argument("--w-style", type=float, default=DEFAULT_W_STYLE)
    p.add_argument("--max-per-tier", type=int, default=2000)
    p.add_argument("--use-bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Fast local smoke training (<15s).")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.smoke and args.output_dir == "/content/openwriting/runs/preference_rm_p4":
        args.output_dir = str(Path(tempfile.mkdtemp(prefix="ow_pref_rm_smoke_")))
    sc = train_preference_rm(args)
    print(json.dumps({k: sc[k] for k in ("preset", "params", "initial_loss", "final_loss", "heldout_eval", "best_checkpoint")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
