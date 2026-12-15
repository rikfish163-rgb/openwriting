#!/usr/bin/env python3
"""Train Dual-Domain Human-vs-AI Authenticity Critics (`HumanVsAICritic` + `EvalHumanDetector`).

Trains TWO strictly architecturally distinct, data-disjoint critics on `(96, 512)`
ink-absorption line strips (`0 = paper, 1 = ink`):

1. `HumanVsAICritic` (~9.69M full, Spectral-Norm Multi-Scale CNN + 1D Horizontal
   Transformer + 7-metric physical forensics, trained with R1 gradient penalty) ->
   `human_critic_best.pt` for high-weight generator training (`lambda_human=0.80`).
2. `EvalHumanDetector` (~3.49M full, ConvNeXt-7x7 + 2D FFT Spectral + BiGRU + forensics,
   trained on strictly disjoint human writers and held-out AI split) ->
   `eval_human_detector_best.pt` for leakage-free benchmark evaluation (`P_human`, `Beat-AI`).

Data Composition (zero leakage between Critic vs EvalDetector vs Held-out Test):
- **Real Human Positives**:
  - `Teklia/CASIA-HWDB2-line` real offline human handwritten lines (`data/*.parquet`)
  - R0-rendered real `CASIA-OLHWDB 2.x` online human lines (`diffink_drive/.../*.h5`)
    so the critic NEVER cheats on Tier-R0 rendering style instead of human casualness!
  - Optional `/content/openwriting/raw/human_extra/` real casual human strips
- **4-Tier AI / Uncanny-Neat Negatives**:
  - `A1`: Real frontier AI extracted strips (`train_ai_strips.npz` / `train_ai/` for
    `HumanVsAICritic`; strictly held-out `eval_ai_strips.npz` / `eval_ai/` for
    `EvalHumanDetector` & final `Real vs NanoBanana3` AUROC!)
  - `A2`: Multi-font TTF-jitter handwriting simulator lines (`/content/openwriting/raw/handwriting_fonts/`
    or system CJK fonts + optional `/content/openwriting/raw/ai_synthetic_extra/`)
  - `A3`: Sterile canonical `StrokeBank` `k=0` uniform-box / constant-pressure / flat-baseline
    lines rendered through Tier-R0
  - `A4`: Paired causal AI-neat counterfactuals (`make_causal_neat_counterfactual` applied
    directly to real human lines — equalized height/pitch, flat baseline, cloned repeats,
    mild smoothing)

Usage:
  # Fast local smoke verification (<15s on RTX 3070 CUDA / CPU):
  python scripts/train_human_critic_colab.py --smoke --output-dir /tmp/openwriting_human_critic_smoke

  # Full Colab A100 BF16 training (~8-12 min):
  python -u scripts/train_human_critic_colab.py --preset full \\
      --data-root /content/openwriting/raw \\
      --stroke-bank /content/openwriting/processed/stroke_bank_real.npz \\
      --critic-steps 1800 --detector-steps 1200 \\
      --output-dir /content/openwriting/runs/human_critic
"""

from __future__ import annotations

import argparse
import functools
import io
import json
import math
import os
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

from openwriting.verification.human_critic import (
    FORENSIC_FEATURE_NAMES,
    LINE_STRIP_H,
    LINE_STRIP_W,
    EvalHumanDetector,
    HumanVsAICritic,
    extract_human_forensics,
    make_causal_neat_counterfactual,
    normalize_image_to_ink_strip,
)

# Chinese physics & everyday prose corpus for A2 (TTF-jitter) & A3 (Sterile StrokeBank) synthesis
_SAMPLE_LINES: tuple[str, ...] = (
    "掌握气垫导轨与光电门测量物体运动规律的实验方法验证匀加速直线运动",
    "测量距离与时间关系记录五组有效实验数据并计算瞬时速度与平均加速度",
    "日照香炉生紫烟遥看瀑布挂前川飞流直下三千尺疑是银河落九天",
    "床前明月光疑是地上霜举头望明月低头思故乡静夜思李白",
    "当滑块在倾斜气垫导轨上由静止释放时空气膜显著减小了滑动摩擦力",
    "由实验数据拟合曲线可知位移与时间平方呈良好线性关系误差在允许范围内",
    "一二三四五六七八九十百千万测量时间温度质量压强电阻电流电压功率",
    "物理实验报告姓名学号日期同组人实验目的实验原理仪器用具步骤与结论",
    "计算平均加速度与标准不确定度分析系统误差与偶然误差的主要来源",
    "经过多次重复测量发现滑块通过光电门的时间随下滑距离增加而单调减小",
)


# ---------------------------------------------------------------------------
# Metrics: Exact ROC-AUC (Rank-based, zero sklearn dependency)
# ---------------------------------------------------------------------------


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute exact AUROC via Mann-Whitney U / rank sum (1 = Real Human, 0 = AI/Neat)."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average rank
    s_sorted = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    pos_rank_sum = float(ranks[y == 1].sum())
    u = pos_rank_sum - 0.5 * n_pos * (n_pos + 1)
    return float(np.clip(u / float(n_pos * n_neg), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Font Discovery & 4-Tier Strip Generators (A1, A2, A3, A4) + Real Human Loaders
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=4)
def discover_handwriting_fonts(font_dir_str: str | None) -> tuple[str, ...]:
    """Discover usable Chinese TTF/OTF/TTC fonts from font_dir + system CJK fallback."""
    paths: list[str] = []
    if font_dir_str:
        fdir = Path(font_dir_str)
        if fdir.is_dir():
            for p in sorted(fdir.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".ttf", ".otf", ".ttc"}:
                    paths.append(str(p))

    system_candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
    )
    for sp in system_candidates:
        if Path(sp).is_file() and sp not in paths:
            paths.append(sp)

    if not paths:
        try:
            proc = subprocess.run(
                ["fc-match", "-f", "%{file}", "sans:lang=zh"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            found = proc.stdout.strip()
            if found and Path(found).is_file():
                paths.append(found)
        except Exception:
            pass

    # Filter to fonts Pillow can actually load
    usable: list[str] = []
    for p in paths:
        try:
            ImageFont.truetype(p, size=36)
            usable.append(p)
        except Exception:
            continue
    return tuple(usable)


def render_ttf_jitter_strip(
    font_paths: Sequence[str],
    rng: np.random.Generator,
) -> np.ndarray:
    """Tier A2 Negative: Render a Chinese line from a TTF/handwriting font with affine jitter."""
    line = str(_SAMPLE_LINES[int(rng.integers(0, len(_SAMPLE_LINES)))])
    n_chars = int(rng.integers(9, min(16, len(line)) + 1))
    start = int(rng.integers(0, max(1, len(line) - n_chars + 1)))
    text = line[start : start + n_chars]

    canvas = Image.new("L", (LINE_STRIP_W, LINE_STRIP_H), 0)
    draw = ImageDraw.Draw(canvas)

    font_size = int(rng.integers(32, 46))
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont
    if font_paths:
        fpath = str(font_paths[int(rng.integers(0, len(font_paths)))])
        try:
            font = ImageFont.truetype(fpath, size=font_size)
        except Exception:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()

    # Mechanical AI/TTF-style uniform pitch with small i.i.d. jitter (lacks organic AR(1) & stroke variance)
    pitch = float(rng.uniform(0.95, 1.12)) * font_size
    x_cur = float(rng.uniform(10.0, 26.0))
    y_base = float(rng.uniform(22.0, 32.0))
    ink_val = int(rng.integers(185, 245))

    for ch in text:
        if x_cur + font_size > LINE_STRIP_W - 8:
            break
        dx = float(rng.normal(0.0, 1.2))
        dy = float(rng.normal(0.0, 1.3))
        draw.text((x_cur + dx, y_base + dy), ch, fill=ink_val, font=font)
        x_cur += pitch

    # Mild global rotation/scale + slight Gaussian blur (mimics TTF/diffusion render)
    angle = float(rng.uniform(-1.5, 1.5))
    if abs(angle) > 0.2:
        canvas = canvas.rotate(angle, resample=Image.BILINEAR, fillcolor=0)
    sigma = float(rng.uniform(0.35, 0.85))
    canvas = canvas.filter(ImageFilter.GaussianBlur(radius=sigma))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def _render_polylines_to_strip(
    char_strokes_list: Sequence[Sequence[np.ndarray]],
    *,
    char_boxes: Sequence[tuple[float, float, float, float]],
    stroke_widths: Sequence[float],
    ink_intensities: Sequence[float],
    blur_sigma: float = 0.45,
) -> np.ndarray:
    """Fast anti-aliased rasterizer of normalized `[0, 1]^2` character polylines into `(96, 512)`."""
    # Draw at 2x supersampled resolution then downsample for crisp anti-aliased ink absorption
    ss = 2
    img = Image.new("L", (LINE_STRIP_W * ss, LINE_STRIP_H * ss), 0)
    draw = ImageDraw.Draw(img)

    for strokes, (x0, y0, bw, bh), sw, inten in zip(
        char_strokes_list, char_boxes, stroke_widths, ink_intensities
    ):
        val = int(np.clip(round(inten * 255.0), 40, 255))
        w_px = max(1, int(round(sw * ss)))
        for pts in strokes:
            if len(pts) == 0:
                continue
            px = (x0 + pts[:, 0] * bw) * ss
            py = (y0 + pts[:, 1] * bh) * ss
            coords = [(float(px[i]), float(py[i])) for i in range(len(pts))]
            if len(coords) == 1:
                cx, cy = coords[0]
                r = max(1.0, 0.5 * w_px)
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=val)
            else:
                draw.line(coords, fill=val, width=w_px, joint="curve")

    down = img.resize((LINE_STRIP_W, LINE_STRIP_H), Image.BILINEAR)
    if blur_sigma > 0.05:
        down = down.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
    return np.clip(np.asarray(down, dtype=np.float32) / 255.0, 0.0, 1.0)


def _eval_cubic_np(ctrl: np.ndarray, n_pts: int = 8) -> np.ndarray:
    ts = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)[:, None]
    omt = 1.0 - ts
    return (
        (omt**3) * ctrl[0:1]
        + 3.0 * (omt**2) * ts * ctrl[1:2]
        + 3.0 * omt * (ts**2) * ctrl[2:3]
        + (ts**3) * ctrl[3:4]
    )


def render_sterile_strokebank_strip(
    stroke_bank: Any | None,
    rng: np.random.Generator,
) -> np.ndarray:
    """Tier A3 Negative: Sterile canonical `StrokeBank` `k=0`, uniform boxes, flat baseline, const width."""
    line = str(_SAMPLE_LINES[int(rng.integers(0, len(_SAMPLE_LINES)))])
    n_chars = int(rng.integers(9, min(15, len(line)) + 1))
    start = int(rng.integers(0, max(1, len(line) - n_chars + 1)))
    text = line[start : start + n_chars]

    # Sterile uniform box size, constant pitch, ruler-flat baseline, constant stroke width & pressure!
    box_s = float(rng.uniform(32.0, 42.0))
    pitch = box_s * float(rng.uniform(1.04, 1.14))
    y_top = 0.5 * (LINE_STRIP_H - box_s)
    x_start = float(rng.uniform(10.0, 22.0))
    const_sw = float(rng.uniform(1.8, 2.5))
    const_inten = float(rng.uniform(0.84, 0.94))

    char_strokes: list[list[np.ndarray]] = []
    boxes: list[tuple[float, float, float, float]] = []
    sws: list[float] = []
    intens: list[float] = []

    for idx, ch in enumerate(text):
        x0 = x_start + idx * pitch
        if x0 + box_s > LINE_STRIP_W - 6:
            break
        pts_list: list[np.ndarray] = []
        if stroke_bank is not None:
            try:
                proto = stroke_bank.get_canonical(ch)
                if hasattr(proto, "bezier"):
                    for seg_i in range(len(proto.bezier)):
                        pts_list.append(_eval_cubic_np(np.asarray(proto.bezier[seg_i], dtype=np.float32), n_pts=7))
            except Exception:
                pts_list = []
        if not pts_list:
            # Deterministic canonical procedural glyph template
            ch_rng = np.random.default_rng(ord(ch) * 97 + 13)
            for _ in range(int(ch_rng.integers(3, 6))):
                p0 = ch_rng.uniform(0.12, 0.88, size=2).astype(np.float32)
                p1 = ch_rng.uniform(0.12, 0.88, size=2).astype(np.float32)
                t = np.linspace(0.0, 1.0, 6, dtype=np.float32)[:, None]
                pts_list.append(p0[None, :] * (1.0 - t) + p1[None, :] * t)

        char_strokes.append(pts_list)
        boxes.append((x0, y_top, box_s, box_s))
        sws.append(const_sw)
        intens.append(const_inten)

    return _render_polylines_to_strip(
        char_strokes,
        char_boxes=boxes,
        stroke_widths=sws,
        ink_intensities=intens,
        blur_sigma=float(rng.uniform(0.45, 0.75)),
    )


def _load_npz_or_image_strips(
    path_or_dir: Path,
    *,
    max_strips: int = 2000,
    seed: int = 42,
) -> list[np.ndarray]:
    """Load pre-sliced `(N, 96, 512)` `.npz` strips OR slice raw images/parquets cleanly."""
    strips: list[np.ndarray] = []
    if not path_or_dir.exists():
        return strips

    rng = np.random.default_rng(seed)

    def _consume_npz(npz_path: Path) -> None:
        try:
            with np.load(npz_path, allow_pickle=False) as z:
                arr = None
                for k in ("strips", "images", "data", "arr_0"):
                    if k in z:
                        arr = z[k]
                        break
                if arr is None and len(z.files) > 0:
                    arr = z[z.files[0]]
                if arr is None:
                    return
                arr = np.asarray(arr)
                if arr.ndim == 4 and arr.shape[1] == 1:
                    arr = arr[:, 0]
                elif arr.ndim == 4 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                if arr.ndim != 3:
                    return
                n = arr.shape[0]
                order = rng.permutation(n) if n > max_strips else np.arange(n)
                for i in order:
                    if len(strips) >= max_strips:
                        break
                    item = arr[int(i)].astype(np.float32)
                    if item.max() > 1.5:
                        item = item / 255.0
                    item = np.clip(item, 0.0, 1.0)
                    if item.shape != (LINE_STRIP_H, LINE_STRIP_W):
                        item = normalize_image_to_ink_strip(item, already_ink_absorption=True)
                    if float(item.mean()) >= 0.008:
                        strips.append(item.astype(np.float32))
        except Exception:
            pass

    if path_or_dir.is_file() and path_or_dir.suffix.lower() == ".npz":
        _consume_npz(path_or_dir)
        return strips

    # 1. Check .npz caches first
    for npz_p in sorted(path_or_dir.rglob("*.npz")):
        _consume_npz(npz_p)
        if len(strips) >= max_strips:
            return strips

    # 2. Check .parquet shards (e.g. CASIA-HWDB2-line, human_extra, ai_synthetic_extra)
    pq_files = sorted(path_or_dir.rglob("*.parquet"))
    if pq_files and len(strips) < max_strips:
        try:
            import pyarrow.parquet as pq  # type: ignore

            for pqf in pq_files:
                if len(strips) >= max_strips:
                    break
                pf = pq.ParquetFile(pqf)
                cols = set(pf.schema_arrow.names)
                img_col = next((c for c in ("image", "img", "png") if c in cols), None)
                if img_col is None:
                    continue
                rg_order = rng.permutation(pf.num_row_groups).tolist() if pf.num_row_groups > 1 else [0]
                for rg in rg_order:
                    if len(strips) >= max_strips:
                        break
                    tbl = pf.read_row_group(rg, columns=[img_col])
                    col = tbl.column(img_col).to_pylist()
                    r_order = rng.permutation(len(col)) if len(col) > 1 else np.arange(len(col))
                    for r in r_order:
                        if len(strips) >= max_strips:
                            break
                        raw = col[int(r)]
                        try:
                            if isinstance(raw, Mapping) and raw.get("bytes"):
                                im = Image.open(io.BytesIO(raw["bytes"])).convert("L")
                            elif isinstance(raw, (bytes, bytearray)):
                                im = Image.open(io.BytesIO(raw)).convert("L")
                            elif isinstance(raw, Mapping) and raw.get("path") and Path(str(raw["path"])).is_file():
                                im = Image.open(str(raw["path"])).convert("L")
                            else:
                                continue
                            st = normalize_image_to_ink_strip(im, already_ink_absorption=False)
                            if float(st.mean()) >= 0.01:
                                strips.append(st)
                        except Exception:
                            continue
        except Exception:
            pass

    # 3. Raw page/line images (.png/.jpg/.jpeg) — slice multi-line pages into (96, 512) strips!
    if len(strips) < max_strips:
        img_paths = sorted(
            p for p in path_or_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        )
        for ip in img_paths:
            if len(strips) >= max_strips:
                break
            try:
                im = Image.open(ip).convert("L")
                w0, h0 = im.size
                if h0 > w0 * 0.55 and h0 >= 220:
                    # Multi-line full page -> slice horizontal ink bands cleanly
                    arr = np.asarray(im, dtype=np.float32) / 255.0
                    full_ink = normalize_image_to_ink_strip(
                        arr, target_h=h0, target_w=w0, already_ink_absorption=False
                    )
                    row_e = full_ink.mean(axis=1)
                    thr = max(0.015, float(np.percentile(row_e, 55)) * 1.4)
                    in_band = False
                    y_s = 0
                    bands: list[tuple[int, int]] = []
                    for y in range(h0):
                        if row_e[y] >= thr and not in_band:
                            in_band = True
                            y_s = y
                        elif row_e[y] < thr and in_band:
                            in_band = False
                            if y - y_s >= 14:
                                bands.append((max(0, y_s - 6), min(h0, y + 6)))
                    if in_band and h0 - y_s >= 14:
                        bands.append((max(0, y_s - 6), h0))
                    for y0, y1 in bands:
                        if len(strips) >= max_strips:
                            break
                        crop = full_ink[y0:y1, :]
                        st = normalize_image_to_ink_strip(crop, already_ink_absorption=True)
                        if float(st.mean()) >= 0.012:
                            strips.append(st)
                else:
                    st = normalize_image_to_ink_strip(im, already_ink_absorption=False)
                    if float(st.mean()) >= 0.01:
                        strips.append(st)
            except Exception:
                continue

    return strips


def _load_r0_rendered_casia_online_human_strips(
    diffink_dir: Path,
    *,
    max_strips: int = 1200,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Render real CASIA-OLHWDB 2.x online human trajectories into (96, 512) strips (writer-disjoint!).

    Returns ``(critic_human_r0_strips, detector_human_r0_strips)`` with zero writer overlap,
    bridging the Tier-R0/R1 motor rendering domain so critics never rely on scanner shortcuts!
    """
    if not diffink_dir.exists():
        return [], []
    h5_files = sorted(p for p in diffink_dir.rglob("*.h5") if p.name in ("train.h5", "train_original.h5", "val.h5"))
    if not h5_files:
        return [], []

    try:
        from openwriting.data.casia_loader import iter_diffink_h5_chars
    except Exception:
        return [], []

    rng = np.random.default_rng(seed)
    by_writer: dict[str, list[list[np.ndarray]]] = {}
    max_writers = 260
    chars_per_writer = 24
    for h5f in h5_files:
        try:
            for wid, _ch, raw_strokes in iter_diffink_h5_chars(h5f):
                if wid not in by_writer and len(by_writer) >= max_writers:
                    continue
                lst = by_writer.setdefault(wid, [])
                if len(lst) >= chars_per_writer:
                    continue
                norm_st: list[np.ndarray] = []
                valid_xy = [np.asarray(rs.xy, dtype=np.float32) for rs in raw_strokes if len(rs.xy) > 0]
                if not valid_xy:
                    continue
                all_p = np.concatenate(valid_xy, axis=0)
                mn = all_p.min(axis=0)
                mx = all_p.max(axis=0)
                span = max(float(mx[0] - mn[0]), float(mx[1] - mn[1]), 1e-3)
                for xy in valid_xy:
                    norm_st.append((xy - mn[None, :]) / span)
                lst.append(norm_st)
        except Exception:
            continue

    wids = sorted(w for w, v in by_writer.items() if len(v) >= 10)
    if len(wids) < 4:
        return [], []
    rng.shuffle(wids)
    mid = len(wids) // 2
    critic_wids, det_wids = wids[:mid], wids[mid:]

    def _compose_writer_lines(sub_wids: list[str], limit: int) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for wid in sub_wids:
            chars = by_writer[wid]
            # Compose 3-5 organic human lines per writer with natural human height/spacing/AR(1) baseline
            n_lines = max(1, min(5, limit // max(len(sub_wids), 1) + 1))
            for _ in range(n_lines):
                if len(out) >= limit:
                    return out
                k = int(rng.integers(8, min(14, len(chars)) + 1))
                idxs = rng.choice(len(chars), size=k, replace=False)
                chosen = [chars[int(i)] for i in idxs]
                base_h = float(rng.uniform(32.0, 44.0))
                x_cur = float(rng.uniform(8.0, 22.0))
                y_walk = float(rng.uniform(22.0, 32.0))
                boxes: list[tuple[float, float, float, float]] = []
                sws: list[float] = []
                intens: list[float] = []
                used_strokes: list[list[np.ndarray]] = []
                for ch_s in chosen:
                    # Stroke-count natural human sizing + AR(1) baseline wander + organic pitch
                    comp_scale = float(np.clip(0.76 + 0.045 * len(ch_s), 0.78, 1.14)) * float(rng.uniform(0.90, 1.12))
                    bh = base_h * comp_scale
                    bw = bh * float(rng.uniform(0.84, 1.10))
                    if x_cur + bw > LINE_STRIP_W - 6:
                        break
                    y_walk = float(np.clip(0.72 * y_walk + 0.28 * 27.0 + rng.normal(0.0, 2.8), 10.0, LINE_STRIP_H - bh - 6.0))
                    boxes.append((x_cur, y_walk, bw, bh))
                    used_strokes.append(ch_s)
                    sws.append(float(rng.uniform(1.4, 2.8)))
                    intens.append(float(rng.uniform(0.72, 0.98)))
                    x_cur += bw + float(rng.uniform(2.0, 11.5))
                if len(used_strokes) >= 4:
                    out.append(
                        _render_polylines_to_strip(
                            used_strokes,
                            char_boxes=boxes,
                            stroke_widths=sws,
                            ink_intensities=intens,
                            blur_sigma=float(rng.uniform(0.15, 0.35)),
                        )
                    )
        return out

    return (
        _compose_writer_lines(critic_wids, max_strips // 2),
        _compose_writer_lines(det_wids, max_strips // 2),
    )


def _synthesize_smoke_human_strip(rng: np.random.Generator) -> np.ndarray:
    """Synthesize a realistic casual human-like line strip for fast `--smoke` verification."""
    n_chars = int(rng.integers(9, 14))
    base_h = float(rng.uniform(30.0, 42.0))
    x_cur = float(rng.uniform(10.0, 24.0))
    y_walk = float(rng.uniform(22.0, 34.0))
    slant = float(rng.uniform(-0.18, 0.22))

    char_strokes: list[list[np.ndarray]] = []
    boxes: list[tuple[float, float, float, float]] = []
    sws: list[float] = []
    intens: list[float] = []

    for _ in range(n_chars):
        n_st = int(rng.integers(2, 7))
        # Natural stroke-count-dependent sizing + personal variance
        h_scale = float(np.clip(0.72 + 0.07 * n_st + rng.normal(0.0, 0.08), 0.65, 1.22))
        bh = base_h * h_scale
        bw = bh * float(rng.uniform(0.78, 1.15))
        if x_cur + bw > LINE_STRIP_W - 8:
            break
        # AR(1) organic baseline drift
        y_walk = float(np.clip(0.75 * y_walk + 0.25 * 28.0 + rng.normal(0.0, 3.2), 8.0, LINE_STRIP_H - bh - 6.0))
        pts_list: list[np.ndarray] = []
        for _ in range(n_st):
            p0 = rng.uniform(0.08, 0.92, size=2).astype(np.float32)
            p1 = rng.uniform(0.08, 0.92, size=2).astype(np.float32)
            mid = 0.5 * (p0 + p1) + rng.normal(0.0, 0.14, size=2).astype(np.float32)
            t = np.linspace(0.0, 1.0, 7, dtype=np.float32)[:, None]
            xy = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * mid + (t**2) * p1
            xy[:, 0] = np.clip(xy[:, 0] + slant * (xy[:, 1] - 0.5), 0.02, 0.98)
            pts_list.append(xy)
        char_strokes.append(pts_list)
        boxes.append((x_cur, y_walk, bw, bh))
        sws.append(float(rng.uniform(1.3, 2.9)))
        intens.append(float(rng.uniform(0.70, 0.99)))
        x_cur += bw + float(rng.uniform(1.5, 13.0))

    return _render_polylines_to_strip(
        char_strokes,
        char_boxes=boxes,
        stroke_widths=sws,
        ink_intensities=intens,
        blur_sigma=0.18,
    )


# ---------------------------------------------------------------------------
# Balanced 4-Tier Dataset (50% Real Human vs 50% [A1, A2, A3, A4])
# ---------------------------------------------------------------------------


class HumanVsAIDataset(Dataset):
    """Balanced dynamic dataset pairing Real Human strips against 4-tier AI/Neat negatives."""

    def __init__(
        self,
        real_strips: Sequence[np.ndarray],
        a1_ai_strips: Sequence[np.ndarray],
        a2_extra_strips: Sequence[np.ndarray],
        font_paths: Sequence[str],
        stroke_bank: Any | None,
        *,
        virtual_len: int = 8192,
        seed: int = 42,
    ) -> None:
        self.real_strips = list(real_strips)
        self.a1_ai_strips = list(a1_ai_strips)
        self.a2_extra_strips = list(a2_extra_strips)
        self.font_paths = list(font_paths)
        self.stroke_bank = stroke_bank
        self.virtual_len = int(virtual_len)
        self.base_seed = int(seed)

    def __len__(self) -> int:
        return self.virtual_len

    @staticmethod
    def _mild_augment_strip(strip: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply slight intensity/shift augmentation identically to both real & AI strips."""
        out = strip.copy()
        # Random horizontal shift (+/- 8px)
        dx = int(rng.integers(-8, 9))
        if dx != 0:
            shifted = np.zeros_like(out)
            if dx > 0:
                shifted[:, dx:] = out[:, :-dx]
            else:
                shifted[:, :dx] = out[:, -dx:]
            out = shifted
        # Random ink-contrast scaling (matched across both classes so critic cannot cheat on darkness!)
        gain = float(rng.uniform(0.82, 1.15))
        out = np.clip(out * gain, 0.0, 1.0)
        return out.astype(np.float32)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        rng = np.random.default_rng((self.base_seed + index * 1000003) & 0xFFFFFFFF)
        is_human = (index % 2 == 0)

        if is_human:
            strip = self.real_strips[int(rng.integers(0, len(self.real_strips)))]
            strip = self._mild_augment_strip(strip, rng)
            tier = 0  # Real Human
            label = 1.0
        else:
            # Sample across 4 negative tiers: A1 (if available), A2 (TTF), A3 (Sterile), A4 (CausalNeat)
            if self.a1_ai_strips:
                u = float(rng.random())
                if u < 0.30:
                    tier = 1
                elif u < 0.50:
                    tier = 2
                elif u < 0.72:
                    tier = 3
                else:
                    tier = 4
            else:
                u = float(rng.random())
                if u < 0.30:
                    tier = 2
                elif u < 0.62:
                    tier = 3
                else:
                    tier = 4

            if tier == 1:
                strip = self.a1_ai_strips[int(rng.integers(0, len(self.a1_ai_strips)))]
                strip = self._mild_augment_strip(strip, rng)
            elif tier == 2:
                if self.a2_extra_strips and rng.random() < 0.40:
                    strip = self.a2_extra_strips[int(rng.integers(0, len(self.a2_extra_strips)))]
                    strip = self._mild_augment_strip(strip, rng)
                else:
                    strip = render_ttf_jitter_strip(self.font_paths, rng)
            elif tier == 3:
                strip = render_sterile_strokebank_strip(self.stroke_bank, rng)
            else:
                base_real = self.real_strips[int(rng.integers(0, len(self.real_strips)))]
                strip = make_causal_neat_counterfactual(base_real, rng)
            label = 0.0

        return (
            torch.from_numpy(strip).unsqueeze(0),
            torch.tensor(label, dtype=torch.float32),
            tier,
        )


# ---------------------------------------------------------------------------
# Training Loops (R1 Gradient Penalty for HumanVsAICritic + Clean EvalHumanDetector)
# ---------------------------------------------------------------------------


def _r1_gradient_penalty(logits_real: torch.Tensor, x_real: torch.Tensor) -> torch.Tensor:
    """Compute smooth Lipschitz R1 gradient penalty 0.5 * E[||grad_x D(x_real)||^2] in FP32."""
    grads = torch.autograd.grad(
        outputs=logits_real.sum(),
        inputs=x_real,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    # Scale by 1/100 (equiv to per-patch gradient energy on 96x512=49K px) and soft-cap extreme outliers
    # so R1 smoothly regularizes Lipschitz slope without dwarfing BCE!
    per_sample = 0.5 * grads.float().pow(2).flatten(1).sum(dim=1)
    return torch.clamp(per_sample, max=100.0).mean()


@torch.no_grad()
def evaluate_model_per_tier(
    model: nn.Module,
    real_test: Sequence[np.ndarray],
    tier_negatives: Mapping[str, Sequence[np.ndarray]],
    *,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Compute exact AUROC, accuracy, mean P_human, and 7 forensics across every tier."""
    model.eval()

    def _score_list(strips: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        if not strips:
            return np.zeros((0,), dtype=np.float32), np.zeros((0, 7), dtype=np.float32)
        probs_all: list[np.ndarray] = []
        for_all: list[np.ndarray] = []
        for s in range(0, len(strips), batch_size):
            batch_np = np.stack(strips[s : s + batch_size], axis=0)
            xb = torch.from_numpy(batch_np).unsqueeze(1).to(device)
            out = model(xb)
            probs_all.append(out["prob_human"].float().cpu().numpy())
            for_all.append(out["forensics"].float().cpu().numpy())
        return np.concatenate(probs_all, axis=0), np.concatenate(for_all, axis=0)

    real_p, real_f = _score_list(real_test)
    tier_results: dict[str, Any] = {}
    all_neg_p: list[np.ndarray] = []

    for tier_name, neg_strips in tier_negatives.items():
        if not neg_strips:
            tier_results[tier_name] = {"num_samples": 0, "auroc": None, "neg_mean_p_human": None}
            continue
        neg_p, neg_f = _score_list(neg_strips)
        all_neg_p.append(neg_p)
        scores = np.concatenate([real_p, neg_p])
        labels = np.concatenate([np.ones(len(real_p)), np.zeros(len(neg_p))])
        auroc = compute_auroc(scores, labels)
        acc = 0.5 * (float((real_p >= 0.5).mean()) + float((neg_p < 0.5).mean()))
        tier_results[tier_name] = {
            "num_samples": int(len(neg_p)),
            "auroc": round(auroc, 5),
            "balanced_acc": round(acc, 5),
            "real_mean_p_human": round(float(real_p.mean()), 4),
            "neg_mean_p_human": round(float(neg_p.mean()), 4),
            "margin": round(float(real_p.mean() - neg_p.mean()), 4),
            "forensics_mean": {
                name: round(float(neg_f[:, idx].mean()), 4)
                for idx, name in enumerate(FORENSIC_FEATURE_NAMES)
            },
        }

    overall_neg = np.concatenate(all_neg_p, axis=0) if all_neg_p else np.zeros((0,), dtype=np.float32)
    overall_auroc = (
        compute_auroc(
            np.concatenate([real_p, overall_neg]),
            np.concatenate([np.ones(len(real_p)), np.zeros(len(overall_neg))]),
        )
        if len(overall_neg) > 0 and len(real_p) > 0
        else 0.5
    )

    return {
        "num_real_samples": int(len(real_p)),
        "real_mean_p_human": round(float(real_p.mean()), 4) if len(real_p) > 0 else 0.0,
        "real_forensics_mean": {
            name: round(float(real_f[:, idx].mean()), 4)
            for idx, name in enumerate(FORENSIC_FEATURE_NAMES)
        }
        if len(real_f) > 0
        else {},
        "overall_auroc": round(overall_auroc, 5),
        "tiers": tier_results,
    }


def _train_single_critic(
    model: nn.Module,
    name: str,
    dataset: HumanVsAIDataset,
    val_real: Sequence[np.ndarray],
    val_tiers: Mapping[str, Sequence[np.ndarray]],
    *,
    total_steps: int,
    batch_size: int,
    lr: float,
    use_r1: bool,
    r1_gamma: float,
    r1_every: int,
    eval_every: int,
    log_every: int,
    use_bf16: bool,
    device: torch.device,
    num_workers: int,
    best_ckpt_path: Path,
) -> dict[str, Any]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=1e-2, betas=(0.9, 0.99))
    warmup = max(1, int(round(total_steps * 0.08)))

    def _lr_fn(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(total_steps - warmup, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    scheduler = LambdaLR(optimizer, lr_lambda=_lr_fn)
    best_auroc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t_start = time.perf_counter()
    data_iter = iter(loader)

    print(
        f"[{name}] Training {model.__class__.__name__} ({sum(p.numel() for p in model.parameters()):,} params) | "
        f"steps={total_steps}, bs={batch_size}, lr={lr:.1e}, r1={use_r1}, bf16={use_bf16}",
        flush=True,
    )

    last_loss = 0.0
    last_r1 = 0.0
    for step in range(total_steps):
        try:
            xb, yb, _ = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            xb, yb, _ = next(data_iter)

        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        do_r1 = bool(use_r1 and ((step + 1) % r1_every == 0))

        model.train()
        optimizer.zero_grad(set_to_none=True)

        # Label smoothing 0.02 prevents overconfident logits & keeps generator gradients smooth
        y_smooth = yb * 0.96 + 0.02

        if do_r1:
            # Compute R1 on real strips strictly in FP32 with MATH SDPA backend on BOTH CUDA and CPU
            # (PyTorch 2.x Flash/Efficient SDPA lacks double-backward for create_graph=True!).
            from contextlib import nullcontext

            try:
                from torch.nn.attention import SDPBackend, sdpa_kernel

                r1_ctx = sdpa_kernel(SDPBackend.MATH)
            except Exception:
                r1_ctx = nullcontext()

            xb_r1 = xb.detach().float().requires_grad_(True)
            with r1_ctx:
                out = model(xb_r1)
                logits = out["logit"]
                loss_bce = F.binary_cross_entropy_with_logits(logits, y_smooth)
                real_mask = yb > 0.5
                if bool(real_mask.any()):
                    loss_r1 = _r1_gradient_penalty(logits[real_mask], xb_r1)
                else:
                    loss_r1 = logits.new_zeros(())
                loss = loss_bce + r1_gamma * loss_r1
            last_r1 = float(loss_r1.detach().item())
        elif use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(xb)
                loss_bce = F.binary_cross_entropy_with_logits(out["logit"].float(), y_smooth)
                loss = loss_bce
        else:
            out = model(xb)
            loss_bce = F.binary_cross_entropy_with_logits(out["logit"].float(), y_smooth)
            loss = loss_bce

        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0).item())
        optimizer.step()
        scheduler.step()
        last_loss = float(loss.detach().item())

        if (step + 1) == 1 or (step + 1) % log_every == 0 or (step + 1) == total_steps:
            with torch.no_grad():
                p = out["prob_human"].detach().float()
                p_real = float(p[yb > 0.5].mean().item()) if (yb > 0.5).any() else 0.5
                p_ai = float(p[yb < 0.5].mean().item()) if (yb < 0.5).any() else 0.5
            sps = float(step + 1) / max(time.perf_counter() - t_start, 1e-6)
            print(
                f"[{name} step {step+1:4d}/{total_steps}] loss={last_loss:.4f} (r1={last_r1:.4f}) | "
                f"P_human(real)={p_real:.3f} vs P_human(AI)={p_ai:.3f} | gnorm={gnorm:.2f} | {sps:.2f} step/s",
                flush=True,
            )

        if (step + 1) % eval_every == 0 or (step + 1) == total_steps:
            val_res = evaluate_model_per_tier(model, val_real, val_tiers, device=device, batch_size=batch_size)
            cur_auc = float(val_res["overall_auroc"])
            is_best = cur_auc >= best_auroc or best_state is None
            if is_best:
                best_auroc = cur_auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.save_checkpoint(best_ckpt_path, extra={"step": step + 1, "val_auroc": best_auroc})  # type: ignore[attr-defined]
            tier_str = " | ".join(
                f"{tk}={tv['auroc']:.3f}" for tk, tv in val_res["tiers"].items() if tv.get("auroc") is not None
            )
            print(
                f"[{name} eval {step+1:4d}/{total_steps}] val_AUROC={cur_auc:.4f} "
                f"(best={best_auroc:.4f}{' *' if is_best else ''}) | {tier_str}",
                flush=True,
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "steps": total_steps,
        "best_val_auroc": round(best_auroc, 5),
        "final_loss": round(last_loss, 5),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "checkpoint": str(best_ckpt_path),
    }


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------


def train_and_evaluate_human_critics(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.set_float32_matmul_precision("high")

    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    preset = "smoke" if args.smoke else args.preset
    rng = np.random.default_rng(args.seed)

    # 1. Discover fonts & optional StrokeBank for A2 / A3
    data_root = Path(args.data_root)
    font_dir = Path(args.font_dir) if args.font_dir else (data_root / "handwriting_fonts")
    font_paths = discover_handwriting_fonts(str(font_dir) if font_dir.exists() else None)

    stroke_bank = None
    sb_path = Path(args.stroke_bank) if args.stroke_bank else Path("/content/openwriting/processed/stroke_bank_real.npz")
    if sb_path.is_file() and not args.smoke:
        try:
            from openwriting.models.shared.stroke_bank import StrokeBank

            sb = StrokeBank()
            sb.load_cache(sb_path)
            stroke_bank = sb
        except Exception:
            stroke_bank = None

    # 2. Load Strictly Disjoint Real Human & Frontier AI Pools
    if args.smoke:
        n_human_each = 40
        real_critic_train = [_synthesize_smoke_human_strip(rng) for _ in range(n_human_each)]
        real_det_train = [_synthesize_smoke_human_strip(rng) for _ in range(n_human_each)]
        real_val_critic = [_synthesize_smoke_human_strip(rng) for _ in range(16)]
        real_val_det = [_synthesize_smoke_human_strip(rng) for _ in range(16)]
        real_test_shared = [_synthesize_smoke_human_strip(rng) for _ in range(20)]
        # Synthetic A1 proxy in --smoke (distinct smooth regularized lines)
        a1_train = [make_causal_neat_counterfactual(_synthesize_smoke_human_strip(rng), rng) for _ in range(24)]
        a1_eval_det = [make_causal_neat_counterfactual(_synthesize_smoke_human_strip(rng), rng) for _ in range(16)]
        a1_eval_test = [make_causal_neat_counterfactual(_synthesize_smoke_human_strip(rng), rng) for _ in range(16)]
        a2_extra: list[np.ndarray] = []
        data_provenance = "synthetic_smoke"
    else:
        hwdb2_dir = Path(args.casia_hwdb2_dir) if args.casia_hwdb2_dir else (data_root / "casia_hwdb2_line")
        human_extra_dir = Path(args.human_extra_dir) if args.human_extra_dir else (data_root / "human_extra")
        diffink_dir = Path(args.diffink_h5_dir) if args.diffink_h5_dir else (data_root / "diffink_drive")
        ai_root = Path(args.ai_dir) if args.ai_dir else (data_root / "ai_handwriting")
        ai_synth_dir = Path(args.ai_synthetic_extra_dir) if args.ai_synthetic_extra_dir else (data_root / "ai_synthetic_extra")

        all_hwdb2 = _load_npz_or_image_strips(hwdb2_dir, max_strips=args.max_real_strips, seed=args.seed)
        extra_human = _load_npz_or_image_strips(human_extra_dir, max_strips=min(8000, args.max_real_strips), seed=args.seed + 1)
        r0_critic, r0_det = _load_r0_rendered_casia_online_human_strips(
            diffink_dir, max_strips=min(3000, args.max_real_strips // 2), seed=args.seed + 2
        )

        # Partition real offline human lines strictly disjointly:
        # 42% Critic Train | 8% Critic Val | 34% EvalDetector Train | 6% EvalDetector Val | 10% Shared Held-Out Test
        offline_real = all_hwdb2 + extra_human
        if len(offline_real) < 40:
            raise RuntimeError(
                f"Found only {len(offline_real)} real human strips under {hwdb2_dir} + {human_extra_dir}. "
                "Provide CASIA-HWDB2-line data or run with --smoke."
            )
        perm = rng.permutation(len(offline_real))
        offline_real = [offline_real[int(i)] for i in perm]
        n_off = len(offline_real)
        i1 = int(0.42 * n_off)
        i2 = int(0.50 * n_off)
        i3 = int(0.84 * n_off)
        i4 = int(0.90 * n_off)

        real_critic_train = offline_real[:i1] + r0_critic
        real_val_critic = offline_real[i1:i2]
        real_det_train = offline_real[i2:i3] + r0_det
        real_val_det = offline_real[i3:i4]
        real_test_shared = offline_real[i4:]

        # Strict A1 disjointness:
        # - train_ai/ + hard_ai_train/ -> ONLY HumanVsAICritic!
        # - eval_ai/                   -> split 50/50 between EvalHumanDetector train & unseen Test!
        train_ai_npz = ai_root / "train_ai_strips.npz"
        eval_ai_npz = ai_root / "eval_ai_strips.npz"
        a1_train = _load_npz_or_image_strips(
            train_ai_npz if train_ai_npz.is_file() else (ai_root / "train_ai"),
            max_strips=3000,
            seed=args.seed + 10,
        )
        hard_ai_train_dir = ai_root / "hard_ai_train"
        if hard_ai_train_dir.is_dir():
            a1_train.extend(
                _load_npz_or_image_strips(
                    hard_ai_train_dir,
                    max_strips=3000,
                    seed=args.seed + 13,
                )
            )
        a1_eval_all = _load_npz_or_image_strips(
            eval_ai_npz if eval_ai_npz.is_file() else (ai_root / "eval_ai"),
            max_strips=3000,
            seed=args.seed + 11,
        )
        if len(a1_eval_all) >= 4:
            e_mid = len(a1_eval_all) // 2
            a1_eval_det = a1_eval_all[:e_mid]
            a1_eval_test = a1_eval_all[e_mid:]
        else:
            a1_eval_det = list(a1_eval_all)
            a1_eval_test = list(a1_eval_all)

        a2_extra = _load_npz_or_image_strips(ai_synth_dir, max_strips=2000, seed=args.seed + 12)
        data_provenance = (
            f"real_casia_hwdb2({len(all_hwdb2)})+human_extra({len(extra_human)})+"
            f"casia_r0({len(r0_critic)+len(r0_det)})|A1_train({len(a1_train)})|A1_eval({len(a1_eval_all)})"
        )

    # Build frozen per-tier validation & final test negative suites (identical test set for both models!)
    def _build_eval_tiers(
        src_real: Sequence[np.ndarray],
        a1_list: Sequence[np.ndarray],
        n_per_tier: int,
        tier_seed: int,
    ) -> dict[str, list[np.ndarray]]:
        trng = np.random.default_rng(tier_seed)
        tiers: dict[str, list[np.ndarray]] = {}
        tiers["A1_FrontierAI_NanoBanana3"] = list(a1_list[:n_per_tier])
        tiers["A2_TTF_Jitter"] = [render_ttf_jitter_strip(font_paths, trng) for _ in range(n_per_tier)]
        tiers["A3_SterileMotor"] = [render_sterile_strokebank_strip(stroke_bank, trng) for _ in range(n_per_tier)]
        n_a4 = min(n_per_tier, len(src_real))
        tiers["A4_CausalNeat"] = [make_causal_neat_counterfactual(src_real[i], trng) for i in range(n_a4)]
        return tiers

    n_eval_tier = 16 if args.smoke else min(128, len(real_test_shared))
    val_tiers_critic = _build_eval_tiers(real_val_critic, a1_train[:n_eval_tier], min(n_eval_tier, len(real_val_critic)), args.seed + 100)
    val_tiers_det = _build_eval_tiers(real_val_det, a1_eval_det[:n_eval_tier], min(n_eval_tier, len(real_val_det)), args.seed + 200)
    test_tiers = _build_eval_tiers(real_test_shared, a1_eval_test, n_eval_tier, args.seed + 300)

    bs = 12 if args.smoke else args.batch_size
    c_steps = args.smoke_steps if args.smoke else args.critic_steps
    d_steps = args.smoke_steps if args.smoke else args.detector_steps
    n_workers = 0 if args.smoke else args.num_workers

    # 3. Train Model 1: HumanVsAICritic (with R1 gradient penalty)
    critic = HumanVsAICritic(preset=preset).to(device)  # type: ignore[arg-type]
    critic_ds = HumanVsAIDataset(
        real_critic_train,
        a1_train,
        a2_extra[: len(a2_extra) // 2],
        font_paths,
        stroke_bank,
        virtual_len=max(bs * c_steps, 512),
        seed=args.seed + 1000,
    )
    critic_ckpt = output_dir / "human_critic_best.pt"
    critic_train_meta = _train_single_critic(
        critic,
        "HumanVsAICritic",
        critic_ds,
        real_val_critic,
        val_tiers_critic,
        total_steps=c_steps,
        batch_size=bs,
        lr=args.lr,
        use_r1=True,
        r1_gamma=args.r1_gamma,
        r1_every=4,
        eval_every=(max(1, c_steps // 2) if args.smoke else args.eval_every),
        log_every=(max(1, c_steps // 4) if args.smoke else args.log_every),
        use_bf16=use_bf16,
        device=device,
        num_workers=n_workers,
        best_ckpt_path=critic_ckpt,
    )

    # 4. Train Model 2: Strictly Disjoint EvalHumanDetector (ConvNeXt-7x7 + 2D FFT + BiGRU)
    detector = EvalHumanDetector(preset=preset).to(device)  # type: ignore[arg-type]
    det_ds = HumanVsAIDataset(
        real_det_train,
        a1_eval_det,
        a2_extra[len(a2_extra) // 2 :],
        font_paths,
        stroke_bank,
        virtual_len=max(bs * d_steps, 512),
        seed=args.seed + 2000,
    )
    det_ckpt = output_dir / "eval_human_detector_best.pt"
    det_train_meta = _train_single_critic(
        detector,
        "EvalHumanDetector",
        det_ds,
        real_val_det,
        val_tiers_det,
        total_steps=d_steps,
        batch_size=bs,
        lr=args.lr,
        use_r1=False,
        r1_gamma=0.0,
        r1_every=1,
        eval_every=(max(1, d_steps // 2) if args.smoke else args.eval_every),
        log_every=(max(1, d_steps // 4) if args.smoke else args.log_every),
        use_bf16=use_bf16,
        device=device,
        num_workers=n_workers,
        best_ckpt_path=det_ckpt,
    )

    # 5. Final Held-Out Per-Tier Evaluation Scorecard (Unseen Real Human vs Held-Out A1..A4)
    critic_test = evaluate_model_per_tier(critic, real_test_shared, test_tiers, device=device, batch_size=bs)
    detector_test = evaluate_model_per_tier(detector, real_test_shared, test_tiers, device=device, batch_size=bs)

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2)) if device.type == "cuda" else 0.0
    )

    scorecard = {
        "preset": preset,
        "device": str(device),
        "use_bf16": use_bf16,
        "peak_vram_mb": round(peak_vram_mb, 2),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "data_provenance": data_provenance,
        "num_fonts_discovered": len(font_paths),
        "disjoint_split_counts": {
            "critic_real_train": len(real_critic_train),
            "critic_real_val": len(real_val_critic),
            "detector_real_train": len(real_det_train),
            "detector_real_val": len(real_val_det),
            "shared_real_test": len(real_test_shared),
            "a1_critic_train": len(a1_train),
            "a1_detector_train": len(a1_eval_det),
            "a1_heldout_test": len(a1_eval_test),
        },
        "human_critic": {
            "params": critic.count_parameters(),
            "train": critic_train_meta,
            "heldout_test": critic_test,
        },
        "eval_human_detector": {
            "params": detector.count_parameters(),
            "train": det_train_meta,
            "heldout_test": detector_test,
        },
    }

    (output_dir / "human_critic_scorecard.json").write_text(
        json.dumps(scorecard, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    md: list[str] = [
        "# OpenWriting Dual-Domain Human-vs-AI Authenticity Critic Scorecard",
        "",
        f"- **Preset**: `{preset}` | Device: `{device}` (BF16=`{use_bf16}`) | Peak VRAM: `{scorecard['peak_vram_mb']} MB` | Elapsed: `{scorecard['elapsed_seconds']}s`",
        f"- **Data Provenance**: `{data_provenance}` | Fonts: `{len(font_paths)}`",
        f"- **`HumanVsAICritic`**: `{critic.count_parameters():,}` params | `overall_AUROC={critic_test['overall_auroc']:.4f}` | `ckpt={critic_ckpt}`",
        f"- **`EvalHumanDetector`**: `{detector.count_parameters():,}` params | `overall_AUROC={detector_test['overall_auroc']:.4f}` | `ckpt={det_ckpt}`",
        "",
        "## Held-Out Per-Tier AUROC & Authenticity Margin (Real Human vs 4 AI/Neat Tiers)",
        "",
        "| Tier | Critic AUROC | Critic Margin | EvalDetector AUROC | EvalDetector Margin | Samples |",
        "|------|--------------|---------------|--------------------|---------------------|---------|",
    ]
    for tier_name in ("A1_FrontierAI_NanoBanana3", "A2_TTF_Jitter", "A3_SterileMotor", "A4_CausalNeat"):
        ct = critic_test["tiers"].get(tier_name, {})
        dt = detector_test["tiers"].get(tier_name, {})
        c_auc = "N/A" if ct.get("auroc") is None else f"`{ct['auroc']:.4f}`"
        c_m = "N/A" if ct.get("margin") is None else f"`{ct['margin']:+.3f}`"
        d_auc = "N/A" if dt.get("auroc") is None else f"`{dt['auroc']:.4f}`"
        d_m = "N/A" if dt.get("margin") is None else f"`{dt['margin']:+.3f}`"
        md.append(f"| **{tier_name}** | {c_auc} | {c_m} | {d_auc} | {d_m} | `{ct.get('num_samples', 0)}` |")

    (output_dir / "human_critic_scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Human-vs-AI critic scorecard written to: {output_dir / 'human_critic_scorecard.md'}", flush=True)
    print(
        f"SUMMARY: HumanVsAICritic(AUROC={critic_test['overall_auroc']:.4f}) | "
        f"EvalHumanDetector(AUROC={detector_test['overall_auroc']:.4f}) | "
        f"VRAM={scorecard['peak_vram_mb']:.0f}MB | {scorecard['elapsed_seconds']}s",
        flush=True,
    )
    return scorecard


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train HumanVsAICritic & disjoint EvalHumanDetector on (96, 512) strips.")
    p.add_argument("--data-root", type=str, default="/content/openwriting/raw")
    p.add_argument("--casia-hwdb2-dir", type=str, default=None)
    p.add_argument("--diffink-h5-dir", type=str, default=None)
    p.add_argument("--human-extra-dir", type=str, default=None)
    p.add_argument("--ai-dir", type=str, default=None, help="Root containing train_ai/ & eval_ai/ or *_strips.npz.")
    p.add_argument("--ai-synthetic-extra-dir", type=str, default=None)
    p.add_argument("--font-dir", type=str, default=None)
    p.add_argument("--stroke-bank", type=str, default=None)
    p.add_argument("--output-dir", type=str, default="/tmp/openwriting_human_critic")
    p.add_argument("--preset", choices=("smoke", "full"), default="full")
    p.add_argument("--critic-steps", type=int, default=1800)
    p.add_argument("--detector-steps", type=int, default=1200)
    p.add_argument("--smoke-steps", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-real-strips", type=int, default=8000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--r1-gamma", type=float, default=0.05)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")
    p.add_argument("--smoke", action="store_true", help="Fast local end-to-end smoke training (<15s).")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    train_and_evaluate_human_critics(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
