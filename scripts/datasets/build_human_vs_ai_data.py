#!/usr/bin/env python3
"""Build leak-free Human-vs-AI authenticity dataset assets for Phase 2 training & eval.

Prepares four complementary data pillars for ``HumanVsAICritic`` (training) and
strictly disjoint ``EvalHumanDetector`` (frozen evaluation):

1. Open Chinese Handwriting Fonts (A2 TTF-jitter negatives):
   Downloads 6-8 OFL-licensed Chinese handwriting/brush/casual TTF fonts into
   ``<raw-dir>/handwriting_fonts/`` with fallback discovery of installed system CJK
   fonts, verifying every font renders distinct Chinese glyphs (no tofu!).
2. Optional HuggingFace Extra Human & Synthetic Subsets (``--fetch-hf-extra``):
   Streams bounded (<4 GB) high-signal subsets of:
   - ``JIA244601/Handwritten-Historical-Archive-Image-Dataset-of-Modern-China_1840_1949``
   - ``ZihCiLin/traditional-chinese-ocr-synthetic``
   while verifying existing ``CASIA-HWDB2-line`` and ``train_val_909_100`` paths.
3. Real Frontier AI Page -> ``(96, 512)`` Ink-Absorption Line-Strip Slicer (A1):
   Normalizes illumination, suppresses notebook ruling/grid lines during line
   detection, slices full-page AI handwriting images from ``train_ai/`` and
   strictly held-out ``eval_ai/`` into ``(96, 512)`` float32 ``[0, 1]`` strips
   (``0 = paper, 1 = ink``) with multi-crop sliding windows.
4. Leak-Free Provenance Manifest:
   Writes ``train_ai_strips.npz``, ``eval_ai_strips.npz``, and
   ``human_vs_ai_manifest.json`` with strict zero-overlap verification on both
   ``source_page`` and ``source_model`` between ``train_ai`` and ``eval_ai``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

LINE_STRIP_H: int = 96
LINE_STRIP_W: int = 512

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Openly licensed (OFL-1.1) Chinese handwriting / brush / casual TTF fonts.
OPEN_CHINESE_FONTS: Tuple[Tuple[str, str], ...] = (
    (
        "MaShanZheng-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/mashanzheng/MaShanZheng-Regular.ttf",
    ),
    (
        "ZhiMangXing-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/zhimangxing/ZhiMangXing-Regular.ttf",
    ),
    (
        "LiuJianMaoCao-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/liujianmaocao/LiuJianMaoCao-Regular.ttf",
    ),
    (
        "LongCang-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/longcang/LongCang-Regular.ttf",
    ),
    (
        "ZCOOLKuaiLe-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/zcoolkuaile/ZCOOLKuaiLe-Regular.ttf",
    ),
    (
        "ZCOOLXiaoWei-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/zcoolxiaowei/ZCOOLXiaoWei-Regular.ttf",
    ),
    (
        "ZCOOLQingKeHuangYou-Regular.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/zcoolqingkehuangyou/ZCOOLQingKeHuangYou-Regular.ttf",
    ),
    (
        "LXGWWenKai-Regular.ttf",
        "https://raw.githubusercontent.com/lxgw/LxgwWenKai/main/fonts/TTF/LXGWWenKai-Regular.ttf",
    ),
)

SYSTEM_CJK_FONT_HINTS: Tuple[str, ...] = (
    "wqy-zenhei",
    "wqy-microhei",
    "notosanscjk",
    "notoserifcjk",
    "ukai",
    "uming",
    "simsun",
    "simkai",
    "kaiti",
    "droidsansfallback",
    "sourcehansans",
    "lxgwwenkai",
)


# ---------------------------------------------------------------------------
# 1. CJK Font Verification & Download / Discovery
# ---------------------------------------------------------------------------


def verify_cjk_font(font_path: Path | str, probe_chars: str = "永实验测") -> bool:
    """Verify a TTF/OTF/TTC font renders non-empty, distinct Chinese glyphs (no tofu)."""
    path = Path(font_path)
    if not path.is_file() or path.stat().st_size < 10_000:
        return False
    try:
        font = ImageFont.truetype(str(path), size=36)
    except Exception:
        return False

    bitmaps: List[np.ndarray] = []
    for ch in probe_chars:
        img = Image.new("L", (48, 48), color=255)
        draw = ImageDraw.Draw(img)
        try:
            draw.text((6, 4), ch, fill=0, font=font)
        except Exception:
            return False
        arr = np.asarray(img, dtype=np.float32)
        ink = (255.0 - arr) / 255.0
        if float(ink.mean()) < 0.015:
            return False
        bitmaps.append(ink)

    # Reject fonts that draw identical .notdef tofu boxes for every CJK character.
    distinct_pairs = 0
    for i in range(len(bitmaps)):
        for j in range(i + 1, len(bitmaps)):
            diff = float(np.mean(np.abs(bitmaps[i] - bitmaps[j])))
            if diff > 0.025:
                distinct_pairs += 1
    return distinct_pairs >= 2


def discover_system_cjk_fonts(max_fonts: int = 8) -> List[Path]:
    """Discover installed system CJK fonts that pass tofu-free verification."""
    search_roots = [
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".local/share/fonts",
    ]
    candidates: List[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            if p.suffix.lower() not in {".ttf", ".otf", ".ttc"}:
                continue
            low = p.name.lower()
            if any(h in low for h in SYSTEM_CJK_FONT_HINTS):
                candidates.append(p)

    verified: List[Path] = []
    seen_names: set[str] = set()
    for p in candidates:
        if p.name in seen_names:
            continue
        if verify_cjk_font(p):
            verified.append(p)
            seen_names.add(p.name)
            if len(verified) >= max_fonts:
                break
    return verified


def download_open_chinese_fonts(
    fonts_dir: Path,
    *,
    download_remote: bool = True,
    timeout_sec: int = 25,
) -> Dict[str, Any]:
    """Download open Chinese handwriting TTF fonts + discover verified system fallbacks."""
    fonts_dir.mkdir(parents=True, exist_ok=True)
    verified_fonts: List[str] = []
    failed_downloads: List[Dict[str, str]] = []

    if download_remote:
        for fname, url in OPEN_CHINESE_FONTS:
            dest = fonts_dir / fname
            if not dest.exists() or dest.stat().st_size < 10_000:
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": "OpenWriting-DatasetBuilder/1.0"}
                    )
                    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                        data = resp.read()
                    tmp.write_bytes(data)
                    os.replace(tmp, dest)
                except Exception as exc:
                    if tmp.exists():
                        tmp.unlink(missing_ok=True)
                    failed_downloads.append({"font": fname, "error": str(exc)})
                    continue
            if verify_cjk_font(dest):
                verified_fonts.append(str(dest))
            else:
                failed_downloads.append({"font": fname, "error": "failed_tofu_verification"})
                dest.unlink(missing_ok=True)

    # Also verify any pre-existing fonts in fonts_dir
    for p in sorted(fonts_dir.glob("*")):
        if p.suffix.lower() in {".ttf", ".otf", ".ttc"} and str(p) not in verified_fonts:
            if verify_cjk_font(p):
                verified_fonts.append(str(p))

    system_fallbacks = [str(p) for p in discover_system_cjk_fonts()]
    return {
        "fonts_dir": str(fonts_dir),
        "downloaded_verified_count": len(verified_fonts),
        "downloaded_verified": verified_fonts,
        "system_fallback_count": len(system_fallbacks),
        "system_fallbacks": system_fallbacks,
        "total_usable_fonts": len(verified_fonts) + len(system_fallbacks),
        "failed_downloads": failed_downloads,
    }


# ---------------------------------------------------------------------------
# 2. Real Frontier AI Page -> Clean (96, 512) Line-Strip Slicer
# ---------------------------------------------------------------------------


def normalize_page_to_ink(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert RGB/grayscale page photo/render into illumination-normalized ink ``[0, 1]``.

    ``0.0`` = clean paper background, ``1.0`` = dark ink.
    """
    if isinstance(image, Image.Image):
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        else:
            gray = arr
        if gray.max() <= 1.5:
            gray = gray * 255.0

    # Estimate smooth paper illumination background via large-sigma Gaussian on bright envelope.
    h, w = gray.shape
    sigma = max(12.0, min(h, w) / 28.0)
    bg_local = ndimage.gaussian_filter(gray, sigma=sigma)
    bg_high = ndimage.maximum_filter(gray, size=max(9, int(round(min(h, w) / 40.0)) | 1))
    bg = np.maximum(bg_local, 0.5 * bg_local + 0.5 * bg_high)
    bg = np.maximum(bg, 40.0)

    ink = np.clip((bg - gray) / bg, 0.0, 1.0)
    # Suppress subtle paper grain / JPEG floor while keeping faint pencil strokes.
    noise_floor = float(np.percentile(ink, 65)) + 0.03
    ink = np.clip((ink - noise_floor) / max(1.0 - noise_floor, 1e-3), 0.0, 1.0)
    # Normalize strong ink contrast softly without clipping.
    p99 = float(np.percentile(ink, 99.5))
    if p99 > 0.15:
        ink = np.clip(ink / max(p99, 0.35), 0.0, 1.0)
    return ink.astype(np.float32)


def _suppress_ruling_for_projection(ink: np.ndarray) -> np.ndarray:
    """Suppress full-width horizontal/vertical notebook ruling lines for clean line slicing."""
    h, w = ink.shape
    clean = ink.copy()

    # Horizontal ruling lines: rows with wide uniform ink coverage (>55% of width) and low std.
    row_cov = (ink > 0.08).mean(axis=1)
    row_med = np.median(ink, axis=1)
    h_rule_rows = (row_cov > 0.55) & (row_med > 0.05)
    if np.any(h_rule_rows):
        clean[h_rule_rows, :] = np.maximum(clean[h_rule_rows, :] - row_med[h_rule_rows, None] * 1.2, 0.0)

    # Vertical grid lines: columns with wide uniform ink coverage (>55% of height).
    col_cov = (ink > 0.08).mean(axis=0)
    col_med = np.median(ink, axis=0)
    v_rule_cols = (col_cov > 0.55) & (col_med > 0.05)
    if np.any(v_rule_cols):
        clean[:, v_rule_cols] = np.maximum(clean[:, v_rule_cols] - col_med[None, v_rule_cols] * 1.2, 0.0)

    return clean


def _find_text_line_bands(proj_ink: np.ndarray, min_line_h: int = 12) -> List[Tuple[int, int]]:
    """Segment horizontal text-line bands ``[(y0, y1), ...]`` from projection ink."""
    h, _ = proj_ink.shape
    row_energy = ndimage.gaussian_filter1d(proj_ink.mean(axis=1), sigma=max(1.5, h / 250.0))
    peak = float(row_energy.max())
    if peak < 0.005:
        return []
    thr = max(0.004, peak * 0.14)
    active = row_energy > thr

    raw_bands: List[Tuple[int, int]] = []
    in_band = False
    y0 = 0
    for y, flag in enumerate(active):
        if flag and not in_band:
            y0 = y
            in_band = True
        elif not flag and in_band:
            if (y - y0) >= min_line_h:
                raw_bands.append((y0, y))
            in_band = False
    if in_band and (h - y0) >= min_line_h:
        raw_bands.append((y0, h))

    if not raw_bands:
        return []

    # Split overly tall merged bands at their lowest interior energy valley.
    med_h = float(np.median([b1 - b0 for b0, b1 in raw_bands]))
    split_bands: List[Tuple[int, int]] = []
    for b0, b1 in raw_bands:
        bh = b1 - b0
        if bh > max(2.2 * med_h, 60.0):
            n_parts = max(2, int(round(bh / max(med_h, 20.0))))
            step = bh / float(n_parts)
            cuts = [b0]
            for k in range(1, n_parts):
                est = int(round(b0 + k * step))
                lo = max(b0 + min_line_h, est - int(step * 0.25))
                hi = min(b1 - min_line_h, est + int(step * 0.25))
                if hi > lo:
                    cut = lo + int(np.argmin(row_energy[lo:hi]))
                    cuts.append(cut)
            cuts.append(b1)
            for c0, c1 in zip(cuts[:-1], cuts[1:]):
                if (c1 - c0) >= min_line_h:
                    split_bands.append((c0, c1))
        else:
            split_bands.append((b0, b1))

    return split_bands


def slice_page_to_line_strips(
    image: Image.Image | np.ndarray,
    *,
    target_h: int = LINE_STRIP_H,
    target_w: int = LINE_STRIP_W,
    max_windows_per_line: int = 4,
    min_ink_mean: float = 0.008,
) -> List[np.ndarray]:
    """Slice a full-page handwriting image into normalized ``(96, 512)`` float32 ink strips."""
    ink = normalize_page_to_ink(image)
    proj_ink = _suppress_ruling_for_projection(ink)
    bands = _find_text_line_bands(proj_ink)
    h, w = ink.shape

    # Fallback: if whole image is already a single line strip, use full height.
    if not bands and float(ink.mean()) >= min_ink_mean and h <= w:
        bands = [(0, h)]

    strips: List[np.ndarray] = []
    inner_h = int(round(target_h * 0.78))  # Leave clean vertical breathing room inside 96px.

    for y0, y1 in bands:
        pad_y = max(2, int(round((y1 - y0) * 0.12)))
        cy0 = max(0, y0 - pad_y)
        cy1 = min(h, y1 + pad_y)
        band = ink[cy0:cy1, :]
        band_proj = proj_ink[cy0:cy1, :]

        # Trim empty left/right margins.
        col_energy = band_proj.mean(axis=0)
        xs = np.where(col_energy > max(0.003, float(col_energy.max()) * 0.08))[0]
        if xs.size < 8:
            continue
        x0 = max(0, int(xs[0]) - 6)
        x1 = min(w, int(xs[-1]) + 7)
        crop = band[:, x0:x1]
        ch, cw = crop.shape
        if ch < 8 or cw < 16:
            continue

        # Aspect-preserving resize to inner_h, centered vertically in target_h.
        scale = float(inner_h) / float(ch)
        new_w = max(16, int(round(cw * scale)))
        pil_crop = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8), mode="L")
        resized = np.asarray(pil_crop.resize((new_w, inner_h), Image.BILINEAR), dtype=np.float32) / 255.0

        canvas = np.zeros((target_h, new_w), dtype=np.float32)
        y_off = (target_h - inner_h) // 2
        canvas[y_off : y_off + inner_h, :] = resized

        if new_w <= target_w:
            out = np.zeros((target_h, target_w), dtype=np.float32)
            out[:, :new_w] = canvas
            if float(out.mean()) >= min_ink_mean:
                strips.append(out)
        else:
            # Multi-crop overlapping sliding windows across the wide line.
            if max_windows_per_line <= 1:
                starts = [0]
            else:
                stride = max(1, int(round((new_w - target_w) / float(max_windows_per_line - 1))))
                stride = max(stride, target_w // 2)
                starts = list(range(0, new_w - target_w + 1, stride))[:max_windows_per_line]
                if (new_w - target_w) not in starts and len(starts) < max_windows_per_line:
                    starts.append(new_w - target_w)
            for sx in starts:
                win = canvas[:, sx : sx + target_w]
                if float(win.mean()) >= min_ink_mean:
                    strips.append(win.copy())

    return strips


def _infer_source_model(img_path: Path, split_root: Path) -> str:
    """Infer AI generator model name from subdirectory or filename prefix."""
    rel = img_path.relative_to(split_root)
    if len(rel.parts) >= 2:
        return rel.parts[0]
    stem = img_path.stem.lower()
    for sep in ("_", "-"):
        if sep in stem:
            return stem.split(sep)[0]
    return "unknown_ai"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ai_strips_split(
    split_dir: Path,
    *,
    split_name: str,
    max_windows_per_line: int = 4,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Slice all AI handwriting pages under ``split_dir`` into ``(N, 96, 512)`` strips + records."""
    all_strips: List[np.ndarray] = []
    records: List[Dict[str, Any]] = []
    if not split_dir.exists():
        return np.zeros((0, LINE_STRIP_H, LINE_STRIP_W), dtype=np.float32), records

    img_paths = sorted(
        p for p in split_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    for img_path in img_paths:
        model_name = _infer_source_model(img_path, split_dir)
        page_sha = _file_sha256(img_path)
        try:
            with Image.open(img_path) as im:
                strips = slice_page_to_line_strips(
                    im, max_windows_per_line=max_windows_per_line
                )
        except Exception:
            continue
        for idx, st in enumerate(strips):
            all_strips.append(st)
            records.append(
                {
                    "strip_index": len(all_strips) - 1,
                    "split": split_name,
                    "source_model": model_name,
                    "source_page": str(img_path.relative_to(split_dir)),
                    "page_sha256": page_sha,
                    "window_idx": idx,
                    "ink_mean": round(float(st.mean()), 5),
                }
            )

    if all_strips:
        arr = np.stack(all_strips, axis=0).astype(np.float32)
    else:
        arr = np.zeros((0, LINE_STRIP_H, LINE_STRIP_W), dtype=np.float32)
    return arr, records


def audit_ai_split_disjointness(
    train_records: Sequence[Dict[str, Any]],
    eval_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Enforce strict zero-overlap between ``train_ai`` and ``eval_ai`` pages & models."""
    tr_pages = {r["page_sha256"] for r in train_records}
    ev_pages = {r["page_sha256"] for r in eval_records}
    tr_models = {r["source_model"] for r in train_records}
    ev_models = {r["source_model"] for r in eval_records}

    page_overlap = sorted(tr_pages & ev_pages)
    model_overlap = sorted(tr_models & ev_models)
    passed = (len(page_overlap) == 0) and (len(model_overlap) == 0)
    if not passed:
        raise ValueError(
            f"Leakage detected between train_ai and eval_ai! "
            f"page_overlap={len(page_overlap)}, model_overlap={model_overlap}"
        )
    return {
        "passed": passed,
        "train_ai_models": sorted(tr_models),
        "eval_ai_models": sorted(ev_models),
        "train_ai_pages": len(tr_pages),
        "eval_ai_pages": len(ev_pages),
        "page_overlap_count": 0,
        "model_overlap_count": 0,
    }


# ---------------------------------------------------------------------------
# 3. Optional Bounded HuggingFace Extra Datasets (<4 GB NVMe)
# ---------------------------------------------------------------------------


def fetch_hf_extra_datasets(
    raw_dir: Path,
    *,
    max_human_extra: int = 1500,
    max_ai_synthetic: int = 6000,
) -> Dict[str, Any]:
    """Stream bounded subsets of extra open human & synthetic datasets (non-fatal on mirror errors)."""
    report: Dict[str, Any] = {"human_extra": {}, "ai_synthetic_extra": {}}
    try:
        from datasets import load_dataset  # type: ignore
    except Exception as exc:
        report["error"] = f"datasets library unavailable: {exc}"
        return report

    # 3a. Real casual historical Chinese handwriting (with strike-throughs & natural rhythm)
    human_dir = raw_dir / "human_extra"
    human_dir.mkdir(parents=True, exist_ok=True)
    human_npz = human_dir / "human_extra_strips.npz"
    if human_npz.exists():
        with np.load(human_npz) as z:
            n_cached = int(z["strips"].shape[0])
        report["human_extra"] = {"status": "cached", "path": str(human_npz), "strips": n_cached}
    else:
        try:
            ds = load_dataset(
                "JIA244601/Handwritten-Historical-Archive-Image-Dataset-of-Modern-China_1840_1949",
                split="train",
                streaming=True,
            )
            strips: List[np.ndarray] = []
            for row in ds:
                img = row.get("image")
                if img is None:
                    continue
                if isinstance(img, Image.Image):
                    sliced = slice_page_to_line_strips(img, max_windows_per_line=2)
                    for st in sliced:
                        strips.append(st)
                        if len(strips) >= max_human_extra:
                            break
                if len(strips) >= max_human_extra:
                    break
            if strips:
                arr = np.stack(strips, axis=0).astype(np.float32)
                np.savez_compressed(human_npz, strips=arr)
                report["human_extra"] = {
                    "status": "downloaded",
                    "path": str(human_npz),
                    "strips": int(arr.shape[0]),
                }
            else:
                report["human_extra"] = {"status": "empty", "strips": 0}
        except Exception as exc:
            report["human_extra"] = {"status": "skipped_nonfatal", "error": str(exc)}

    # 3b. Synthetic multi-font OCR/handwriting negatives
    syn_dir = raw_dir / "ai_synthetic_extra"
    syn_dir.mkdir(parents=True, exist_ok=True)
    syn_npz = syn_dir / "ai_synthetic_extra_strips.npz"
    if syn_npz.exists():
        with np.load(syn_npz) as z:
            n_cached = int(z["strips"].shape[0])
        report["ai_synthetic_extra"] = {"status": "cached", "path": str(syn_npz), "strips": n_cached}
    else:
        try:
            ds = load_dataset(
                "ZihCiLin/traditional-chinese-ocr-synthetic",
                split="train",
                streaming=True,
            )
            strips_s: List[np.ndarray] = []
            for row in ds:
                img = row.get("image")
                if not isinstance(img, Image.Image):
                    continue
                sliced = slice_page_to_line_strips(img, max_windows_per_line=1)
                for st in sliced:
                    strips_s.append(st)
                    if len(strips_s) >= max_ai_synthetic:
                        break
                if len(strips_s) >= max_ai_synthetic:
                    break
            if strips_s:
                arr_s = np.stack(strips_s, axis=0).astype(np.float32)
                np.savez_compressed(syn_npz, strips=arr_s)
                report["ai_synthetic_extra"] = {
                    "status": "downloaded",
                    "path": str(syn_npz),
                    "strips": int(arr_s.shape[0]),
                }
            else:
                report["ai_synthetic_extra"] = {"status": "empty", "strips": 0}
        except Exception as exc:
            report["ai_synthetic_extra"] = {"status": "skipped_nonfatal", "error": str(exc)}

    return report


def verify_existing_corpora(raw_dir: Path) -> Dict[str, Any]:
    """Verify existing CASIA-HWDB2-line and train_val_909_100 real human datasets."""
    hwdb2_dir = raw_dir / "casia_hwdb2_line"
    hwdb2_pqs = sorted(hwdb2_dir.rglob("*.parquet")) if hwdb2_dir.exists() else []
    diffink_909 = raw_dir / "diffink_drive" / "datas" / "train_val_909_100"
    if not diffink_909.exists():
        diffink_909 = raw_dir / "diffink_drive" / "train_val_909_100"
    h5_files = sorted(diffink_909.glob("*.h5")) if diffink_909.exists() else []
    return {
        "casia_hwdb2_line": {
            "exists": len(hwdb2_pqs) > 0,
            "parquet_files": len(hwdb2_pqs),
            "path": str(hwdb2_dir),
        },
        "casia_olhwdb2_909_100": {
            "exists": len(h5_files) > 0,
            "h5_files": [p.name for p in h5_files],
            "path": str(diffink_909),
        },
    }


# ---------------------------------------------------------------------------
# 4. Smoke Fixture Builder & Main Pipeline
# ---------------------------------------------------------------------------


def _make_synthetic_ai_page(
    path: Path,
    *,
    paper_style: str = "blank",
    seed: int = 42,
) -> None:
    """Create a realistic synthetic AI handwriting page (blank/lined/grid) for ``--smoke``."""
    rng = np.random.default_rng(seed)
    w, h = 900, 1100
    # Slight illumination gradient across paper
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = 242.0 - 18.0 * (xx / w) - 12.0 * (yy / h)
    canvas = np.clip(bg, 195.0, 252.0)

    if paper_style in ("lined", "grid"):
        for ry in range(90, h - 60, 72):
            canvas[ry : ry + 2, 40 : w - 40] *= 0.84
    if paper_style == "grid":
        for rx in range(60, w - 40, 72):
            canvas[60 : h - 60, rx : rx + 2] *= 0.88

    img = Image.fromarray(canvas.astype(np.uint8), mode="L").convert("RGB")
    draw = ImageDraw.Draw(img)

    # Draw 6 neat multi-glyph handwriting-like lines
    for line_idx in range(6):
        y_base = 120 + line_idx * 144
        for ch_idx in range(12):
            x0 = 80 + ch_idx * 62
            # Draw 4 dark strokes per pseudo-glyph
            for _ in range(4):
                sx0 = x0 + int(rng.integers(4, 24))
                sy0 = y_base + int(rng.integers(-18, 12))
                sx1 = x0 + int(rng.integers(24, 48))
                sy1 = y_base + int(rng.integers(-12, 22))
                draw.line([(sx0, sy0), (sx1, sy1)], fill=(25, 28, 35), width=3)

    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def run_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ai_root = raw_dir / "ai_handwriting"
    train_ai_dir = ai_root / "train_ai"
    eval_ai_dir = ai_root / "eval_ai"

    if args.smoke:
        # Build tiny synthetic blank/lined/grid AI pages in train_ai/ and held-out eval_ai/
        _make_synthetic_ai_page(train_ai_dir / "nano2" / "page_blank.png", paper_style="blank", seed=1)
        _make_synthetic_ai_page(train_ai_dir / "zimage" / "page_lined.png", paper_style="lined", seed=2)
        _make_synthetic_ai_page(eval_ai_dir / "nano3" / "page_grid.png", paper_style="grid", seed=3)

    font_report = download_open_chinese_fonts(
        raw_dir / "handwriting_fonts",
        download_remote=(not args.smoke and not args.skip_font_download),
    )

    train_strips, train_records = build_ai_strips_split(
        train_ai_dir,
        split_name="train_ai",
        max_windows_per_line=args.max_windows_per_line,
    )
    eval_strips, eval_records = build_ai_strips_split(
        eval_ai_dir,
        split_name="eval_ai",
        max_windows_per_line=args.max_windows_per_line,
    )
    disjoint_audit = audit_ai_split_disjointness(train_records, eval_records)

    train_npz = out_dir / "train_ai_strips.npz"
    eval_npz = out_dir / "eval_ai_strips.npz"
    np.savez_compressed(
        train_npz,
        strips=train_strips,
        source_models=np.array([r["source_model"] for r in train_records]),
        source_pages=np.array([r["source_page"] for r in train_records]),
    )
    np.savez_compressed(
        eval_npz,
        strips=eval_strips,
        source_models=np.array([r["source_model"] for r in eval_records]),
        source_pages=np.array([r["source_page"] for r in eval_records]),
    )

    hf_extra_report: Dict[str, Any] = {"skipped": True}
    if args.fetch_hf_extra and not args.smoke:
        hf_extra_report = fetch_hf_extra_datasets(
            raw_dir,
            max_human_extra=args.max_human_extra,
            max_ai_synthetic=args.max_ai_synthetic,
        )

    existing_corpora = verify_existing_corpora(raw_dir)

    manifest = {
        "schema_version": "openwriting.human_vs_ai.v1",
        "strip_shape": [LINE_STRIP_H, LINE_STRIP_W],
        "smoke": bool(args.smoke),
        "fonts": font_report,
        "ai_strips": {
            "train_ai_npz": str(train_npz),
            "train_ai_count": int(train_strips.shape[0]),
            "eval_ai_npz": str(eval_npz),
            "eval_ai_count": int(eval_strips.shape[0]),
            "disjoint_audit": disjoint_audit,
        },
        "existing_corpora": existing_corpora,
        "hf_extra": hf_extra_report,
        "train_ai_records": train_records,
        "eval_ai_records": eval_records,
    }
    manifest_path = out_dir / "human_vs_ai_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build leak-free Human-vs-AI authenticity dataset assets for OpenWriting Phase 2."
    )
    p.add_argument("--raw-dir", type=str, default="/content/openwriting/raw")
    p.add_argument("--output-dir", type=str, default="/content/openwriting/processed/human_vs_ai")
    p.add_argument("--colab-full", action="store_true", help="Enable full Colab A100 mode (fonts + HF extra + AI slicing).")
    p.add_argument("--fetch-hf-extra", action="store_true", help="Stream bounded extra HF human/synthetic subsets (<4 GB).")
    p.add_argument("--skip-font-download", action="store_true", help="Skip remote TTF downloads (use local/system fonts only).")
    p.add_argument("--max-windows-per-line", type=int, default=4)
    p.add_argument("--max-human-extra", type=int, default=1500)
    p.add_argument("--max-ai-synthetic", type=int, default=6000)
    p.add_argument("--smoke", action="store_true", help="Fast local smoke verification using tiny synthetic pages.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.colab_full:
        args.fetch_hf_extra = True
    if args.smoke:
        tmp_root = Path(tempfile.mkdtemp(prefix="ow_human_vs_ai_smoke_"))
        if args.raw_dir == "/content/openwriting/raw":
            args.raw_dir = str(tmp_root / "raw")
        if args.output_dir == "/content/openwriting/processed/human_vs_ai":
            args.output_dir = str(tmp_root / "out")

    manifest = run_pipeline(args)
    summary = {
        "smoke": manifest["smoke"],
        "usable_fonts": manifest["fonts"]["total_usable_fonts"],
        "train_ai_strips": manifest["ai_strips"]["train_ai_count"],
        "eval_ai_strips": manifest["ai_strips"]["eval_ai_count"],
        "disjoint_passed": manifest["ai_strips"]["disjoint_audit"]["passed"],
        "train_ai_models": manifest["ai_strips"]["disjoint_audit"]["train_ai_models"],
        "eval_ai_models": manifest["ai_strips"]["disjoint_audit"]["eval_ai_models"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
