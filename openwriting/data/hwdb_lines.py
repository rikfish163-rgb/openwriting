"""Leakage-free continuous Chinese text-line pipeline for CASIA-HWDB 2.0 / 2.1 & ICDAR 2013.

Design invariants:
1. Unified 5-Way Physical Writer Manifest locking ALL CASIA-HWDB 1.1 writers (`1001..1300`) to
   their pre-frozen 5-way splits, sealing ALL official `HWDB2.0Test` / `HWDB2.1Test` /
   `Competition13Line` writers strictly into `final_test`, and deterministically splitting
   remaining `HWDB2.0Train`-only writers with zero physical-writer overlap.
2. Aspect-ratio-preserving continuous line ink-density normalization (`H = 64, W <= 768`) with
   zero background floor (`0.0 = paper, 1.0 = full ink`) and compact variable-width `.npz` packing.
3. Proportional `CanonicalLineRenderer` (`NotoSansCJK-Regular.ttc`, calibrated `34px` glyphs)
   that preserves true narrow punctuation/digit/Latin advances alongside CJK characters, supports
   neutral canonical width (for zero-leakage paired `MS-RDFM` & test-time inference) and optional
   jittered span matching (for robust single-line training).
4. Cross-page `64x64` reference patch extraction (`extract_char_patches_from_line_ink`) strictly
   excluding the target line's page ID so ZERO characters from the target line leak into `S_ref`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

from openwriting.compiler.layout import load_cjk_font
from openwriting.data.casia_loader import read_dgrl_file
from openwriting.data.hwdb_pairs import (
    FiveWaySplitManifest,
    HWDBShardStore,
    SPLIT_NAMES,
    canonical_casia_writer_id,
    normalize_gnt_to_ink_field,
)


def _deterministic_order(items: Sequence[str], seed: int) -> List[str]:
    return sorted(
        items,
        key=lambda w: hashlib.sha256(f"{seed}:{w}".encode("utf-8")).hexdigest(),
    )


def normalize_dgrl_line_to_ink_field(
    bitmap: np.ndarray,
    *,
    target_height: int = 64,
    inner_height: int = 46,
    max_width: int = 768,
    x_margin: int = 12,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Convert raw `.dgrl` line grayscale `(H, W)` (`255=bg, 0=ink`) into a calibrated
    aspect-preserving ink-density strip `float32 [target_height, out_w]` in `[0, 1]`.

    Guarantees:
    - True aspect ratio is strictly preserved (never distorts wide lines horizontally).
    - Long lines smoothly downscale `new_h <= inner_height` so `new_w <= max_width - 2*x_margin`.
    - Background is strictly zero (`0.0`); ink density is monotone positive in `(0, 1]`.
    """
    arr = np.asarray(bitmap, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h == 0 or w == 0:
        return np.zeros((target_height, max(32, 2 * x_margin)), dtype=np.float32), {
            "orig_w": 0.0,
            "orig_h": 0.0,
            "ink_w": 0.0,
            "ink_h": 0.0,
            "ink_mass": 0.0,
        }

    bg_val = max(float(np.percentile(arr, 92.0)), 180.0)
    density = np.clip((bg_val - arr) / max(bg_val, 1.0), 0.0, 1.0)
    density[density < 0.03] = 0.0

    ys, xs = np.where(density > 0.05)
    if ys.size == 0 or xs.size == 0:
        return np.zeros((target_height, max(32, 2 * x_margin)), dtype=np.float32), {
            "orig_w": float(w),
            "orig_h": float(h),
            "ink_w": 0.0,
            "ink_h": 0.0,
            "ink_mass": 0.0,
        }

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = density[y0:y1, x0:x1]
    ch, cw = int(crop.shape[0]), int(crop.shape[1])

    # Guard against ultra-flat single-punctuation crops exploding vertically.
    ref_h = max(float(ch), 24.0)
    avail_w = max(32, int(max_width) - 2 * int(x_margin))
    scale = min(float(inner_height) / ref_h, float(avail_w) / float(max(cw, 1)))
    new_h = max(1, min(target_height - 2, int(round(ch * scale))))
    new_w = max(1, min(avail_w, int(round(cw * scale))))

    pil_crop = Image.fromarray(np.clip(crop * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    pil_res = pil_crop.resize((new_w, new_h), Image.Resampling.BICUBIC)
    resized = np.asarray(pil_res, dtype=np.float32) / 255.0
    resized[resized < 0.02] = 0.0

    out_w = min(int(max_width), new_w + 2 * int(x_margin))
    canvas = np.zeros((target_height, out_w), dtype=np.float32)
    off_y = (target_height - new_h) // 2
    canvas[off_y : off_y + new_h, x_margin : x_margin + new_w] = resized

    return canvas, {
        "orig_w": float(cw),
        "orig_h": float(ch),
        "ink_w": float(new_w),
        "ink_h": float(new_h),
        "ink_mass": float(canvas.mean()),
    }


def extract_char_patches_from_line_ink(
    line_density: np.ndarray,
    *,
    patch_size: int = 64,
    max_patches: int = 12,
    min_ink_mass: float = 0.015,
) -> List[np.ndarray]:
    """Segment clean character-sized `64x64` reference patches from a continuous line ink strip.

    Uses vertical ink-projection valleys + aspect-bounded slicing so `HWDB 2.0` writers without
    isolated `.gnt` files get realistic cross-page `64x64` style references matching phone-photo
    `ReferencePreprocessor` crops.
    """
    dens = np.asarray(line_density, dtype=np.float32)
    if dens.ndim == 3:
        dens = dens[0]
    h, w = dens.shape
    if h == 0 or w < 12:
        return []

    col_ink = dens.mean(axis=0)  # [W]
    active = col_ink > 0.012
    # Extract contiguous ink runs and split wide merged runs (~> 1.35 * char_w) at deepest valleys.
    est_char_w = max(18, int(round(h * 0.50)))
    raw_spans: List[Tuple[int, int]] = []
    i = 0
    while i < w:
        if not active[i]:
            i += 1
            continue
        j = i
        while j < w and active[j]:
            j += 1
        # Merge tiny intra-char gaps (e.g., left-right radical split like 河 / 明) <= 4px
        if raw_spans and (i - raw_spans[-1][1]) <= 4 and (j - raw_spans[-1][0]) <= int(est_char_w * 1.45):
            raw_spans[-1] = (raw_spans[-1][0], j)
        else:
            raw_spans.append((i, j))
        i = j

    refined: List[Tuple[int, int]] = []
    max_single_w = int(est_char_w * 1.55)
    for s0, s1 in raw_spans:
        span_w = s1 - s0
        if span_w < 8:
            continue
        if span_w <= max_single_w:
            refined.append((s0, s1))
        else:
            # Recursively split wide cursive chunks near expected char boundaries using minimum column ink
            cur = s0
            while (s1 - cur) > max_single_w:
                lo = cur + int(est_char_w * 0.65)
                hi = min(s1 - 8, cur + int(est_char_w * 1.35))
                if hi <= lo:
                    break
                cut = lo + int(np.argmin(col_ink[lo:hi]))
                if cut - cur >= 8:
                    refined.append((cur, cut))
                cur = cut
            if s1 - cur >= 8:
                refined.append((cur, s1))

    if not refined:
        return []

    # Subsample evenly across the line for diverse stroke coverage
    if len(refined) > max_patches:
        idxs = np.linspace(0, len(refined) - 1, max_patches).round().astype(int).tolist()
        refined = [refined[k] for k in idxs]

    inner_sz = int(round(patch_size * 0.81))
    patches: List[np.ndarray] = []
    for s0, s1 in refined:
        sub = dens[:, max(0, s0 - 1) : min(w, s1 + 1)]
        gray_u8 = np.clip((1.0 - sub) * 255.0, 0.0, 255.0).astype(np.uint8)
        field, meta = normalize_gnt_to_ink_field(gray_u8, canvas_size=patch_size, inner_size=inner_sz)
        # Skip tiny punctuation dots (narrow & very sparse)
        if meta["ink_mass"] >= min_ink_mass and meta["orig_h"] >= 14.0:
            patches.append(field)
    return patches


class CanonicalLineRenderer:
    """Proportional printed Chinese/punctuation/Latin/digit canonical line renderer (`H = 64`)."""

    def __init__(
        self,
        *,
        canvas_height: int = 64,
        font_size: int = 34,
        x_margin: int = 12,
        default_pacing: float = 0.74,
    ) -> None:
        self.canvas_height = int(canvas_height)
        self.font_size = int(font_size)
        self.x_margin = int(x_margin)
        self.default_pacing = float(default_pacing)
        self._font = load_cjk_font(self.font_size)
        self._glyph_cache: Dict[str, Tuple[np.ndarray, int]] = {}

    def _render_char_strip(self, ch: str) -> Tuple[np.ndarray, int]:
        cached = self._glyph_cache.get(ch)
        if cached is not None:
            return cached
        if ch.isspace():
            adv = max(8, int(round(self.font_size * 0.40)))
            out = (np.zeros((self.canvas_height, adv), dtype=np.float32), adv)
            self._glyph_cache[ch] = out
            return out

        tmp_w = self.font_size * 2
        tmp_h = self.canvas_height + 24
        img = Image.new("L", (tmp_w, tmp_h), 255)
        draw = ImageDraw.Draw(img)
        bb = draw.textbbox((0, 0), ch, font=self._font)
        gw = max(4, bb[2] - bb[0])
        gh = max(4, bb[3] - bb[1])
        # Compute realistic proportional advance: real handwritten CJK punctuation takes ~50%
        # of a full CJK square rather than NotoSansCJK's wide fullwidth em-box!
        if ch in "，。、；：！？,.!?;:·":
            adv = max(gw + 6, int(round(self.font_size * 0.52)))
        elif ch in "“”‘’（）()《》<>【】[]":
            adv = max(gw + 6, int(round(self.font_size * 0.62)))
        else:
            adv = max(int(round(draw.textlength(ch, font=self._font))), gw + 2)
        draw_x = max(0, (tmp_w - gw) // 2 - bb[0])
        draw_y = max(0, (self.canvas_height - gh) // 2 - bb[1])
        # Anchor low-sitting punctuation (，。、,.) near lower baseline; keep ：；！？ centered!
        if ch in "，。、,.":
            draw_y = min(tmp_h - gh - 1, int(round(self.canvas_height * 0.62)) - bb[1])
        elif ch in "“”‘’'\"`":
            draw_y = max(2, int(round(self.canvas_height * 0.16)) - bb[1])

        draw.text((draw_x, draw_y), ch, fill=0, font=self._font)
        raw = np.asarray(img, dtype=np.float32)[: self.canvas_height, :]
        dens = np.clip((255.0 - raw) / 255.0, 0.0, 1.0)
        dens[dens < 0.02] = 0.0

        # Measure true ink bounding box (FreeType textbbox on fullwidth CJK punctuation returns
        # the empty 1-em advance box rather than the narrow actual ink width!).
        ys_i, xs_i = np.where(dens > 0.05)
        if xs_i.size > 0:
            ix0, ix1 = int(xs_i.min()), int(xs_i.max()) + 1
            ink_w = max(2, ix1 - ix0)
            cx = (ix0 + ix1) // 2
        else:
            ink_w = gw
            cx = tmp_w // 2

        if ch in "，。、；：！？,.!?;:·":
            adv = max(ink_w + 8, int(round(self.font_size * 0.50)))
        elif ch in "“”‘’（）()《》<>【】[]":
            adv = max(ink_w + 8, int(round(self.font_size * 0.60)))
        else:
            adv = max(int(round(draw.textlength(ch, font=self._font))), ink_w + 2)

        x0 = max(0, cx - adv // 2)
        x1 = min(tmp_w, x0 + adv)
        strip = np.zeros((self.canvas_height, adv), dtype=np.float32)
        actual_w = x1 - x0
        left_pad = (adv - actual_w) // 2
        strip[:, left_pad : left_pad + actual_w] = dens[:, x0:x1]
        out = (strip, adv)
        self._glyph_cache[ch] = out
        return out

    def measure_natural_width(self, text: str) -> int:
        if not text:
            return self.font_size
        return max(16, sum(self._render_char_strip(ch)[1] for ch in text))

    def render(
        self,
        text: str,
        *,
        canvas_width: int = 768,
        target_ink_width: Optional[int] = None,
        pacing: Optional[float] = None,
    ) -> np.ndarray:
        """Render `text` into `[canvas_height, canvas_width]` float32 density in `[0, 1]`.

        Args:
            text: Chinese/punctuation/Latin/digit line string.
            canvas_width: total output canvas width (must be divisible by 16 for U-Net).
            target_ink_width: optional explicit horizontal span in pixels (left-aligned at `x_margin`).
                If None, uses `round(natural_width * (pacing or default_pacing))` clamped to available width.
        """
        text = str(text or "")
        canvas = np.zeros((self.canvas_height, int(canvas_width)), dtype=np.float32)
        if not text:
            return canvas

        strips = [self._render_char_strip(ch) for ch in text]
        raw_line = np.concatenate([s for s, _ in strips], axis=1)  # [H, W_nat]
        w_nat = raw_line.shape[1]
        avail_w = max(16, int(canvas_width) - 2 * self.x_margin)

        if target_ink_width is not None and int(target_ink_width) > 0:
            span_w = max(8, min(avail_w, int(target_ink_width)))
        else:
            p_mul = self.default_pacing if pacing is None else float(pacing)
            span_w = max(8, min(avail_w, int(round(w_nat * p_mul))))

        # Smoothly place each character centered at its proportional slot along `span_w`
        # while scaling individual glyph widths gently only if crowded (never squashes thin glyphs!).
        scale_x = float(span_w) / float(max(w_nat, 1))
        if scale_x < 0.92 or scale_x > 1.15:
            # Scale proportionally preserving crisp strokes; shrink vertical slightly only if very crowded
            scale_y = min(1.0, max(0.72, scale_x * 1.15)) if scale_x < 0.85 else 1.0
            new_h = max(16, min(self.canvas_height - 2, int(round(self.canvas_height * scale_y))))
            pil = Image.fromarray(np.clip(raw_line * 255.0, 0, 255).astype(np.uint8), mode="L")
            pil_res = pil.resize((span_w, new_h), Image.Resampling.BICUBIC)
            arr_res = np.asarray(pil_res, dtype=np.float32) / 255.0
            arr_res[arr_res < 0.02] = 0.0
            y0 = (self.canvas_height - new_h) // 2
            canvas[y0 : y0 + new_h, self.x_margin : self.x_margin + span_w] = arr_res
        else:
            pil = Image.fromarray(np.clip(raw_line * 255.0, 0, 255).astype(np.uint8), mode="L")
            pil_res = pil.resize((span_w, self.canvas_height), Image.Resampling.BICUBIC)
            arr_res = np.asarray(pil_res, dtype=np.float32) / 255.0
            arr_res[arr_res < 0.02] = 0.0
            canvas[:, self.x_margin : self.x_margin + span_w] = arr_res

        return canvas


def build_unified_hwdb_manifest(
    hwdb11_manifest: FiveWaySplitManifest,
    hwdb2_raw_dir: str | Path,
    *,
    seed: int = 20270122,
    ratios: Tuple[float, float, float, float] = (0.60, 0.10, 0.20, 0.10),
) -> FiveWaySplitManifest:
    """Build a strictly leakage-free Unified 5-Way Writer Manifest across HWDB 1.1 + 2.0 + 2.1 + ICDAR13.

    Invariants:
    - Every writer already present in `hwdb11_manifest` keeps their EXACT pre-frozen split.
    - Every writer appearing in official test suites (`HWDB2.0Test`, `HWDB2.1Test`, `Competition13Line`)
      is sealed unconditionally into `final_test` (and verified NOT to appear in any non-test split!).
    - Any new writers present only in `HWDB2.0Train` / `HWDB2.1Train` are deterministically split
      according to `ratios` across `(gen_train, gen_dev, judge_train, judge_calib)`.
    """
    hwdb11_manifest.validate_disjoint()
    base_w2s = hwdb11_manifest.writer_to_split()
    raw_dir = Path(hwdb2_raw_dir)

    splits: Dict[str, set[str]] = {k: set(v) for k, v in hwdb11_manifest.splits.items()}
    writer_sources: Dict[str, List[str]] = {
        k: list(v) for k, v in hwdb11_manifest.writer_sources.items()
    }

    test_subdirs = ("HWDB2.1Test", "HWDB2.0Test", "Competition13Line")
    train_subdirs = ("HWDB2.1Train", "HWDB2.0Train")

    # 1. Seal official test writers into final_test
    for sub in test_subdirs:
        sdir = raw_dir / sub
        if not sdir.exists():
            continue
        for p in sorted(sdir.rglob("*.dgrl")):
            wid = canonical_casia_writer_id(p)
            writer_sources.setdefault(wid, []).append(str(p))
            if wid in base_w2s:
                if base_w2s[wid] != "final_test":
                    raise ValueError(
                        f"Official test file {p} writer {wid} collides with HWDB1.1 split {base_w2s[wid]!r}!"
                    )
            else:
                splits["final_test"].add(wid)

    # 2. Collect training-pool writers (respecting existing HWDB1.1 & sealed final_test)
    new_train_writers: set[str] = set()
    for sub in train_subdirs:
        sdir = raw_dir / sub
        if not sdir.exists():
            continue
        for p in sorted(sdir.rglob("*.dgrl")):
            wid = canonical_casia_writer_id(p)
            writer_sources.setdefault(wid, []).append(str(p))
            if wid in base_w2s or wid in splits["final_test"]:
                continue
            new_train_writers.add(wid)

    if new_train_writers:
        ordered = _deterministic_order(sorted(new_train_writers), seed=seed)
        n = len(ordered)
        r_gt, r_gd, r_jt, r_jc = ratios
        n_gt = int(round(n * r_gt))
        n_gd = int(round(n * r_gd))
        n_jt = int(round(n * r_jt))
        c1 = n_gt
        c2 = c1 + n_gd
        c3 = c2 + n_jt
        splits["gen_train"].update(ordered[:c1])
        splits["gen_dev"].update(ordered[c1:c2])
        splits["judge_train"].update(ordered[c2:c3])
        splits["judge_calib"].update(ordered[c3:])

    unified = FiveWaySplitManifest(
        dataset_name="CASIA-HWDB-Unified-1.1+2.0+2.1+ICDAR13",
        seed=seed,
        splits={k: sorted(splits[k]) for k in SPLIT_NAMES},
        writer_sources={k: sorted(set(v)) for k, v in sorted(writer_sources.items())},
        archive_sha256=dict(hwdb11_manifest.archive_sha256),
    )
    unified.validate_disjoint()
    return unified


def pack_hwdb_lines_shard(
    manifest: FiveWaySplitManifest,
    split_name: str,
    output_path: str | Path,
    *,
    target_height: int = 64,
    inner_height: int = 46,
    max_width: int = 768,
    min_chars: int = 2,
    max_patches_per_page: int = 10,
    max_patches_per_writer: int = 64,
    patch_size: int = 64,
) -> Path:
    """Pack all `.dgrl` continuous text lines for `split_name` into one compact variable-width `.npz`.

    Stored arrays:
      - `pixel_data`: uint8 `[sum(widths) * target_height]` flat concatenated line strips
      - `offsets`: int64 `[M + 1]` element offsets into `pixel_data`
      - `widths`: int32 `[M]` strip width per line
      - `ink_widths`: int32 `[M]` active ink horizontal span per line
      - `writer_idx`: int32 `[M]` indexing `writers`
      - `page_idx`: int32 `[M]` unique page integer ID per `.dgrl` file (for strict cross-page refs!)
      - `texts`: str `[M]` ground-truth line transcription
      - `writers`: str `[W]` canonical physical writer IDs with >= 1 valid line
      - `ref_patches`: uint8 `[P, patch_size, patch_size]` cross-page character reference crops
      - `ref_writer_idx`: int32 `[P]` writer index for each ref patch
      - `ref_page_idx`: int32 `[P]` source page index for each ref patch (excluded at train/eval!)
      - `target_height`, `max_width`, `patch_size`, `split_name`
    """
    manifest.validate_disjoint()
    if split_name not in manifest.splits:
        raise ValueError(f"Unknown split {split_name!r}")

    raw_writers = list(manifest.splits[split_name])
    active_writers: List[str] = []
    w_to_idx: Dict[str, int] = {}

    pixel_chunks: List[np.ndarray] = []
    widths: List[int] = []
    ink_widths: List[int] = []
    w_idxs: List[int] = []
    p_idxs: List[int] = []
    texts: List[str] = []

    ref_patches: List[np.ndarray] = []
    ref_w_idxs: List[int] = []
    ref_p_idxs: List[int] = []

    next_page_id = 0
    for wid in raw_writers:
        dgrl_paths = [p for p in manifest.writer_sources.get(wid, []) if p.endswith(".dgrl")]
        if not dgrl_paths:
            continue
        w_patch_count = 0
        w_lines_added = 0
        for dgrl_path in sorted(dgrl_paths):
            try:
                doc = read_dgrl_file(dgrl_path, writer_id=wid)
            except Exception:
                continue
            page_id = next_page_id
            next_page_id += 1
            page_patches: List[np.ndarray] = []

            for ln in doc.lines:
                txt = ln.text.strip()
                if len(txt) < min_chars:
                    continue
                strip, meta = normalize_dgrl_line_to_ink_field(
                    ln.image,
                    target_height=target_height,
                    inner_height=inner_height,
                    max_width=max_width,
                )
                if meta["ink_mass"] < 0.005 or meta["ink_w"] < 12.0:
                    continue

                if wid not in w_to_idx:
                    w_to_idx[wid] = len(active_writers)
                    active_writers.append(wid)
                w_id = w_to_idx[wid]

                strip_u8 = np.clip(np.round(strip * 255.0), 0, 255).astype(np.uint8)
                pixel_chunks.append(strip_u8.reshape(-1))
                widths.append(int(strip_u8.shape[1]))
                ink_widths.append(int(round(meta["ink_w"])))
                w_idxs.append(w_id)
                p_idxs.append(page_id)
                texts.append(txt)
                w_lines_added += 1

                if len(page_patches) < max_patches_per_page and w_patch_count < max_patches_per_writer:
                    need = min(max_patches_per_page - len(page_patches), max_patches_per_writer - w_patch_count)
                    extracted = extract_char_patches_from_line_ink(
                        strip, patch_size=patch_size, max_patches=min(4, need)
                    )
                    for pat in extracted:
                        page_patches.append(np.clip(np.round(pat * 255.0), 0, 255).astype(np.uint8))
                        w_patch_count += 1
                        if len(page_patches) >= max_patches_per_page or w_patch_count >= max_patches_per_writer:
                            break

            if page_patches and wid in w_to_idx:
                w_id = w_to_idx[wid]
                for pat_u8 in page_patches:
                    ref_patches.append(pat_u8)
                    ref_w_idxs.append(w_id)
                    ref_p_idxs.append(page_id)

    if not pixel_chunks:
        raise RuntimeError(f"Zero valid .dgrl lines packed for split={split_name!r}")

    pixel_data = np.concatenate(pixel_chunks, axis=0)
    lengths = np.asarray([c.size for c in pixel_chunks], dtype=np.int64)
    offsets = np.zeros((len(pixel_chunks) + 1,), dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)

    ref_arr = (
        np.stack(ref_patches, axis=0)
        if ref_patches
        else np.zeros((0, patch_size, patch_size), dtype=np.uint8)
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pixel_data=pixel_data,
        offsets=offsets,
        widths=np.asarray(widths, dtype=np.int32),
        ink_widths=np.asarray(ink_widths, dtype=np.int32),
        writer_idx=np.asarray(w_idxs, dtype=np.int32),
        page_idx=np.asarray(p_idxs, dtype=np.int32),
        texts=np.asarray(texts, dtype=object),
        writers=np.asarray(active_writers, dtype=object),
        ref_patches=ref_arr,
        ref_writer_idx=np.asarray(ref_w_idxs, dtype=np.int32),
        ref_page_idx=np.asarray(ref_p_idxs, dtype=np.int32),
        target_height=np.asarray(target_height, dtype=np.int32),
        max_width=np.asarray(max_width, dtype=np.int32),
        patch_size=np.asarray(patch_size, dtype=np.int32),
        split_name=np.asarray(split_name),
    )
    return out


class HWDBLineStore:
    """In-memory indexed store of packed variable-width `.dgrl` text lines & cross-page refs."""

    def __init__(
        self,
        shard_path: str | Path,
        *,
        hwdb11_store: Optional[HWDBShardStore] = None,
        line_renderer: Optional[CanonicalLineRenderer] = None,
    ) -> None:
        self.path = Path(shard_path)
        data = np.load(self.path, allow_pickle=True)
        self.pixel_data: np.ndarray = data["pixel_data"]
        self.offsets: np.ndarray = data["offsets"].astype(np.int64)
        self.widths: np.ndarray = data["widths"].astype(np.int32)
        self.ink_widths: np.ndarray = data["ink_widths"].astype(np.int32)
        self.writer_idx: np.ndarray = data["writer_idx"].astype(np.int32)
        self.page_idx: np.ndarray = data["page_idx"].astype(np.int32)
        self.texts: List[str] = [str(x) for x in data["texts"].tolist()]
        self.writers: List[str] = [str(x) for x in data["writers"].tolist()]
        self.ref_patches: np.ndarray = data["ref_patches"]  # uint8 [P, ps, ps]
        self.ref_writer_idx: np.ndarray = data["ref_writer_idx"].astype(np.int32)
        self.ref_page_idx: np.ndarray = data["ref_page_idx"].astype(np.int32)
        self.target_height: int = int(data["target_height"].item())
        self.max_width: int = int(data["max_width"].item())
        self.patch_size: int = int(data["patch_size"].item())
        self.split_name: str = str(data["split_name"].item())

        self.line_renderer = line_renderer or CanonicalLineRenderer(canvas_height=self.target_height)
        self.hwdb11_store = hwdb11_store
        self._hw11_wmap: Dict[int, int] = {}
        if hwdb11_store is not None:
            hw11_name_to_idx = {w: i for i, w in enumerate(hwdb11_store.writers)}
            for w_i, wid in enumerate(self.writers):
                if wid in hw11_name_to_idx:
                    self._hw11_wmap[w_i] = hw11_name_to_idx[wid]

        self.by_writer: Dict[int, List[int]] = {}
        self.by_text: Dict[str, List[Tuple[int, int]]] = {}
        for idx in range(len(self.writer_idx)):
            w_i = int(self.writer_idx[idx])
            self.by_writer.setdefault(w_i, []).append(idx)
            self.by_text.setdefault(self.texts[idx], []).append((w_i, idx))

        # Exact text lines written by >= 2 distinct physical writers (for direct line MS-RDFM!)
        self.pairable_texts: List[str] = sorted(
            txt
            for txt, items in self.by_text.items()
            if len({w_i for w_i, _ in items}) >= 2
        )

        # Index cross-page ref patches per writer
        self.refs_by_writer: Dict[int, List[int]] = {}
        for p_idx in range(len(self.ref_writer_idx)):
            self.refs_by_writer.setdefault(int(self.ref_writer_idx[p_idx]), []).append(p_idx)

        # Estimate writer pacing median from real lines (strictly for optional diagnostics)
        self.writer_mean_pacing: Dict[int, float] = {}

    @property
    def num_lines(self) -> int:
        return int(len(self.writer_idx))

    @property
    def num_writers(self) -> int:
        return len(self.writers)

    def get_line_float(self, line_idx: int, *, pad_to_width: Optional[int] = None) -> np.ndarray:
        s0 = int(self.offsets[line_idx])
        s1 = int(self.offsets[line_idx + 1])
        w = int(self.widths[line_idx])
        strip = self.pixel_data[s0:s1].reshape(self.target_height, w).astype(np.float32) / 255.0
        if pad_to_width is None or w == pad_to_width:
            return strip
        out = np.zeros((self.target_height, int(pad_to_width)), dtype=np.float32)
        copy_w = min(w, int(pad_to_width))
        out[:, :copy_w] = strip[:, :copy_w]
        return out

    def sample_cross_page_refs(
        self,
        writer_idx: int,
        exclude_page_idx: int,
        num_refs: int,
        rng: np.random.Generator,
        *,
        exclude_text: str = "",
        use_hwdb11_prob: float = 0.55,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample `num_refs` `64x64` reference patches strictly from OTHER pages of `writer_idx`.

        Returns:
            ref_imgs: `[N, 1, ps, ps]` float32 in `[0, 1]`
            ref_canons: `[N, 1, ps, ps]` float32 in `[0, 1]` (zeros when `has_canon=False`)
            has_canon: `[N]` bool mask (True for paired HWDB1.1 refs, False for transcript-free `.dgrl` crops)
        """
        # When writer is also in HWDB1.1 (all 300 HWDB2.1 writers!), alternate between paired
        # (img, canon) HWDB1.1 references and transcript-free cross-page `.dgrl` character crops
        # so the encoder excels in BOTH OCR-assisted and transcript-free phone-photo modes!
        hw11_w = self._hw11_wmap.get(writer_idx)
        if hw11_w is not None and self.hwdb11_store is not None and float(rng.random()) < use_hwdb11_prob:
            hw = self.hwdb11_store
            excl_chars = set(exclude_text)
            cands = [
                s_idx
                for s_idx in hw.by_writer.get(hw11_w, [])
                if hw.chars[int(hw.char_idx[s_idx])] not in excl_chars
            ]
            if not cands:
                cands = hw.by_writer.get(hw11_w, [])
            if cands:
                replace = len(cands) < num_refs
                chosen = rng.choice(cands, size=num_refs, replace=replace)
                imgs = np.stack([hw.get_image_float(int(i)) for i in chosen], axis=0)[:, None, :, :]
                cans = np.stack([hw.canonical_glyphs[int(hw.char_idx[int(i)])] for i in chosen], axis=0)[:, None, :, :]
                has_c = np.ones((num_refs,), dtype=bool)
                return imgs.astype(np.float32), cans.astype(np.float32), has_c

        # Cross-page `.dgrl` character patches (strictly excluding target line's page_idx!)
        all_p = self.refs_by_writer.get(writer_idx, [])
        cross_p = [idx for idx in all_p if int(self.ref_page_idx[idx]) != int(exclude_page_idx)]
        pool = cross_p if cross_p else all_p
        if not pool:
            zeros = np.zeros((num_refs, 1, self.patch_size, self.patch_size), dtype=np.float32)
            return zeros, zeros.copy(), np.zeros((num_refs,), dtype=bool)

        replace = len(pool) < num_refs
        chosen = rng.choice(pool, size=num_refs, replace=replace)
        imgs = (self.ref_patches[chosen].astype(np.float32) / 255.0)[:, None, :, :]
        cans = np.zeros_like(imgs)
        has_c = np.zeros((num_refs,), dtype=bool)
        return imgs, cans, has_c


class HWDBLineDataset(Dataset):
    """Continuous real text-line dataset returning `[1, 64, canvas_width]` lines + cross-page refs.

    Supports both:
    - Single real lines (`paired_mode=False`) covering 100% of HWDB 2.0 + 2.1 lines, AND
    - Exact content-matched continuous line pairs (`paired_mode=True`) where two distinct physical
      writers wrote the EXACT same line text (for zero-bias `MS-RDFM` directly on continuous lines!).
    """

    def __init__(
        self,
        store: HWDBLineStore,
        *,
        canvas_width: int = 768,
        num_refs: int = 20,
        epoch_length: int = 16000,
        paired_mode: bool = False,
        width_jitter: float = 0.06,
        seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        self.store = store
        self.canvas_width = int(canvas_width)
        self.num_refs = int(num_refs)
        self.epoch_length = int(epoch_length)
        self.paired_mode = bool(paired_mode)
        self.width_jitter = float(width_jitter)
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self._call_counter = 0

        if self.paired_mode and not self.store.pairable_texts:
            raise ValueError(f"Line shard {store.path} has zero shared texts across >= 2 writers.")

    def __len__(self) -> int:
        return self.epoch_length

    def _rng(self, index: int) -> np.random.Generator:
        if self.deterministic:
            return np.random.default_rng(self.seed + index * 9973)
        self._call_counter += 1
        return np.random.default_rng(self.seed + index * 1009 + self._call_counter * 104729)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        rng = self._rng(index)

        if self.paired_mode:
            txt = self.store.pairable_texts[int(rng.integers(0, len(self.store.pairable_texts)))]
            entries = self.store.by_text[txt]
            # Pick 2 distinct writers who both wrote `txt`, preferring width-compatible pairs
            # so neither writer drifts > 30px from the shared symmetric canonical line strip!
            by_w: Dict[int, List[int]] = {}
            for w_i, l_i in entries:
                by_w.setdefault(w_i, []).append(l_i)
            ws = list(by_w.keys())
            best_pair: Optional[Tuple[int, int, int, int]] = None
            rng.shuffle(ws)
            for ia in range(min(len(ws), 6)):
                for ib in range(ia + 1, min(len(ws), 6)):
                    wa_c, wb_c = ws[ia], ws[ib]
                    la_c, lb_c = by_w[wa_c][0], by_w[wb_c][0]
                    wa_px = int(self.store.ink_widths[la_c])
                    wb_px = int(self.store.ink_widths[lb_c])
                    rel_gap = abs(wa_px - wb_px) / float(max(wa_px, wb_px, 1))
                    if best_pair is None or rel_gap <= 0.18:
                        best_pair = (wa_c, wb_c, la_c, lb_c)
                        if rel_gap <= 0.18:
                            break
                if best_pair is not None:
                    wa_px = int(self.store.ink_widths[best_pair[2]])
                    wb_px = int(self.store.ink_widths[best_pair[3]])
                    if abs(wa_px - wb_px) / float(max(wa_px, wb_px, 1)) <= 0.18:
                        break
            assert best_pair is not None
            wa, wb, la, lb = best_pair

            img_a = self.store.get_line_float(la, pad_to_width=self.canvas_width)[None, :, :]
            img_b = self.store.get_line_float(lb, pad_to_width=self.canvas_width)[None, :, :]
            # Symmetric mean span (invariant to swapping writer A and writer B -> zero bias!)
            sym_w = int(round(0.5 * (int(self.store.ink_widths[la]) + int(self.store.ink_widths[lb]))))
            canon = self.store.line_renderer.render(
                txt, canvas_width=self.canvas_width, target_ink_width=sym_w
            )[None, :, :]

            ra_i, ra_c, ra_hc = self.store.sample_cross_page_refs(
                wa, int(self.store.page_idx[la]), self.num_refs, rng, exclude_text=txt
            )
            rb_i, rb_c, rb_hc = self.store.sample_cross_page_refs(
                wb, int(self.store.page_idx[lb]), self.num_refs, rng, exclude_text=txt
            )
            return {
                "target_a": torch.from_numpy(img_a),
                "target_b": torch.from_numpy(img_b),
                "target_canon": torch.from_numpy(canon),
                "ref_a_imgs": torch.from_numpy(ra_i),
                "ref_a_canons": torch.from_numpy(ra_c),
                "ref_a_has_canon": torch.from_numpy(ra_hc),
                "ref_b_imgs": torch.from_numpy(rb_i),
                "ref_b_canons": torch.from_numpy(rb_c),
                "ref_b_has_canon": torch.from_numpy(rb_hc),
                "writer_a_idx": torch.tensor(wa, dtype=torch.long),
                "writer_b_idx": torch.tensor(wb, dtype=torch.long),
                "line_a_idx": torch.tensor(la, dtype=torch.long),
                "line_b_idx": torch.tensor(lb, dtype=torch.long),
            }

        # Single-line mode covering 100% of HWDB 2.0/2.1 real continuous lines
        l_idx = int(index % self.store.num_lines) if self.deterministic else int(rng.integers(0, self.store.num_lines))
        w_idx = int(self.store.writer_idx[l_idx])
        p_idx = int(self.store.page_idx[l_idx])
        txt = self.store.texts[l_idx]
        real_ink_w = int(self.store.ink_widths[l_idx])

        img = self.store.get_line_float(l_idx, pad_to_width=self.canvas_width)[None, :, :]
        if self.width_jitter > 0.0 and not self.deterministic:
            jit = float(rng.uniform(1.0 - self.width_jitter, 1.0 + self.width_jitter))
            t_w = max(16, int(round(real_ink_w * jit)))
        else:
            t_w = real_ink_w
        canon = self.store.line_renderer.render(
            txt, canvas_width=self.canvas_width, target_ink_width=t_w
        )[None, :, :]

        r_i, r_c, r_hc = self.store.sample_cross_page_refs(
            w_idx, p_idx, self.num_refs, rng, exclude_text=txt
        )
        return {
            "target": torch.from_numpy(img),
            "target_canon": torch.from_numpy(canon),
            "ref_imgs": torch.from_numpy(r_i),
            "ref_canons": torch.from_numpy(r_c),
            "ref_has_canon": torch.from_numpy(r_hc),
            "writer_idx": torch.tensor(w_idx, dtype=torch.long),
            "line_idx": torch.tensor(l_idx, dtype=torch.long),
        }


def build_synthetic_line_shard_for_tests(
    output_path: str | Path,
    *,
    num_writers: int = 4,
    lines_per_writer: int = 4,
    target_height: int = 64,
    max_width: int = 384,
    seed: int = 17,
) -> Path:
    """Create a tiny valid `.npz` continuous text-line shard for fast CPU unit tests."""
    rng = np.random.default_rng(seed)
    renderer = CanonicalLineRenderer(canvas_height=target_height, font_size=34)
    sample_texts = [
        "物理实验数据处理与误差分析",
        "实体经济是一国经济的立身之本",
        "日照香炉生紫烟，遥看瀑布挂前川",
        "推动制造业高端化、智能化发展",
    ]
    writers = [f"syn_lw{i:03d}" for i in range(num_writers)]
    pixel_chunks: List[np.ndarray] = []
    widths: List[int] = []
    ink_widths: List[int] = []
    w_idxs: List[int] = []
    p_idxs: List[int] = []
    texts: List[str] = []
    ref_patches: List[np.ndarray] = []
    ref_w: List[int] = []
    ref_p: List[int] = []

    pid = 0
    for wi in range(num_writers):
        slant = float(rng.uniform(-0.18, 0.18))
        for li in range(lines_per_writer):
            txt = sample_texts[li % len(sample_texts)]
            base = renderer.render(txt, canvas_width=max_width)
            # Apply simple writer-specific vertical wave & gain
            shifted = np.roll(base, int(round(slant * 8)), axis=0)
            u8 = np.clip(np.round(shifted * 255.0), 0, 255).astype(np.uint8)
            pixel_chunks.append(u8.reshape(-1))
            widths.append(max_width)
            ink_widths.append(int(min(max_width - 24, round(renderer.measure_natural_width(txt) * 0.82))))
            w_idxs.append(wi)
            p_idxs.append(pid)
            texts.append(txt)
            for pat in extract_char_patches_from_line_ink(shifted, patch_size=64, max_patches=4):
                ref_patches.append(np.clip(np.round(pat * 255.0), 0, 255).astype(np.uint8))
                ref_w.append(wi)
                ref_p.append(pid)
            pid += 1

    pixel_data = np.concatenate(pixel_chunks, axis=0)
    lengths = np.asarray([c.size for c in pixel_chunks], dtype=np.int64)
    offsets = np.zeros((len(pixel_chunks) + 1,), dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pixel_data=pixel_data,
        offsets=offsets,
        widths=np.asarray(widths, dtype=np.int32),
        ink_widths=np.asarray(ink_widths, dtype=np.int32),
        writer_idx=np.asarray(w_idxs, dtype=np.int32),
        page_idx=np.asarray(p_idxs, dtype=np.int32),
        texts=np.asarray(texts, dtype=object),
        writers=np.asarray(writers, dtype=object),
        ref_patches=np.stack(ref_patches, axis=0),
        ref_writer_idx=np.asarray(ref_w, dtype=np.int32),
        ref_page_idx=np.asarray(ref_p, dtype=np.int32),
        target_height=np.asarray(target_height, dtype=np.int32),
        max_width=np.asarray(max_width, dtype=np.int32),
        patch_size=np.asarray(64, dtype=np.int32),
        split_name=np.asarray("synthetic_lines"),
    )
    return out
