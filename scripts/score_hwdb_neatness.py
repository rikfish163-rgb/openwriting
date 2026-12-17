#!/usr/bin/env python3
"""Score every line in `gen_train_lines_64.npz` by OCR legibility / neatness for Stage 3d (Scheme B).

STRICT ZERO-LEAKAGE GUARANTEE:
- Runs ONLY on `gen_train_lines_64.npz` (never touches `gen_dev` or sealed `final_test`!).
- Uses single-process load + multi-threaded `ThreadPoolExecutor` (ONNX Runtime releases GIL with
  zero 12x zip-decompression memory duplication and zero Linux fork deadlock).
- Computes exact OLHCTR Character Accuracy Rate (`line_ar`), OCR confidence (`line_conf`),
  continuous `line_neatness = clip(0.75 * AR + 0.25 * conf, 0, 1)`, and per-writer median.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import threading
import time
import unicodedata
from typing import List, Tuple

import numpy as np
from PIL import Image


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(s or "")))


def _char_ar(gt: str, pred: str) -> float:
    r = list(_clean_text(gt))
    h = list(_clean_text(pred))
    n, m = len(r), len(h)
    if n == 0:
        return 0.0
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        rc = r[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == h[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    dist = prev[m]
    return float(max(0.0, 1.0 - float(dist) / float(n)))


_TLS = threading.local()


def _get_thread_rec():
    rec = getattr(_TLS, "rec", None)
    if rec is None:
        from rapidocr_onnxruntime import RapidOCR

        ocr = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1)
        rec = getattr(ocr, "text_rec", None) or getattr(ocr, "text_recognizer", None)
        _TLS.rec = rec
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--train-shard",
        type=Path,
        default=Path("processed/hwdb2_lines_1280/gen_train_lines_64.npz"),
    )
    ap.add_argument(
        "--out-npz",
        type=Path,
        default=Path("processed/hwdb2_lines_1280/gen_train_neatness.npz"),
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    if "final_test" in str(args.train_shard) or "gen_dev" in str(args.train_shard):
        raise ValueError(f"Refusing to score non-train split: {args.train_shard}")

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    t0 = time.time()
    print(f"[score_hwdb_neatness] Loading {args.train_shard} once into RAM...", flush=True)
    z = np.load(args.train_shard, allow_pickle=True)
    pixel_data = z["pixel_data"]
    offsets = z["offsets"]
    widths = z["widths"]
    ink_widths = z["ink_widths"]
    texts = z["texts"]
    writer_idx = np.asarray(z["writer_idx"], dtype=np.int32)
    n_lines = int(len(texts))
    num_writers = int(writer_idx.max()) + 1
    print(f"[score_hwdb_neatness] Loaded {n_lines} lines in {time.time() - t0:.1f}s. Scoring with {args.workers} threads...", flush=True)

    line_ar = np.zeros((n_lines,), dtype=np.float32)
    line_conf = np.zeros((n_lines,), dtype=np.float32)
    bs = max(8, int(args.batch_size))
    batches = [list(range(i, min(n_lines, i + bs))) for i in range(0, n_lines, bs)]

    def _run_batch(sub: List[int]) -> List[Tuple[int, float, float]]:
        rec = _get_thread_rec()
        imgs_rgb: List[np.ndarray] = []
        gts: List[str] = []
        for idx in sub:
            w = int(widths[idx])
            off0 = int(offsets[idx])
            off1 = int(offsets[idx + 1])
            strip = pixel_data[off0:off1].reshape(64, w)
            iw = int(ink_widths[idx])
            cw = max(32, min(w, iw + 24))
            crop = strip[:, :cw]
            u8 = 255 - crop
            nw = max(32, int(round(cw * 48.0 / 64.0)))
            pil = Image.fromarray(u8, mode="L").resize((nw, 48), Image.Resampling.BILINEAR)
            imgs_rgb.append(np.stack([np.asarray(pil)] * 3, axis=-1))
            gts.append(str(texts[idx]))

        res, _ = rec(imgs_rgb)
        out: List[Tuple[int, float, float]] = []
        for idx, gt, r_item in zip(sub, gts, res):
            pred = str(r_item[0]) if r_item else ""
            conf = float(r_item[1]) if (r_item and len(r_item) > 1) else 0.0
            out.append((idx, _char_ar(gt, pred), conf))
        return out

    t_score = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=int(args.workers)) as ex:
        for res_batch in ex.map(_run_batch, batches):
            for idx, ar, conf in res_batch:
                line_ar[idx] = ar
                line_conf[idx] = conf
            done += len(res_batch)
            if done % 2048 < len(res_batch) or done == n_lines:
                dt = time.time() - t_score
                print(
                    f"  progress {done}/{n_lines} ({done / max(dt, 1e-3):.1f} lines/s, elapsed {dt:.1f}s)",
                    flush=True,
                )

    line_neatness = np.clip(0.75 * line_ar + 0.25 * line_conf, 0.0, 1.0).astype(np.float32)
    writer_neatness = np.zeros((num_writers,), dtype=np.float32)
    for w in range(num_writers):
        vals = line_neatness[writer_idx == w]
        writer_neatness[w] = float(np.median(vals)) if vals.size > 0 else 0.5

    stats = {
        "n_lines": n_lines,
        "num_writers": num_writers,
        "elapsed_sec": round(time.time() - t0, 1),
        "line_ar_mean": round(float(line_ar.mean()), 4),
        "line_neatness_mean": round(float(line_neatness.mean()), 4),
        "line_neatness_quantiles": {
            f"p{q}": round(float(np.percentile(line_neatness, q)), 4) for q in (5, 10, 15, 25, 50, 75, 90, 95)
        },
        "frac_below_0_35": round(float((line_neatness < 0.35).mean()), 4),
        "frac_below_0_45": round(float((line_neatness < 0.45).mean()), 4),
        "frac_above_0_78": round(float((line_neatness >= 0.78).mean()), 4),
        "frac_above_0_85": round(float((line_neatness >= 0.85).mean()), 4),
        "writers_median_above_0_80": int((writer_neatness >= 0.80).sum()),
    }

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out_npz,
        line_ar=line_ar,
        line_conf=line_conf,
        line_neatness=line_neatness,
        writer_neatness=writer_neatness,
        summary_json=np.array(json.dumps(stats, ensure_ascii=False)),
    )
    print(f"[score_hwdb_neatness] Saved {args.out_npz} ({args.out_npz.stat().st_size / 1024:.1f} KB)")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
