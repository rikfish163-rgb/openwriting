"""Pack unified leakage-free CASIA-HWDB 2.0 + 2.1 + ICDAR13 continuous text-line shards (64x768).

Creates:
  - `processed/hwdb2_lines/unified_five_way_split.json`
  - `processed/hwdb2_lines/gen_train_lines_64.npz`
  - `processed/hwdb2_lines/gen_dev_lines_64.npz`
  - `processed/hwdb2_lines/judge_train_lines_64.npz`
  - `processed/hwdb2_lines/judge_calib_lines_64.npz`
  - `processed/hwdb2_lines/final_test_lines_64.npz` (strictly sealed official test suites)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import List, Tuple

import numpy as np

from openwriting.data.casia_loader import read_dgrl_file
from openwriting.data.hwdb_lines import (
    build_unified_hwdb_manifest,
    extract_char_patches_from_line_ink,
    normalize_dgrl_line_to_ink_field,
)
from openwriting.data.hwdb_pairs import FiveWaySplitManifest, SPLIT_NAMES


def _process_one_writer_dgrl(
    args_tuple: Tuple[str, List[str], int, int, int, int, int, int, int],
):
    wid, dgrl_paths, target_h, inner_h, max_w, min_chars, max_pp_page, max_pp_w, ps = args_tuple
    pixel_chunks: List[np.ndarray] = []
    widths: List[int] = []
    ink_widths: List[int] = []
    local_p_idxs: List[int] = []
    texts: List[str] = []
    ref_patches: List[np.ndarray] = []
    ref_local_p_idxs: List[int] = []

    w_patch_count = 0
    for local_pid, dgrl_path in enumerate(sorted(dgrl_paths)):
        try:
            doc = read_dgrl_file(dgrl_path, writer_id=wid)
        except Exception:
            continue
        page_patches: List[np.ndarray] = []
        for ln in doc.lines:
            txt = ln.text.strip()
            if len(txt) < min_chars:
                continue
            strip, meta = normalize_dgrl_line_to_ink_field(
                ln.image, target_height=target_h, inner_height=inner_h, max_width=max_w
            )
            if meta["ink_mass"] < 0.005 or meta["ink_w"] < 12.0:
                continue
            strip_u8 = np.clip(np.round(strip * 255.0), 0, 255).astype(np.uint8)
            pixel_chunks.append(strip_u8.reshape(-1))
            widths.append(int(strip_u8.shape[1]))
            ink_widths.append(int(round(meta["ink_w"])))
            local_p_idxs.append(local_pid)
            texts.append(txt)

            if len(page_patches) < max_pp_page and w_patch_count < max_pp_w:
                need = min(max_pp_page - len(page_patches), max_pp_w - w_patch_count)
                for pat in extract_char_patches_from_line_ink(strip, patch_size=ps, max_patches=min(4, need)):
                    page_patches.append(np.clip(np.round(pat * 255.0), 0, 255).astype(np.uint8))
                    w_patch_count += 1
                    if len(page_patches) >= max_pp_page or w_patch_count >= max_pp_w:
                        break
        for pat_u8 in page_patches:
            ref_patches.append(pat_u8)
            ref_local_p_idxs.append(local_pid)

    return wid, pixel_chunks, widths, ink_widths, local_p_idxs, texts, ref_patches, ref_local_p_idxs


def pack_split_parallel(
    manifest: FiveWaySplitManifest,
    split_name: str,
    out_path: Path,
    *,
    target_height: int = 64,
    inner_height: int = 46,
    max_width: int = 768,
    workers: int = 8,
) -> dict[str, object]:
    t0 = time.time()
    tasks = []
    for wid in manifest.splits[split_name]:
        dgrls = [p for p in manifest.writer_sources.get(wid, []) if p.endswith(".dgrl")]
        if dgrls:
            tasks.append((wid, dgrls, target_height, inner_height, max_width, 2, 10, 64, 64))

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_process_one_writer_dgrl, tasks))

    active_writers: List[str] = []
    pixel_chunks: List[np.ndarray] = []
    widths: List[int] = []
    ink_widths: List[int] = []
    w_idxs: List[int] = []
    p_idxs: List[int] = []
    texts: List[str] = []
    ref_patches: List[np.ndarray] = []
    ref_w_idxs: List[int] = []
    ref_p_idxs: List[int] = []

    page_offset = 0
    for wid, p_chunks, ws, iws, lpids, txts, rpats, rlpids in results:
        if not p_chunks:
            continue
        w_id = len(active_writers)
        active_writers.append(wid)
        pixel_chunks.extend(p_chunks)
        widths.extend(ws)
        ink_widths.extend(iws)
        w_idxs.extend([w_id] * len(p_chunks))
        p_idxs.extend([page_offset + lp for lp in lpids])
        texts.extend(txts)
        for pat, rlp in zip(rpats, rlpids):
            ref_patches.append(pat)
            ref_w_idxs.append(w_id)
            ref_p_idxs.append(page_offset + rlp)
        page_offset += (max(lpids) + 1) if lpids else 1

    pixel_data = np.concatenate(pixel_chunks, axis=0)
    lengths = np.asarray([c.size for c in pixel_chunks], dtype=np.int64)
    offsets = np.zeros((len(pixel_chunks) + 1,), dtype=np.int64)
    offsets[1:] = np.cumsum(lengths)

    ref_arr = (
        np.stack(ref_patches, axis=0)
        if ref_patches
        else np.zeros((0, 64, 64), dtype=np.uint8)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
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
        patch_size=np.asarray(64, dtype=np.int32),
        split_name=np.asarray(split_name),
    )
    # Count exact shared lines across >=2 writers inside this split
    by_t: dict[str, set[int]] = {}
    for t_s, wi in zip(texts, w_idxs):
        by_t.setdefault(t_s, set()).add(wi)
    n_pairable = sum(1 for ws_set in by_t.values() if len(ws_set) >= 2)
    stats = {
        "split": split_name,
        "path": str(out_path),
        "lines": len(widths),
        "writers": len(active_writers),
        "pairable_shared_texts": n_pairable,
        "ref_patches": len(ref_patches),
        "size_mb": round(out_path.stat().st_size / 1e6, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[packed lines] {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hwdb11-manifest", type=Path, default=Path("processed/hwdb11_poc/hwdb11_five_way_split.json"))
    ap.add_argument("--hwdb2-raw", type=Path, default=Path("raw/casia_hwdb2"))
    ap.add_argument("--out-dir", type=Path, default=Path("processed/hwdb2_lines"))
    ap.add_argument("--target-height", type=int, default=64)
    ap.add_argument("--inner-height", type=int, default=46)
    ap.add_argument("--max-width", type=int, default=768)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    hw11_manifest = FiveWaySplitManifest.load_json(args.hwdb11_manifest)
    unified = build_unified_hwdb_manifest(hw11_manifest, args.hwdb2_raw)
    unified.validate_disjoint()
    manifest_out = unified.save_json(args.out_dir / "unified_five_way_split.json")
    print(
        f"[unified manifest] saved to {manifest_out} | splits="
        f"{ {k: len(v) for k, v in unified.splits.items()} }",
        flush=True,
    )

    summary = {}
    for sp in SPLIT_NAMES:
        summary[sp] = pack_split_parallel(
            unified,
            sp,
            args.out_dir / f"{sp}_lines_64.npz",
            target_height=args.target_height,
            inner_height=args.inner_height,
            max_width=args.max_width,
            workers=args.workers,
        )
    (args.out_dir / "pack_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[DONE] All 5 leakage-free continuous text-line shards packed!", flush=True)


if __name__ == "__main__":
    main()
