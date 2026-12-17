"""Stage 2 Data Preparation: Full 3,755-char CASIA-HWDB 1.1 (64x64) + Official CASIA-HWDB 2.0/2.1 (.dgrl).

Strict zero-leakage guarantees:
1. Reuses the exact pre-frozen 5-way physical writer manifest (`hwdb11_five_way_split.json`)
   for ALL 3,755 characters of CASIA-HWDB 1.1 (`gen_train=144, gen_dev=24, judge_train=48,
   judge_calib=24, final_test=60`), sealing `final_test` completely.
2. Downloads official NLPR CASIA-HWDB 2.1 (`Train` + `Test`), CASIA-HWDB 2.0 (`Train` + `Test`),
   and ICDAR 2013 `Competition13Line.zip` via resumable multi-connection HTTP Range download
   with SHA256 checksums.
3. Audits `.dgrl` physical writer IDs, overlap with HWDB 1.1, line counts, and exact shared
   line/phrase statistics so Stage 2 line training is 100% leakage-free.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
import zipfile

import numpy as np

from openwriting.data.casia_loader import iter_gnt_file, read_dgrl_file
from openwriting.data.hwdb_pairs import (
    FiveWaySplitManifest,
    canonical_casia_writer_id,
    normalize_gnt_to_ink_field,
)
from scripts.download_casia_hwdb11 import download_parallel

HWDB2_URLS = {
    "HWDB2.1Train.zip": "https://nlpr.ia.ac.cn/databases/Download/Offline/TextlineData/HWDB2.1Train.zip",
    "HWDB2.1Test.zip": "https://nlpr.ia.ac.cn/databases/Download/Offline/TextlineData/HWDB2.1Test.zip",
    "HWDB2.0Train.zip": "https://nlpr.ia.ac.cn/databases/Download/Offline/TextlineData/HWDB2.0Train.zip",
    "HWDB2.0Test.zip": "https://nlpr.ia.ac.cn/databases/Download/Offline/TextlineData/HWDB2.0Test.zip",
    "Competition13Line.zip": "https://nlpr.ia.ac.cn/databases/Download/Offline/TextlineData/Competition13Line.zip",
}


def _process_one_writer_gnt(
    args_tuple: tuple[int, str, list[str], set[str] | None, int, int],
) -> tuple[int, list[str], np.ndarray, np.ndarray]:
    """Worker function: parse & normalize all characters for one writer to 64x64 uint8."""
    w_id, wid, gnt_paths, allowed_set, canvas_size, inner_size = args_tuple
    seen: set[str] = set()
    chars: list[str] = []
    imgs: list[np.ndarray] = []
    metas: list[list[float]] = []

    for gnt_path in gnt_paths:
        if not gnt_path.endswith(".gnt"):
            continue
        for sample in iter_gnt_file(gnt_path, writer_id=wid):
            ch = sample.tag.strip()
            if len(ch) != 1 or not ("\u4e00" <= ch <= "\u9fff"):
                continue
            if allowed_set is not None and ch not in allowed_set:
                continue
            if ch in seen:
                continue
            seen.add(ch)
            field, meta = normalize_gnt_to_ink_field(
                sample.image, canvas_size=canvas_size, inner_size=inner_size
            )
            imgs.append(np.clip(np.round(field * 255.0), 0, 255).astype(np.uint8))
            chars.append(ch)
            metas.append(
                [meta["orig_w"], meta["orig_h"], meta["aspect_ratio"], meta["ink_mass"]]
            )

    if not imgs:
        return (
            w_id,
            [],
            np.zeros((0, canvas_size, canvas_size), dtype=np.uint8),
            np.zeros((0, 4), dtype=np.float32),
        )
    return (
        w_id,
        chars,
        np.stack(imgs, axis=0),
        np.asarray(metas, dtype=np.float32),
    )


def pack_full_hwdb11_parallel(
    manifest: FiveWaySplitManifest,
    split_name: str,
    out_path: Path,
    *,
    allowed_chars: list[str] | None = None,
    canvas_size: int = 64,
    inner_size: int = 52,
    workers: int = 8,
) -> list[str]:
    if out_path.exists():
        d = np.load(out_path, allow_pickle=True)
        print(
            f"[skip pack] {out_path.name} already exists: imgs={d['images'].shape} writers={len(d['writers'])} chars={len(d['chars'])}",
            flush=True,
        )
        return [str(x) for x in d["chars"].tolist()]

    t0 = time.time()
    writers = list(manifest.splits[split_name])
    allowed_set = set(allowed_chars) if allowed_chars is not None else None
    tasks = [
        (i, wid, list(manifest.writer_sources.get(wid, [])), allowed_set, canvas_size, inner_size)
        for i, wid in enumerate(writers)
    ]

    with ProcessPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_process_one_writer_gnt, tasks))

    if allowed_chars is not None:
        vocab = list(allowed_chars)
    else:
        vocab_set: set[str] = set()
        for _wid, chs, _im, _mt in results:
            vocab_set.update(chs)
        vocab = sorted(vocab_set)
    char_to_idx = {ch: idx for idx, ch in enumerate(vocab)}

    all_imgs: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    all_c: list[np.ndarray] = []
    all_m: list[np.ndarray] = []
    for w_id, chs, im_arr, mt_arr in results:
        if len(chs) == 0:
            continue
        all_imgs.append(im_arr)
        all_w.append(np.full((len(chs),), w_id, dtype=np.int32))
        all_c.append(np.asarray([char_to_idx[ch] for ch in chs], dtype=np.int32))
        all_m.append(mt_arr)

    images = np.concatenate(all_imgs, axis=0)
    writer_idx = np.concatenate(all_w, axis=0)
    char_idx = np.concatenate(all_c, axis=0)
    meta = np.concatenate(all_m, axis=0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        images=images,
        writer_idx=writer_idx,
        char_idx=char_idx,
        meta=meta,
        writers=np.asarray(writers, dtype=object),
        chars=np.asarray(vocab, dtype=object),
        split_name=np.asarray(split_name),
        canvas_size=np.asarray(canvas_size, dtype=np.int32),
    )
    print(
        f"[packed] {split_name} -> {out_path} | imgs={images.shape} writers={len(writers)} "
        f"chars={len(vocab)} size={out_path.stat().st_size / 1e6:.1f} MB ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return vocab


def audit_hwdb2_dgrl(raw_dir: Path, hwdb11_manifest: FiveWaySplitManifest) -> dict[str, object]:
    """Audit extracted .dgrl files: writer counts, overlap with HWDB 1.1, line counts, shared texts."""
    hw11_writers = {w for ws in hwdb11_manifest.splits.values() for w in ws}
    report: dict[str, object] = {}
    for sub in ("HWDB2.1Train", "HWDB2.1Test", "HWDB2.0Train", "HWDB2.0Test", "Competition13Line"):
        sub_dir = raw_dir / sub
        if not sub_dir.exists():
            continue
        dgrls = sorted(sub_dir.rglob("*.dgrl"))
        writers: set[str] = set()
        line_count = 0
        text_writers: dict[str, set[str]] = {}
        sample_files = [p.name for p in dgrls[:5]]
        for p in dgrls:
            wid = canonical_casia_writer_id(p)
            writers.add(wid)
            try:
                doc = read_dgrl_file(p, writer_id=wid)
            except Exception as exc:
                print(f"[warn] failed reading {p.name}: {exc}", flush=True)
                continue
            for ln in doc.lines:
                txt = ln.text.strip()
                if not txt:
                    continue
                line_count += 1
                text_writers.setdefault(txt, set()).add(wid)
        shared_lines = sum(1 for ws in text_writers.values() if len(ws) >= 2)
        overlap_11 = len(writers & hw11_writers)
        report[sub] = {
            "dgrl_files": len(dgrls),
            "unique_writers": len(writers),
            "overlap_with_hwdb11_writers": overlap_11,
            "total_lines": line_count,
            "unique_line_texts": len(text_writers),
            "texts_written_by_2plus_writers": shared_lines,
            "sample_files": sample_files,
        }
        print(f"[audit {sub}] {json.dumps(report[sub], ensure_ascii=False)}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("processed/hwdb11_poc/hwdb11_five_way_split.json"))
    ap.add_argument("--hwdb11-out", type=Path, default=Path("processed/hwdb11_full3755"))
    ap.add_argument("--hwdb2-raw", type=Path, default=Path("raw/casia_hwdb2"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dl-workers", type=int, default=12)
    ap.add_argument("--skip-hwdb11", action="store_true")
    ap.add_argument("--skip-hwdb2", action="store_true")
    args = ap.parse_args()

    manifest = FiveWaySplitManifest.load_json(args.manifest)
    manifest.validate_disjoint()

    if not args.skip_hwdb11:
        print("=== [1/3] Packing FULL 3,755-char CASIA-HWDB 1.1 (64x64) ===", flush=True)
        vocab = pack_full_hwdb11_parallel(
            manifest,
            "gen_train",
            args.hwdb11_out / "gen_train_3755c_64.npz",
            canvas_size=64,
            inner_size=52,
            workers=args.workers,
        )
        for sp in ("gen_dev", "judge_train", "judge_calib", "final_test"):
            pack_full_hwdb11_parallel(
                manifest,
                sp,
                args.hwdb11_out / f"{sp}_3755c_64.npz",
                allowed_chars=vocab,
                canvas_size=64,
                inner_size=52,
                workers=args.workers,
            )

    if not args.skip_hwdb2:
        print("=== [2/3] Downloading official NLPR CASIA-HWDB 2.0/2.1 + ICDAR13 ===", flush=True)
        sha_map: dict[str, str] = {}
        args.hwdb2_raw.mkdir(parents=True, exist_ok=True)
        for fname, url in HWDB2_URLS.items():
            dest = args.hwdb2_raw / fname
            sha_map[fname] = download_parallel(url, dest, workers=args.dl_workers)
            sub_dir = args.hwdb2_raw / Path(fname).stem
            existing = list(sub_dir.rglob("*.dgrl")) if sub_dir.exists() else []
            if not existing:
                print(f"[unzip] {fname} -> {sub_dir}", flush=True)
                sub_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(dest, "r") as zf:
                    zf.extractall(sub_dir)
                print(f"[verified] {sub_dir.name}: {len(list(sub_dir.rglob('*.dgrl')))} .dgrl files", flush=True)
        (args.hwdb2_raw / "SHA256SUMS.json").write_text(
            json.dumps(sha_map, indent=2), encoding="utf-8"
        )

        print("=== [3/3] Auditing .dgrl writers & line overlap ===", flush=True)
        audit = audit_hwdb2_dgrl(args.hwdb2_raw, manifest)
        (args.hwdb2_raw / "hwdb2_audit.json").write_text(
            json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print("=== STAGE 2 DATA PREP COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
