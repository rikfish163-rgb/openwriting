"""Fast resumable multi-connection HTTP Range downloader + verifier for official CASIA-HWDB 1.1."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import struct
import time
import urllib.request
import zipfile
import zlib

from openwriting.data.hwdb_pairs import build_hwdb11_five_way_split, pack_hwdb_split_shard


def extract_alz(alz_path: Path, dest_dir: Path) -> int:
    """Pure-Python extractor for ALZip (.alz) archives used by official NLPR CASIA-HWDB 1.1."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    size_fmts = {0x10: ("<BB", 2), 0x20: ("<HH", 4), 0x40: ("<II", 8), 0x80: ("<QQ", 16)}
    extracted = 0
    with alz_path.open("rb") as f:
        magic = f.read(8)
        if not magic.startswith(b"ALZ\x01"):
            raise ValueError(f"Not an ALZ archive: {alz_path} ({magic!r})")
        while True:
            sig = f.read(4)
            if not sig or sig.startswith(b"CLZ"):
                break
            if sig != b"BLZ\x01":
                raise ValueError(f"Unexpected ALZ record signature {sig!r} at offset {f.tell() - 4}")
            fname_len, _attr, _mtime, file_desc = struct.unpack("<HBIH", f.read(9))
            if file_desc & 0x01:
                raise ValueError("Encrypted ALZ entries are not supported")
            bit_flag = file_desc & 0xF0
            if bit_flag == 0:
                comp_method, crc_expected, comp_size, uncomp_size = 0, 0, 0, 0
            else:
                if bit_flag not in size_fmts:
                    raise ValueError(f"Unsupported ALZ bit_flag: 0x{bit_flag:02x}")
                comp_method, _pad = struct.unpack("<BB", f.read(2))
                (crc_expected,) = struct.unpack("<I", f.read(4))
                fmt, nbytes = size_fmts[bit_flag]
                comp_size, uncomp_size = struct.unpack(fmt, f.read(nbytes))
            raw_name = f.read(fname_len)
            name = raw_name.decode("utf-8", errors="replace").replace("\\", "/").lstrip("/")
            out_path = (dest_dir / name).resolve()
            if not str(out_path).startswith(str(dest_dir.resolve())):
                raise ValueError(f"Unsafe ALZ path: {name!r}")
            comp_data = f.read(comp_size) if comp_size > 0 else b""
            if bit_flag == 0 or name.endswith("/"):
                out_path.mkdir(parents=True, exist_ok=True)
                continue
            if comp_method == 0:
                data = comp_data
            elif comp_method == 2:
                data = zlib.decompress(comp_data, -15)
            else:
                raise ValueError(f"Unsupported ALZ compression method {comp_method} for {name}")
            if len(data) != uncomp_size:
                raise ValueError(f"ALZ size mismatch for {name}: got {len(data)} != {uncomp_size}")
            if (zlib.crc32(data) & 0xFFFFFFFF) != crc_expected:
                raise ValueError(f"ALZ CRC32 mismatch for {name}")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(data)
            extracted += 1
    return extracted

URLS = {
    "HWDB1.1tst_gnt.zip": "https://nlpr.ia.ac.cn/databases/download/feature_data/HWDB1.1tst_gnt.zip",
    "HWDB1.1trn_gnt.zip": "https://nlpr.ia.ac.cn/databases/download/feature_data/HWDB1.1trn_gnt.zip",
}


def _head_size(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        cl = resp.headers.get("Content-Length")
        if not cl:
            raise RuntimeError(f"No Content-Length for {url}")
        return int(cl)


def _download_chunk(url: str, start: int, end: int, part_path: Path, retries: int = 8) -> int:
    expected = end - start + 1
    if part_path.exists() and part_path.stat().st_size == expected:
        return expected
    for attempt in range(retries):
        try:
            have = part_path.stat().st_size if part_path.exists() else 0
            if have > expected:
                part_path.unlink()
                have = 0
            req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={start + have}-{end}"},
            )
            mode = "ab" if have > 0 else "wb"
            with urllib.request.urlopen(req, timeout=45) as resp, part_path.open(mode) as f:
                while True:
                    buf = resp.read(256 * 1024)
                    if not buf:
                        break
                    f.write(buf)
            if part_path.stat().st_size == expected:
                return expected
        except Exception as exc:
            if attempt == retries - 1:
                raise RuntimeError(f"Chunk {start}-{end} failed: {exc}") from exc
            time.sleep(min(10.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"Chunk {start}-{end} incomplete")


def download_parallel(url: str, dest: Path, workers: int = 12, chunk_mb: int = 16) -> str:
    total_size = _head_size(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == total_size:
        print(f"[skip] {dest.name} already complete ({total_size:,} bytes)", flush=True)
    else:
        parts_dir = dest.parent / f".parts_{dest.stem}"
        parts_dir.mkdir(parents=True, exist_ok=True)
        chunk_bytes = chunk_mb * 1024 * 1024
        ranges = []
        pos = 0
        idx = 0
        while pos < total_size:
            end = min(total_size - 1, pos + chunk_bytes - 1)
            ranges.append((idx, pos, end, parts_dir / f"part_{idx:04d}.bin"))
            pos = end + 1
            idx += 1

        t0 = time.time()
        done_bytes = 0
        print(
            f"[download] {dest.name}: {total_size / 1e6:.1f} MB in {len(ranges)} chunks ({workers} workers)",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(_download_chunk, url, s, e, p): (i, e - s + 1)
                for i, s, e, p in ranges
            }
            for fut in as_completed(futs):
                n_bytes = fut.result()
                done_bytes += n_bytes
                dt = max(time.time() - t0, 0.1)
                mbps = (done_bytes / 1e6) / dt
                print(
                    f"  {dest.name}: {done_bytes / 1e6:.1f}/{total_size / 1e6:.1f} MB "
                    f"({100.0 * done_bytes / total_size:.1f}%, {mbps:.2f} MB/s)",
                    flush=True,
                )

        tmp = dest.with_suffix(dest.suffix + ".tmp")
        with tmp.open("wb") as out_f:
            for _i, _s, _e, p in ranges:
                with p.open("rb") as in_f:
                    while True:
                        buf = in_f.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
        tmp.replace(dest)
        for _i, _s, _e, p in ranges:
            p.unlink(missing_ok=True)
        parts_dir.rmdir()

    h = hashlib.sha256()
    with dest.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    digest = h.hexdigest()
    print(f"[sha256] {dest.name} = {digest}", flush=True)
    return digest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("raw/casia_hwdb11"))
    ap.add_argument("--processed-dir", type=Path, default=Path("processed/hwdb11_poc"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-pack", action="store_true")
    ap.add_argument("--poc-chars", type=int, default=300)
    args = ap.parse_args()

    sha_map: dict[str, str] = {}
    for fname, url in URLS.items():
        sha_map[fname] = download_parallel(url, args.out_dir / fname, workers=args.workers)

    (args.out_dir / "SHA256SUMS.json").write_text(
        json.dumps(sha_map, indent=2), encoding="utf-8"
    )

    for sub, fname in (("tst", "HWDB1.1tst_gnt.zip"), ("trn", "HWDB1.1trn_gnt.zip")):
        target_dir = args.out_dir / sub
        existing = list(target_dir.rglob("*.gnt")) if target_dir.exists() else []
        if not existing:
            alz_files = list(target_dir.rglob("*.alz")) if target_dir.exists() else []
            if not alz_files:
                print(f"[unzip] {fname} -> {target_dir}", flush=True)
                target_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(args.out_dir / fname, "r") as zf:
                    zf.extractall(target_dir)
                alz_files = list(target_dir.rglob("*.alz"))
            for alz in alz_files:
                print(f"[unalz] {alz.name} -> {target_dir}", flush=True)
                n_ext = extract_alz(alz, target_dir)
                print(f"[unalz] extracted {n_ext} files from {alz.name}", flush=True)
        gnt_cnt = len(list(target_dir.rglob("*.gnt")))
        print(f"[verified] {sub}: {gnt_cnt} .gnt files", flush=True)

    manifest = build_hwdb11_five_way_split(
        args.out_dir / "trn",
        args.out_dir / "tst",
        archive_sha256=sha_map,
    )
    m_path = args.processed_dir / "hwdb11_five_way_split.json"
    manifest.save_json(m_path)
    print(
        "[manifest] saved",
        m_path,
        {k: len(v) for k, v in manifest.splits.items()},
        flush=True,
    )

    if not args.skip_pack:
        # First pack gen_train to lock exact shared top-K character vocabulary across ALL splits.
        gt_path = pack_hwdb_split_shard(
            manifest,
            "gen_train",
            args.processed_dir / f"gen_train_{args.poc_chars}c.npz",
            max_chars_vocab=args.poc_chars,
        )
        import numpy as np

        vocab = np.load(gt_path, allow_pickle=True)["chars"].tolist()
        print(f"[packed] gen_train -> {gt_path} ({len(vocab)} chars)", flush=True)
        for sp in ("gen_dev", "judge_train", "judge_calib"):
            sp_path = pack_hwdb_split_shard(
                manifest,
                sp,
                args.processed_dir / f"{sp}_{args.poc_chars}c.npz",
                allowed_chars=vocab,
            )
            print(f"[packed] {sp} -> {sp_path}", flush=True)

    (args.out_dir / ".ready").write_text("ok\n", encoding="utf-8")
    print("[ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
