#!/usr/bin/env python3
"""Resumable, SHA256-checked downloader for OpenWriting open datasets.

CRITICAL DISK SAFETY GUARD:
Local developer machine ``/`` has only ~2-4.5 GB free. By default this script
writes to Colab NVMe (``/content/openwriting/raw``) and REFUSES to download to
any volume with less than ``--min-free-gb`` free space (default 10.0 GB) or
under ``/home/`` unless ``--allow-local-small-disk`` is explicitly passed.

Supported open datasets:
- ``mathwriting``      : Google Research MathWriting (2.9 GB .tgz)
- ``makemeahanzi``     : skishore/makemeahanzi graphics.txt & dictionary.txt
- ``casia_hwdb2_line`` : Hugging Face Teklia/CASIA-HWDB2-line
- ``diffink_assets``   : DiffInk public GitHub archive
- ``casia_olhwdb``     : NLPR CASIA-OLHWDB 1.0/1.1 .pot zips (+ mirror override)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# Ensure repo root is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.data.manifests import (  # noqa: E402
    COLAB_NVME_DIRS,
    DRIVE_DIRS,
    OPEN_DATASET_REGISTRY,
    compute_sha256,
)


@dataclass
class DownloadResult:
    dataset: str
    url: str
    dest_path: str
    status: str  # "downloaded" | "resumed" | "cached_verified" | "dry_run" | "failed"
    bytes_on_disk: int = 0
    sha256: str = ""
    expected_sha256: str = ""
    error: str = ""


def check_disk_safety(
    target_dir: Path,
    *,
    min_free_gb: float = 10.0,
    allow_local_small_disk: bool = False,
) -> tuple[bool, float, str]:
    """Ensure large dataset downloads never exhaust the constrained local disk."""
    resolved = target_dir.resolve()
    probe = resolved
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / (1024.0 ** 3)

    if not allow_local_small_disk:
        if str(resolved).startswith("/home/"):
            return (
                False,
                free_gb,
                f"Refusing to download datasets into local home path {resolved} "
                f"(free={free_gb:.2f} GB). Target Colab NVMe (/content/openwriting/raw) "
                "or pass --allow-local-small-disk for tiny test files only.",
            )
        if free_gb < min_free_gb:
            return (
                False,
                free_gb,
                f"Insufficient free disk space at {probe}: {free_gb:.2f} GB < {min_free_gb:.2f} GB required.",
            )
    return True, free_gb, f"Disk check OK ({free_gb:.2f} GB free at {probe})."


def load_checksums(checksums_file: Path | None) -> dict[str, str]:
    if checksums_file is None or not checksums_file.exists():
        return {}
    return json.loads(checksums_file.read_text(encoding="utf-8"))


def save_checksums(checksums_file: Path, checksums: Mapping[str, str]) -> None:
    checksums_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = checksums_file.with_suffix(checksums_file.suffix + ".tmp")
    tmp.write_text(json.dumps(dict(sorted(checksums.items())), indent=2) + "\n", encoding="utf-8")
    tmp.replace(checksums_file)


def download_file_resumable(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str | None = None,
    timeout_sec: float = 60.0,
    chunk_size: int = 1024 * 1024,
    dry_run: bool = False,
) -> DownloadResult:
    """Download ``url`` to ``dest_path`` with HTTP Range resume and SHA256 verification."""
    dataset_label = dest_path.parent.name
    if dry_run:
        return DownloadResult(
            dataset=dataset_label,
            url=url,
            dest_path=str(dest_path),
            status="dry_run",
            expected_sha256=expected_sha256 or "",
        )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        actual = compute_sha256(dest_path)
        if not expected_sha256 or actual.lower() == expected_sha256.lower():
            return DownloadResult(
                dataset=dataset_label,
                url=url,
                dest_path=str(dest_path),
                status="cached_verified",
                bytes_on_disk=dest_path.stat().st_size,
                sha256=actual,
                expected_sha256=expected_sha256 or "",
            )
        # Checksum mismatch on existing complete file -> re-download cleanly
        dest_path.unlink()

    part_path = dest_path.with_suffix(dest_path.suffix + ".part")
    existing_bytes = part_path.stat().st_size if part_path.exists() else 0
    headers = {"User-Agent": "OpenWriting-DatasetDownloader/1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            status_code = getattr(resp, "status", 200)
            if status_code == 206 and existing_bytes > 0:
                mode = "ab"
                resumed = True
            else:
                mode = "wb"
                existing_bytes = 0
                resumed = False

            with part_path.open(mode) as fh:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    fh.write(chunk)
    except urllib.error.HTTPError as exc:
        # HTTP 416 may mean .part is already complete
        if exc.code == 416 and part_path.exists():
            resumed = True
        else:
            return DownloadResult(
                dataset=dataset_label,
                url=url,
                dest_path=str(dest_path),
                status="failed",
                error=f"HTTP {exc.code}: {exc.reason}",
            )
    except Exception as exc:
        return DownloadResult(
            dataset=dataset_label,
            url=url,
            dest_path=str(dest_path),
            status="failed",
            error=str(exc),
        )

    actual_sha = compute_sha256(part_path)
    if expected_sha256 and actual_sha.lower() != expected_sha256.lower():
        part_path.unlink(missing_ok=True)
        return DownloadResult(
            dataset=dataset_label,
            url=url,
            dest_path=str(dest_path),
            status="failed",
            sha256=actual_sha,
            expected_sha256=expected_sha256,
            error=f"SHA256 mismatch: expected {expected_sha256}, got {actual_sha}",
        )

    part_path.replace(dest_path)
    return DownloadResult(
        dataset=dataset_label,
        url=url,
        dest_path=str(dest_path),
        status="resumed" if resumed else "downloaded",
        bytes_on_disk=dest_path.stat().st_size,
        sha256=actual_sha,
        expected_sha256=expected_sha256 or "",
    )


def download_hf_dataset(
    repo_id: str,
    dest_dir: Path,
    *,
    dry_run: bool = False,
) -> DownloadResult:
    """Download a Hugging Face dataset snapshot (e.g. ``Teklia/CASIA-HWDB2-line``)."""
    url = f"hf://datasets/{repo_id}"
    if dry_run:
        return DownloadResult(
            dataset=dest_dir.name,
            url=url,
            dest_path=str(dest_dir),
            status="dry_run",
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return DownloadResult(
            dataset=dest_dir.name,
            url=url,
            dest_path=str(dest_dir),
            status="failed",
            error=(
                "huggingface_hub is not installed in this Python environment. "
                "Install it on Colab via `pip install huggingface_hub`."
            ),
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    local_path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest_dir),
        resume_download=True,
    )
    # Hash sorted file list + sizes as snapshot fingerprint
    h = hashlib.sha256()
    total_bytes = 0
    for fp in sorted(Path(local_path).rglob("*")):
        if fp.is_file():
            sz = fp.stat().st_size
            total_bytes += sz
            h.update(f"{fp.relative_to(local_path)}:{sz}\n".encode("utf-8"))
    return DownloadResult(
        dataset=dest_dir.name,
        url=url,
        dest_path=str(dest_dir),
        status="downloaded",
        bytes_on_disk=total_bytes,
        sha256=h.hexdigest(),
    )


def plan_dataset_downloads(
    datasets: Sequence[str],
    root_dir: Path,
    *,
    mirror_overrides: Mapping[str, Sequence[str]] | None = None,
) -> list[tuple[str, str, Path]]:
    """Build deterministic list of ``(dataset_name, url, dest_path)`` entries."""
    plan: list[tuple[str, str, Path]] = []
    overrides = mirror_overrides or {}
    for name in datasets:
        if name not in OPEN_DATASET_REGISTRY:
            raise KeyError(
                f"Unknown open dataset {name!r}. Available: {sorted(OPEN_DATASET_REGISTRY)}"
            )
        spec = OPEN_DATASET_REGISTRY[name]
        urls = overrides.get(name, spec.urls)
        ds_dir = root_dir / name
        for url in urls:
            if url.startswith("hf://datasets/"):
                plan.append((name, url, ds_dir))
            else:
                fname = Path(url.split("?", 1)[0]).name or f"{name}.bin"
                plan.append((name, url, ds_dir / fname))
    return plan


def run_downloads(
    datasets: Sequence[str],
    root_dir: Path,
    *,
    checksums_file: Path | None = None,
    mirror_overrides: Mapping[str, Sequence[str]] | None = None,
    min_free_gb: float = 10.0,
    allow_local_small_disk: bool = False,
    dry_run: bool = False,
    verify_only: bool = False,
) -> list[DownloadResult]:
    """Execute or dry-run resumable, SHA256-verified dataset downloads."""
    if not dry_run and not verify_only:
        ok, _, msg = check_disk_safety(
            root_dir,
            min_free_gb=min_free_gb,
            allow_local_small_disk=allow_local_small_disk,
        )
        if not ok:
            raise RuntimeError(msg)

    checksums = load_checksums(checksums_file)
    plan = plan_dataset_downloads(datasets, root_dir, mirror_overrides=mirror_overrides)
    results: list[DownloadResult] = []
    checksums_updated = False

    for ds_name, url, dest in plan:
        key = f"{ds_name}/{dest.name}"
        expected = checksums.get(key) or OPEN_DATASET_REGISTRY[ds_name].sha256.get(dest.name)

        if verify_only:
            if not dest.exists():
                results.append(
                    DownloadResult(ds_name, url, str(dest), "failed", error="File missing")
                )
            elif dest.is_dir():
                results.append(
                    DownloadResult(ds_name, url, str(dest), "cached_verified")
                )
            else:
                actual = compute_sha256(dest)
                if expected and actual.lower() != expected.lower():
                    results.append(
                        DownloadResult(
                            ds_name,
                            url,
                            str(dest),
                            "failed",
                            bytes_on_disk=dest.stat().st_size,
                            sha256=actual,
                            expected_sha256=expected,
                            error="SHA256 mismatch",
                        )
                    )
                else:
                    results.append(
                        DownloadResult(
                            ds_name,
                            url,
                            str(dest),
                            "cached_verified",
                            bytes_on_disk=dest.stat().st_size,
                            sha256=actual,
                            expected_sha256=expected or "",
                        )
                    )
            continue

        if url.startswith("hf://datasets/"):
            repo_id = url[len("hf://datasets/") :]
            res = download_hf_dataset(repo_id, dest, dry_run=dry_run)
        else:
            res = download_file_resumable(
                url,
                dest,
                expected_sha256=expected,
                dry_run=dry_run,
            )

        if res.sha256 and checksums_file is not None and not dry_run:
            if key not in checksums:
                checksums[key] = res.sha256
                checksums_updated = True
        results.append(res)

    if checksums_updated and checksums_file is not None:
        save_checksums(checksums_file, checksums)
    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Resumable SHA256-checked open dataset downloader (Colab NVMe default)."
    )
    p.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        help=f"Dataset(s) to fetch or 'all'. Choices: {sorted(OPEN_DATASET_REGISTRY)}",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=COLAB_NVME_DIRS["raw"],
        help="Destination raw data root (default: /content/openwriting/raw).",
    )
    p.add_argument(
        "--checksums-file",
        type=Path,
        default=DRIVE_DIRS["manifests"] / "open_dataset_checksums.json",
        help="JSON file recording/verifying SHA256 checksums.",
    )
    p.add_argument(
        "--mirror",
        action="append",
        default=[],
        help="Override URL for a dataset as NAME=URL (repeatable, e.g. casia_olhwdb=https://...).",
    )
    p.add_argument("--min-free-gb", type=float, default=10.0)
    p.add_argument("--allow-local-small-disk", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--list", action="store_true", help="List registered open datasets and exit.")
    p.add_argument("--json", action="store_true", help="Print results as JSON.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    if args.list:
        summary = {
            name: {
                "expected_size_gb": spec.expected_size_gb,
                "modality": spec.modality,
                "has_measured_timing": spec.has_measured_timing,
                "urls": list(spec.urls),
                "notes": spec.notes,
            }
            for name, spec in OPEN_DATASET_REGISTRY.items()
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    selected = (
        list(OPEN_DATASET_REGISTRY.keys())
        if "all" in args.dataset
        else list(args.dataset)
    )
    mirrors: dict[str, list[str]] = {}
    for item in args.mirror:
        if "=" not in item:
            raise ValueError(f"--mirror expects NAME=URL, got {item!r}")
        k, v = item.split("=", 1)
        mirrors.setdefault(k.strip(), []).append(v.strip())

    results = run_downloads(
        datasets=selected,
        root_dir=args.root,
        checksums_file=None if args.dry_run else args.checksums_file,
        mirror_overrides=mirrors,
        min_free_gb=args.min_free_gb,
        allow_local_small_disk=args.allow_local_small_disk,
        dry_run=args.dry_run,
        verify_only=args.verify_only,
    )

    payload = [r.__dict__ for r in results]
    if args.json:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        for r in results:
            print(f"[{r.status:15s}] {r.dataset:18s} -> {r.dest_path} ({r.bytes_on_disk} B) {r.error}")

    return 0 if all(r.status != "failed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
