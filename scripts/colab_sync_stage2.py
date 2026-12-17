"""Fast parallel 20 MB chunked uploader & SHA256 verifier for Colab A100 Stage 2 training."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import time


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_colab(
    config_path: str,
    session: str,
    subcmd: str,
    *args: str,
    stdin_text: str | None = None,
    timeout: int = 180,
    retries: int = 4,
) -> str:
    env = dict(os.environ)
    env["COLAB_CLI_REQUEST_TIMEOUT"] = str(timeout)
    cmd = ["colab", "--config", config_path, subcmd, "-s", session, *args]
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            res = subprocess.run(cmd, input=stdin_text, capture_output=True, text=True, env=env, timeout=timeout + 30)
            if res.returncode == 0:
                return res.stdout
            last_err = f"colab cmd failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr}\n{res.stdout}"
        except subprocess.TimeoutExpired as exc:
            last_err = f"colab cmd timed out after {timeout + 30}s: {' '.join(cmd)} ({exc})"
        if attempt < retries:
            time.sleep(4 * attempt)
    raise RuntimeError(last_err)


def upload_file_chunked(
    config_path: str,
    session: str,
    local_path: Path,
    remote_path: str,
    *,
    chunk_mb: int = 20,
    workers: int = 3,
    retries: int = 4,
) -> None:
    t0 = time.time()
    size_mb = local_path.stat().st_size / 1e6
    local_sha = sha256_file(local_path)

    # Fast skip if remote file already matches exact SHA256!
    check_code = (
        f"import hashlib, pathlib; p=pathlib.Path({remote_path!r}); "
        "print(hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else 'MISSING')\n"
    )
    remote_sha = run_colab(config_path, session, "exec", "--timeout", "60", stdin_text=check_code, timeout=90).strip().splitlines()[-1]
    if remote_sha == local_sha:
        print(f"[skip] {local_path.name} ({size_mb:.1f} MB) already verified on Colab", flush=True)
        return

    remote_dir = str(Path(remote_path).parent)
    run_colab(config_path, session, "exec", stdin_text=f"import pathlib; pathlib.Path({remote_dir!r}).mkdir(parents=True, exist_ok=True)\n", timeout=45)

    if size_mb <= chunk_mb:
        for attempt in range(1, retries + 1):
            try:
                run_colab(config_path, session, "upload", str(local_path), remote_path, timeout=180)
                break
            except Exception as exc:
                if attempt == retries:
                    raise
                print(f"[retry {attempt}] {local_path.name}: {exc}", flush=True)
                time.sleep(3)
    else:
        chunk_bytes = chunk_mb * 1024 * 1024
        with tempfile.TemporaryDirectory() as td:
            parts: list[tuple[Path, str]] = []
            with local_path.open("rb") as f:
                idx = 0
                while True:
                    buf = f.read(chunk_bytes)
                    if not buf:
                        break
                    part_local = Path(td) / f"{local_path.name}.part{idx:03d}"
                    part_local.write_bytes(buf)
                    parts.append((part_local, f"/content/.chunks/{part_local.name}"))
                    idx += 1

            run_colab(config_path, session, "exec", stdin_text="import pathlib; pathlib.Path('/content/.chunks').mkdir(parents=True, exist_ok=True)\n", timeout=45)

            done_cnt = [0]

            def _put_part(item: tuple[Path, str]) -> None:
                pl, pr = item
                for attempt in range(1, retries + 1):
                    try:
                        run_colab(config_path, session, "upload", str(pl), pr, timeout=180)
                        done_cnt[0] += 1
                        if done_cnt[0] % 4 == 0 or done_cnt[0] == len(parts):
                            print(f"  [{local_path.name}] chunks {done_cnt[0]}/{len(parts)} uploaded", flush=True)
                        return
                    except Exception as exc:
                        if attempt == retries:
                            raise
                        time.sleep(2 * attempt)

            with ThreadPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_put_part, parts))

            part_names = [pr for _, pr in parts]
            join_code = (
                "import hashlib, pathlib\n"
                f"parts = {part_names!r}\n"
                f"out = pathlib.Path({remote_path!r})\n"
                "out.parent.mkdir(parents=True, exist_ok=True)\n"
                "h = hashlib.sha256()\n"
                "with out.open('wb') as wf:\n"
                "    for pr in parts:\n"
                "        p = pathlib.Path(pr)\n"
                "        b = p.read_bytes()\n"
                "        wf.write(b); h.update(b); p.unlink(missing_ok=True)\n"
                "print('SHA=' + h.hexdigest())\n"
            )
            out_s = run_colab(config_path, session, "exec", "--timeout", "120", stdin_text=join_code, timeout=150)
            got_sha = [ln.split("SHA=", 1)[1].strip() for ln in out_s.splitlines() if "SHA=" in ln][-1]
            if got_sha != local_sha:
                raise RuntimeError(f"SHA256 mismatch for {local_path.name}: local={local_sha} remote={got_sha}")

    if size_mb <= chunk_mb:
        got_sha = run_colab(config_path, session, "exec", "--timeout", "60", stdin_text=check_code, timeout=90).strip().splitlines()[-1]
        if got_sha != local_sha:
            raise RuntimeError(f"SHA256 mismatch for {local_path.name}: local={local_sha} remote={got_sha}")

    dt = time.time() - t0
    print(f"[ok] {local_path.name} ({size_mb:.1f} MB) synced & SHA256 verified in {dt:.1f}s ({size_mb/max(dt,0.1):.1f} MB/s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--session", required=True)
    ap.add_argument("--files", nargs="+", required=True, help="Pairs local_path=remote_path")
    ap.add_argument("--chunk-mb", type=int, default=20)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    for spec in args.files:
        lp, rp = spec.split("=", 1)
        upload_file_chunked(args.config, args.session, Path(lp), rp, chunk_mb=args.chunk_mb, workers=args.workers)


if __name__ == "__main__":
    main()
