#!/usr/bin/env python3
"""Safe, idempotent Colab Pro+ GPU & storage orchestrator for OpenWriting.

Wraps ``/home/dianrobot/.local/bin/colab`` with explicit ``-s <session>`` targeting,
protected-session safety guards (never disrupts active user sessions such as
``nat-a100-a100-1213-215258`` or ``nat-l4``), Jupyter kernel keepalive integration,
Google Drive mount checks, and resumable 15-minute SHA256-verified checkpoint syncing.

Subcommands:
- ``status``      : Read-only inspection of active Colab sessions & compute units.
- ``sync``        : Sync lightweight repo source to a target session.
- ``setup``       : Mount Drive + create NVMe/Drive directories + check GPU/PyTorch.
- ``run``         : Execute a remote command/script with optional keepalive + 15-min
                    checkpoint sync to Google Drive.
- ``verify-sync`` : Run a local or remote self-test of atomic SHA256 checkpoint syncing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.data.manifests import COLAB_NVME_DIRS, DRIVE_DIRS, compute_sha256  # noqa: E402

DEFAULT_COLAB_BIN = Path(os.environ.get("COLAB_BIN", "/home/dianrobot/.local/bin/colab"))
DEFAULT_KEEPALIVE_SCRIPT = Path(
    "/home/dianrobot/.gemini/config/skills/colab-gpu-grabber/scripts/keepalive_colab_kernel.sh"
)
DEFAULT_PROTECTED_SESSIONS: frozenset[str] = frozenset(
    os.environ.get(
        "OPENWRITING_PROTECTED_SESSIONS",
        "nat-a100-a100-1213-215258 nat-l4",
    ).split()
)
DEFAULT_CHECKPOINT_SYNC_INTERVAL_SEC = 900  # 15 minutes


@dataclass
class ColabSessionInfo:
    name: str
    endpoint: str
    hardware: str
    shape: str
    variant: str
    protected: bool = False


@dataclass
class ColabClusterStatus:
    sessions: list[ColabSessionInfo] = field(default_factory=list)
    compute_units_balance: float | None = None
    usage_rate_per_hr: float | None = None
    active_assignments: int | None = None
    occupied_gpus: list[str] = field(default_factory=list)
    raw_sessions_output: str = ""
    raw_usage_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessions": [asdict(s) for s in self.sessions],
            "compute_units_balance": self.compute_units_balance,
            "usage_rate_per_hr": self.usage_rate_per_hr,
            "active_assignments": self.active_assignments,
            "occupied_gpus": self.occupied_gpus,
        }


_SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s*\|\s*Hardware:\s*(?P<hw>[^|]+)\|\s*Shape:\s*(?P<shape>[^|]+)\|\s*Variant:\s*(?P<variant>.+)$"
)


def parse_colab_sessions_output(
    text: str,
    *,
    protected_sessions: frozenset[str] = DEFAULT_PROTECTED_SESSIONS,
) -> list[ColabSessionInfo]:
    """Parse ``colab sessions`` stdout into structured ``ColabSessionInfo`` entries."""
    out: list[ColabSessionInfo] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m = _SESSION_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name").strip()
        out.append(
            ColabSessionInfo(
                name=name,
                endpoint=m.group("endpoint").strip(),
                hardware=m.group("hw").strip().upper(),
                shape=m.group("shape").strip(),
                variant=m.group("variant").strip(),
                protected=(name in protected_sessions),
            )
        )
    return out


def parse_colab_usage_output(text: str) -> tuple[float | None, float | None, int | None]:
    """Parse ``colab usage`` stdout into ``(balance, usage_rate_hr, active_assignments)``."""
    balance: float | None = None
    rate: float | None = None
    active: int | None = None
    for line in text.splitlines():
        m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_bal:
            balance = float(m_bal.group(1))
        m_rate = re.search(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_rate:
            rate = float(m_rate.group(1))
        m_act = re.search(r"Active assignments:\s*([0-9]+)", line)
        if m_act:
            active = int(m_act.group(1))
    return balance, rate, active


def inspect_colab_status(
    colab_bin: Path = DEFAULT_COLAB_BIN,
    *,
    protected_sessions: frozenset[str] = DEFAULT_PROTECTED_SESSIONS,
) -> ColabClusterStatus:
    """Strictly read-only inspection of ``colab sessions`` and ``colab usage``."""
    sess_proc = subprocess.run(
        [str(colab_bin), "sessions"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    usage_proc = subprocess.run(
        [str(colab_bin), "usage"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    sessions = parse_colab_sessions_output(
        sess_proc.stdout, protected_sessions=protected_sessions
    )
    bal, rate, active = parse_colab_usage_output(usage_proc.stdout)
    occupied = sorted({s.hardware for s in sessions if s.hardware})
    return ColabClusterStatus(
        sessions=sessions,
        compute_units_balance=bal,
        usage_rate_per_hr=rate,
        active_assignments=active if active is not None else len(sessions),
        occupied_gpus=occupied,
        raw_sessions_output=sess_proc.stdout.strip(),
        raw_usage_output=usage_proc.stdout.strip(),
    )


def assert_session_safe(
    session: str,
    *,
    allow_existing_busy: bool = False,
    protected_sessions: frozenset[str] = DEFAULT_PROTECTED_SESSIONS,
) -> None:
    """Block accidental mutation of active user Colab sessions."""
    if not session or not session.strip():
        raise ValueError("A non-empty Colab session name (-s/--session) is required.")
    if not allow_existing_busy and session in protected_sessions:
        raise PermissionError(
            f"Refusing to run or mutate protected active user session {session!r}. "
            "Use a dedicated OpenWriting session or pass --allow-existing-busy explicitly."
        )


# ---------------------------------------------------------------------------
# Atomic Checksummed 15-Minute Checkpoint Sync Manager
# ---------------------------------------------------------------------------


@dataclass
class CheckpointSyncReport:
    job_id: str
    source_dir: str
    dest_dir: str
    synced_files: list[str] = field(default_factory=list)
    skipped_unchanged: list[str] = field(default_factory=list)
    verified_checksums: dict[str, str] = field(default_factory=dict)
    timestamp_utc: float = field(default_factory=time.time)
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sync_checkpoints_once(
    source_dir: Path,
    dest_dir: Path,
    *,
    job_id: str = "default_job",
) -> CheckpointSyncReport:
    """Atomically sync checkpoints from NVMe ``source_dir`` to Drive ``dest_dir`` with SHA256 verification."""
    src = Path(source_dir)
    dst = Path(dest_dir)
    dst.mkdir(parents=True, exist_ok=True)
    manifest_path = dst / "checkpoint_checksums.json"
    existing_hashes: dict[str, str] = {}
    if manifest_path.exists():
        try:
            existing_hashes = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing_hashes = {}

    synced: list[str] = []
    skipped: list[str] = []
    verified: dict[str, str] = dict(existing_hashes)

    if src.exists():
        for fp in sorted(src.rglob("*")):
            if not fp.is_file() or fp.name.endswith(".tmp"):
                continue
            rel = str(fp.relative_to(src))
            src_hash = compute_sha256(fp)
            target = dst / rel
            if target.exists() and existing_hashes.get(rel) == src_hash:
                if compute_sha256(target) == src_hash:
                    skipped.append(rel)
                    verified[rel] = src_hash
                    continue

            target.parent.mkdir(parents=True, exist_ok=True)
            tmp_target = target.with_suffix(target.suffix + ".tmp")
            shutil.copy2(fp, tmp_target)
            dst_hash = compute_sha256(tmp_target)
            if dst_hash != src_hash:
                tmp_target.unlink(missing_ok=True)
                raise IOError(
                    f"Checkpoint sync SHA256 mismatch for {rel}: src={src_hash}, dst={dst_hash}"
                )
            tmp_target.replace(target)
            synced.append(rel)
            verified[rel] = dst_hash

    tmp_manifest = manifest_path.with_suffix(".json.tmp")
    tmp_manifest.write_text(
        json.dumps(dict(sorted(verified.items())), indent=2) + "\n", encoding="utf-8"
    )
    tmp_manifest.replace(manifest_path)

    return CheckpointSyncReport(
        job_id=job_id,
        source_dir=str(src),
        dest_dir=str(dst),
        synced_files=synced,
        skipped_unchanged=skipped,
        verified_checksums=verified,
        passed=True,
    )


def build_remote_job_wrapper_script(
    *,
    job_id: str,
    command: str,
    sync_interval_sec: int = DEFAULT_CHECKPOINT_SYNC_INTERVAL_SEC,
    nvme_runs_dir: Path = COLAB_NVME_DIRS["runs"],
    drive_ckpt_dir: Path = DRIVE_DIRS["checkpoints"],
) -> str:
    """Build a resilient remote bash wrapper that runs a job + periodic Drive checkpoint sync."""
    run_dir = nvme_runs_dir / job_id
    src_ckpt = run_dir / "checkpoints"
    dst_ckpt = drive_ckpt_dir / job_id
    log_file = run_dir / "job.log"

    return f"""set -euo pipefail
mkdir -p {shlex.quote(str(src_ckpt))} {shlex.quote(str(dst_ckpt))}
export OPENWRITING_JOB_ID={shlex.quote(job_id)}
export OPENWRITING_RUN_DIR={shlex.quote(str(run_dir))}
export OPENWRITING_CKPT_DIR={shlex.quote(str(src_ckpt))}
export OPENWRITING_DRIVE_CKPT_DIR={shlex.quote(str(dst_ckpt))}

sync_once() {{
  python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "/content/openwriting/repo")
from scripts.colab.run_colab_job import sync_checkpoints_once
rep = sync_checkpoints_once(Path({str(src_ckpt)!r}), Path({str(dst_ckpt)!r}), job_id={job_id!r})
print(f"[ckpt-sync] synced={{len(rep.synced_files)}} skipped={{len(rep.skipped_unchanged)}}", flush=True)
PY
}}

(
  while true; do
    sleep {int(sync_interval_sec)}
    sync_once || echo "[ckpt-sync] warning: periodic sync failed" >&2
  done
) &
SYNC_PID=$!

cleanup() {{
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  sync_once || echo "[ckpt-sync] warning: final sync failed" >&2
}}
trap cleanup EXIT

cd /content/openwriting/repo
({command}) 2>&1 | tee -a {shlex.quote(str(log_file))}
"""


def build_keepalive_command(
    session: str,
    *,
    interval_sec: int = 120,
    keepalive_script: Path = DEFAULT_KEEPALIVE_SCRIPT,
    stop: bool = False,
    dry_run: bool = False,
) -> list[str]:
    """Construct the command invoking the bundled Colab kernel keepalive script."""
    cmd = [str(keepalive_script), "-s", session]
    if stop:
        cmd.append("--stop")
    else:
        cmd.extend(["--interval", str(interval_sec)])
        if dry_run:
            cmd.append("--dry-run")
    return cmd


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="OpenWriting Colab Pro+ GPU & storage job orchestrator."
    )
    p.add_argument("--colab-bin", type=Path, default=DEFAULT_COLAB_BIN)
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_status = sub.add_parser("status", help="Read-only inspection of Colab sessions & quota.")
    p_status.add_argument("--json", action="store_true")

    p_sync = sub.add_parser("sync", help="Sync local repo code to target Colab session.")
    p_sync.add_argument("-s", "--session", required=True)
    p_sync.add_argument("--dry-run", action="store_true")
    p_sync.add_argument("--allow-existing-busy", action="store_true")

    p_setup = sub.add_parser("setup", help="Mount Drive and set up NVMe/Drive dirs on session.")
    p_setup.add_argument("-s", "--session", required=True)
    p_setup.add_argument("--skip-pip", action="store_true")
    p_setup.add_argument("--dry-run", action="store_true")
    p_setup.add_argument("--allow-existing-busy", action="store_true")

    p_run = sub.add_parser("run", help="Run a command on Colab with 15-min Drive checkpoint sync.")
    p_run.add_argument("-s", "--session", required=True)
    p_run.add_argument("--job-id", required=True)
    p_run.add_argument("--command", required=True, help="Shell command to execute inside repo.")
    p_run.add_argument(
        "--sync-interval-sec",
        type=int,
        default=DEFAULT_CHECKPOINT_SYNC_INTERVAL_SEC,
        help="Checkpoint sync interval in seconds (default: 900 = 15 min).",
    )
    p_run.add_argument("--with-keepalive", action="store_true")
    p_run.add_argument("--sync-code-first", action="store_true")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--allow-existing-busy", action="store_true")

    p_ver = sub.add_parser(
        "verify-sync",
        help="Run a local self-test verifying atomic SHA256 checkpoint sync logic.",
    )
    p_ver.add_argument("--json", action="store_true")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    colab_dir = Path(__file__).resolve().parent

    if args.subcommand == "status":
        st = inspect_colab_status(args.colab_bin)
        if args.json:
            print(json.dumps(st.to_dict(), indent=2))
        else:
            print(f"Active sessions : {len(st.sessions)} (occupied GPUs: {', '.join(st.occupied_gpus) or 'none'})")
            for s in st.sessions:
                flag = " [PROTECTED]" if s.protected else ""
                print(f"  - {s.name}: {s.hardware} ({s.shape}, {s.variant}){flag}")
            print(f"Compute balance : {st.compute_units_balance} units (rate: {st.usage_rate_per_hr}/hr)")
        return 0

    if args.subcommand == "sync":
        assert_session_safe(args.session, allow_existing_busy=args.allow_existing_busy)
        cmd = [str(colab_dir / "sync_code.sh"), "-s", args.session]
        if args.dry_run:
            cmd.append("--dry-run")
        if args.allow_existing_busy:
            cmd.append("--allow-existing-busy")
        return subprocess.run(cmd, check=False).returncode

    if args.subcommand == "setup":
        assert_session_safe(args.session, allow_existing_busy=args.allow_existing_busy)
        cmd = [str(colab_dir / "setup_colab_env.sh"), "-s", args.session]
        if args.skip_pip:
            cmd.append("--skip-pip")
        if args.dry_run:
            cmd.append("--dry-run")
        if args.allow_existing_busy:
            cmd.append("--allow-existing-busy")
        return subprocess.run(cmd, check=False).returncode

    if args.subcommand == "run":
        assert_session_safe(args.session, allow_existing_busy=args.allow_existing_busy)
        wrapper = build_remote_job_wrapper_script(
            job_id=args.job_id,
            command=args.command,
            sync_interval_sec=args.sync_interval_sec,
        )
        if args.dry_run:
            plan = {
                "session": args.session,
                "job_id": args.job_id,
                "sync_interval_sec": args.sync_interval_sec,
                "with_keepalive": args.with_keepalive,
                "keepalive_cmd": build_keepalive_command(args.session, dry_run=True)
                if args.with_keepalive
                else None,
                "remote_command_preview": wrapper,
            }
            print(json.dumps(plan, indent=2))
            return 0

        if args.sync_code_first:
            rc = subprocess.run(
                [str(colab_dir / "sync_code.sh"), "-s", args.session]
                + (["--allow-existing-busy"] if args.allow_existing_busy else []),
                check=False,
            ).returncode
            if rc != 0:
                return rc

        ka_proc: subprocess.Popen[str] | None = None
        if args.with_keepalive and DEFAULT_KEEPALIVE_SCRIPT.exists():
            ka_proc = subprocess.Popen(
                build_keepalive_command(args.session),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )
        try:
            proc = subprocess.run(
                [str(args.colab_bin), "ssh", "-s", args.session, "--", wrapper],
                check=False,
            )
            return proc.returncode
        finally:
            if ka_proc is not None:
                ka_proc.terminate()
                try:
                    ka_proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    ka_proc.kill()

    if args.subcommand == "verify-sync":
        with tempfile.TemporaryDirectory(prefix="ow_ckpt_sync_test_") as td:
            src = Path(td) / "nvme_ckpts"
            dst = Path(td) / "drive_ckpts"
            src.mkdir()
            (src / "step_00100.pt").write_bytes(b"mock-checkpoint-payload-v1")
            r1 = sync_checkpoints_once(src, dst, job_id="verify_test")
            r2 = sync_checkpoints_once(src, dst, job_id="verify_test")
            ok = (
                r1.passed
                and r1.synced_files == ["step_00100.pt"]
                and r2.skipped_unchanged == ["step_00100.pt"]
                and (dst / "checkpoint_checksums.json").exists()
            )
            out = {"passed": ok, "first_sync": r1.to_dict(), "second_sync": r2.to_dict()}
            print(json.dumps(out, indent=2))
            return 0 if ok else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
