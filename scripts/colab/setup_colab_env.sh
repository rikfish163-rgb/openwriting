#!/usr/bin/env bash
set -euo pipefail

# Idempotent Colab Pro+ environment, Drive mount, and NVMe/Drive directory setup.
# - Protects existing active user sessions unless --allow-existing-busy is passed.
# - Mounts Google Drive at /content/drive and verifies write/read health.
# - Creates NVMe (/content/openwriting/{raw,processed,shards,cache,runs}) and
#   Drive (/content/drive/MyDrive/OpenWriting/{manifests,checkpoints,evaluation,approved_archives}).

COLAB_BIN="${COLAB_BIN:-/home/dianrobot/.local/bin/colab}"
SESSION=""
REMOTE_REPO="/content/openwriting/repo"
DRIVE_MOUNT="/content/drive"
DRY_RUN=0
SKIP_PIP=0
ALLOW_EXISTING_BUSY=0
PROTECTED_SESSIONS="${OPENWRITING_PROTECTED_SESSIONS:-nat-a100-a100-1213-215258 nat-l4}"

usage() {
  cat <<'EOF'
Usage: setup_colab_env.sh -s <session> [OPTIONS]

Options:
  -s, --session <name>       Target Colab session name (required)
  --remote-repo <path>       Remote repo dir (default: /content/openwriting/repo)
  --drive-mount <path>       Drive mount point (default: /content/drive)
  --skip-pip                 Skip pip dependency checks/installation
  --dry-run                  Print planned commands without modifying Colab
  --allow-existing-busy      Explicitly override protection for busy user sessions
  -h, --help                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session)
      SESSION="${2:?missing session name}"
      shift 2
      ;;
    --remote-repo)
      REMOTE_REPO="${2:?missing remote repo path}"
      shift 2
      ;;
    --drive-mount)
      DRIVE_MOUNT="${2:?missing drive mount path}"
      shift 2
      ;;
    --skip-pip)
      SKIP_PIP=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --allow-existing-busy)
      ALLOW_EXISTING_BUSY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "[ERROR] Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -z "$SESSION" ]]; then
  echo "[ERROR] -s/--session is required." >&2
  usage >&2
  exit 2
fi

if [[ "$ALLOW_EXISTING_BUSY" -ne 1 ]]; then
  for prot in $PROTECTED_SESSIONS; do
    if [[ "$SESSION" == "$prot" ]]; then
      echo "[ERROR] Refusing to mutate protected active user session '$SESSION'." >&2
      echo "        Allocate a fresh OpenWriting session or pass --allow-existing-busy explicitly." >&2
      exit 3
    fi
  done
fi

REMOTE_SETUP_CMD=$(cat <<EOF
set -euo pipefail
mkdir -p /content/openwriting/{raw,processed,shards,cache,runs,repo}
if [ -d "${DRIVE_MOUNT}/MyDrive" ]; then
  mkdir -p "${DRIVE_MOUNT}/MyDrive/OpenWriting"/{manifests,checkpoints,evaluation,approved_archives}
  PROBE="${DRIVE_MOUNT}/MyDrive/OpenWriting/manifests/.healthcheck_\$\$"
  printf 'ok %s\n' "\$(date -u +%FT%TZ)" > "\$PROBE" && rm -f "\$PROBE"
  echo "[setup] Drive mount verified: ${DRIVE_MOUNT}/MyDrive/OpenWriting"
else
  echo "[WARN] Drive MyDrive not mounted yet at ${DRIVE_MOUNT}/MyDrive"
fi
echo "[setup] Disk usage (NVMe):"
df -h /content
echo "[setup] GPU inventory:"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader 2>/dev/null || echo "No GPU detected"
python3 -c "import torch; print('[setup] PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available())" 2>/dev/null || true
EOF
)

if [[ "$SKIP_PIP" -ne 1 ]]; then
  REMOTE_SETUP_CMD="${REMOTE_SETUP_CMD}
python3 -m pip install -q --no-cache-dir scipy pillow pydantic pyyaml pypdf reportlab pytest huggingface_hub
if [ -f '${REMOTE_REPO}/pyproject.toml' ]; then
  python3 -m pip install -q --no-cache-dir --no-deps -e '${REMOTE_REPO}'
fi"
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Session    : $SESSION"
  echo "[DRY-RUN] Step 1     : $COLAB_BIN drivemount -s $SESSION $DRIVE_MOUNT"
  echo "[DRY-RUN] Step 2     : $COLAB_BIN ssh -s $SESSION -- <remote_setup_script>"
  echo "[DRY-RUN] NVMe dirs  : /content/openwriting/{raw,processed,shards,cache,runs,repo}"
  echo "[DRY-RUN] Drive dirs : ${DRIVE_MOUNT}/MyDrive/OpenWriting/{manifests,checkpoints,evaluation,approved_archives}"
  exit 0
fi

if [[ ! -x "$COLAB_BIN" ]]; then
  echo "[ERROR] colab binary not executable at $COLAB_BIN" >&2
  exit 1
fi

echo "[setup_colab_env] Mounting Google Drive on session '${SESSION}'..."
"$COLAB_BIN" drivemount -s "$SESSION" "$DRIVE_MOUNT" || echo "[WARN] drivemount returned non-zero (may already be mounted); verifying via ssh..."

echo "[setup_colab_env] Provisioning NVMe/Drive directories and Python dependencies..."
"$COLAB_BIN" ssh -s "$SESSION" -- "$REMOTE_SETUP_CMD"
echo "[setup_colab_env] Complete for session '${SESSION}'."
