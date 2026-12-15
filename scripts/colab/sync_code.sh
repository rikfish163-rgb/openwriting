#!/usr/bin/env bash
set -euo pipefail

# Safe, idempotent code sync from local /home/dianrobot/openwriting to a Colab session.
# - Packs ONLY lightweight source code (excludes datasets, caches, .git, checkpoints).
# - Cleans up temporary /tmp tarball immediately to protect local 2-4.5 GB disk.
# - Protects existing active user Colab sessions unless --allow-existing-busy is explicitly passed.

COLAB_BIN="${COLAB_BIN:-/home/dianrobot/.local/bin/colab}"
LOCAL_REPO="${LOCAL_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
REMOTE_REPO="/content/openwriting/repo"
SESSION=""
DRY_RUN=0
ALLOW_EXISTING_BUSY=0
PROTECTED_SESSIONS="${OPENWRITING_PROTECTED_SESSIONS:-nat-a100-a100-1213-215258 nat-l4}"

usage() {
  cat <<'EOF'
Usage: sync_code.sh -s <session> [OPTIONS]

Options:
  -s, --session <name>       Target Colab session name (required)
  --remote-dir <path>        Remote repo path (default: /content/openwriting/repo)
  --local-dir <path>         Local repo path (default: repo root)
  --dry-run                  Print planned actions without touching Colab or disk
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
    --remote-dir)
      REMOTE_REPO="${2:?missing remote dir}"
      shift 2
      ;;
    --local-dir)
      LOCAL_REPO="${2:?missing local dir}"
      shift 2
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
      echo "[ERROR] Refusing to sync onto protected active user session '$SESSION'." >&2
      echo "        Use a dedicated OpenWriting session or pass --allow-existing-busy explicitly." >&2
      exit 3
    fi
  done
fi

if [[ ! -d "$LOCAL_REPO" ]]; then
  echo "[ERROR] Local repo directory not found: $LOCAL_REPO" >&2
  exit 1
fi

STAMP="$(date +%Y%m%d_%H%M%S)_$$"
LOCAL_TAR="/tmp/openwriting_code_${STAMP}.tar.gz"
REMOTE_TAR="/tmp/openwriting_code_${STAMP}.tar.gz"

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[DRY-RUN] Local repo : $LOCAL_REPO"
  echo "[DRY-RUN] Session    : $SESSION"
  echo "[DRY-RUN] Remote dir : $REMOTE_REPO"
  echo "[DRY-RUN] Would pack lightweight source archive -> $LOCAL_TAR"
  echo "[DRY-RUN] Would run  : $COLAB_BIN upload -s $SESSION $LOCAL_TAR $REMOTE_TAR"
  echo "[DRY-RUN] Would run  : $COLAB_BIN ssh -s $SESSION -- \"mkdir -p $REMOTE_REPO && tar -xzf $REMOTE_TAR -C $REMOTE_REPO && rm -f $REMOTE_TAR\""
  exit 0
fi

if [[ ! -x "$COLAB_BIN" ]]; then
  echo "[ERROR] colab binary not executable at $COLAB_BIN" >&2
  exit 1
fi

cleanup() {
  rm -f "$LOCAL_TAR"
}
trap cleanup EXIT

tar -czf "$LOCAL_TAR" \
  -C "$LOCAL_REPO" \
  --exclude='.git' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='results_archive' \
  --exclude='checkpoints' \
  --exclude='*.pyc' \
  --exclude='*.npz' \
  --exclude='*.pt' \
  --exclude='*.pth' \
  --exclude='*.ckpt' \
  --exclude='*.tgz' \
  --exclude='*.tar.gz' \
  --exclude='*.zip' \
  --exclude='*.pot' \
  --exclude='*.gnt' \
  --exclude='*.dgrl' \
  .

TAR_SIZE_BYTES="$(stat -c '%s' "$LOCAL_TAR")"
echo "[sync_code] Packed source archive: ${TAR_SIZE_BYTES} bytes"

"$COLAB_BIN" upload -s "$SESSION" "$LOCAL_TAR" "$REMOTE_TAR"
"$COLAB_BIN" ssh -s "$SESSION" -- "mkdir -p '$REMOTE_REPO' && tar -xzf '$REMOTE_TAR' -C '$REMOTE_REPO' && rm -f '$REMOTE_TAR' && ls -la '$REMOTE_REPO'"
echo "[sync_code] Synced cleanly to ${SESSION}:${REMOTE_REPO}"
