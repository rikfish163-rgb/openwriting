#!/usr/bin/env python3
"""Zero-Dependency Local 5-Minute Human Pairwise A/B Preference Studio (`--port 7861`).

Provides:
  1. ``--build-pairs`` CLI helper that builds a diverse ``pairs_manifest.json`` from
     a user reference photo + directories of SFT/route outputs, real human lines, and
     hard-prompted / regular AI images (60-100 crisp A/B pairs ready in seconds).
  2. Local ``ThreadingHTTPServer`` + zero-CDN HTML5 UI capturing BOTH locked axes:
     - **Primary Axis (`weight = 0.65`) — `human_aesthetic_choice`**:
       `"A" | "B" | "both_ugly" | "both_ai" | "tie"` (shortcuts `1 / 2 / 3 / 4 / 0`)
     - **Secondary Axis (`weight = 0.35`) — `writer_style_choice`**:
       `"A" | "B" | "tie"` (shortcuts `Q / W / E`, plus `Enter` submit & `Z` undo)
  3. Atomic persistence to ``human_preferences.jsonl`` after every click, with full
     resume support across restarts and strict manifest-allowlisted image serving.

Usage:
  # 1. Auto-build 80 diverse A/B pairs into a manifest JSON:
  python scripts/label_preferences_ui.py --build-pairs \\
      --reference-photo /path/to/user_photo.jpg \\
      --sft-dir /path/to/sft_samples \\
      --real-dir /path/to/real_samples \\
      --ai-dir /path/to/hard_ai_eval \\
      --pairs-manifest /tmp/pairs_manifest.json --num-pairs 80

  # 2. Launch 5-minute local A/B labeling studio:
  python scripts/label_preferences_ui.py \\
      --pairs-manifest /tmp/pairs_manifest.json \\
      --output-jsonl /tmp/human_preferences.jsonl --port 7861
"""

from __future__ import annotations

import argparse
import html
import json
import mimetypes
import os
import random
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence

VALID_HUMAN_AESTHETIC_CHOICES: tuple[str, ...] = ("A", "B", "both_ugly", "both_ai", "tie")
VALID_WRITER_STYLE_CHOICES: tuple[str, ...] = ("A", "B", "tie")
IMAGE_EXTS: set[str] = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# 1. Auto-Builder for Diverse A/B Pairs Manifest
# ---------------------------------------------------------------------------


def _list_images(dir_or_files: Sequence[str | Path] | str | Path | None) -> list[Path]:
    if dir_or_files is None:
        return []
    items = [dir_or_files] if isinstance(dir_or_files, (str, Path)) else list(dir_or_files)
    out: list[Path] = []
    for raw in items:
        p = Path(raw)
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            out.append(p.resolve())
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in IMAGE_EXTS:
                    out.append(child.resolve())
    return out


def build_pairs_manifest(
    *,
    reference_photo: str | Path,
    sft_dir: str | Path | None = None,
    real_dir: str | Path | None = None,
    ai_dir: str | Path | None = None,
    out_path: str | Path,
    num_pairs: int = 80,
    writer_id: str = "user_reference",
    seed: int = 42,
) -> dict[str, Any]:
    """Build a diverse, randomized A/B pairs manifest JSON across SFT, Real, and AI pools."""
    rng = random.Random(seed)
    ref_p = Path(reference_photo).resolve()
    sft_imgs = _list_images(sft_dir)
    real_imgs = _list_images(real_dir)
    ai_imgs = _list_images(ai_dir)

    candidates: list[tuple[Path, Path, str, str, str]] = []
    # (path_a, path_b, source_a, source_b, category)

    # Contrast 1: SFT vs SFT (within-model / cross-route quality & style differences)
    for i in range(len(sft_imgs)):
        for j in range(i + 1, len(sft_imgs)):
            candidates.append((sft_imgs[i], sft_imgs[j], "sft", "sft", "sft_vs_sft"))

    # Contrast 2: SFT vs Hard-Prompted / Frontier AI
    for s in sft_imgs:
        for a in ai_imgs:
            candidates.append((s, a, "sft", "hard_ai", "sft_vs_ai"))

    # Contrast 3: Real Human vs SFT
    for r in real_imgs:
        for s in sft_imgs:
            candidates.append((r, s, "real", "sft", "real_vs_sft"))

    # Contrast 4: Real Human vs Hard-Prompted / Frontier AI
    for r in real_imgs:
        for a in ai_imgs:
            candidates.append((r, a, "real", "hard_ai", "real_vs_ai"))

    # Contrast 5: AI vs AI (so user can flag both_ai!)
    for i in range(len(ai_imgs)):
        for j in range(i + 1, len(ai_imgs)):
            candidates.append((ai_imgs[i], ai_imgs[j], "hard_ai", "hard_ai", "ai_vs_ai"))

    # Group by category for balanced sampling across contrasts
    by_cat: dict[str, list[tuple[Path, Path, str, str, str]]] = {}
    for c in candidates:
        by_cat.setdefault(c[4], []).append(c)
    for lst in by_cat.values():
        rng.shuffle(lst)

    selected: list[tuple[Path, Path, str, str, str]] = []
    cats = sorted(by_cat.keys())
    cursor = {cat: 0 for cat in cats}
    while len(selected) < num_pairs and cats:
        progressed = False
        for cat in list(cats):
            if len(selected) >= num_pairs:
                break
            idx = cursor[cat]
            if idx < len(by_cat[cat]):
                selected.append(by_cat[cat][idx])
                cursor[cat] = idx + 1
                progressed = True
        if not progressed:
            break

    rng.shuffle(selected)
    pairs: list[dict[str, Any]] = []
    for idx, (pa, pb, sa, sb, cat) in enumerate(selected):
        # Randomly flip A/B presentation order to eliminate left/right position bias
        if rng.random() < 0.5:
            pa, pb = pb, pa
            sa, sb = sb, sa
        pairs.append(
            {
                "pair_id": f"pair_{idx + 1:04d}",
                "writer_id": writer_id,
                "category": cat,
                "reference_image": str(ref_p),
                "image_a": str(pa),
                "image_b": str(pb),
                "source_a": sa,
                "source_b": sb,
            }
        )

    manifest = {
        "schema_version": "openwriting.preference_pairs.v1",
        "axes": {
            "human_aesthetic_choice": {
                "weight": 0.65,
                "options": list(VALID_HUMAN_AESTHETIC_CHOICES),
            },
            "writer_style_choice": {
                "weight": 0.35,
                "options": list(VALID_WRITER_STYLE_CHOICES),
            },
        },
        "reference_image": str(ref_p),
        "num_pairs": len(pairs),
        "pairs": pairs,
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(dest)
    return manifest


# ---------------------------------------------------------------------------
# 2. Thread-Safe Atomic Preference Store (with Resume & Undo)
# ---------------------------------------------------------------------------


class PreferenceLabelStore:
    """Loads pairs manifest + atomically persists dual-axis human clicks to JSONL."""

    def __init__(self, pairs_manifest_path: str | Path, output_jsonl_path: str | Path) -> None:
        self.manifest_path = Path(pairs_manifest_path)
        self.output_jsonl_path = Path(output_jsonl_path)
        self.output_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.pairs: list[dict[str, Any]] = list(raw.get("pairs", []))
        self.pair_by_id: dict[str, dict[str, Any]] = {str(p["pair_id"]): p for p in self.pairs}

        # Strict allowlist of image files served via /api/image
        self.allowed_images: set[str] = set()
        if raw.get("reference_image"):
            self.allowed_images.add(str(Path(str(raw["reference_image"])).resolve()))
        for p in self.pairs:
            for k in ("reference_image", "image_a", "image_b"):
                if p.get(k):
                    self.allowed_images.add(str(Path(str(p[k])).resolve()))

        self.records: list[dict[str, Any]] = []
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.output_jsonl_path.is_file():
            return
        loaded: list[dict[str, Any]] = []
        for raw_line in self.output_jsonl_path.read_text(encoding="utf-8").splitlines():
            s = raw_line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                if isinstance(rec, Mapping) and rec.get("pair_id"):
                    loaded.append(dict(rec))
            except Exception:
                continue
        self.records = loaded

    def _flush_atomic(self) -> None:
        tmp = self.output_jsonl_path.with_suffix(self.output_jsonl_path.suffix + ".tmp")
        content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.records)
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, self.output_jsonl_path)

    def get_state(self) -> dict[str, Any]:
        with self._lock:
            labeled_ids = {str(r["pair_id"]) for r in self.records}
            next_pair: dict[str, Any] | None = None
            next_index = len(self.pairs)
            for idx, p in enumerate(self.pairs):
                if str(p["pair_id"]) not in labeled_ids:
                    next_pair = p
                    next_index = idx
                    break
            return {
                "total_pairs": len(self.pairs),
                "labeled_count": len(labeled_ids),
                "remaining_count": max(0, len(self.pairs) - len(labeled_ids)),
                "next_index": next_index,
                "next_pair": next_pair,
                "last_pair_id": str(self.records[-1]["pair_id"]) if self.records else None,
                "output_jsonl": str(self.output_jsonl_path),
            }

    def record_label(
        self,
        *,
        pair_id: str,
        human_aesthetic_choice: str,
        writer_style_choice: str,
        notes: str = "",
        elapsed_ms: float | None = None,
    ) -> dict[str, Any]:
        if pair_id not in self.pair_by_id:
            raise ValueError(f"Unknown pair_id: {pair_id!r}")
        if human_aesthetic_choice not in VALID_HUMAN_AESTHETIC_CHOICES:
            raise ValueError(
                f"Invalid human_aesthetic_choice {human_aesthetic_choice!r}; "
                f"expected one of {VALID_HUMAN_AESTHETIC_CHOICES}"
            )
        if writer_style_choice not in VALID_WRITER_STYLE_CHOICES:
            raise ValueError(
                f"Invalid writer_style_choice {writer_style_choice!r}; "
                f"expected one of {VALID_WRITER_STYLE_CHOICES}"
            )

        pair = self.pair_by_id[pair_id]
        entry = {
            "pair_id": pair_id,
            "writer_id": pair.get("writer_id", "user_reference"),
            "category": pair.get("category", "unknown"),
            "reference_image": pair.get("reference_image"),
            "image_a": pair.get("image_a"),
            "image_b": pair.get("image_b"),
            "source_a": pair.get("source_a"),
            "source_b": pair.get("source_b"),
            "human_aesthetic_choice": human_aesthetic_choice,
            "writer_style_choice": writer_style_choice,
            "w_human": 0.65,
            "w_style": 0.35,
            "notes": str(notes or ""),
            "elapsed_ms": None if elapsed_ms is None else round(float(elapsed_ms), 1),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self._lock:
            # Replace existing entry for same pair_id if re-labeled, else append
            self.records = [r for r in self.records if str(r.get("pair_id")) != pair_id]
            self.records.append(entry)
            self._flush_atomic()
        return entry

    def undo_last(self) -> dict[str, Any] | None:
        with self._lock:
            if not self.records:
                return None
            removed = self.records.pop()
            self._flush_atomic()
            return removed

    def is_image_allowed(self, img_path: str | Path) -> Path | None:
        try:
            resolved = Path(img_path).resolve()
        except Exception:
            return None
        if str(resolved) in self.allowed_images and resolved.is_file():
            return resolved
        return None


# ---------------------------------------------------------------------------
# 3. Zero-CDN HTML5 5-Minute Labeling UI & HTTP Server
# ---------------------------------------------------------------------------


def build_labeling_html() -> str:
    """Return a clean, ultra-fast keyboard-driven HTML5 A/B Preference Studio."""
    return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>OpenWriting Phase 4 — 5-Minute Human A/B Preference Studio</title>
<style>
  :root {
    --bg: #f6f4ef; --card: #ffffff; --ink: #171c26; --muted: #5a6475;
    --border: #ddd7cb; --accent: #1d4ed8; --ok: #15803d; --warn: #b45309; --bad: #b91c1c;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, "Noto Sans CJK SC", sans-serif; background: var(--bg); color: var(--ink); }
  header { background: #111827; color: #f8fafc; padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  header h1 { margin: 0; font-size: 17px; }
  .progress-wrap { display: flex; align-items: center; gap: 12px; font-size: 13px; }
  .bar { width: 180px; height: 9px; background: #334155; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; background: #22c55e; width: 0%; transition: width 0.2s; }
  .container { max-width: 1400px; margin: 14px auto; padding: 0 16px 28px; }
  .ref-card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; margin-bottom: 12px; display: flex; align-items: center; gap: 16px; }
  .ref-card img { max-height: 115px; max-width: 520px; border: 1px solid var(--border); border-radius: 4px; background: #fff; }
  .ref-meta { font-size: 13px; color: var(--muted); }
  .ab-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-bottom: 14px; }
  @media (max-width: 900px) { .ab-grid { grid-template-columns: 1fr; } }
  .panel { background: var(--card); border: 2px solid var(--border); border-radius: 10px; padding: 12px; display: flex; flex-direction: column; gap: 8px; }
  .panel.selected-a, .panel.selected-b { border-color: var(--accent); box-shadow: 0 0 0 2px rgba(29,78,216,0.18); }
  .panel-hdr { display: flex; justify-content: space-between; align-items: center; font-weight: 700; font-size: 15px; }
  .panel img { width: 100%; max-height: 360px; object-fit: contain; background: #faf9f6; border: 1px solid #e5e1d8; border-radius: 6px; }
  .controls { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; display: grid; gap: 12px; }
  .axis-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
  .axis-title { font-size: 13px; font-weight: 700; min-width: 220px; }
  .btn { padding: 8px 14px; border: 1px solid #cbd5e1; border-radius: 7px; background: #fff; color: var(--ink); font-size: 13px; font-weight: 600; cursor: pointer; }
  .btn:hover { background: #f1f5f9; }
  .btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .btn.bad.active { background: var(--bad); border-color: var(--bad); color: #fff; }
  .btn.submit { background: var(--ok); color: #fff; border-color: var(--ok); padding: 9px 22px; font-size: 14px; }
  .btn.submit:disabled { opacity: 0.45; cursor: not-allowed; }
  .kbd { display: inline-block; padding: 1px 5px; font-size: 11px; border-radius: 4px; background: rgba(0,0,0,0.08); margin-right: 4px; font-family: monospace; }
  .btn.active .kbd { background: rgba(255,255,255,0.22); }
  .footer-row { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding-top: 6px; border-top: 1px solid var(--border); }
  .done-box { background: #dcfce7; border: 1px solid #86efac; color: #14532d; padding: 28px; border-radius: 12px; text-align: center; font-size: 18px; font-weight: 700; display: none; }
</style>
</head>
<body>
<header>
  <h1>OpenWriting Phase 4 — Pairwise A/B Preference Studio</h1>
  <div class="progress-wrap">
    <span id="pairLabel">Loading...</span>
    <div class="bar"><div class="bar-fill" id="barFill"></div></div>
    <span id="countText">0 / 0</span>
    <button class="btn" id="undoBtn" onclick="undoLast()">Undo (Z)</button>
    <a class="btn" href="/api/export" download="human_preferences.jsonl" style="text-decoration:none;">Export JSONL</a>
  </div>
</header>

<div class="container">
  <div class="done-box" id="doneBox">
    All pairs labeled! Saved atomically to <code id="donePath"></code>.
  </div>

  <div id="workArea">
    <div class="ref-card">
      <div><strong>参考本人真迹 (Reference)</strong><div class="ref-meta" id="pairMeta"></div></div>
      <img id="refImg" alt="Reference handwriting" />
    </div>

    <div class="ab-grid">
      <div class="panel" id="panelA">
        <div class="panel-hdr"><span>Option A</span><span id="tagA" style="font-size:12px;color:#64748b;"></span></div>
        <img id="imgA" alt="Option A" />
      </div>
      <div class="panel" id="panelB">
        <div class="panel-hdr"><span>Option B</span><span id="tagB" style="font-size:12px;color:#64748b;"></span></div>
        <img id="imgB" alt="Option B" />
      </div>
    </div>

    <div class="controls">
      <div class="axis-row">
        <div class="axis-title">1. 真人质感 + 舒展好看 (0.65):</div>
        <button class="btn" data-h="A" onclick="setHuman('A')"><span class="kbd">1</span>A 更自然好看</button>
        <button class="btn" data-h="B" onclick="setHuman('B')"><span class="kbd">2</span>B 更自然好看</button>
        <button class="btn bad" data-h="both_ugly" onclick="setHuman('both_ugly')"><span class="kbd">3</span>都很丑/潦草</button>
        <button class="btn bad" data-h="both_ai" onclick="setHuman('both_ai')"><span class="kbd">4</span>都像AI/死板</button>
        <button class="btn" data-h="tie" onclick="setHuman('tie')"><span class="kbd">0</span>差不多 (Tie)</button>
      </div>
      <div class="axis-row">
        <div class="axis-title">2. 字迹风格像本人 (0.35):</div>
        <button class="btn" data-s="A" onclick="setStyle('A')"><span class="kbd">Q</span>A 更像本人</button>
        <button class="btn" data-s="B" onclick="setStyle('B')"><span class="kbd">W</span>B 更像本人</button>
        <button class="btn" data-s="tie" onclick="setStyle('tie')"><span class="kbd">E</span>差不多 (Tie)</button>
      </div>
      <div class="footer-row">
        <span style="font-size:12px;color:#5a6475;">
          快捷键：<code>1/2/3/4/0</code> 选主轴，<code>Q/W/E</code> 选风格轴，<code>Enter</code> 提交（勾选自动下一题可两键极速标注）
        </span>
        <div style="display:flex;align-items:center;gap:12px;">
          <label style="font-size:12px;"><input type="checkbox" id="autoNext" checked /> 两轴选完自动提交</label>
          <button class="btn submit" id="submitBtn" onclick="submitChoice()" disabled>Submit (Enter)</button>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let currentPair = null;
let humanChoice = null;
let styleChoice = null;
let shownAt = performance.now();

function imgUrl(p) { return '/api/image?path=' + encodeURIComponent(p || ''); }

function refreshButtons() {
  document.querySelectorAll('[data-h]').forEach(b => b.classList.toggle('active', b.dataset.h === humanChoice));
  document.querySelectorAll('[data-s]').forEach(b => b.classList.toggle('active', b.dataset.s === styleChoice));
  document.getElementById('panelA').classList.toggle('selected-a', humanChoice === 'A');
  document.getElementById('panelB').classList.toggle('selected-b', humanChoice === 'B');
  document.getElementById('submitBtn').disabled = !(currentPair && humanChoice && styleChoice);
}

function setHuman(v) {
  humanChoice = v;
  refreshButtons();
  maybeAutoSubmit();
}
function setStyle(v) {
  styleChoice = v;
  refreshButtons();
  maybeAutoSubmit();
}
function maybeAutoSubmit() {
  if (document.getElementById('autoNext').checked && currentPair && humanChoice && styleChoice) {
    submitChoice();
  }
}

async function loadState() {
  const res = await fetch('/api/state');
  const st = await res.json();
  const pct = st.total_pairs > 0 ? Math.round((st.labeled_count / st.total_pairs) * 100) : 100;
  document.getElementById('barFill').style.width = pct + '%';
  document.getElementById('countText').textContent = `${st.labeled_count} / ${st.total_pairs} (${pct}%)`;
  document.getElementById('undoBtn').disabled = !st.last_pair_id;

  currentPair = st.next_pair;
  humanChoice = null;
  styleChoice = null;
  shownAt = performance.now();

  if (!currentPair) {
    document.getElementById('workArea').style.display = 'none';
    document.getElementById('doneBox').style.display = 'block';
    document.getElementById('donePath').textContent = st.output_jsonl;
    document.getElementById('pairLabel').textContent = 'Completed';
    return;
  }
  document.getElementById('workArea').style.display = 'block';
  document.getElementById('doneBox').style.display = 'none';
  document.getElementById('pairLabel').textContent = `${currentPair.pair_id} [${currentPair.category || ''}]`;
  document.getElementById('pairMeta').textContent = `Pair ${st.labeled_count + 1} of ${st.total_pairs} | Writer: ${currentPair.writer_id || 'user'}`;
  document.getElementById('refImg').src = imgUrl(currentPair.reference_image);
  document.getElementById('imgA').src = imgUrl(currentPair.image_a);
  document.getElementById('imgB').src = imgUrl(currentPair.image_b);
  refreshButtons();
}

async function submitChoice() {
  if (!currentPair || !humanChoice || !styleChoice) return;
  const payload = {
    pair_id: currentPair.pair_id,
    human_aesthetic_choice: humanChoice,
    writer_style_choice: styleChoice,
    elapsed_ms: performance.now() - shownAt,
  };
  const res = await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  if (res.ok) await loadState();
}

async function undoLast() {
  const res = await fetch('/api/undo', {method: 'POST'});
  if (res.ok) await loadState();
}

document.addEventListener('keydown', (e) => {
  if (e.target && ['INPUT', 'TEXTAREA'].includes(e.target.tagName)) return;
  const k = e.key.toLowerCase();
  if (k === '1') setHuman('A');
  else if (k === '2') setHuman('B');
  else if (k === '3') setHuman('both_ugly');
  else if (k === '4') setHuman('both_ai');
  else if (k === '0' || k === 't') setHuman('tie');
  else if (k === 'q') setStyle('A');
  else if (k === 'w') setStyle('B');
  else if (k === 'e') setStyle('tie');
  else if (k === 'enter') submitChoice();
  else if (k === 'z') undoLast();
});

loadState();
</script>
</body>
</html>
"""


def create_preference_server(
    store: PreferenceLabelStore,
    *,
    host: str = "127.0.0.1",
    port: int = 7861,
) -> ThreadingHTTPServer:
    """Create a local ``ThreadingHTTPServer`` bound to ``(host, port)`` serving the A/B studio."""
    index_bytes = build_labeling_html().encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, status: int, content_type: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, obj: Any) -> None:
            self._send_bytes(status, "application/json; charset=utf-8", json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", index_bytes)
                return
            if parsed.path == "/api/state":
                self._send_json(HTTPStatus.OK, store.get_state())
                return
            if parsed.path == "/api/export":
                text = (
                    store.output_jsonl_path.read_text(encoding="utf-8")
                    if store.output_jsonl_path.is_file()
                    else ""
                )
                self._send_bytes(HTTPStatus.OK, "application/x-ndjson; charset=utf-8", text.encode("utf-8"))
                return
            if parsed.path == "/api/image":
                qs = urllib.parse.parse_qs(parsed.query)
                req_path = qs.get("path", [""])[0]
                allowed = store.is_image_allowed(req_path)
                if allowed is None:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "image_not_in_manifest"})
                    return
                ctype, _ = mimetypes.guess_type(str(allowed))
                self._send_bytes(HTTPStatus.OK, ctype or "application/octet-stream", allowed.read_bytes())
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not_found:{html.escape(parsed.path)}"})

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/undo":
                removed = store.undo_last()
                self._send_json(HTTPStatus.OK, {"undone": removed, "state": store.get_state()})
                return
            if parsed.path == "/api/label":
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    body = self.rfile.read(length) if length > 0 else b"{}"
                    data = json.loads(body.decode("utf-8"))
                    saved = store.record_label(
                        pair_id=str(data["pair_id"]),
                        human_aesthetic_choice=str(data["human_aesthetic_choice"]),
                        writer_style_choice=str(data["writer_style_choice"]),
                        notes=str(data.get("notes", "")),
                        elapsed_ms=data.get("elapsed_ms"),
                    )
                    self._send_json(HTTPStatus.OK, {"saved": saved, "state": store.get_state()})
                except (KeyError, ValueError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"not_found:{parsed.path}"})

    return ThreadingHTTPServer((host, int(port)), _Handler)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Local 5-Minute Human Pairwise A/B Preference Studio (0.65 Human+Aesthetic : 0.35 Writer-Style)."
    )
    p.add_argument("--pairs-manifest", type=str, default="/tmp/openwriting_pairs_manifest.json")
    p.add_argument("--output-jsonl", type=str, default="/tmp/human_preferences.jsonl")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=7861)

    # --build-pairs helper arguments
    p.add_argument("--build-pairs", action="store_true", help="Auto-generate pairs_manifest.json and exit.")
    p.add_argument("--reference-photo", type=str, default=None, help="User's real reference handwriting photo.")
    p.add_argument("--sft-dir", type=str, default=None, help="Directory of SFT / model-generated samples.")
    p.add_argument("--real-dir", type=str, default=None, help="Directory of real human line/page samples.")
    p.add_argument("--ai-dir", type=str, default=None, help="Directory of hard-prompted / regular AI samples.")
    p.add_argument("--num-pairs", type=int, default=80)
    p.add_argument("--writer-id", type=str, default="user_reference")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.build_pairs:
        if not args.reference_photo:
            raise ValueError("--reference-photo is required with --build-pairs")
        manifest = build_pairs_manifest(
            reference_photo=args.reference_photo,
            sft_dir=args.sft_dir,
            real_dir=args.real_dir,
            ai_dir=args.ai_dir,
            out_path=args.pairs_manifest,
            num_pairs=args.num_pairs,
            writer_id=args.writer_id,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "pairs_manifest": args.pairs_manifest,
                    "num_pairs": manifest["num_pairs"],
                },
                indent=2,
            )
        )
        return 0

    store = PreferenceLabelStore(args.pairs_manifest, args.output_jsonl)
    server = create_preference_server(store, host=args.host, port=args.port)
    actual_port = server.server_address[1]
    print(
        f"OpenWriting A/B Preference Studio listening at http://{args.host}:{actual_port}/ "
        f"(pairs={len(store.pairs)}, output={args.output_jsonl})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
