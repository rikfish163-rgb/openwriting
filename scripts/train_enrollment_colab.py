#!/usr/bin/env python3
"""Colab A100 BF16 training and E02/E05 evaluation script for OpenWriting Enrollment.

Trains OpenWriting's casual offline handwriting enrollment pipeline:
- Breakthrough I (E02 — Probabilistic Personal Motor Dictionary):
  20–50 character writer-disjoint CASIA enrollment predicting held-out writer
  identity, calibrated 96x32 gesture posteriors, and biomechanical stroke statistics
  on unseen text, with direct ``--ablation-global-only`` and ``--compare-ablation``
  support plus writer-level bootstrap 95% confidence intervals (for >=100 held-out writers).
- Breakthrough III (E05 — Counterfactual Re-Rendering Disentanglement):
  Uses ``openwriting.renderer.render_counterfactual_tiles`` to render identical online
  trajectories across random pen types (gel/ballpoint/fountain/pencil), arbitrary
  linear-RGB ink colors, paper backgrounds, and camera lighting -> optimizes ``L_inv``
  on ``WriterPosterior``, ``L_swap`` + material supervision on ``MaterialPosterior``,
  and ``(z_w, z_m, z_c)`` orthogonality.
- Resumable A100 BF16 training with AdamW, cosine decay, gradient checkpointing,
  periodic 15-minute atomic checkpointing (model + optimizer + scheduler + RNG states),
  peak VRAM tracking (<= 36 GB guard), and fast local ``--smoke`` verification (<10s).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset

# Ensure repository root is importable when invoked as a standalone script.
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.contracts import (  # noqa: E402
    GestureEvidence,
    MaterialPosterior,
    MotorIR,
    Observation,
    Operation,
    PenType,
    ReferenceBatch,
    WriterPosterior,
    validate_writer_posterior,
)
from openwriting.data import (  # noqa: E402
    RawStroke,
    compute_text_hash,
    fit_strokes_to_motor_ir,
    iter_diffink_h5_lines,
    iter_gnt_file,
    iter_graphics_jsonl,
    iter_pot_file,
    read_dgrl_file,
    read_manifest,
    verify_split_disjointness,
)
from openwriting.enrollment import (  # noqa: E402
    LINE_FEATURE_DIM,
    MAX_LINES,
    MAX_PATCHES,
    PATCH_SIZE,
    PEN_TYPES,
    DisentanglementLoss,
    EnrollmentPipeline,
    compute_soft_skeleton,
    writer_posterior_kl,
)
from openwriting.renderer import render_counterfactual_tiles  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration & RNG / Device Helpers
# ---------------------------------------------------------------------------


@dataclass
class EnrollmentTrainConfig:
    """Configuration for Colab A100 BF16 enrollment training & E02/E05 evaluation."""

    data_root: str = "/content/openwriting"
    manifest_path: Optional[str] = None
    output_dir: str = "/content/openwriting/runs/enrollment"
    preset: str = "full"
    segmentation_mode: str = "hybrid"
    ablation_global_only: bool = False
    compare_ablation: bool = False
    gradient_checkpointing: bool = True

    # Episode / dataset parameters
    min_enroll_chars: int = 20
    max_enroll_chars: int = 50
    query_chars: int = 16
    min_heldout_writers: int = 100
    max_writers_load: Optional[int] = None
    max_chars_per_writer: int = 120
    num_workers: int = 4

    # U4: DropSegment & clutter-robust counterfactual augmentation
    drop_segment_prob: float = 0.50
    drop_segment_max_blocks: int = 3
    drop_patch_prob: float = 0.10
    clutter_prob: float = 0.75
    clutter_max_rot_deg: float = 6.0

    # Optimization & BF16 parameters
    batch_size: int = 8
    grad_accum_steps: int = 2
    max_steps: int = 4000
    warmup_steps: int = 200
    lr: float = 2e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip_norm: float = 1.0
    use_bf16: bool = True
    max_vram_gb: float = 36.0
    device: str = "auto"
    seed: int = 42

    # Loss weights (Breakthrough I E02 + Breakthrough III E05 + SoftSeg clutter supervision)
    w_writer_id: float = 1.0
    w_gesture_pred: float = 0.5
    w_gest_id: float = 0.25
    w_geom_stat: float = 0.3
    w_inv: float = 0.5
    w_swap: float = 0.5
    w_ortho: float = 0.1
    w_material: float = 1.0
    w_seg: float = 0.25
    w_prior_kl: float = 1e-3
    w_fam_balance: float = 0.05

    # Counterfactual tile rendering (run once per optimizer step / cf_every_steps for high GPU util)
    cf_tiles_per_step: int = 4
    cf_every_steps: int = 1
    cf_use_r2: bool = True
    cf_apply_camera: bool = True
    cf_samples_per_segment: int = 10

    # Checkpointing & evaluation
    checkpoint_interval_sec: float = 900.0  # 15 minutes
    checkpoint_every_steps: int = 250
    eval_every_steps: int = 250
    log_every_steps: int = 20
    resume: Optional[str] = None
    n_bootstrap: int = 1000
    smoke: bool = False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> Dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("numpy") is not None:
        np.random.set_state(state["numpy"])
    if state.get("torch_cpu") is not None:
        cpu_st = state["torch_cpu"]
        if not isinstance(cpu_st, torch.ByteTensor):
            cpu_st = torch.as_tensor(cpu_st, dtype=torch.uint8)
        torch.set_rng_state(cpu_st)
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        cuda_states = [
            s if isinstance(s, torch.ByteTensor) else torch.as_tensor(s, dtype=torch.uint8)
            for s in state["torch_cuda"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


# ---------------------------------------------------------------------------
# Data Representation, Real Dataset Loading & Synthetic Smoke Corpus
# ---------------------------------------------------------------------------


GEOM_STAT_DIM = 8


@dataclass
class WriterCharRecord:
    """Compact character/trajectory record belonging to one writer (or canonical template)."""

    writer_id: Optional[str]
    char: str
    text_hash: str
    source: str
    raw_strokes: Optional[List[RawStroke]] = None
    motor_ir: Optional[MotorIR] = None
    offline_gray: Optional[np.ndarray] = None  # [H, W] uint8 (255=bg, 0=ink)
    geom_stats: np.ndarray = field(default_factory=lambda: np.zeros(GEOM_STAT_DIM, dtype=np.float32))
    content_id: int = -1
    _cached_mask: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def get_motor_ir(self, tile_mm: float = 12.0) -> Optional[MotorIR]:
        """Lazily convert raw strokes into a tile-centered Contract v1.0 MotorIR."""
        if self.motor_ir is not None:
            return self.motor_ir
        if not self.raw_strokes:
            return None
        centered = _center_strokes_in_tile(self.raw_strokes, tile_mm=tile_mm)
        prov = "real_single_writer" if self.writer_id else "canonical_template"
        self.motor_ir = fit_strokes_to_motor_ir(
            centered,
            source_provenance=prov,
            seed=0,
            extra_metadata={"source": self.source, "char": self.char, "writer_id": self.writer_id},
        )
        return self.motor_ir


def _center_strokes_in_tile(
    strokes: Sequence[RawStroke],
    tile_mm: float = 12.0,
    fill_ratio: float = 0.72,
) -> List[RawStroke]:
    """Scale and center strokes cleanly inside ``[0, tile_mm] x [0, tile_mm]``."""
    pts = [np.asarray(s.xy, dtype=np.float64) for s in strokes if len(s.xy) > 0]
    if not pts:
        return []
    all_pts = np.concatenate(pts, axis=0)
    mn = all_pts.min(axis=0)
    mx = all_pts.max(axis=0)
    span = np.maximum(mx - mn, 1e-3)
    max_span = max(float(span[0]), float(span[1]), 1e-3)
    scale = (tile_mm * fill_ratio) / max_span
    center = 0.5 * (mn + mx)
    tile_center = np.array([0.5 * tile_mm, 0.5 * tile_mm], dtype=np.float64)

    out: List[RawStroke] = []
    for s in strokes:
        xy = np.asarray(s.xy, dtype=np.float64)
        if len(xy) == 0:
            continue
        xy_new = (xy - center[None, :]) * scale + tile_center[None, :]
        out.append(
            RawStroke(
                xy=xy_new,
                t_ms=s.t_ms,
                pressure=s.pressure,
                tilt_xy=s.tilt_xy,
                nib_angle=s.nib_angle,
                pen_down=s.pen_down,
                node_id=s.node_id,
                stroke_id=s.stroke_id,
                geometry_obs=s.geometry_obs,
                timing_obs=s.timing_obs,
                pressure_obs=s.pressure_obs,
                tilt_obs=s.tilt_obs,
                nib_angle_obs=s.nib_angle_obs,
            )
        )
    return out


def compute_strokes_geom_stats(strokes: Sequence[RawStroke]) -> np.ndarray:
    """Compute an 8-D biomechanical geometric signature from raw character strokes."""
    stats = np.zeros(GEOM_STAT_DIM, dtype=np.float32)
    valid = [np.asarray(s.xy, dtype=np.float64) for s in strokes if len(s.xy) >= 2]
    if not valid:
        return stats
    all_pts = np.concatenate(valid, axis=0)
    mn = all_pts.min(axis=0)
    mx = all_pts.max(axis=0)
    w = max(float(mx[0] - mn[0]), 1e-3)
    h = max(float(mx[1] - mn[1]), 1e-3)

    # 0: log aspect ratio, 1: normalized stroke count, 2: centroid x, 3: centroid y
    stats[0] = float(np.clip(np.log(w / h), -2.5, 2.5))
    stats[1] = float(min(len(valid) / 12.0, 2.0))
    stats[2] = float((all_pts[:, 0].mean() - mn[0]) / w - 0.5)
    stats[3] = float((all_pts[:, 1].mean() - mn[1]) / h - 0.5)

    # 4: dominant slant (cov(x, y)/var(y)), 5: mean stroke straightness, 6: curvature proxy, 7: spread
    centered = all_pts - all_pts.mean(axis=0, keepdims=True)
    var_y = float(np.mean(centered[:, 1] ** 2)) + 1e-4
    cov_xy = float(np.mean(centered[:, 0] * centered[:, 1]))
    stats[4] = float(np.clip(cov_xy / var_y, -2.0, 2.0))

    straight_ratios = []
    curvatures = []
    for st in valid:
        diffs = np.diff(st, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=-1)
        arc = float(seg_lens.sum()) + 1e-6
        chord = float(np.linalg.norm(st[-1] - st[0]))
        straight_ratios.append(chord / arc)
        if len(st) >= 3:
            u = diffs[:-1] / (seg_lens[:-1, None] + 1e-6)
            v = diffs[1:] / (seg_lens[1:, None] + 1e-6)
            cos_ang = np.clip(np.sum(u * v, axis=-1), -1.0, 1.0)
            curvatures.append(float(np.mean(1.0 - cos_ang)))

    stats[5] = float(np.mean(straight_ratios)) if straight_ratios else 1.0
    stats[6] = float(np.mean(curvatures)) if curvatures else 0.0
    stats[7] = float(np.hypot(all_pts[:, 0].std() / w, all_pts[:, 1].std() / h))
    return stats


def compute_gray_geom_stats(gray: np.ndarray) -> np.ndarray:
    """Compute an 8-D geometric signature from an offline grayscale character bitmap."""
    stats = np.zeros(GEOM_STAT_DIM, dtype=np.float32)
    arr = np.asarray(gray, dtype=np.float32)
    if arr.size == 0:
        return stats
    ink = np.clip((255.0 - arr) / 255.0, 0.0, 1.0)
    mass = float(ink.sum())
    if mass < 1e-4:
        return stats
    h, w = ink.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    mx = float((ink * xs).sum() / mass)
    my = float((ink * ys).sum() / mass)
    vx = float((ink * ((xs - mx) ** 2)).sum() / mass) + 1e-4
    vy = float((ink * ((ys - my) ** 2)).sum() / mass) + 1e-4
    cxy = float((ink * (xs - mx) * (ys - my)).sum() / mass)

    stats[0] = float(np.clip(np.log(max(w, 1) / max(h, 1)), -2.5, 2.5))
    stats[1] = float(np.clip(mass / float(h * w) * 4.0, 0.0, 2.0))
    stats[2] = float(mx / max(w, 1) - 0.5)
    stats[3] = float(my / max(h, 1) - 0.5)
    stats[4] = float(np.clip(cxy / vy, -2.0, 2.0))
    stats[5] = float(np.clip(np.sqrt(vx) / max(w, 1) * 2.0, 0.0, 2.0))
    stats[6] = float(np.clip(np.sqrt(vy) / max(h, 1) * 2.0, 0.0, 2.0))
    stats[7] = float(np.hypot(np.sqrt(vx) / max(w, 1), np.sqrt(vy) / max(h, 1)))
    return stats


def _rasterize_strokes_fast(
    strokes: Sequence[RawStroke],
    size: int = PATCH_SIZE,
    stroke_sigma_px: float = 1.6,
) -> np.ndarray:
    """Fast vectorized anti-aliased stroke rasterizer returning soft mask ``[size, size]`` in ``[0, 1]``."""
    centered = _center_strokes_in_tile(strokes, tile_mm=12.0, fill_ratio=0.72)
    if not centered:
        return np.zeros((size, size), dtype=np.float32)

    scale = float(size) / 12.0
    canvas = np.zeros((size, size), dtype=np.float32)
    r_int = max(2, int(math.ceil(stroke_sigma_px * 2.5)))
    offsets = np.arange(-r_int, r_int + 1, dtype=np.float32)
    oy, ox = np.meshgrid(offsets, offsets, indexing="ij")
    kernel = np.exp(-0.5 * (ox * ox + oy * oy) / (stroke_sigma_px * stroke_sigma_px)).astype(np.float32)

    for st in centered:
        pts = np.asarray(st.xy, dtype=np.float32) * scale
        if len(pts) == 0:
            continue
        if len(pts) == 1:
            sample_pts = pts
        else:
            segs = np.diff(pts, axis=0)
            lens = np.linalg.norm(segs, axis=-1)
            out_pts = [pts[0:1]]
            for k in range(len(segs)):
                n_sub = max(1, int(math.ceil(float(lens[k]) / 1.0)))
                ts = np.linspace(0.0, 1.0, n_sub + 1, dtype=np.float32)[1:, None]
                out_pts.append(pts[k : k + 1] + ts * segs[k : k + 1])
            sample_pts = np.concatenate(out_pts, axis=0)

        for x, y in sample_pts:
            ix = int(round(float(x)))
            iy = int(round(float(y)))
            x0, x1 = max(0, ix - r_int), min(size, ix + r_int + 1)
            y0, y1 = max(0, iy - r_int), min(size, iy + r_int + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            kx0, ky0 = x0 - (ix - r_int), y0 - (iy - r_int)
            kx1, ky1 = kx0 + (x1 - x0), ky0 + (y1 - y0)
            np.maximum(canvas[y0:y1, x0:x1], kernel[ky0:ky1, kx0:kx1], out=canvas[y0:y1, x0:x1])

    return np.clip(canvas, 0.0, 1.0)


def _offline_gray_to_patch(gray: np.ndarray, size: int = PATCH_SIZE) -> np.ndarray:
    """Aspect-preserving resize of an offline grayscale character/crop into ``[size, size]`` ink prob."""
    arr = np.asarray(gray, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    ink = np.clip((255.0 - arr) / 255.0, 0.0, 1.0)
    h, w = ink.shape
    side = max(h, w, 1)
    pad_y = (side - h) // 2
    pad_x = (side - w) // 2
    sq = np.zeros((side, side), dtype=np.float32)
    sq[pad_y : pad_y + h, pad_x : pad_x + w] = ink
    t = torch.from_numpy(sq).unsqueeze(0).unsqueeze(0)
    out = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
    return np.clip(out, 0.0, 1.0)


@dataclass
class EnrollmentCorpus:
    """Writer-disjoint multi-dataset enrollment corpus."""

    train_writers: Dict[str, List[WriterCharRecord]]
    val_writers: Dict[str, List[WriterCharRecord]]
    test_writers: Dict[str, List[WriterCharRecord]]
    canonical_templates: List[WriterCharRecord] = field(default_factory=list)
    dataset_counts: Dict[str, int] = field(default_factory=dict)
    manifest_audit_passed: bool = True

    def assert_writer_disjoint(self) -> None:
        tr = set(self.train_writers.keys())
        va = set(self.val_writers.keys())
        te = set(self.test_writers.keys())
        if tr & va:
            raise AssertionError(f"Writer leakage between train and val: {sorted(tr & va)[:5]}")
        if tr & te:
            raise AssertionError(f"Writer leakage between train and test: {sorted(tr & te)[:5]}")
        if va & te:
            raise AssertionError(f"Writer leakage between val and test: {sorted(va & te)[:5]}")


def _deterministic_writer_split(
    writers: Sequence[str],
    *,
    min_heldout_writers: int = 100,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """Deterministic hash-based writer-disjoint split into (train, val, test)."""
    ranked = sorted(
        writers,
        key=lambda w: hashlib.sha256(f"{seed}:{w}".encode("utf-8")).hexdigest(),
    )
    n = len(ranked)
    if n < 3:
        return ranked, [], []

    target_test = min(max(min_heldout_writers, int(round(0.15 * n))), max(1, n // 2))
    target_val = min(max(1, int(round(0.10 * n))), max(1, (n - target_test) // 3))
    n_train = max(1, n - target_test - target_val)
    train_w = ranked[:n_train]
    val_w = ranked[n_train : n_train + target_val]
    test_w = ranked[n_train + target_val :]
    return train_w, val_w, test_w


def _try_load_hf_parquet_writers(
    raw_dir: Path,
    by_writer: Dict[str, List[WriterCharRecord]],
    dataset_counts: Dict[str, int],
    *,
    max_writers: Optional[int],
    max_chars_per_writer: int,
) -> None:
    """Gracefully inspect HuggingFace parquet/arrow caches for CASIA-HWDB2 / CASIA-OLHWDB."""
    try:
        import pyarrow.parquet as pq
    except Exception:
        return

    for pq_path in sorted(raw_dir.rglob("*.parquet")):
        if max_writers is not None and len(by_writer) >= max_writers:
            break
        try:
            pf = pq.ParquetFile(pq_path)
            cols = set(pf.schema_arrow.names)
        except Exception:
            continue

        # Offline CASIA-HWDB2 lines (image + text + writer_id/filename)
        if "image" in cols and ("text" in cols or "label" in cols):
            read_cols = [c for c in ("image", "text", "label", "writer_id", "id") if c in cols]
            try:
                table = pf.read(columns=read_cols)
            except Exception:
                continue
            from PIL import Image
            import io

            for row in table.to_pylist():
                wid_raw = row.get("writer_id") or row.get("id") or pq_path.stem
                wid = f"casia_hwdb2:{str(wid_raw).split('_')[0].split('-')[0]}"
                if max_writers is not None and wid not in by_writer and len(by_writer) >= max_writers:
                    continue
                if len(by_writer[wid]) >= max_chars_per_writer:
                    continue
                txt = str(row.get("text") or row.get("label") or "")
                img_obj = row.get("image")
                gray_arr: Optional[np.ndarray] = None
                if isinstance(img_obj, dict) and img_obj.get("bytes"):
                    with Image.open(io.BytesIO(img_obj["bytes"])) as im:
                        gray_arr = np.asarray(im.convert("L"), dtype=np.uint8)
                elif isinstance(img_obj, (bytes, bytearray)):
                    with Image.open(io.BytesIO(img_obj)) as im:
                        gray_arr = np.asarray(im.convert("L"), dtype=np.uint8)
                if gray_arr is None or gray_arr.size == 0:
                    continue
                # Split wide offline text lines into square character-sized chunks
                lh, lw = gray_arr.shape
                step = max(int(round(lh * 0.95)), 16)
                n_chunks = min(max(1, lw // step), max(1, len(txt)), 8)
                edges = np.linspace(0, lw, n_chunks + 1, dtype=np.int32)
                for ci in range(n_chunks):
                    if len(by_writer[wid]) >= max_chars_per_writer:
                        break
                    crop = gray_arr[:, int(edges[ci]) : max(int(edges[ci + 1]), int(edges[ci]) + 4)]
                    ch = txt[ci] if ci < len(txt) else f"c{ci}"
                    rec = WriterCharRecord(
                        writer_id=wid,
                        char=ch,
                        text_hash=compute_text_hash(ch),
                        source="casia_hwdb2_offline",
                        offline_gray=crop,
                        geom_stats=compute_gray_geom_stats(crop),
                        content_id=ord(ch[0]) % 4096 if ch else -1,
                    )
                    by_writer[wid].append(rec)
                    dataset_counts["casia_hwdb2_offline"] += 1


def load_real_corpus(
    data_root: str | Path,
    *,
    manifest_path: Optional[str | Path] = None,
    min_heldout_writers: int = 100,
    max_writers: Optional[int] = None,
    max_chars_per_writer: int = 120,
    min_chars_per_writer: int = 24,
    seed: int = 42,
) -> EnrollmentCorpus:
    """Load real writer-disjoint datasets from ``/content/openwriting`` using ``openwriting.data``."""
    root = Path(data_root)
    raw_dir = root / "raw"
    manifest_dir = root / "processed" / "manifests"

    manifest_split_by_writer: Dict[str, str] = {}
    audit_passed = True

    # 1. Read frozen writer-disjoint manifests if present and verify zero leakage.
    candidate_manifests: List[Path] = []
    if manifest_path is not None:
        mp = Path(manifest_path)
        if mp.exists():
            candidate_manifests.append(mp)
    elif manifest_dir.exists():
        candidate_manifests.extend(sorted(manifest_dir.glob("*.jsonl")))

    for mp in candidate_manifests:
        try:
            samples = read_manifest(mp)
            audit = verify_split_disjointness(samples)
            if not audit.passed:
                audit_passed = False
            for s in samples:
                if s.writer_id and s.source_provenance == "real_single_writer":
                    manifest_split_by_writer.setdefault(s.writer_id, s.split)
        except Exception:
            continue

    by_writer: Dict[str, List[WriterCharRecord]] = defaultdict(list)
    canonical_templates: List[WriterCharRecord] = []
    dataset_counts: Dict[str, int] = defaultdict(int)

    if raw_dir.exists():
        # 2a. CASIA-OLHWDB 2.x DiffInk HDF5 online lines/characters.
        # Prefer the full 909-train / 100-unseen-val split when present to avoid duplicate reads.
        h5_all = sorted(raw_dir.rglob("*.h5"))
        h5_909 = [p for p in h5_all if "909_100" in str(p)]
        h5_selected = h5_909 if h5_909 else h5_all
        for h5_path in h5_selected:
            if max_writers is not None and len(by_writer) >= max_writers:
                break
            is_heldout_h5 = h5_path.stem.lower().startswith(("val", "test"))
            try:
                for line in iter_diffink_h5_lines(h5_path):
                    wid = line.writer_id
                    if is_heldout_h5 and wid not in manifest_split_by_writer:
                        manifest_split_by_writer[wid] = "test_unseen_writer"
                    if max_writers is not None and wid not in by_writer and len(by_writer) >= max_writers:
                        continue
                    if len(by_writer[wid]) >= max_chars_per_writer:
                        continue
                    for ch, strokes in line.to_char_strokes(target_height_mm=8.5):
                        if len(by_writer[wid]) >= max_chars_per_writer:
                            break
                        rec = WriterCharRecord(
                            writer_id=wid,
                            char=ch,
                            text_hash=compute_text_hash(ch),
                            source="casia_olhwdb2_diffink",
                            raw_strokes=strokes,
                            geom_stats=compute_strokes_geom_stats(strokes),
                            content_id=ord(ch[0]) % 4096 if ch else -1,
                        )
                        by_writer[wid].append(rec)
                        dataset_counts["casia_olhwdb2_diffink"] += 1
            except Exception:
                continue

        # 2b. CASIA-OLHWDB 1.x binary .pot online character files
        for pot_path in sorted(raw_dir.rglob("*.pot")):
            if max_writers is not None and len(by_writer) >= max_writers:
                break
            try:
                for sample in iter_pot_file(pot_path, max_samples=max_chars_per_writer):
                    wid = sample.writer_id or f"casia_olhwdb:{pot_path.stem}"
                    if max_writers is not None and wid not in by_writer and len(by_writer) >= max_writers:
                        break
                    if len(by_writer[wid]) >= max_chars_per_writer:
                        break
                    strokes = sample.to_raw_strokes(target_height_mm=8.5)
                    if not strokes:
                        continue
                    rec = WriterCharRecord(
                        writer_id=wid,
                        char=sample.tag,
                        text_hash=compute_text_hash(sample.tag),
                        source="casia_olhwdb_pot",
                        raw_strokes=strokes,
                        geom_stats=compute_strokes_geom_stats(strokes),
                        content_id=ord(sample.tag[0]) % 4096 if sample.tag else -1,
                    )
                    by_writer[wid].append(rec)
                    dataset_counts["casia_olhwdb_pot"] += 1
            except Exception:
                continue

        # 2c. CASIA-HWDB2 offline .dgrl / .gnt files + HF parquet caches
        for dgrl_path in sorted(raw_dir.rglob("*.dgrl")):
            if max_writers is not None and len(by_writer) >= max_writers:
                break
            try:
                doc = read_dgrl_file(dgrl_path)
                wid = doc.writer_id or f"casia_hwdb2:{dgrl_path.stem}"
                if max_writers is not None and wid not in by_writer and len(by_writer) >= max_writers:
                    continue
                for line in doc.lines:
                    if len(by_writer[wid]) >= max_chars_per_writer:
                        break
                    lh, lw = line.image.shape
                    step = max(int(round(lh * 0.95)), 16)
                    n_chunks = min(max(1, lw // step), max(1, len(line.text)), 10)
                    edges = np.linspace(0, lw, n_chunks + 1, dtype=np.int32)
                    for ci in range(n_chunks):
                        if len(by_writer[wid]) >= max_chars_per_writer:
                            break
                        crop = line.image[:, int(edges[ci]) : max(int(edges[ci + 1]), int(edges[ci]) + 4)]
                        ch = line.text[ci] if ci < len(line.text) else f"c{ci}"
                        rec = WriterCharRecord(
                            writer_id=wid,
                            char=ch,
                            text_hash=compute_text_hash(ch),
                            source="casia_hwdb2_dgrl",
                            offline_gray=crop,
                            geom_stats=compute_gray_geom_stats(crop),
                            content_id=ord(ch[0]) % 4096 if ch else -1,
                        )
                        by_writer[wid].append(rec)
                        dataset_counts["casia_hwdb2_dgrl"] += 1
            except Exception:
                continue

        for gnt_path in sorted(raw_dir.rglob("*.gnt")):
            if max_writers is not None and len(by_writer) >= max_writers:
                break
            try:
                for gs in iter_gnt_file(gnt_path, max_samples=max_chars_per_writer):
                    wid = gs.writer_id or f"casia_hwdb:{gnt_path.stem}"
                    if max_writers is not None and wid not in by_writer and len(by_writer) >= max_writers:
                        break
                    if len(by_writer[wid]) >= max_chars_per_writer:
                        break
                    rec = WriterCharRecord(
                        writer_id=wid,
                        char=gs.tag,
                        text_hash=compute_text_hash(gs.tag),
                        source="casia_hwdb_gnt",
                        offline_gray=gs.image,
                        geom_stats=compute_gray_geom_stats(gs.image),
                        content_id=ord(gs.tag[0]) % 4096 if gs.tag else -1,
                    )
                    by_writer[wid].append(rec)
                    dataset_counts["casia_hwdb_gnt"] += 1
            except Exception:
                continue

        _try_load_hf_parquet_writers(
            raw_dir,
            by_writer,
            dataset_counts,
            max_writers=max_writers,
            max_chars_per_writer=max_chars_per_writer,
        )

        # 2d. MakeMeAHanzi canonical templates (writer_id=None, canonical_template provenance)
        for gfx_path in sorted(raw_dir.rglob("graphics.txt")):
            try:
                for glyph in iter_graphics_jsonl(gfx_path, max_entries=1024):
                    strokes = glyph.to_raw_strokes(em_size_mm=8.5)
                    if not strokes:
                        continue
                    canonical_templates.append(
                        WriterCharRecord(
                            writer_id=None,
                            char=glyph.character,
                            text_hash=compute_text_hash(glyph.character),
                            source="makemeahanzi",
                            raw_strokes=strokes,
                            geom_stats=compute_strokes_geom_stats(strokes),
                            content_id=ord(glyph.character[0]) % 4096,
                        )
                    )
                    dataset_counts["makemeahanzi"] += 1
                break
            except Exception:
                continue

    # Filter writers with enough characters for 20-50 char enrollment + unseen-text query.
    eligible = {
        wid: recs
        for wid, recs in by_writer.items()
        if len(recs) >= min_chars_per_writer
    }
    if not eligible:
        raise FileNotFoundError(
            f"No eligible real writers (>= {min_chars_per_writer} chars) found under {raw_dir}. "
            "Pass --smoke for local synthetic verification or point --data-root to /content/openwriting."
        )

    # Partition strictly by writer_id (honoring frozen manifest splits when present).
    train_dict: Dict[str, List[WriterCharRecord]] = {}
    val_dict: Dict[str, List[WriterCharRecord]] = {}
    test_dict: Dict[str, List[WriterCharRecord]] = {}
    unassigned: List[str] = []

    for wid, recs in sorted(eligible.items()):
        sp = manifest_split_by_writer.get(wid)
        if sp == "train":
            train_dict[wid] = recs
        elif sp == "val":
            val_dict[wid] = recs
        elif sp in ("test_unseen_writer", "test_hidden"):
            test_dict[wid] = recs
        else:
            unassigned.append(wid)

    if unassigned:
        need_test = max(0, min_heldout_writers - len(test_dict))
        tr_u, va_u, te_u = _deterministic_writer_split(
            unassigned, min_heldout_writers=max(need_test, 1), seed=seed
        )
        for wid in tr_u:
            train_dict[wid] = eligible[wid]
        for wid in va_u:
            val_dict[wid] = eligible[wid]
        for wid in te_u:
            test_dict[wid] = eligible[wid]

    corpus = EnrollmentCorpus(
        train_writers=train_dict,
        val_writers=val_dict,
        test_writers=test_dict,
        canonical_templates=canonical_templates,
        dataset_counts=dict(dataset_counts),
        manifest_audit_passed=audit_passed,
    )
    corpus.assert_writer_disjoint()
    return corpus


def _synthesize_glyph_strokes(
    char_idx: int,
    *,
    slant: float,
    aspect: float,
    curve_amp: float,
    hook_strength: float,
    rng: np.random.Generator,
) -> List[RawStroke]:
    """Generate distinct multi-stroke Chinese-like trajectories parameterized by writer biomechanics."""
    c_rng = np.random.default_rng(10007 + char_idx * 97)
    n_strokes = int(c_rng.integers(3, 7))
    strokes: List[RawStroke] = []
    for sid in range(n_strokes):
        p0 = c_rng.uniform(1.5, 9.5, size=(2,))
        p3 = c_rng.uniform(1.5, 9.5, size=(2,))
        if np.linalg.norm(p3 - p0) < 2.5:
            p3 = np.clip(p0 + np.array([3.5, 2.2]), 1.0, 11.0)
        ts = np.linspace(0.0, 1.0, 9, dtype=np.float64)
        base_xy = (1.0 - ts[:, None]) * p0[None, :] + ts[:, None] * p3[None, :]
        # Writer-specific curvature bow + hook tail + subtle natural motor variation.
        perp = np.array([-(p3[1] - p0[1]), p3[0] - p0[0]], dtype=np.float64)
        perp /= max(float(np.linalg.norm(perp)), 1e-4)
        bow = np.sin(np.pi * ts) * curve_amp
        hook = (ts**4) * hook_strength
        xy = base_xy + (bow + hook)[:, None] * perp[None, :] + rng.normal(0.0, 0.08, size=base_xy.shape)
        # Apply writer-specific aspect ratio & italic slant around glyph center (6, 6).
        rel = xy - np.array([6.0, 6.0])
        rel[:, 0] = rel[:, 0] * aspect + slant * rel[:, 1]
        xy = rel + np.array([6.0, 6.0])
        strokes.append(
            RawStroke(
                xy=xy,
                t_ms=None,
                pressure=None,
                tilt_xy=None,
                nib_angle=None,
                pen_down=True,
                node_id=0,
                stroke_id=sid,
                geometry_obs=int(Observation.MEASURED),
                timing_obs=int(Observation.UNAVAILABLE),
                pressure_obs=int(Observation.UNAVAILABLE),
                tilt_obs=int(Observation.UNAVAILABLE),
                nib_angle_obs=int(Observation.UNAVAILABLE),
            )
        )
    return strokes


def build_smoke_corpus(
    *,
    num_train_writers: int = 16,
    num_val_writers: int = 4,
    num_test_writers: int = 12,
    chars_per_writer: int = 36,
    seed: int = 42,
) -> EnrollmentCorpus:
    """Create a tiny, fast, biomechanically distinct synthetic multi-writer corpus for ``--smoke``."""
    rng = np.random.default_rng(seed)
    total_w = num_train_writers + num_val_writers + num_test_writers

    def _make_writer_recs(wid: str, w_idx: int) -> List[WriterCharRecord]:
        w_rng = np.random.default_rng(seed * 131 + w_idx * 17)
        slant = float(w_rng.uniform(-0.38, 0.38))
        aspect = float(w_rng.uniform(0.72, 1.32))
        curve_amp = float(w_rng.uniform(-0.9, 0.9))
        hook_strength = float(w_rng.uniform(-0.6, 0.6))
        recs: List[WriterCharRecord] = []
        for c_idx in range(chars_per_writer):
            ch = chr(0x4E00 + c_idx)
            strokes = _synthesize_glyph_strokes(
                c_idx,
                slant=slant,
                aspect=aspect,
                curve_amp=curve_amp,
                hook_strength=hook_strength,
                rng=rng,
            )
            recs.append(
                WriterCharRecord(
                    writer_id=wid,
                    char=ch,
                    text_hash=compute_text_hash(ch),
                    source="synthetic_smoke",
                    raw_strokes=strokes,
                    geom_stats=compute_strokes_geom_stats(strokes),
                    content_id=c_idx,
                )
            )
        return recs

    train_w = {f"smoke_train_w{i:03d}": _make_writer_recs(f"smoke_train_w{i:03d}", i) for i in range(num_train_writers)}
    val_w = {
        f"smoke_val_w{i:03d}": _make_writer_recs(f"smoke_val_w{i:03d}", num_train_writers + i)
        for i in range(num_val_writers)
    }
    test_w = {
        f"smoke_test_w{i:03d}": _make_writer_recs(f"smoke_test_w{i:03d}", num_train_writers + num_val_writers + i)
        for i in range(num_test_writers)
    }
    corpus = EnrollmentCorpus(
        train_writers=train_w,
        val_writers=val_w,
        test_writers=test_w,
        canonical_templates=[],
        dataset_counts={"synthetic_smoke": total_w * chars_per_writer},
        manifest_audit_passed=True,
    )
    corpus.assert_writer_disjoint()
    return corpus


# ---------------------------------------------------------------------------
# Material Sampling & ReferenceBatch Episode Construction
# ---------------------------------------------------------------------------


_INK_PALETTE_LINEAR: Tuple[Tuple[float, float, float], ...] = (
    (0.02, 0.02, 0.03),  # deep black gel/fountain
    (0.03, 0.05, 0.16),  # blue-black
    (0.04, 0.10, 0.55),  # royal blue
    (0.58, 0.04, 0.05),  # crimson red
    (0.04, 0.28, 0.09),  # forest green
    (0.24, 0.24, 0.25),  # graphite gray
    (0.28, 0.06, 0.42),  # violet
    (0.22, 0.11, 0.05),  # sepia brown
)

_PAPER_BG_LINEAR: Tuple[Tuple[float, float, float], ...] = (
    (0.96, 0.955, 0.94),  # bright white
    (0.95, 0.93, 0.86),   # warm cream notebook
    (0.91, 0.92, 0.94),   # cool exam paper
    (0.88, 0.85, 0.78),   # aged paper
)


def sample_random_material(
    rng: np.random.Generator,
    *,
    pen_type: Optional[PenType] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[MaterialPosterior, PenType, Tuple[float, float, float]]:
    """Sample a random physical ``MaterialPosterior`` and paper background for E05."""
    pen = pen_type if pen_type is not None else PenType(int(rng.integers(0, 4)))
    if pen == PenType.PENCIL:
        g = float(rng.uniform(0.16, 0.42))
        ink = (g, g * float(rng.uniform(0.97, 1.02)), g * float(rng.uniform(0.95, 1.01)))
    else:
        base = _INK_PALETTE_LINEAR[int(rng.integers(0, len(_INK_PALETTE_LINEAR)))]
        jitter = rng.uniform(-0.02, 0.03, size=3)
        ink = tuple(float(np.clip(base[k] + jitter[k], 0.01, 0.85)) for k in range(3))

    pen_logits = np.full((1, 4), -4.0, dtype=np.float32)
    pen_logits[0, int(pen)] = 4.0
    params = rng.uniform(-0.8, 0.8, size=(1, 24)).astype(np.float32)
    logvar = np.full((1, 24), -2.0, dtype=np.float32)
    bg = _PAPER_BG_LINEAR[int(rng.integers(0, len(_PAPER_BG_LINEAR)))]

    mat = MaterialPosterior(
        pen_logits=torch.from_numpy(pen_logits).to(device),
        ink_rgb_linear=torch.tensor([ink], dtype=torch.float32, device=device),
        params=torch.from_numpy(params).to(device),
        logvar=torch.from_numpy(logvar).to(device),
        metadata={"pen_type": PEN_TYPES[int(pen)]},
    )
    return mat, pen, bg


def records_to_reference_batch(
    batch_records: Sequence[Sequence[WriterCharRecord]],
    *,
    max_patches: int = MAX_PATCHES,
    max_lines: int = 8,
    device: torch.device = torch.device("cpu"),
    rng: Optional[np.random.Generator] = None,
    randomize_appearance: bool = True,
) -> Tuple[ReferenceBatch, torch.Tensor]:
    """Pack a batch of writer character lists into a Contract v1.0 ``ReferenceBatch`` + mean geom stats."""
    rng = rng if rng is not None else np.random.default_rng(0)
    b = len(batch_records)
    n = min(max_patches, max((len(r) for r in batch_records), default=1))
    n = max(1, n)
    l = min(max_lines, MAX_LINES)

    rgb = np.ones((b, n, 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float32) * 0.95
    hw = np.zeros((b, n, 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    occ = np.zeros((b, n, 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    valid = np.zeros((b, n), dtype=np.bool_)
    box_xyxy = np.zeros((b, n, 4), dtype=np.float32)
    line_id = np.full((b, n), -1, dtype=np.int32)
    content_id = np.full((b, n), -1, dtype=np.int32)
    content_conf = np.zeros((b, n), dtype=np.float32)
    line_features = np.zeros((b, l, LINE_FEATURE_DIM), dtype=np.float32)
    line_valid = np.zeros((b, l), dtype=np.bool_)
    geom_targets = np.zeros((b, GEOM_STAT_DIM), dtype=np.float32)

    chars_per_line = max(4, int(math.ceil(n / float(max(l, 1)))))
    for bi, recs in enumerate(batch_records):
        if randomize_appearance:
            ink_col = np.asarray(_INK_PALETTE_LINEAR[int(rng.integers(0, len(_INK_PALETTE_LINEAR)))], dtype=np.float32)
            bg_col = np.asarray(_PAPER_BG_LINEAR[int(rng.integers(0, len(_PAPER_BG_LINEAR)))], dtype=np.float32)
            stroke_sig = float(rng.uniform(1.2, 2.0))
        else:
            ink_col = np.array([0.04, 0.05, 0.14], dtype=np.float32)
            bg_col = np.array([0.96, 0.955, 0.94], dtype=np.float32)
            stroke_sig = 1.6

        stats_acc: List[np.ndarray] = []
        used_lines: set[int] = set()
        for pi, rec in enumerate(recs[:n]):
            if rec.offline_gray is not None:
                if rec._cached_mask is None:
                    rec._cached_mask = _offline_gray_to_patch(rec.offline_gray, size=PATCH_SIZE)
                mask = rec._cached_mask
            elif rec.raw_strokes:
                if not randomize_appearance or rec._cached_mask is None:
                    mask = _rasterize_strokes_fast(rec.raw_strokes, size=PATCH_SIZE, stroke_sigma_px=stroke_sig)
                    if not randomize_appearance:
                        rec._cached_mask = mask
                else:
                    mask = rec._cached_mask
            else:
                mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)

            hw[bi, pi, 0] = mask
            # Physically composite ink color onto paper background in sRGB-like [0, 1] space.
            rgb[bi, pi] = bg_col[:, None, None] * (1.0 - mask[None, :, :]) + ink_col[:, None, None] * mask[None, :, :]
            if randomize_appearance:
                occ_lvl = float(rng.uniform(0.0, 0.12))
                occ[bi, pi, 0] = occ_lvl
            valid[bi, pi] = True
            li = min(pi // chars_per_line, l - 1)
            ci = pi % chars_per_line
            line_id[bi, pi] = li
            used_lines.add(li)
            x0 = 32.0 + ci * 48.0
            y0 = 40.0 + li * 62.0
            box_xyxy[bi, pi] = [x0, y0, x0 + 38.0, y0 + 42.0]
            # Randomly drop content_id half the time so encoder masters unknown content_id == -1!
            if rec.content_id >= 0 and (not randomize_appearance or rng.random() > 0.5):
                content_id[bi, pi] = rec.content_id
                content_conf[bi, pi] = 0.9
            stats_acc.append(rec.geom_stats)

        if stats_acc:
            mean_st = np.mean(np.stack(stats_acc, axis=0), axis=0).astype(np.float32)
            geom_targets[bi] = mean_st
            for li in used_lines:
                line_valid[bi, li] = True
                line_features[bi, li, :GEOM_STAT_DIM] = mean_st
                line_features[bi, li, GEOM_STAT_DIM] = float(li) / max(l, 1)

    hw_t = torch.from_numpy(hw).to(device)
    skel_t = compute_soft_skeleton(hw_t)
    ref = ReferenceBatch(
        rgb=torch.from_numpy(rgb).to(device),
        handwriting=hw_t,
        occlusion=torch.from_numpy(occ).to(device),
        valid=torch.from_numpy(valid).to(device),
        box_xyxy=torch.from_numpy(box_xyxy).to(device),
        line_id=torch.from_numpy(line_id).to(device),
        content_id=torch.from_numpy(content_id).to(device),
        content_conf=torch.from_numpy(content_conf).to(device),
        skeleton=skel_t,
        line_features=torch.from_numpy(line_features).to(device),
        line_valid=torch.from_numpy(line_valid).to(device),
    )
    return ref, torch.from_numpy(geom_targets).to(device)


def synthesize_messy_homework_clutter_gpu(
    tiles_rgb: torch.Tensor,
    *,
    clutter_prob: float = 0.75,
    max_rot_deg: float = 6.0,
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU synthesizer adding messy student homework/exam clutter to ``[K, 3, H, W]``.

    Injects:
    1. Horizontal notebook ruling lines & optional vertical graph-paper grid lines
       via physical multiplicative Beer-Lambert blending.
    2. Faint axis-aligned printed-text distraction strokes near crop borders.
    3. Uneven desk cast shadows & directional illumination gradients.
    4. Slight paper rotation + scale jitter via batched ``F.affine_grid`` / ``grid_sample``.
    5. Subtle CMOS sensor noise.

    Returns:
      ``(cluttered_rgb [K,3,H,W], ruling_mask [K,1,H,W], printed_mask [K,1,H,W], shadow_occ [K,1,H,W])``
    """
    k, _, h, w = tiles_rgb.shape
    device, dtype = tiles_rgb.device, tiles_rgb.dtype
    if k == 0 or clutter_prob <= 0.0:
        z = torch.zeros(k, 1, h, w, device=device, dtype=dtype)
        return tiles_rgb.clamp(0.0, 1.0), z, z, z

    def _rand(shape: Tuple[int, ...]) -> torch.Tensor:
        if generator is not None:
            return torch.rand(shape, device=device, dtype=torch.float32, generator=generator).to(dtype)
        return torch.rand(shape, device=device, dtype=dtype)

    apply_clutter = (_rand((k, 1, 1, 1)) < clutter_prob).to(dtype)
    ys = torch.arange(h, device=device, dtype=dtype).view(1, 1, h, 1)
    xs = torch.arange(w, device=device, dtype=dtype).view(1, 1, 1, w)
    yn = ys / max(float(h - 1), 1.0)
    xn = xs / max(float(w - 1), 1.0)

    out_rgb = tiles_rgb.clamp(0.0, 1.0)

    # 1. Horizontal ruling lines (+ 35% chance vertical graph-paper grid lines).
    ruling_mask = torch.zeros(k, 1, h, w, device=device, dtype=dtype)
    has_h_rule = (_rand((k, 1, 1, 1)) < 0.80).to(dtype) * apply_clutter
    spacing_h = 20.0 + _rand((k, 1, 1, 1)) * 24.0
    phase_h = _rand((k, 1, 1, 1)) * spacing_h
    dist_h = torch.abs(((ys + phase_h) % spacing_h) - 0.5 * spacing_h)
    line_w_h = 0.55 + _rand((k, 1, 1, 1)) * 0.55
    h_line = torch.exp(-0.5 * (dist_h / line_w_h) ** 2) * has_h_rule

    has_v_grid = (_rand((k, 1, 1, 1)) < 0.35).to(dtype) * has_h_rule
    spacing_v = 20.0 + _rand((k, 1, 1, 1)) * 22.0
    phase_v = _rand((k, 1, 1, 1)) * spacing_v
    dist_v = torch.abs(((xs + phase_v) % spacing_v) - 0.5 * spacing_v)
    v_line = torch.exp(-0.5 * (dist_v / 0.70) ** 2) * has_v_grid

    ruling_mask = torch.maximum(h_line, v_line).clamp(0.0, 1.0)
    rule_opacity = (0.22 + _rand((k, 1, 1, 1)) * 0.40) * ruling_mask
    # Realistic notebook blue-gray / cyan / muted gray ruling tint.
    rule_tint = torch.cat(
        [
            0.55 + _rand((k, 1, 1, 1)) * 0.20,
            0.66 + _rand((k, 1, 1, 1)) * 0.18,
            0.78 + _rand((k, 1, 1, 1)) * 0.16,
        ],
        dim=1,
    )
    out_rgb = out_rgb * (1.0 - rule_opacity * (1.0 - rule_tint))

    # 2. Overlaid faint printed-text border distraction strokes (axis-aligned exam prompts).
    printed_mask = torch.zeros(k, 1, h, w, device=device, dtype=dtype)
    has_printed = (_rand((k, 1, 1, 1)) < 0.55).to(dtype) * apply_clutter
    top_band = (_rand((k, 1, 1, 1)) < 0.5).to(dtype)
    band_y0 = top_band * (2.0 + _rand((k, 1, 1, 1)) * 8.0) + (1.0 - top_band) * (h - 18.0 + _rand((k, 1, 1, 1)) * 6.0)
    band_h = 6.0 + _rand((k, 1, 1, 1)) * 7.0
    in_band_y = (ys >= band_y0) & (ys <= (band_y0 + band_h))
    # Create crisp rectilinear glyph-like vertical & horizontal bars inside the border band.
    bar_period = 6.0 + _rand((k, 1, 1, 1)) * 4.0
    bar_x = ((xs % bar_period) < 1.8) | ((torch.abs(ys - (band_y0 + 0.5 * band_h)) < 1.0) & ((xs % bar_period) < (0.72 * bar_period)))
    x_clip = (xs >= 6.0) & (xs <= (w - 6.0))
    printed_mask = (in_band_y & bar_x & x_clip).to(dtype) * has_printed
    pr_opacity = (0.30 + _rand((k, 1, 1, 1)) * 0.48) * printed_mask
    out_rgb = out_rgb * (1.0 - 0.85 * pr_opacity)

    # 3. Uneven desk cast shadows & directional illumination gradient.
    has_shadow = (_rand((k, 1, 1, 1)) < 0.75).to(dtype) * apply_clutter
    grad_x = (_rand((k, 1, 1, 1)) * 2.0 - 1.0) * 0.16
    grad_y = (_rand((k, 1, 1, 1)) * 2.0 - 1.0) * 0.16
    illum = (1.0 + grad_x * (xn - 0.5) + grad_y * (yn - 0.5)).clamp(0.75, 1.08)

    sh_cx = _rand((k, 1, 1, 1))
    sh_cy = _rand((k, 1, 1, 1))
    sh_rad = 0.22 + _rand((k, 1, 1, 1)) * 0.35
    sh_depth = (0.14 + _rand((k, 1, 1, 1)) * 0.28) * has_shadow
    blob = torch.exp(-(((xn - sh_cx) ** 2 + (yn - sh_cy) ** 2) / (sh_rad * sh_rad)))
    shadow_factor = (illum * (1.0 - sh_depth * blob)).clamp(0.45, 1.05)
    out_rgb = (out_rgb * shadow_factor).clamp(0.0, 1.0)
    shadow_occ = ((1.0 - shadow_factor).clamp(0.0, 1.0) * 1.6).clamp(0.0, 1.0)

    # 4. Slight paper rotation & isotropic scale jitter via batched affine_grid (applied jointly).
    if max_rot_deg > 0.0:
        angles = ((_rand((k,)) * 2.0 - 1.0) * max_rot_deg) * apply_clutter.view(k)
        scales = 1.0 + ((_rand((k,)) * 2.0 - 1.0) * 0.06) * apply_clutter.view(k)
        rad = angles * (math.pi / 180.0)
        cos_a = torch.cos(rad) / scales
        sin_a = torch.sin(rad) / scales
        theta = torch.zeros(k, 2, 3, device=device, dtype=torch.float32)
        theta[:, 0, 0] = cos_a.float()
        theta[:, 0, 1] = -sin_a.float()
        theta[:, 1, 0] = sin_a.float()
        theta[:, 1, 1] = cos_a.float()
        grid = F.affine_grid(theta, size=[k, 3, h, w], align_corners=False)
        out_rgb = F.grid_sample(
            out_rgb.float(), grid, mode="bilinear", padding_mode="border", align_corners=False
        ).to(dtype)
        masks_cat = torch.cat([ruling_mask, printed_mask, shadow_occ], dim=1).float()
        masks_rot = F.grid_sample(
            masks_cat, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).to(dtype)
        ruling_mask, printed_mask, shadow_occ = masks_rot.chunk(3, dim=1)

    # 5. Subtle CMOS sensor noise.
    noise_sigma = 0.008 + _rand((k, 1, 1, 1)) * 0.015
    if generator is not None:
        noise = torch.randn(out_rgb.shape, device=device, dtype=torch.float32, generator=generator).to(dtype)
    else:
        noise = torch.randn_like(out_rgb)
    out_rgb = (out_rgb + noise * noise_sigma * apply_clutter).clamp(0.0, 1.0)
    return out_rgb, ruling_mask.clamp(0.0, 1.0), printed_mask.clamp(0.0, 1.0), shadow_occ.clamp(0.0, 1.0)


def _get_or_compute_record_mask(rec: WriterCharRecord) -> np.ndarray:
    """Return cached ``[96, 96]`` float32 soft stroke mask for a ``WriterCharRecord``."""
    if rec._cached_mask is not None:
        return rec._cached_mask
    if rec.offline_gray is not None:
        mask = _offline_gray_to_patch(rec.offline_gray, size=PATCH_SIZE)
    elif rec.raw_strokes:
        mask = _rasterize_strokes_fast(rec.raw_strokes, size=PATCH_SIZE, stroke_sigma_px=1.6)
    else:
        mask = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    rec._cached_mask = mask
    return mask


class WriterEpisodeDataset(Dataset):
    """Multi-worker PyTorch Dataset yielding text-disjoint writer enrollment/query mask tensors.

    Workers perform ONLY lightweight CPU mask lookup/packing; ALL heavy appearance,
    pen-morphology, clutter synthesis, DropSegment, and skeleton computation runs
    vectorized on CUDA for >80% A100 utilization.
    """

    def __init__(
        self,
        writers: Mapping[str, List[WriterCharRecord]],
        *,
        min_enroll_chars: int = 20,
        max_enroll_chars: int = 50,
        query_chars: int = 16,
        max_lines: int = 8,
        epoch_multiplier: int = 32,
        seed: int = 42,
    ) -> None:
        self.writer_ids = sorted(writers.keys())
        self.writers = writers
        self.min_enroll_chars = int(min_enroll_chars)
        self.max_enroll_chars = min(int(max_enroll_chars), MAX_PATCHES)
        self.query_chars = min(int(query_chars), MAX_PATCHES)
        self.max_lines = min(int(max_lines), MAX_LINES)
        self.epoch_multiplier = max(1, int(epoch_multiplier))
        self.seed = int(seed)

        # Group each writer's records by text_hash once upfront for O(1) text-disjoint splits.
        self._by_hash: Dict[str, List[List[WriterCharRecord]]] = {}
        for wid in self.writer_ids:
            groups: Dict[str, List[WriterCharRecord]] = defaultdict(list)
            for r in writers[wid]:
                groups[r.text_hash].append(r)
            self._by_hash[wid] = list(groups.values())

    def __len__(self) -> int:
        return len(self.writer_ids) * self.epoch_multiplier

    def _pack_split(
        self,
        recs: Sequence[WriterCharRecord],
        max_p: int,
        rng: np.random.Generator,
    ) -> Dict[str, np.ndarray]:
        masks = np.zeros((max_p, 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        valid = np.zeros((max_p,), dtype=np.bool_)
        box_xyxy = np.zeros((max_p, 4), dtype=np.float32)
        line_id = np.full((max_p,), -1, dtype=np.int32)
        content_id = np.full((max_p,), -1, dtype=np.int32)
        content_conf = np.zeros((max_p,), dtype=np.float32)
        line_features = np.zeros((self.max_lines, LINE_FEATURE_DIM), dtype=np.float32)
        line_valid = np.zeros((self.max_lines,), dtype=np.bool_)
        stats_acc: List[np.ndarray] = []
        used_lines: set[int] = set()

        chars_per_line = max(4, int(math.ceil(max_p / float(max(self.max_lines, 1)))))
        for pi, rec in enumerate(recs[:max_p]):
            masks[pi, 0] = _get_or_compute_record_mask(rec)
            valid[pi] = True
            li = min(pi // chars_per_line, self.max_lines - 1)
            ci = pi % chars_per_line
            line_id[pi] = li
            used_lines.add(li)
            x0 = 32.0 + ci * 48.0
            y0 = 40.0 + li * 62.0
            box_xyxy[pi] = [x0, y0, x0 + 38.0, y0 + 42.0]
            # Drop content_id 50% of the time so encoder masters unknown content_id == -1.
            if rec.content_id >= 0 and rng.random() > 0.5:
                content_id[pi] = rec.content_id
                content_conf[pi] = 0.9
            stats_acc.append(rec.geom_stats)

        geom_target = np.zeros((GEOM_STAT_DIM,), dtype=np.float32)
        if stats_acc:
            geom_target = np.mean(np.stack(stats_acc, axis=0), axis=0).astype(np.float32)
            for li in used_lines:
                line_valid[li] = True
                line_features[li, :GEOM_STAT_DIM] = geom_target
                line_features[li, GEOM_STAT_DIM] = float(li) / max(self.max_lines, 1)

        return {
            "masks": masks,
            "valid": valid,
            "box_xyxy": box_xyxy,
            "line_id": line_id,
            "content_id": content_id,
            "content_conf": content_conf,
            "line_features": line_features,
            "line_valid": line_valid,
            "geom_target": geom_target,
        }

    def __getitem__(self, index: int) -> Dict[str, Any]:
        w_idx = index % len(self.writer_ids)
        wid = self.writer_ids[w_idx]
        worker_info = torch.utils.data.get_worker_info()
        w_seed = self.seed + index * 1009 + (worker_info.seed if worker_info is not None else 0)
        rng = np.random.default_rng(w_seed % (2**32))

        groups = list(self._by_hash[wid])
        rng.shuffle(groups)
        split_idx = max(1, int(round(0.65 * len(groups))))
        if split_idx >= len(groups):
            split_idx = max(1, len(groups) - 1)
        n_en = int(rng.integers(self.min_enroll_chars, max(self.min_enroll_chars + 1, self.max_enroll_chars + 1)))
        en_recs = [r for grp in groups[:split_idx] for r in grp][:n_en]
        qu_recs = [r for grp in groups[split_idx:] for r in grp][: self.query_chars]

        en_pack = self._pack_split(en_recs, self.max_enroll_chars, rng)
        qu_pack = self._pack_split(qu_recs, self.query_chars, rng)
        return {
            "writer_idx": w_idx,
            **{f"en_{k}": v for k, v in en_pack.items()},
            **{f"qu_{k}": v for k, v in qu_pack.items()},
        }


def gpu_compose_episode_batch(
    masks: torch.Tensor,
    valid: torch.Tensor,
    box_xyxy: torch.Tensor,
    line_id: torch.Tensor,
    content_id: torch.Tensor,
    content_conf: torch.Tensor,
    line_features: torch.Tensor,
    line_valid: torch.Tensor,
    *,
    clutter_prob: float = 0.0,
    max_rot_deg: float = 6.0,
    randomize_appearance: bool = True,
    force_degraded_pencil: bool = False,
) -> ReferenceBatch:
    """Vectorized GPU-native appearance, pen-morphology & clutter composition into ``ReferenceBatch``.

    Eliminates 1-thread CPU PIL bottlenecks by compositing ink color, pen stroke width/grain,
    ruling lines, printed border distractions, desk shadows, rotation, and soft skeletons
    directly on CUDA tensors.
    """
    b, n, _, h, w = masks.shape
    device, dtype = masks.device, masks.dtype
    v_img = valid[:, :, None, None, None]
    hw = torch.where(v_img, masks.clamp(0.0, 1.0), torch.zeros_like(masks))

    if force_degraded_pencil:
        # Stress-test W1-CrossMaterial query mode: faint grainy pencil + heavy homework clutter.
        grain = 0.72 + 0.28 * torch.rand(b, n, 1, h, w, device=device, dtype=dtype)
        hw_mod = (hw * 0.42 * grain).clamp(0.0, 1.0)
        ink_col = torch.tensor([0.28, 0.28, 0.29], device=device, dtype=dtype).view(1, 1, 3, 1, 1).expand(b, 1, 3, 1, 1)
        bg_col = torch.tensor([0.92, 0.89, 0.82], device=device, dtype=dtype).view(1, 1, 3, 1, 1).expand(b, 1, 3, 1, 1)
    elif randomize_appearance:
        # Randomize stroke thickness (dilation/erosion) & pen density across writers on GPU.
        flat = hw.reshape(b * n, 1, h, w)
        dilated = F.max_pool2d(F.pad(flat, (1, 1, 1, 1), mode="replicate"), 3, stride=1).reshape(b, n, 1, h, w)
        eroded = -F.max_pool2d(F.pad(-flat, (1, 1, 1, 1), mode="replicate"), 3, stride=1).reshape(b, n, 1, h, w)
        morph_w = torch.rand(b, 1, 1, 1, 1, device=device, dtype=dtype)
        hw_mod = torch.where(
            morph_w < 0.33,
            0.5 * hw + 0.5 * dilated,
            torch.where(morph_w < 0.66, hw, 0.55 * hw + 0.45 * eroded),
        )
        # Occasional faint pencil density scaling with paper-grain modulation.
        is_faint = (torch.rand(b, 1, 1, 1, 1, device=device, dtype=dtype) < 0.25).to(dtype)
        faint_scale = 0.35 + 0.30 * torch.rand(b, 1, 1, 1, 1, device=device, dtype=dtype)
        grain = 0.78 + 0.22 * torch.rand(b, n, 1, h, w, device=device, dtype=dtype)
        hw_mod = (hw_mod * (1.0 - is_faint + is_faint * faint_scale * grain)).clamp(0.0, 1.0)

        palette = torch.tensor(_INK_PALETTE_LINEAR, device=device, dtype=dtype)
        bg_pal = torch.tensor(_PAPER_BG_LINEAR, device=device, dtype=dtype)
        ink_idx = torch.randint(0, len(_INK_PALETTE_LINEAR), (b,), device=device)
        bg_idx = torch.randint(0, len(_PAPER_BG_LINEAR), (b,), device=device)
        ink_col = palette[ink_idx].view(b, 1, 3, 1, 1)
        bg_col = bg_pal[bg_idx].view(b, 1, 3, 1, 1)
    else:
        hw_mod = hw
        ink_col = torch.tensor([0.04, 0.05, 0.14], device=device, dtype=dtype).view(1, 1, 3, 1, 1).expand(b, 1, 3, 1, 1)
        bg_col = torch.tensor([0.96, 0.955, 0.94], device=device, dtype=dtype).view(1, 1, 3, 1, 1).expand(b, 1, 3, 1, 1)

    rgb = (bg_col * (1.0 - hw_mod) + ink_col * hw_mod).clamp(0.0, 1.0)
    occ = torch.zeros(b, n, 1, h, w, device=device, dtype=dtype)

    if clutter_prob > 0.0 or force_degraded_pencil:
        eff_prob = 1.0 if force_degraded_pencil else clutter_prob
        flat_rgb = rgb.reshape(b * n, 3, h, w)
        clut_rgb, _, _, shadow_occ = synthesize_messy_homework_clutter_gpu(
            flat_rgb,
            clutter_prob=eff_prob,
            max_rot_deg=max_rot_deg,
        )
        rgb = clut_rgb.reshape(b, n, 3, h, w)
        occ = shadow_occ.reshape(b, n, 1, h, w)
    elif randomize_appearance:
        occ = torch.rand(b, n, 1, 1, 1, device=device, dtype=dtype) * 0.12
        occ = occ.expand(b, n, 1, h, w)

    rgb = torch.where(v_img, rgb, torch.zeros_like(rgb))
    hw_final = torch.where(v_img, hw_mod, torch.zeros_like(hw_mod))
    occ = torch.where(v_img, occ, torch.zeros_like(occ))
    skel = compute_soft_skeleton(hw_final)

    return ReferenceBatch(
        rgb=rgb,
        handwriting=hw_final,
        occlusion=occ,
        valid=valid,
        box_xyxy=box_xyxy,
        line_id=line_id,
        content_id=content_id,
        content_conf=content_conf,
        skeleton=skel,
        line_features=line_features,
        line_valid=line_valid,
    )


def build_counterfactual_reference_batches(
    pipeline: EnrollmentPipeline,
    motor_irs: Sequence[MotorIR],
    *,
    rng: np.random.Generator,
    device: torch.device,
    use_r2: bool = True,
    apply_camera: bool = True,
    samples_per_segment: int = 12,
    clutter_prob: float = 0.75,
    max_rot_deg: float = 6.0,
) -> Tuple[
    ReferenceBatch,
    ReferenceBatch,
    ReferenceBatch,
    List[MaterialPosterior],
    List[MaterialPosterior],
    List[PenType],
    List[PenType],
    torch.Tensor,
]:
    """Render identical trajectories across counterfactual materials + messy clutter via ``render_counterfactual_tiles``.

    Injects GPU-batched realistic homework/exam clutter (ruling lines, faint printed border
    distractions, desk cast shadows, slight rotation) onto counterfactual views so BOTH
    ``SoftSegmentationNet`` and ``ReferenceEncoder`` train directly against real smartphone clutter.

    Returns:
      ``(ref_a, ref_b, ref_swap, mats_a, mats_b, pens_a, pens_b, seg_aux_loss)``
    """
    k = len(motor_irs)
    mats_a: List[MaterialPosterior] = []
    mats_b: List[MaterialPosterior] = []
    pens_a: List[PenType] = []
    pens_b: List[PenType] = []
    bgs_a: List[Tuple[float, float, float]] = []
    bgs_b: List[Tuple[float, float, float]] = []

    for _ in range(k):
        ma, pa, bga = sample_random_material(rng, device=device)
        # Ensure counterfactual material B uses a DIFFERENT pen type!
        other_pens = [p for p in PenType if p != pa]
        pb_choice = other_pens[int(rng.integers(0, len(other_pens)))]
        mb, pb, bgb = sample_random_material(rng, pen_type=pb_choice, device=device)
        mats_a.append(ma)
        mats_b.append(mb)
        pens_a.append(pa)
        pens_b.append(pb)
        bgs_a.append(bga)
        bgs_b.append(bgb)

    tiles_a_list: List[torch.Tensor] = []
    tiles_b_list: List[torch.Tensor] = []
    tiles_swap_list: List[torch.Tensor] = []

    # 12mm x 12mm tile at 203.2 DPI == exact 96x96 pixels!
    tile_dpi = 203.2
    with torch.no_grad(), torch.amp.autocast(device_type=device.type, enabled=False):
        for i, mir in enumerate(motor_irs):
            swap_idx = (i + 1) % k
            seed_base = int(rng.integers(1, 100_000))
            rendered = render_counterfactual_tiles(
                mir,
                materials=[mats_a[i], mats_b[i], mats_b[swap_idx]],
                backgrounds=[bgs_a[i], bgs_b[i], bgs_b[swap_idx]],
                seeds=[seed_base, seed_base + 17, seed_base + 31],
                tile_origin_mm=(0.0, 0.0),
                tile_size_px=(PATCH_SIZE, PATCH_SIZE),
                dpi=tile_dpi,
                use_r2=use_r2,
                apply_camera=apply_camera,
                apply_jpeg=False,
                samples_per_segment=samples_per_segment,
                device=device,
            )  # [3, 3, 96, 96]
            tiles_a_list.append(rendered[0])
            tiles_b_list.append(rendered[1])
            tiles_swap_list.append(rendered[2])

    seg_losses: List[torch.Tensor] = []

    def _tiles_to_ref(tiles_list: List[torch.Tensor], add_clutter: bool) -> ReferenceBatch:
        # Segment end-to-end through SoftSegmentationNet so L_inv + L_seg backprop cleanly!
        stack_rgb = torch.stack(tiles_list, dim=0)  # [K, 3, 96, 96]
        if add_clutter and clutter_prob > 0.0:
            clut_rgb, gt_rule, gt_print, gt_occ = synthesize_messy_homework_clutter_gpu(
                stack_rgb,
                clutter_prob=clutter_prob,
                max_rot_deg=max_rot_deg,
            )
            seg = pipeline.preprocessor.segmenter(clut_rgb)
            # Auxiliary continuous soft-segmentation supervision in FP32 against synthetic clutter.
            with torch.amp.autocast(device_type=device.type, enabled=False):
                l_seg = (
                    F.l1_loss(seg.ruling_grid.float(), gt_rule.float())
                    + F.l1_loss(seg.printed_text.float(), gt_print.float())
                    + F.l1_loss(seg.occlusion.float(), gt_occ.float())
                )
            seg_losses.append(l_seg)
            used_rgb = clut_rgb
        else:
            seg = pipeline.preprocessor.segmenter(stack_rgb)
            used_rgb = stack_rgb

        hw = seg.handwriting.unsqueeze(1)  # [K, 1, 1, 96, 96]
        occ = seg.occlusion.unsqueeze(1)
        skel = compute_soft_skeleton(hw)
        return ReferenceBatch(
            rgb=used_rgb.unsqueeze(1),
            handwriting=hw,
            occlusion=occ,
            valid=torch.ones(k, 1, dtype=torch.bool, device=device),
            box_xyxy=torch.tensor([[[10.0, 10.0, 86.0, 86.0]]], device=device).expand(k, 1, 4).clone(),
            line_id=torch.zeros(k, 1, dtype=torch.int32, device=device),
            content_id=torch.full((k, 1), -1, dtype=torch.int32, device=device),
            content_conf=torch.zeros(k, 1, dtype=torch.float32, device=device),
            skeleton=skel,
            line_features=torch.zeros(k, 1, LINE_FEATURE_DIM, dtype=torch.float32, device=device),
            line_valid=torch.zeros(k, 1, dtype=torch.bool, device=device),
        )

    # View A: clean physical pen render; View B & Swap: opposing pen + messy homework clutter!
    ref_a = _tiles_to_ref(tiles_a_list, add_clutter=False)
    ref_b = _tiles_to_ref(tiles_b_list, add_clutter=True)
    ref_swap = _tiles_to_ref(tiles_swap_list, add_clutter=True)
    seg_aux_loss = (
        torch.stack(seg_losses).mean()
        if seg_losses
        else torch.zeros((), device=device, dtype=ref_a.rgb.dtype)
    )
    return ref_a, ref_b, ref_swap, mats_a, mats_b, pens_a, pens_b, seg_aux_loss


# ---------------------------------------------------------------------------
# Auxiliary Training Heads & Losses (Breakthrough I E02 + Breakthrough III E05)
# ---------------------------------------------------------------------------


class EnrollmentAuxHeads(nn.Module):
    """Training-only metric/gesture/geometry supervision heads (kept outside inference contract)."""

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        # Gesture dictionary summary projection: 96x32 weighted mean/precision -> 128-D
        self.gesture_pool_proj = nn.Sequential(
            nn.Linear(32 * 2, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
        )
        self.full_id_proj = nn.Sequential(
            nn.LayerNorm(256 + 128 + 32 + 32),
            nn.Linear(256 + 128 + 32 + 32, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.global_only_id_proj = nn.Sequential(
            nn.LayerNorm(256 + 32 + 32),
            nn.Linear(256 + 32 + 32, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.geom_stat_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.SiLU(),
            nn.Linear(64, GEOM_STAT_DIM),
        )
        self.log_temp = nn.Parameter(torch.tensor(math.log(0.10)))

    def writer_embedding(self, w: WriterPosterior, *, global_only: bool) -> torch.Tensor:
        gm = w.global_mean
        rh = w.rhythm
        cs = w.constraint_style
        assert isinstance(gm, torch.Tensor) and isinstance(rh, torch.Tensor) and isinstance(cs, torch.Tensor)
        if global_only:
            raw = torch.cat([gm, rh, cs], dim=-1)
            emb = self.global_only_id_proj(raw)
        else:
            ev = w.gesture_evidence  # [B, 96]
            g_m = w.gesture_mean     # [B, 96, 32]
            g_lv = w.gesture_logvar  # [B, 96, 32]
            assert isinstance(ev, torch.Tensor) and isinstance(g_m, torch.Tensor) and isinstance(g_lv, torch.Tensor)
            with torch.amp.autocast(device_type=gm.device.type, enabled=False):
                ev_f = ev.float()
                ev_w = ev_f / ev_f.sum(dim=-1, keepdim=True).clamp(min=1e-6)  # [B, 96]
                pooled_mean = (g_m.float() * ev_w.unsqueeze(-1)).sum(dim=1)  # [B, 32]
                pooled_prec = (torch.exp(-g_lv.float().clamp(-4.0, 4.0)) * ev_w.unsqueeze(-1)).sum(dim=1)  # [B, 32]
                g_in = torch.cat([pooled_mean, torch.log1p(pooled_prec)], dim=-1)
            g_feat = self.gesture_pool_proj(g_in.to(dtype=gm.dtype))
            raw = torch.cat([gm, g_feat, rh, cs], dim=-1)
            emb = self.full_id_proj(raw)
        return F.normalize(emb.float(), dim=-1)

    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp.float()).clamp(0.03, 0.25)


def compute_gesture_predictive_nll(
    enroll_writer: WriterPosterior,
    query_evidence: GestureEvidence,
    *,
    detach_query: bool = False,
) -> torch.Tensor:
    """Breakthrough I core loss: exact FP32 posterior predictive Gaussian NLL of unseen-text gestures.

    Uses the conjugate posterior predictive variance ``var_pred = var_post + var_obs`` (>= 0.05)
    and direct non-negative squared residuals ``(y - mu)^2`` strictly in FP32 so BF16
    catastrophic cancellation and epistemic variance collapse are mathematically impossible
    (strict lower bound ``0.5 * log(0.05) = -1.498``).
    """
    mu_raw = enroll_writer.gesture_mean
    lv_raw = enroll_writer.gesture_logvar
    assert isinstance(mu_raw, torch.Tensor) and isinstance(lv_raw, torch.Tensor)
    fam_p_raw = query_evidence.family_prob
    y_raw = query_evidence.mean
    obs_lv_raw = query_evidence.logvar
    rel_raw = query_evidence.reliability
    val_raw = query_evidence.valid
    assert isinstance(fam_p_raw, torch.Tensor) and isinstance(y_raw, torch.Tensor)
    assert isinstance(obs_lv_raw, torch.Tensor) and isinstance(rel_raw, torch.Tensor) and isinstance(val_raw, torch.Tensor)

    with torch.amp.autocast(device_type=mu_raw.device.type, enabled=False):
        mu = mu_raw.float()                                # [B, 96, 32]
        post_lv = lv_raw.float().clamp(-4.0, 4.0)          # [B, 96, 32]
        fam_p = fam_p_raw.float().detach()                 # [B, M, 96]
        y = y_raw.float()                                  # [B, M, 32]
        obs_lv = obs_lv_raw.float().clamp(-3.0, 4.0)       # [B, M, 32]
        if detach_query:
            y = y.detach()
            obs_lv = obs_lv.detach()
        rel = rel_raw.float().detach()                     # [B, M]
        val = val_raw.detach()                             # [B, M]

        w = torch.where(val, rel, torch.zeros_like(rel)).clamp(0.0, 1.0).unsqueeze(-1) * fam_p  # [B, M, 96]
        w_sum = w.sum().clamp(min=1e-6)

        # Exact posterior predictive variance: epistemic var_post + aleatoric var_obs.
        # Direct squared residual (y - mu)^2 >= 0 eliminates t1 + t2 + t3 cancellation completely.
        var_pred = (torch.exp(post_lv).unsqueeze(1) + torch.exp(obs_lv).unsqueeze(2)).clamp(min=0.05)  # [B, M, 96, 32]
        diff_sq = (y.unsqueeze(2) - mu.unsqueeze(1)).pow(2)                                            # [B, M, 96, 32]
        nll_per_obs_fam = (0.5 * (torch.log(var_pred) + diff_sq / var_pred)).mean(dim=-1)              # [B, M, 96]
        nll = (w * nll_per_obs_fam).sum() / w_sum
        return nll


def compute_gesture_dictionary_contrastive_loss(
    enroll_writer: WriterPosterior,
    query_writer: WriterPosterior,
    *,
    temp: float = 0.5,
) -> torch.Tensor:
    """Pairwise Bayesian 96x32 dictionary InfoNCE loss in FP32.

    Computes evidence-weighted variance-normalized squared distance between enrollment
    and query gesture posteriors across the batch ``[B, B]``. Prevents scale collapse
    of ``gesture_mean`` (unlike scale-invariant cosine alone) while directly optimizing
    writer-discriminative separation across all 96 gesture families.
    """
    e_m_raw = enroll_writer.gesture_mean
    q_m_raw = query_writer.gesture_mean
    e_lv_raw = enroll_writer.gesture_logvar
    q_lv_raw = query_writer.gesture_logvar
    e_ev_raw = enroll_writer.gesture_evidence
    q_ev_raw = query_writer.gesture_evidence
    assert (
        isinstance(e_m_raw, torch.Tensor)
        and isinstance(q_m_raw, torch.Tensor)
        and isinstance(e_lv_raw, torch.Tensor)
        and isinstance(q_lv_raw, torch.Tensor)
        and isinstance(e_ev_raw, torch.Tensor)
        and isinstance(q_ev_raw, torch.Tensor)
    )
    b = e_m_raw.shape[0]
    if b < 2:
        return torch.zeros((), device=e_m_raw.device, dtype=torch.float32)

    with torch.amp.autocast(device_type=e_m_raw.device.type, enabled=False):
        e_m = e_m_raw.float()                              # [B, 96, 32]
        q_m = q_m_raw.float()                              # [B, 96, 32]
        e_var = torch.exp(e_lv_raw.float().clamp(-4.0, 4.0))
        q_var = torch.exp(q_lv_raw.float().clamp(-4.0, 4.0))
        e_ev = e_ev_raw.float().clamp(min=0.0)             # [B, 96]
        q_ev = q_ev_raw.float().clamp(min=0.0)             # [B, 96]

        # Symmetric predictive squared Mahalanobis distance [B, B, 96] (only ~0.8 MB for B=8).
        diff_sq = (e_m.unsqueeze(1) - q_m.unsqueeze(0)).pow(2)                      # [B, B, 96, 32]
        var_sum = (e_var.unsqueeze(1) + q_var.unsqueeze(0)).clamp(min=0.10)         # [B, B, 96, 32]
        fam_dist = (diff_sq / var_sum).mean(dim=-1)                                 # [B, B, 96]

        joint_w = torch.sqrt((e_ev.unsqueeze(1) * q_ev.unsqueeze(0)).clamp(min=0.0) + 1e-8)
        pair_dist = (fam_dist * joint_w).sum(dim=-1) / joint_w.sum(dim=-1).clamp(min=1e-6)  # [B, B]

        logits = -pair_dist / float(temp)
        labels = torch.arange(b, device=e_m.device, dtype=torch.long)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def compute_material_supervision_loss(
    pred: MaterialPosterior,
    targets: Sequence[MaterialPosterior],
    target_pens: Sequence[PenType],
) -> torch.Tensor:
    """Supervised E05 material loss on pen type, linear-RGB ink, and 24-D parameters (FP32)."""
    device = pred.pen_logits.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        pen_ids = torch.tensor([int(p) for p in target_pens], dtype=torch.long, device=device)
        tgt_ink = torch.cat([t.ink_rgb_linear.to(device=device, dtype=torch.float32) for t in targets], dim=0)
        tgt_params = torch.cat([t.params.to(device=device, dtype=torch.float32) for t in targets], dim=0)

        p_logits = pred.pen_logits.float()
        p_ink = pred.ink_rgb_linear.float()
        p_params = pred.params.float()
        lv = pred.logvar.float().clamp(-4.0, 4.0)

        l_pen = F.cross_entropy(p_logits, pen_ids)
        l_ink = F.l1_loss(p_ink, tgt_ink) + F.mse_loss(p_ink, tgt_ink)
        l_params = 0.5 * (lv + (p_params - tgt_params).pow(2) * torch.exp(-lv)).mean()
        return l_pen + 4.0 * l_ink + 0.25 * l_params


# ---------------------------------------------------------------------------
# E02 & E05 Evaluation with Writer-Bootstrap 95% CIs
# ---------------------------------------------------------------------------


def compute_posterior_similarity_matrix(
    enroll_list: Sequence[WriterPosterior],
    query_list: Sequence[WriterPosterior],
    *,
    aux_heads: Optional[EnrollmentAuxHeads] = None,
    global_only: bool = False,
) -> np.ndarray:
    """Compute ``[N_w, N_w]`` writer similarity matrix across held-out unseen writers.

    Combines learned embedding similarity with direct Bayesian 96x32 Motor Dictionary
    family-level similarity when ``global_only=False``.
    """
    n_w = len(enroll_list)
    if n_w == 0:
        return np.zeros((0, 0), dtype=np.float64)

    with torch.no_grad():
        if aux_heads is not None:
            e_embs = torch.cat(
                [aux_heads.writer_embedding(w, global_only=global_only) for w in enroll_list], dim=0
            )
            q_embs = torch.cat(
                [aux_heads.writer_embedding(w, global_only=global_only) for w in query_list], dim=0
            )
            sim_emb = (e_embs @ q_embs.T).cpu().numpy().astype(np.float64)
        else:
            e_g = torch.cat([F.normalize(w.global_mean, dim=-1) for w in enroll_list], dim=0)
            q_g = torch.cat([F.normalize(w.global_mean, dim=-1) for w in query_list], dim=0)
            sim_emb = (e_g @ q_g.T).cpu().numpy().astype(np.float64)

        if global_only:
            return sim_emb

        # Direct Breakthrough I 96x32 precision-weighted gesture dictionary similarity.
        e_gm = torch.cat([w.gesture_mean for w in enroll_list], dim=0)     # [N, 96, 32]
        q_gm = torch.cat([w.gesture_mean for w in query_list], dim=0)      # [N, 96, 32]
        e_ev = torch.cat([w.gesture_evidence for w in enroll_list], dim=0) # [N, 96]
        q_ev = torch.cat([w.gesture_evidence for w in query_list], dim=0)  # [N, 96]

        e_norm = F.normalize(e_gm, dim=-1)  # [N, 96, 32]
        q_norm = F.normalize(q_gm, dim=-1)  # [N, 96, 32]
        # Pairwise per-family cosine [N, N, 96]
        fam_cos = torch.einsum("ifd,jfd->ijf", e_norm, q_norm)
        joint_w = torch.sqrt((e_ev.unsqueeze(1) * q_ev.unsqueeze(0)).clamp(min=0.0))  # [N, N, 96]
        w_sum = joint_w.sum(dim=-1)
        sim_gest = torch.where(
            w_sum > 1e-6,
            (fam_cos * joint_w).sum(dim=-1) / w_sum.clamp(min=1e-6),
            torch.zeros_like(w_sum),
        ).cpu().numpy().astype(np.float64)

    return 0.65 * sim_emb + 0.35 * sim_gest


def _compute_eer_auc_tar(genuine: np.ndarray, impostor: np.ndarray) -> Tuple[float, float, float]:
    """Compute exact (EER, ROC-AUC, TAR@FAR=1e-2) from genuine and impostor score vectors."""
    if genuine.size == 0 or impostor.size == 0:
        return 0.5, 0.5, 0.0
    scores = np.concatenate([genuine, impostor])
    labels = np.concatenate([np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)])
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    tp = np.cumsum(y == 1).astype(np.float64)
    fp = np.cumsum(y == 0).astype(np.float64)
    tpr = tp / float(genuine.size)
    fpr = fp / float(impostor.size)
    fnr = 1.0 - tpr

    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))

    tpr_ext = np.concatenate([[0.0], tpr, [1.0]])
    fpr_ext = np.concatenate([[0.0], fpr, [1.0]])
    auc = float(np.sum(0.5 * (tpr_ext[1:] + tpr_ext[:-1]) * np.diff(fpr_ext)))

    valid_tar = tpr[fpr <= 0.01]
    tar_at_1e2 = float(valid_tar[-1]) if valid_tar.size > 0 else 0.0
    return eer, auc, tar_at_1e2


def compute_matrix_metrics(
    sim: np.ndarray,
    *,
    writer_indices: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute EER, AUC, TAR@FAR=1e-2, Rank-1, and Rank-5 from ``sim[N_w, N_w]``."""
    n = sim.shape[0]
    if n < 2:
        return {"eer": 0.5, "auc": 0.5, "tar_at_far_1e2": 0.0, "rank1": 0.0, "rank5": 0.0}

    genuine = np.diag(sim)
    if writer_indices is None:
        mask = ~np.eye(n, dtype=bool)
    else:
        # Exclude duplicate resampled writers from impostors during writer bootstrap!
        mask = writer_indices[:, None] != writer_indices[None, :]
    impostor = sim[mask]
    eer, auc, tar = _compute_eer_auc_tar(genuine, impostor)

    # Closed-set Rank-1 / Rank-5 identification over unique gallery items
    if writer_indices is None:
        ranks = np.argsort(-sim, axis=1)
        targets = np.arange(n)[:, None]
        rank1 = float(np.mean(ranks[:, 0] == np.arange(n)))
        k5 = min(5, n)
        rank5 = float(np.mean(np.any(ranks[:, :k5] == targets, axis=1)))
    else:
        # In bootstrap sample, match each row against unique writer gallery entries.
        uniq_idx, first_pos = np.unique(writer_indices, return_index=True)
        sub = sim[:, first_pos]  # [n, n_uniq]
        ranks = np.argsort(-sub, axis=1)
        pos_map = {int(w): p for p, w in enumerate(uniq_idx)}
        tgt_pos = np.array([pos_map[int(w)] for w in writer_indices], dtype=np.int32)
        rank1 = float(np.mean(ranks[:, 0] == tgt_pos))
        k5 = min(5, sub.shape[1])
        rank5 = float(np.mean(np.any(ranks[:, :k5] == tgt_pos[:, None], axis=1)))

    return {
        "eer": eer,
        "auc": auc,
        "tar_at_far_1e2": tar,
        "rank1": rank1,
        "rank5": rank5,
    }


def bootstrap_writer_cis(
    sim: np.ndarray,
    per_writer_nll: np.ndarray,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute point estimates and writer-level bootstrap 95% CIs across held-out writers."""
    n_w = sim.shape[0]
    point = compute_matrix_metrics(sim)
    point["gesture_nll"] = float(np.mean(per_writer_nll)) if per_writer_nll.size > 0 else float("nan")

    rng = np.random.default_rng(seed)
    boot_vals: Dict[str, List[float]] = {k: [] for k in point}
    if n_w >= 2 and n_bootstrap > 0:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n_w, size=n_w)
            sub_sim = sim[np.ix_(idx, idx)]
            m = compute_matrix_metrics(sub_sim, writer_indices=idx)
            m["gesture_nll"] = float(np.mean(per_writer_nll[idx])) if per_writer_nll.size > 0 else float("nan")
            for k, v in m.items():
                boot_vals[k].append(v)

    summary: Dict[str, Any] = {"num_writers": int(n_w), "n_bootstrap": int(n_bootstrap)}
    for k, val in point.items():
        arr = np.asarray(boot_vals[k], dtype=np.float64)
        if arr.size > 0 and np.all(np.isfinite(arr)):
            lo, hi = np.percentile(arr, [2.5, 97.5])
            summary[k] = {"point": float(val), "ci95": [float(lo), float(hi)]}
        else:
            summary[k] = {"point": float(val), "ci95": [float(val), float(val)]}
    return summary


def evaluate_e02_and_e05(
    pipeline: EnrollmentPipeline,
    aux_heads: EnrollmentAuxHeads,
    heldout_writers: Mapping[str, List[WriterCharRecord]],
    *,
    config: EnrollmentTrainConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Run full Breakthrough I (E02) and Breakthrough III (E05) held-out evaluation."""
    was_training = pipeline.training
    pipeline.eval()
    aux_heads.eval()
    eval_rng = np.random.default_rng(config.seed + 7919)

    writer_ids = sorted(heldout_writers.keys())
    enroll_posteriors: List[WriterPosterior] = []
    query_posteriors: List[WriterPosterior] = []
    query_cluttered_posteriors: List[WriterPosterior] = []
    per_writer_nll: List[float] = []
    logvar_20_list: List[float] = []
    logvar_40_list: List[float] = []
    cf_motor_irs: List[MotorIR] = []

    with torch.no_grad():
        for wid in writer_ids:
            recs = list(heldout_writers[wid])
            if len(recs) < 4:
                continue
            # Split strictly text-disjoint into enroll (20-50 chars) and unseen-text query.
            by_hash: Dict[str, List[WriterCharRecord]] = defaultdict(list)
            for r in recs:
                by_hash[r.text_hash].append(r)
            hashes = list(by_hash.keys())
            eval_rng.shuffle(hashes)

            split_idx = max(1, int(round(0.65 * len(hashes))))
            if split_idx >= len(hashes):
                split_idx = max(1, len(hashes) - 1)
            en_recs = [r for h in hashes[:split_idx] for r in by_hash[h]][: config.max_enroll_chars]
            qu_recs = [r for h in hashes[split_idx:] for r in by_hash[h]][: config.query_chars]
            if not en_recs or not qu_recs:
                continue

            ref_en, _ = records_to_reference_batch(
                [en_recs], max_patches=config.max_enroll_chars, device=device, rng=eval_rng, randomize_appearance=False
            )
            ref_qu, _ = records_to_reference_batch(
                [qu_recs], max_patches=config.query_chars, device=device, rng=eval_rng, randomize_appearance=False
            )
            # Cross-material cluttered query (faint pencil + ruling lines + shadows + rotation)
            # segmented through SoftSegmentationNet for W1-CrossMaterial stress check.
            ref_qu_clut = gpu_compose_episode_batch(
                ref_qu.handwriting,
                ref_qu.valid,
                ref_qu.box_xyxy,
                ref_qu.line_id,
                ref_qu.content_id,
                ref_qu.content_conf,
                ref_qu.line_features,
                ref_qu.line_valid,
                clutter_prob=1.0,
                max_rot_deg=config.clutter_max_rot_deg,
                randomize_appearance=False,
                force_degraded_pencil=True,
            )
            b_q, n_q = ref_qu_clut.batch_size, ref_qu_clut.num_patches
            seg_q = pipeline.preprocessor.segmenter(ref_qu_clut.rgb.reshape(b_q * n_q, 3, PATCH_SIZE, PATCH_SIZE))
            hw_q = seg_q.handwriting.reshape(b_q, n_q, 1, PATCH_SIZE, PATCH_SIZE)
            occ_q = seg_q.occlusion.reshape(b_q, n_q, 1, PATCH_SIZE, PATCH_SIZE)
            ref_qu_clut_seg = ReferenceBatch(
                rgb=ref_qu_clut.rgb,
                handwriting=hw_q,
                occlusion=occ_q,
                valid=ref_qu_clut.valid,
                box_xyxy=ref_qu_clut.box_xyxy,
                line_id=ref_qu_clut.line_id,
                content_id=ref_qu_clut.content_id,
                content_conf=ref_qu_clut.content_conf,
                skeleton=compute_soft_skeleton(hw_q),
                line_features=ref_qu_clut.line_features,
                line_valid=ref_qu_clut.line_valid,
            )

            w_en = pipeline.reference_encoder(ref_en)
            w_qu, ev_qu = pipeline.reference_encoder(ref_qu, return_evidence=True)
            w_qu_clut = pipeline.reference_encoder(ref_qu_clut_seg)
            assert isinstance(w_en, WriterPosterior) and isinstance(w_qu, WriterPosterior) and isinstance(w_qu_clut, WriterPosterior)

            enroll_posteriors.append(w_en)
            query_posteriors.append(w_qu)
            query_cluttered_posteriors.append(w_qu_clut)
            nll_val = float(compute_gesture_predictive_nll(w_en, ev_qu).item())
            per_writer_nll.append(nll_val)

            # Calibration check: compare posterior uncertainty at half vs full enrollment count.
            half_k = max(2, len(en_recs) // 2)
            if len(en_recs) >= 4:
                ref_half, _ = records_to_reference_batch(
                    [en_recs[:half_k]], max_patches=half_k, device=device, rng=eval_rng, randomize_appearance=False
                )
                w_half = pipeline.reference_encoder(ref_half)
                assert isinstance(w_half, WriterPosterior)
                logvar_20_list.append(float(w_half.gesture_logvar.mean().item()))
                logvar_40_list.append(float(w_en.gesture_logvar.mean().item()))

            # Collect online trajectories for E05 counterfactual tile evaluation.
            max_cf_eval = 4 if config.smoke else 8
            if len(cf_motor_irs) < max_cf_eval:
                for r in en_recs:
                    mir = r.get_motor_ir()
                    if mir is not None and mir.num_segments > 0:
                        cf_motor_irs.append(mir)
                        break

        # E02 writer-level bootstrap 95% CIs
        sim = compute_posterior_similarity_matrix(
            enroll_posteriors,
            query_posteriors,
            aux_heads=aux_heads,
            global_only=pipeline.global_only,
        )
        e02_metrics = bootstrap_writer_cis(
            sim,
            np.asarray(per_writer_nll, dtype=np.float64),
            n_bootstrap=config.n_bootstrap,
            seed=config.seed + 101,
        )

        # Invariant checks on the trained model: zero-evidence prior recovery & uncertainty shrinkage.
        prior_w = pipeline.motor_dictionary.prior_posterior(batch_size=1, device=device)
        zero_ev = GestureEvidence(
            family_prob=torch.zeros(1, 0, 96, device=device),
            mean=torch.zeros(1, 0, 32, device=device),
            logvar=torch.zeros(1, 0, 32, device=device),
            reliability=torch.zeros(1, 0, device=device),
            patch_id=torch.zeros(1, 0, dtype=torch.int32, device=device),
            valid=torch.zeros(1, 0, dtype=torch.bool, device=device),
        )
        zero_post = pipeline.motor_dictionary(zero_ev)
        zero_prior_diff = float((zero_post.gesture_mean - prior_w.gesture_mean).abs().max().item())
        e02_metrics["zero_evidence_prior_max_diff"] = zero_prior_diff
        e02_metrics["ablation_global_only"] = bool(pipeline.global_only)
        e02_metrics["prior_gesture_logvar_mean"] = float(prior_w.gesture_logvar.mean().item())
        if logvar_20_list:
            e02_metrics["enroll_20char_logvar_mean"] = float(np.mean(logvar_20_list))
            e02_metrics["enroll_full_logvar_mean"] = float(np.mean(logvar_40_list))

        # E05 Counterfactual Re-Rendering Disentanglement + Cross-Material Clutter Evaluation
        e05_metrics: Dict[str, Any] = {"num_cf_samples": len(cf_motor_irs)}
        if len(enroll_posteriors) >= 2 and len(query_cluttered_posteriors) == len(enroll_posteriors):
            sim_cm = compute_posterior_similarity_matrix(
                enroll_posteriors,
                query_cluttered_posteriors,
                aux_heads=aux_heads,
                global_only=pipeline.global_only,
            )
            cm_metrics = compute_matrix_metrics(sim_cm)
            e05_metrics["cross_material_clutter_eer"] = float(cm_metrics["eer"])
            e05_metrics["cross_material_clutter_rank1"] = float(cm_metrics["rank1"])

        if len(cf_motor_irs) >= 2:
            ref_a, ref_b, ref_swap, mats_a, mats_b, pens_a, pens_b, _ = build_counterfactual_reference_batches(
                pipeline,
                cf_motor_irs,
                rng=eval_rng,
                device=device,
                use_r2=config.cf_use_r2,
                apply_camera=config.cf_apply_camera,
                samples_per_segment=config.cf_samples_per_segment,
                clutter_prob=config.clutter_prob,
                max_rot_deg=config.clutter_max_rot_deg,
            )
            w_a = pipeline.reference_encoder(ref_a)
            w_b = pipeline.reference_encoder(ref_b)
            m_a = pipeline.material_estimator(ref_a)
            m_b = pipeline.material_estimator(ref_b)
            assert isinstance(w_a, WriterPosterior) and isinstance(w_b, WriterPosterior)

            cf_kl = float(
                (0.5 * (writer_posterior_kl(w_a, w_b) + writer_posterior_kl(w_b, w_a))).mean().item()
            )
            emb_a = aux_heads.writer_embedding(w_a, global_only=pipeline.global_only)
            emb_b = aux_heads.writer_embedding(w_b, global_only=pipeline.global_only)
            same_writer_cos = float((emb_a * emb_b).sum(dim=-1).mean().item())

            # Material prediction accuracy (4-class pen type + linear-RGB ink MAE)
            pred_pens = torch.cat([m_a.pen_logits.argmax(dim=-1), m_b.pen_logits.argmax(dim=-1)], dim=0)
            true_pens = torch.tensor(
                [int(p) for p in pens_a] + [int(p) for p in pens_b], device=device, dtype=torch.long
            )
            pen_acc = float((pred_pens == true_pens).float().mean().item())
            true_ink = torch.cat(
                [t.ink_rgb_linear.to(device) for t in mats_a] + [t.ink_rgb_linear.to(device) for t in mats_b],
                dim=0,
            )
            pred_ink = torch.cat([m_a.ink_rgb_linear, m_b.ink_rgb_linear], dim=0)
            ink_mae = float((pred_ink - true_ink).abs().mean().item())

            e05_metrics.update(
                {
                    "cf_writer_sym_kl": cf_kl,
                    "cf_same_writer_cosine": same_writer_cos,
                    "pen_type_accuracy": pen_acc,
                    "ink_rgb_linear_mae": ink_mae,
                }
            )

    if was_training:
        pipeline.train()
        aux_heads.train()
    return {"e02": e02_metrics, "e05": e05_metrics}


# ---------------------------------------------------------------------------
# Resumable Colab A100 BF16 Trainer
# ---------------------------------------------------------------------------


def build_optimizer(
    pipeline: EnrollmentPipeline,
    aux_heads: EnrollmentAuxHeads,
    config: EnrollmentTrainConfig,
) -> AdamW:
    """Decoupled AdamW excluding biases, norms, embeddings, and Bayesian priors from decay."""
    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    for prefix, mod in (("pipeline", pipeline), ("aux", aux_heads)):
        for name, param in mod.named_parameters():
            if not param.requires_grad:
                continue
            low = f"{prefix}.{name}".lower()
            if (
                param.ndim <= 1
                or name.endswith(".bias")
                or "norm" in low
                or "emb" in low
                or "prior" in low
                or "scale" in low
                or "logit" in low
            ):
                no_decay.append(param)
            else:
                decay.append(param)
    return AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=config.lr,
        betas=config.betas,
    )


def build_cosine_scheduler(optimizer: torch.optim.Optimizer, config: EnrollmentTrainConfig) -> LambdaLR:
    warmup = max(0, int(config.warmup_steps))
    total = max(1, int(config.max_steps))
    min_ratio = float(config.min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup) / float(total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


class EnrollmentTrainer:
    """Resumable BF16/FP32 trainer for OpenWriting's casual offline enrollment pipeline."""

    def __init__(
        self,
        config: EnrollmentTrainConfig,
        corpus: EnrollmentCorpus,
    ) -> None:
        self.config = config
        self.corpus = corpus
        self.corpus.assert_writer_disjoint()
        self.device = resolve_device(config.device)

        seed_everything(config.seed)
        self.pipeline = EnrollmentPipeline(
            preset=config.preset,
            segmentation_mode=config.segmentation_mode,
            global_only=config.ablation_global_only,
            gradient_checkpointing=config.gradient_checkpointing,
            drop_segment_prob=config.drop_segment_prob,
            drop_segment_max_blocks=config.drop_segment_max_blocks,
            drop_patch_prob=config.drop_patch_prob,
            device=self.device,
        )
        self.aux_heads = EnrollmentAuxHeads(embed_dim=256).to(self.device)
        self.disentangle_loss = DisentanglementLoss(
            lambda_inv=config.w_inv,
            lambda_swap=config.w_swap,
            lambda_ortho=config.w_ortho,
        )
        self.optimizer = build_optimizer(self.pipeline, self.aux_heads, config)
        self.scheduler = build_cosine_scheduler(self.optimizer, config)

        self.step: int = 0
        self.epoch: int = 0
        self.best_eer: float = float("inf")
        self._last_ckpt_time: float = time.monotonic()

        self._amp_enabled = bool(config.use_bf16) and (
            (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            or self.device.type == "cpu"
        )
        self._amp_dtype = torch.bfloat16 if self._amp_enabled else torch.float32
        self._train_writer_ids = sorted(corpus.train_writers.keys())
        self._step_rng = np.random.default_rng(config.seed + 17)

        # Multi-worker DataLoader when num_workers > 0 (fast A100 throughput >80% GPU util).
        self._episode_loader: Optional[DataLoader] = None
        self._episode_iter: Optional[Any] = None
        if config.num_workers > 0 and len(self._train_writer_ids) >= config.batch_size:
            ds = WriterEpisodeDataset(
                corpus.train_writers,
                min_enroll_chars=config.min_enroll_chars,
                max_enroll_chars=config.max_enroll_chars,
                query_chars=config.query_chars,
                seed=config.seed,
            )
            self._episode_loader = DataLoader(
                ds,
                batch_size=config.batch_size,
                shuffle=True,
                num_workers=config.num_workers,
                pin_memory=(self.device.type == "cuda"),
                persistent_workers=True,
                prefetch_factor=2,
                drop_last=True,
            )
            self._episode_iter = iter(self._episode_loader)

    def peak_vram_gb(self) -> float:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated(self.device)) / (1024.0**3)
        return 0.0

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically save full training state (model + aux + optimizer + scheduler + RNG)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        payload = {
            "step": self.step,
            "epoch": self.epoch,
            "best_eer": self.best_eer,
            "config": asdict(self.config),
            "pipeline": self.pipeline.state_dict(),
            "aux_heads": self.aux_heads.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "rng_state": capture_rng_state(),
            "step_rng_state": self._step_rng.bit_generator.state,
            "peak_vram_gb": self.peak_vram_gb(),
        }
        torch.save(payload, tmp)
        os.replace(tmp, target)
        self._last_ckpt_time = time.monotonic()
        return target

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore exact training state (model + aux + optimizer + scheduler + RNG)."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.pipeline.load_state_dict(ckpt["pipeline"])
        self.aux_heads.load_state_dict(ckpt["aux_heads"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.step = int(ckpt["step"])
        self.epoch = int(ckpt.get("epoch", 0))
        self.best_eer = float(ckpt.get("best_eer", float("inf")))
        if "rng_state" in ckpt:
            restore_rng_state(ckpt["rng_state"])
        if "step_rng_state" in ckpt:
            self._step_rng.bit_generator.state = ckpt["step_rng_state"]
        self._last_ckpt_time = time.monotonic()
        return self.step

    def _sample_writer_episode_batch(
        self,
        *,
        need_cf: bool = True,
    ) -> Tuple[ReferenceBatch, ReferenceBatch, torch.Tensor, List[MotorIR]]:
        """Sample ``B`` distinct train writers via multi-worker DataLoader + GPU clutter composition."""
        if self._episode_loader is not None:
            try:
                batch = next(self._episode_iter)  # type: ignore[arg-type]
            except StopIteration:
                self.epoch += 1
                self._episode_iter = iter(self._episode_loader)
                batch = next(self._episode_iter)
            non_blocking = self.device.type == "cuda"
            ref_en = gpu_compose_episode_batch(
                batch["en_masks"].to(self.device, non_blocking=non_blocking),
                batch["en_valid"].to(self.device, non_blocking=non_blocking),
                batch["en_box_xyxy"].to(self.device, non_blocking=non_blocking),
                batch["en_line_id"].to(self.device, non_blocking=non_blocking),
                batch["en_content_id"].to(self.device, non_blocking=non_blocking),
                batch["en_content_conf"].to(self.device, non_blocking=non_blocking),
                batch["en_line_features"].to(self.device, non_blocking=non_blocking),
                batch["en_line_valid"].to(self.device, non_blocking=non_blocking),
                clutter_prob=self.config.clutter_prob * 0.5,
                max_rot_deg=self.config.clutter_max_rot_deg,
                randomize_appearance=True,
            )
            ref_qu = gpu_compose_episode_batch(
                batch["qu_masks"].to(self.device, non_blocking=non_blocking),
                batch["qu_valid"].to(self.device, non_blocking=non_blocking),
                batch["qu_box_xyxy"].to(self.device, non_blocking=non_blocking),
                batch["qu_line_id"].to(self.device, non_blocking=non_blocking),
                batch["qu_content_id"].to(self.device, non_blocking=non_blocking),
                batch["qu_content_conf"].to(self.device, non_blocking=non_blocking),
                batch["qu_line_features"].to(self.device, non_blocking=non_blocking),
                batch["qu_line_valid"].to(self.device, non_blocking=non_blocking),
                clutter_prob=self.config.clutter_prob * 0.5,
                max_rot_deg=self.config.clutter_max_rot_deg,
                randomize_appearance=True,
            )
            qu_geom_stats = batch["qu_geom_target"].to(self.device, non_blocking=non_blocking)
            cf_mirs: List[MotorIR] = []
            if need_cf and self.config.cf_tiles_per_step > 0:
                for w_idx in batch["writer_idx"].tolist():
                    if len(cf_mirs) >= self.config.cf_tiles_per_step:
                        break
                    wid = self._train_writer_ids[int(w_idx) % len(self._train_writer_ids)]
                    recs = self.corpus.train_writers[wid]
                    # Draw from up to 16 online records per writer so MotorIR Bézier fits cache quickly.
                    pool_len = min(len(recs), 16)
                    r_pick = recs[int(self._step_rng.integers(0, pool_len))]
                    mir = r_pick.get_motor_ir()
                    if mir is not None and mir.num_segments > 0:
                        cf_mirs.append(mir)
            return ref_en, ref_qu, qu_geom_stats, cf_mirs

        b = min(self.config.batch_size, len(self._train_writer_ids))
        chosen = self._step_rng.choice(self._train_writer_ids, size=b, replace=False)

        n_enroll = int(
            self._step_rng.integers(
                self.config.min_enroll_chars,
                max(self.config.min_enroll_chars + 1, self.config.max_enroll_chars + 1),
            )
        )
        en_batch: List[List[WriterCharRecord]] = []
        qu_batch: List[List[WriterCharRecord]] = []
        cf_mirs = []

        for wid in chosen:
            recs = self.corpus.train_writers[str(wid)]
            by_hash: Dict[str, List[WriterCharRecord]] = defaultdict(list)
            for r in recs:
                by_hash[r.text_hash].append(r)
            hashes = list(by_hash.keys())
            self._step_rng.shuffle(hashes)
            split_idx = max(1, int(round(0.65 * len(hashes))))
            if split_idx >= len(hashes):
                split_idx = max(1, len(hashes) - 1)
            en_recs = [r for h in hashes[:split_idx] for r in by_hash[h]][:n_enroll]
            qu_recs = [r for h in hashes[split_idx:] for r in by_hash[h]][: self.config.query_chars]
            en_batch.append(en_recs)
            qu_batch.append(qu_recs)
            if need_cf and len(cf_mirs) < self.config.cf_tiles_per_step:
                for r in en_recs[:16]:
                    mir = r.get_motor_ir()
                    if mir is not None and mir.num_segments > 0:
                        cf_mirs.append(mir)
                        break

        ref_en_raw, _ = records_to_reference_batch(
            en_batch,
            max_patches=min(self.config.max_enroll_chars, MAX_PATCHES),
            device=self.device,
            rng=self._step_rng,
            randomize_appearance=True,
        )
        ref_qu_raw, qu_geom_stats = records_to_reference_batch(
            qu_batch,
            max_patches=min(self.config.query_chars, MAX_PATCHES),
            device=self.device,
            rng=self._step_rng,
            randomize_appearance=True,
        )
        ref_en = gpu_compose_episode_batch(
            ref_en_raw.handwriting,
            ref_en_raw.valid,
            ref_en_raw.box_xyxy,
            ref_en_raw.line_id,
            ref_en_raw.content_id,
            ref_en_raw.content_conf,
            ref_en_raw.line_features,
            ref_en_raw.line_valid,
            clutter_prob=self.config.clutter_prob * 0.5,
            max_rot_deg=self.config.clutter_max_rot_deg,
            randomize_appearance=True,
        )
        ref_qu = gpu_compose_episode_batch(
            ref_qu_raw.handwriting,
            ref_qu_raw.valid,
            ref_qu_raw.box_xyxy,
            ref_qu_raw.line_id,
            ref_qu_raw.content_id,
            ref_qu_raw.content_conf,
            ref_qu_raw.line_features,
            ref_qu_raw.line_valid,
            clutter_prob=self.config.clutter_prob * 0.5,
            max_rot_deg=self.config.clutter_max_rot_deg,
            randomize_appearance=True,
        )
        return ref_en, ref_qu, qu_geom_stats, cf_mirs

    def _compute_microbatch_loss(
        self,
        *,
        run_cf: bool = True,
        cf_loss_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ref_en, ref_qu, qu_geom_stats, cf_mirs = self._sample_writer_episode_batch(need_cf=run_cf)

        # Heavy encoder/backbone forward passes run in BF16 Tensor Cores;
        # all statistical losses (NLL, KL, InfoNCE, disentanglement) run strictly in FP32.
        with torch.amp.autocast(
            device_type=self.device.type,
            dtype=self._amp_dtype,
            enabled=self._amp_enabled,
        ):
            w_en, ev_en = self.pipeline.reference_encoder(ref_en, return_evidence=True)
            w_qu, ev_qu = self.pipeline.reference_encoder(ref_qu, return_evidence=True)
            assert isinstance(w_en, WriterPosterior) and isinstance(w_qu, WriterPosterior)

            emb_en = self.aux_heads.writer_embedding(w_en, global_only=self.config.ablation_global_only)
            emb_qu = self.aux_heads.writer_embedding(w_qu, global_only=self.config.ablation_global_only)
            pred_stats = self.aux_heads.geom_stat_head(emb_en)

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            # --- 1. Breakthrough I (E02): Writer identity + predictive gesture NLL + geom stats ---
            temp = self.aux_heads.temperature()
            logits = (emb_en.float() @ emb_qu.float().T) / temp
            labels = torch.arange(logits.shape[0], device=self.device, dtype=torch.long)
            l_id = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            # Held-out unseen-text geometry statistics prediction
            l_stat = F.smooth_l1_loss(pred_stats.float(), qu_geom_stats.float())

            # Predictive Gaussian gesture NLL + Bayesian dictionary contrastive loss (FP32)
            if self.config.ablation_global_only:
                l_gest = torch.zeros((), device=self.device, dtype=torch.float32)
                l_gest_id = torch.zeros((), device=self.device, dtype=torch.float32)
                l_bal = torch.zeros((), device=self.device, dtype=torch.float32)
            else:
                l_gest = compute_gesture_predictive_nll(w_en, ev_qu, detach_query=False)
                l_gest_id = compute_gesture_dictionary_contrastive_loss(w_en, w_qu)
                # Gesture family utilization entropy regularizer (encourages diverse 96-family usage)
                val_f = ev_en.valid.to(torch.float32).unsqueeze(-1)
                mean_p = (ev_en.family_prob.float() * val_f).sum(dim=(0, 1)) / val_f.sum().clamp(min=1.0)
                mean_p = mean_p.clamp(min=1e-6)
                ent = -(mean_p * torch.log(mean_p)).sum()
                l_bal = (math.log(96.0) - ent) / math.log(96.0)

            l_kl = self.pipeline.motor_dictionary.kl_to_prior(w_en).mean() / 256.0

        # --- 2. Breakthrough III (E05): Clutter-Robust Counterfactual Re-Rendering Disentanglement ---
        ran_cf = False
        if run_cf and len(cf_mirs) >= 2:
            ran_cf = True
            (
                ref_a,
                ref_b,
                ref_swap,
                mats_a,
                mats_b,
                pens_a,
                pens_b,
                l_seg,
            ) = build_counterfactual_reference_batches(
                self.pipeline,
                cf_mirs,
                rng=self._step_rng,
                device=self.device,
                use_r2=self.config.cf_use_r2,
                apply_camera=self.config.cf_apply_camera,
                samples_per_segment=self.config.cf_samples_per_segment,
                clutter_prob=self.config.clutter_prob,
                max_rot_deg=self.config.clutter_max_rot_deg,
            )
            with torch.amp.autocast(
                device_type=self.device.type,
                dtype=self._amp_dtype,
                enabled=self._amp_enabled,
            ):
                w_a = self.pipeline.reference_encoder(ref_a)
                w_b = self.pipeline.reference_encoder(ref_b)
                w_sw = self.pipeline.reference_encoder(ref_swap)
                m_a = self.pipeline.material_estimator(ref_a)
                m_b = self.pipeline.material_estimator(ref_b)
                m_sw = self.pipeline.material_estimator(ref_swap)
                assert isinstance(w_a, WriterPosterior) and isinstance(w_b, WriterPosterior) and isinstance(w_sw, WriterPosterior)

            with torch.amp.autocast(device_type=self.device.type, enabled=False):
                # Cyclic shift of target materials for L_swap consistency
                k_cf = len(cf_mirs)
                shift_idx = [(i + 1) % k_cf for i in range(k_cf)]
                m_b_shifted = MaterialPosterior(
                    pen_logits=m_b.pen_logits[shift_idx].detach(),
                    ink_rgb_linear=m_b.ink_rgb_linear[shift_idx].detach(),
                    params=m_b.params[shift_idx].detach(),
                    logvar=m_b.logvar[shift_idx].detach(),
                )
                dis = self.disentangle_loss(
                    writer_orig=w_a,
                    material_orig=m_a,
                    writer_mat_cf=w_b,
                    writer_swap=w_sw,
                    material_swap=m_sw,
                    writer_swap_target=w_a,
                    material_swap_target=m_b_shifted,
                )
                l_mat_sup = 0.5 * (
                    compute_material_supervision_loss(m_a, mats_a, pens_a)
                    + compute_material_supervision_loss(m_b, mats_b, pens_b)
                )
                l_dis_total = dis.total.float()
                l_seg = l_seg.float()
                l_inv_v = float(dis.l_inv.detach().item())
                l_swap_v = float(dis.l_swap.detach().item())
                l_seg_v = float(l_seg.detach().item())
        else:
            l_dis_total = torch.zeros((), device=self.device, dtype=torch.float32)
            l_mat_sup = torch.zeros((), device=self.device, dtype=torch.float32)
            l_seg = torch.zeros((), device=self.device, dtype=torch.float32)
            l_inv_v = 0.0
            l_swap_v = 0.0
            l_seg_v = 0.0

        with torch.amp.autocast(device_type=self.device.type, enabled=False):
            cf_block = l_dis_total + self.config.w_material * l_mat_sup + self.config.w_seg * l_seg
            total = (
                self.config.w_writer_id * l_id
                + self.config.w_gesture_pred * l_gest
                + self.config.w_gest_id * l_gest_id
                + self.config.w_geom_stat * l_stat
                + float(cf_loss_scale) * cf_block
                + self.config.w_prior_kl * l_kl
                + self.config.w_fam_balance * l_bal
            )

        metrics = {
            "total": float((total - (float(cf_loss_scale) - 1.0) * cf_block).detach().item()),
            "l_id": float(l_id.detach().item()),
            "l_gest": float(l_gest.detach().item()),
            "l_gest_id": float(l_gest_id.detach().item()),
            "l_stat": float(l_stat.detach().item()),
            "l_inv": l_inv_v,
            "l_swap": l_swap_v,
            "l_mat": float(l_mat_sup.detach().item()),
            "l_seg": l_seg_v,
            "l_kl": float(l_kl.detach().item()),
            "_ran_cf": 1.0 if ran_cf else 0.0,
        }
        return total, metrics

    def train_step(self) -> Dict[str, float]:
        """Execute one optimizer step (with gradient accumulation & BF16 autocast)."""
        self.pipeline.train()
        self.aux_heads.train()
        self.optimizer.zero_grad(set_to_none=True)

        accum = max(1, int(self.config.grad_accum_steps))
        cf_every = max(1, int(self.config.cf_every_steps))
        step_runs_cf = (self.config.cf_tiles_per_step >= 2) and ((self.step % cf_every) == 0)

        agg: Dict[str, float] = defaultdict(float)
        cf_keys = {"l_inv", "l_swap", "l_mat", "l_seg"}
        cf_metrics: Dict[str, float] = {}

        for micro_idx in range(accum):
            # Run physical counterfactual tile rendering at most ONCE per optimizer step
            # (micro_idx == 0) and scale its gradient by `accum` so effective weight is preserved
            # without paying `accum`-times redundant sequential tile rendering latency.
            run_cf_here = step_runs_cf and (micro_idx == 0)
            cf_scale = float(accum) if run_cf_here else 1.0
            loss, m = self._compute_microbatch_loss(run_cf=run_cf_here, cf_loss_scale=cf_scale)
            (loss / float(accum)).backward()
            ran_cf = m.pop("_ran_cf", 0.0) > 0.5
            for k, v in m.items():
                if k in cf_keys:
                    if ran_cf:
                        cf_metrics[k] = v
                else:
                    agg[k] += v / float(accum)

        for k in cf_keys:
            agg[k] = cf_metrics.get(k, 0.0)

        all_params = list(self.pipeline.parameters()) + list(self.aux_heads.parameters())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, self.config.grad_clip_norm).item())
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1

        out = dict(agg)
        out["grad_norm"] = grad_norm
        out["lr"] = float(self.scheduler.get_last_lr()[0])
        out["peak_vram_gb"] = self.peak_vram_gb()
        return out

    def fit(self) -> Dict[str, Any]:
        """Run full resumable training + periodic 15-min checkpointing + final E02/E05 evaluation."""
        out_dir = Path(self.config.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        latest_ckpt = out_dir / "latest.pt"
        best_ckpt = out_dir / "best.pt"

        if self.config.resume:
            resume_path = latest_ckpt if self.config.resume == "auto" else Path(self.config.resume)
            if resume_path.exists():
                restored = self.load_checkpoint(resume_path)
                print(f"[enrollment] Resumed from {resume_path} at step={restored}", flush=True)

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        t_start = time.monotonic()
        history: List[Dict[str, float]] = []

        while self.step < self.config.max_steps:
            step_t0 = time.monotonic()
            m = self.train_step()
            m["step"] = float(self.step)
            m["step_sec"] = time.monotonic() - step_t0
            history.append(m)

            if self.peak_vram_gb() > self.config.max_vram_gb:
                raise RuntimeError(
                    f"Peak VRAM {self.peak_vram_gb():.2f} GB exceeded budget {self.config.max_vram_gb:.2f} GB!"
                )

            if self.step == 1 or self.step % self.config.log_every_steps == 0 or self.step == self.config.max_steps:
                print(
                    f"[step {self.step}/{self.config.max_steps}] "
                    f"total={m['total']:.4f} id={m['l_id']:.3f} gest={m['l_gest']:.3f} "
                    f"gid={m.get('l_gest_id', 0.0):.3f} inv={m['l_inv']:.3f} mat={m['l_mat']:.3f} "
                    f"seg={m['l_seg']:.3f} gnorm={m['grad_norm']:.2f} lr={m['lr']:.2e} "
                    f"dt={m['step_sec']:.2f}s vram={m['peak_vram_gb']:.2f}GB",
                    flush=True,
                )

            # Time-based (15-min) or step-based atomic checkpointing.
            now = time.monotonic()
            if (now - self._last_ckpt_time) >= self.config.checkpoint_interval_sec or (
                self.config.checkpoint_every_steps > 0 and self.step % self.config.checkpoint_every_steps == 0
            ):
                self.save_checkpoint(latest_ckpt)

            # Periodic validation evaluation
            if (
                self.config.eval_every_steps > 0
                and self.step % self.config.eval_every_steps == 0
                and self.corpus.val_writers
            ):
                val_res = evaluate_e02_and_e05(
                    self.pipeline,
                    self.aux_heads,
                    self.corpus.val_writers,
                    config=self.config,
                    device=self.device,
                )
                val_eer = float(val_res["e02"]["eer"]["point"])
                val_r1 = float(val_res["e02"]["rank1"]["point"])
                val_gnll = float(val_res["e02"]["gesture_nll"]["point"])
                val_cm = float(val_res["e05"].get("cross_material_clutter_eer", float("nan")))
                val_pen = float(val_res["e05"].get("pen_type_accuracy", float("nan")))
                print(
                    f"[val step {self.step}] eer={val_eer:.4f} rank1={val_r1:.4f} "
                    f"gest_nll={val_gnll:.3f} cm_eer={val_cm:.4f} pen_acc={val_pen:.3f}",
                    flush=True,
                )
                if val_eer <= self.best_eer:
                    self.best_eer = val_eer
                    self.save_checkpoint(best_ckpt)

        self.save_checkpoint(latest_ckpt)

        # Final held-out unseen-writer E02 + E05 evaluation.
        eval_pool = self.corpus.test_writers if self.corpus.test_writers else self.corpus.val_writers
        final_eval = evaluate_e02_and_e05(
            self.pipeline,
            self.aux_heads,
            eval_pool,
            config=self.config,
            device=self.device,
        )
        if not best_ckpt.exists():
            self.save_checkpoint(best_ckpt)

        summary = {
            "ablation_global_only": bool(self.config.ablation_global_only),
            "preset": self.config.preset,
            "encoder_params": self.pipeline.reference_encoder.parameter_count(),
            "steps_completed": self.step,
            "elapsed_seconds": time.monotonic() - t_start,
            "peak_vram_gb": self.peak_vram_gb(),
            "dataset_counts": self.corpus.dataset_counts,
            "writer_counts": {
                "train": len(self.corpus.train_writers),
                "val": len(self.corpus.val_writers),
                "test_unseen": len(self.corpus.test_writers),
            },
            "manifest_audit_passed": self.corpus.manifest_audit_passed,
            "final_train_metrics": history[-1] if history else {},
            "evaluation": final_eval,
            "checkpoints": {
                "latest": str(latest_ckpt),
                "best": str(best_ckpt),
            },
        }
        (out_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return summary


def run_ablation_comparison(
    base_config: EnrollmentTrainConfig,
    corpus: EnrollmentCorpus,
) -> Dict[str, Any]:
    """Train & evaluate BOTH full 96x32 Motor Dictionary and ``--ablation-global-only`` baseline."""
    out_root = Path(base_config.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    full_cfg = EnrollmentTrainConfig(**{**asdict(base_config), "ablation_global_only": False, "output_dir": str(out_root / "full_dict")})
    glob_cfg = EnrollmentTrainConfig(**{**asdict(base_config), "ablation_global_only": True, "output_dir": str(out_root / "global_only")})

    full_trainer = EnrollmentTrainer(full_cfg, corpus)
    full_summary = full_trainer.fit()

    glob_trainer = EnrollmentTrainer(glob_cfg, corpus)
    glob_summary = glob_trainer.fit()

    full_eer = full_summary["evaluation"]["e02"]["eer"]["point"]
    glob_eer = glob_summary["evaluation"]["e02"]["eer"]["point"]
    full_r1 = full_summary["evaluation"]["e02"]["rank1"]["point"]
    glob_r1 = glob_summary["evaluation"]["e02"]["rank1"]["point"]

    comparison = {
        "full_motor_dictionary": full_summary,
        "ablation_global_only": glob_summary,
        "deltas_full_minus_global": {
            "delta_eer": float(full_eer - glob_eer),
            "delta_rank1": float(full_r1 - glob_r1),
        },
    }
    (out_root / "ablation_comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return comparison


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train & evaluate OpenWriting Enrollment (Breakthrough I E02 + Breakthrough III E05) on Colab A100."
    )
    p.add_argument("--data-root", type=str, default="/content/openwriting")
    p.add_argument("--manifest", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--preset", type=str, choices=("tiny", "small", "full"), default="full")
    p.add_argument("--ablation-global-only", action="store_true", help="Disable 96x32 gesture dictionary (E02 ablation baseline).")
    p.add_argument("--compare-ablation", action="store_true", help="Run both full 96x32 dictionary and global-only ablation.")
    p.add_argument("--no-gradient-checkpointing", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum-steps", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=4000)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-enroll-chars", type=int, default=20)
    p.add_argument("--max-enroll-chars", type=int, default=50)
    p.add_argument("--query-chars", type=int, default=16)
    p.add_argument("--min-heldout-writers", type=int, default=100)
    p.add_argument("--max-writers-load", type=int, default=None)
    p.add_argument("--cf-tiles-per-step", type=int, default=4)
    p.add_argument("--cf-every-steps", type=int, default=1)
    p.add_argument("--no-cf-r2", action="store_true", help="Use fast R1+camera instead of R2 Kubelka-Munk for counterfactual tiles.")
    p.add_argument("--cf-samples-per-segment", type=int, default=10)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--drop-segment-prob", type=float, default=0.50)
    p.add_argument("--drop-patch-prob", type=float, default=0.10)
    p.add_argument("--clutter-prob", type=float, default=0.75)
    p.add_argument("--checkpoint-interval-sec", type=float, default=900.0)
    p.add_argument("--checkpoint-every-steps", type=int, default=250)
    p.add_argument("--eval-every-steps", type=int, default=250)
    p.add_argument("--log-every-steps", type=int, default=20)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--resume", type=str, default=None, help="Checkpoint path or 'auto'.")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Fast (<10s) local synthetic smoke verification.")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.smoke:
        out_dir = args.output_dir or str(Path(tempfile.gettempdir()) / "openwriting_enrollment_smoke")
        cfg = EnrollmentTrainConfig(
            data_root=args.data_root,
            manifest_path=args.manifest,
            output_dir=out_dir,
            preset="tiny",
            ablation_global_only=bool(args.ablation_global_only),
            compare_ablation=bool(args.compare_ablation),
            gradient_checkpointing=not args.no_gradient_checkpointing,
            min_enroll_chars=8,
            max_enroll_chars=12,
            query_chars=6,
            min_heldout_writers=12,
            num_workers=0,
            drop_segment_prob=args.drop_segment_prob,
            drop_patch_prob=args.drop_patch_prob,
            clutter_prob=args.clutter_prob,
            batch_size=4,
            grad_accum_steps=1,
            max_steps=4,
            warmup_steps=1,
            lr=3e-4,
            use_bf16=not args.no_bf16,
            device=args.device,
            seed=args.seed,
            cf_tiles_per_step=2,
            cf_use_r2=False,
            cf_apply_camera=True,
            cf_samples_per_segment=8,
            checkpoint_interval_sec=900.0,
            checkpoint_every_steps=2,
            eval_every_steps=0,
            log_every_steps=1,
            resume=args.resume,
            n_bootstrap=100,
            smoke=True,
        )
        corpus = build_smoke_corpus(
            num_train_writers=10,
            num_val_writers=4,
            num_test_writers=10,
            chars_per_writer=20,
            seed=cfg.seed,
        )
    else:
        out_dir = args.output_dir or "/content/openwriting/runs/enrollment"
        cfg = EnrollmentTrainConfig(
            data_root=args.data_root,
            manifest_path=args.manifest,
            output_dir=out_dir,
            preset=args.preset,
            ablation_global_only=bool(args.ablation_global_only),
            compare_ablation=bool(args.compare_ablation),
            gradient_checkpointing=not args.no_gradient_checkpointing,
            min_enroll_chars=args.min_enroll_chars,
            max_enroll_chars=args.max_enroll_chars,
            query_chars=args.query_chars,
            min_heldout_writers=args.min_heldout_writers,
            max_writers_load=args.max_writers_load,
            num_workers=args.num_workers,
            drop_segment_prob=args.drop_segment_prob,
            drop_patch_prob=args.drop_patch_prob,
            clutter_prob=args.clutter_prob,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            max_steps=args.max_steps,
            warmup_steps=args.warmup_steps,
            lr=args.lr,
            use_bf16=not args.no_bf16,
            device=args.device,
            seed=args.seed,
            cf_tiles_per_step=args.cf_tiles_per_step,
            cf_every_steps=args.cf_every_steps,
            cf_use_r2=not args.no_cf_r2,
            cf_samples_per_segment=args.cf_samples_per_segment,
            checkpoint_interval_sec=args.checkpoint_interval_sec,
            checkpoint_every_steps=args.checkpoint_every_steps,
            eval_every_steps=args.eval_every_steps,
            log_every_steps=args.log_every_steps,
            resume=args.resume,
            n_bootstrap=args.n_bootstrap,
            smoke=False,
        )
        corpus = load_real_corpus(
            cfg.data_root,
            manifest_path=cfg.manifest_path,
            min_heldout_writers=cfg.min_heldout_writers,
            max_writers=cfg.max_writers_load,
            max_chars_per_writer=cfg.max_chars_per_writer,
            seed=cfg.seed,
        )

    if cfg.compare_ablation:
        result = run_ablation_comparison(cfg, corpus)
        print(
            json.dumps(
                {
                    "mode": "compare_ablation",
                    "full_eer": result["full_motor_dictionary"]["evaluation"]["e02"]["eer"],
                    "global_only_eer": result["ablation_global_only"]["evaluation"]["e02"]["eer"],
                    "deltas": result["deltas_full_minus_global"],
                },
                indent=2,
            )
        )
    else:
        trainer = EnrollmentTrainer(cfg, corpus)
        summary = trainer.fit()
        print(
            json.dumps(
                {
                    "mode": "global_only" if cfg.ablation_global_only else "full_motor_dictionary",
                    "steps": summary["steps_completed"],
                    "elapsed_sec": round(summary["elapsed_seconds"], 2),
                    "peak_vram_gb": round(summary["peak_vram_gb"], 3),
                    "e02": summary["evaluation"]["e02"],
                    "e05": summary["evaluation"]["e05"],
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
