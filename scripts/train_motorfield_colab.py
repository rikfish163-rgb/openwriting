#!/usr/bin/env python3
"""Colab A100 BF16 training & E04 ablation script for Route C — MotorField (49.67M).

Trains MotorField end-to-end on real open datasets stored on Colab NVMe:
- CASIA-OLHWDB 1.x (.pot) & 2.x DiffInk (.h5) real single-writer online Chinese
- Google MathWriting (mathwriting-2024.tgz / .inkml) with MEASURED timing
- MakeMeAHanzi (graphics.txt) 9,500+ real canonical Chinese stroke skeletons
- Procedural mixed documents (prose + math + table + constrained plot)

Features:
- Writer-disjoint train/val splitting (manifest-aware or deterministic writer hash)
- Real StrokeBank construction & .npz caching (MakeMeAHanzi + CASIA K-medoids + MathWriting symbols)
- Real WriterPosterior conditioning (either trained EnrollmentPipeline checkpoint OR
  Stage-1 joint OnlineWriterEncoder conditioned on held-out trajectories of the same writer)
- Strictly `Observation == MEASURED` masked physical-channel supervision
- Built-in E04 ablation (`--ablation-canonical-only` vs full multi-variant MotorField)
- Atomic 15-minute & step-based resumable checkpointing (model + writer_encoder +
  optimizer + scheduler + RNG states + best checkpoint) to `/content/openwriting/runs/motorfield/`
- Fast local `--smoke` test (<10s) exercising real-format loaders, BF16/FP32 steps,
  checkpoint interrupt/resume, E04 ablation, and 9/9 Contract v1.0 validation.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import shutil
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from openwriting.compiler import compile_full_physics_lab_report, compile_physics_lab_report
from openwriting.contracts import (
    CONSTRAINT_STYLE_DIM,
    GESTURE_DIM,
    NUM_GESTURE_FAMILIES,
    RHYTHM_DIM,
    WRITER_GLOBAL_DIM,
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    MotorIR,
    NodeType,
    Observation,
    Operation,
    PenType,
    ReferenceBatch,
    WriterPosterior,
    make_sample_material_posterior,
    make_sample_motor_ir,
    validate,
)
from openwriting.data import (
    BezierFitConfig,
    MathWritingSample,
    PotSample,
    iter_diffink_h5_lines,
    iter_manifest,
    iter_mathwriting_dir,
    iter_mathwriting_tgz,
    iter_pot_file,
    write_pot_file,
)
from openwriting.models.motorfield import (
    MotorFieldConfig,
    MotorFieldModel,
    capture_rng_state,
    restore_rng_state,
)
from openwriting.models.shared import StrokeBank, classify_gesture_family


# ---------------------------------------------------------------------------
# Data record & writer-disjoint helpers
# ---------------------------------------------------------------------------


@dataclass
class TrainingRecord:
    """One paired (DocumentGraph, target MotorIR) training/validation sample."""

    sample_id: str
    dataset: str
    domain: str
    source_provenance: str
    writer_id: Optional[str]
    graph: DocumentGraph
    motor_ir: MotorIR


def _writer_is_val(writer_id: str, val_fraction: float = 0.15) -> bool:
    digest = hashlib.sha256(writer_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") / float(2**32)
    return val < val_fraction


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Stage-1 Joint Online Trajectory Writer Encoder -> Frozen WriterPosterior
# ---------------------------------------------------------------------------


class OnlineWriterEncoder(nn.Module):
    """Lightweight Stage-1 auxiliary encoder mapping a writer's reference MotorIR -> WriterPosterior.

    Strictly isolated to training script (never imported by `WriterConditioning`).
    Produces calibrated Contract v1.0 `WriterPosterior` tensors with KL prior regularization
    and sparse/zero-evidence dropout so MotorField generalizes cleanly to enrolled photo posteriors.
    """

    def __init__(self, d_model: int = 192, n_heads: int = 4) -> None:
        super().__init__()
        self.d_model = d_model
        # Per-segment input: normalized bezier(8) + chord/len/angle(5) + timing/pressure(2) + op(1) = 16
        self.seg_proj = nn.Sequential(
            nn.Linear(16, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.family_emb = nn.Embedding(NUM_GESTURE_FAMILIES, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.pool_attn = nn.Linear(d_model, 1)

        self.global_mean_head = nn.Linear(d_model, WRITER_GLOBAL_DIM)
        self.global_logvar_head = nn.Linear(d_model, WRITER_GLOBAL_DIM)
        self.rhythm_head = nn.Linear(d_model, RHYTHM_DIM)
        self.constraint_head = nn.Linear(d_model, CONSTRAINT_STYLE_DIM)
        self.gesture_mean_head = nn.Linear(d_model, GESTURE_DIM)
        self.gesture_logvar_head = nn.Linear(d_model, GESTURE_DIM)

        # Learned population prior for zero-evidence fallback
        self.prior_global_mean = nn.Parameter(torch.zeros(1, WRITER_GLOBAL_DIM))
        self.prior_global_logvar = nn.Parameter(torch.zeros(1, WRITER_GLOBAL_DIM))
        self.prior_gesture_mean = nn.Parameter(torch.zeros(1, NUM_GESTURE_FAMILIES, GESTURE_DIM))
        self.prior_gesture_logvar = nn.Parameter(torch.zeros(1, NUM_GESTURE_FAMILIES, GESTURE_DIM))

    @staticmethod
    def _extract_segment_features(
        ref_ir: MotorIR,
        device: torch.device,
        max_segments: int = 128,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract scale-normalized 16-dim segment features and gesture family IDs [S]."""
        contact = np.flatnonzero(ref_ir.is_contact_mask())
        if len(contact) == 0:
            return (
                torch.zeros((0, 16), device=device, dtype=torch.float32),
                torch.zeros((0,), device=device, dtype=torch.long),
            )
        if len(contact) > max_segments:
            idx = np.linspace(0, len(contact) - 1, max_segments, dtype=np.int64)
            contact = contact[idx]

        bez = ref_ir.bezier_mm[contact].astype(np.float32)  # [S, 4, 2]
        dur = ref_ir.duration_ms[contact].astype(np.float32)
        press = ref_ir.pressure[contact].mean(axis=-1).astype(np.float32)
        obs = ref_ir.observation[contact]
        ops = ref_ir.operation[contact].astype(np.float32)

        # Local per-segment normalization for scale/translation invariance across reference lines
        p_min = bez.min(axis=1, keepdims=True)
        p_max = bez.max(axis=1, keepdims=True)
        span = np.maximum(p_max - p_min, 0.25)
        scale = np.maximum(span[..., 0:1], span[..., 1:2])
        bez_norm = np.clip((bez - p_min) / scale, 0.0, 1.0)

        chords = bez[:, 3] - bez[:, 0]
        chord_len = np.linalg.norm(chords, axis=-1, keepdims=True)
        angles = np.arctan2(chords[:, 1:2], chords[:, 0:1])
        # Only feed timing/pressure when MEASURED (otherwise 0.0!)
        has_t = (obs[:, 1] == int(Observation.MEASURED)).astype(np.float32)
        has_p = (obs[:, 3] == int(Observation.MEASURED)).astype(np.float32)
        log_dur = (np.log1p(np.maximum(dur, 0.0)) / 6.0 * has_t)[:, None]
        p_feat = (press * has_p)[:, None]

        feats = np.concatenate(
            [
                bez_norm.reshape(-1, 8),
                chords / 10.0,
                np.log1p(chord_len),
                np.sin(angles),
                np.cos(angles),
                log_dur,
                p_feat,
                (ops / 6.0)[:, None],
            ],
            axis=-1,
        ).astype(np.float32)
        gfs = np.array([classify_gesture_family(bez_norm[i]) for i in range(len(bez_norm))], dtype=np.int64)
        return (
            torch.from_numpy(np.nan_to_num(feats, 0.0)).to(device=device),
            torch.from_numpy(gfs).to(device=device),
        )

    def prior_posterior(self, device: torch.device) -> WriterPosterior:
        return WriterPosterior(
            global_mean=self.prior_global_mean.to(device),
            global_logvar=self.prior_global_logvar.clamp(-4.0, 2.0).to(device),
            gesture_mean=self.prior_gesture_mean.to(device),
            gesture_logvar=self.prior_gesture_logvar.clamp(-4.0, 2.0).to(device),
            gesture_evidence=torch.zeros((1, NUM_GESTURE_FAMILIES), device=device),
            rhythm=torch.zeros((1, RHYTHM_DIM), device=device),
            constraint_style=torch.zeros((1, CONSTRAINT_STYLE_DIM), device=device),
            quality=torch.full((1, 1), 0.25, device=device),
            metadata={"encoder": "online_prior"},
        )

    def forward(
        self,
        ref_ir: Optional[MotorIR],
        *,
        drop_evidence: bool = False,
    ) -> Tuple[WriterPosterior, torch.Tensor]:
        device = next(self.parameters()).device
        if ref_ir is None or drop_evidence or ref_ir.num_segments == 0:
            wp = self.prior_posterior(device)
            return wp, torch.zeros((), device=device)

        feats, gfs = self._extract_segment_features(ref_ir, device=device)
        if feats.shape[0] == 0:
            wp = self.prior_posterior(device)
            return wp, torch.zeros((), device=device)

        tok = self.seg_proj(feats) + 0.25 * self.family_emb(gfs)
        h = self.encoder(tok.unsqueeze(0)).squeeze(0)  # [S, D]

        w = torch.softmax(self.pool_attn(h).squeeze(-1), dim=0)
        pooled = (w.unsqueeze(-1) * h).sum(dim=0, keepdim=True)  # [1, D]

        g_mean = self.global_mean_head(pooled)
        g_logvar = self.global_logvar_head(pooled).clamp(-4.0, 2.0)
        rhythm = self.rhythm_head(pooled)
        c_style = self.constraint_head(pooled)

        # Precision-weighted aggregation into the 96 gesture families
        seg_g_mean = self.gesture_mean_head(h)  # [S, 32]
        seg_g_logvar = self.gesture_logvar_head(h).clamp(-4.0, 1.5)  # [S, 32]
        seg_prec = torch.exp(-seg_g_logvar)  # [S, 32]

        prior_prec = torch.exp(-self.prior_gesture_logvar.clamp(-4.0, 2.0)[0])  # [96, 32]
        prec_sum = prior_prec.clone()
        num_sum = prior_prec * self.prior_gesture_mean[0]
        ev_cnt = torch.zeros((NUM_GESTURE_FAMILIES,), device=device, dtype=h.dtype)

        prec_sum.index_add_(0, gfs, seg_prec.to(prec_sum.dtype))
        num_sum.index_add_(0, gfs, (seg_prec * seg_g_mean).to(num_sum.dtype))
        ev_cnt.index_add_(0, gfs, torch.ones_like(gfs, dtype=ev_cnt.dtype))

        post_mean = (num_sum / prec_sum.clamp_min(1e-4)).unsqueeze(0)  # [1, 96, 32]
        post_logvar = (-torch.log(prec_sum.clamp_min(1e-4))).clamp(-4.0, 2.0).unsqueeze(0)
        quality = torch.full((1, 1), min(0.98, 0.35 + 0.63 * (1.0 - math.exp(-feats.shape[0] / 24.0))), device=device)

        # Standard Gaussian KL regularization on global posterior
        kl = 0.5 * torch.mean(g_mean.pow(2) + torch.exp(g_logvar) - 1.0 - g_logvar)

        wp = WriterPosterior(
            global_mean=g_mean,
            global_logvar=g_logvar,
            gesture_mean=post_mean,
            gesture_logvar=post_logvar,
            gesture_evidence=ev_cnt.unsqueeze(0),
            rhythm=rhythm,
            constraint_style=c_style,
            quality=quality,
            metadata={"encoder": "online_stage1"},
        )
        return wp, kl


# ---------------------------------------------------------------------------
# Real dataset -> (DocumentGraph, MotorIR) converters
# ---------------------------------------------------------------------------


def _build_line_record_from_pot_group(
    samples: Sequence[PotSample],
    *,
    sample_id: str,
    fit_cfg: BezierFitConfig,
) -> Optional[TrainingRecord]:
    """Compose 3..8 real .pot characters from the SAME writer into a single-writer line record."""
    if not samples:
        return None
    wid = samples[0].writer_id
    b = DocumentGraphBuilder(
        metadata={"dataset": "casia_olhwdb", "writer_id": wid, "source_provenance": "real_single_writer"}
    )
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 40.0], parent_id=-1)
    line = b.add_node(
        NodeType.LINE,
        [10.0, 8.0, 10.0 + len(samples) * 11.0, 22.0],
        parent_id=page,
        content="".join(s.tag for s in samples),
    )

    irs: List[MotorIR] = []
    prev_gid: Optional[int] = None
    x_cursor = 12.0
    for s in samples:
        ir_char = s.to_motor_ir(target_height_mm=9.0, origin_mm=(x_cursor, 10.0), node_id=0, config=fit_cfg)
        if ir_char.num_segments == 0:
            continue
        pts = ir_char.bezier_mm.reshape(-1, 2)
        x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        x1 = max(x1, x0 + 2.0)
        y1 = max(y1, y0 + 2.0)
        gid = b.add_node(
            NodeType.GLYPH,
            [x0, y0, x1, y1],
            parent_id=line,
            content=s.tag,
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
        )
        if prev_gid is not None:
            b.add_edge(prev_gid, gid, EdgeType.NEXT)
        prev_gid = gid

        # Remap segment node_ids to this glyph node
        ir_remapped = MotorIR(
            node_id=np.full((ir_char.num_segments,), gid, dtype=np.int32),
            stroke_id=ir_char.stroke_id,
            operation=ir_char.operation,
            bezier_mm=ir_char.bezier_mm,
            duration_ms=ir_char.duration_ms,
            time_warp=ir_char.time_warp,
            pressure=ir_char.pressure,
            tilt_xy=ir_char.tilt_xy,
            nib_angle=ir_char.nib_angle,
            observation=ir_char.observation,
            confidence=ir_char.confidence,
            metadata=dict(ir_char.metadata),
        )
        irs.append(ir_remapped)
        x_cursor = x1 + 2.5

    if not irs:
        return None
    merged = MotorIR.concat(irs, reindex_strokes=True, metadata={"source_provenance": "real_single_writer"})
    return TrainingRecord(
        sample_id=sample_id,
        dataset="casia_olhwdb",
        domain="zh_prose",
        source_provenance="real_single_writer",
        writer_id=wid,
        graph=b.build(),
        motor_ir=merged,
    )


def _build_record_from_mathwriting(
    sample: MathWritingSample,
    *,
    fit_cfg: BezierFitConfig,
) -> Optional[TrainingRecord]:
    """Convert a real MathWriting InkML sample (with MEASURED timing) into a TrainingRecord."""
    ir = sample.to_motor_ir(target_height_mm=10.0, origin_mm=(15.0, 12.0), node_id=0, config=fit_cfg)
    if ir.num_segments == 0:
        return None
    pts = ir.bezier_mm.reshape(-1, 2)
    x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
    x1, y1 = max(float(pts[:, 0].max()), x0 + 2.0), max(float(pts[:, 1].max()), y0 + 2.0)

    b = DocumentGraphBuilder(
        metadata={"dataset": "mathwriting", "label": sample.normalized_label or sample.label}
    )
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, max(210.0, x1 + 20.0), max(60.0, y1 + 20.0)], parent_id=-1)
    formula = b.add_node(
        NodeType.FORMULA,
        [x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0],
        parent_id=page,
        content=sample.normalized_label or sample.label,
    )
    gid = b.add_node(
        NodeType.GLYPH,
        [x0, y0, x1, y1],
        parent_id=formula,
        content=sample.normalized_label or sample.label or "x",
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
    )
    ir_remapped = MotorIR(
        node_id=np.full((ir.num_segments,), gid, dtype=np.int32),
        stroke_id=ir.stroke_id,
        operation=ir.operation,
        bezier_mm=ir.bezier_mm,
        duration_ms=ir.duration_ms,
        time_warp=ir.time_warp,
        pressure=ir.pressure,
        tilt_xy=ir.tilt_xy,
        nib_angle=ir.nib_angle,
        observation=ir.observation,
        confidence=ir.confidence,
        metadata=dict(ir.metadata),
    )
    return TrainingRecord(
        sample_id=f"mw:{sample.sample_id}",
        dataset="mathwriting",
        domain="math",
        source_provenance="real_single_writer" if sample.writer_id else "real_anonymous",
        writer_id=sample.writer_id,
        graph=b.build(),
        motor_ir=ir_remapped,
    )


def _load_manifest_writer_splits(manifest_dir: Optional[Path]) -> Dict[str, str]:
    """Read frozen writer_id -> split mapping from JSONL manifests if present."""
    if manifest_dir is None or not manifest_dir.exists():
        return {}
    mapping: Dict[str, str] = {}
    for mf in sorted(manifest_dir.rglob("*.jsonl")):
        try:
            for item in iter_manifest(mf):
                if item.writer_id:
                    mapping[item.writer_id] = item.split
        except Exception:
            continue
    return mapping


def _build_procedural_mixed_records(count: int, seed: int) -> List[TrainingRecord]:
    """Build procedural mixed-document records (prose + math + table + plot) with strict synthetic provenance."""
    out: List[TrainingRecord] = []
    for i in range(max(0, count)):
        g = compile_physics_lab_report()
        m = make_sample_motor_ir(g, seed=seed + i)
        obs = np.full_like(m.observation, int(Observation.UNAVAILABLE))
        obs[:, 0] = int(Observation.MEASURED)
        m_sup = MotorIR(
            node_id=m.node_id,
            stroke_id=m.stroke_id,
            operation=m.operation,
            bezier_mm=m.bezier_mm,
            duration_ms=m.duration_ms,
            time_warp=m.time_warp,
            pressure=m.pressure,
            tilt_xy=m.tilt_xy,
            nib_angle=m.nib_angle,
            observation=obs,
            confidence=m.confidence,
            metadata={"source_provenance": "synthetic_composed", "seed": seed + i},
        )
        out.append(
            TrainingRecord(
                sample_id=f"mixed_proc:{i}",
                dataset="procedural_mixed",
                domain="mixed",
                source_provenance="synthetic_composed",
                writer_id=None,
                graph=g,
                motor_ir=m_sup,
            )
        )
    return out


def _render_motor_ir_to_reference_image(ref_ir: MotorIR, size_px: int = 384) -> np.ndarray:
    """Fast deterministic rasterizer turning held-out reference MotorIR into RGB uint8 image for EnrollmentPipeline."""
    img = np.full((size_px, size_px, 3), 248, dtype=np.uint8)
    contact = np.flatnonzero(ref_ir.is_contact_mask())
    if len(contact) == 0:
        return img
    bez = ref_ir.bezier_mm[contact]
    pts_all = bez.reshape(-1, 2)
    mn, mx = pts_all.min(axis=0), pts_all.max(axis=0)
    span = max(float(mx[0] - mn[0]), float(mx[1] - mn[1]), 1.0)
    scale = (size_px - 32.0) / span
    t = np.linspace(0.0, 1.0, 13, dtype=np.float32)
    u = 1.0 - t
    basis = np.stack([u**3, 3 * u**2 * t, 3 * u * t**2, t**3], axis=-1)  # [13, 4]
    sampled = np.einsum("mc,scd->smd", basis, bez).reshape(-1, 2)
    px = np.clip(((sampled[:, 0] - mn[0]) * scale + 16.0).astype(np.int32), 1, size_px - 2)
    py = np.clip(((sampled[:, 1] - mn[1]) * scale + 16.0).astype(np.int32), 1, size_px - 2)
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            img[py + dy, px + dx] = (28, 32, 42)
    return img


@dataclass
class _RenderedRefLine:
    """Cached R0/R1 tile representation of one held-out writer line on CPU."""

    rgb_fp16: torch.Tensor  # [P, 3, 96, 96] float16
    hw_fp16: torch.Tensor  # [P, 1, 96, 96] float16
    skel_fp16: torch.Tensor  # [P, 1, 96, 96] float16
    boxes_f32: torch.Tensor  # [P, 4] float32 in local virtual line pixel coords
    line_feat_f32: torch.Tensor  # [128] float32


class ReferenceTileCache:
    """Bounded LRU cache of R0/R1 rendered reference lines for fast A100 joint enrollment training."""

    def __init__(self, max_entries: int = 2048) -> None:
        self.max_entries = max(16, int(max_entries))
        self._store: "OrderedDict[Tuple[int, str], _RenderedRefLine]" = OrderedDict()

    def get(self, key: Tuple[int, str]) -> Optional[_RenderedRefLine]:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def put(self, key: Tuple[int, str], val: _RenderedRefLine) -> None:
        self._store[key] = val
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)


@torch.no_grad()
def _render_single_line_to_ref_patches(
    ref_ir: MotorIR,
    *,
    mode: str = "r0",
    max_patches_per_line: int = 16,
    render_device: torch.device = torch.device("cpu"),
    seed: int = 42,
) -> Optional[_RenderedRefLine]:
    """Render one writer's held-out MotorIR line into 96x96 R0/R1 tiles + authentic 128-D line features."""
    from openwriting.enrollment.preprocess import (
        LINE_FEATURE_DIM,
        PATCH_SIZE,
        _compute_line_feature,
        compute_soft_skeleton,
    )
    from openwriting.renderer.r0_coverage import render_r0_tile
    from openwriting.renderer.r1_deposition import render_r1_motor_ir_tile

    contact = np.flatnonzero(ref_ir.is_contact_mask())
    if len(contact) == 0:
        return None

    # Group contact segments by node_id (one glyph patch per character, ordered left-to-right)
    by_node: Dict[int, List[int]] = {}
    for seg_i in contact.tolist():
        nid = int(ref_ir.node_id[seg_i])
        by_node.setdefault(nid, []).append(seg_i)

    node_groups: List[Tuple[float, np.ndarray]] = []
    for seg_indices in by_node.values():
        idx_arr = np.asarray(seg_indices, dtype=np.int64)
        mean_x = float(ref_ir.bezier_mm[idx_arr, :, 0].mean())
        node_groups.append((mean_x, idx_arr))
    node_groups.sort(key=lambda item: item[0])

    if len(node_groups) > max_patches_per_line:
        pick = np.linspace(0, len(node_groups) - 1, max_patches_per_line, dtype=np.int64)
        node_groups = [node_groups[int(k)] for k in pick]

    all_bez_np = ref_ir.bezier_mm[contact]
    line_x0 = float(all_bez_np[..., 0].min())
    line_y0 = float(all_bez_np[..., 1].min())
    line_x1 = float(all_bez_np[..., 0].max())
    line_y1 = float(all_bez_np[..., 1].max())
    line_w_mm = max(line_x1 - line_x0, 2.0)
    line_h_mm = max(line_y1 - line_y0, 2.0)
    px_per_mm = 6.0

    # Choose R1 material deterministically per line when in R1 mode for material invariance
    mat_r1 = None
    if mode == "r1":
        pens = (PenType.GEL, PenType.BALLPOINT, PenType.FOUNTAIN, PenType.PENCIL)
        inks = (
            (0.04, 0.05, 0.14),  # blue-black gel
            (0.05, 0.05, 0.06),  # black
            (0.04, 0.12, 0.36),  # royal blue
            (0.22, 0.22, 0.24),  # graphite
        )
        p_idx = abs(int(seed) + len(contact)) % len(pens)
        mat_r1 = make_sample_material_posterior(
            batch_size=1,
            pen_type=pens[p_idx],
            ink_rgb_linear=inks[p_idx],
            seed=seed + p_idx,
        )

    rgb_list: List[torch.Tensor] = []
    hw_list: List[torch.Tensor] = []
    boxes_list: List[Tuple[float, float, float, float]] = []

    for _, idx_arr in node_groups:
        bez_g = ref_ir.bezier_mm[idx_arr]
        pts_g = bez_g.reshape(-1, 2)
        gx0, gy0 = float(pts_g[:, 0].min()), float(pts_g[:, 1].min())
        gx1, gy1 = float(pts_g[:, 0].max()), float(pts_g[:, 1].max())
        bw = max(gx1 - gx0, 0.8)
        bh = max(gy1 - gy0, 0.8)
        cx, cy = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
        side_mm = max(bw, bh) * 1.18
        origin_mm = (cx - 0.5 * side_mm, cy - 0.5 * side_mm)
        dpi = float(PATCH_SIZE) * 25.4 / max(side_mm, 0.5)

        if mode == "r1" and mat_r1 is not None:
            sub_ir = MotorIR(
                node_id=ref_ir.node_id[idx_arr],
                stroke_id=ref_ir.stroke_id[idx_arr],
                operation=ref_ir.operation[idx_arr],
                bezier_mm=bez_g,
                duration_ms=ref_ir.duration_ms[idx_arr],
                time_warp=ref_ir.time_warp[idx_arr],
                pressure=ref_ir.pressure[idx_arr],
                tilt_xy=ref_ir.tilt_xy[idx_arr],
                nib_angle=ref_ir.nib_angle[idx_arr],
                observation=ref_ir.observation[idx_arr],
                confidence=ref_ir.confidence[idx_arr],
                metadata=dict(ref_ir.metadata),
            )
            r1_out = render_r1_motor_ir_tile(
                sub_ir,
                mat_r1,
                tile_origin_mm=origin_mm,
                tile_size_px=(PATCH_SIZE, PATCH_SIZE),
                dpi=dpi,
                samples_per_segment=10,
                seed=seed,
                device=render_device,
            )
            hw_patch = r1_out.alpha.clamp(0.0, 1.0).unsqueeze(0)
            rgb_patch = r1_out.rgb_linear.clamp(0.0, 1.0)
        else:
            bez_t = torch.from_numpy(bez_g).to(device=render_device, dtype=torch.float32)
            press_t = torch.from_numpy(ref_ir.pressure[idx_arr]).to(device=render_device, dtype=torch.float32)
            op_t = torch.from_numpy(ref_ir.operation[idx_arr]).to(device=render_device, dtype=torch.int64)
            width_mm = max(0.28, min(0.55, 0.048 * side_mm))
            r0_out = render_r0_tile(
                bezier_mm=bez_t,
                pressure=press_t,
                width_mm=width_mm,
                operation=op_t,
                tile_origin_mm=origin_mm,
                tile_size_px=(PATCH_SIZE, PATCH_SIZE),
                dpi=dpi,
                samples_per_segment=12,
                chunk_size=256,
            )
            hw_patch = r0_out.coverage.clamp(0.0, 1.0).unsqueeze(0)
            rgb_patch = r0_out.rgb_linear.clamp(0.0, 1.0)

        rgb_list.append(rgb_patch)
        hw_list.append(hw_patch)
        bx1 = (gx0 - line_x0) * px_per_mm + 4.0
        by1 = (gy0 - line_y0) * px_per_mm + 4.0
        bx2 = max((gx1 - line_x0) * px_per_mm + 4.0, bx1 + 2.0)
        by2 = max((gy1 - line_y0) * px_per_mm + 4.0, by1 + 2.0)
        boxes_list.append((bx1, by1, bx2, by2))

    if not hw_list:
        return None

    rgb_stack = torch.stack(rgb_list, dim=0)  # [P, 3, 96, 96]
    hw_stack = torch.stack(hw_list, dim=0)  # [P, 1, 96, 96]
    skel_stack = compute_soft_skeleton(hw_stack)  # [P, 1, 96, 96]

    # Render compact full-line R0 strip to compute authentic 128-D Enrollment line features
    strip_h = 48
    strip_w = int(max(48, min(384, round(strip_h * (line_w_mm / line_h_mm)))))
    pad_mm = 0.08 * line_h_mm
    strip_dpi = float(strip_h) * 25.4 / max(line_h_mm + 2.0 * pad_mm, 1.0)
    bez_all_t = torch.from_numpy(all_bez_np).to(device=render_device, dtype=torch.float32)
    press_all_t = torch.from_numpy(ref_ir.pressure[contact]).to(device=render_device, dtype=torch.float32)
    op_all_t = torch.from_numpy(ref_ir.operation[contact]).to(device=render_device, dtype=torch.int64)
    strip_out = render_r0_tile(
        bezier_mm=bez_all_t,
        pressure=press_all_t,
        width_mm=max(0.32, 0.048 * line_h_mm),
        operation=op_all_t,
        tile_origin_mm=(line_x0 - pad_mm, line_y0 - pad_mm),
        tile_size_px=(strip_h, strip_w),
        dpi=strip_dpi,
        samples_per_segment=8,
        chunk_size=512,
    )
    strip_hw_np = strip_out.coverage.detach().float().cpu().numpy()
    strip_scale = float(strip_h) / max((line_h_mm + 2.0 * pad_mm) * px_per_mm, 1.0)
    strip_boxes = [
        (b[0] * strip_scale, b[1] * strip_scale, b[2] * strip_scale, b[3] * strip_scale)
        for b in boxes_list
    ]
    lf_np = _compute_line_feature(
        strip_hw_np,
        (0, 0, strip_w, strip_h),
        strip_boxes,
        strip_h,
        strip_w,
    )
    if lf_np.shape[0] != LINE_FEATURE_DIM:
        lf_pad = np.zeros(LINE_FEATURE_DIM, dtype=np.float32)
        lf_pad[: min(len(lf_np), LINE_FEATURE_DIM)] = lf_np[:LINE_FEATURE_DIM]
        lf_np = lf_pad

    return _RenderedRefLine(
        rgb_fp16=rgb_stack.detach().to(device="cpu", dtype=torch.float16),
        hw_fp16=hw_stack.detach().to(device="cpu", dtype=torch.float16),
        skel_fp16=skel_stack.detach().to(device="cpu", dtype=torch.float16),
        boxes_f32=torch.tensor(boxes_list, dtype=torch.float32),
        line_feat_f32=torch.from_numpy(lf_np.astype(np.float32)),
    )


@torch.no_grad()
def build_reference_batch_from_motor_irs(
    ref_lines: Sequence[MotorIR],
    *,
    cache: Optional[ReferenceTileCache] = None,
    mode: str = "r0",
    max_patches: int = 16,
    device: torch.device = torch.device("cpu"),
    rng: Optional[random.Random] = None,
) -> Optional[ReferenceBatch]:
    """Assemble a Contract v1.0 ReferenceBatch [1, N, ...] from held-out writer lines via R0/R1 tiles."""
    from openwriting.enrollment.preprocess import LINE_FEATURE_DIM, MAX_LINES, MAX_PATCHES, PATCH_SIZE

    max_p = max(1, min(int(max_patches), MAX_PATCHES))
    rendered: List[_RenderedRefLine] = []
    for li_idx, ref_ir in enumerate(ref_lines[:MAX_LINES]):
        if mode == "fast_r0_r1":
            line_mode = "r1" if (rng is not None and rng.random() < 0.30) else "r0"
        else:
            line_mode = mode
        key = (id(ref_ir), line_mode)
        item = cache.get(key) if cache is not None else None
        if item is None:
            item = _render_single_line_to_ref_patches(
                ref_ir,
                mode=line_mode,
                max_patches_per_line=max_p,
                render_device=device,
                seed=42 + li_idx,
            )
            if item is not None and cache is not None:
                cache.put(key, item)
        if item is not None:
            rendered.append(item)

    if not rendered:
        return None

    per_line_cap = max(2, math.ceil(max_p / float(len(rendered))))
    rgb_parts: List[torch.Tensor] = []
    hw_parts: List[torch.Tensor] = []
    skel_parts: List[torch.Tensor] = []
    box_parts: List[torch.Tensor] = []
    lid_parts: List[torch.Tensor] = []
    lf_list: List[torch.Tensor] = []

    total_p = 0
    for li, item in enumerate(rendered):
        remain = max_p - total_p
        if remain <= 0:
            break
        n_avail = int(item.hw_fp16.shape[0])
        take = min(n_avail, per_line_cap, remain)
        if take < n_avail:
            idx = torch.linspace(0, n_avail - 1, take).long()
            rgb_sel = item.rgb_fp16[idx]
            hw_sel = item.hw_fp16[idx]
            skel_sel = item.skel_fp16[idx]
            box_sel = item.boxes_f32[idx].clone()
        else:
            rgb_sel = item.rgb_fp16
            hw_sel = item.hw_fp16
            skel_sel = item.skel_fp16
            box_sel = item.boxes_f32.clone()
        # Offset y by line index so multi-line layout matches multi-line photos
        box_sel[:, 1] += float(li) * 80.0
        box_sel[:, 3] += float(li) * 80.0
        rgb_parts.append(rgb_sel)
        hw_parts.append(hw_sel)
        skel_parts.append(skel_sel)
        box_parts.append(box_sel)
        lid_parts.append(torch.full((take,), li, dtype=torch.int32))
        lf_list.append(item.line_feat_f32)
        total_p += take

    if total_p == 0:
        return None

    with torch.amp.autocast(device_type=device.type, enabled=False):
        rgb_t = torch.cat([t.float() for t in rgb_parts], dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
        hw_t = torch.cat([t.float() for t in hw_parts], dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
        skel_t = torch.cat([t.float() for t in skel_parts], dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
        occ_t = torch.zeros_like(hw_t)
        valid_t = torch.ones((1, total_p), device=device, dtype=torch.bool)
        box_t = torch.cat(box_parts, dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
        lid_t = torch.cat(lid_parts, dim=0).unsqueeze(0).to(device=device, dtype=torch.int32)
        cid_t = torch.full((1, total_p), -1, device=device, dtype=torch.int32)
        cconf_t = torch.zeros((1, total_p), device=device, dtype=torch.float32)
        n_lines = len(lf_list)
        lf_t = torch.stack(lf_list, dim=0).unsqueeze(0).to(device=device, dtype=torch.float32)
        if lf_t.shape[-1] != LINE_FEATURE_DIM:
            lf_t = F.pad(lf_t, (0, max(0, LINE_FEATURE_DIM - lf_t.shape[-1])))[..., :LINE_FEATURE_DIM]
        lvalid_t = torch.ones((1, n_lines), device=device, dtype=torch.bool)

    return ReferenceBatch(
        rgb=rgb_t,
        handwriting=hw_t,
        occlusion=occ_t,
        valid=valid_t,
        box_xyxy=box_t,
        line_id=lid_t,
        content_id=cid_t,
        content_conf=cconf_t,
        skeleton=skel_t,
        line_features=lf_t,
        line_valid=lvalid_t,
    )


def _infer_enrollment_preset(ckpt: Dict[str, Any], state: Optional[Dict[str, Any]]) -> str:
    """Infer EnrollmentPipeline preset ('tiny'/'small'/'full') from checkpoint metadata or tensor shapes."""
    for key in ("enrollment_preset", "preset", "model_preset"):
        val = ckpt.get(key)
        if val in ("tiny", "small", "full"):
            return str(val)
    ckpt_args = ckpt.get("args")
    if isinstance(ckpt_args, dict) and ckpt_args.get("preset") in ("tiny", "small", "full"):
        return str(ckpt_args["preset"])
    if isinstance(state, dict):
        for k, v in state.items():
            if k.endswith("spatial_proj.weight") and isinstance(v, torch.Tensor) and v.ndim == 2:
                d_model = int(v.shape[0])
                if d_model <= 128:
                    return "tiny"
                if d_model <= 256:
                    return "small"
                return "full"
    return "full"


def _load_optional_enrollment_pipeline(
    ckpt_path: Optional[str],
    device: torch.device,
    *,
    preset_override: str = "auto",
    create_fresh_if_missing: bool = False,
) -> Optional[nn.Module]:
    """Load a trained EnrollmentPipeline checkpoint (or instantiate fresh) for end-to-end joint training."""
    from openwriting.enrollment.pipeline import EnrollmentPipeline

    if ckpt_path and Path(ckpt_path).exists():
        ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
        state = (
            ckpt.get("enrollment_state_dict")
            or ckpt.get("pipeline_state_dict")
            or ckpt.get("pipeline")
            or ckpt.get("model_state_dict")
            or ckpt.get("state_dict")
            or (ckpt if isinstance(ckpt, dict) else None)
        )
        preset = (
            preset_override
            if preset_override in ("tiny", "small", "full")
            else _infer_enrollment_preset(ckpt if isinstance(ckpt, dict) else {}, state)
        )
        pipe = EnrollmentPipeline(preset=preset, device=device)
        if isinstance(state, dict):
            incompat = pipe.load_state_dict(state, strict=False)
            print(
                f"[MotorField] Loaded EnrollmentPipeline(preset={preset}) from {ckpt_path} "
                f"(missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)})",
                flush=True,
            )
        # Keep preprocessor & material_estimator permanently frozen; reference_encoder is scheduled below
        for p in pipe.preprocessor.parameters():
            p.requires_grad = False
        for p in pipe.material_estimator.parameters():
            p.requires_grad = False
        pipe.preprocessor.eval()
        pipe.material_estimator.eval()
        return pipe

    if create_fresh_if_missing:
        preset = preset_override if preset_override in ("tiny", "small", "full") else "tiny"
        pipe = EnrollmentPipeline(preset=preset, device=device)
        for p in pipe.preprocessor.parameters():
            p.requires_grad = False
        for p in pipe.material_estimator.parameters():
            p.requires_grad = False
        pipe.preprocessor.eval()
        pipe.material_estimator.eval()
        return pipe

    return None


def _set_enrollment_frozen(enrollment_pipe: Optional[nn.Module], frozen: bool) -> None:
    """Toggle ReferenceEncoder (+ shared MotorDictionary) trainability while keeping preprocessor/material frozen."""
    if enrollment_pipe is None:
        return
    enrollment_pipe.preprocessor.eval()
    enrollment_pipe.material_estimator.eval()
    for p in enrollment_pipe.preprocessor.parameters():
        p.requires_grad = False
    for p in enrollment_pipe.material_estimator.parameters():
        p.requires_grad = False
    for p in enrollment_pipe.reference_encoder.parameters():
        p.requires_grad = not frozen
    if frozen:
        enrollment_pipe.reference_encoder.eval()
    else:
        enrollment_pipe.reference_encoder.train()


def _convert_diffink_line_to_record(args_tuple: Tuple[Any, float]) -> Optional[TrainingRecord]:
    """Worker-safe helper converting one DiffInkLineSample into a TrainingRecord."""
    line, max_error_mm = args_tuple
    from openwriting.data import fit_strokes_to_motor_ir

    fit_cfg = BezierFitConfig(max_error_mm=max_error_mm)
    chars = line.to_char_strokes(target_height_mm=9.0)
    if not chars:
        return None
    b = DocumentGraphBuilder(
        metadata={"dataset": "casia_olhwdb2", "writer_id": line.writer_id}
    )
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 40.0], parent_id=-1)
    ln = b.add_node(NodeType.LINE, [8.0, 6.0, 200.0, 24.0], parent_id=page, content=line.text)
    irs: List[MotorIR] = []
    prev_gid = None
    x_cur = 10.0
    for ch, raw_strokes in chars[:16]:
        ir_c = fit_strokes_to_motor_ir(
            raw_strokes,
            config=fit_cfg,
            source_provenance="real_single_writer",
        )
        if ir_c.num_segments == 0:
            continue
        bez = ir_c.bezier_mm.copy()
        min_x = float(bez[..., 0].min())
        min_y = float(bez[..., 1].min())
        bez[..., 0] = bez[..., 0] - min_x + x_cur
        bez[..., 1] = bez[..., 1] - min_y + 10.0
        x0, y0 = float(bez[..., 0].min()), float(bez[..., 1].min())
        x1, y1 = max(float(bez[..., 0].max()), x0 + 2.0), max(float(bez[..., 1].max()), y0 + 2.0)
        gid = b.add_node(
            NodeType.GLYPH,
            [x0, y0, x1, y1],
            parent_id=ln,
            content=ch,
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
        )
        if prev_gid is not None:
            b.add_edge(prev_gid, gid, EdgeType.NEXT)
        prev_gid = gid
        irs.append(
            MotorIR(
                node_id=np.full((ir_c.num_segments,), gid, dtype=np.int32),
                stroke_id=ir_c.stroke_id,
                operation=ir_c.operation,
                bezier_mm=bez.astype(np.float32),
                duration_ms=ir_c.duration_ms,
                time_warp=ir_c.time_warp,
                pressure=ir_c.pressure,
                tilt_xy=ir_c.tilt_xy,
                nib_angle=ir_c.nib_angle,
                observation=ir_c.observation,
                confidence=ir_c.confidence,
                metadata=dict(ir_c.metadata),
            )
        )
        x_cur = x1 + 2.0
    if not irs:
        return None
    merged = MotorIR.concat(irs, reindex_strokes=True, metadata={"source_provenance": "real_single_writer"})
    return TrainingRecord(
        sample_id=f"olhwdb2:{line.writer_id}:{line.line_key}",
        dataset="casia_olhwdb2",
        domain="zh_prose",
        source_provenance="real_single_writer",
        writer_id=line.writer_id,
        graph=b.build(),
        motor_ir=merged,
    )


def _convert_inkml_path_to_record(args_tuple: Tuple[str, float]) -> Optional[TrainingRecord]:
    """Worker-safe helper converting one MathWriting .inkml file into a TrainingRecord."""
    path_str, max_error_mm = args_tuple
    from openwriting.data import parse_inkml_file

    try:
        sample = parse_inkml_file(Path(path_str))
        return _build_record_from_mathwriting(sample, fit_cfg=BezierFitConfig(max_error_mm=max_error_mm))
    except Exception:
        return None


def load_real_training_corpus(
    *,
    data_root: Path,
    manifest_dir: Optional[Path] = None,
    max_casia_lines: int = 4000,
    max_mathwriting: int = 2000,
    num_mixed_docs: int = 4,
    val_fraction: float = 0.15,
    num_workers: int = 1,
    corpus_cache: Optional[Path] = None,
    seed: int = 42,
) -> Tuple[List[TrainingRecord], List[TrainingRecord], Dict[str, List[MotorIR]], set[str]]:
    """Load real writer-disjoint train & val corpora from CASIA-OLHWDB (.h5/.pot) & MathWriting.

    Returns:
        (train_records, val_records, writer_ref_pool, train_writer_ids)
    """
    if corpus_cache is not None and corpus_cache.exists():
        t_c = time.monotonic()
        with corpus_cache.open("rb") as fh:
            cached = pickle.load(fh)
        print(
            f"[MotorField] Loaded cached corpus from {corpus_cache} in {time.monotonic() - t_c:.2f}s "
            f"(train={len(cached[0])}, val={len(cached[1])}, writers={len(cached[3])})",
            flush=True,
        )
        return cached

    t_load = time.monotonic()
    rng = random.Random(seed)
    fit_cfg = BezierFitConfig(max_error_mm=0.25)
    all_records: List[TrainingRecord] = []
    workers = max(1, int(num_workers))

    # 1. DiffInk / CASIA-OLHWDB 2.x online Chinese text lines (.h5)
    h5_files = sorted(list(data_root.rglob("*.h5")) + list(data_root.rglob("*.hdf5")))
    casia_count = 0
    raw_lines: List[Any] = []
    for hf in h5_files:
        if len(raw_lines) >= max_casia_lines:
            break
        try:
            for line in iter_diffink_h5_lines(hf, max_lines=max_casia_lines - len(raw_lines)):
                raw_lines.append(line)
        except ImportError:
            break

    if raw_lines:
        print(
            f"[MotorField] Fitting {len(raw_lines)} CASIA-OLHWDB2 lines with {workers} worker(s)...",
            flush=True,
        )
        if workers > 1 and len(raw_lines) >= 32:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for rec in ex.map(
                    _convert_diffink_line_to_record,
                    [(ln, fit_cfg.max_error_mm) for ln in raw_lines],
                    chunksize=16,
                ):
                    if rec is not None:
                        all_records.append(rec)
                        casia_count += 1
        else:
            for ln in raw_lines:
                rec = _convert_diffink_line_to_record((ln, fit_cfg.max_error_mm))
                if rec is not None:
                    all_records.append(rec)
                    casia_count += 1
        print(
            f"[MotorField] Fitted {casia_count} CASIA lines in {time.monotonic() - t_load:.1f}s",
            flush=True,
        )

    # 2. CASIA-OLHWDB 1.x isolated characters (.pot) grouped per single writer into lines
    pot_files = sorted(data_root.rglob("*.pot"))
    for pf in pot_files:
        if casia_count >= max_casia_lines:
            break
        buf: List[PotSample] = []
        for s in iter_pot_file(pf, max_samples=64):
            buf.append(s)
            if len(buf) >= 6:
                rec = _build_line_record_from_pot_group(
                    buf,
                    sample_id=f"pot:{pf.stem}:{casia_count}",
                    fit_cfg=fit_cfg,
                )
                buf = []
                if rec is not None:
                    all_records.append(rec)
                    casia_count += 1
                    if casia_count >= max_casia_lines:
                        break
        if buf and casia_count < max_casia_lines:
            rec = _build_line_record_from_pot_group(
                buf, sample_id=f"pot:{pf.stem}:{casia_count}", fit_cfg=fit_cfg
            )
            if rec is not None:
                all_records.append(rec)
                casia_count += 1

    # 3. Google MathWriting (.inkml via manifest / dir / .tgz) with REAL MEASURED timing
    mw_count = 0
    mw_manifest = (manifest_dir / "mathwriting.jsonl") if (manifest_dir and (manifest_dir / "mathwriting.jsonl").exists()) else None
    mw_paths: List[str] = []
    if mw_manifest is not None and max_mathwriting > 0:
        n_val_mw = max(1, int(max_mathwriting * val_fraction))
        n_train_mw = max_mathwriting - n_val_mw
        tr_paths: List[str] = []
        va_paths: List[str] = []
        for mrec in iter_manifest(mw_manifest):
            if mrec.split == "train" and len(tr_paths) < n_train_mw:
                tr_paths.append(str(mrec.shard_path))
            elif mrec.split == "val" and len(va_paths) < n_val_mw:
                va_paths.append(str(mrec.shard_path))
            if len(tr_paths) >= n_train_mw and len(va_paths) >= n_val_mw:
                break
        mw_paths = tr_paths + va_paths

    if mw_paths:
        print(
            f"[MotorField] Loading {len(mw_paths)} MathWriting InkMLs from manifest with {workers} worker(s)...",
            flush=True,
        )
        if workers > 1 and len(mw_paths) >= 32:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for rec in ex.map(
                    _convert_inkml_path_to_record,
                    [(p, fit_cfg.max_error_mm) for p in mw_paths],
                    chunksize=32,
                ):
                    if rec is not None:
                        all_records.append(rec)
                        mw_count += 1
        else:
            for p in mw_paths:
                rec = _convert_inkml_path_to_record((p, fit_cfg.max_error_mm))
                if rec is not None:
                    all_records.append(rec)
                    mw_count += 1
    else:
        has_inkml = next(data_root.rglob("*.inkml"), None) is not None
        tgz_files = sorted(data_root.rglob("mathwriting*.tgz"))
        if has_inkml:
            for sample in iter_mathwriting_dir(data_root, max_samples=max_mathwriting):
                rec = _build_record_from_mathwriting(sample, fit_cfg=fit_cfg)
                if rec is not None:
                    all_records.append(rec)
                    mw_count += 1
        elif tgz_files:
            for sample in iter_mathwriting_tgz(tgz_files[0], max_samples=max_mathwriting):
                rec = _build_record_from_mathwriting(sample, fit_cfg=fit_cfg)
                if rec is not None:
                    all_records.append(rec)
                    mw_count += 1

    # Writer-disjoint split (respects frozen manifests if present, else deterministic writer hash)
    manifest_splits = _load_manifest_writer_splits(manifest_dir)
    train_recs: List[TrainingRecord] = []
    val_recs: List[TrainingRecord] = []
    writer_ref_pool: Dict[str, List[MotorIR]] = {}
    train_writers: set[str] = set()

    for rec in all_records:
        if rec.writer_id is not None:
            if rec.writer_id in manifest_splits:
                is_val = manifest_splits[rec.writer_id] != "train"
            else:
                is_val = _writer_is_val(rec.writer_id, val_fraction=val_fraction)
            writer_ref_pool.setdefault(rec.writer_id, []).append(rec.motor_ir)
        else:
            is_val = _writer_is_val(rec.sample_id, val_fraction=val_fraction)

        if is_val:
            val_recs.append(rec)
        else:
            train_recs.append(rec)
            if rec.writer_id is not None:
                train_writers.add(rec.writer_id)

    # Mix procedural mixed documents (strictly synthetic_composed, writer_id=None) into train
    if num_mixed_docs > 0:
        train_recs.extend(_build_procedural_mixed_records(num_mixed_docs, seed=seed))

    # Ensure both splits are non-empty on tiny corpora
    if not val_recs and len(train_recs) >= 2:
        val_recs.append(train_recs.pop())
    if not train_recs and val_recs:
        train_recs.append(val_recs.pop())

    rng.shuffle(train_recs)
    result = (train_recs, val_recs, writer_ref_pool, train_writers)
    print(
        f"[MotorField] Corpus ready in {time.monotonic() - t_load:.1f}s: "
        f"train={len(train_recs)} val={len(val_recs)} casia={casia_count} mw={mw_count} train_writers={len(train_writers)}",
        flush=True,
    )
    if corpus_cache is not None:
        corpus_cache.parent.mkdir(parents=True, exist_ok=True)
        tmp_c = corpus_cache.with_suffix(corpus_cache.suffix + ".tmp")
        with tmp_c.open("wb") as fh:
            pickle.dump(result, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_c, corpus_cache)
    return result


def _pick_heldout_writer_lines(
    rec: TrainingRecord,
    writer_ref_pool: Dict[str, List[MotorIR]],
    rng: random.Random,
    max_lines: int = 2,
) -> List[MotorIR]:
    """Select 1..max_lines held-out MotorIR lines of the SAME writer (never target leakage!)."""
    if rec.writer_id is None:
        return []
    pool = writer_ref_pool.get(rec.writer_id, [])
    others = [m for m in pool if m is not rec.motor_ir]
    if not others:
        return []
    k = min(max(1, int(max_lines)), len(others))
    return rng.sample(others, k=k)


def _pick_heldout_writer_ref(
    rec: TrainingRecord,
    writer_ref_pool: Dict[str, List[MotorIR]],
    rng: random.Random,
) -> Optional[MotorIR]:
    """Select a reference MotorIR from OTHER samples of the same writer (never target leakage!)."""
    chosen = _pick_heldout_writer_lines(rec, writer_ref_pool, rng, max_lines=3)
    if not chosen:
        return None
    return MotorIR.concat(chosen, reindex_strokes=True) if len(chosen) > 1 else chosen[0]


# ---------------------------------------------------------------------------
# Optimization, evaluation, and E04 ablation metrics
# ---------------------------------------------------------------------------


def _build_adamw(
    modules: Sequence[nn.Module],
    lr: float,
    weight_decay: float,
    *,
    extra_module_lrs: Optional[Sequence[Tuple[nn.Module, float]]] = None,
) -> AdamW:
    """Build AdamW with decoupled decay/no-decay groups and optional differential-LR modules."""
    seen_ids: set[int] = set()
    param_groups: List[Dict[str, Any]] = []

    def _collect(mod_list: Sequence[nn.Module], group_lr: float, *, include_frozen: bool = False) -> None:
        decay, no_decay = [], []
        for mod in mod_list:
            for name, param in mod.named_parameters():
                pid = id(param)
                if pid in seen_ids:
                    continue
                if not include_frozen and not param.requires_grad:
                    continue
                seen_ids.add(pid)
                if (
                    param.ndim <= 1
                    or name.endswith(".bias")
                    or "norm" in name.lower()
                    or "emb" in name.lower()
                    or "prior" in name.lower()
                ):
                    no_decay.append(param)
                else:
                    decay.append(param)
        if decay:
            param_groups.append({"params": decay, "lr": group_lr, "weight_decay": weight_decay})
        if no_decay:
            param_groups.append({"params": no_decay, "lr": group_lr, "weight_decay": 0.0})

    _collect(modules, lr, include_frozen=False)
    if extra_module_lrs:
        for mod, sub_lr in extra_module_lrs:
            # Include scheduled-unfreeze modules from step 0 so resume & cosine LR stay exact
            _collect([mod], sub_lr, include_frozen=True)

    return AdamW(param_groups, lr=lr, betas=(0.9, 0.95))


def _build_cosine_lr(optimizer: AdamW, warmup_steps: int, max_steps: int, min_ratio: float = 0.05) -> LambdaLR:
    w = max(0, int(warmup_steps))
    t = max(1, int(max_steps))

    def fn(step: int) -> float:
        if w > 0 and step < w:
            return float(step + 1) / float(w)
        if t <= w:
            return 1.0
        prog = min(1.0, max(0.0, float(step - w) / float(t - w)))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return LambdaLR(optimizer, fn)


def _save_colab_checkpoint(
    path: Path,
    *,
    model: MotorFieldModel,
    writer_encoder: Optional[OnlineWriterEncoder],
    enrollment_pipe: Optional[nn.Module] = None,
    optimizer: AdamW,
    scheduler: LambdaLR,
    step: int,
    epoch: int,
    best_val_loss: float,
    args_dict: Dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload: Dict[str, Any] = {
        "model_state_dict": model.state_dict(),
        "writer_encoder_state_dict": writer_encoder.state_dict() if writer_encoder is not None else None,
        "enrollment_state_dict": enrollment_pipe.state_dict() if enrollment_pipe is not None else None,
        "enrollment_preset": getattr(enrollment_pipe, "preset", None) if enrollment_pipe is not None else None,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": int(step),
        "epoch": int(epoch),
        "best_val_loss": float(best_val_loss),
        "rng_state": capture_rng_state(),
        "args": args_dict,
        "model_preset": model.config.preset,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def _save_standalone_enrollment_checkpoint(
    path: Path,
    enrollment_pipe: nn.Module,
    *,
    step: int,
    best_val_loss: float,
) -> Path:
    """Save jointly fine-tuned EnrollmentPipeline in standard Enrollment checkpoint format."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    sd = enrollment_pipe.state_dict()
    payload: Dict[str, Any] = {
        "preset": getattr(enrollment_pipe, "preset", "full"),
        "model_state_dict": sd,
        "pipeline_state_dict": sd,
        "step": int(step),
        "best_val_loss": float(best_val_loss),
        "joint_motorfield_tuned": True,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def _load_colab_checkpoint(
    path: Path,
    *,
    model: MotorFieldModel,
    writer_encoder: Optional[OnlineWriterEncoder],
    enrollment_pipe: Optional[nn.Module] = None,
    optimizer: AdamW,
    scheduler: LambdaLR,
    device: torch.device,
) -> Tuple[int, int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if writer_encoder is not None and ckpt.get("writer_encoder_state_dict") is not None:
        writer_encoder.load_state_dict(ckpt["writer_encoder_state_dict"])
    if enrollment_pipe is not None and ckpt.get("enrollment_state_dict") is not None:
        enrollment_pipe.load_state_dict(ckpt["enrollment_state_dict"], strict=False)
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return int(ckpt["step"]), int(ckpt["epoch"]), float(ckpt.get("best_val_loss", float("inf")))


def _load_optional_human_critic(
    ckpt_path: Optional[str],
    device: torch.device,
) -> Optional[nn.Module]:
    """Lazily load frozen HumanVsAICritic for differentiable Phase 2 human-casualness guidance."""
    if not ckpt_path or not Path(ckpt_path).exists():
        return None
    from openwriting.verification.human_critic import load_human_critic

    critic = load_human_critic(Path(ckpt_path), device=device)
    critic.eval()
    for p in critic.parameters():
        p.requires_grad = False
    print(f"[MotorField] Loaded frozen HumanVsAICritic from {ckpt_path}", flush=True)
    return critic


def render_pred_line_strip_r0(
    bezier_mm: torch.Tensor,
    pressure: torch.Tensor,
    operation: torch.Tensor,
    *,
    node_id: Optional[torch.Tensor] = None,
    graph: Optional[DocumentGraph] = None,
    strip_h: int = 96,
    strip_w: int = 512,
    samples_per_segment: int = 8,
    max_segments: int = 180,
) -> Optional[torch.Tensor]:
    """Differentiably rasterize one predicted horizontal text line into `(1, 1, 96, 512)` ink strip in `[0, 1]`.

    For multi-line mixed documents, cleanly slices a single prose LINE so HumanVsAICritic
    always receives a true horizontal line strip (matching CASIA-HWDB2) at fast GPU speed.
    """
    from openwriting.renderer.r0_coverage import render_r0_tile

    is_ink = (operation != int(Operation.LIFT)) & (operation != int(Operation.AIR_MOVE))
    if not bool(is_ink.any().item()):
        return None

    # If multi-line document, isolate one prose LINE (never squish a whole A4 page into 96x512!)
    sel_mask = is_ink
    if graph is not None and node_id is not None:
        nid_np = node_id.detach().cpu().numpy()
        ink_np = is_ink.detach().cpu().numpy()
        line_to_segs: Dict[int, List[int]] = {}
        for s_i in np.flatnonzero(ink_np).tolist():
            nid = int(nid_np[s_i])
            if 0 <= nid < graph.num_nodes and int(graph.node_type[nid]) == int(NodeType.GLYPH):
                pid = int(graph.parent_id[nid])
                if 0 <= pid < graph.num_nodes and int(graph.node_type[pid]) == int(NodeType.LINE):
                    line_to_segs.setdefault(pid, []).append(s_i)
        if line_to_segs:
            # Pick the richest prose line (capped to max_segments for bounded A100 step time)
            best_line_segs = max(line_to_segs.values(), key=len)[:max_segments]
            sel_idx = torch.tensor(best_line_segs, device=bezier_mm.device, dtype=torch.long)
            bezier_mm = bezier_mm[sel_idx]
            pressure = pressure[sel_idx]
            operation = operation[sel_idx]
            sel_mask = torch.ones((bezier_mm.shape[0],), device=bezier_mm.device, dtype=torch.bool)
        elif int(is_ink.sum().item()) > max_segments:
            sel_idx = torch.nonzero(is_ink, as_tuple=False).squeeze(-1)[:max_segments]
            bezier_mm = bezier_mm[sel_idx]
            pressure = pressure[sel_idx]
            operation = operation[sel_idx]
            sel_mask = torch.ones((bezier_mm.shape[0],), device=bezier_mm.device, dtype=torch.bool)
    elif int(is_ink.sum().item()) > max_segments:
        sel_idx = torch.nonzero(is_ink, as_tuple=False).squeeze(-1)[:max_segments]
        bezier_mm = bezier_mm[sel_idx]
        pressure = pressure[sel_idx]
        operation = operation[sel_idx]
        sel_mask = torch.ones((bezier_mm.shape[0],), device=bezier_mm.device, dtype=torch.bool)

    device = bezier_mm.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bez_f = bezier_mm.float()
        press_f = pressure.float()
        with torch.no_grad():
            pts_ink = bez_f[sel_mask].reshape(-1, 2)
            x0 = float(pts_ink[:, 0].min().item())
            y0 = float(pts_ink[:, 1].min().item())
            x1 = float(pts_ink[:, 0].max().item())
            y1 = float(pts_ink[:, 1].max().item())
            span_x = max(x1 - x0, 2.0)
            span_y = max(y1 - y0, 2.0)
            pad_y = 0.18 * span_y
            pad_x = 0.20 * span_y
            vis_h_mm = span_y + 2.0 * pad_y
            vis_w_mm = span_x + 2.0 * pad_x
            # Fit height into strip_h, shrinking DPI if line is wider than strip_w/strip_h aspect
            dpi_h = float(strip_h) * 25.4 / max(vis_h_mm, 1.0)
            dpi_w = float(strip_w) * 25.4 / max(vis_w_mm, 1.0)
            dpi = min(dpi_h, dpi_w)
            px_mm = 25.4 / max(dpi, 1e-3)
            actual_h_mm = float(strip_h) * px_mm
            origin_x = x0 - pad_x
            origin_y = 0.5 * (y0 + y1) - 0.5 * actual_h_mm
            stroke_w_mm = max(0.30, min(0.65, 0.052 * span_y))

        r0_out = render_r0_tile(
            bezier_mm=bez_f,
            pressure=press_f,
            width_mm=stroke_w_mm,
            operation=operation,
            tile_origin_mm=(origin_x, origin_y),
            tile_size_px=(int(strip_h), int(strip_w)),
            dpi=dpi,
            samples_per_segment=samples_per_segment,
            chunk_size=256,
        )
        return r0_out.coverage.clamp(0.0, 1.0).unsqueeze(0).unsqueeze(0)


def build_differentiable_pred_reference_batch(
    bezier_mm: torch.Tensor,
    pressure: torch.Tensor,
    operation: torch.Tensor,
    node_id: torch.Tensor,
    *,
    graph: Optional[DocumentGraph] = None,
    max_patches: int = 6,
    samples_per_segment: int = 8,
) -> Optional[ReferenceBatch]:
    """Differentiably render predicted glyph crops into a Contract v1.0 ``ReferenceBatch``.

    Used for leak-free Phase 3 cycle-style consistency: renders up to ``max_patches``
    predicted glyph crops via Tier-R0 in FP32 with full autograd connectivity into
    ``bezier_mm`` and ``pressure`` so the strictly frozen ``EnrollmentPipeline.reference_encoder``
    can match predicted writer embeddings back to the reference writer embedding.
    """
    from openwriting.enrollment.preprocess import LINE_FEATURE_DIM, PATCH_SIZE, compute_soft_skeleton
    from openwriting.renderer.r0_coverage import render_r0_tile

    is_ink = (operation != int(Operation.LIFT)) & (operation != int(Operation.AIR_MOVE))
    if not bool(is_ink.any().item()):
        return None

    nid_np = node_id.detach().cpu().numpy()
    ink_indices = np.flatnonzero(is_ink.detach().cpu().numpy()).tolist()
    if not ink_indices:
        return None

    # Group contact segments by glyph node_id; if multi-line graph, pick the richest prose LINE
    by_line_node: Dict[int, Dict[int, List[int]]] = {}
    fallback_by_node: Dict[int, List[int]] = {}
    for s_i in ink_indices:
        nid = int(nid_np[s_i])
        if graph is not None and 0 <= nid < graph.num_nodes:
            if int(graph.node_type[nid]) != int(NodeType.GLYPH):
                continue
            pid = int(graph.parent_id[nid])
            if 0 <= pid < graph.num_nodes and int(graph.node_type[pid]) == int(NodeType.LINE):
                by_line_node.setdefault(pid, {}).setdefault(nid, []).append(s_i)
            fallback_by_node.setdefault(nid, []).append(s_i)
        else:
            fallback_by_node.setdefault(nid, []).append(s_i)

    if by_line_node:
        chosen_by_node = max(by_line_node.values(), key=len)
    else:
        chosen_by_node = fallback_by_node
    if not chosen_by_node:
        return None

    device = bezier_mm.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        bez_f = bezier_mm.float()
        press_f = pressure.float()

        # Order glyph groups left-to-right and subsample evenly to at most max_patches
        groups: List[Tuple[float, List[int]]] = []
        with torch.no_grad():
            for segs in chosen_by_node.values():
                idx_t = torch.tensor(segs, device=device, dtype=torch.long)
                mean_x = float(bez_f[idx_t, :, 0].mean().item())
                groups.append((mean_x, segs))
        groups.sort(key=lambda item: item[0])
        cap = max(1, int(max_patches))
        if len(groups) > cap:
            pick = np.linspace(0, len(groups) - 1, cap, dtype=np.int64)
            groups = [groups[int(k)] for k in pick]

        all_sel = [s for _, segs in groups for s in segs]
        all_idx_t = torch.tensor(all_sel, device=device, dtype=torch.long)
        with torch.no_grad():
            line_x0 = float(bez_f[all_idx_t, :, 0].min().item())
            line_y0 = float(bez_f[all_idx_t, :, 1].min().item())
        px_per_mm = 6.0

        hw_list: List[torch.Tensor] = []
        rgb_list: List[torch.Tensor] = []
        box_list: List[torch.Tensor] = []

        for _, segs in groups:
            idx_t = torch.tensor(segs, device=device, dtype=torch.long)
            bez_g = bez_f[idx_t]
            press_g = press_f[idx_t]
            op_g = operation[idx_t]

            # Differentiable virtual line pixel bounding box so box_geometry & biometrics backprop
            pts_x = bez_g[..., 0].reshape(-1)
            pts_y = bez_g[..., 1].reshape(-1)
            gx0_t = pts_x.min()
            gx1_t = pts_x.max()
            gy0_t = pts_y.min()
            gy1_t = pts_y.max()

            with torch.no_grad():
                gx0 = float(gx0_t.item())
                gx1 = float(gx1_t.item())
                gy0 = float(gy0_t.item())
                gy1 = float(gy1_t.item())
                bw = max(gx1 - gx0, 0.8)
                bh = max(gy1 - gy0, 0.8)
                cx = 0.5 * (gx0 + gx1)
                cy = 0.5 * (gy0 + gy1)
                side_mm = max(bw, bh) * 1.18
                origin_mm = (cx - 0.5 * side_mm, cy - 0.5 * side_mm)
                dpi = float(PATCH_SIZE) * 25.4 / max(side_mm, 0.5)
                width_mm = max(0.28, min(0.55, 0.048 * side_mm))

            r0_out = render_r0_tile(
                bezier_mm=bez_g,
                pressure=press_g,
                width_mm=width_mm,
                operation=op_g,
                tile_origin_mm=origin_mm,
                tile_size_px=(PATCH_SIZE, PATCH_SIZE),
                dpi=dpi,
                samples_per_segment=samples_per_segment,
                chunk_size=256,
            )
            hw_list.append(r0_out.coverage.clamp(0.0, 1.0).unsqueeze(0))
            rgb_list.append(r0_out.rgb_linear.clamp(0.0, 1.0))

            bx1 = (gx0_t - line_x0) * px_per_mm + 4.0
            by1 = (gy0_t - line_y0) * px_per_mm + 4.0
            bx2 = torch.maximum((gx1_t - line_x0) * px_per_mm + 4.0, bx1 + 2.0)
            by2 = torch.maximum((gy1_t - line_y0) * px_per_mm + 4.0, by1 + 2.0)
            box_list.append(torch.stack([bx1, by1, bx2, by2], dim=0))

        if not hw_list:
            return None

        n_p = len(hw_list)
        hw_t = torch.stack(hw_list, dim=0).unsqueeze(0)  # [1, P, 1, 96, 96]
        rgb_t = torch.stack(rgb_list, dim=0).unsqueeze(0)  # [1, P, 3, 96, 96]
        skel_t = compute_soft_skeleton(hw_t)  # [1, P, 1, 96, 96]
        occ_t = torch.zeros_like(hw_t)
        valid_t = torch.ones((1, n_p), device=device, dtype=torch.bool)
        box_t = torch.stack(box_list, dim=0).unsqueeze(0)  # [1, P, 4]
        lid_t = torch.zeros((1, n_p), device=device, dtype=torch.int32)
        cid_t = torch.full((1, n_p), -1, device=device, dtype=torch.int32)
        cconf_t = torch.zeros((1, n_p), device=device, dtype=torch.float32)
        lf_t = torch.zeros((1, 1, LINE_FEATURE_DIM), device=device, dtype=torch.float32)
        # Keep line_valid=False so ReferenceEncoder pools strictly over differentiable patch tokens
        lvalid_t = torch.zeros((1, 1), device=device, dtype=torch.bool)

        return ReferenceBatch(
            rgb=rgb_t,
            handwriting=hw_t,
            occlusion=occ_t,
            valid=valid_t,
            box_xyxy=box_t,
            line_id=lid_t,
            content_id=cid_t,
            content_conf=cconf_t,
            skeleton=skel_t,
            line_features=lf_t,
            line_valid=lvalid_t,
        )


def compute_cycle_style_loss(
    enrollment_pipe: nn.Module,
    pred_rb: ReferenceBatch,
    wp_ref: WriterPosterior,
) -> Tuple[torch.Tensor, float]:
    """Leak-free differentiable cycle-style loss via strictly frozen ``EnrollmentPipeline.reference_encoder``.

    Matches predicted glyph crops' re-encoded ``WriterPosterior`` against the reference
    writer's detached posterior (global cosine + global mean + active gesture families +
    calibrated biometric tail ``rhythm[:, 24:32]``). Never touches ``WriterVerifier``.
    """
    device = wp_ref.global_mean.device
    with torch.amp.autocast(device_type=device.type, enabled=False):
        wp_pred = enrollment_pipe.reference_encoder(pred_rb)
        g_pred = wp_pred.global_mean.float()
        g_ref = wp_ref.global_mean.detach().float()
        cos_sim = F.cosine_similarity(g_pred, g_ref, dim=-1).mean()
        l_cos = 1.0 - cos_sim
        l_mu = F.smooth_l1_loss(g_pred, g_ref, beta=0.5)

        ev_ref = wp_ref.gesture_evidence.detach().float()
        ev_mask = (ev_ref > 0.05).float()  # [B, 96]
        if float(ev_mask.sum().item()) > 0.0:
            gest_diff = F.smooth_l1_loss(
                wp_pred.gesture_mean.float(),
                wp_ref.gesture_mean.detach().float(),
                beta=0.5,
                reduction="none",
            ).mean(dim=-1)  # [B, 96]
            l_gest = (gest_diff * ev_mask).sum() / ev_mask.sum().clamp_min(1.0)
        else:
            l_gest = torch.zeros((), device=device, dtype=torch.float32)

        l_bio = F.smooth_l1_loss(
            wp_pred.rhythm[:, 24:32].float(),
            wp_ref.rhythm[:, 24:32].detach().float(),
            beta=0.25,
        )
        l_cycle = 0.55 * l_cos + 0.15 * l_mu + 0.15 * l_gest + 0.15 * l_bio
        return l_cycle, float(cos_sim.detach().item())


def _compute_line_rhythm_stats(graph: DocumentGraph, motor_ir: MotorIR) -> Tuple[float, float]:
    """Compute `(char_height_cv, spacing_cv)` across prose line glyphs of a generated MotorIR."""
    line_glyphs: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for nid in range(graph.num_nodes):
        if int(graph.node_type[nid]) != int(NodeType.GLYPH):
            continue
        pid = int(graph.parent_id[nid])
        if pid < 0 or pid >= graph.num_nodes or int(graph.node_type[pid]) != int(NodeType.LINE):
            continue
        segs = np.flatnonzero((motor_ir.node_id == nid) & motor_ir.is_contact_mask())
        if len(segs) == 0:
            continue
        pts = motor_ir.bezier_mm[segs].reshape(-1, 2)
        gx0, gy0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        gx1, gy1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        line_glyphs.setdefault(pid, []).append((gx0, gy0, gx1, gy1))

    h_cvs: List[float] = []
    s_cvs: List[float] = []
    for boxes in line_glyphs.values():
        if len(boxes) < 3:
            continue
        boxes.sort(key=lambda b: 0.5 * (b[0] + b[2]))
        hs = np.array([max(b[3] - b[1], 0.2) for b in boxes], dtype=np.float32)
        cxs = np.array([0.5 * (b[0] + b[2]) for b in boxes], dtype=np.float32)
        # Filter tiny punctuation dots from height CV
        h_q75 = float(np.percentile(hs, 75))
        body_hs = hs[hs >= 0.40 * h_q75]
        if len(body_hs) >= 3 and float(body_hs.mean()) > 1e-3:
            h_cvs.append(float(body_hs.std() / body_hs.mean()))
        pitches = np.diff(cxs)
        pos_p = pitches[pitches > 0.5]
        if len(pos_p) >= 2 and float(pos_p.mean()) > 1e-3:
            s_cvs.append(float(pos_p.std() / pos_p.mean()))

    return (
        float(np.mean(h_cvs)) if h_cvs else 0.0,
        float(np.mean(s_cvs)) if s_cvs else 0.0,
    )


@torch.no_grad()
def evaluate_motorfield(
    model: MotorFieldModel,
    writer_encoder: OnlineWriterEncoder,
    val_records: Sequence[TrainingRecord],
    writer_ref_pool: Dict[str, List[MotorIR]],
    *,
    enrollment_pipe: Optional[nn.Module] = None,
    human_critic: Optional[nn.Module] = None,
    ref_cache: Optional[ReferenceTileCache] = None,
    ref_render_mode: str = "r0",
    max_ref_patches: int = 16,
    max_cycle_patches: int = 6,
    casualness_loss_weight: float = 0.35,
    ablation_canonical_only: bool = False,
    max_eval_samples: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate validation loss, Chamfer, style, cycle-style, casualness, P_human, rhythm CVs, D_repeat, & 9/9 gate."""
    model.eval()
    writer_encoder.eval()
    if enrollment_pipe is not None:
        enrollment_pipe.eval()
    if human_critic is not None:
        human_critic.eval()
    rng = random.Random(seed)
    device = next(model.parameters()).device

    def _eval_encode(rec: TrainingRecord) -> WriterPosterior:
        if enrollment_pipe is not None:
            ref_lines = _pick_heldout_writer_lines(rec, writer_ref_pool, rng, max_lines=2)
            if ref_lines:
                eval_mode = "r0" if ref_render_mode == "fast_r0_r1" else ref_render_mode
                rb = build_reference_batch_from_motor_irs(
                    ref_lines,
                    cache=ref_cache,
                    mode=eval_mode,
                    max_patches=max_ref_patches,
                    device=device,
                    rng=rng,
                )
                if rb is not None:
                    wp_e, _ = enrollment_pipe.encode(rb, seed=None)
                    return wp_e.to(device)
            return enrollment_pipe.motor_dictionary.prior_posterior(batch_size=1, device=device)
        ref_ir = _pick_heldout_writer_ref(rec, writer_ref_pool, rng)
        wp_o, _ = writer_encoder(ref_ir, drop_evidence=False)
        return wp_o

    losses, chamfers, geoms, times, var_accs, bounds, styles, casuals, p_humans = [], [], [], [], [], [], [], [], []
    cycle_losses, cycle_cosines = [], []
    for idx, rec in enumerate(val_records[:max_eval_samples]):
        wp = _eval_encode(rec)
        need_pg = (human_critic is not None) or (
            enrollment_pipe is not None and rec.writer_id is not None and float(wp.quality.detach().mean().item()) > 0.05
        )
        out = model.compute_variant_loss(
            rec.graph,
            wp,
            rec.motor_ir,
            seed=seed + idx,
            ablation_canonical_only=ablation_canonical_only,
            lambda_casualness=casualness_loss_weight,
            return_pred_geometry=need_pg,
        )
        losses.append(float(out["loss"].item()))
        chamfers.append(float(out["l_chamfer"].item()))
        geoms.append(float(out["l_geom"].item()))
        times.append(float(out["l_time"].item()))
        var_accs.append(float(out["variant_acc"].item()))
        bounds.append(float(out.get("l_boundary", torch.tensor(0.0)).item()))
        styles.append(float(out.get("l_style", torch.tensor(0.0)).item()))
        casuals.append(float(out.get("l_casualness", torch.tensor(0.0)).item()))
        if human_critic is not None and out.get("_pred_geometry") is not None:
            pg = out["_pred_geometry"]
            strip = render_pred_line_strip_r0(
                pg["bezier_mm"], pg["pressure"], pg["operation"], node_id=pg["node_id"], graph=rec.graph
            )
            if strip is not None:
                c_out = human_critic(strip)
                p_humans.append(float(c_out["prob_human"].mean().item()))
        if (
            enrollment_pipe is not None
            and rec.writer_id is not None
            and float(wp.quality.detach().mean().item()) > 0.05
            and out.get("_pred_geometry") is not None
        ):
            pg = out["_pred_geometry"]
            pred_rb = build_differentiable_pred_reference_batch(
                pg["bezier_mm"],
                pg["pressure"],
                pg["operation"],
                pg["node_id"],
                graph=rec.graph,
                max_patches=max_cycle_patches,
            )
            if pred_rb is not None:
                l_cyc, cyc_cos = compute_cycle_style_loss(enrollment_pipe, pred_rb, wp)
                cycle_losses.append(float(l_cyc.item()))
                cycle_cosines.append(float(cyc_cos))

    # Vertical-slice & full-page physics lab report Contract v1.0 9/9 validation + U2 boundary stats
    report_graph = compile_physics_lab_report()
    if enrollment_pipe is not None:
        wp_eval = enrollment_pipe.motor_dictionary.prior_posterior(batch_size=1, device=device)
        if writer_ref_pool:
            first_pool = next(iter(writer_ref_pool.values()))
            if first_pool:
                rb0 = build_reference_batch_from_motor_irs(
                    first_pool[:2],
                    cache=ref_cache,
                    mode="r0",
                    max_patches=max_ref_patches,
                    device=device,
                )
                if rb0 is not None:
                    wp_eval, _ = enrollment_pipe.encode(rb0, seed=None)
                    wp_eval = wp_eval.to(device)
    else:
        wp_eval = writer_encoder.prior_posterior(device)
        if writer_ref_pool:
            first_pool = next(iter(writer_ref_pool.values()))
            if first_pool:
                wp_eval, _ = writer_encoder(first_pool[0], drop_evidence=False)

    gen_ir = model.generate(
        report_graph,
        wp_eval,
        seed=seed,
        imperfections={"force_canonical": ablation_canonical_only},
    )
    val_rep = validate(report_graph, gen_ir)

    full_graph = compile_full_physics_lab_report()
    full_ir = model.generate(
        full_graph,
        wp_eval,
        seed=seed,
        imperfections={"force_canonical": ablation_canonical_only},
    )
    full_rep = validate(full_graph, full_ir)
    full_bstats = full_ir.metadata.get("boundary_ligature", {})

    # Compute repeated-char local diversity D_repeat(c, w) on report glyphs
    by_char: Dict[str, List[np.ndarray]] = {}
    for nid in range(report_graph.num_nodes):
        if int(report_graph.node_type[nid]) == int(NodeType.GLYPH):
            ch = report_graph.content_of(nid)
            segs = np.flatnonzero((gen_ir.node_id == nid) & gen_ir.is_contact_mask())
            if len(segs) > 0:
                bx = report_graph.box_xyxy_mm[nid]
                bw, bh = max(float(bx[2] - bx[0]), 1e-3), max(float(bx[3] - bx[1]), 1e-3)
                bez = gen_ir.bezier_mm[segs].copy()
                bez[..., 0] = (bez[..., 0] - bx[0]) / bw
                bez[..., 1] = (bez[..., 1] - bx[1]) / bh
                by_char.setdefault(ch, []).append(bez)
    rep_diffs: List[float] = []
    for occs in by_char.values():
        if len(occs) >= 2:
            for i in range(len(occs)):
                for j in range(i + 1, len(occs)):
                    if occs[i].shape == occs[j].shape:
                        rep_diffs.append(float(np.mean(np.abs(occs[i] - occs[j]))))
                    else:
                        rep_diffs.append(0.05)

    val_height_cv, val_spacing_cv = _compute_line_rhythm_stats(full_graph, full_ir)
    d_repeat_mean = float(np.mean(rep_diffs)) if rep_diffs else 0.0

    return {
        "ablation_canonical_only": bool(ablation_canonical_only),
        "val_samples": len(losses),
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_l_chamfer": float(np.mean(chamfers)) if chamfers else 0.0,
        "val_l_geom": float(np.mean(geoms)) if geoms else 0.0,
        "val_l_time": float(np.mean(times)) if times else 0.0,
        "val_l_boundary": float(np.mean(bounds)) if bounds else 0.0,
        "val_l_style": float(np.mean(styles)) if styles else 0.0,
        "val_l_cycle_style": float(np.mean(cycle_losses)) if cycle_losses else 0.0,
        "val_cycle_cos": float(np.mean(cycle_cosines)) if cycle_cosines else 0.0,
        "val_l_casualness": float(np.mean(casuals)) if casuals else 0.0,
        "val_p_human": float(np.mean(p_humans)) if p_humans else 0.0,
        "val_height_cv": val_height_cv,
        "val_spacing_cv": val_spacing_cv,
        "val_d_repeat": d_repeat_mean,
        "val_variant_acc": float(np.mean(var_accs)) if var_accs else 0.0,
        "d_repeat_mean": d_repeat_mean,
        "vertical_slice_passed": bool(val_rep.passed),
        "vertical_slice_realization_rate": float(val_rep.metrics.get("realization_rate", 0.0)),
        "vertical_slice_table_cell_rate": float(val_rep.metrics.get("table_cell_assignment_rate", 0.0)),
        "vertical_slice_max_anchor_err_ticks": float(
            val_rep.metrics.get("max_plot_anchor_error_ticks", 0.0)
        ),
        "full_report_passed": bool(full_rep.passed),
        "full_report_nodes": int(full_graph.num_nodes),
        "full_report_segments": int(full_ir.num_segments),
        "full_report_eligible_boundaries": int(full_bstats.get("eligible_boundaries", 0)),
        "full_report_visible_ligatures": int(full_bstats.get("visible_ligatures", 0)),
    }


# ---------------------------------------------------------------------------
# Synthetic real-format smoke dataset builder (zero local disk bloat)
# ---------------------------------------------------------------------------


def _create_smoke_dataset_tree(root: Path) -> None:
    """Create tiny real-format MakeMeAHanzi, CASIA .pot, and MathWriting .inkml files for --smoke."""
    mmh_dir = root / "makemeahanzi"
    mmh_dir.mkdir(parents=True, exist_ok=True)
    mmh_entries = [
        {"character": "实", "strokes": [], "medians": [[[480, 800], [540, 680]], [[220, 660], [820, 660]], [[180, 260], [840, 280]], [[520, 580], [200, 10]], [[540, 220], [820, 10]]]},
        {"character": "验", "strokes": [], "medians": [[[160, 680], [400, 680], [360, 360]], [[120, 180], [440, 240]], [[660, 740], [480, 400]], [[660, 740], [880, 420]], [[460, 40], [900, 40]]]},
        {"character": "匀", "strokes": [], "medians": [[[380, 780], [180, 460]], [[340, 620], [820, 640], [780, 40]], [[380, 440], [520, 340]], [[300, 160], [600, 280]]]},
        {"character": "测", "strokes": [], "medians": [[[140, 700], [220, 620]], [[120, 80], [220, 260]], [[320, 700], [320, 220]], [[320, 700], [580, 700], [580, 220]], [[860, 760], [860, 20]]]},
        {"character": "量", "strokes": [], "medians": [[[280, 760], [740, 760]], [[140, 420], [880, 420]], [[500, 340], [500, 20]], [[160, 20], [860, 20]]]},
    ]
    (mmh_dir / "graphics.txt").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in mmh_entries) + "\n",
        encoding="utf-8",
    )

    # CASIA .pot files across 6 distinct writers (each writing distinct personal variants!)
    casia_dir = root / "casia_olhwdb"
    casia_dir.mkdir(parents=True, exist_ok=True)
    chars = ["实", "验", "匀", "测", "量", "速"]
    for w_idx in range(6):
        rng = np.random.default_rng(100 + w_idx)
        slant = (w_idx - 2.5) * 4.0
        pot_samples: List[PotSample] = []
        for s_idx in range(12):
            ch = chars[s_idx % len(chars)]
            # Distinct stroke styles per writer group (testing real K-medoid clustering!)
            n_st = 3 if (w_idx % 2 == 0) else 4
            strokes = []
            for k in range(n_st):
                y0 = 15 + k * 20 + float(rng.normal(0, 2.0))
                pts = np.array(
                    [
                        [15 + slant * 0.2, y0],
                        [50 + float(rng.normal(0, 3.0)), y0 + float(rng.normal(0, 4.0))],
                        [85 - slant * 0.2, y0 + 5 + float(rng.normal(0, 2.0))],
                    ],
                    dtype=np.float64,
                )
                strokes.append(pts)
            pot_samples.append(PotSample(tag=ch, strokes=strokes, writer_id=f"casia_olhwdb:w{w_idx:03d}", sample_index=s_idx))
        write_pot_file(casia_dir / f"w{w_idx:03d}.pot", pot_samples)

    # MathWriting .inkml files with REAL measured timestamps (Δ, π, μ, Ω, 5, v)
    mw_dir = root / "mathwriting"
    mw_dir.mkdir(parents=True, exist_ok=True)
    mw_syms = [
        ("mw_delta_0", r"\Delta", "50 10 0.00, 15 85 0.05, 85 85 0.10, 50 10 0.15"),
        ("mw_delta_1", r"\Delta", "52 12 0.00, 18 82 0.06, 82 86 0.12, 52 12 0.18"),
        ("mw_pi_0", r"\pi", "18 35 0.00, 82 35 0.07"),
        ("mw_mu_0", r"\mu", "24 30 0.00, 22 92 0.08, 45 75 0.14, 70 60 0.19"),
        ("mw_omega_0", r"\Omega", "15 85 0.00, 35 85 0.04, 28 30 0.09, 50 15 0.13, 72 30 0.17, 65 85 0.22, 85 85 0.26"),
        ("mw_5_0", "5", "75 15 0.00, 25 15 0.04, 24 48 0.09, 68 55 0.14, 50 88 0.20, 22 82 0.25"),
    ]
    for sid, label, trace_str in mw_syms:
        xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<ink xmlns="http://www.w3.org/2003/InkML">\n'
            '  <traceFormat>\n'
            '    <channel name="X" type="decimal"/>\n'
            '    <channel name="Y" type="decimal"/>\n'
            '    <channel name="T" type="decimal" units="s"/>\n'
            '  </traceFormat>\n'
            f'  <annotation type="sampleId">{sid}</annotation>\n'
            f'  <annotation type="label">{label}</annotation>\n'
            f'  <annotation type="normalizedLabel">{label}</annotation>\n'
            f'  <trace id="0">{trace_str}</trace>\n'
            '</ink>\n'
        )
        (mw_dir / f"{sid}.inkml").write_text(xml, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    _seed_all(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    use_bf16 = bool(args.bf16) and (
        (device.type == "cuda" and torch.cuda.is_bf16_supported()) or device.type == "cpu"
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    # 1. Load writer-disjoint real corpus (+ procedural mixed documents)
    manifest_dir = Path(args.manifest_dir) if args.manifest_dir else None
    corpus_cache = Path(args.corpus_cache) if getattr(args, "corpus_cache", None) else None
    train_recs, val_recs, writer_ref_pool, train_writers = load_real_training_corpus(
        data_root=data_root,
        manifest_dir=manifest_dir,
        max_casia_lines=args.max_casia_lines,
        max_mathwriting=args.max_mathwriting,
        num_mixed_docs=args.num_mixed_docs,
        val_fraction=args.val_fraction,
        num_workers=getattr(args, "num_workers", 1),
        corpus_cache=corpus_cache,
        seed=args.seed,
    )
    if not train_recs:
        raise RuntimeError(
            f"No training records found under {data_root}. Run scripts/datasets/download_open_datasets.py or use --smoke."
        )

    # 2. Build / load real StrokeBank (MakeMeAHanzi + CASIA train-writer clusters + MathWriting symbols)
    cache_path = Path(args.stroke_bank_cache) if args.stroke_bank_cache else (output_dir / "stroke_bank_cache.npz")
    mmh_path = data_root / "makemeahanzi"
    if not mmh_path.exists():
        found = sorted(data_root.rglob("graphics.txt"))
        mmh_path = found[0] if found else mmh_path
    mw_path = data_root / "mathwriting"
    if not mw_path.exists():
        found_tgz = sorted(data_root.rglob("mathwriting*.tgz"))
        mw_path = found_tgz[0] if found_tgz else mw_path

    stroke_bank = StrokeBank.from_real_datasets(
        num_variants=args.num_variants,
        makemeahanzi_path=mmh_path if mmh_path.exists() else None,
        casia_path=data_root if data_root.exists() else None,
        mathwriting_path=mw_path if mw_path.exists() else None,
        cache_path=cache_path,
        max_casia_samples=args.max_bank_casia_samples,
        max_mathwriting_samples=args.max_bank_mw_samples,
        writer_filter=train_writers if train_writers else None,
        rebuild_cache=args.rebuild_bank_cache,
    )

    # 3. Initialize Route C MotorField + trained EnrollmentPipeline OR Stage-1 OnlineWriterEncoder
    model = MotorFieldModel(
        MotorFieldConfig.from_preset(args.preset, num_variants=args.num_variants),
        stroke_bank=stroke_bank,
    ).to(device)
    if getattr(args, "init_from", None) and not args.resume:
        init_path = Path(args.init_from)
        if init_path.exists():
            init_ckpt = torch.load(init_path, map_location=device, weights_only=False)
            init_state = init_ckpt.get("model_state_dict", init_ckpt.get("state_dict", init_ckpt))
            if isinstance(init_state, dict):
                incompat = model.load_state_dict(init_state, strict=False)
                print(
                    f"[MotorField] Warm-started weights from {init_path} "
                    f"(missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)})",
                    flush=True,
                )

    writer_encoder = OnlineWriterEncoder(d_model=128 if args.preset == "tiny" else 256).to(device)
    enrollment_pipe = _load_optional_enrollment_pipeline(
        args.enrollment_ckpt,
        device,
        preset_override=getattr(args, "enrollment_preset", "auto"),
        create_fresh_if_missing=bool(getattr(args, "use_enrollment_pipeline", False)),
    )
    ref_cache = ReferenceTileCache(max_entries=2048) if enrollment_pipe is not None else None
    human_critic = _load_optional_human_critic(getattr(args, "human_critic_ckpt", None), device)
    human_loss_weight = float(getattr(args, "human_loss_weight", 0.80))
    human_critic_warmup = max(0, int(getattr(args, "human_critic_warmup_steps", 200)))
    casualness_loss_weight = float(getattr(args, "casualness_loss_weight", 0.35))
    cycle_style_weight = max(0.0, float(getattr(args, "cycle_style_weight", 0.40)))
    cycle_style_warmup = max(0, int(getattr(args, "cycle_style_warmup_steps", 100)))
    max_cycle_patches = max(1, int(getattr(args, "max_cycle_patches", 6)))
    freeze_enr_steps = int(getattr(args, "freeze_enrollment_steps", -1))
    allow_unfreeze_enr = bool(getattr(args, "unfreeze_enrollment", False)) and (freeze_enr_steps >= 0)
    enr_lr_scale = max(1e-4, float(getattr(args, "unfreeze_enrollment_lr_scale", 0.1)))
    ref_render_mode = str(getattr(args, "ref_render_mode", "r0"))
    max_ref_patches = int(getattr(args, "max_ref_patches", 16))
    enr_kl_weight = float(getattr(args, "enrollment_kl_weight", 1e-3))
    style_loss_weight = float(getattr(args, "style_loss_weight", 0.20))

    if enrollment_pipe is not None:
        init_frozen = (not allow_unfreeze_enr) or (freeze_enr_steps > 0)
        _set_enrollment_frozen(enrollment_pipe, frozen=init_frozen)
        if allow_unfreeze_enr:
            optimizer = _build_adamw(
                [model],
                lr=args.lr,
                weight_decay=args.weight_decay,
                extra_module_lrs=[(enrollment_pipe.reference_encoder, args.lr * enr_lr_scale)],
            )
        else:
            # Phase 3 default: keep EnrollmentPipeline strictly out of optimizer (zero weight-decay/E02 drift!)
            optimizer = _build_adamw([model], lr=args.lr, weight_decay=args.weight_decay)
            print(
                "[MotorField] EnrollmentPipeline strictly FROZEN (0 optimizer params; protects sharp E02 logvar)",
                flush=True,
            )
    else:
        optimizer = _build_adamw([model, writer_encoder], lr=args.lr, weight_decay=args.weight_decay)
    scheduler = _build_cosine_lr(optimizer, warmup_steps=args.warmup_steps, max_steps=args.max_steps)

    step = 0
    epoch = 0
    best_val_loss = float("inf")
    resume_path = Path(args.resume) if args.resume else (output_dir / "latest.pt")
    if args.resume and resume_path.exists():
        step, epoch, best_val_loss = _load_colab_checkpoint(
            resume_path,
            model=model,
            writer_encoder=writer_encoder,
            enrollment_pipe=enrollment_pipe,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

    def _encode_writer(
        rec: TrainingRecord,
        sample_rng: random.Random,
        *,
        drop_ev: bool,
        enr_frozen: bool,
    ) -> Tuple[WriterPosterior, torch.Tensor]:
        if enrollment_pipe is not None:
            ref_lines = _pick_heldout_writer_lines(rec, writer_ref_pool, sample_rng, max_lines=2)
            if drop_ev or not ref_lines:
                return (
                    enrollment_pipe.motor_dictionary.prior_posterior(batch_size=1, device=device),
                    torch.zeros((), device=device),
                )
            ref_batch = build_reference_batch_from_motor_irs(
                ref_lines,
                cache=ref_cache,
                mode=ref_render_mode,
                max_patches=max_ref_patches,
                device=device,
                rng=sample_rng,
            )
            if ref_batch is None:
                return (
                    enrollment_pipe.motor_dictionary.prior_posterior(batch_size=1, device=device),
                    torch.zeros((), device=device),
                )
            if enr_frozen:
                with torch.no_grad():
                    wp_enr, _ = enrollment_pipe.encode(ref_batch, seed=None)
                return wp_enr.to(device), torch.zeros((), device=device)
            wp_enr, _ = enrollment_pipe.encode(ref_batch, seed=None)
            with torch.amp.autocast(device_type=device.type, enabled=False):
                kl_enr = enrollment_pipe.motor_dictionary.kl_to_prior(wp_enr).float().mean()
            return wp_enr, kl_enr
        ref_ir = _pick_heldout_writer_ref(rec, writer_ref_pool, sample_rng)
        return writer_encoder(ref_ir, drop_evidence=drop_ev)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    last_ckpt_time = t_start
    rng = random.Random(args.seed + step)
    grad_accum = max(1, int(args.grad_accum))
    history: List[Dict[str, float]] = []
    announced_unfreeze = False

    target_steps = int(args.max_steps)
    while step < target_steps:
        model.train()
        writer_encoder.train()
        enr_frozen = (not allow_unfreeze_enr) or (step < freeze_enr_steps)
        if enrollment_pipe is not None:
            _set_enrollment_frozen(enrollment_pipe, frozen=enr_frozen)
            if not enr_frozen and not announced_unfreeze:
                print(
                    f"[MotorField] Unfreezing EnrollmentPipeline.reference_encoder at step={step} "
                    f"(lr_scale={enr_lr_scale}, mode={ref_render_mode})",
                    flush=True,
                )
                announced_unfreeze = True
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        accum_chamfer = 0.0
        accum_variant = 0.0
        accum_time = 0.0
        accum_bound = 0.0
        accum_style = 0.0
        accum_cycle = 0.0
        accum_cycle_cos = 0.0
        n_cycle_evals = 0
        accum_casual = 0.0
        accum_human = 0.0
        accum_p_human = 0.0
        n_human_evals = 0

        critic_ramp = (
            min(1.0, float(step + 1) / float(human_critic_warmup))
            if human_critic_warmup > 0
            else 1.0
        )
        eff_human_w = human_loss_weight * critic_ramp if human_critic is not None else 0.0
        cycle_ramp = (
            min(1.0, float(step + 1) / float(cycle_style_warmup))
            if cycle_style_warmup > 0
            else 1.0
        )
        eff_cycle_w = cycle_style_weight * cycle_ramp if enrollment_pipe is not None else 0.0

        for micro in range(grad_accum):
            rec_idx = (step * grad_accum + micro) % len(train_recs)
            epoch = (step * grad_accum + micro) // len(train_recs)
            rec = train_recs[rec_idx]
            drop_ev = rng.random() < 0.10
            kl_scale = enr_kl_weight if enrollment_pipe is not None else 1e-3
            want_cycle = (
                enrollment_pipe is not None
                and eff_cycle_w > 0.0
                and not drop_ev
                and rec.writer_id is not None
            )
            need_pred_geom = (human_critic is not None and eff_human_w > 0.0) or want_cycle

            if use_bf16:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    wp, kl_w = _encode_writer(rec, rng, drop_ev=drop_ev, enr_frozen=enr_frozen)
                    loss_dict = model.compute_variant_loss(
                        rec.graph,
                        wp,
                        rec.motor_ir,
                        seed=args.seed + step * grad_accum + micro,
                        ablation_canonical_only=args.ablation_canonical_only,
                        lambda_style=style_loss_weight,
                        lambda_casualness=casualness_loss_weight,
                        return_pred_geometry=need_pred_geom,
                    )
                    base_micro = loss_dict["loss"] + kl_scale * kl_w
            else:
                wp, kl_w = _encode_writer(rec, rng, drop_ev=drop_ev, enr_frozen=enr_frozen)
                loss_dict = model.compute_variant_loss(
                    rec.graph,
                    wp,
                    rec.motor_ir,
                    seed=args.seed + step * grad_accum + micro,
                    ablation_canonical_only=args.ablation_canonical_only,
                    lambda_style=style_loss_weight,
                    lambda_casualness=casualness_loss_weight,
                    return_pred_geometry=need_pred_geom,
                )
                base_micro = loss_dict["loss"] + kl_scale * kl_w

            # Phase 3: Leak-free differentiable cycle-style loss through strictly frozen EnrollmentPipeline
            l_cycle_val = 0.0
            if (
                want_cycle
                and loss_dict.get("_pred_geometry") is not None
                and float(wp.quality.detach().mean().item()) > 0.05
            ):
                pg = loss_dict["_pred_geometry"]
                pred_rb = build_differentiable_pred_reference_batch(
                    pg["bezier_mm"],
                    pg["pressure"],
                    pg["operation"],
                    pg["node_id"],
                    graph=rec.graph,
                    max_patches=max_cycle_patches,
                )
                if pred_rb is not None:
                    l_cycle, cyc_cos = compute_cycle_style_loss(enrollment_pipe, pred_rb, wp)
                    base_micro = base_micro + eff_cycle_w * l_cycle
                    l_cycle_val = float(l_cycle.detach().item())
                    accum_cycle_cos += float(cyc_cos)
                    n_cycle_evals += 1

            # High-weight differentiable Human-vs-AI authenticity guidance through GPU Tier-R0 strips
            l_human_val = 0.0
            if human_critic is not None and eff_human_w > 0.0 and loss_dict.get("_pred_geometry") is not None:
                pg = loss_dict["_pred_geometry"]
                pred_strip = render_pred_line_strip_r0(
                    pg["bezier_mm"], pg["pressure"], pg["operation"], node_id=pg["node_id"], graph=rec.graph
                )
                if pred_strip is not None:
                    real_feats = None
                    with torch.no_grad():
                        tgt_t = rec.motor_ir.to_torch(device=device)
                        real_strip = render_pred_line_strip_r0(
                            tgt_t["bezier_mm"],
                            tgt_t["pressure"],
                            tgt_t["operation"],
                            node_id=tgt_t["node_id"],
                            graph=rec.graph,
                        )
                        if real_strip is not None:
                            real_out = human_critic(real_strip)
                            real_feats = [f.detach() for f in real_out["features"]]
                    with torch.amp.autocast(device_type=device.type, enabled=False):
                        l_human, h_metrics = human_critic.authenticity_loss(
                            pred_strip, target_real_features=real_feats
                        )
                    base_micro = base_micro + eff_human_w * l_human
                    l_human_val = float(l_human.detach().item())
                    accum_p_human += float(h_metrics.get("p_human", h_metrics.get("prob_human", 0.0)))
                    n_human_evals += 1

            micro_loss = base_micro / float(grad_accum)
            micro_loss.backward()
            accum_loss += float(micro_loss.detach().item())
            accum_chamfer += float(loss_dict["l_chamfer"].item()) / float(grad_accum)
            accum_variant += float(loss_dict["l_variant"].item()) / float(grad_accum)
            accum_time += float(loss_dict["l_time"].item()) / float(grad_accum)
            accum_bound += float(loss_dict.get("l_boundary", torch.tensor(0.0)).item()) / float(grad_accum)
            accum_style += float(loss_dict.get("l_style", torch.tensor(0.0)).item()) / float(grad_accum)
            accum_cycle += l_cycle_val / float(grad_accum)
            accum_casual += float(loss_dict.get("l_casualness", torch.tensor(0.0)).item()) / float(grad_accum)
            accum_human += l_human_val / float(grad_accum)

        clip_params: List[nn.Parameter] = [p for p in model.parameters() if p.requires_grad]
        if enrollment_pipe is not None and not enr_frozen:
            clip_params.extend(p for p in enrollment_pipe.reference_encoder.parameters() if p.requires_grad)
        elif enrollment_pipe is None:
            clip_params.extend(p for p in writer_encoder.parameters() if p.requires_grad)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(clip_params, args.grad_clip_norm))
        optimizer.step()
        scheduler.step()
        step += 1

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        elapsed = max(time.monotonic() - t_start, 1e-6)
        enr_lr = float(optimizer.param_groups[-1]["lr"]) if (enrollment_pipe is not None and not enr_frozen) else 0.0
        mean_p_human = accum_p_human / float(n_human_evals) if n_human_evals > 0 else 0.0
        mean_cycle_cos = accum_cycle_cos / float(n_cycle_evals) if n_cycle_evals > 0 else 0.0
        row = {
            "step": float(step),
            "loss": accum_loss,
            "l_chamfer": accum_chamfer,
            "l_variant": accum_variant,
            "l_time": accum_time,
            "l_boundary": accum_bound,
            "l_style": accum_style,
            "l_cycle_style": accum_cycle,
            "cycle_cos": mean_cycle_cos,
            "l_casualness": accum_casual,
            "l_human": accum_human,
            "p_human": mean_p_human,
            "grad_norm": grad_norm,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "enrollment_lr": enr_lr,
            "enrollment_unfrozen": float(0.0 if enr_frozen or enrollment_pipe is None else 1.0),
            "peak_vram_mb": peak_vram_mb,
            "steps_per_sec": float(len(history) + 1) / elapsed,
        }
        history.append(row)

        if step % max(1, args.log_every) == 0 or step == target_steps:
            enr_tag = ""
            if enrollment_pipe is not None:
                if not allow_unfreeze_enr:
                    enr_tag = " enr=frozen(strict)"
                else:
                    enr_tag = f" enr={'frozen' if enr_frozen else f'unfrozen({enr_lr:.1e})'}"
            cyc_tag = (
                f" cyc={accum_cycle:.4f}(cos={mean_cycle_cos:.3f})"
                if (enrollment_pipe is not None and cycle_style_weight > 0.0)
                else ""
            )
            hum_tag = f" hum={accum_human:.4f}(P={mean_p_human:.3f})" if human_critic is not None else ""
            print(
                f"[MotorField:{args.preset}{':E04-canon' if args.ablation_canonical_only else ''}] "
                f"step={step}/{target_steps} loss={accum_loss:.4f} chamfer={accum_chamfer:.4f} "
                f"style={accum_style:.4f}{cyc_tag} cas={accum_casual:.4f}{hum_tag} var={accum_variant:.4f} "
                f"bound={accum_bound:.4f} time={accum_time:.4f} lr={row['lr']:.2e}{enr_tag} vram={peak_vram_mb:.1f}MB",
                flush=True,
            )

        now = time.monotonic()
        need_eval = (args.eval_every > 0 and step % args.eval_every == 0) or step == target_steps
        need_ckpt = (
            (now - last_ckpt_time) >= float(args.checkpoint_interval_sec)
            or (args.checkpoint_every > 0 and step % args.checkpoint_every == 0)
            or step == target_steps
        )
        if need_eval:
            eval_res = evaluate_motorfield(
                model,
                writer_encoder,
                val_recs,
                writer_ref_pool,
                enrollment_pipe=enrollment_pipe,
                human_critic=human_critic,
                ref_cache=ref_cache,
                ref_render_mode=ref_render_mode,
                max_ref_patches=max_ref_patches,
                max_cycle_patches=max_cycle_patches,
                casualness_loss_weight=casualness_loss_weight,
                ablation_canonical_only=args.ablation_canonical_only,
                max_eval_samples=args.max_eval_samples,
                seed=args.seed,
            )
            print(
                f"[MotorField:EVAL] step={step} val_loss={eval_res['val_loss']:.4f} "
                f"val_chamfer={eval_res['val_l_chamfer']:.4f} val_style={eval_res['val_l_style']:.4f} "
                f"val_cyc={eval_res['val_l_cycle_style']:.4f}(cos={eval_res['val_cycle_cos']:.3f}) "
                f"val_cas={eval_res['val_l_casualness']:.4f} val_p_human={eval_res['val_p_human']:.3f} "
                f"h_cv={eval_res['val_height_cv']:.3f} s_cv={eval_res['val_spacing_cv']:.3f} "
                f"val_bound={eval_res['val_l_boundary']:.4f} var_acc={eval_res['val_variant_acc']:.3f} "
                f"d_repeat={eval_res['val_d_repeat']:.4f} report_pass={eval_res['full_report_passed']} "
                f"ligs={eval_res['full_report_visible_ligatures']}/{eval_res['full_report_eligible_boundaries']}",
                flush=True,
            )
            if eval_res["val_loss"] < best_val_loss:
                best_val_loss = eval_res["val_loss"]
                _save_colab_checkpoint(
                    output_dir / "best.pt",
                    model=model,
                    writer_encoder=writer_encoder,
                    enrollment_pipe=enrollment_pipe if allow_unfreeze_enr else None,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    args_dict=vars(args),
                )
                if enrollment_pipe is not None and allow_unfreeze_enr:
                    _save_standalone_enrollment_checkpoint(
                        output_dir / "enrollment_best.pt",
                        enrollment_pipe,
                        step=step,
                        best_val_loss=best_val_loss,
                    )
        if need_ckpt:
            _save_colab_checkpoint(
                output_dir / "latest.pt",
                model=model,
                writer_encoder=writer_encoder,
                enrollment_pipe=enrollment_pipe if allow_unfreeze_enr else None,
                optimizer=optimizer,
                scheduler=scheduler,
                step=step,
                epoch=epoch,
                best_val_loss=best_val_loss,
                args_dict=vars(args),
            )
            last_ckpt_time = now

    final_eval = evaluate_motorfield(
        model,
        writer_encoder,
        val_recs,
        writer_ref_pool,
        enrollment_pipe=enrollment_pipe,
        human_critic=human_critic,
        ref_cache=ref_cache,
        ref_render_mode=ref_render_mode,
        max_ref_patches=max_ref_patches,
        max_cycle_patches=max_cycle_patches,
        casualness_loss_weight=casualness_loss_weight,
        ablation_canonical_only=args.ablation_canonical_only,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
    )
    total_sec = time.monotonic() - t_start
    summary = {
        "preset": args.preset,
        "parameter_breakdown": model.parameter_breakdown(),
        "stroke_bank_stats": stroke_bank.stats(),
        "ablation_canonical_only": bool(args.ablation_canonical_only),
        "enrollment_joint_training": bool(enrollment_pipe is not None),
        "enrollment_strictly_frozen": bool(enrollment_pipe is not None and not allow_unfreeze_enr),
        "cycle_style_weight": cycle_style_weight if enrollment_pipe is not None else 0.0,
        "human_critic_enabled": bool(human_critic is not None),
        "human_loss_weight": human_loss_weight if human_critic is not None else 0.0,
        "casualness_loss_weight": casualness_loss_weight,
        "enrollment_preset": getattr(enrollment_pipe, "preset", None) if enrollment_pipe is not None else None,
        "freeze_enrollment_steps": freeze_enr_steps if enrollment_pipe is not None else None,
        "unfreeze_enrollment_lr_scale": enr_lr_scale if (enrollment_pipe is not None and allow_unfreeze_enr) else None,
        "ref_render_mode": ref_render_mode if enrollment_pipe is not None else None,
        "train_records": len(train_recs),
        "val_records": len(val_recs),
        "train_writers": len(train_writers),
        "steps_completed": step,
        "elapsed_sec": round(total_sec, 3),
        "gpu_hours": round(total_sec / 3600.0, 6),
        "peak_vram_mb": history[-1]["peak_vram_mb"] if history else 0.0,
        "final_train_loss": history[-1]["loss"] if history else 0.0,
        "best_val_loss": best_val_loss,
        "eval": final_eval,
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def run_smoke_test(args: argparse.Namespace) -> Dict[str, Any]:
    """Fast (<10s) local end-to-end verification covering real loaders, BF16, resume, and E04."""
    t0 = time.monotonic()
    tmp_dir = Path(tempfile.mkdtemp(prefix="motorfield_smoke_"))
    try:
        raw_dir = tmp_dir / "raw"
        _create_smoke_dataset_tree(raw_dir)
        run_full_dir = tmp_dir / "run_full"
        run_canon_dir = tmp_dir / "run_canon"

        # 1. Full multi-variant MotorField: train 2 steps -> save -> resume to step 4
        a1 = argparse.Namespace(**vars(args))
        a1.preset = "tiny"
        a1.data_root = str(raw_dir)
        a1.output_dir = str(run_full_dir)
        a1.max_steps = 2
        a1.warmup_steps = 1
        a1.eval_every = 2
        a1.checkpoint_every = 2
        a1.log_every = 1
        a1.ablation_canonical_only = False
        a1.resume = None
        a1.num_workers = 1
        a1.corpus_cache = None
        sum_part = run_training(a1)
        assert (run_full_dir / "latest.pt").exists()
        assert (run_full_dir / "best.pt").exists()
        assert (run_full_dir / "stroke_bank_cache.npz").exists()

        # Resume from latest.pt for 2 more steps (to step 4)
        a2 = argparse.Namespace(**vars(a1))
        a2.max_steps = 4
        a2.resume = str(run_full_dir / "latest.pt")
        sum_full = run_training(a2)
        assert sum_full["steps_completed"] == 4
        assert sum_full["eval"]["vertical_slice_passed"], f"Full smoke failed 9/9 invariants: {sum_full['eval']}"
        assert sum_full["eval"]["full_report_passed"], f"Full report failed 9/9 invariants: {sum_full['eval']}"

        # 2. E04 Canonical-only ablation run (2 steps)
        a_canon = argparse.Namespace(**vars(a1))
        a_canon.output_dir = str(run_canon_dir)
        a_canon.max_steps = 2
        a_canon.ablation_canonical_only = True
        a_canon.stroke_bank_cache = str(run_full_dir / "stroke_bank_cache.npz")
        sum_canon = run_training(a_canon)
        assert sum_canon["eval"]["vertical_slice_passed"], f"E04 canonical smoke failed 9/9 invariants: {sum_canon['eval']}"

        # 3. Phase 3 Strictly Frozen Enrollment + Leak-Free Cycle-Style Loss + Human-vs-AI Critic + Warm-Start
        from openwriting.enrollment.pipeline import EnrollmentPipeline
        from openwriting.verification.human_critic import HumanVsAICritic

        enr_init_path = tmp_dir / "enrollment_init.pt"
        enr_init = EnrollmentPipeline(preset="tiny", device="cpu")
        enr_logvar_before = enr_init.motor_dictionary.prior_global_logvar.detach().clone()
        torch.save(
            {"preset": "tiny", "model_state_dict": enr_init.state_dict()},
            enr_init_path,
        )
        hc_init_path = tmp_dir / "human_critic_smoke.pt"
        HumanVsAICritic(preset="smoke").save_checkpoint(hc_init_path)

        run_joint_dir = tmp_dir / "run_joint"
        a_joint = argparse.Namespace(**vars(a1))
        a_joint.output_dir = str(run_joint_dir)
        a_joint.stroke_bank_cache = str(run_full_dir / "stroke_bank_cache.npz")
        a_joint.init_from = str(run_full_dir / "best.pt")
        a_joint.enrollment_ckpt = str(enr_init_path)
        a_joint.enrollment_preset = "auto"
        a_joint.freeze_enrollment_steps = -1
        a_joint.unfreeze_enrollment = False
        a_joint.cycle_style_weight = 0.40
        a_joint.cycle_style_warmup_steps = 1
        a_joint.max_cycle_patches = 4
        a_joint.human_critic_ckpt = str(hc_init_path)
        a_joint.human_loss_weight = 0.80
        a_joint.human_critic_warmup_steps = 1
        a_joint.casualness_loss_weight = 0.35
        a_joint.ref_render_mode = "fast_r0_r1"
        a_joint.max_ref_patches = 8
        a_joint.grad_accum = 2
        a_joint.max_steps = 2
        a_joint.eval_every = 2
        a_joint.checkpoint_every = 2
        sum_joint = run_training(a_joint)
        assert sum_joint["enrollment_joint_training"] is True
        assert sum_joint["enrollment_strictly_frozen"] is True
        assert sum_joint["human_critic_enabled"] is True
        assert sum_joint["eval"]["val_p_human"] > 0.0
        assert sum_joint["eval"]["val_l_cycle_style"] >= 0.0
        assert -1.0 <= sum_joint["eval"]["val_cycle_cos"] <= 1.0
        assert sum_joint["eval"]["vertical_slice_passed"], f"Phase 3 smoke failed 9/9 invariants: {sum_joint['eval']}"
        assert sum_joint["eval"]["full_report_passed"], f"Phase 3 full report failed 9/9 invariants: {sum_joint['eval']}"
        # Strictly frozen enrollment MUST NOT overwrite/emit a mutated enrollment_best.pt!
        assert not (run_joint_dir / "enrollment_best.pt").exists(), (
            "Strictly frozen enrollment must not emit mutated enrollment_best.pt!"
        )
        enr_disk = torch.load(enr_init_path, map_location="cpu", weights_only=False)
        assert torch.equal(enr_logvar_before, enr_disk["model_state_dict"]["motor_dictionary.prior_global_logvar"])

        elapsed = time.monotonic() - t0
        result = {
            "smoke_passed": True,
            "elapsed_sec": round(elapsed, 2),
            "stroke_bank_stats": sum_full["stroke_bank_stats"],
            "full_multivariant": {
                "steps": sum_full["steps_completed"],
                "final_loss": round(sum_full["final_train_loss"], 4),
                "val_loss": round(sum_full["eval"]["val_loss"], 4),
                "val_l_style": round(sum_full["eval"]["val_l_style"], 4),
                "val_l_casualness": round(sum_full["eval"]["val_l_casualness"], 4),
                "val_height_cv": round(sum_full["eval"]["val_height_cv"], 4),
                "val_spacing_cv": round(sum_full["eval"]["val_spacing_cv"], 4),
                "d_repeat_mean": round(sum_full["eval"]["d_repeat_mean"], 5),
                "val_l_boundary": round(sum_full["eval"]["val_l_boundary"], 4),
                "vertical_slice_passed": sum_full["eval"]["vertical_slice_passed"],
                "full_report_passed": sum_full["eval"]["full_report_passed"],
                "full_report_eligible_boundaries": sum_full["eval"]["full_report_eligible_boundaries"],
                "full_report_visible_ligatures": sum_full["eval"]["full_report_visible_ligatures"],
                "peak_vram_mb": round(sum_full["peak_vram_mb"], 1),
            },
            "e04_canonical_only": {
                "steps": sum_canon["steps_completed"],
                "final_loss": round(sum_canon["final_train_loss"], 4),
                "val_loss": round(sum_canon["eval"]["val_loss"], 4),
                "d_repeat_mean": round(sum_canon["eval"]["d_repeat_mean"], 5),
                "vertical_slice_passed": sum_canon["eval"]["vertical_slice_passed"],
            },
            "phase3_frozen_enrollment_cycle_style": {
                "steps": sum_joint["steps_completed"],
                "final_loss": round(sum_joint["final_train_loss"], 4),
                "val_loss": round(sum_joint["eval"]["val_loss"], 4),
                "val_l_style": round(sum_joint["eval"]["val_l_style"], 4),
                "val_l_cycle_style": round(sum_joint["eval"]["val_l_cycle_style"], 4),
                "val_cycle_cos": round(sum_joint["eval"]["val_cycle_cos"], 4),
                "val_l_casualness": round(sum_joint["eval"]["val_l_casualness"], 4),
                "val_p_human": round(sum_joint["eval"]["val_p_human"], 4),
                "val_height_cv": round(sum_joint["eval"]["val_height_cv"], 4),
                "val_spacing_cv": round(sum_joint["eval"]["val_spacing_cv"], 4),
                "val_d_repeat": round(sum_joint["eval"]["val_d_repeat"], 5),
                "enrollment_strictly_frozen": sum_joint["enrollment_strictly_frozen"],
                "vertical_slice_passed": sum_joint["eval"]["vertical_slice_passed"],
                "full_report_passed": sum_joint["eval"]["full_report_passed"],
            },
        }
        print("SMOKE TEST PASS:", json.dumps(result, ensure_ascii=False))
        return result
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Route C MotorField on Colab A100 BF16.")
    p.add_argument("--preset", choices=["tiny", "medium", "full"], default="full")
    p.add_argument("--data-root", type=str, default="/content/openwriting/raw")
    p.add_argument("--manifest-dir", type=str, default="/content/openwriting/processed/manifests")
    p.add_argument("--enrollment-ckpt", type=str, default=None, help="Optional trained EnrollmentPipeline checkpoint for conditioned training")
    p.add_argument("--enrollment-preset", choices=["auto", "tiny", "small", "full"], default="auto")
    p.add_argument("--use-enrollment-pipeline", action="store_true", help="Instantiate fresh EnrollmentPipeline if --enrollment-ckpt omitted")
    p.add_argument("--freeze-enrollment-steps", type=int, default=-1, help="Steps to keep EnrollmentPipeline frozen (-1 = strictly frozen for ALL steps to protect E02 logvar)")
    p.add_argument("--unfreeze-enrollment", action="store_true", help="Opt-in flag required to ever unfreeze EnrollmentPipeline.reference_encoder (disabled by default)")
    p.add_argument("--unfreeze-enrollment-lr-scale", type=float, default=0.1, help="Differential LR multiplier for opt-in unfrozen EnrollmentPipeline")
    p.add_argument("--enrollment-kl-weight", type=float, default=1e-3, help="Prior KL weight on opt-in unfrozen EnrollmentPipeline")
    p.add_argument("--cycle-style-weight", type=float, default=0.40, help="Leak-free differentiable cycle-style loss weight through frozen EnrollmentPipeline")
    p.add_argument("--cycle-style-warmup-steps", type=int, default=100, help="Linear warmup steps ramping cycle-style loss weight 0 -> cycle_style_weight")
    p.add_argument("--max-cycle-patches", type=int, default=6, help="Max predicted glyph crops rendered per step for cycle-style loss")
    p.add_argument("--ref-render-mode", choices=["r0", "r1", "fast_r0_r1"], default="r0", help="Tile renderer for reference lines -> ReferenceBatch")
    p.add_argument("--max-ref-patches", type=int, default=16, help="Max 96x96 character patches per writer ReferenceBatch")
    p.add_argument("--style-loss-weight", type=float, default=0.20, help="Weight of biometric style consistency loss")
    p.add_argument("--casualness-loss-weight", type=float, default=0.35, help="Weight of anti-repetition D_repeat & line rhythm casualness loss")
    p.add_argument("--human-critic-ckpt", type=str, default=None, help="Optional frozen HumanVsAICritic checkpoint for differentiable authenticity guidance")
    p.add_argument("--human-loss-weight", type=float, default=0.80, help="Amplified Human-vs-AI critic authenticity loss weight")
    p.add_argument("--human-critic-warmup-steps", type=int, default=200, help="Linear warmup steps ramping human critic weight 0 -> human_loss_weight")
    p.add_argument("--init-from", type=str, default=None, help="Optional Phase-1 MotorField checkpoint for strict=False warm-start")
    p.add_argument("--output-dir", type=str, default="/content/openwriting/runs/motorfield")
    p.add_argument("--stroke-bank-cache", "--stroke-bank", dest="stroke_bank_cache", type=str, default=None)
    p.add_argument("--corpus-cache", type=str, default=None, help="Optional .pkl path caching fitted real TrainingRecords")
    p.add_argument("--num-workers", type=int, default=1, help="Parallel CPU workers for real Bezier corpus loading")
    p.add_argument("--rebuild-bank-cache", action="store_true")
    p.add_argument("--num-variants", type=int, default=4)
    p.add_argument("--max-casia-lines", type=int, default=8000)
    p.add_argument("--max-mathwriting", type=int, default=4000)
    p.add_argument("--num-mixed-docs", type=int, default=4)
    p.add_argument("--max-bank-casia-samples", type=int, default=60000)
    p.add_argument("--max-bank-mw-samples", type=int, default=20000)
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--max-steps", "--total-steps", dest="max_steps", type=int, default=10000)
    p.add_argument("--warmup-steps", type=int, default=400)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--checkpoint-interval-sec", type=float, default=900.0)
    p.add_argument("--checkpoint-every", type=int, default=250)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--max-eval-samples", type=int, default=32)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--ablation-canonical-only", action="store_true", help="E04 ablation: force canonical variant k=0 only")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Run fast (<10s) local end-to-end smoke verification")
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.smoke:
        run_smoke_test(args)
    else:
        summary = run_training(args)
        print("TRAINING COMPLETE:", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
