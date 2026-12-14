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
    WriterPosterior,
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

        prec_sum.index_add_(0, gfs, seg_prec)
        num_sum.index_add_(0, gfs, seg_prec * seg_g_mean)
        ev_cnt.index_add_(0, gfs, torch.ones_like(gfs, dtype=h.dtype))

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


def _load_optional_enrollment_pipeline(
    ckpt_path: Optional[str],
    device: torch.device,
) -> Optional[nn.Module]:
    """Load a trained EnrollmentPipeline checkpoint when supplied via --enrollment-ckpt."""
    if not ckpt_path or not Path(ckpt_path).exists():
        return None
    from openwriting.enrollment.pipeline import EnrollmentPipeline

    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    preset = str(ckpt.get("preset", ckpt.get("model_preset", "tiny")))
    pipe = EnrollmentPipeline(preset=preset, device=device)
    state = ckpt.get("model_state_dict", ckpt.get("pipeline_state_dict", ckpt))
    if isinstance(state, dict):
        pipe.load_state_dict(state, strict=False)
    pipe.eval()
    for p in pipe.parameters():
        p.requires_grad = False
    return pipe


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


def _pick_heldout_writer_ref(
    rec: TrainingRecord,
    writer_ref_pool: Dict[str, List[MotorIR]],
    rng: random.Random,
) -> Optional[MotorIR]:
    """Select a reference MotorIR from OTHER samples of the same writer (never target leakage!)."""
    if rec.writer_id is None:
        return None
    pool = writer_ref_pool.get(rec.writer_id, [])
    others = [m for m in pool if m is not rec.motor_ir]
    if not others:
        return None
    chosen = rng.sample(others, k=min(3, len(others)))
    return MotorIR.concat(chosen, reindex_strokes=True) if len(chosen) > 1 else chosen[0]


# ---------------------------------------------------------------------------
# Optimization, evaluation, and E04 ablation metrics
# ---------------------------------------------------------------------------


def _build_adamw(modules: Sequence[nn.Module], lr: float, weight_decay: float) -> AdamW:
    decay, no_decay = [], []
    for mod in modules:
        for name, param in mod.named_parameters():
            if not param.requires_grad:
                continue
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
    return AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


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


def _load_colab_checkpoint(
    path: Path,
    *,
    model: MotorFieldModel,
    writer_encoder: Optional[OnlineWriterEncoder],
    optimizer: AdamW,
    scheduler: LambdaLR,
    device: torch.device,
) -> Tuple[int, int, float]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if writer_encoder is not None and ckpt.get("writer_encoder_state_dict") is not None:
        writer_encoder.load_state_dict(ckpt["writer_encoder_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return int(ckpt["step"]), int(ckpt["epoch"]), float(ckpt.get("best_val_loss", float("inf")))


@torch.no_grad()
def evaluate_motorfield(
    model: MotorFieldModel,
    writer_encoder: OnlineWriterEncoder,
    val_records: Sequence[TrainingRecord],
    writer_ref_pool: Dict[str, List[MotorIR]],
    *,
    ablation_canonical_only: bool = False,
    max_eval_samples: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate validation loss, Chamfer error, E04 variant accuracy, D_repeat, and 9/9 report gate."""
    model.eval()
    writer_encoder.eval()
    rng = random.Random(seed)
    device = next(model.parameters()).device

    losses, chamfers, geoms, times, var_accs, bounds = [], [], [], [], [], []
    for idx, rec in enumerate(val_records[:max_eval_samples]):
        ref_ir = _pick_heldout_writer_ref(rec, writer_ref_pool, rng)
        wp, _ = writer_encoder(ref_ir, drop_evidence=False)
        out = model.compute_variant_loss(
            rec.graph,
            wp,
            rec.motor_ir,
            seed=seed + idx,
            ablation_canonical_only=ablation_canonical_only,
        )
        losses.append(float(out["loss"].item()))
        chamfers.append(float(out["l_chamfer"].item()))
        geoms.append(float(out["l_geom"].item()))
        times.append(float(out["l_time"].item()))
        var_accs.append(float(out["variant_acc"].item()))
        bounds.append(float(out.get("l_boundary", torch.tensor(0.0)).item()))

    # Vertical-slice & full-page physics lab report Contract v1.0 9/9 validation + U2 boundary stats
    report_graph = compile_physics_lab_report()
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

    return {
        "ablation_canonical_only": bool(ablation_canonical_only),
        "val_samples": len(losses),
        "val_loss": float(np.mean(losses)) if losses else 0.0,
        "val_l_chamfer": float(np.mean(chamfers)) if chamfers else 0.0,
        "val_l_geom": float(np.mean(geoms)) if geoms else 0.0,
        "val_l_time": float(np.mean(times)) if times else 0.0,
        "val_l_boundary": float(np.mean(bounds)) if bounds else 0.0,
        "val_variant_acc": float(np.mean(var_accs)) if var_accs else 0.0,
        "d_repeat_mean": float(np.mean(rep_diffs)) if rep_diffs else 0.0,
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
    writer_encoder = OnlineWriterEncoder(d_model=128 if args.preset == "tiny" else 256).to(device)
    enrollment_pipe = _load_optional_enrollment_pipeline(args.enrollment_ckpt, device)

    def _encode_writer(ref_ir: Optional[MotorIR], *, drop_ev: bool) -> Tuple[WriterPosterior, torch.Tensor]:
        if enrollment_pipe is not None and ref_ir is not None and not drop_ev:
            with torch.no_grad():
                img = _render_motor_ir_to_reference_image(ref_ir)
                wp_enr, _ = enrollment_pipe.encode(img, seed=args.seed)
                return wp_enr.to(device), torch.zeros((), device=device)
        return writer_encoder(ref_ir, drop_evidence=drop_ev)

    trainable_mods: List[nn.Module] = [model] if enrollment_pipe is not None else [model, writer_encoder]
    optimizer = _build_adamw(trainable_mods, lr=args.lr, weight_decay=args.weight_decay)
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
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.monotonic()
    last_ckpt_time = t_start
    rng = random.Random(args.seed + step)
    grad_accum = max(1, int(args.grad_accum))
    history: List[Dict[str, float]] = []

    target_steps = int(args.max_steps)
    while step < target_steps:
        model.train()
        writer_encoder.train()
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        accum_chamfer = 0.0
        accum_variant = 0.0
        accum_time = 0.0
        accum_bound = 0.0

        for micro in range(grad_accum):
            rec_idx = (step * grad_accum + micro) % len(train_recs)
            epoch = (step * grad_accum + micro) // len(train_recs)
            rec = train_recs[rec_idx]
            ref_ir = _pick_heldout_writer_ref(rec, writer_ref_pool, rng)
            drop_ev = rng.random() < 0.10

            if use_bf16:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
                    wp, kl_w = _encode_writer(ref_ir, drop_ev=drop_ev)
                    loss_dict = model.compute_variant_loss(
                        rec.graph,
                        wp,
                        rec.motor_ir,
                        seed=args.seed + step * grad_accum + micro,
                        ablation_canonical_only=args.ablation_canonical_only,
                    )
                    micro_loss = (loss_dict["loss"] + 1e-3 * kl_w) / float(grad_accum)
            else:
                wp, kl_w = _encode_writer(ref_ir, drop_ev=drop_ev)
                loss_dict = model.compute_variant_loss(
                    rec.graph,
                    wp,
                    rec.motor_ir,
                    seed=args.seed + step * grad_accum + micro,
                    ablation_canonical_only=args.ablation_canonical_only,
                )
                micro_loss = (loss_dict["loss"] + 1e-3 * kl_w) / float(grad_accum)

            micro_loss.backward()
            accum_loss += float(micro_loss.detach().item())
            accum_chamfer += float(loss_dict["l_chamfer"].item()) / float(grad_accum)
            accum_variant += float(loss_dict["l_variant"].item()) / float(grad_accum)
            accum_time += float(loss_dict["l_time"].item()) / float(grad_accum)
            accum_bound += float(loss_dict.get("l_boundary", torch.tensor(0.0)).item()) / float(grad_accum)

        all_params = list(model.parameters()) + list(writer_encoder.parameters())
        grad_norm = float(torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip_norm))
        optimizer.step()
        scheduler.step()
        step += 1

        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
            if device.type == "cuda"
            else 0.0
        )
        elapsed = max(time.monotonic() - t_start, 1e-6)
        row = {
            "step": float(step),
            "loss": accum_loss,
            "l_chamfer": accum_chamfer,
            "l_variant": accum_variant,
            "l_time": accum_time,
            "l_boundary": accum_bound,
            "grad_norm": grad_norm,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "peak_vram_mb": peak_vram_mb,
            "steps_per_sec": float(len(history) + 1) / elapsed,
        }
        history.append(row)

        if step % max(1, args.log_every) == 0 or step == target_steps:
            print(
                f"[MotorField:{args.preset}{':E04-canon' if args.ablation_canonical_only else ''}] "
                f"step={step}/{target_steps} loss={accum_loss:.4f} chamfer={accum_chamfer:.4f} "
                f"var={accum_variant:.4f} bound={accum_bound:.4f} time={accum_time:.4f} lr={row['lr']:.2e} "
                f"vram={peak_vram_mb:.1f}MB"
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
                ablation_canonical_only=args.ablation_canonical_only,
                max_eval_samples=args.max_eval_samples,
                seed=args.seed,
            )
            print(
                f"[MotorField:EVAL] step={step} val_loss={eval_res['val_loss']:.4f} "
                f"val_chamfer={eval_res['val_l_chamfer']:.4f} val_bound={eval_res['val_l_boundary']:.4f} "
                f"var_acc={eval_res['val_variant_acc']:.3f} d_repeat={eval_res['d_repeat_mean']:.4f} "
                f"report_pass={eval_res['full_report_passed']} ligs={eval_res['full_report_visible_ligatures']}/{eval_res['full_report_eligible_boundaries']}",
                flush=True,
            )
            if eval_res["val_loss"] < best_val_loss:
                best_val_loss = eval_res["val_loss"]
                _save_colab_checkpoint(
                    output_dir / "best.pt",
                    model=model,
                    writer_encoder=writer_encoder,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    step=step,
                    epoch=epoch,
                    best_val_loss=best_val_loss,
                    args_dict=vars(args),
                )
        if need_ckpt:
            _save_colab_checkpoint(
                output_dir / "latest.pt",
                model=model,
                writer_encoder=writer_encoder,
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

        elapsed = time.monotonic() - t0
        result = {
            "smoke_passed": True,
            "elapsed_sec": round(elapsed, 2),
            "stroke_bank_stats": sum_full["stroke_bank_stats"],
            "full_multivariant": {
                "steps": sum_full["steps_completed"],
                "final_loss": round(sum_full["final_train_loss"], 4),
                "val_loss": round(sum_full["eval"]["val_loss"], 4),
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
    p.add_argument("--enrollment-ckpt", type=str, default=None, help="Optional trained EnrollmentPipeline checkpoint")
    p.add_argument("--output-dir", type=str, default="/content/openwriting/runs/motorfield")
    p.add_argument("--stroke-bank-cache", type=str, default=None)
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
    p.add_argument("--max-steps", type=int, default=10000)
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
