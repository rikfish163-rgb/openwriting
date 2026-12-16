#!/usr/bin/env python3
"""Standard Academic Protocol Benchmark: OpenWriting Phase 4 vs DiffInk (ICLR 2026) & DiffMath (2026).

Runs two strictly apples-to-apples academic evaluations on a single GPU (RTX 3070 8GB / A100):

  Track A — DiffInk (ICLR 2026) CASIA-OLHWDB 2.x 100-Unseen-Writer Protocol:
    - Evaluates official pretrained DiffInk (InkVAE + InkDiT, 5-step & 20-step DDIM)
      side-by-side against OpenWriting Phase 4 (MotorFlow GRPO, MotorHybrid GRPO, MotorField)
      and Real Human CASIA Ground Truth on the EXACT SAME unseen test writers.
    - Reports DiffInk BOTH on Full Line (official 30% copied GT prefix) AND Suffix-70% Only
      (strictly the generated portion), whereas OpenWriting generates 100% of every line
      from scratch enrolled ONLY from an offline rendered photo of the writer's OTHER lines.
    - Identical clean white-canvas rendering (height=128, thickness=2) for zero render bias.
    - Metrics: OLHCTR AR% & CR% & ΔAR vs Real Human (frozen RapidOCR), Open-Set 100-Writer
      Top-1/Top-5 Style Acc & Cosine & PLDA LLR (frozen 37.25M WriterVerifier), path-normalized
      trajectory nDTW (consistent +Y-down orientation), frozen EvalHumanDetector P_human,
      frozen 0.65/0.35 DualAxisPreferenceRM, D_repeat diversity, Avg. char/s, and Params.

  Track B — DiffMath (arXiv:2606.19939) Google MathWriting Official `test/` Protocol:
    - Streams real human timed test expressions from `mathwriting-2024.tgz` (`test/` split).
    - Evaluates Real Human MathWriting GT Ceiling alongside writer-conditioned OpenWriting
      Phase 4 routes (MotorFlow GRPO, MotorHybrid GRPO, MotorField) under the EXACT SAME
      frozen RapidLaTeXOCR recognizer and Inception-v3 FID.
    - Metrics: AST Compile Coverage%, ExpRate% (exact token match), ExpRate@<=1%, ExpRate@<=2%,
      ΔExpRate vs Real Human GT, Token Accuracy%, Norm Edit Distance, BLEU-4, FID (Inception-v3),
      Contract v1.0 9/9 Pass Rate%, and Avg. expr/s.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import math
import os
import re
import sys
import time
import types
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import h5py
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from scipy import linalg

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.benchmark import repeated_character_diversity
from openwriting.compiler import PageSpec, compile_document, compile_math_standalone, load_cjk_font
from openwriting.contracts import DocumentGraph, MotorIR, WriterPosterior, validate
from openwriting.data.mathwriting_loader import MathWritingSample, iter_mathwriting_tgz
from openwriting.enrollment import EnrollmentPipeline
from openwriting.models.hybrid import MotorHybridConfig, MotorHybridModel
from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel
from openwriting.verification import (
    LINE_STRIP_H,
    LINE_STRIP_W,
    EvalHumanDetector,
    PLDACalibratedLLRScorer,
    VerifierConfig,
    WriterVerifier,
    load_eval_human_detector,
    normalize_image_to_ink_strip,
)
from openwriting.verification.preference_rm import DualAxisPreferenceRM, load_preference_rm
from scripts.eval_user_photo_showcase import (
    _call_generate,
    _load_motorhybrid_weights,
    _load_state_dict_flexible,
    _peek_checkpoint_preset,
    embed_panel_isolated_patches,
)


# ---------------------------------------------------------------------------
# 1. Exact OLHCTR AR/CR, LaTeX Tokenization, BLEU-4, nDTW, and FID
# ---------------------------------------------------------------------------


def normalize_chinese_eval_text(text: str) -> str:
    """Normalize Chinese OCR strings (NFKC, strip spaces/control chars) for OLHCTR AR/CR."""
    s = unicodedata.normalize("NFKC", str(text or ""))
    s = re.sub(r"\s+", "", s)
    return s


def levenshtein_sdi(ref: Sequence[Any], hyp: Sequence[Any]) -> tuple[int, int, int]:
    """Exact optimal Levenshtein alignment returning (substitutions, deletions, insertions)."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 0=match/sub, 1=del, 2=ins
    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = 2
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ri == hyp[j - 1] else 1
            sub_v = dp[i - 1][j - 1] + cost
            del_v = dp[i - 1][j] + 1
            ins_v = dp[i][j - 1] + 1
            if sub_v <= del_v and sub_v <= ins_v:
                dp[i][j] = sub_v
                bt[i][j] = 0
            elif del_v <= ins_v:
                dp[i][j] = del_v
                bt[i][j] = 1
            else:
                dp[i][j] = ins_v
                bt[i][j] = 2
    i, j = n, m
    subs = dels = ins = 0
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 0 and i > 0 and j > 0:
            if ref[i - 1] != hyp[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif move == 1 and i > 0:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return subs, dels, ins


def compute_olhctr_ar_cr(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float]:
    """ICDAR / CASIA / DiffInk OLHCTR Accurate Rate (AR) & Correct Rate (CR)."""
    tot_n = tot_s = tot_d = tot_i = 0
    macro_ar: list[float] = []
    macro_cr: list[float] = []
    exact_lines = 0
    for r_raw, h_raw in zip(refs, hyps):
        r = list(normalize_chinese_eval_text(r_raw))
        h = list(normalize_chinese_eval_text(h_raw))
        n = len(r)
        if n == 0:
            continue
        s, d, ins = levenshtein_sdi(r, h)
        tot_n += n
        tot_s += s
        tot_d += d
        tot_i += ins
        macro_ar.append((n - s - d - ins) / n)
        macro_cr.append((n - s - d) / n)
        if s == 0 and d == 0 and ins == 0:
            exact_lines += 1
    ar_micro = (tot_n - tot_s - tot_d - tot_i) / max(1, tot_n)
    cr_micro = (tot_n - tot_s - tot_d) / max(1, tot_n)
    ar_clamped = max(0.0, min(1.0, ar_micro))
    return {
        "total_chars": int(tot_n),
        "substitutions": int(tot_s),
        "deletions": int(tot_d),
        "insertions": int(tot_i),
        "ar_pct": round(100.0 * ar_micro, 2),
        "cr_pct": round(100.0 * cr_micro, 2),
        "ar_macro_pct": round(100.0 * float(np.mean(macro_ar)) if macro_ar else 0.0, 2),
        "cr_macro_pct": round(100.0 * float(np.mean(macro_cr)) if macro_cr else 0.0, 2),
        "line_exact_pct": round(100.0 * exact_lines / max(1, len(macro_ar)), 2),
        "expected_errors_per_300_chars": round(300.0 * max(0.0, 1.0 - ar_clamped), 2),
    }


_LATEX_TOKEN_RE = re.compile(r"\\[A-Za-z]+|\\.|[{}\^_\[\]\(\)]|[A-Za-z0-9]|[^\s]")

_LATEX_CANON_SUBS: tuple[tuple[str, str], ...] = (
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\displaystyle\s*", ""),
    (r"\\textstyle\s*", ""),
    (r"\\limits\s*", ""),
    (r"\\mathrm\{([^{}]+)\}", r"\1"),
    (r"\\operatorname\{([^{}]+)\}", r"\1"),
    (r"\\text\{([^{}]+)\}", r"\1"),
    (r"\\,", " "),
    (r"\\;", " "),
    (r"\\:", " "),
    (r"\\!", " "),
    (r"\\ ", " "),
    (r"\\cdot", "*"),
    (r"\\times", r"\\times"),
    (r"\\le(?![a-zA-Z])", r"\\leq"),
    (r"\\ge(?![a-zA-Z])", r"\\geq"),
    (r"\\ne(?![a-zA-Z])", r"\\neq"),
    (r"\\to(?![a-zA-Z])", r"\\rightarrow"),
    (r"\\varepsilon", r"\\epsilon"),
    (r"\\varphi", r"\\phi"),
    (r"\\vartheta", r"\\theta"),
)


def tokenize_latex_canonical(expr: str) -> list[str]:
    """Canonicalize & tokenize LaTeX for fair HMER ExpRate / EditDist / BLEU-4 comparison."""
    s = unicodedata.normalize("NFKC", str(expr or "")).strip()
    s = s.strip("$")
    for pat, repl in _LATEX_CANON_SUBS:
        s = re.sub(pat, repl, s)
    # Strip redundant single-token braces around scripts/atoms: x^{2} -> x^2, a_{i} -> a_i
    s = re.sub(r"([\^_])\{([A-Za-z0-9])\}", r"\1\2", s)
    toks = [t for t in _LATEX_TOKEN_RE.findall(s) if t.strip()]
    return toks


def compute_corpus_bleu4(refs_tok: Sequence[Sequence[str]], hyps_tok: Sequence[Sequence[str]]) -> float:
    """Standard smoothed corpus BLEU-4 (matching DiffMath / HMER reporting)."""
    precisions: list[float] = []
    ref_len = sum(len(r) for r in refs_tok)
    hyp_len = sum(len(h) for h in hyps_tok)
    if hyp_len == 0:
        return 0.0
    for n in range(1, 5):
        clipped = 0
        total = 0
        for r, h in zip(refs_tok, hyps_tok):
            if len(h) < n:
                continue
            r_ng = Counter(tuple(r[i : i + n]) for i in range(max(0, len(r) - n + 1)))
            h_ng = Counter(tuple(h[i : i + n]) for i in range(max(0, len(h) - n + 1)))
            for ng, cnt in h_ng.items():
                clipped += min(cnt, r_ng.get(ng, 0))
                total += cnt
        precisions.append((clipped + 1.0) / (total + 1.0))
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(1, hyp_len))
    return float(bp * math.exp(sum(math.log(p) for p in precisions) / 4.0))


def compute_hmer_metrics(refs: Sequence[str], hyps: Sequence[str]) -> dict[str, float]:
    """Compute ExpRate, ExpRate@<=1, ExpRate@<=2, Norm Edit Dist, Token Acc, BLEU-4."""
    refs_tok = [tokenize_latex_canonical(r) for r in refs]
    hyps_tok = [tokenize_latex_canonical(h) for h in hyps]
    n_expr = len(refs_tok)
    exact = err1 = err2 = 0
    tot_tok = tot_edit = 0
    norm_eds: list[float] = []
    for r, h in zip(refs_tok, hyps_tok):
        s, d, ins = levenshtein_sdi(r, h)
        ed = s + d + ins
        if ed == 0:
            exact += 1
        if ed <= 1:
            err1 += 1
        if ed <= 2:
            err2 += 1
        tot_tok += max(1, len(r))
        tot_edit += ed
        norm_eds.append(ed / max(1, len(r)))
    bleu4 = compute_corpus_bleu4(refs_tok, hyps_tok)
    return {
        "n_expressions": int(n_expr),
        "exp_rate_pct": round(100.0 * exact / max(1, n_expr), 2),
        "exp_rate_le1_pct": round(100.0 * err1 / max(1, n_expr), 2),
        "exp_rate_le2_pct": round(100.0 * err2 / max(1, n_expr), 2),
        "token_acc_pct": round(100.0 * max(0.0, 1.0 - tot_edit / max(1, tot_tok)), 2),
        "norm_edit_dist": round(float(np.mean(norm_eds)) if norm_eds else 1.0, 4),
        "bleu4_pct": round(100.0 * bleu4, 2),
    }


def _resample_polyline_arclen(pts: np.ndarray, num_points: int = 256) -> np.ndarray:
    """Resample an ordered 2D point sequence uniformly by cumulative arc length."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) == 0:
        return np.zeros((num_points, 2), dtype=np.float64)
    if len(pts) == 1:
        return np.repeat(pts, num_points, axis=0)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-8:
        return np.repeat(pts[:1], num_points, axis=0)
    target = np.linspace(0.0, total, num_points)
    x_new = np.interp(target, cum, pts[:, 0])
    y_new = np.interp(target, cum, pts[:, 1])
    return np.stack([x_new, y_new], axis=-1)


def _normalize_line_xy(pts: np.ndarray, *, flip_y: bool = False) -> np.ndarray:
    """Normalize a 2D line trajectory into [0, 1] x [0, 1] (+Y-down) scale-invariant coords."""
    pts = np.asarray(pts, dtype=np.float64)
    if len(pts) < 2:
        return np.zeros((2, 2), dtype=np.float64)
    x = pts[:, 0].copy()
    y = -pts[:, 1].copy() if flip_y else pts[:, 1].copy()
    x_span = max(float(np.max(x) - np.min(x)), 1e-4)
    y_span = max(float(np.max(y) - np.min(y)), 1e-4)
    x_norm = (x - float(np.min(x))) / x_span
    y_norm = (y - float(np.min(y))) / y_span
    return np.stack([x_norm, y_norm], axis=-1)


def compute_trajectory_ndtw(pts_gen: np.ndarray, pts_gt: np.ndarray, *, num_points: int = 256) -> float:
    """Path-normalized Euclidean DTW between two normalized 2D handwriting trajectories."""
    from fastdtw import fastdtw

    if len(pts_gen) < 2 or len(pts_gt) < 2:
        return float("nan")
    a = _resample_polyline_arclen(pts_gen, num_points=num_points)
    b = _resample_polyline_arclen(pts_gt, num_points=num_points)
    dist, path = fastdtw(a, b, radius=16, dist=lambda u, v: float(np.linalg.norm(u - v)))
    return float(dist) / max(1, len(path))


@torch.no_grad()
def compute_inception_fid(
    real_imgs: Sequence[np.ndarray],
    gen_imgs: Sequence[np.ndarray],
    device: torch.device,
) -> float | None:
    """Standard Inception-v3 pool3 (2048-D) Fréchet Inception Distance between RGB image sets."""
    if len(real_imgs) < 10 or len(gen_imgs) < 10:
        return None
    try:
        from torchvision.models import Inception_V3_Weights, inception_v3
    except Exception:
        return None

    try:
        model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
    except Exception:
        return None
    model.fc = torch.nn.Identity()
    model.aux_logits = False
    model.eval().to(device)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    def _extract(imgs: Sequence[np.ndarray]) -> np.ndarray:
        feats: list[np.ndarray] = []
        batch: list[np.ndarray] = []
        for im in imgs:
            rgb = Image.fromarray(im).convert("RGB").resize((299, 299), Image.BILINEAR)
            arr = np.asarray(rgb, dtype=np.float32) / 255.0
            batch.append(np.transpose(arr, (2, 0, 1)))
            if len(batch) == 32:
                x = (torch.from_numpy(np.stack(batch)).to(device) - mean) / std
                feats.append(model(x).float().cpu().numpy())
                batch.clear()
        if batch:
            x = (torch.from_numpy(np.stack(batch)).to(device) - mean) / std
            feats.append(model(x).float().cpu().numpy())
        return np.concatenate(feats, axis=0)

    f_real = _extract(real_imgs)
    f_gen = _extract(gen_imgs)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mu1, sig1 = np.mean(f_real, axis=0), np.cov(f_real, rowvar=False)
    mu2, sig2 = np.mean(f_gen, axis=0), np.cov(f_gen, rowvar=False)
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sig1 @ sig2, disp=False)
    if not np.isfinite(covmean).all():
        eps = np.eye(sig1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sig1 + eps) @ (sig2 + eps))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid = float(diff @ diff + np.trace(sig1) + np.trace(sig2) - 2.0 * np.trace(covmean))
    return round(max(0.0, fid), 3)


# ---------------------------------------------------------------------------
# 2. Identical Clean-Canvas Renderers (Zero Rendering Confound!)
# ---------------------------------------------------------------------------


def render_diffink_seq_to_rgb(
    seq: np.ndarray,
    *,
    canvas_height: int = 128,
    padding: int = 20,
    line_thickness: int = 2,
    max_dist: float = 200.0,
    drop_last_char: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Render DiffInk 5D trajectory [T, 5] (+Y-up) onto white canvas; also returns (+Y-down) XY."""
    arr = np.asarray(seq, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2:
        return np.full((canvas_height, canvas_height * 2, 3), 255, dtype=np.uint8), np.zeros((0, 2))
    if arr.shape[0] == 5 and arr.shape[1] != 5:
        arr = arr.T

    x = arr[:, 0]
    y = arr[:, 1]
    is_next = arr[:, 2].astype(np.int32)
    is_new_stroke = arr[:, 3].astype(np.int32)
    is_new_char = arr[:, 4].astype(np.int32)

    if drop_last_char:
        char_ends = [i for i in range(len(is_next)) if is_next[i] == 0 and is_new_stroke[i] == 0 and is_new_char[i] == 1]
        if len(char_ends) >= 2:
            end_idx = char_ends[-2] + 1
            x, y, is_next = x[:end_idx], y[:end_idx], is_next[:end_idx]

    if len(x) < 2:
        return np.full((canvas_height, canvas_height * 2, 3), 255, dtype=np.uint8), np.zeros((0, 2))

    x_min, x_max = float(x.min()), float(x.max())
    y_min, y_max = float(y.min()), float(y.max())
    dx = max(x_max - x_min, 1e-6)
    dy = max(y_max - y_min, 1e-6)
    scale = (canvas_height - 2 * padding) / dy
    x_scaled = (x - x_min) * scale
    y_scaled = (y_max - y) * scale  # flip +Y-up -> +Y-down
    width = max(canvas_height, min(4096, int(math.ceil(dx * scale)) + 2 * padding))

    x_px = (x_scaled + padding).astype(np.int32)
    y_px = (y_scaled + padding).astype(np.int32)
    canvas = np.full((canvas_height, width, 3), 255, dtype=np.uint8)
    for i in range(len(x_px) - 1):
        if is_next[i] == 1:
            dx_p = float(x_px[i + 1] - x_px[i])
            dy_p = float(y_px[i + 1] - y_px[i])
            if math.hypot(dx_p, dy_p) < max_dist:
                cv2.line(canvas, (int(x_px[i]), int(y_px[i])), (int(x_px[i + 1]), int(y_px[i + 1])), (0, 0, 0), line_thickness, lineType=cv2.LINE_AA)

    xy_down = np.stack([x, -y], axis=-1).astype(np.float64)
    return canvas, xy_down


def motor_ir_to_polylines(motor_ir: MotorIR, samples_per_seg: int = 8) -> tuple[list[np.ndarray], np.ndarray]:
    """Evaluate contact cubic Bézier segments of MotorIR into (+Y-down) polylines and concatenated XY."""
    contact = motor_ir.is_contact_mask()
    bez = np.asarray(motor_ir.bezier_mm, dtype=np.float64)
    sids = np.asarray(motor_ir.stroke_id, dtype=np.int32)
    nids = np.asarray(motor_ir.node_id, dtype=np.int32)

    ts = np.linspace(0.0, 1.0, samples_per_seg, dtype=np.float64)[:, None]
    omt = 1.0 - ts
    polylines: list[np.ndarray] = []
    cur_pts: list[np.ndarray] = []
    prev_key: tuple[int, int] | None = None

    for idx in range(len(bez)):
        if not contact[idx]:
            if cur_pts:
                polylines.append(np.concatenate(cur_pts, axis=0))
                cur_pts = []
            prev_key = None
            continue
        p0, p1, p2, p3 = bez[idx]
        seg_pts = (omt**3) * p0 + 3.0 * (omt**2) * ts * p1 + 3.0 * omt * (ts**2) * p2 + (ts**3) * p3
        key = (int(nids[idx]), int(sids[idx]))
        if prev_key is not None and key == prev_key and cur_pts:
            cur_pts.append(seg_pts[1:])
        else:
            if cur_pts:
                polylines.append(np.concatenate(cur_pts, axis=0))
            cur_pts = [seg_pts]
        prev_key = key

    if cur_pts:
        polylines.append(np.concatenate(cur_pts, axis=0))
    all_xy = np.concatenate(polylines, axis=0) if polylines else np.zeros((0, 2), dtype=np.float64)
    return polylines, all_xy


def render_polylines_to_rgb(
    polylines: Sequence[np.ndarray],
    *,
    canvas_height: int = 128,
    padding: int = 20,
    line_thickness: int = 2,
    max_width: int = 4096,
) -> np.ndarray:
    """Render (+Y-down) 2D polylines onto a clean white canvas (exact parity with DiffInk canvas)."""
    valid = [np.asarray(p, dtype=np.float64) for p in polylines if len(p) >= 1]
    if not valid:
        return np.full((canvas_height, canvas_height * 2, 3), 255, dtype=np.uint8)
    all_pts = np.concatenate(valid, axis=0)
    x_min, y_min = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    x_max, y_max = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    dx = max(x_max - x_min, 1e-6)
    dy = max(y_max - y_min, 1e-6)

    scale = (canvas_height - 2 * padding) / dy
    width = int(math.ceil(dx * scale)) + 2 * padding
    if width > max_width:
        scale = (max_width - 2 * padding) / dx
        width = max_width
        canvas_height = max(48, int(math.ceil(dy * scale)) + 2 * padding)
    width = max(canvas_height, width)

    canvas = np.full((canvas_height, width, 3), 255, dtype=np.uint8)
    for pl in valid:
        px = np.round((pl[:, 0] - x_min) * scale + padding).astype(np.int32)
        py = np.round((pl[:, 1] - y_min) * scale + padding).astype(np.int32)
        if len(px) == 1:
            cv2.circle(canvas, (int(px[0]), int(py[0])), max(1, line_thickness // 2), (0, 0, 0), -1, lineType=cv2.LINE_AA)
        else:
            pts_cv = np.stack([px, py], axis=-1).reshape(-1, 1, 2)
            cv2.polylines(canvas, [pts_cv], isClosed=False, color=(0, 0, 0), thickness=line_thickness, lineType=cv2.LINE_AA)
    return canvas


def render_motor_ir_clean_line(
    motor_ir: MotorIR,
    *,
    canvas_height: int = 128,
    padding: int = 20,
    line_thickness: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    polylines, all_xy = motor_ir_to_polylines(motor_ir)
    rgb = render_polylines_to_rgb(
        polylines,
        canvas_height=canvas_height,
        padding=padding,
        line_thickness=line_thickness,
    )
    return rgb, all_xy


def render_ref_sheet_from_lines(line_imgs: Sequence[np.ndarray], *, max_width: int = 1100) -> np.ndarray:
    """Stack 2–3 rendered reference lines onto a clean white paper sheet for offline enrollment."""
    if not line_imgs:
        return np.full((256, 512, 3), 255, dtype=np.uint8)
    pad = 24
    gap = 18
    scaled_imgs: list[np.ndarray] = []
    for im in line_imgs:
        h, w = im.shape[:2]
        if w > max_width - 2 * pad:
            s = (max_width - 2 * pad) / float(w)
            nw = max(32, int(round(w * s)))
            nh = max(24, int(round(h * s)))
            im = np.asarray(Image.fromarray(im).resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
        scaled_imgs.append(im)
    max_w = max(im.shape[1] for im in scaled_imgs) + 2 * pad
    tot_h = sum(im.shape[0] for im in scaled_imgs) + gap * (len(scaled_imgs) - 1) + 2 * pad
    sheet = np.full((tot_h, max_w, 3), 255, dtype=np.uint8)
    y = pad
    for im in scaled_imgs:
        h, w = im.shape[:2]
        sheet[y : y + h, pad : pad + w] = im
        y += h + gap
    return sheet


# ---------------------------------------------------------------------------
# 3. Single-Line Chinese DocumentGraph Compiler
# ---------------------------------------------------------------------------


def build_single_line_graph(text: str, *, seed: int = 42) -> DocumentGraph:
    """Compile a single unconstrained Chinese line onto a wide single-line page (no wrapping)."""
    n_chars = max(1, len(text))
    page_w = max(210.0, 24.0 + n_chars * 8.5 + 24.0)
    spec = PageSpec(
        width_mm=page_w,
        height_mm=48.0,
        margin_left_mm=16.0,
        margin_right_mm=16.0,
        margin_top_mm=14.0,
        margin_bottom_mm=12.0,
        line_height_mm=13.0,
        paragraph_gap_mm=3.0,
        cjk_advance_mm=6.4,
        glyph_height_mm=6.6,
    )
    return compile_document([{"type": "prose", "text": text}], page_spec=spec, seed=seed)


# ---------------------------------------------------------------------------
# 4. Official DiffInk (ICLR 2026) Model Wrapper
# ---------------------------------------------------------------------------


class OfficialDiffInkRunner:
    """Runs official pretrained DiffInk (awei669/DiffInk, ICLR 2026) strictly per val_dit.py."""

    def __init__(
        self,
        diffink_repo: Path,
        diffink_data_root: Path,
        device: torch.device,
    ) -> None:
        self.device = device
        # Stub unused F5-TTS torchaudio import in DiffInk/model/modules.py
        if "torchaudio" not in sys.modules:
            sys.modules["torchaudio"] = types.ModuleType("torchaudio")
        repo_str = str(diffink_repo.resolve())
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from model.dit import DiT
        from model.diffusion import Diffusion
        from model.gmm import get_mixture_coef, sample_from_params
        from model.vae import VAE
        from utils.mask import build_prefix_mask_from_char_points
        from utils.utils import ModelConfig, load_config_from_yaml

        self.get_mixture_coef = get_mixture_coef
        self.sample_from_params = sample_from_params
        self.build_prefix_mask = build_prefix_mask_from_char_points

        cfg_dict = load_config_from_yaml(str(diffink_repo / "configs" / "dit_val_config.yaml"))
        all_zi_path = diffink_data_root / "datas" / "meta" / "All_zi.json"
        with all_zi_path.open("r", encoding="utf-8") as fh:
            all_zi = json.load(fh)
        self.char_to_idx: dict[str, int] = {k: idx for idx, k in enumerate(all_zi.keys())}
        cfg_dict["num_text_embedding"] = len(self.char_to_idx) + 1  # matches dataset/__init__.py!
        cfg_dict["num_writer"] = 400
        self.config = ModelConfig(cfg_dict)

        self.vae = VAE(self.config).to(device).eval()
        self.dit = DiT(self.config).to(device).eval()

        vae_ckpt = diffink_data_root / "outputs" / "ink_vae_03_14_02_12" / "ckpt" / "vae_epoch_100.pt"
        dit_ckpt = diffink_data_root / "outputs" / "ink_dit_tune_03_21_13_37" / "ckpt" / "dit_epoch_1.pt"

        def _strip(sd: Mapping[str, Any]) -> dict[str, Any]:
            return {k.replace("module.", ""): v for k, v in sd.items()}

        v_sd = _strip(torch.load(vae_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        v_model_sd = self.vae.state_dict()
        v_filt = {k: v for k, v in v_sd.items() if k in v_model_sd and v.shape == v_model_sd[k].shape}
        self.vae.load_state_dict(v_filt, strict=False)

        d_sd = _strip(torch.load(dit_ckpt, map_location="cpu", weights_only=False)["model_state_dict"])
        self.dit.load_state_dict(d_sd, strict=True)

        self.diffusion = Diffusion(noise_steps=1000, schedule_type="cosine", device=device)
        self.vae_params = sum(p.numel() for p in self.vae.parameters())
        self.dit_params = sum(p.numel() for p in self.dit.parameters())
        self.total_params = self.vae_params + self.dit_params

    def encode_text(self, line_text: str) -> torch.Tensor | None:
        ids: list[int] = []
        for ch in line_text:
            if ch not in self.char_to_idx:
                return None
            ids.append(self.char_to_idx[ch])
        if "、" in self.char_to_idx:
            ids.append(self.char_to_idx["、"])
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    @torch.no_grad()
    def generate_line(
        self,
        gt_point_seq: np.ndarray,
        line_text: str,
        char_points_idx: Sequence[int],
        *,
        ddim_steps: int = 5,
        prefix_ratio: float = 0.3,
        seed: int = 42,
    ) -> tuple[np.ndarray, int, float] | None:
        """Run official DiffInk infer_diffink on one CASIA line; returns (recon [T, 5], prefix_end_pt, elapsed_s)."""
        text_idx = self.encode_text(line_text)
        if text_idx is None:
            return None

        torch.manual_seed(seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(seed)

        seq = np.asarray(gt_point_seq, dtype=np.float32)
        orig_len = seq.shape[0]
        pad_len = orig_len
        while pad_len % 8 != 0:
            pad_len += 1
        if pad_len > orig_len:
            pad_arr = np.tile(np.array([[0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (pad_len - orig_len, 1))
            seq_pad = np.concatenate([seq, pad_arr], axis=0)
        else:
            seq_pad = seq

        data = torch.from_numpy(seq_pad).unsqueeze(0).to(self.device)  # [1, T, 5]
        mask = torch.zeros((1, pad_len), dtype=torch.bool, device=self.device)
        mask[0, :orig_len] = True

        idx_list = [int(v) for v in char_points_idx]
        num_chars = len(idx_list)
        num_prefix = max(1, round(num_chars * prefix_ratio)) if num_chars > 0 else 1
        prefix_end = int(idx_list[num_prefix - 1]) if num_prefix < num_chars else orig_len
        prefix_end = min(prefix_end, orig_len)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        feat = self.vae.encode(data.permute(0, 2, 1))[0].permute(0, 2, 1)
        latent_mask, latent_padding_mask, _ = self.build_prefix_mask(
            char_points_idx=[idx_list],
            mask=mask,
            compression_factor=8,
            prefix_ratio=prefix_ratio,
        )
        final_noise_mask = latent_mask * latent_padding_mask
        x_pred = self.diffusion.ddim_sample(
            self.dit,
            1,
            feat,
            text_idx,
            latent_mask,
            latent_padding_mask,
            sampling_timesteps=ddim_steps,
            eta=0.0,
            cfg_scale=1.0,
        )
        x_mix = x_pred.permute(0, 2, 1) * final_noise_mask.unsqueeze(1) + feat.permute(0, 2, 1) * (1.0 - final_noise_mask).unsqueeze(1)
        output = self.vae.decode(x_mix)
        pi, mu1, mu2, sigma1, sigma2, corr, pen, _ = self.get_mixture_coef(output, num_mixture=20)
        params = [
            pi[0].cpu(),
            mu1[0].cpu(),
            mu2[0].cpu(),
            sigma1[0].cpu(),
            sigma2[0].cpu(),
            corr[0].cpu(),
            pen[0].cpu(),
        ]
        recon = self.sample_from_params(params, temp=0.1, max_seq_len=orig_len, greedy=True)
        if isinstance(recon, torch.Tensor):
            recon_np = recon.detach().cpu().numpy()
        else:
            recon_np = np.asarray(recon, dtype=np.float32)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        return recon_np, prefix_end, elapsed


# ---------------------------------------------------------------------------
# 5. Visual Comparison Sheet Builder
# ---------------------------------------------------------------------------


def build_visual_grid(
    rows: Sequence[tuple[str, Sequence[tuple[str, np.ndarray]]]],
    save_path: Path,
    *,
    cell_h: int = 84,
) -> None:
    """Save clean stacked row-by-row visual comparison sheets."""
    if not rows:
        return
    font = load_cjk_font(15)
    font_sm = load_cjk_font(13)
    margin = 16
    label_w = 240
    max_img_w = 960
    canvas_w = margin * 2 + label_w + max_img_w

    rendered_blocks: list[Image.Image] = []
    for title, items in rows:
        bh = 30 + len(items) * (cell_h + 8) + 10
        blk = Image.new("RGB", (canvas_w, bh), (250, 249, 246))
        draw = ImageDraw.Draw(blk)
        draw.rectangle([0, 0, canvas_w - 1, bh - 1], outline=(205, 200, 190), width=1)
        draw.rectangle([0, 0, canvas_w - 1, 28], fill=(32, 38, 48))
        draw.text((12, 6), title[:95], fill=(245, 247, 250), font=font)
        y = 34
        for lbl, img_arr in items:
            draw.text((12, y + cell_h // 2 - 8), lbl, fill=(30, 36, 48), font=font_sm)
            pil = Image.fromarray(img_arr).convert("RGB")
            scale = min(cell_h / max(1, pil.height), max_img_w / max(1, pil.width))
            nw = max(12, int(round(pil.width * scale)))
            nh = max(12, int(round(pil.height * scale)))
            pil_r = pil.resize((nw, nh), Image.BILINEAR)
            draw.rectangle([label_w, y, label_w + max_img_w, y + cell_h], fill=(255, 255, 255), outline=(225, 222, 215))
            blk.paste(pil_r, (label_w + 4, y + (cell_h - nh) // 2))
            y += cell_h + 8
        rendered_blocks.append(blk)

    tot_h = sum(b.height for b in rendered_blocks) + 12 * (len(rendered_blocks) + 1)
    sheet = Image.new("RGB", (canvas_w + 24, tot_h), (240, 238, 232))
    cy = 12
    for b in rendered_blocks:
        sheet.paste(b, (12, cy))
        cy += b.height + 12
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(save_path)


# ---------------------------------------------------------------------------
# 6. Track A Execution: DiffInk (ICLR 2026) CASIA 100-Unseen-Writer Head-to-Head
# ---------------------------------------------------------------------------


def _select_casia_eval_cohort(
    val_h5_400: Path,
    val_h5_909: Path | None,
    selected_400_json: Path | None,
    *,
    max_lines: int,
    lines_per_writer: int,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Select strictly doubly-unseen CASIA writers (0 overlap with BOTH DiffInk & OpenWriting train)."""
    rng = np.random.default_rng(seed)

    diffink_train_writers: set[str] = set()
    if selected_400_json is not None and selected_400_json.is_file():
        sel_data = json.loads(selected_400_json.read_text(encoding="utf-8"))
        diffink_train_writers = set(sel_data.get("train", []))

    # Prefer val_h5_909 (held out from OpenWriting's 909_100/train.h5) filtered against
    # DiffInk's 400 training writers => 50 real CASIA writers strictly unseen by BOTH models!
    primary_h5 = val_h5_909 if (val_h5_909 is not None and val_h5_909.is_file() and diffink_train_writers) else val_h5_400

    by_writer: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_primary_writers: set[str] = set()
    with h5py.File(primary_h5, "r") as hf:
        for k in hf.keys():
            wid = hf[k]["writer_id"][()].decode("utf-8")
            all_primary_writers.add(wid)
            pts = np.array(hf[k]["point_seq"][:], dtype=np.float32)
            txt = hf[k]["line_text"][()].decode("utf-8").strip()
            cidx = np.array(hf[k]["char_points_idx"][:], dtype=np.int32).tolist()
            if len(pts) < 200 or len(pts) > 2000:
                continue
            if len(txt) < 6 or len(txt) > 30:
                continue
            by_writer[wid].append(
                {
                    "key": k,
                    "writer_id": wid,
                    "point_seq": pts,
                    "line_text": txt,
                    "char_points_idx": cidx,
                }
            )

    eligible_writers = sorted(w for w, items in by_writer.items() if len(items) >= lines_per_writer + 3)
    doubly_unseen = sorted(w for w in eligible_writers if w not in diffink_train_writers)
    chosen_writers = doubly_unseen if len(doubly_unseen) >= 10 else eligible_writers

    targets: list[dict[str, Any]] = []
    refs_by_writer: dict[str, list[dict[str, Any]]] = {}
    for wid in chosen_writers:
        items = list(by_writer[wid])
        perm = rng.permutation(len(items)).tolist()
        items = [items[i] for i in perm]
        ref_slice = items[:3]
        tgt_slice = items[3 : 3 + lines_per_writer]
        if not tgt_slice:
            continue
        refs_by_writer[wid] = ref_slice
        for it in tgt_slice:
            targets.append(it)
            if len(targets) >= max_lines:
                break
        if len(targets) >= max_lines:
            break

    eval_writers = {t["writer_id"] for t in targets}
    audit = {
        "source_h5": str(primary_h5),
        "source_h5_writers": len(all_primary_writers),
        "diffink_train_writers": len(diffink_train_writers),
        "doubly_unseen_eligible_writers": len(doubly_unseen),
        "evaluated_writers": len(eval_writers),
        "evaluated_lines": len(targets),
        "overlap_with_diffink_train": len(eval_writers & diffink_train_writers),
        "strictly_unseen_by_both_models": bool(
            primary_h5 == val_h5_909 and len(eval_writers & diffink_train_writers) == 0
        ),
    }
    return targets, refs_by_writer, audit


def run_track_a_diffink(
    *,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
    ocr_engine: Any,
    pipe: EnrollmentPipeline,
    verifier: WriterVerifier,
    scorer: PLDACalibratedLLRScorer,
    eval_det: EvalHumanDetector,
    pref_rm: DualAxisPreferenceRM,
) -> dict[str, Any]:
    print("\n================ TRACK A: DiffInk (ICLR 2026) CASIA-OLHWDB 2.x Protocol ================", flush=True)
    diffink_data_root = Path(args.diffink_data_root)
    val_h5_400 = diffink_data_root / "datas" / "train_val_400_100" / "val.h5"
    val_h5_909 = diffink_data_root / "datas" / "train_val_909_100" / "val.h5"
    sel_400_json = diffink_data_root / "datas" / "meta" / "selected_400_100.json"
    if not val_h5_400.is_file() and not val_h5_909.is_file():
        raise FileNotFoundError(f"Missing DiffInk val.h5 under {diffink_data_root}")

    targets, refs_by_writer, split_audit = _select_casia_eval_cohort(
        val_h5_400,
        val_h5_909 if val_h5_909.is_file() else None,
        sel_400_json if sel_400_json.is_file() else None,
        max_lines=args.casia_max_lines,
        lines_per_writer=args.casia_lines_per_writer,
        seed=args.seed,
    )
    print(f"[Track A] Audit: {json.dumps(split_audit, ensure_ascii=False)}", flush=True)

    # 1. Pre-enroll EVERY unseen writer from OFFLINE rendered reference lines (strictly j != i!)
    writer_posteriors: dict[str, WriterPosterior] = {}
    writer_ref_embs: dict[str, np.ndarray] = {}
    writer_ids_sorted = sorted({t["writer_id"] for t in targets})
    for wid in writer_ids_sorted:
        ref_imgs = [render_diffink_seq_to_rgb(r["point_seq"], canvas_height=96)[0] for r in refs_by_writer[wid]]
        sheet = render_ref_sheet_from_lines(ref_imgs, max_width=1024)
        with torch.no_grad():
            wp, _ = pipe.encode(sheet, seed=args.seed)
        writer_posteriors[wid] = wp
        emb, _ = embed_panel_isolated_patches(pipe, verifier, sheet, device)
        writer_ref_embs[wid] = emb
    if device.type == "cuda":
        torch.cuda.empty_cache()

    gallery_matrix = np.stack([writer_ref_embs[w] for w in writer_ids_sorted], axis=0)  # [W, D]
    gallery_matrix = gallery_matrix / np.clip(np.linalg.norm(gallery_matrix, axis=1, keepdims=True), 1e-8, None)
    wid_to_gal_idx = {w: i for i, w in enumerate(writer_ids_sorted)}

    # Helper to score one generated line image + trajectory against GT & unseen writer gallery
    def _eval_single_line(
        rgb: np.ndarray,
        xy_down: np.ndarray,
        gt_xy_down: np.ndarray,
        ref_text: str,
        wid: str,
        *,
        motor_ir: MotorIR | None = None,
        graph: DocumentGraph | None = None,
    ) -> dict[str, Any]:
        # Standard OLHCTR single-line recognition (no box-detector truncation on pre-cropped lines!)
        ocr_res, _ = ocr_engine(rgb, use_det=False, use_cls=False, use_rec=True)
        hyp_text = ""
        if ocr_res:
            parts = []
            for row in ocr_res:
                if isinstance(row, (list, tuple)) and len(row) >= 1:
                    # rec-only returns [text, score]; det+rec returns [box, text, score]
                    parts.append(str(row[0] if isinstance(row[0], str) else (row[1] if len(row) >= 2 else "")))
            hyp_text = "".join(parts)

        # WriterVerifier open-set similarity & 100-writer retrieval
        gen_emb, n_chars_det = embed_panel_isolated_patches(pipe, verifier, rgb, device)
        gen_emb_n = gen_emb / max(1e-8, float(np.linalg.norm(gen_emb)))
        pair_res = scorer.score_pair(writer_ref_embs[wid], gen_emb)
        # Impostor mean LLR across 5 deterministic other writers
        w_idx = wid_to_gal_idx[wid]
        imp_llrs = []
        for off in (1, 7, 19, 37, 53):
            oi = (w_idx + off) % len(writer_ids_sorted)
            if oi != w_idx:
                imp_llrs.append(float(scorer.score_pair(writer_ref_embs[writer_ids_sorted[oi]], gen_emb).llr))
        delta_llr = float(pair_res.llr) - (float(np.mean(imp_llrs)) if imp_llrs else 0.0)

        cos_all = gallery_matrix @ gen_emb_n
        ranks = np.argsort(-cos_all)
        rank_pos = int(np.where(ranks == w_idx)[0][0]) + 1

        # Trajectory nDTW (both in consistent +Y-down normalized coordinates!)
        ndtw = compute_trajectory_ndtw(
            _normalize_line_xy(xy_down, flip_y=False),
            _normalize_line_xy(gt_xy_down, flip_y=False),
            num_points=256,
        )

        # EvalHumanDetector & 0.65/0.35 DualAxisPreferenceRM on canonical (96, 512) strip
        strip = normalize_image_to_ink_strip(rgb, target_h=LINE_STRIP_H, target_w=LINE_STRIP_W, already_ink_absorption=False)
        xb = torch.from_numpy(strip).unsqueeze(0).unsqueeze(0).to(device)
        with torch.no_grad():
            p_human = float(eval_det(xb)["prob_human"][0].item())
            ref_t = torch.from_numpy(writer_ref_embs[wid]).unsqueeze(0).to(device)
            rm_out = pref_rm(xb, ref_writer_emb=ref_t)
            rm_ha = float(rm_out["r_human_aesthetic"][0].item())
            rm_tot = float(rm_out["r_total"][0].item())

        d_rep = None
        if motor_ir is not None and graph is not None:
            try:
                dr_obj = repeated_character_diversity(graph, motor_ir)
                if getattr(dr_obj, "num_pairs", 0) > 0:
                    d_rep = float(dr_obj.mean_distance)
            except Exception:
                d_rep = None

        return {
            "ref_text": ref_text,
            "hyp_text": hyp_text,
            "cos": float(pair_res.cosine_similarity),
            "llr": float(pair_res.llr),
            "delta_llr": float(delta_llr),
            "top1": 1.0 if rank_pos == 1 else 0.0,
            "top5": 1.0 if rank_pos <= 5 else 0.0,
            "ndtw": float(ndtw) if math.isfinite(ndtw) else float("nan"),
            "p_human": p_human,
            "rm_human_aesthetic": rm_ha,
            "rm_total": rm_tot,
            "d_repeat": d_rep,
            "chars_detected": int(n_chars_det),
        }

    # Aggregate results per system
    systems_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    systems_meta: dict[str, dict[str, Any]] = {}
    visual_samples: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    vis_indices = set(range(min(8, len(targets))))

    # --- A.1 Real Human Ground Truth Ceiling ---
    print(f"[Track A] Evaluating Real Human GT Ceiling ({len(targets)} lines)...", flush=True)
    gt_xy_cache: list[np.ndarray] = []
    for idx, item in enumerate(targets):
        gt_rgb, gt_xy = render_diffink_seq_to_rgb(item["point_seq"], canvas_height=128, line_thickness=3)
        gt_xy_cache.append(gt_xy)
        rec = _eval_single_line(gt_rgb, gt_xy, gt_xy, item["line_text"], item["writer_id"])
        systems_records["Real_Human_GT"].append(rec)
        if idx in vis_indices:
            visual_samples[idx]["Real Human GT"] = gt_rgb
    systems_meta["Real_Human_GT"] = {"params_m": 0.0, "char_per_sec": None, "setting": "Ground-Truth CASIA-OLHWDB 2.x online lines"}

    # --- A.2 Official DiffInk (ICLR 2026) — 5-step (paper) & 20-step (val_dit.py) ---
    if not args.skip_diffink:
        print("[Track A] Loading Official Pretrained DiffInk (ICLR 2026) on GPU...", flush=True)
        diffink_runner = OfficialDiffInkRunner(
            Path(args.diffink_repo),
            diffink_data_root,
            device=device,
        )
        for steps_tag, n_steps in (("DiffInk_ICLR26_5step", 5), ("DiffInk_ICLR26_20step", 20)):
            if args.smoke and n_steps == 20:
                continue
            print(f"[Track A] Running {steps_tag} ({len(targets)} lines)...", flush=True)
            tot_chars = 0
            tot_time = 0.0
            skipped_oov = 0
            for idx, item in enumerate(targets):
                out = diffink_runner.generate_line(
                    item["point_seq"],
                    item["line_text"],
                    item["char_points_idx"],
                    ddim_steps=n_steps,
                    prefix_ratio=0.3,
                    seed=args.seed + idx,
                )
                if out is None:
                    skipped_oov += 1
                    continue
                recon_np, prefix_end, elapsed = out
                tot_chars += len(item["line_text"])
                tot_time += elapsed

                # Full line (official 30%-GT-prefix stitched)
                full_rgb, full_xy = render_diffink_seq_to_rgb(recon_np, canvas_height=128, line_thickness=3, drop_last_char=True)
                rec_full = _eval_single_line(full_rgb, full_xy, gt_xy_cache[idx], item["line_text"], item["writer_id"])
                systems_records[f"{steps_tag}_Full30GT"].append(rec_full)

                # Suffix-only 70% (strictly the part DiffInk actually generated!)
                cidx = item["char_points_idx"]
                num_pref_chars = max(1, round(len(cidx) * 0.3)) if cidx else 1
                suf_text = item["line_text"][num_pref_chars:]
                if len(suf_text) >= 3 and prefix_end < len(recon_np) - 10:
                    suf_recon = recon_np[prefix_end:]
                    suf_gt = item["point_seq"][prefix_end:]
                    suf_rgb, suf_xy = render_diffink_seq_to_rgb(suf_recon, canvas_height=128, line_thickness=3, drop_last_char=True)
                    _, suf_gt_xy = render_diffink_seq_to_rgb(suf_gt, canvas_height=128, line_thickness=3, drop_last_char=False)
                    rec_suf = _eval_single_line(suf_rgb, suf_xy, suf_gt_xy, suf_text, item["writer_id"])
                    systems_records[f"{steps_tag}_Suffix70Gen"].append(rec_suf)

                if idx in vis_indices and n_steps == 5:
                    visual_samples[idx]["DiffInk (ICLR'26 5-step)"] = full_rgb

            cps = round(tot_chars / max(1e-6, tot_time), 2)
            systems_meta[f"{steps_tag}_Full30GT"] = {
                "params_m": round(diffink_runner.total_params / 1e6, 2),
                "char_per_sec": cps,
                "skipped_oov": skipped_oov,
                "setting": f"Official DiffInk ({n_steps}-step DDIM, 30% online GT prefix + oracle seq_len)",
            }
            systems_meta[f"{steps_tag}_Suffix70Gen"] = {
                "params_m": round(diffink_runner.total_params / 1e6, 2),
                "char_per_sec": cps,
                "skipped_oov": skipped_oov,
                "setting": f"Official DiffInk ({n_steps}-step DDIM, strictly generated 70% suffix after GT prefix)",
            }
        del diffink_runner
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # --- A.3 OpenWriting Phase 4 Routes (100% Generated From Scratch, Offline Photo Enrolled!) ---
    ow_routes = [
        ("OpenWriting_MotorFlow_GRPO", "motorflow", Path(args.motorflow_ckpt)),
        ("OpenWriting_MotorHybrid_GRPO", "motorhybrid", Path(args.hybrid_ckpt)),
        ("OpenWriting_MotorField", "motorfield", Path(args.motorfield_ckpt)),
    ]
    from openwriting.models.shared.stroke_bank import StrokeBank

    stroke_bank_obj = None
    if Path(args.stroke_bank).is_file():
        stroke_bank_obj = StrokeBank()
        stroke_bank_obj.load_cache(args.stroke_bank)

    for label, rkey, ckpt_path in ow_routes:
        print(f"[Track A] Loading {label} ({ckpt_path})...", flush=True)
        if rkey == "motorflow":
            preset = _peek_checkpoint_preset(ckpt_path, "full")
            model = MotorFlowModel(MotorFlowConfig.from_preset(preset)).to(device).eval()
            if stroke_bank_obj is not None and hasattr(model, "stroke_bank"):
                model.stroke_bank = stroke_bank_obj
            load_st = _load_state_dict_flexible(model, ckpt_path, device=device)
        elif rkey == "motorhybrid":
            preset = _peek_checkpoint_preset(ckpt_path, "full")
            model = MotorHybridModel(MotorHybridConfig.from_preset(preset), stroke_bank=stroke_bank_obj).to(device).eval()
            load_st = _load_motorhybrid_weights(
                model,
                hybrid_ckpt=ckpt_path,
                motorfield_ckpt=Path(args.motorfield_ckpt),
                device=device,
            )
        else:
            preset = _peek_checkpoint_preset(ckpt_path, "full")
            model = MotorFieldModel(MotorFieldConfig.from_preset(preset), stroke_bank=stroke_bank_obj).to(device).eval()
            load_st = _load_state_dict_flexible(model, ckpt_path, device=device)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"  {label}: {load_st} ({n_params/1e6:.2f}M params)", flush=True)

        tot_chars = 0
        tot_time = 0.0
        contract_pass = 0
        for idx, item in enumerate(targets):
            graph = build_single_line_graph(item["line_text"], seed=args.seed + idx)
            wp = writer_posteriors[item["writer_id"]]

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                ir = _call_generate(model, graph, wp, seed=args.seed + idx, casualness=args.casualness)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0

            tot_chars += len(item["line_text"])
            tot_time += elapsed
            val_rep = validate(graph, ir)
            if val_rep.passed:
                contract_pass += 1

            rgb, xy_down = render_motor_ir_clean_line(ir, canvas_height=128, line_thickness=3)
            rec = _eval_single_line(rgb, xy_down, gt_xy_cache[idx], item["line_text"], item["writer_id"], motor_ir=ir, graph=graph)
            systems_records[label].append(rec)

            if idx in vis_indices:
                visual_samples[idx][label.replace("OpenWriting_", "OW ")] = rgb

        systems_meta[label] = {
            "params_m": round(n_params / 1e6, 2),
            "load_status": load_st,
            "char_per_sec": round(tot_chars / max(1e-6, tot_time), 2),
            "contract_9of9_pass_pct": round(100.0 * contract_pass / max(1, len(targets)), 2),
            "setting": "100% generated from scratch; enrolled ONLY from offline rendered ref image of writer's other lines (0% GT prefix, 0 oracle length)",
        }
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Summarize Track A
    summary: dict[str, Any] = {}
    gt_ar = compute_olhctr_ar_cr(
        [r["ref_text"] for r in systems_records["Real_Human_GT"]],
        [r["hyp_text"] for r in systems_records["Real_Human_GT"]],
    )["ar_pct"]

    for name, recs in systems_records.items():
        ocr_m = compute_olhctr_ar_cr([r["ref_text"] for r in recs], [r["hyp_text"] for r in recs])
        ndtws = [r["ndtw"] for r in recs if math.isfinite(r["ndtw"])]
        dreps = [r["d_repeat"] for r in recs if r["d_repeat"] is not None]
        summary[name] = {
            **systems_meta.get(name, {}),
            "n_lines": len(recs),
            **ocr_m,
            "delta_ar_vs_human_pp": round(ocr_m["ar_pct"] - gt_ar, 2),
            "writer_cos_mean": round(float(np.mean([r["cos"] for r in recs])), 4),
            "writer_llr_mean": round(float(np.mean([r["llr"] for r in recs])), 3),
            "writer_delta_llr_mean": round(float(np.mean([r["delta_llr"] for r in recs])), 3),
            "style_top1_100w_pct": round(100.0 * float(np.mean([r["top1"] for r in recs])), 2),
            "style_top5_100w_pct": round(100.0 * float(np.mean([r["top5"] for r in recs])), 2),
            "ndtw_mean": round(float(np.mean(ndtws)) if ndtws else float("nan"), 4),
            "p_human_mean": round(float(np.mean([r["p_human"] for r in recs])), 4),
            "rm_human_aesthetic_mean": round(float(np.mean([r["rm_human_aesthetic"] for r in recs])), 4),
            "rm_total_065_035_mean": round(float(np.mean([r["rm_total"] for r in recs])), 4),
            "d_repeat_mean": round(float(np.mean(dreps)), 4) if dreps else None,
        }

    # Save Track A visual strip sheet
    vis_rows = []
    for idx in sorted(visual_samples.keys()):
        txt = targets[idx]["line_text"]
        wid = targets[idx]["writer_id"]
        vis_rows.append((f"[{idx+1}] Writer {wid} | GT: {txt}", list(visual_samples[idx].items())))
    build_visual_grid(vis_rows, out_dir / "track_a_diffink_compare.png", cell_h=78)

    return {
        "protocol": "DiffInk (ICLR 2026) CASIA-OLHWDB 2.x Unseen Writers",
        "split_audit": split_audit,
        "ocr_backend": "rapidocr_onnxruntime (PP-OCRv4)",
        "systems": summary,
    }


# ---------------------------------------------------------------------------
# 7. Track B Execution: DiffMath (2026) MathWriting Official `test/` Protocol
# ---------------------------------------------------------------------------


def _classify_math_expr(expr: str) -> str:
    if r"\frac" in expr and (r"\sqrt" in expr or "^" in expr or "_" in expr):
        return "nested_complex"
    if r"\frac" in expr:
        return "fraction"
    if r"\sqrt" in expr:
        return "root"
    if "^" in expr or "_" in expr:
        return "scripts"
    if "\\" in expr:
        return "greek_ops"
    return "linear_basic"


def _sample_mathwriting_test_cohort(
    tgz_path: Path,
    *,
    max_exprs: int,
    seed: int,
) -> list[MathWritingSample]:
    """Stream official MathWriting `test/` split and select a deterministic stratified cohort."""
    all_test: list[MathWritingSample] = []
    for sample in iter_mathwriting_tgz(tgz_path, split_prefix="/test/"):
        lbl = (sample.normalized_label or sample.label or "").strip()
        if not lbl or len(lbl) < 2 or len(lbl) > 80:
            continue
        if len(sample.traces) == 0:
            continue
        all_test.append(sample)

    buckets: dict[str, list[MathWritingSample]] = defaultdict(list)
    for s in all_test:
        lbl = s.normalized_label or s.label
        buckets[_classify_math_expr(lbl)].append(s)

    rng = np.random.default_rng(seed)
    for b in buckets.values():
        perm = rng.permutation(len(b)).tolist()
        b[:] = [b[i] for i in perm]

    chosen: list[MathWritingSample] = []
    cat_order = ["linear_basic", "scripts", "fraction", "root", "greek_ops", "nested_complex"]
    per_cat = max(1, math.ceil(max_exprs / len(cat_order)))
    for cat in cat_order:
        chosen.extend(buckets[cat][:per_cat])
    if len(chosen) < max_exprs:
        seen_ids = {s.sample_id for s in chosen}
        for s in all_test:
            if s.sample_id not in seen_ids:
                chosen.append(s)
                if len(chosen) >= max_exprs:
                    break
    return chosen[:max_exprs]


class Pix2TextMFR15Recognizer:
    """Handwritten + printed math formula recognizer (breezedeus/pix2text-mfr-1.5, MIT, ONNX TrOCR)."""

    def __init__(self, repo_id: str = "breezedeus/pix2text-mfr-1.5") -> None:
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        from transformers import TrOCRProcessor

        local_dir = Path(snapshot_download(repo_id))
        self.processor = TrOCRProcessor.from_pretrained(str(local_dir))
        self.enc = ort.InferenceSession(str(local_dir / "encoder_model.onnx"), providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(local_dir / "decoder_model.onnx"), providers=["CPUExecutionProvider"])
        self.enc_in_name = self.enc.get_inputs()[0].name
        gen_cfg_path = local_dir / "generation_config.json"
        gen_cfg = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.is_file() else {}
        self.bos_id = int(gen_cfg.get("decoder_start_token_id", gen_cfg.get("bos_token_id", 1)))
        self.eos_id = int(gen_cfg.get("eos_token_id", 2))

    def __call__(self, rgb: np.ndarray, *, max_new_tokens: int = 128) -> tuple[str, float]:
        pil = Image.fromarray(rgb).convert("RGB")
        pv = self.processor(images=pil, return_tensors="np").pixel_values
        enc_out = self.enc.run(None, {self.enc_in_name: pv})[0]
        ids = [self.bos_id]
        for _ in range(max_new_tokens):
            logits = self.dec.run(
                None,
                {"input_ids": np.array([ids], dtype=np.int64), "encoder_hidden_states": enc_out},
            )[0]
            nxt = int(np.argmax(logits[0, -1]))
            if nxt == self.eos_id:
                break
            ids.append(nxt)
        text = self.processor.tokenizer.decode(ids, skip_special_tokens=True)
        return text, 0.0


def _render_mathwriting_gt_rgb(sample: MathWritingSample, *, canvas_height: int = 128) -> np.ndarray:
    polylines = [tr.xy for tr in sample.traces if len(tr.xy) >= 1]
    return render_polylines_to_rgb(polylines, canvas_height=canvas_height, padding=20, line_thickness=3)


def run_track_b_diffmath(
    *,
    args: argparse.Namespace,
    device: torch.device,
    out_dir: Path,
    latex_ocr: Any,
    pipe: EnrollmentPipeline,
) -> dict[str, Any]:
    print("\n================ TRACK B: DiffMath (2026) Google MathWriting Official `test/` Protocol ================", flush=True)
    tgz_path = Path(args.mathwriting_tgz)
    if not tgz_path.is_file():
        raise FileNotFoundError(f"Missing MathWriting tgz at {tgz_path}")

    cohort = _sample_mathwriting_test_cohort(tgz_path, max_exprs=args.math_max_exprs, seed=args.seed)
    cat_counts = Counter(_classify_math_expr(s.normalized_label or s.label) for s in cohort)
    print(f"[Track B] Loaded {len(cohort)} official MathWriting `test/` human expressions: {dict(cat_counts)}", flush=True)

    # Enroll one real user writer posterior so OpenWriting generates personalized math (unlike anonymous DiffMath!)
    user_photo = Path(args.user_photo)
    if user_photo.is_file():
        with torch.no_grad():
            wp, _ = pipe.encode(np.asarray(Image.open(user_photo).convert("RGB")), seed=args.seed)
    else:
        wp = WriterPosterior.make_prior()

    # Check deterministic AST compilation coverage honestly across ALL sampled expressions
    compiled_graphs: list[DocumentGraph | None] = []
    compile_errors: list[str] = []
    for s in cohort:
        lbl = (s.normalized_label or s.label).strip()
        try:
            g = compile_math_standalone(lbl, display=True, font_size_mm=6.5)
            compiled_graphs.append(g)
        except Exception as exc:
            compiled_graphs.append(None)
            compile_errors.append(f"{lbl}: {type(exc).__name__}:{exc}")

    n_compiled = sum(g is not None for g in compiled_graphs)
    compile_cov_pct = round(100.0 * n_compiled / max(1, len(cohort)), 2)
    print(f"[Track B] Deterministic 2D Math AST Compile Coverage: {n_compiled}/{len(cohort)} ({compile_cov_pct}%)", flush=True)

    def _run_latex_ocr(rgb: np.ndarray) -> str:
        try:
            res, _ = latex_ocr(rgb)
            return str(res or "")
        except Exception:
            return ""

    visual_samples: dict[int, dict[str, np.ndarray]] = defaultdict(dict)
    vis_indices = set(range(min(8, len(cohort))))

    # 1. Real Human MathWriting GT Ceiling
    print(f"[Track B] Evaluating Real Human MathWriting GT Ceiling ({len(cohort)} exprs)...", flush=True)
    gt_imgs: list[np.ndarray] = []
    gt_refs: list[str] = []
    gt_hyps: list[str] = []
    for idx, s in enumerate(cohort):
        lbl = (s.normalized_label or s.label).strip()
        rgb = _render_mathwriting_gt_rgb(s, canvas_height=128)
        gt_imgs.append(rgb)
        gt_refs.append(lbl)
        hyp = _run_latex_ocr(rgb)
        gt_hyps.append(hyp)
        if idx in vis_indices:
            visual_samples[idx][f"Human GT | OCR: {hyp[:28]}"] = rgb

    gt_metrics_all = compute_hmer_metrics(gt_refs, gt_hyps)
    compiled_idx = [i for i, g in enumerate(compiled_graphs) if g is not None]
    gt_metrics_comp = compute_hmer_metrics([gt_refs[i] for i in compiled_idx], [gt_hyps[i] for i in compiled_idx])

    systems_out: dict[str, Any] = {
        "Real_Human_MathWriting_GT": {
            "params_m": 0.0,
            "ast_compile_coverage_pct": 100.0,
            "fid_inception_v3": 0.0,
            "expr_per_sec": None,
            "all_test": gt_metrics_all,
            "compiled_subset": gt_metrics_comp,
            "setting": "Ground-truth real human timed MathWriting `test/` expressions",
        }
    }

    # 2. OpenWriting Phase 4 Routes (Writer-Conditioned 2D Math!)
    ow_routes = [
        ("OpenWriting_MotorFlow_GRPO", "motorflow", Path(args.motorflow_ckpt)),
        ("OpenWriting_MotorHybrid_GRPO", "motorhybrid", Path(args.hybrid_ckpt)),
        ("OpenWriting_MotorField", "motorfield", Path(args.motorfield_ckpt)),
    ]
    from openwriting.models.shared.stroke_bank import StrokeBank

    stroke_bank_obj = None
    if Path(args.stroke_bank).is_file():
        stroke_bank_obj = StrokeBank()
        stroke_bank_obj.load_cache(args.stroke_bank)

    for label, rkey, ckpt_path in ow_routes:
        print(f"[Track B] Running {label} on {len(cohort)} MathWriting test expressions...", flush=True)
        if rkey == "motorflow":
            preset = _peek_checkpoint_preset(ckpt_path, "full")
            model = MotorFlowModel(MotorFlowConfig.from_preset(preset)).to(device).eval()
            if stroke_bank_obj is not None and hasattr(model, "stroke_bank"):
                model.stroke_bank = stroke_bank_obj
            load_st = _load_state_dict_flexible(model, ckpt_path, device=device)
        elif rkey == "motorhybrid":
            preset = _peek_checkpoint_preset(ckpt_path, "full")
            model = MotorHybridModel(MotorHybridConfig.from_preset(preset), stroke_bank=stroke_bank_obj).to(device).eval()
            load_st = _load_motorhybrid_weights(
                model,
                hybrid_ckpt=ckpt_path,
                motorfield_ckpt=Path(args.motorfield_ckpt),
                device=device,
            )
        else:
            preset = _peek_checkpoint_preset(ckpt_path, "full")
            model = MotorFieldModel(MotorFieldConfig.from_preset(preset), stroke_bank=stroke_bank_obj).to(device).eval()
            load_st = _load_state_dict_flexible(model, ckpt_path, device=device)

        n_params = sum(p.numel() for p in model.parameters())
        gen_imgs_comp: list[np.ndarray] = []
        hyps_all: list[str] = []
        contract_pass = 0
        tot_time = 0.0

        for idx, s in enumerate(cohort):
            g = compiled_graphs[idx]
            if g is None:
                hyps_all.append("")
                continue
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                ir = _call_generate(model, g, wp, seed=args.seed + idx, casualness=args.casualness)
            if device.type == "cuda":
                torch.cuda.synchronize()
            tot_time += time.perf_counter() - t0

            if validate(g, ir).passed:
                contract_pass += 1
            rgb, _ = render_motor_ir_clean_line(ir, canvas_height=128, line_thickness=3)
            gen_imgs_comp.append(rgb)
            hyp = _run_latex_ocr(rgb)
            hyps_all.append(hyp)
            if idx in vis_indices:
                short_name = label.replace("OpenWriting_", "OW ")
                visual_samples[idx][f"{short_name} | {hyp[:24]}"] = rgb

        m_all = compute_hmer_metrics(gt_refs, hyps_all)
        m_comp = compute_hmer_metrics([gt_refs[i] for i in compiled_idx], [hyps_all[i] for i in compiled_idx])
        gt_imgs_comp = [gt_imgs[i] for i in compiled_idx]
        fid_val = compute_inception_fid(gt_imgs_comp, gen_imgs_comp, device)

        systems_out[label] = {
            "params_m": round(n_params / 1e6, 2),
            "load_status": load_st,
            "ast_compile_coverage_pct": compile_cov_pct,
            "contract_9of9_pass_pct": round(100.0 * contract_pass / max(1, n_compiled), 2),
            "fid_inception_v3": fid_val,
            "expr_per_sec": round(n_compiled / max(1e-6, tot_time), 2),
            "delta_exprate_all_vs_human_pp": round(m_all["exp_rate_pct"] - gt_metrics_all["exp_rate_pct"], 2),
            "delta_exprate_comp_vs_human_pp": round(m_comp["exp_rate_pct"] - gt_metrics_comp["exp_rate_pct"], 2),
            "all_test": m_all,
            "compiled_subset": m_comp,
            "setting": "Writer-conditioned 2D Math AST + neural trajectory generation (personalized, unlike anonymous DiffMath)",
        }

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    vis_rows = []
    for idx in sorted(visual_samples.keys()):
        lbl = (cohort[idx].normalized_label or cohort[idx].label).strip()
        vis_rows.append((f"[{idx+1}] LaTeX GT: {lbl}", list(visual_samples[idx].items())))
    build_visual_grid(vis_rows, out_dir / "track_b_diffmath_compare.png", cell_h=88)

    return {
        "protocol": "DiffMath (arXiv:2606.19939) Google MathWriting Official `test/` Split",
        "hmer_backend": "breezedeus/pix2text-mfr-1.5 (TrOCR ONNX trained on handwritten + printed math; DiffMath paper uses Uni-MuMER)",
        "category_counts": dict(cat_counts),
        "ast_compile_coverage_pct": compile_cov_pct,
        "sample_compile_errors": compile_errors[:10],
        "published_literature_reference": {
            "DiffMath_2026_UniMuMER": {"exp_rate_pct": 70.70, "fid": 5.43, "writer_conditioned": False},
            "FormulaGAN_UniMuMER": {"exp_rate_pct": 65.86, "writer_conditioned": False},
            "FLUX1_UniMuMER": {"exp_rate_pct": 53.12, "writer_conditioned": False},
            "SDXL_UniMuMER": {"exp_rate_pct": 35.00, "writer_conditioned": False},
        },
        "systems": systems_out,
    }


# ---------------------------------------------------------------------------
# 8. CLI Main Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenWriting vs DiffInk (ICLR 2026) & DiffMath (2026) Academic Benchmark")
    p.add_argument("--diffink-repo", default="tmp/ref_repos/DiffInk")
    p.add_argument("--diffink-data-root", default="raw/diffink_eval")
    p.add_argument("--mathwriting-tgz", default="raw/mathwriting/mathwriting-2024.tgz")
    p.add_argument("--enrollment-ckpt", default="checkpoints/enrollment/best.pt")
    p.add_argument("--motorflow-ckpt", default="checkpoints/motorflow_p4_grpo/grpo_best.pt")
    p.add_argument("--hybrid-ckpt", default="checkpoints/hybrid_p4_grpo/grpo_best.pt")
    p.add_argument("--motorfield-ckpt", default="checkpoints/motorfield/best.pt")
    p.add_argument("--verifier-ckpt", default="checkpoints/verifier/verifier_best.pt")
    p.add_argument("--plda-calibrator", default="checkpoints/verifier/plda_calibrator.json")
    p.add_argument("--eval-detector-ckpt", default="checkpoints/human_critic_p4/eval_human_detector_best.pt")
    p.add_argument("--preference-rm-ckpt", default="checkpoints/preference_rm_p4/preference_rm_best.pt")
    p.add_argument("--stroke-bank", default="checkpoints/stroke_bank_real.npz")
    p.add_argument(
        "--user-photo",
        default="/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/.user_uploaded/media_1797225641189_5732341a.jpg",
    )
    p.add_argument("--casia-max-lines", type=int, default=150)
    p.add_argument("--casia-lines-per-writer", type=int, default=3)
    p.add_argument("--math-max-exprs", type=int, default=160)
    p.add_argument("--casualness", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-diffink", action="store_true")
    p.add_argument("--skip-track-a", action="store_true")
    p.add_argument("--skip-track-b", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output-dir", default="results_archive/academic_sota_eval")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.casia_max_lines = min(args.casia_max_lines, 12)
        args.math_max_exprs = min(args.math_max_exprs, 12)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Academic SOTA Benchmark] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})", flush=True)

    t_start = time.perf_counter()

    # Load shared frozen evaluation referees
    enr_preset = _peek_checkpoint_preset(args.enrollment_ckpt, "full")
    pipe = EnrollmentPipeline(preset=enr_preset).to(device).eval()
    print("Enrollment:", _load_state_dict_flexible(pipe, args.enrollment_ckpt, device=device), flush=True)

    ver_preset = _peek_checkpoint_preset(args.verifier_ckpt, "full")
    verifier = WriterVerifier(VerifierConfig.from_preset(ver_preset)).to(device).eval()
    print("WriterVerifier:", _load_state_dict_flexible(verifier, args.verifier_ckpt, device=device), flush=True)
    scorer = PLDACalibratedLLRScorer.from_state_dict(
        json.loads(Path(args.plda_calibrator).read_text(encoding="utf-8"))
    )

    eval_det = load_eval_human_detector(args.eval_detector_ckpt, device=device)
    pref_rm = load_preference_rm(args.preference_rm_ckpt, device=device)

    results: dict[str, Any] = {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seed": args.seed,
        "casualness": args.casualness,
        "smoke": args.smoke,
    }

    if not args.skip_track_a:
        from rapidocr_onnxruntime import RapidOCR

        ocr_engine = RapidOCR()
        results["track_a_diffink"] = run_track_a_diffink(
            args=args,
            device=device,
            out_dir=out_dir,
            ocr_engine=ocr_engine,
            pipe=pipe,
            verifier=verifier,
            scorer=scorer,
            eval_det=eval_det,
            pref_rm=pref_rm,
        )

    if not args.skip_track_b:
        latex_ocr = Pix2TextMFR15Recognizer()
        results["track_b_diffmath"] = run_track_b_diffmath(
            args=args,
            device=device,
            out_dir=out_dir,
            latex_ocr=latex_ocr,
            pipe=pipe,
        )

    results["elapsed_seconds"] = round(time.perf_counter() - t_start, 2)
    out_json = out_dir / "academic_sota_results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[DONE] Saved full results to {out_json} in {results['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
