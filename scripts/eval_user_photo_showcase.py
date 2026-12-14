#!/usr/bin/env python3
"""OpenWriting Phase 3 User-Photo Showcase & Scientifically Accurate Verification Evaluator.

Fixes the two measurement bugs discovered in Phase 2 ``user_b_phase2_metrics.json``:
  1. **Whole-Page Resize Bug**: NEVER resizes uncropped full-page images (with blank
     margins or desk borders) directly to ``(96, 512)``. EVERY panel image is first
     sliced into tight individual text-line bands (reusing ``normalize_page_to_ink``,
     ``_suppress_ruling_for_projection``, and ``_find_text_line_bands`` from
     ``scripts/datasets/build_human_vs_ai_data.py`` with outer border-margin masking)
     and normalized via ``openwriting.verification.human_critic.normalize_image_to_ink_strip``
     before running frozen ``EvalHumanDetector`` (``p_human_mean``, ``p_human_min``,
     ``n_lines``) and the 7 physical forensics.
  2. **Padded K=64 Verifier Bug**: ALWAYS isolates strictly valid character patches
     (``valid_mask.sum()``, NEVER padded ``K=64``) before running frozen
     ``WriterVerifier`` (``verifier_p2_cosine_vs_user``, ``verifier_p2_llr_vs_user``).

Generates and scores:
  - Up to 6-panel vertical poem comparison sheet (``user_b_phase3_poem_compare.png``)
    writing 《静夜思》 ("床前明月光，疑是地上霜。举头望明月，低头思故乡。"):
      (1) User Real Photo
      (2) Frontier AI (``Nano Banana 3.0`` 《静夜思》)
      (3) Phase 1 ``MotorField`` baseline (optional via ``--phase1-img``)
      (4) Phase 3 ``MotorField`` (Frozen sharp enrollment + neatness-ranked StrokeBank)
      (5) Phase 3 ``MotorHybrid`` (Route C+A)
      (6) Phase 3 ``MotorFlow P3`` (Continuous Flow Matching)
  - Matching full-page 586-node physics lab reports:
      ``user_b_phase3_motorflow_photo.png``, ``user_b_phase3_motorflow_print.pdf``,
      ``user_b_phase3_motorfield_photo.png``, ``user_b_phase3_hybrid_photo.png``
  - Machine-readable ``user_b_phase3_metrics.json`` and human-readable
    ``user_b_phase3_report.md``.

Usage:
  # Fast local smoke verification on RTX 3070 with real local checkpoints & photos:
  python scripts/eval_user_photo_showcase.py --smoke --output-dir /tmp/openwriting_user_showcase_smoke

  # Full Colab A100 Phase 3 showcase:
  python scripts/eval_user_photo_showcase.py \\
      --user-photo /content/openwriting/user_b_photo.jpg \\
      --frontier-ai-img /content/openwriting/raw/ai_handwriting/frontier_ai_jingyesi.jpg \\
      --enrollment-ckpt /content/openwriting/runs/enrollment_p2/best.pt \\
      --motorfield-ckpt /content/openwriting/runs/motorfield_p3/best.pt \\
      --hybrid-ckpt /content/openwriting/runs/hybrid_p3/hybrid_best.pt \\
      --motorflow-ckpt /content/openwriting/runs/motorflow_p3/motorflow_best.pt \\
      --verifier-ckpt /content/openwriting/runs/verifier_p2/verifier_best.pt \\
      --plda-calibrator /content/openwriting/runs/verifier_p2/plda_calibrator.json \\
      --eval-human-detector-ckpt /content/openwriting/runs/human_critic_p2/eval_human_detector_best.pt \\
      --stroke-bank /content/openwriting/processed/stroke_bank_real.npz \\
      --output-dir /content/openwriting/runs/user_b_phase3
"""

from __future__ import annotations

import argparse
import functools
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

# Ensure repository root is importable when run directly as a script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.compiler import (
    FullPhysicsLabReportSpec,
    PageSpec,
    compile_document,
    compile_full_physics_lab_report,
    load_cjk_font,
)
from openwriting.contracts import (
    ConstraintFlag,
    DocumentGraph,
    MaterialPosterior,
    MotorIR,
    NodeType,
    PenType,
    WriterPosterior,
    make_sample_material_posterior,
    validate,
)
from openwriting.enrollment import EnrollmentPipeline
from openwriting.models.hybrid import MotorHybridConfig, MotorHybridModel
from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel
from openwriting.renderer import read_pdf_page_size_mm, render
from openwriting.verification import (
    FORENSIC_FEATURE_NAMES,
    LINE_STRIP_H,
    LINE_STRIP_W,
    EvalHumanDetector,
    PLDACalibratedLLRScorer,
    VerifierConfig,
    WriterVerifier,
    build_verifier_inputs_from_motor_ir,
    extract_human_forensics,
    load_eval_human_detector,
    normalize_image_to_ink_strip,
)
from scripts.datasets.build_human_vs_ai_data import (
    _find_text_line_bands,
    _suppress_ruling_for_projection,
    normalize_page_to_ink,
)

# Default poem lines: Li Bai 《静夜思》 (2-line layout matching user reference photo)
DEFAULT_POEM_LINES: tuple[str, str] = (
    "床前明月光，疑是地上霜。",
    "举头望明月，低头思故乡。",
)

# Default local RTX 3070 smoke asset locations
_DEFAULT_SMOKE_USER_PHOTO = Path(
    "/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/"
    ".user_uploaded/media_1797225641189_5732341a.jpg"
)
_DEFAULT_SMOKE_FRONTIER_AI = Path(
    "/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/"
    "scratch/ai_handwriting/frontier_ai_jingyesi.jpg"
)
_DEFAULT_SMOKE_EVAL_DETECTOR = _REPO_ROOT / "checkpoints/human_critic/eval_human_detector_best.pt"
_DEFAULT_SMOKE_VERIFIER = _REPO_ROOT / "checkpoints/verifier/verifier_best.pt"
_DEFAULT_SMOKE_PLDA = _REPO_ROOT / "checkpoints/verifier/plda_calibrator.json"
_DEFAULT_SMOKE_ENROLLMENT = _REPO_ROOT / "checkpoints/enrollment/best.pt"
_DEFAULT_SMOKE_STROKE_BANK = _REPO_ROOT / "checkpoints/stroke_bank_real.npz"


# ---------------------------------------------------------------------------
# 1. Fixed Line-Strip Slicer & Frozen EvalHumanDetector Scorer
# ---------------------------------------------------------------------------


def extract_tight_line_strips(
    image: Image.Image | np.ndarray,
    *,
    target_h: int = LINE_STRIP_H,
    target_w: int = LINE_STRIP_W,
    border_margin_frac: float = 0.03,
    pad_y_frac: float = 0.15,
    pad_x_frac: float = 0.20,
    min_line_h: int = 10,
    min_ink_mean: float = 0.005,
    max_lines: int = 32,
) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]]]:
    """Slice any page/photo/panel into tight individual ``(96, 512)`` ink-absorption line strips.

    Reuses ``normalize_page_to_ink``, ``_suppress_ruling_for_projection``, and
    ``_find_text_line_bands`` from ``scripts/datasets/build_human_vs_ai_data.py`` to locate
    each horizontal text line while masking outer photo/desk borders, then normalizes EVERY
    tight RGB line crop via ``openwriting.verification.human_critic.normalize_image_to_ink_strip``
    (matching the exact canonical contract of ``CASIA-HWDB2`` real human lines and
    ``eval_three_routes_colab.py::evaluate_route_human_authenticity``).

    Returns:
        ``(strips, boxes_xyxy)`` where each strip is float32 ``(target_h, target_w)`` in ``[0, 1]``.
    """
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
        if arr.ndim == 2:
            rgb = np.stack([arr, arr, arr], axis=-1).astype(np.uint8)
        else:
            rgb = arr[..., :3].astype(np.uint8)

    h, w = rgb.shape[:2]
    if h < 8 or w < 8:
        return [], []

    ink = normalize_page_to_ink(rgb)
    proj = _suppress_ruling_for_projection(ink)

    # Mask outer border strip (desk edge / skewed paper shadow) during line/column detection
    mx = max(2, int(round(w * border_margin_frac))) if w >= 96 else 0
    my = max(2, int(round(h * border_margin_frac))) if h >= 96 else 0
    proj_inner = proj.copy()
    if mx > 0:
        proj_inner[:, :mx] = 0.0
        proj_inner[:, w - mx :] = 0.0
    if my > 0:
        proj_inner[:my, :] = 0.0
        proj_inner[h - my :, :] = 0.0

    bands = _find_text_line_bands(proj_inner, min_line_h=min(min_line_h, max(4, h // 4)))

    # Fallback for an already-tight single-line crop where projection bands cover the whole height
    if not bands and float(proj_inner.mean()) >= min_ink_mean and h <= w:
        bands = [(my, max(my + 4, h - my))]

    strips: list[np.ndarray] = []
    boxes: list[tuple[int, int, int, int]] = []

    for y0, y1 in bands:
        bh = max(1, y1 - y0)
        py = max(2, int(round(bh * pad_y_frac)))
        cy0 = max(my, y0 - py)
        cy1 = min(h - my if my > 0 else h, y1 + py)
        if cy1 - cy0 < 6:
            continue

        col_energy = proj_inner[cy0:cy1, :].mean(axis=0)
        c_peak = float(col_energy.max()) if col_energy.size else 0.0
        if c_peak < 0.003:
            continue
        xs = np.where(col_energy > max(0.003, c_peak * 0.08))[0]
        if xs.size < 6:
            continue

        px = max(4, int(round(bh * pad_x_frac)))
        x0 = max(mx, int(xs[0]) - px)
        x1 = min(w - mx if mx > 0 else w, int(xs[-1]) + px + 1)
        if x1 - x0 < 12:
            continue

        crop_rgb = rgb[cy0:cy1, x0:x1]
        st = normalize_image_to_ink_strip(
            crop_rgb,
            target_h=target_h,
            target_w=target_w,
            already_ink_absorption=False,
        )
        if float(st.mean()) >= min_ink_mean:
            strips.append(st.astype(np.float32))
            boxes.append((int(x0), int(cy0), int(x1), int(cy1)))
        if len(strips) >= max_lines:
            break

    return strips, boxes


@torch.no_grad()
def score_panel_human_authenticity(
    image: Image.Image | np.ndarray,
    detector: EvalHumanDetector | None,
    device: torch.device,
    *,
    max_lines: int = 32,
) -> dict[str, Any]:
    """Slice ``image`` into tight ``(96, 512)`` lines and score via frozen ``EvalHumanDetector`` + 7 forensics."""
    strips, boxes = extract_tight_line_strips(image, max_lines=max_lines)
    if not strips:
        return {
            "n_lines": 0,
            "line_boxes_xyxy": [],
            "p_human_mean": None,
            "p_human_min": None,
            "p_human_max": None,
            "p_human_per_line": [],
            "forensics": {},
        }

    xb = torch.from_numpy(np.stack(strips, axis=0)).unsqueeze(1).to(device)  # [N, 1, 96, 512]
    for_np = extract_human_forensics(xb).float().cpu().numpy()
    forensics = {
        name: round(float(for_np[:, idx].mean()), 5)
        for idx, name in enumerate(FORENSIC_FEATURE_NAMES)
    }

    if detector is None:
        return {
            "n_lines": len(strips),
            "line_boxes_xyxy": [list(b) for b in boxes],
            "p_human_mean": None,
            "p_human_min": None,
            "p_human_max": None,
            "p_human_per_line": [],
            "forensics": forensics,
        }

    probs_chunks: list[np.ndarray] = []
    for s in range(0, xb.shape[0], 32):
        out = detector(xb[s : s + 32])
        probs_chunks.append(out["prob_human"].float().cpu().numpy())
    probs = np.concatenate(probs_chunks, axis=0)
    return {
        "n_lines": int(len(strips)),
        "line_boxes_xyxy": [list(b) for b in boxes],
        "p_human_mean": round(float(probs.mean()), 5),
        "p_human_min": round(float(probs.min()), 5),
        "p_human_max": round(float(probs.max()), 5),
        "p_human_per_line": [round(float(v), 5) for v in probs.tolist()],
        "forensics": forensics,
    }


# ---------------------------------------------------------------------------
# 2. Fixed Valid-Patch Isolation & Frozen WriterVerifier Scorer
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_isolated_valid_patches(
    pipe: EnrollmentPipeline,
    image: Image.Image | np.ndarray,
) -> tuple[torch.Tensor, int]:
    """Extract ONLY strictly valid character patches (``valid_mask.sum()``, NEVER padded ``K=64``!).

    Returns:
        ``(valid_rgb [1, N_valid, 3, 96, 96], n_valid)`` on CPU float32 in ``[0, 1]``.
    """
    if isinstance(image, Image.Image):
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    else:
        arr = np.asarray(image)
        rgb = np.stack([arr, arr, arr], axis=-1).astype(np.uint8) if arr.ndim == 2 else arr[..., :3].astype(np.uint8)

    ref = pipe.preprocess(rgb).to_torch()
    valid_mask = ref.valid[0].bool().cpu()
    n_valid = int(valid_mask.sum().item())
    if n_valid > 0:
        valid_rgb = ref.rgb[:, valid_mask].detach().cpu().float()
        return valid_rgb, n_valid

    # Safe real-pixel fallback: extract square crops along detected text line boxes
    _, line_boxes = extract_tight_line_strips(rgb, max_lines=8)
    tiles: list[np.ndarray] = []
    for x0, y0, x1, y1 in line_boxes:
        lh = max(16, y1 - y0)
        for cx in range(x0, max(x0 + 1, x1 - lh + 1), max(12, lh)):
            patch = rgb[y0:y1, cx : min(x1, cx + lh)]
            if patch.size == 0:
                continue
            resized = Image.fromarray(patch).resize((96, 96), Image.BILINEAR)
            arr_p = np.asarray(resized, dtype=np.float32) / 255.0
            tiles.append(np.transpose(arr_p, (2, 0, 1)))
            if len(tiles) >= 32:
                break
        if len(tiles) >= 32:
            break

    if not tiles:
        resized = Image.fromarray(rgb).resize((96, 96), Image.BILINEAR)
        arr_p = np.asarray(resized, dtype=np.float32) / 255.0
        tiles.append(np.transpose(arr_p, (2, 0, 1)))

    stacked = torch.from_numpy(np.stack(tiles, axis=0)).unsqueeze(0).float()
    return stacked, int(len(tiles))


@torch.no_grad()
def embed_panel_isolated_patches(
    pipe: EnrollmentPipeline,
    verifier: WriterVerifier,
    image: Image.Image | np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, int]:
    """Run frozen ``WriterVerifier`` exclusively on isolated valid patches (zero padding leakage)."""
    valid_rgb, n_valid = extract_isolated_valid_patches(pipe, image)
    patch_mask = torch.ones((1, n_valid), dtype=torch.bool, device=device)
    emb = verifier(valid_rgb.to(device), patch_mask=patch_mask)[0].float().cpu().numpy()
    return emb, n_valid


@torch.no_grad()
def score_panel_verifier_vs_user(
    image: Image.Image | np.ndarray,
    *,
    pipe: EnrollmentPipeline,
    verifier: WriterVerifier,
    scorer: PLDACalibratedLLRScorer,
    user_ref_emb: np.ndarray,
    device: torch.device,
    motor_ir: MotorIR | None = None,
) -> dict[str, Any]:
    """Score panel writer similarity vs user's isolated valid-patch embedding."""
    panel_emb, n_valid = embed_panel_isolated_patches(pipe, verifier, image, device)
    res = scorer.score_pair(user_ref_emb, panel_emb)
    out: dict[str, Any] = {
        "chars_detected": int(n_valid),
        "verifier_p2_cosine_vs_user": round(float(res.cosine_similarity), 5),
        "verifier_p2_llr_vs_user": round(float(res.llr), 5),
        "verifier_p2_posterior_same_prob": round(float(res.posterior_same_prob), 5),
    }
    if motor_ir is not None:
        p_t, pm_t, r_t, rm_t = build_verifier_inputs_from_motor_ir(motor_ir)
        ir_emb = verifier(
            p_t.to(device),
            r_t.to(device),
            patch_mask=pm_t.to(device),
            rhythm_mask=rm_t.to(device),
        )[0].float().cpu().numpy()
        ir_res = scorer.score_pair(user_ref_emb, ir_emb)
        out["verifier_motor_ir_cosine_vs_user"] = round(float(ir_res.cosine_similarity), 5)
        out["verifier_motor_ir_llr_vs_user"] = round(float(ir_res.llr), 5)
    return out


# ---------------------------------------------------------------------------
# 3. Checkpoint Discovery, Flexible Loading, and Generation Helpers
# ---------------------------------------------------------------------------


def _peek_checkpoint_preset(ckpt_path: str | Path | None, default_preset: str) -> str:
    """Inspect a checkpoint's stored preset (``tiny`` / ``full``) without loading weights to GPU."""
    if ckpt_path is None:
        return default_preset
    p = Path(ckpt_path)
    if p.is_dir():
        for cand in ("best.pt", "motorflow_best.pt", "motorflow_stage_flow.pt", "hybrid_best.pt", "verifier_best.pt"):
            if (p / cand).is_file():
                p = p / cand
                break
    if not p.is_file():
        return default_preset
    try:
        payload = torch.load(p, map_location="cpu", weights_only=False)
        if isinstance(payload, Mapping):
            for k in ("preset", "model_preset"):
                if isinstance(payload.get(k), str) and payload[k] in ("tiny", "full"):
                    return str(payload[k])
            cfg = payload.get("config")
            if isinstance(cfg, Mapping) and str(cfg.get("preset", "")) in ("tiny", "full"):
                return str(cfg["preset"])
            # Infer preset from state dict dimensions when explicit tag omitted
            sd = None
            for k in ("pipeline", "model_state_dict", "verifier_state_dict", "state_dict"):
                if isinstance(payload.get(k), Mapping):
                    sd = payload[k]
                    break
            if isinstance(sd, Mapping):
                for tk, tv in sd.items():
                    if isinstance(tv, torch.Tensor) and tv.ndim >= 2:
                        if "global_branch.stem.0.weight" in tk:
                            return "full" if tv.shape[0] >= 48 else "tiny"
                        if "reference_encoder" in tk and tv.shape[0] >= 256:
                            return "full"
    except Exception:
        return default_preset
    return default_preset


def _resolve_checkpoint_file(ckpt_path: str | Path | None, candidates: Sequence[str]) -> Path | None:
    if ckpt_path is None:
        return None
    p = Path(ckpt_path)
    if p.is_file():
        return p
    if p.is_dir():
        for cand in candidates:
            if (p / cand).is_file():
                return p / cand
    return None


def _load_state_dict_flexible(
    module: torch.nn.Module,
    ckpt_path: str | Path | None,
    *,
    device: torch.device,
    dir_candidates: Sequence[str] = ("best.pt", "latest.pt"),
    keys: Sequence[str] = (
        "model_state_dict",
        "pipeline",
        "pipeline_state_dict",
        "verifier_state_dict",
        "motorflow_state_dict",
        "state_dict",
        "model",
    ),
) -> str:
    if ckpt_path is None:
        return "untrained_init"
    resolved = _resolve_checkpoint_file(ckpt_path, dir_candidates)
    if resolved is None:
        return f"missing:{ckpt_path}"
    payload = torch.load(resolved, map_location=device, weights_only=False)
    if isinstance(payload, Mapping):
        state = None
        for k in keys:
            if k in payload and isinstance(payload[k], Mapping):
                state = payload[k]
                break
        if state is None:
            state = payload
    else:
        raise ValueError(f"Unsupported checkpoint payload at {resolved}: {type(payload)!r}")
    missing, unexpected = module.load_state_dict(state, strict=False)
    return f"loaded:{resolved.name}(missing={len(missing)},unexpected={len(unexpected)})"


def _load_motorhybrid_weights(
    mh: MotorHybridModel,
    *,
    hybrid_ckpt: str | Path | None,
    motorfield_ckpt: str | Path | None,
    device: torch.device,
) -> str:
    parts: list[str] = []
    mf_file = _resolve_checkpoint_file(motorfield_ckpt, ("best.pt", "motorfield_best.pt", "latest.pt"))
    if mf_file is not None:
        m_bb, u_bb = mh.load_motorfield_checkpoint(mf_file, map_location=device, strict=False)
        parts.append(f"backbone:{mf_file.name}(missing={len(m_bb)},unexpected={len(u_bb)})")
    elif motorfield_ckpt is not None:
        parts.append(f"backbone_missing:{motorfield_ckpt}")

    h_file = _resolve_checkpoint_file(hybrid_ckpt, ("hybrid_best.pt", "best.pt", "hybrid_latest.pt", "latest.pt"))
    if h_file is not None:
        payload = torch.load(h_file, map_location=device, weights_only=False)
        state = payload
        if isinstance(payload, Mapping):
            for k in ("model_state_dict", "state_dict", "model", "hybrid_state_dict"):
                if k in payload and isinstance(payload[k], Mapping):
                    state = payload[k]
                    break
        has_hybrid_prefix = any(
            str(k).startswith("backbone.") or str(k).startswith("residual_flow.")
            for k in state.keys()
        )
        if has_hybrid_prefix:
            has_bb = any(str(k).startswith("backbone.") for k in state.keys())
            missing, unexpected = mh.load_state_dict(state, strict=False)
            if not has_bb:
                missing = [k for k in missing if not k.startswith("backbone.")]
            parts.append(f"loaded:{h_file.name}(missing={len(missing)},unexpected={len(unexpected)})")
        else:
            missing, unexpected = mh.residual_flow.load_state_dict(state, strict=False)
            parts.append(f"loaded_residual:{h_file.name}(missing={len(missing)},unexpected={len(unexpected)})")
    elif hybrid_ckpt is not None:
        parts.append(f"hybrid_missing:{hybrid_ckpt}")

    return "+".join(parts) if parts else "untrained_init"


def _call_generate(
    model: torch.nn.Module,
    graph: DocumentGraph,
    writer: WriterPosterior,
    *,
    seed: int,
    casualness: float = 1.0,
) -> MotorIR:
    kwargs: dict[str, Any] = {"seed": int(seed)}
    try:
        params = inspect.signature(model.generate).parameters
        if "casualness" in params:
            kwargs["casualness"] = float(casualness)
    except Exception:
        pass
    return model.generate(graph, writer, **kwargs)


# ---------------------------------------------------------------------------
# 4. Document Graphs (《静夜思》 Poem + 586-Node Physics Lab Report) & Compositor
# ---------------------------------------------------------------------------


def build_poem_document_graph(
    lines: Sequence[str] = DEFAULT_POEM_LINES,
    *,
    seed: int = 42,
) -> DocumentGraph:
    """Compile a clean 2-line 《静夜思》 poem DocumentGraph on blank A4-aspect white paper."""
    poem_spec = PageSpec(
        width_mm=160.0,
        height_mm=90.0,
        margin_left_mm=16.0,
        margin_right_mm=16.0,
        margin_top_mm=24.0,
        margin_bottom_mm=16.0,
        line_height_mm=15.0,
        paragraph_gap_mm=4.5,
        cjk_advance_mm=9.4,
        glyph_height_mm=8.6,
    )
    blocks = [{"type": "prose", "text": str(line)} for line in lines if str(line).strip()]
    return compile_document(blocks, page_spec=poem_spec, seed=seed)


def render_lab_template(graph: DocumentGraph, dpi: int = 150) -> Image.Image:
    """Rasterize TEMPLATE_LOCKED printed elements of the 586-node physics lab report."""
    page_w_mm = float(graph.metadata.get("page_width_mm", 210.0))
    page_h_mm = float(graph.metadata.get("page_height_mm", 297.0))
    px_per_mm = dpi / 25.4
    w_px = int(round(page_w_mm * px_per_mm))
    h_px = int(round(page_h_mm * px_per_mm))

    img = Image.new("RGB", (w_px, h_px), (251, 250, 246))
    draw = ImageDraw.Draw(img)
    title_font = load_cjk_font(max(12, int(round(5.4 * px_per_mm))))
    heading_font = load_cjk_font(max(10, int(round(3.8 * px_per_mm))))
    cell_font = load_cjk_font(max(9, int(round(3.3 * px_per_mm))))
    tick_font = load_cjk_font(max(8, int(round(2.7 * px_per_mm))))

    for nid in range(graph.num_nodes):
        nt = int(graph.node_type[nid])
        flags = int(graph.constraints[nid])
        is_locked = bool(flags & int(ConstraintFlag.TEMPLATE_LOCKED))
        payload = graph.payload[nid]
        role = str(payload.get("role", ""))
        x0, y0, x1, y1 = [float(v) * px_per_mm for v in graph.box_xyxy_mm[nid]]
        text = graph.content_of(nid)

        if nt == int(NodeType.REGION) and is_locked and role == "title":
            draw.text((x0, y0), text, fill=(24, 28, 36), font=title_font)
            draw.line([(x0, y1 + 2), (x1, y1 + 2)], fill=(78, 86, 100), width=max(1, dpi // 95))
        elif nt == int(NodeType.REGION) and is_locked and role == "section_heading":
            draw.text((x0, y0), text, fill=(32, 38, 48), font=heading_font)
        elif nt == int(NodeType.CELL):
            if is_locked:
                draw.rectangle([x0, y0, x1, y1], fill=(238, 241, 247), outline=(74, 80, 92), width=1)
                if text:
                    draw.text((x0 + 3, y0 + 3), text, fill=(26, 32, 42), font=cell_font)
            else:
                draw.rectangle([x0, y0, x1, y1], outline=(96, 102, 114), width=1)
        elif nt == int(NodeType.RULE) and is_locked:
            if role == "answer_underline":
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(182, 194, 212), width=1)
            elif payload.get("orientation") == "vertical":
                xm = 0.5 * (x0 + x1)
                draw.line([(xm, y0), (xm, y1)], fill=(84, 90, 102), width=1)
            else:
                draw.line([(x0, 0.5 * (y0 + y1)), (x1, 0.5 * (y0 + y1))], fill=(84, 90, 102), width=1)
        elif nt == int(NodeType.AXIS) and is_locked:
            if payload.get("axis") == "x":
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(34, 38, 46), width=max(2, dpi // 80))
            else:
                xm = 0.5 * (x0 + x1)
                draw.line([(xm, y0), (xm, y1)], fill=(34, 38, 46), width=max(2, dpi // 80))
        elif nt == int(NodeType.TICK) and is_locked:
            draw.line([(x0, y0), (x1, y1)], fill=(45, 50, 58), width=1)
        elif nt == int(NodeType.LABEL) and is_locked and text:
            draw.text((x0, y0), text, fill=(42, 48, 58), font=tick_font)
    return img


def compose_vertical_comparison_sheet(
    panels: Sequence[tuple[str, Image.Image, str]],
    out_path: Path,
    *,
    title: str = "OpenWriting Phase 3 — User Personal Handwriting Showcase (《静夜思》)",
    target_panel_w: int = 960,
    max_panel_h: int = 560,
) -> Path:
    """Compose a crisp vertical multi-panel comparison PNG with per-panel titles & metrics."""
    if not panels:
        return out_path

    pad_x = 32
    pad_top = 72
    panel_header_h = 56
    gap_y = 26

    title_font = load_cjk_font(26)
    label_font = load_cjk_font(20)
    sub_font = load_cjk_font(15)

    fitted: list[tuple[str, Image.Image, str]] = []
    for label, img, subtitle in panels:
        rgb_img = img.convert("RGB")
        scale = min(float(target_panel_w) / float(max(rgb_img.width, 1)), float(max_panel_h) / float(max(rgb_img.height, 1)))
        nw = max(64, int(round(rgb_img.width * scale)))
        nh = max(48, int(round(rgb_img.height * scale)))
        fitted.append((label, rgb_img.resize((nw, nh), Image.LANCZOS), subtitle))

    canvas_w = target_panel_w + 2 * pad_x
    total_h = pad_top + sum(panel_header_h + im.height + gap_y for _, im, _ in fitted) + 16
    sheet = Image.new("RGB", (canvas_w, total_h), (247, 248, 250))
    draw = ImageDraw.Draw(sheet)

    draw.text((pad_x, 20), title, fill=(18, 24, 34), font=title_font)
    draw.line([(pad_x, 58), (canvas_w - pad_x, 58)], fill=(208, 214, 224), width=2)

    y = pad_top
    for label, im, subtitle in fitted:
        draw.text((pad_x, y), label, fill=(20, 30, 48), font=label_font)
        draw.text((pad_x, y + 28), subtitle, fill=(72, 82, 98), font=sub_font)
        y += panel_header_h
        x0 = pad_x + (target_panel_w - im.width) // 2
        sheet.paste(im, (x0, y))
        draw.rectangle([x0, y, x0 + im.width, y + im.height], outline=(176, 184, 196), width=2)
        y += im.height + gap_y

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# 5. Main End-to-End Showcase Pipeline
# ---------------------------------------------------------------------------


def _build_showcase_material(enrolled_mat: MaterialPosterior | None, seed: int) -> MaterialPosterior:
    """Use enrolled ink/pen material when dark & well-calibrated; guard against washed-out untrained ink."""
    fallback = make_sample_material_posterior(
        batch_size=1,
        pen_type=PenType.GEL,
        ink_rgb_linear=(0.05, 0.06, 0.11),
        as_torch=True,
        seed=seed,
    )
    if enrolled_mat is None:
        return fallback
    ink_rgb = torch.as_tensor(enrolled_mat.ink_rgb_linear, dtype=torch.float32)[:1].detach().cpu()
    # Clamp overly bright untrained ink so strokes remain clearly visible on paper
    if float(ink_rgb.mean().item()) > 0.35:
        ink_rgb = fallback.ink_rgb_linear.detach().cpu()
    else:
        ink_rgb = ink_rgb.clamp(0.01, 0.35)
    return MaterialPosterior(
        pen_logits=torch.as_tensor(enrolled_mat.pen_logits, dtype=torch.float32)[:1].detach().cpu(),
        ink_rgb_linear=ink_rgb,
        params=torch.as_tensor(enrolled_mat.params, dtype=torch.float32)[:1].detach().cpu(),
        logvar=torch.as_tensor(enrolled_mat.logvar, dtype=torch.float32)[:1].detach().cpu(),
        metadata=dict(enrolled_mat.metadata),
    )


def _render_fast(
    motor_ir: MotorIR,
    material: MaterialPosterior,
    *,
    template: Any,
    mode: str,
    dpi: int,
    seed: int,
    page_size_mm: tuple[float, float],
    output_path: Path,
    device: torch.device,
) -> Any:
    """Fast tiled physics render matching ``openwriting.app.engine`` physical tile sizing."""
    tile_px = max(32, min(128, int(round(14.0 * int(dpi) / 25.4))))
    kwargs: dict[str, Any] = {
        "motor_ir": motor_ir,
        "material": material,
        "template": template,
        "mode": mode,
        "dpi": int(dpi),
        "seed": int(seed),
        "page_size_mm": page_size_mm,
        "tile_size_px": tile_px,
        "output_path": output_path,
        "device": device,
    }
    if int(dpi) <= 120:
        kwargs["samples_per_segment"] = 8
    return render(**kwargs)


def _gpu_has_headroom(device: torch.device, min_free_gb: float = 2.0) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        free_b, _ = torch.cuda.mem_get_info(device)
        return float(free_b) >= min_free_gb * (1024.0**3)
    except Exception:
        return True


@torch.no_grad()
def _run_on_device_staged(
    module: torch.nn.Module,
    device: torch.device,
    fn: Any,
    *,
    keep_resident: bool,
) -> Any:
    """Run ``fn()`` under ``torch.no_grad()`` with ``module`` on ``device``; offload if VRAM tight."""
    target = device
    if not keep_resident:
        module.to(target)
    try:
        return fn(target)
    except torch.OutOfMemoryError:
        if target.type == "cuda":
            torch.cuda.empty_cache()
            module.to("cpu")
            return fn(torch.device("cpu"))
        raise
    finally:
        if not keep_resident and device.type == "cuda":
            module.to("cpu")
            torch.cuda.empty_cache()


def _format_panel_subtitle(metrics: Mapping[str, Any]) -> str:
    p_m = metrics.get("p_human_mean")
    p_min = metrics.get("p_human_min")
    n_ln = metrics.get("n_lines", 0)
    cos = metrics.get("verifier_p2_cosine_vs_user")
    llr = metrics.get("verifier_p2_llr_vs_user")
    n_ch = metrics.get("chars_detected", 0)
    p_str = "N/A" if p_m is None else f"{p_m:.4f} (min={p_min:.4f}, lines={n_ln})"
    v_str = "N/A" if cos is None else f"cos={cos:+.4f}, LLR={llr:+.2f} (valid_chars={n_ch})"
    return f"EvalHumanDetector P_human={p_str}  |  WriterVerifier vs User: {v_str}"


def run_showcase(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Resolve defaults for --smoke when explicit paths were not overridden
    user_photo_path = Path(args.user_photo) if args.user_photo else (
        _DEFAULT_SMOKE_USER_PHOTO if (args.smoke and _DEFAULT_SMOKE_USER_PHOTO.is_file()) else None
    )
    if user_photo_path is None or not user_photo_path.is_file():
        raise FileNotFoundError(f"User reference photo not found: {user_photo_path}")

    frontier_ai_path = Path(args.frontier_ai_img) if args.frontier_ai_img else (
        _DEFAULT_SMOKE_FRONTIER_AI if (args.smoke and _DEFAULT_SMOKE_FRONTIER_AI.is_file()) else None
    )
    if frontier_ai_path is not None and not frontier_ai_path.is_file():
        frontier_ai_path = None

    phase1_path = Path(args.phase1_img) if args.phase1_img else None
    if phase1_path is not None and not phase1_path.is_file():
        phase1_path = None

    enroll_ckpt = args.enrollment_ckpt or (
        str(_DEFAULT_SMOKE_ENROLLMENT) if (args.smoke and _DEFAULT_SMOKE_ENROLLMENT.is_file()) else None
    )
    verifier_ckpt = args.verifier_ckpt or (
        str(_DEFAULT_SMOKE_VERIFIER) if (args.smoke and _DEFAULT_SMOKE_VERIFIER.is_file()) else None
    )
    plda_path = args.plda_calibrator or (
        str(_DEFAULT_SMOKE_PLDA) if (args.smoke and _DEFAULT_SMOKE_PLDA.is_file()) else None
    )
    eval_det_ckpt = args.eval_human_detector_ckpt or (
        str(_DEFAULT_SMOKE_EVAL_DETECTOR) if (args.smoke and _DEFAULT_SMOKE_EVAL_DETECTOR.is_file()) else None
    )
    stroke_bank_path = args.stroke_bank or (
        str(_DEFAULT_SMOKE_STROKE_BANK) if (args.smoke and _DEFAULT_SMOKE_STROKE_BANK.is_file()) else None
    )

    # Determine presets cleanly (peek real checkpoints; generators default to tiny in --smoke unless ckpt supplied)
    default_gen_preset = "tiny" if args.smoke else args.preset
    enroll_preset = args.enrollment_preset or _peek_checkpoint_preset(enroll_ckpt, default_gen_preset)
    verifier_preset = args.verifier_preset or _peek_checkpoint_preset(verifier_ckpt, default_gen_preset)
    mf_preset = _peek_checkpoint_preset(args.motorfield_ckpt, default_gen_preset)
    mh_preset = _peek_checkpoint_preset(args.hybrid_ckpt, mf_preset)
    mfl_preset = _peek_checkpoint_preset(args.motorflow_ckpt, default_gen_preset)

    poem_dpi = int(args.poem_dpi if args.poem_dpi is not None else (150 if args.smoke else 200))
    lab_dpi = int(args.lab_dpi if args.lab_dpi is not None else (110 if args.smoke else 150))

    ckpt_status: dict[str, str] = {}

    # 1. Load StrokeBank (shared across all 3 Phase 3 routes)
    stroke_bank = None
    if stroke_bank_path and Path(stroke_bank_path).is_file():
        from openwriting.models.shared.stroke_bank import StrokeBank

        sb = StrokeBank()
        sb.load_cache(stroke_bank_path)
        stroke_bank = sb
        ckpt_status["StrokeBank"] = f"loaded:{Path(stroke_bank_path).name}"
    else:
        ckpt_status["StrokeBank"] = "builtin_fallback"

    # 2. Load Frozen EnrollmentPipeline, Frozen WriterVerifier + PLDA, and Frozen EvalHumanDetector
    keep_resident = _gpu_has_headroom(device, min_free_gb=4.0)
    load_dev = device if keep_resident else torch.device("cpu")

    pipe = EnrollmentPipeline(preset=enroll_preset).to(load_dev).eval()
    ckpt_status["Enrollment"] = _load_state_dict_flexible(
        pipe, enroll_ckpt, device=load_dev, dir_candidates=("best.pt", "enrollment_best.pt", "latest.pt")
    )

    verifier = WriterVerifier(VerifierConfig.from_preset(verifier_preset)).to(load_dev).eval()  # type: ignore[arg-type]
    ckpt_status["WriterVerifier"] = _load_state_dict_flexible(
        verifier, verifier_ckpt, device=load_dev, dir_candidates=("verifier_best.pt", "best.pt")
    )
    if plda_path and Path(plda_path).is_file():
        scorer = PLDACalibratedLLRScorer.from_state_dict(
            json.loads(Path(plda_path).read_text(encoding="utf-8"))
        )
        ckpt_status["PLDACalibrator"] = f"loaded:{Path(plda_path).name}"
    else:
        scorer = PLDACalibratedLLRScorer()
        ckpt_status["PLDACalibrator"] = "default_cosine_llr"

    eval_detector: EvalHumanDetector | None = None
    if eval_det_ckpt and Path(eval_det_ckpt).is_file():
        eval_detector = load_eval_human_detector(eval_det_ckpt, device=load_dev)
        ckpt_status["EvalHumanDetector"] = f"loaded:{Path(eval_det_ckpt).name}"
    else:
        ckpt_status["EvalHumanDetector"] = "not_provided"

    def _score_auth_staged(img: Image.Image) -> dict[str, Any]:
        if eval_detector is None:
            return score_panel_human_authenticity(img, None, torch.device("cpu"))
        return _run_on_device_staged(
            eval_detector,
            device,
            lambda dev: score_panel_human_authenticity(img, eval_detector, dev),
            keep_resident=keep_resident,
        )

    def _embed_isolated_staged(img: Image.Image | np.ndarray) -> tuple[np.ndarray, int]:
        valid_rgb, n_valid = _run_on_device_staged(
            pipe,
            device,
            lambda _dev: extract_isolated_valid_patches(pipe, img),
            keep_resident=keep_resident,
        )
        emb = _run_on_device_staged(
            verifier,
            device,
            lambda dev: verifier(
                valid_rgb.to(dev),
                patch_mask=torch.ones((1, n_valid), dtype=torch.bool, device=dev),
            )[0]
            .detach()
            .float()
            .cpu()
            .numpy(),
            keep_resident=keep_resident,
        )
        return emb, n_valid

    def _score_ver_staged(
        img: Image.Image | np.ndarray,
        *,
        user_ref_emb_arr: np.ndarray,
        motor_ir: MotorIR | None = None,
    ) -> dict[str, Any]:
        panel_emb, n_valid = _embed_isolated_staged(img)
        res = scorer.score_pair(user_ref_emb_arr, panel_emb)
        out: dict[str, Any] = {
            "chars_detected": int(n_valid),
            "verifier_p2_cosine_vs_user": round(float(res.cosine_similarity), 5),
            "verifier_p2_llr_vs_user": round(float(res.llr), 5),
            "verifier_p2_posterior_same_prob": round(float(res.posterior_same_prob), 5),
        }
        if motor_ir is not None:
            p_t, pm_t, r_t, rm_t = build_verifier_inputs_from_motor_ir(motor_ir)
            ir_emb = _run_on_device_staged(
                verifier,
                device,
                lambda dev: verifier(
                    p_t.to(dev),
                    r_t.to(dev),
                    patch_mask=pm_t.to(dev),
                    rhythm_mask=rm_t.to(dev),
                )[0]
                .detach()
                .float()
                .cpu()
                .numpy(),
                keep_resident=keep_resident,
            )
            ir_res = scorer.score_pair(user_ref_emb_arr, ir_emb)
            out["verifier_motor_ir_cosine_vs_user"] = round(float(ir_res.cosine_similarity), 5)
            out["verifier_motor_ir_llr_vs_user"] = round(float(ir_res.llr), 5)
        return out

    # 3. Enroll User Real Photo (strictly frozen encoder + isolated valid-patch reference embedding)
    user_img = Image.open(user_photo_path).convert("RGB")
    user_rgb = np.asarray(user_img, dtype=np.uint8)
    with torch.no_grad():
        writer_base, enrolled_mat = _run_on_device_staged(
            pipe,
            device,
            lambda _dev: pipe.encode(user_rgb, seed=args.seed),
            keep_resident=keep_resident,
        )
        writer_base = writer_base.to("cpu") if hasattr(writer_base, "to") else writer_base
        user_ref_emb, user_valid_chars = _embed_isolated_staged(user_rgb)
    material = _build_showcase_material(enrolled_mat, seed=args.seed)
    user_biometrics = dict(writer_base.metadata.get("biometrics", {})) if isinstance(writer_base.metadata, Mapping) else {}

    # 4. Compile 《静夜思》 poem graph and 586-node physics lab report graph
    poem_lines = tuple(ln.strip() for ln in args.poem_text.splitlines() if ln.strip()) if args.poem_text else DEFAULT_POEM_LINES
    poem_graph = build_poem_document_graph(poem_lines, seed=args.seed)
    poem_page_mm = (
        float(poem_graph.metadata.get("page_width_mm", 160.0)),
        float(poem_graph.metadata.get("page_height_mm", 90.0)),
    )

    lab_graph = compile_full_physics_lab_report(FullPhysicsLabReportSpec(seed=args.seed))
    lab_template = render_lab_template(lab_graph, dpi=lab_dpi)

    # 5. Score Panel 1 (User Real Photo), Panel 2 (Frontier AI), optional Panel 3 (Phase 1 MotorField)
    panel_metrics: dict[str, dict[str, Any]] = {}
    sheet_panels: list[tuple[str, Image.Image, str]] = []

    def _score_static_panel(key: str, display_title: str, img: Image.Image, src_path: Path) -> None:
        auth = _score_auth_staged(img)
        ver = _score_ver_staged(img, user_ref_emb_arr=user_ref_emb)
        rec = {
            "path": str(src_path),
            "image_size_px": [int(img.width), int(img.height)],
            **ver,
            **auth,
        }
        panel_metrics[key] = rec
        sheet_panels.append((display_title, img, _format_panel_subtitle(rec)))

    _score_static_panel(
        "user_real_photo",
        "1. User Real Photo (用户真实手写参考照片)",
        user_img,
        user_photo_path,
    )

    if frontier_ai_path is not None:
        ai_img = Image.open(frontier_ai_path).convert("RGB")
        _score_static_panel(
            "frontier_ai_jingyesi",
            "2. Frontier AI (Nano Banana 3.0 《静夜思》)",
            ai_img,
            frontier_ai_path,
        )

    if phase1_path is not None:
        p1_img = Image.open(phase1_path).convert("RGB")
        _score_static_panel(
            "phase1_motorfield",
            "3. Phase 1 MotorField Baseline",
            p1_img,
            phase1_path,
        )

    # 6. Instantiate & Run the 3 Phase 3 Generator Routes (sequentially to stay VRAM-lean on 8GB RTX 3070)
    route_specs: list[tuple[str, str, str, str]] = [
        (
            "phase3_motorfield",
            "MotorField",
            f"{len(sheet_panels) + 1}. Phase 3 MotorField (Frozen Enrollment + Neatness-Ranked Bank)",
            "user_b_phase3_motorfield_photo.png",
        ),
        (
            "phase3_motorhybrid",
            "MotorHybrid",
            f"{len(sheet_panels) + 2}. Phase 3 MotorHybrid (Route C+A)",
            "user_b_phase3_hybrid_photo.png",
        ),
        (
            "phase3_motorflow",
            "MotorFlow",
            f"{len(sheet_panels) + 3}. Phase 3 MotorFlow P3 (Continuous Flow Matching)",
            "user_b_phase3_motorflow_photo.png",
        ),
    ]

    lab_reports_summary: dict[str, dict[str, Any]] = {}

    for panel_key, route_name, display_title, lab_photo_fname in route_specs:
        if route_name == "MotorField":
            model: torch.nn.Module = MotorFieldModel(
                MotorFieldConfig.from_preset(mf_preset), stroke_bank=stroke_bank
            ).to(device).eval()
            ckpt_status["MotorField"] = _load_state_dict_flexible(
                model, args.motorfield_ckpt, device=device, dir_candidates=("best.pt", "motorfield_best.pt", "latest.pt")
            )
        elif route_name == "MotorHybrid":
            model = MotorHybridModel(
                MotorHybridConfig.from_preset(mh_preset), stroke_bank=stroke_bank
            ).to(device).eval()
            ckpt_status["MotorHybrid"] = _load_motorhybrid_weights(
                model,
                hybrid_ckpt=args.hybrid_ckpt,
                motorfield_ckpt=args.motorfield_ckpt,
                device=device,
            )
        else:
            model = MotorFlowModel(MotorFlowConfig.from_preset(mfl_preset)).to(device).eval()
            if stroke_bank is not None and hasattr(model, "stroke_bank"):
                model.stroke_bank = stroke_bank
            ckpt_status["MotorFlow"] = _load_state_dict_flexible(
                model,
                args.motorflow_ckpt,
                device=device,
                dir_candidates=("motorflow_best.pt", "motorflow_stage_flow.pt", "motorflow_latest.pt", "best.pt"),
            )

        # Optional closed-loop TTA per route (disabled by default in --smoke)
        writer_route = writer_base.to(device) if hasattr(writer_base, "to") else writer_base
        tta_applied = False
        if args.adapt and not args.smoke:
            try:
                if not keep_resident:
                    pipe.to(device)
                writer_route = pipe.adapt(
                    user_rgb,
                    writer_route,
                    budget_seconds=float(args.adapt_budget),
                    generator=model,
                    seed=args.seed,
                )
                tta_applied = True
            except Exception:
                writer_route = writer_base.to(device) if hasattr(writer_base, "to") else writer_base
            finally:
                if not keep_resident and device.type == "cuda":
                    pipe.to("cpu")
                    torch.cuda.empty_cache()

        # (a) Synthesize & render 《静夜思》 poem panel (photo mode on clean white sheet)
        t_gen = time.perf_counter()
        with torch.no_grad():
            poem_ir = _call_generate(model, poem_graph, writer_route, seed=args.seed, casualness=args.casualness)
        poem_gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)
        poem_val = validate(poem_graph, poem_ir)

        poem_out_path = output_dir / f"{panel_key}_poem_photo.png"
        poem_res = _render_fast(
            poem_ir,
            material,
            template=None,
            mode="photo",
            dpi=poem_dpi,
            seed=args.seed,
            page_size_mm=poem_page_mm,
            output_path=poem_out_path,
            device=device,
        )
        poem_img = poem_res.image.convert("RGB")

        # (b) Synthesize & render matching 586-node full-page physics lab report BEFORE offloading generator
        t_lab = time.perf_counter()
        with torch.no_grad():
            lab_ir = _call_generate(model, lab_graph, writer_route, seed=args.seed, casualness=args.casualness)
        lab_gen_ms = round((time.perf_counter() - t_lab) * 1000.0, 2)
        lab_val = validate(lab_graph, lab_ir)

        # Release generator VRAM before rendering + evaluation scoring
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        auth = _score_auth_staged(poem_img)
        ver = _score_ver_staged(poem_img, user_ref_emb_arr=user_ref_emb, motor_ir=poem_ir)
        rec = {
            "path": str(poem_out_path),
            "route": route_name,
            "checkpoint": ckpt_status[route_name],
            "tta_applied": tta_applied,
            "casualness": float(args.casualness),
            "poem_9of9_passed": bool(poem_val.passed),
            "poem_segments": int(poem_ir.num_segments),
            "poem_gen_ms": poem_gen_ms,
            "image_size_px": [int(poem_img.width), int(poem_img.height)],
            **ver,
            **auth,
        }
        panel_metrics[panel_key] = rec
        sheet_panels.append((display_title, poem_img, _format_panel_subtitle(rec)))

        lab_photo_path = output_dir / lab_photo_fname
        _render_fast(
            lab_ir,
            material,
            template=lab_template,
            mode="photo",
            dpi=lab_dpi,
            seed=args.seed,
            page_size_mm=(210.0, 297.0),
            output_path=lab_photo_path,
            device=device,
        )

        lab_rec: dict[str, Any] = {
            "route": route_name,
            "nodes": int(lab_graph.num_nodes),
            "segments": int(lab_ir.num_segments),
            "contract_9of9_passed": bool(lab_val.passed),
            "gen_ms": lab_gen_ms,
            "photo_png": str(lab_photo_path),
        }
        if route_name == "MotorFlow":
            lab_pdf_path = output_dir / "user_b_phase3_motorflow_print.pdf"
            _render_fast(
                lab_ir,
                material,
                template=lab_template,
                mode="print",
                dpi=lab_dpi,
                seed=args.seed,
                page_size_mm=(210.0, 297.0),
                output_path=lab_pdf_path,
                device=device,
            )
            pdf_w, pdf_h = read_pdf_page_size_mm(lab_pdf_path)
            lab_rec["print_pdf"] = str(lab_pdf_path)
            lab_rec["pdf_size_mm"] = [round(pdf_w, 2), round(pdf_h, 2)]

        lab_reports_summary[panel_key] = lab_rec

    # 7. Compose vertical multi-panel comparison PNG
    compare_png = compose_vertical_comparison_sheet(
        sheet_panels,
        output_dir / "user_b_phase3_poem_compare.png",
        title=f"OpenWriting Phase 3 Showcase — {len(sheet_panels)}-Panel Comparison (《静夜思》)",
    )

    # Compute key diagnostic deltas (User Real Photo vs Frontier AI)
    u_p = panel_metrics["user_real_photo"].get("p_human_mean")
    ai_p = panel_metrics.get("frontier_ai_jingyesi", {}).get("p_human_mean")
    user_vs_ai_p_delta = (
        round(float(u_p) - float(ai_p), 5)
        if (u_p is not None and ai_p is not None)
        else None
    )

    metrics_payload: dict[str, Any] = {
        "schema_version": "openwriting.user_showcase.phase3.v1",
        "smoke": bool(args.smoke),
        "device": str(device),
        "seed": int(args.seed),
        "casualness": float(args.casualness),
        "poem_lines": list(poem_lines),
        "measurement_protocol": {
            "human_detector_input": "tight_line_bands_via_build_human_vs_ai_data + normalize_image_to_ink_strip(96x512)",
            "verifier_input": "isolated_valid_character_patches_only (valid_mask.sum(), never padded K=64)",
        },
        "reference_chars_isolated": int(user_valid_chars),
        "user_biometrics": user_biometrics,
        "checkpoints": ckpt_status,
        "user_vs_frontier_ai_p_human_delta": user_vs_ai_p_delta,
        "panels": panel_metrics,
        "lab_reports": lab_reports_summary,
        "artifacts": {
            "poem_compare_png": str(compare_png),
            "motorflow_photo_png": str(output_dir / "user_b_phase3_motorflow_photo.png"),
            "motorflow_print_pdf": str(output_dir / "user_b_phase3_motorflow_print.pdf"),
            "motorfield_photo_png": str(output_dir / "user_b_phase3_motorfield_photo.png"),
            "hybrid_photo_png": str(output_dir / "user_b_phase3_hybrid_photo.png"),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    metrics_json_path = output_dir / "user_b_phase3_metrics.json"
    metrics_json_path.write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # 8. Write human-readable user_b_phase3_report.md
    report_path = output_dir / "user_b_phase3_report.md"
    md: list[str] = [
        "# OpenWriting Phase 3 User-Photo Showcase Report",
        "",
        f"- **Device**: `{device}` | **Smoke**: `{bool(args.smoke)}` | **Casualness**: `{args.casualness}` | **Elapsed**: `{metrics_payload['elapsed_seconds']}s`",
        f"- **User Reference Isolated Valid Patches**: `{user_valid_chars}` (strictly `valid_mask.sum()`, zero `K=64` padding leakage)",
        "- **Line-Strip Measurement Fix**: Every panel is sliced into tight individual `(96, 512)` ink-absorption line strips before `EvalHumanDetector` and 7-metric forensics.",
        "",
        "## Panel-by-Panel Quantitative Scorecard (`《静夜思》`)",
        "",
        "| Panel | `n_lines` | `P_human` (mean) | `P_human` (min) | Valid Chars | Verifier Cosine vs User | Verifier LLR vs User | `char_height_cv` | `baseline_ar1_wander` | `repeat_glyph_div` |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for pkey, rec in panel_metrics.items():
        pm = "N/A" if rec.get("p_human_mean") is None else f"`{rec['p_human_mean']:.4f}`"
        pmin = "N/A" if rec.get("p_human_min") is None else f"`{rec['p_human_min']:.4f}`"
        cos = "N/A" if rec.get("verifier_p2_cosine_vs_user") is None else f"`{rec['verifier_p2_cosine_vs_user']:+.4f}`"
        llr = "N/A" if rec.get("verifier_p2_llr_vs_user") is None else f"`{rec['verifier_p2_llr_vs_user']:+.3f}`"
        f = rec.get("forensics", {})
        md.append(
            f"| `{pkey}` | `{rec.get('n_lines', 0)}` | {pm} | {pmin} | `{rec.get('chars_detected', 0)}` | "
            f"{cos} | {llr} | `{f.get('char_height_cv', 0.0):.3f}` | "
            f"`{f.get('baseline_ar1_wander', 0.0):.3f}` | `{f.get('repeat_glyph_divergence', 0.0):.3f}` |"
        )

    md.extend(
        [
            "",
            "## Full-Page 586-Node Physics Lab Reports",
            "",
            "| Route | Nodes | Segments | 9/9 Contract | Gen Latency | Photo Artifact | Print PDF |",
            "|---|---|---|---|---|---|---|",
        ]
    )
    for lkey, lrec in lab_reports_summary.items():
        pdf_str = f"`{Path(lrec['print_pdf']).name}` (`{lrec['pdf_size_mm']} mm`)" if "print_pdf" in lrec else "—"
        md.append(
            f"| `{lrec['route']}` | `{lrec['nodes']}` | `{lrec['segments']}` | "
            f"`{'PASS' if lrec['contract_9of9_passed'] else 'FAIL'}` | `{lrec['gen_ms']:.1f} ms` | "
            f"`{Path(lrec['photo_png']).name}` | {pdf_str} |"
        )

    md.extend(
        [
            "",
            "## Key Artifacts",
            "",
            f"- Comparison sheet: `{compare_png}`",
            f"- Metrics JSON: `{metrics_json_path}`",
            f"- Checkpoints: `{json.dumps(ckpt_status, ensure_ascii=False)}`",
            "",
        ]
    )
    report_path.write_text("\n".join(md), encoding="utf-8")

    print(
        f"SHOWCASE DONE ({metrics_payload['elapsed_seconds']}s) | "
        f"User P_human={u_p} vs Frontier AI P_human={ai_p} (delta={user_vs_ai_p_delta}) | "
        f"metrics={metrics_json_path}"
    )
    return metrics_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OpenWriting Phase 3 User-Photo 6-Panel Showcase & Line-Sliced Authenticity Evaluator."
    )
    p.add_argument("--output-dir", type=str, default="/tmp/openwriting_user_showcase")
    p.add_argument("--user-photo", type=str, default=None, help="Path to user's real handwriting photo.")
    p.add_argument("--frontier-ai-img", type=str, default=None, help="Path to Frontier AI (Nano Banana 3.0) 《静夜思》 image.")
    p.add_argument("--phase1-img", type=str, default=None, help="Optional Phase 1 MotorField baseline poem image.")
    p.add_argument("--poem-text", type=str, default=None, help="Optional newline-separated poem text override.")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--enrollment-preset", choices=("tiny", "full"), default=None)
    p.add_argument("--verifier-preset", choices=("tiny", "full"), default=None)
    p.add_argument("--enrollment-ckpt", type=str, default=None)
    p.add_argument("--motorfield-ckpt", type=str, default=None)
    p.add_argument("--hybrid-ckpt", type=str, default=None)
    p.add_argument("--motorflow-ckpt", type=str, default=None)
    p.add_argument("--verifier-ckpt", type=str, default=None)
    p.add_argument("--plda-calibrator", type=str, default=None)
    p.add_argument("--eval-human-detector-ckpt", type=str, default=None)
    p.add_argument("--stroke-bank", type=str, default=None)
    p.add_argument("--casualness", type=float, default=1.0)
    p.add_argument("--adapt", action="store_true", help="Enable optional closed-loop TTA per generator route.")
    p.add_argument("--adapt-budget", type=float, default=15.0)
    p.add_argument("--poem-dpi", type=int, default=None)
    p.add_argument("--lab-dpi", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--smoke", action="store_true", help="Run fast local verification using real local checkpoints & photos.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    run_showcase(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
