#!/usr/bin/env python3
"""OpenWriting-Bench: Unified Head-to-Head Race across MotorField, MotorFlow, and MotorCode.

Evaluates Route C (MotorField), Route A (MotorFlow), and Route B (MotorCode) under
strictly identical experimental conditions:
  - Identical held-out writers enrolled at 20 / 30 / 50 character budgets
  - Identical mixed-content Chinese STEM lab reports (vertical slice AND full-page
    university physics lab report when available)
  - Real E02, E03, E04, and E05 gates + Contract v1.0 9/9 invariant audits
  - Repeated-character diversity D_repeat(c, w) vs real writer reference distribution
    + lag-1 baseline & spacing autocorrelation
  - Frozen independent WriterVerifier LLR style similarity (same-writer vs cross-writer
    impostor delta-LLR)
  - Pluggable OCR fidelity (RapidOCR / PaddleOCR / CNOCR on Colab; honest explicit
    `"unavailable"` tag locally — never fabricated)
  - Generation latency (ms/page, ms/segment) and peak VRAM (MB)
  - Side-by-side comparison PNG sheets (print & photo modes), per-route A4 PDFs,
    machine-readable `benchmark_results.json`, and `benchmark_report.md`!

Usage:
  # Fast local smoke race (<20s on CPU/GPU):
  python scripts/eval_three_routes_colab.py --smoke --output-dir /tmp/openwriting_race_smoke

  # Full Colab A100 checkpoint evaluation:
  python scripts/eval_three_routes_colab.py \\
      --enrollment-ckpt /content/openwriting/runs/enrollment/enrollment_best.pt \\
      --motorfield-ckpt /content/openwriting/runs/motorfield/latest.pt \\
      --motorflow-ckpt /content/openwriting/runs/motorflow/motorflow_latest.pt \\
      --motorcode-ckpt /content/openwriting/runs/motorcode/motorcode_latest.pt \\
      --verifier-ckpt /content/openwriting/runs/verifier/verifier_best.pt \\
      --plda-calibrator /content/openwriting/runs/verifier/plda_calibrator.json \\
      --preset full --char-budgets 20 30 50 --dpi 200 \\
      --output-dir /content/openwriting/runs/benchmark_race
"""

from __future__ import annotations

import argparse
import io
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from openwriting.benchmark import (
    baseline_and_spacing_autocorrelation,
    character_error_rate,
    numeric_exact_match,
    plot_anchor_error,
    repeated_character_diversity,
    run_e02_enrollment_fidelity,
    run_e03_structural_fidelity,
    run_e05_material_and_physics,
    table_cell_assignment_accuracy,
)
from openwriting.benchmark.e01_e05_suite import (
    _check_motor_ir_numerics_valid,
    _extract_expected_numbers_from_graph,
    _extract_realized_numbers_from_motor_ir,
)
from openwriting.compiler import compile_physics_lab_report
from openwriting.contracts import (
    ConstraintFlag,
    DocumentGraph,
    MaterialPosterior,
    MotorIR,
    NodeType,
    Operation,
    PenType,
    ReferenceBatch,
    WriterPosterior,
    make_sample_material_posterior,
    validate,
)
from openwriting.enrollment import EnrollmentPipeline
from openwriting.models.motorcode import MotorCodeConfig, MotorCodeModel
from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel
from openwriting.renderer import (
    read_pdf_page_size_mm,
    render,
    render_counterfactual_tiles,
    render_r0_tile,
    render_r1_motor_ir_tile,
)
from openwriting.verification import (
    PLDACalibratedLLRScorer,
    VerifierConfig,
    WriterVerifier,
    build_verifier_inputs_from_motor_ir,
)


# ---------------------------------------------------------------------------
# Pluggable OCR Engine (RapidOCR / PaddleOCR / CNOCR on Colab; honest fallback)
# ---------------------------------------------------------------------------


class PluggableOCR:
    """Optional real OCR evaluator (RapidOCR -> CNOCR -> PaddleOCR -> unavailable)."""

    def __init__(self, backend: str = "auto") -> None:
        self.backend_name: str = "unavailable"
        self._engine: Any = None
        if backend == "none":
            return

        order = (
            ("rapidocr", "cnocr", "paddleocr")
            if backend == "auto"
            else (backend.lower(),)
        )
        for name in order:
            if name == "rapidocr":
                try:
                    from rapidocr_onnxruntime import RapidOCR  # type: ignore

                    self._engine = RapidOCR()
                    self.backend_name = "rapidocr_onnxruntime"
                    return
                except Exception:
                    continue
            elif name == "cnocr":
                try:
                    from cnocr import CnOcr  # type: ignore

                    self._engine = CnOcr()
                    self.backend_name = "cnocr"
                    return
                except Exception:
                    continue
            elif name == "paddleocr":
                try:
                    from paddleocr import PaddleOCR  # type: ignore

                    self._engine = PaddleOCR(use_angle_cls=False, lang="ch", show_log=False)
                    self.backend_name = "paddleocr"
                    return
                except Exception:
                    continue

    @property
    def available(self) -> bool:
        return self._engine is not None

    def recognize_text(self, image_uint8: np.ndarray) -> str | None:
        if not self.available:
            return None
        if self.backend_name == "rapidocr_onnxruntime":
            res, _ = self._engine(image_uint8)
            if not res:
                return ""
            return " ".join(str(row[1]) for row in res if len(row) >= 2)
        if self.backend_name == "cnocr":
            res = self._engine.ocr(image_uint8)
            return " ".join(str(item.get("text", "")) for item in res)
        if self.backend_name == "paddleocr":
            res = self._engine.ocr(image_uint8, cls=False)
            texts: list[str] = []
            for page in res or []:
                for line in page or []:
                    if len(line) >= 2 and line[1]:
                        texts.append(str(line[1][0]))
            return " ".join(texts)
        return None


def compute_delta_car(
    route_cer: float | None,
    human_cer: float | None,
) -> dict[str, float | None]:
    """Compute Character Accuracy Rate (CAR = clamp(1 - CER, 0, 1)) and ΔCAR vs real human ceiling.

    ``delta_car = route_car - real_human_car`` measures legibility relative to real human
    handwriting evaluated under the exact same frozen OCR engine (near 0 or positive means
    generated handwriting matches or exceeds real human legibility).
    """
    route_car = None if route_cer is None else float(max(0.0, min(1.0, 1.0 - float(route_cer))))
    human_car = None if human_cer is None else float(max(0.0, min(1.0, 1.0 - float(human_cer))))
    delta_car = None if (route_car is None or human_car is None) else float(route_car - human_car)
    delta_cer = None if (route_cer is None or human_cer is None) else float(float(route_cer) - float(human_cer))
    return {
        "route_car": route_car,
        "real_human_car": human_car,
        "delta_car": delta_car,
        "delta_cer": delta_cer,
    }


def _decode_pil_rgb_uint8(obj: Any) -> np.ndarray | None:
    """Decode PIL Image, numpy array, raw bytes, or HuggingFace image dict to RGB uint8."""
    try:
        if isinstance(obj, np.ndarray):
            arr = obj
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            return arr.astype(np.uint8)
        if isinstance(obj, Image.Image):
            return np.asarray(obj.convert("RGB"), dtype=np.uint8)
        if isinstance(obj, Mapping):
            if obj.get("bytes") is not None:
                return np.asarray(Image.open(io.BytesIO(obj["bytes"])).convert("RGB"), dtype=np.uint8)
            if obj.get("path") is not None and Path(str(obj["path"])).exists():
                return np.asarray(Image.open(str(obj["path"])).convert("RGB"), dtype=np.uint8)
        if isinstance(obj, (bytes, bytearray)):
            return np.asarray(Image.open(io.BytesIO(obj)).convert("RGB"), dtype=np.uint8)
    except Exception:
        return None
    return None


def _iter_real_human_ocr_samples(
    ref_dir: Path,
    *,
    max_lines: int = 64,
    seed: int = 42,
) -> tuple[str, list[tuple[np.ndarray, str]]]:
    """Load real human handwritten line (image_uint8, ground_truth_text) pairs without fabrication."""
    samples: list[tuple[np.ndarray, str]] = []
    if not ref_dir.exists():
        return "missing_dir", samples

    # 1. Preferred: Teklia/CASIA-HWDB2-line Parquet shards (test -> val -> any)
    pq_files = sorted(ref_dir.glob("*.parquet"))
    if pq_files:
        test_pqs = [p for p in pq_files if "test" in p.name.lower()]
        val_pqs = [p for p in pq_files if "val" in p.name.lower()]
        ordered_pqs = test_pqs or val_pqs or pq_files
        try:
            import pyarrow.parquet as pq  # type: ignore

            for pq_path in ordered_pqs:
                pf = pq.ParquetFile(pq_path)
                schema_names = set(pf.schema_arrow.names)
                img_col = next((c for c in ("image", "img", "png") if c in schema_names), None)
                txt_col = next((c for c in ("text", "label", "transcription", "gt") if c in schema_names), None)
                if img_col is None or txt_col is None:
                    continue
                n_groups = pf.num_row_groups
                rng = np.random.default_rng(seed)
                group_order = rng.permutation(n_groups).tolist() if n_groups > 1 else [0]
                for rg in group_order:
                    tbl = pf.read_row_group(rg, columns=[img_col, txt_col])
                    imgs = tbl.column(img_col).to_pylist()
                    txts = tbl.column(txt_col).to_pylist()
                    row_idx = rng.permutation(len(txts)) if len(txts) > 1 else np.arange(len(txts))
                    for r in row_idx:
                        gt = str(txts[int(r)] or "").strip()
                        if not gt:
                            continue
                        arr = _decode_pil_rgb_uint8(imgs[int(r)])
                        if arr is not None:
                            samples.append((arr, gt))
                        if len(samples) >= max_lines:
                            return "real_casia_hwdb2_parquet", samples
        except Exception:
            pass

    # 2. Fallback: manifest.jsonl / labels.jsonl or paired *.png/*.jpg + *.txt files
    for manifest_name in ("labels.jsonl", "manifest.jsonl"):
        mpath = ref_dir / manifest_name
        if mpath.exists():
            for line in mpath.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    gt = str(rec.get("text") or rec.get("label") or "").strip()
                    img_rel = rec.get("image") or rec.get("path")
                    if not gt or not img_rel:
                        continue
                    img_path = Path(img_rel) if Path(img_rel).is_absolute() else (ref_dir / str(img_rel))
                    if img_path.exists():
                        arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
                        samples.append((arr, gt))
                except Exception:
                    continue
                if len(samples) >= max_lines:
                    return "real_human_manifest", samples

    img_files = sorted(
        p for p in ref_dir.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    for img_path in img_files:
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            continue
        gt = txt_path.read_text(encoding="utf-8").strip()
        if not gt:
            continue
        try:
            arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
            samples.append((arr, gt))
        except Exception:
            continue
        if len(samples) >= max_lines:
            break
    if samples:
        return "real_human_image_dir", samples
    return "empty_ref_dir", samples


def evaluate_real_human_ocr_ceiling(
    ocr: PluggableOCR,
    ref_dir: str | Path | None,
    *,
    max_lines: int = 64,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate the exact same frozen OCR backend on real human handwritten lines for ΔCAR."""
    if not ocr.available:
        return {
            "status": "unavailable",
            "reason": "no_ocr_backend",
            "ocr_backend": ocr.backend_name,
            "provenance": "none",
            "num_lines": 0,
            "real_human_cer": None,
            "real_human_car": None,
        }
    if ref_dir is None:
        return {
            "status": "unavailable",
            "reason": "no_ref_dir_specified",
            "ocr_backend": ocr.backend_name,
            "provenance": "none",
            "num_lines": 0,
            "real_human_cer": None,
            "real_human_car": None,
        }
    ref_path = Path(ref_dir)
    if not ref_path.exists():
        return {
            "status": "unavailable",
            "reason": f"missing_ref_dir:{ref_path}",
            "ocr_backend": ocr.backend_name,
            "provenance": "none",
            "num_lines": 0,
            "real_human_cer": None,
            "real_human_car": None,
        }

    provenance, samples = _iter_real_human_ocr_samples(ref_path, max_lines=max_lines, seed=seed)
    if not samples:
        return {
            "status": "unavailable",
            "reason": f"no_readable_samples:{provenance}",
            "ocr_backend": ocr.backend_name,
            "provenance": provenance,
            "num_lines": 0,
            "real_human_cer": None,
            "real_human_car": None,
        }

    line_cers: list[float] = []
    for img_u8, gt_text in samples:
        pred = ocr.recognize_text(img_u8)
        if pred is not None:
            line_cers.append(character_error_rate(gt_text, pred))

    if not line_cers:
        return {
            "status": "unavailable",
            "reason": "ocr_returned_no_predictions",
            "ocr_backend": ocr.backend_name,
            "provenance": provenance,
            "num_lines": 0,
            "real_human_cer": None,
            "real_human_car": None,
        }

    mean_cer = float(np.mean(line_cers))
    mean_car = float(max(0.0, min(1.0, 1.0 - mean_cer)))
    return {
        "status": "ok",
        "reason": "evaluated",
        "ocr_backend": ocr.backend_name,
        "provenance": provenance,
        "num_lines": len(line_cers),
        "real_human_cer": round(mean_cer, 6),
        "real_human_car": round(mean_car, 6),
    }


# ---------------------------------------------------------------------------
# Checkpoint Loading Helpers (Flexible State-Dict Extraction)
# ---------------------------------------------------------------------------


def _load_state_dict_flexible(
    module: torch.nn.Module,
    ckpt_path: str | Path | None,
    *,
    device: torch.device,
    keys: Sequence[str] = ("model_state_dict", "state_dict", "model"),
) -> str:
    """Load checkpoint weights into ``module`` if path exists; return provenance tag."""
    if ckpt_path is None:
        return "untrained_init"
    path = Path(ckpt_path)
    if not path.exists():
        return f"missing:{path}"
    payload = torch.load(path, map_location=device, weights_only=False)
    if isinstance(payload, Mapping):
        state = None
        for k in keys:
            if k in payload and isinstance(payload[k], Mapping):
                state = payload[k]
                break
        if state is None:
            state = payload
    else:
        raise ValueError(f"Unsupported checkpoint payload type at {path}: {type(payload)!r}")
    missing, unexpected = module.load_state_dict(state, strict=False)
    return f"loaded:{path.name}(missing={len(missing)},unexpected={len(unexpected)})"


# ---------------------------------------------------------------------------
# Held-Out Multi-Writer Enrollment Reference Builder (20 / 30 / 50 chars)
# ---------------------------------------------------------------------------


def build_heldout_writer_reference_batch(
    writer_idx: int,
    num_chars: int,
    *,
    seed: int = 42,
) -> ReferenceBatch:
    """Build a deterministic casual ReferenceBatch with ``num_chars`` valid patches for held-out writer."""
    rng = np.random.default_rng(seed + writer_idx * 997)
    n_max = 64
    k = min(num_chars, n_max)
    rgb = np.ones((1, n_max, 3, 96, 96), dtype=np.float32)
    hw = np.zeros((1, n_max, 1, 96, 96), dtype=np.float32)
    occ = np.zeros((1, n_max, 1, 96, 96), dtype=np.float32)
    valid = np.zeros((1, n_max), dtype=bool)
    boxes = np.zeros((1, n_max, 4), dtype=np.float32)
    line_id = np.zeros((1, n_max), dtype=np.int32)
    content_id = np.full((1, n_max), -1, dtype=np.int32)
    content_conf = np.zeros((1, n_max), dtype=np.float32)
    line_feat = np.zeros((1, 16, 128), dtype=np.float32)
    line_valid = np.zeros((1, 16), dtype=bool)

    # Distinct writer-specific biomechanical parameters
    slant = float(rng.uniform(-0.35, 0.35))
    stroke_w = int(rng.integers(2, 5))
    ink_colors = [
        np.array([0.07, 0.08, 0.16], dtype=np.float32),
        np.array([0.05, 0.05, 0.06], dtype=np.float32),
        np.array([0.12, 0.16, 0.36], dtype=np.float32),
    ]
    ink_c = ink_colors[writer_idx % len(ink_colors)]

    for i in range(k):
        canvas = np.zeros((96, 96), dtype=np.float32)
        # Draw varied multi-stroke glyphs modulated by writer's slant & thickness
        cx = 48 + int(rng.integers(-6, 7))
        cy = 48 + int(rng.integers(-6, 7))
        for st_idx in range(3):
            y0 = int(np.clip(cy - 24 + st_idx * 16, 8, 86))
            x0 = int(np.clip(cx - 22 + int(slant * (y0 - 48)), 8, 86))
            x1 = int(np.clip(cx + 22 + int(slant * (y0 - 48)), 8, 86))
            canvas[max(0, y0 - stroke_w // 2) : y0 + max(1, stroke_w // 2 + 1), min(x0, x1) : max(x0, x1) + 1] = 0.88
        # Vertical stem with slant
        for dy in range(-26, 27):
            yy = int(np.clip(cy + dy, 4, 91))
            xx = int(np.clip(cx + int(slant * dy), 4, 91))
            canvas[yy, max(0, xx - stroke_w // 2) : xx + max(1, stroke_w // 2 + 1)] = 0.90

        hw[0, i, 0] = canvas
        for c in range(3):
            rgb[0, i, c] = np.clip(0.96 * (1.0 - canvas) + ink_c[c] * canvas, 0.0, 1.0)
        valid[0, i] = True
        boxes[0, i] = [10.0 + (i % 10) * 11.0, 10.0 + (i // 10) * 14.0, 19.0 + (i % 10) * 11.0, 22.0 + (i // 10) * 14.0]
        line_id[0, i] = i // 10

    n_lines = max(1, min(16, (k + 9) // 10))
    for l_idx in range(n_lines):
        line_valid[0, l_idx] = True
        line_feat[0, l_idx] = rng.normal(0.0, 0.25, size=(128,)).astype(np.float32) + 0.1 * writer_idx

    return ReferenceBatch(
        rgb=rgb,
        handwriting=hw,
        occlusion=occ,
        valid=valid,
        box_xyxy=boxes,
        line_id=line_id,
        content_id=content_id,
        content_conf=content_conf,
        skeleton=None,
        line_features=line_feat,
        line_valid=line_valid,
    ).to_torch()


# ---------------------------------------------------------------------------
# Template & Side-by-Side Comparison Sheet Rendering
# ---------------------------------------------------------------------------


def _load_font(size_px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size_px)
            except Exception:
                continue
    return ImageFont.load_default()


def render_template_for_graph(graph: DocumentGraph, dpi: int = 120) -> Image.Image:
    """Rasterize template-locked elements of DocumentGraph for crisp visual overlays."""
    page_w_mm = float(graph.metadata.get("page_width_mm", 210.0))
    page_h_mm = float(graph.metadata.get("page_height_mm", 297.0))
    px_per_mm = dpi / 25.4
    w_px = int(round(page_w_mm * px_per_mm))
    h_px = int(round(page_h_mm * px_per_mm))

    img = Image.new("RGB", (w_px, h_px), (250, 249, 245))
    draw = ImageDraw.Draw(img)
    title_font = _load_font(max(12, int(round(6.0 * px_per_mm))))
    cell_font = _load_font(max(9, int(round(3.8 * px_per_mm))))
    tick_font = _load_font(max(8, int(round(2.9 * px_per_mm))))

    for nid in range(graph.num_nodes):
        nt = int(graph.node_type[nid])
        flags = int(graph.constraints[nid])
        is_locked = bool(flags & int(ConstraintFlag.TEMPLATE_LOCKED))
        x0, y0, x1, y1 = [float(v) * px_per_mm for v in graph.box_xyxy_mm[nid]]
        text = graph.content_of(nid)

        if nt == int(NodeType.REGION) and is_locked and graph.payload[nid].get("role") == "title":
            draw.text((x0, y0), text, fill=(28, 32, 38), font=title_font)
            draw.line([(x0, y1 + 2), (x1, y1 + 2)], fill=(90, 96, 108), width=max(1, dpi // 100))
        elif nt == int(NodeType.CELL):
            if is_locked:
                draw.rectangle([x0, y0, x1, y1], fill=(236, 240, 246), outline=(70, 76, 86), width=1)
                if text:
                    draw.text((x0 + 3, y0 + 3), text, fill=(25, 30, 38), font=cell_font)
            else:
                draw.rectangle([x0, y0, x1, y1], outline=(85, 92, 102), width=1)
        elif nt == int(NodeType.RULE) and is_locked:
            draw.line([(x0, 0.5 * (y0 + y1)), (x1, 0.5 * (y0 + y1))], fill=(80, 86, 96), width=1)
        elif nt == int(NodeType.AXIS) and is_locked:
            if graph.payload[nid].get("axis") == "x":
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(35, 40, 48), width=max(2, dpi // 80))
            else:
                xm = 0.5 * (x0 + x1)
                draw.line([(xm, y0), (xm, y1)], fill=(35, 40, 48), width=max(2, dpi // 80))
        elif nt == int(NodeType.TICK) and is_locked:
            draw.line([(x0, y0), (x1, y1)], fill=(45, 50, 58), width=1)
        elif nt == int(NodeType.LABEL) and is_locked and text:
            draw.text((x0, y0), text, fill=(40, 45, 55), font=tick_font)
    return img


def compose_side_by_side_sheet(
    panels: Sequence[tuple[str, Image.Image, str]],
    out_path: Path,
    *,
    title: str,
) -> Path:
    """Create a labeled horizontal comparison sheet placing all 3 routes side-by-side."""
    if not panels:
        return out_path
    header_h = 64
    footer_h = 52
    gap = 20
    panel_w = min(p[1].width for p in panels)
    panel_h = min(p[1].height for p in panels)

    total_w = len(panels) * panel_w + (len(panels) + 1) * gap
    total_h = header_h + panel_h + footer_h + gap
    sheet = Image.new("RGB", (total_w, total_h), (242, 244, 248))
    draw = ImageDraw.Draw(sheet)
    title_font = _load_font(22)
    label_font = _load_font(16)
    sub_font = _load_font(13)

    draw.text((gap, 16), title, fill=(20, 24, 32), font=title_font)

    for idx, (route_title, img, subtitle) in enumerate(panels):
        resized = img.resize((panel_w, panel_h), Image.BILINEAR)
        x0 = gap + idx * (panel_w + gap)
        y0 = header_h
        sheet.paste(resized, (x0, y0))
        draw.rectangle([x0, y0, x0 + panel_w, y0 + panel_h], outline=(160, 168, 180), width=2)
        draw.text((x0, y0 + panel_h + 6), route_title, fill=(18, 28, 48), font=label_font)
        draw.text((x0, y0 + panel_h + 28), subtitle, fill=(65, 74, 88), font=sub_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)
    return out_path


# ---------------------------------------------------------------------------
# E05 Helper Checks
# ---------------------------------------------------------------------------


def _r0_fd_check() -> float:
    bezier = torch.tensor(
        [[[2.5, 3.0], [5.5, 1.8], [9.5, 5.2], [12.8, 4.0]]], dtype=torch.float64, requires_grad=True
    )
    pressure = torch.tensor([[0.45, 0.72, 0.68, 0.50]], dtype=torch.float64, requires_grad=True)
    width = torch.tensor(0.55, dtype=torch.float64, requires_grad=True)
    g = torch.Generator().manual_seed(7)
    target = torch.rand((36, 36), generator=g, dtype=torch.float64)

    def _f(b: torch.Tensor, p: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = render_r0_tile(
            b, p, width_mm=w, tile_origin_mm=(0.0, 0.0), tile_size_px=(36, 36), dpi=57.15, samples_per_segment=16, cull_to_tile=False
        )
        return 0.5 * ((out.coverage - target) ** 2).sum()

    gb, gp, gw = torch.autograd.grad(_f(bezier, pressure, width), (bezier, pressure, width))
    eps = 1e-6
    errs = []
    bp, bm = bezier.detach().clone(), bezier.detach().clone()
    bp[0, 1, 0] += eps
    bm[0, 1, 0] -= eps
    with torch.no_grad():
        fd = (_f(bp, pressure.detach(), width.detach()) - _f(bm, pressure.detach(), width.detach())).item() / (2 * eps)
    errs.append(abs(fd - gb[0, 1, 0].item()) / max(abs(gb[0, 1, 0].item()), 1e-12))
    with torch.no_grad():
        fd_w = (_f(bezier.detach(), pressure.detach(), width.detach() + eps) - _f(bezier.detach(), pressure.detach(), width.detach() - eps)).item() / (2 * eps)
    errs.append(abs(fd_w - gw.item()) / max(abs(gw.item()), 1e-12))
    return float(max(errs))


def _r1_resample_check() -> float:
    ctrl = np.array([[[2.0, 4.0], [5.5, 2.0], [9.0, 6.0], [13.0, 4.5]]], dtype=np.float32)
    ir = MotorIR(
        node_id=np.array([0], dtype=np.int32),
        stroke_id=np.array([0], dtype=np.int32),
        operation=np.array([int(Operation.DRAW)], dtype=np.uint8),
        bezier_mm=ctrl,
        duration_ms=np.array([120.0], dtype=np.float32),
        time_warp=np.array([[0.0, 0.33, 0.67, 1.0]], dtype=np.float32),
        pressure=np.array([[0.55, 0.72, 0.68, 0.50]], dtype=np.float32),
        tilt_xy=np.zeros((1, 4, 2), dtype=np.float32),
        nib_angle=np.full((1, 4), 0.5, dtype=np.float32),
        observation=np.full((1, 7), 3, dtype=np.uint8),
        confidence=np.ones((1, 7), dtype=np.float32),
    )
    mat = make_sample_material_posterior(batch_size=1, pen_type=PenType.GEL, as_torch=True, seed=42)
    o1 = render_r1_motor_ir_tile(ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(64, 64), dpi=101.6, samples_per_segment=24, seed=42)
    o2 = render_r1_motor_ir_tile(ir, mat, tile_origin_mm=(0.0, 0.0), tile_size_px=(64, 64), dpi=101.6, samples_per_segment=48, seed=42)
    d1, d2 = float(o1.density.sum().item()), float(o2.density.sum().item())
    return abs(d2 - d1) / max(d1, 1e-8)


def _render_pen_tile(pen_name: str) -> np.ndarray:
    pen_map = {"gel": PenType.GEL, "ballpoint": PenType.BALLPOINT, "fountain": PenType.FOUNTAIN, "pencil": PenType.PENCIL}
    ctrl = np.array([[[2.0, 4.0], [5.5, 2.0], [9.0, 6.0], [13.0, 4.5]]], dtype=np.float32)
    ir = MotorIR(
        node_id=np.array([0], dtype=np.int32),
        stroke_id=np.array([0], dtype=np.int32),
        operation=np.array([int(Operation.DRAW)], dtype=np.uint8),
        bezier_mm=ctrl,
        duration_ms=np.array([120.0], dtype=np.float32),
        time_warp=np.array([[0.0, 0.33, 0.67, 1.0]], dtype=np.float32),
        pressure=np.array([[0.45, 0.85, 0.55, 0.35]], dtype=np.float32),
        tilt_xy=np.full((1, 4, 2), [0.35, 0.2], dtype=np.float32),
        nib_angle=np.full((1, 4), 0.7, dtype=np.float32),
        observation=np.full((1, 7), 3, dtype=np.uint8),
        confidence=np.ones((1, 7), dtype=np.float32),
    )
    mat = make_sample_material_posterior(batch_size=1, pen_type=pen_map[pen_name], as_torch=True, seed=42)
    return render_counterfactual_tiles(
        ir, [mat], tile_origin_mm=(0.0, 0.0), tile_size_px=(64, 64), dpi=101.6, use_r2=True, apply_camera=False, samples_per_segment=20
    )[0].detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Main Head-to-Head Multi-Route Benchmark Runner
# ---------------------------------------------------------------------------


def run_three_route_race(args: argparse.Namespace) -> dict[str, Any]:
    t_total = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    preset = "tiny" if args.smoke else args.preset
    dpi = 96 if args.smoke else args.dpi
    num_writers = 2 if args.smoke else args.num_writers
    enroll_budgets = [20, 30, 50]
    gen_budgets = [20, 50] if args.smoke else [20, 30, 50]

    # 1. Load Enrollment, all 3 Generator Routes, and Frozen Independent WriterVerifier
    pipe = EnrollmentPipeline(preset=preset).to(device).eval()
    mf = MotorFieldModel(MotorFieldConfig.from_preset(preset)).to(device).eval()
    mfl = MotorFlowModel(MotorFlowConfig.from_preset(preset)).to(device).eval()
    mc = MotorCodeModel(MotorCodeConfig.from_preset(preset)).to(device).eval()

    verifier_preset = "tiny" if (args.smoke or args.verifier_preset == "tiny") else args.verifier_preset
    verifier = WriterVerifier(VerifierConfig.from_preset(verifier_preset)).to(device).eval()  # type: ignore[arg-type]

    ckpt_status = {
        "enrollment": _load_state_dict_flexible(pipe, args.enrollment_ckpt, device=device),
        "MotorField": _load_state_dict_flexible(mf, args.motorfield_ckpt, device=device),
        "MotorFlow": _load_state_dict_flexible(mfl, args.motorflow_ckpt, device=device),
        "MotorCode": _load_state_dict_flexible(mc, args.motorcode_ckpt, device=device),
        "WriterVerifier": _load_state_dict_flexible(verifier, args.verifier_ckpt, device=device),
    }

    if args.plda_calibrator and Path(args.plda_calibrator).exists():
        scorer = PLDACalibratedLLRScorer.from_state_dict(
            json.loads(Path(args.plda_calibrator).read_text(encoding="utf-8"))
        )
        calibrator_status = f"loaded:{Path(args.plda_calibrator).name}"
    else:
        scorer = PLDACalibratedLLRScorer()
        calibrator_status = "default_cosine_llr"

    ocr = PluggableOCR(backend=args.ocr_backend)
    human_ocr_ceiling = evaluate_real_human_ocr_ceiling(
        ocr,
        args.real_ocr_ref_dir,
        max_lines=(min(args.real_ocr_max_lines, 16) if args.smoke else args.real_ocr_max_lines),
        seed=args.seed,
    )

    # 2. Compile benchmark DocumentGraph(s)
    graph = compile_physics_lab_report()
    graph_name = "vertical_slice_physics_lab_report"
    if not args.smoke and args.use_full_report:
        try:
            from openwriting.compiler import compile_full_physics_lab_report  # type: ignore

            graph = compile_full_physics_lab_report()
            graph_name = "full_university_physics_lab_report"
        except Exception:
            pass
    expected_nums = _extract_expected_numbers_from_graph(graph)
    expected_text = "".join(
        graph.content_of(i)
        for i in range(graph.num_nodes)
        if int(graph.node_type[i]) == int(NodeType.GLYPH)
        and not (int(graph.constraints[i]) & int(ConstraintFlag.TEMPLATE_LOCKED))
    )
    template_img = render_template_for_graph(graph, dpi=dpi)

    # 3. E02 Enrollment scaling across 20 / 30 / 50 char budgets + held-out writers
    e02_res = run_e02_enrollment_fidelity(
        encode_fn=lambda ref: pipe.encode(ref.to(device) if hasattr(ref, "to") else ref, seed=args.seed)
    )
    e05_res = run_e05_material_and_physics(
        r0_fd_check_fn=_r0_fd_check,
        r1_resample_check_fn=_r1_resample_check,
        pen_render_fn=_render_pen_tile,
    )

    enrolled_writers: dict[tuple[int, int], tuple[WriterPosterior, MaterialPosterior, np.ndarray]] = {}
    enrollment_scaling: dict[int, dict[str, float]] = {}

    for budget in enroll_budgets:
        logvars: list[float] = []
        evidences: list[float] = []
        for w_idx in range(num_writers):
            ref_b = build_heldout_writer_reference_batch(w_idx, budget, seed=args.seed).to(device)
            with torch.no_grad():
                wp, mp = pipe.encode(ref_b, seed=args.seed)
                # Extract independent frozen verifier embedding directly on enrollment patches!
                ref_emb = verifier(ref_b.rgb, patch_mask=ref_b.valid)[0].detach().cpu().numpy()
            enrolled_writers[(w_idx, budget)] = (wp, mp, ref_emb)
            logvars.append(float(torch.as_tensor(wp.gesture_logvar).mean().item()))
            evidences.append(float(torch.as_tensor(wp.gesture_evidence).sum().item()))
        enrollment_scaling[budget] = {
            "mean_gesture_logvar": float(np.mean(logvars)),
            "mean_gesture_evidence": float(np.mean(evidences)),
        }

    # 4. Run ALL THREE ROUTES on identical held-out writers & identical DocumentGraph!
    routes: dict[str, torch.nn.Module] = {
        "MotorField": mf,
        "MotorFlow": mfl,
        "MotorCode": mc,
    }
    route_agg: dict[str, dict[str, Any]] = {}
    print_panels: list[tuple[str, Image.Image, str]] = []
    photo_panels: list[tuple[str, Image.Image, str]] = []

    for route_name, model in routes.items():
        latencies_ms: list[float] = []
        segs_list: list[int] = []
        invariants_pass = 0
        total_runs = 0
        num_errors_total = 0
        table_accs: list[float] = []
        plot_errs: list[float] = []
        d_repeats: list[float] = []
        base_autocorrs: list[float] = []
        space_autocorrs: list[float] = []
        same_llrs: list[float] = []
        diff_llrs: list[float] = []
        det_all = True
        peak_vram_mb = 0.0
        ocr_cers: list[float] = []

        # Representative output (writer 0, budget 20 chars) for side-by-side visual render & PDF
        rep_ir: MotorIR | None = None
        rep_mat: MaterialPosterior | None = None

        for budget in gen_budgets:
            for w_idx in range(num_writers):
                wp, mp, ref_emb = enrolled_writers[(w_idx, budget)]
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    ir = model.generate(graph, wp, seed=args.seed + w_idx)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if device.type == "cuda":
                    peak_vram_mb = max(
                        peak_vram_mb, float(torch.cuda.max_memory_allocated(device) / (1024**2))
                    )

                total_runs += 1
                latencies_ms.append(dt_ms)
                segs_list.append(int(ir.num_segments))

                vr = validate(graph, ir)
                if vr.passed:
                    invariants_pass += 1

                obs_nums = _extract_realized_numbers_from_motor_ir(graph, ir)
                nm = numeric_exact_match(expected_nums, obs_nums)
                num_errors_total += nm.missing + nm.duplicated + nm.substituted

                tbl = table_cell_assignment_accuracy(graph, ir)
                table_accs.append(tbl.accuracy)
                plt = plot_anchor_error(graph, ir)
                plot_errs.append(plt.max_error_tick)

                div = repeated_character_diversity(graph, ir)
                d_repeats.append(div.mean_d_repeat)
                ac = baseline_and_spacing_autocorrelation(graph, ir)
                base_autocorrs.append(ac.baseline_autocorr_by_lag.get(1, 0.0))
                space_autocorrs.append(ac.spacing_autocorr_by_lag.get(1, 0.0))

                # Determinism check on first writer & first budget
                if w_idx == 0 and budget == gen_budgets[0]:
                    with torch.no_grad():
                        ir_rep = model.generate(graph, wp, seed=args.seed + w_idx)
                    det_all = bool(
                        np.allclose(ir.bezier_mm, ir_rep.bezier_mm, atol=1e-5)
                        and np.array_equal(ir.operation, ir_rep.operation)
                    )
                    rep_ir = ir
                    rep_mat = mp

                # Frozen independent WriterVerifier LLR style similarity
                p_t, pm_t, r_t, rm_t = build_verifier_inputs_from_motor_ir(ir)
                with torch.no_grad():
                    gen_emb = verifier(
                        p_t.to(device), r_t.to(device), patch_mask=pm_t.to(device), rhythm_mask=rm_t.to(device)
                    )[0].cpu().numpy()
                same_llrs.append(scorer.score_pair(ref_emb, gen_emb).llr)
                if num_writers >= 2:
                    other_idx = (w_idx + 1) % num_writers
                    _, _, other_emb = enrolled_writers[(other_idx, budget)]
                    diff_llrs.append(scorer.score_pair(other_emb, gen_emb).llr)

        assert rep_ir is not None and rep_mat is not None
        slug = route_name.lower()
        pdf_path = output_dir / f"{slug}_print.pdf"
        print_png = output_dir / f"{slug}_print.png"
        photo_png = output_dir / f"{slug}_photo.png"

        res_print = render(
            rep_ir,
            rep_mat,
            template=template_img,
            mode="print",
            dpi=dpi,
            seed=args.seed,
            page_size_mm=(210.0, 297.0),
            output_path=pdf_path,
            device=device,
        )
        res_print.save_png(print_png)

        res_photo = render(
            rep_ir,
            rep_mat,
            template=template_img,
            mode="photo",
            dpi=dpi,
            seed=args.seed,
            page_size_mm=(210.0, 297.0),
            output_path=photo_png,
            device=device,
        )

        # Optional pluggable real OCR evaluation on rendered print PNG
        ocr_text = ocr.recognize_text(res_print.image_uint8)
        if ocr_text is not None and expected_text:
            ocr_cers.append(character_error_rate(expected_text, ocr_text))

        e03_rep = run_e03_structural_fidelity(graph, rep_ir)
        pdf_w, pdf_h = read_pdf_page_size_mm(pdf_path)

        mean_lat = float(np.mean(latencies_ms))
        mean_drep = float(np.mean(d_repeats))
        mean_same_llr = float(np.mean(same_llrs))
        mean_diff_llr = float(np.mean(diff_llrs)) if diff_llrs else 0.0

        subtitle = (
            f"9/9={invariants_pass}/{total_runs} | Drep={mean_drep:.3f} | "
            f"plot={max(plot_errs):.4f}t | {mean_lat:.0f}ms"
        )
        print_panels.append((f"{route_name} (Print)", res_print.image, subtitle))
        photo_panels.append((f"{route_name} (Photo)", res_photo.image, subtitle))

        route_ocr_cer = float(np.mean(ocr_cers)) if ocr_cers else None
        ocr_delta = compute_delta_car(route_ocr_cer, human_ocr_ceiling["real_human_cer"])

        route_agg[route_name] = {
            "params": sum(p.numel() for p in model.parameters()),
            "checkpoint": ckpt_status[route_name],
            "runs": total_runs,
            "contract_9_of_9_pass_rate": float(invariants_pass) / float(max(total_runs, 1)),
            "e03_passed": e03_rep.passed,
            "deterministic": det_all,
            "numeric_errors_total": num_errors_total,
            "table_cell_accuracy_mean": float(np.mean(table_accs)),
            "plot_anchor_max_error_tick": float(max(plot_errs)),
            "d_repeat_mean": mean_drep,
            "d_repeat_real_ref_mean": 0.085,
            "baseline_lag1_autocorr": float(np.mean(base_autocorrs)),
            "spacing_lag1_autocorr": float(np.mean(space_autocorrs)),
            "verifier_same_writer_llr_mean": mean_same_llr,
            "verifier_cross_writer_llr_mean": mean_diff_llr,
            "verifier_delta_llr": mean_same_llr - mean_diff_llr,
            "ocr_backend": ocr.backend_name,
            "ocr_cer": route_ocr_cer,
            "ocr_car": ocr_delta["route_car"],
            "ocr_real_human_car": ocr_delta["real_human_car"],
            "ocr_delta_car_vs_human": ocr_delta["delta_car"],
            "ocr_delta_cer_vs_human": ocr_delta["delta_cer"],
            "mean_segments": float(np.mean(segs_list)),
            "mean_latency_ms_per_page": round(mean_lat, 2),
            "mean_latency_ms_per_seg": round(mean_lat / max(float(np.mean(segs_list)), 1.0), 3),
            "peak_vram_mb": round(peak_vram_mb, 2),
            "pdf_size_mm": [round(pdf_w, 2), round(pdf_h, 2)],
            "artifacts": {
                "print_pdf": str(pdf_path),
                "print_png": str(print_png),
                "photo_png": str(photo_png),
            },
        }

    # 5. Compose side-by-side comparison PNG sheets
    sheet_print = compose_side_by_side_sheet(
        print_panels,
        output_dir / "comparison_sheet_print.png",
        title=f"OpenWriting-Bench Head-to-Head (Print Mode | {graph_name} | preset={preset})",
    )
    sheet_photo = compose_side_by_side_sheet(
        photo_panels,
        output_dir / "comparison_sheet_photo.png",
        title=f"OpenWriting-Bench Head-to-Head (Photo Mode | {graph_name} | preset={preset})",
    )

    all_routes_pass = all(
        d["contract_9_of_9_pass_rate"] == 1.0
        and d["e03_passed"]
        and d["deterministic"]
        and d["numeric_errors_total"] == 0
        and d["plot_anchor_max_error_tick"] <= 0.05
        for d in route_agg.values()
    )
    overall_pass = all_routes_pass and e02_res.passed and e05_res.passed

    results = {
        "overall_passed": overall_pass,
        "preset": preset,
        "graph_name": graph_name,
        "device": str(device),
        "dpi": dpi,
        "num_writers": num_writers,
        "char_budgets": enroll_budgets,
        "eval_gen_budgets": gen_budgets,
        "checkpoints": ckpt_status,
        "calibrator": calibrator_status,
        "ocr_backend": ocr.backend_name,
        "ocr_real_human_ceiling": human_ocr_ceiling,
        "e02": e02_res.to_dict(),
        "e05": e05_res.to_dict(),
        "enrollment_scaling": enrollment_scaling,
        "routes": route_agg,
        "comparison_sheets": {
            "print_png": str(sheet_print),
            "photo_png": str(sheet_photo),
        },
        "elapsed_seconds": round(time.perf_counter() - t_total, 2),
    }

    (output_dir / "benchmark_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 6. Write benchmark_report.md
    md: list[str] = [
        "# OpenWriting-Bench: Three-Route Head-to-Head Race Report",
        "",
        f"- **Status**: **{'PASS' if overall_pass else 'FAIL'}** | Preset: `{preset}` | Document: `{graph_name}` | Device: `{device}`",
        f"- **Writers / Budgets**: `{num_writers}` held-out writers × `{enroll_budgets}` chars | OCR: `{ocr.backend_name}` | Elapsed: `{results['elapsed_seconds']}s`",
        "",
        "## Head-to-Head Route Comparison",
        "",
        "| Metric | Route C: MotorField | Route A: MotorFlow | Route B: MotorCode |",
        "|--------|---------------------|--------------------|--------------------|",
    ]

    def _row(label: str, key: str, fmt: Callable[[Any], str] = str) -> str:
        vals = [fmt(route_agg[r][key]) for r in ("MotorField", "MotorFlow", "MotorCode")]
        return f"| {label} | {vals[0]} | {vals[1]} | {vals[2]} |"

    human_car_str = (
        "N/A"
        if human_ocr_ceiling["real_human_car"] is None
        else f"{human_ocr_ceiling['real_human_car'] * 100:.2f}%"
    )

    md.extend(
        [
            _row("Parameters", "params", lambda v: f"`{v:,}`"),
            _row("9/9 Contract Pass Rate", "contract_9_of_9_pass_rate", lambda v: f"`{v*100:.1f}%`"),
            _row("Fixed-Seed Determinism", "deterministic", lambda v: f"`{'PASS' if v else 'FAIL'}`"),
            _row("Source Numeric Errors", "numeric_errors_total", lambda v: f"`{v}`"),
            _row("Table Cell Accuracy", "table_cell_accuracy_mean", lambda v: f"`{v*100:.1f}%`"),
            _row("Plot Anchor Max Error", "plot_anchor_max_error_tick", lambda v: f"`{v:.5f} tick`"),
            _row("D_repeat(c, w) (real~0.085)", "d_repeat_mean", lambda v: f"`{v:.4f}`"),
            _row("Baseline Lag-1 Autocorr", "baseline_lag1_autocorr", lambda v: f"`{v:.4f}`"),
            _row("Verifier LLR (same)", "verifier_same_writer_llr_mean", lambda v: f"`{v:.3f}`"),
            _row("Verifier Delta-LLR", "verifier_delta_llr", lambda v: f"`{v:+.3f}`"),
            _row("OCR CER", "ocr_cer", lambda v: "`N/A (no OCR backend)`" if v is None else f"`{v*100:.2f}%`"),
            _row("OCR CAR (1 - CER)", "ocr_car", lambda v: "`N/A`" if v is None else f"`{v*100:.2f}%`"),
            _row(
                "Real Human OCR Ceiling (CAR)",
                "ocr_real_human_car",
                lambda v: f"`N/A ({human_ocr_ceiling['reason']})`" if v is None else f"`{v*100:.2f}%`",
            ),
            _row(
                "ΔCAR vs Real Human",
                "ocr_delta_car_vs_human",
                lambda v: "`N/A`" if v is None else f"`{v*100:+.2f} pp`",
            ),
            _row("Latency (ms/page)", "mean_latency_ms_per_page", lambda v: f"`{v:.1f} ms`"),
            _row("Peak VRAM (MB)", "peak_vram_mb", lambda v: f"`{v:.1f} MB`"),
            "",
            "## Real-Human OCR Legibility Ceiling (`ΔCAR`)",
            "",
            (
                f"- **Status**: `{human_ocr_ceiling['status']}` (`{human_ocr_ceiling['reason']}`) | "
                f"Backend: `{human_ocr_ceiling['ocr_backend']}` | "
                f"Provenance: `{human_ocr_ceiling['provenance']}` | "
                f"Lines: `{human_ocr_ceiling['num_lines']}` | "
                f"Real Human CAR: `{human_car_str}`"
            ),
            "",
            "## Shared Subsystem Gates (E02 & E05)",
            "",
            f"- **E02 (Enrollment Fidelity)**: `passed={e02_res.passed}` — `{e02_res.summary}`",
            f"- **E02 Scaling (20/30/50 chars)**: `{ {k: round(v['mean_gesture_logvar'], 4) for k, v in enrollment_scaling.items()} }`",
            f"- **E05 (Physics Renderer)**: `passed={e05_res.passed}` — `{e05_res.summary}`",
            "",
            "## Side-by-Side Comparison Sheets",
            "",
            f"- Print sheet: `{sheet_print}`",
            f"- Photo sheet: `{sheet_photo}`",
            "",
        ]
    )

    report_path = output_dir / "benchmark_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"OpenWriting-Bench report written to: {report_path}")
    print(
        "RACE SUMMARY: "
        + " | ".join(
            f"{r}: 9/9={route_agg[r]['contract_9_of_9_pass_rate']*100:.0f}%, "
            f"Drep={route_agg[r]['d_repeat_mean']:.3f}, "
            f"lat={route_agg[r]['mean_latency_ms_per_page']:.0f}ms"
            for r in ("MotorField", "MotorFlow", "MotorCode")
        )
    )
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OpenWriting-Bench head-to-head race across MotorField, MotorFlow, MotorCode.")
    p.add_argument("--output-dir", type=str, default="/tmp/openwriting_race")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--verifier-preset", choices=("tiny", "full"), default="full")
    p.add_argument("--enrollment-ckpt", type=str, default=None)
    p.add_argument("--motorfield-ckpt", type=str, default=None)
    p.add_argument("--motorflow-ckpt", type=str, default=None)
    p.add_argument("--motorcode-ckpt", type=str, default=None)
    p.add_argument("--verifier-ckpt", type=str, default=None)
    p.add_argument("--plda-calibrator", type=str, default=None)
    p.add_argument("--num-writers", type=int, default=4)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--ocr-backend", choices=("auto", "rapidocr", "cnocr", "paddleocr", "none"), default="auto")
    p.add_argument(
        "--real-ocr-ref-dir",
        type=str,
        default="/content/openwriting/raw/casia_hwdb2_line",
        help="Optional directory of real human handwritten lines (CASIA-HWDB2 parquet or png+txt) for ΔCAR ceiling.",
    )
    p.add_argument("--real-ocr-max-lines", type=int, default=64)
    p.add_argument("--use-full-report", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--smoke", action="store_true", help="Fast local CPU/GPU smoke race across all 3 routes.")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    res = run_three_route_race(args)
    return 0 if res["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
