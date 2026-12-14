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
import functools
import inspect
import io
import json
import math
import re
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from openwriting.benchmark import (
    baseline_and_spacing_autocorrelation,
    character_error_rate,
    compute_cer,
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
from openwriting.models.hybrid import MotorHybridConfig, MotorHybridModel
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
    FORENSIC_FEATURE_NAMES,
    EvalHumanDetector,
    PLDACalibratedLLRScorer,
    VerifierConfig,
    WriterVerifier,
    build_verifier_inputs_from_motor_ir,
    extract_human_forensics,
    load_eval_human_detector,
    normalize_image_to_ink_strip,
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


def _strip_ocr_ws(text: str) -> str:
    """Normalize whitespace identically for Chinese ground truth & OCR output."""
    return re.sub(r"\s+", "", str(text or "")).strip()


def _iter_real_human_ocr_samples(
    ref_dir: Path,
    *,
    max_lines: int = 64,
    seed: int = 42,
) -> tuple[str, list[tuple[np.ndarray, str]]]:
    """Load real human handwritten line (image_uint8, ground_truth_text) pairs without fabrication.

    Recursively discovers nested Parquet shards (e.g., ``casia_hwdb2_line/data/test-*.parquet``),
    ``labels.jsonl`` / ``manifest.jsonl``, and paired ``*.png/*.jpg`` + ``*.txt`` files.
    """
    samples: list[tuple[np.ndarray, str]] = []
    if not ref_dir.exists():
        return "missing_dir", samples

    # 1. Preferred: Teklia/CASIA-HWDB2-line Parquet shards discovered recursively (test -> val -> any)
    pq_files = sorted(ref_dir.rglob("*.parquet"))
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
                        gt = _strip_ocr_ws(str(txts[int(r)] or ""))
                        if not gt:
                            continue
                        arr = _decode_pil_rgb_uint8(imgs[int(r)])
                        if arr is not None:
                            samples.append((arr, gt))
                        if len(samples) >= max_lines:
                            return "real_casia_hwdb2_parquet", samples
        except Exception:
            pass
    if samples:
        return "real_casia_hwdb2_parquet", samples

    # 2. Fallback: manifest.jsonl / labels.jsonl or paired *.png/*.jpg + *.txt files (recursive)
    for manifest_name in ("labels.jsonl", "manifest.jsonl"):
        for mpath in sorted(ref_dir.rglob(manifest_name)):
            for line in mpath.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    gt = _strip_ocr_ws(str(rec.get("text") or rec.get("label") or ""))
                    img_rel = rec.get("image") or rec.get("path")
                    if not gt or not img_rel:
                        continue
                    img_path = Path(img_rel) if Path(img_rel).is_absolute() else (mpath.parent / str(img_rel))
                    if img_path.exists():
                        arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.uint8)
                        samples.append((arr, gt))
                except Exception:
                    continue
                if len(samples) >= max_lines:
                    return "real_human_manifest", samples
            if samples:
                return "real_human_manifest", samples

    img_files = sorted(
        p for p in ref_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}
    )
    for img_path in img_files:
        txt_path = img_path.with_suffix(".txt")
        if not txt_path.exists():
            continue
        gt = _strip_ocr_ws(txt_path.read_text(encoding="utf-8"))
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

    refs: list[str] = []
    hyps: list[str] = []
    for img_u8, gt_text in samples:
        pred = ocr.recognize_text(img_u8)
        if pred is not None:
            refs.append(_strip_ocr_ws(gt_text))
            hyps.append(_strip_ocr_ws(pred))

    if not refs:
        return {
            "status": "unavailable",
            "reason": "ocr_returned_no_predictions",
            "ocr_backend": ocr.backend_name,
            "provenance": provenance,
            "num_lines": 0,
            "real_human_cer": None,
            "real_human_car": None,
        }

    micro_cer = float(compute_cer(refs, hyps))
    micro_car = float(max(0.0, min(1.0, 1.0 - micro_cer)))
    return {
        "status": "ok",
        "reason": "evaluated",
        "ocr_backend": ocr.backend_name,
        "provenance": provenance,
        "num_lines": len(refs),
        "real_human_cer": round(micro_cer, 6),
        "real_human_car": round(micro_car, 6),
    }


def _extract_handwritten_line_targets(
    graph: DocumentGraph,
) -> list[tuple[int, str, set[int], np.ndarray]]:
    """Extract handwritten ``LINE`` targets (with descendant glyph ids & bounding boxes)."""
    n = graph.num_nodes
    children: dict[int, list[int]] = {}
    for nid in range(n):
        pid = int(graph.parent_id[nid])
        if pid >= 0:
            children.setdefault(pid, []).append(nid)

    def _descendants(root_id: int) -> list[int]:
        out: list[int] = []
        stack = [root_id]
        visited: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            out.append(cur)
            stack.extend(children.get(cur, ()))
        return out

    targets: list[tuple[int, str, set[int], np.ndarray]] = []
    for nid in range(n):
        if int(graph.node_type[nid]) != int(NodeType.LINE):
            continue
        if int(graph.constraints[nid]) & int(ConstraintFlag.TEMPLATE_LOCKED):
            continue
        desc = _descendants(nid)
        glyph_ids = [
            g
            for g in desc
            if int(graph.node_type[g]) == int(NodeType.GLYPH)
            and not (int(graph.constraints[g]) & int(ConstraintFlag.TEMPLATE_LOCKED))
        ]
        if not glyph_ids:
            continue
        order_arr = getattr(graph, "order_in_parent", None)
        glyph_ids.sort(
            key=lambda g: (
                float(graph.box_xyxy_mm[g, 0]),
                int(order_arr[g]) if order_arr is not None else g,
            )
        )
        gt_text = _strip_ocr_ws("".join(graph.content_of(g) for g in glyph_ids))
        if len(gt_text) < 2:
            continue
        boxes = np.asarray(graph.box_xyxy_mm[glyph_ids], dtype=np.float32)
        bbox = np.array(
            [boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()],
            dtype=np.float32,
        )
        targets.append((nid, gt_text, set(desc), bbox))

    targets.sort(key=lambda item: (float(item[3][1]), float(item[3][0])))
    return targets


def _slice_motor_ir_for_crop(
    motor_ir: MotorIR,
    member_nodes: set[int],
    origin_xy_mm: tuple[float, float],
) -> MotorIR | None:
    """Slice ``MotorIR`` segments belonging to ``member_nodes`` and shift into crop coordinates."""
    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    mask = np.isin(seg_nodes, list(member_nodes))
    if not bool(mask.any()):
        return None
    bezier = np.asarray(motor_ir.bezier_mm[mask], dtype=np.float32).copy()
    bezier[..., 0] -= float(origin_xy_mm[0])
    bezier[..., 1] -= float(origin_xy_mm[1])
    return MotorIR(
        node_id=seg_nodes[mask].copy(),
        stroke_id=np.asarray(motor_ir.stroke_id[mask], dtype=np.int32).copy(),
        operation=np.asarray(motor_ir.operation[mask], dtype=np.uint8).copy(),
        bezier_mm=bezier,
        duration_ms=np.asarray(motor_ir.duration_ms[mask], dtype=np.float32).copy(),
        time_warp=np.asarray(motor_ir.time_warp[mask], dtype=np.float32).copy(),
        pressure=np.asarray(motor_ir.pressure[mask], dtype=np.float32).copy(),
        tilt_xy=np.asarray(motor_ir.tilt_xy[mask], dtype=np.float32).copy(),
        nib_angle=np.asarray(motor_ir.nib_angle[mask], dtype=np.float32).copy(),
        observation=np.asarray(motor_ir.observation[mask], dtype=np.uint8).copy(),
        confidence=np.asarray(motor_ir.confidence[mask], dtype=np.float32).copy(),
    )


def evaluate_cropped_line_ocr(
    ocr: PluggableOCR,
    graph: DocumentGraph,
    motor_ir: MotorIR,
    material: MaterialPosterior,
    *,
    line_dpi: int = 300,
    seed: int = 42,
    device: torch.device | str = "cpu",
    max_lines: int = 24,
) -> dict[str, Any]:
    """Render tight 300 DPI white-paper crops for each handwritten ``LINE`` and run frozen OCR.

    Matches the cropped single-line format & resolution of ``CASIA-HWDB2-line`` so
    route CAR vs real-human OCR ceiling (``ΔCAR``) is strictly apples-to-apples!
    """
    if not ocr.available:
        return {
            "status": "unavailable",
            "line_dpi": line_dpi,
            "num_lines": 0,
            "cer": None,
            "car": None,
            "samples": [],
        }

    targets = _extract_handwritten_line_targets(graph)[:max_lines]
    if not targets:
        return {
            "status": "no_line_targets",
            "line_dpi": line_dpi,
            "num_lines": 0,
            "cer": None,
            "car": None,
            "samples": [],
        }

    refs: list[str] = []
    hyps: list[str] = []
    sample_logs: list[dict[str, Any]] = []
    pad_x_mm = 5.0
    pad_y_mm = 3.5

    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    ops = np.asarray(motor_ir.operation, dtype=np.uint8)
    draw_mask = ops == int(Operation.DRAW)

    for lid, gt_text, member_ids, box in targets:
        # Expand crop box cleanly to cover all contact Bézier control points of this line
        sel = np.isin(seg_nodes, list(member_ids)) & draw_mask
        x0, y0, x1, y1 = [float(v) for v in box]
        if bool(sel.any()):
            pts = np.asarray(motor_ir.bezier_mm[sel], dtype=np.float32).reshape(-1, 2)
            x0 = min(x0, float(pts[:, 0].min()))
            y0 = min(y0, float(pts[:, 1].min()))
            x1 = max(x1, float(pts[:, 0].max()))
            y1 = max(y1, float(pts[:, 1].max()))

        crop_origin = (x0 - pad_x_mm, y0 - pad_y_mm)
        crop_w_mm = max(12.0, (x1 - x0) + 2.0 * pad_x_mm)
        crop_h_mm = max(8.0, (y1 - y0) + 2.0 * pad_y_mm)

        line_ir = _slice_motor_ir_for_crop(motor_ir, member_ids, crop_origin)
        if line_ir is None:
            continue

        res_line = render(
            line_ir,
            material,
            template=None,
            mode="print",
            dpi=line_dpi,
            seed=seed + lid,
            page_size_mm=(crop_w_mm, crop_h_mm),
            device=device,
        )
        pred_raw = ocr.recognize_text(res_line.image_uint8)
        if pred_raw is None:
            continue
        pred = _strip_ocr_ws(pred_raw)
        refs.append(gt_text)
        hyps.append(pred)
        if len(sample_logs) < 6:
            sample_logs.append(
                {
                    "line_node_id": lid,
                    "gt": gt_text,
                    "pred": pred,
                    "cer": round(character_error_rate(gt_text, pred), 4),
                }
            )

    if not refs:
        return {
            "status": "ocr_returned_no_predictions",
            "line_dpi": line_dpi,
            "num_lines": 0,
            "cer": None,
            "car": None,
            "samples": [],
        }

    micro_cer = float(compute_cer(refs, hyps))
    micro_car = float(max(0.0, min(1.0, 1.0 - micro_cer)))
    return {
        "status": "ok",
        "line_dpi": line_dpi,
        "num_lines": len(refs),
        "cer": round(micro_cer, 6),
        "car": round(micro_car, 6),
        "samples": sample_logs,
    }


# ---------------------------------------------------------------------------
# Frozen EvalHumanDetector Authenticity & 7 Physical Forensics Evaluator
# ---------------------------------------------------------------------------


def _load_eval_strips_from_path(
    path_or_dir: str | Path | None,
    *,
    max_strips: int = 64,
    seed: int = 42,
) -> list[np.ndarray]:
    """Load `(96, 512)` ink strips from an `.npz` cache, Parquet shards, or raw image folder."""
    if path_or_dir is None:
        return []
    p = Path(path_or_dir)
    if not p.exists():
        return []

    strips: list[np.ndarray] = []
    rng = np.random.default_rng(seed)

    def _read_npz(npz_p: Path) -> None:
        try:
            with np.load(npz_p, allow_pickle=False) as z:
                arr = None
                for k in ("strips", "images", "data", "arr_0"):
                    if k in z:
                        arr = z[k]
                        break
                if arr is None and z.files:
                    arr = z[z.files[0]]
                if arr is None:
                    return
                arr = np.asarray(arr)
                if arr.ndim == 4 and arr.shape[1] == 1:
                    arr = arr[:, 0]
                elif arr.ndim == 4 and arr.shape[-1] == 1:
                    arr = arr[..., 0]
                if arr.ndim != 3:
                    return
                order = rng.permutation(arr.shape[0]) if arr.shape[0] > max_strips else np.arange(arr.shape[0])
                for i in order:
                    if len(strips) >= max_strips:
                        break
                    item = arr[int(i)].astype(np.float32)
                    if item.max() > 1.5:
                        item = item / 255.0
                    item = np.clip(item, 0.0, 1.0)
                    if item.shape != (96, 512):
                        item = normalize_image_to_ink_strip(item, already_ink_absorption=True)
                    if float(item.mean()) >= 0.006:
                        strips.append(item)
        except Exception:
            pass

    if p.is_file() and p.suffix.lower() == ".npz":
        _read_npz(p)
        return strips

    for npz_p in sorted(p.rglob("*.npz")):
        _read_npz(npz_p)
        if len(strips) >= max_strips:
            return strips

    if len(strips) < max_strips:
        _, samples = _iter_real_human_ocr_samples(p, max_lines=max_strips - len(strips), seed=seed)
        for img_u8, _ in samples:
            strips.append(normalize_image_to_ink_strip(img_u8, already_ink_absorption=False))

    if len(strips) < max_strips and p.is_dir():
        for ip in sorted(p.rglob("*")):
            if len(strips) >= max_strips:
                break
            if ip.is_file() and ip.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                try:
                    im = Image.open(ip).convert("L")
                    st = normalize_image_to_ink_strip(im, already_ink_absorption=False)
                    if float(st.mean()) >= 0.008:
                        strips.append(st)
                except Exception:
                    continue
    return strips


@torch.no_grad()
def _score_strips_authenticity(
    strips: Sequence[np.ndarray],
    detector: EvalHumanDetector | None,
    device: torch.device,
) -> tuple[float | None, dict[str, float]]:
    """Compute mean frozen ``EvalHumanDetector`` ``P_human`` and 7 physical forensics."""
    if not strips:
        return None, {}
    batch_np = np.stack(strips, axis=0).astype(np.float32)  # [N, 96, 512]
    xb = torch.from_numpy(batch_np).unsqueeze(1).to(device)
    for_t = extract_human_forensics(xb).float().cpu().numpy()
    forensics = {
        name: round(float(for_t[:, idx].mean()), 5)
        for idx, name in enumerate(FORENSIC_FEATURE_NAMES)
    }
    if detector is None:
        return None, forensics
    probs: list[np.ndarray] = []
    for s in range(0, xb.shape[0], 32):
        out = detector(xb[s : s + 32])
        probs.append(out["prob_human"].float().cpu().numpy())
    p_mean = float(np.concatenate(probs, axis=0).mean())
    return round(p_mean, 5), forensics


def evaluate_route_human_authenticity(
    graph: DocumentGraph,
    motor_ir: MotorIR,
    material: MaterialPosterior,
    detector: EvalHumanDetector | None,
    *,
    line_dpi: int = 200,
    seed: int = 42,
    device: torch.device,
    max_lines: int = 16,
) -> dict[str, Any]:
    """Render tight line strips `(96, 512)` for a route and score via frozen EvalHumanDetector + 7 forensics."""
    targets = _extract_handwritten_line_targets(graph)[:max_lines]
    if not targets:
        return {"num_lines": 0, "p_human_mean": None, "forensics": {}}

    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    ops = np.asarray(motor_ir.operation, dtype=np.uint8)
    draw_mask = ops == int(Operation.DRAW)
    pad_x_mm, pad_y_mm = 4.0, 2.5

    strips: list[np.ndarray] = []
    for lid, _gt_text, member_ids, box in targets:
        sel = np.isin(seg_nodes, list(member_ids)) & draw_mask
        x0, y0, x1, y1 = [float(v) for v in box]
        if bool(sel.any()):
            pts = np.asarray(motor_ir.bezier_mm[sel], dtype=np.float32).reshape(-1, 2)
            x0 = min(x0, float(pts[:, 0].min()))
            y0 = min(y0, float(pts[:, 1].min()))
            x1 = max(x1, float(pts[:, 0].max()))
            y1 = max(y1, float(pts[:, 1].max()))
        crop_origin = (x0 - pad_x_mm, y0 - pad_y_mm)
        crop_w_mm = max(12.0, (x1 - x0) + 2.0 * pad_x_mm)
        crop_h_mm = max(8.0, (y1 - y0) + 2.0 * pad_y_mm)
        line_ir = _slice_motor_ir_for_crop(motor_ir, member_ids, crop_origin)
        if line_ir is None:
            continue
        res_line = render(
            line_ir,
            material,
            template=None,
            mode="print",
            dpi=line_dpi,
            seed=seed + lid,
            page_size_mm=(crop_w_mm, crop_h_mm),
            device=device,
        )
        strips.append(normalize_image_to_ink_strip(res_line.image_uint8, already_ink_absorption=False))

    p_mean, forensics = _score_strips_authenticity(strips, detector, device)
    return {
        "num_lines": len(strips),
        "p_human_mean": p_mean,
        "forensics": forensics,
    }


# ---------------------------------------------------------------------------
# Checkpoint Loading Helpers (Flexible State-Dict Extraction)
# ---------------------------------------------------------------------------


def _load_state_dict_flexible(
    module: torch.nn.Module,
    ckpt_path: str | Path | None,
    *,
    device: torch.device,
    keys: Sequence[str] = (
        "model_state_dict",
        "pipeline",
        "pipeline_state_dict",
        "verifier_state_dict",
        "state_dict",
        "model",
    ),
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


def _load_motorflow_checkpoint(
    mfl: MotorFlowModel,
    ckpt_path: str | Path | None,
    *,
    device: torch.device,
) -> str:
    """Load Phase 1 or Phase 3 MotorFlow weights (`motorflow_best.pt` / `motorflow_stage_flow.pt`) with `strict=False`."""
    if ckpt_path is None:
        return "untrained_init"
    path = Path(ckpt_path)
    if path.is_dir():
        for cand in (
            "motorflow_best.pt",
            "motorflow_stage_flow.pt",
            "motorflow_latest.pt",
            "best.pt",
            "latest.pt",
        ):
            if (path / cand).is_file():
                path = path / cand
                break
    return _load_state_dict_flexible(
        mfl,
        path,
        device=device,
        keys=(
            "model_state_dict",
            "motorflow_state_dict",
            "state_dict",
            "model",
        ),
    )


def _call_model_generate(
    model: torch.nn.Module,
    graph: DocumentGraph,
    writer: WriterPosterior,
    *,
    seed: int,
    casualness: float = 1.0,
) -> MotorIR:
    """Invoke ``model.generate(...)`` forwarding ``casualness`` whenever supported by the route."""
    kwargs: dict[str, Any] = {"seed": int(seed)}
    try:
        params = inspect.signature(model.generate).parameters
        if "casualness" in params:
            kwargs["casualness"] = float(casualness)
    except Exception:
        pass
    return model.generate(graph, writer, **kwargs)


def _load_motorhybrid_checkpoints(
    mh: MotorHybridModel,
    *,
    hybrid_ckpt: str | Path | None,
    motorfield_ckpt: str | Path | None,
    device: torch.device,
) -> str:
    """Load MotorHybrid weights cleanly from standalone `hybrid_best.pt` and/or `--motorfield-ckpt`."""
    parts: list[str] = []
    if motorfield_ckpt is not None:
        mf_path = Path(motorfield_ckpt)
        if mf_path.exists():
            m_bb, u_bb = mh.load_motorfield_checkpoint(mf_path, map_location=device, strict=False)
            parts.append(f"backbone:{mf_path.name}(missing={len(m_bb)},unexpected={len(u_bb)})")
        else:
            parts.append(f"backbone_missing:{mf_path}")

    if hybrid_ckpt is not None:
        h_path = Path(hybrid_ckpt)
        if not h_path.exists():
            parts.append(f"hybrid_missing:{h_path}")
        else:
            payload = torch.load(h_path, map_location=device, weights_only=False)
            if isinstance(payload, Mapping):
                state = None
                for k in ("model_state_dict", "state_dict", "model", "hybrid_state_dict"):
                    if k in payload and isinstance(payload[k], Mapping):
                        state = payload[k]
                        break
                if state is None:
                    state = payload
            else:
                raise ValueError(f"Unsupported MotorHybrid checkpoint payload at {h_path}: {type(payload)!r}")

            has_hybrid_prefix = any(
                str(k).startswith("backbone.") or str(k).startswith("residual_flow.")
                for k in state.keys()
            )
            if has_hybrid_prefix:
                has_backbone_keys = any(str(k).startswith("backbone.") for k in state.keys())
                missing, unexpected = mh.load_state_dict(state, strict=False)
                if not has_backbone_keys:
                    # Residual-only prefixed dict keeps already-loaded backbone intact
                    missing = [k for k in missing if not k.startswith("backbone.")]
                parts.append(f"loaded:{h_path.name}(missing={len(missing)},unexpected={len(unexpected)})")
            else:
                missing, unexpected = mh.residual_flow.load_state_dict(state, strict=False)
                parts.append(f"loaded_residual:{h_path.name}(missing={len(missing)},unexpected={len(unexpected)})")

    return "+".join(parts) if parts else "untrained_init"


def _mask_reference_batch_budget(ref_batch: ReferenceBatch, budget: int) -> ReferenceBatch:
    """Slice/mask a ReferenceBatch so at most ``budget`` valid patches remain active."""
    rb = ref_batch.to_torch()
    rgb = rb.rgb.clone()
    hw = rb.handwriting.clone()
    occ = rb.occlusion.clone()
    valid = rb.valid.clone().bool()
    boxes = rb.box_xyxy.clone()
    line_id = rb.line_id.clone()
    content_id = rb.content_id.clone()
    content_conf = rb.content_conf.clone()
    skeleton = rb.skeleton.clone() if rb.skeleton is not None else None

    for b_i in range(valid.shape[0]):
        v_idx = torch.nonzero(valid[b_i], as_tuple=False).flatten()
        if v_idx.numel() > budget:
            drop_idx = v_idx[budget:]
            valid[b_i, drop_idx] = False
            rgb[b_i, drop_idx] = 1.0
            hw[b_i, drop_idx] = 0.0
            occ[b_i, drop_idx] = 0.0
            if skeleton is not None:
                skeleton[b_i, drop_idx] = 0.0

    return ReferenceBatch(
        rgb=rgb,
        handwriting=hw,
        occlusion=occ,
        valid=valid,
        box_xyxy=boxes,
        line_id=line_id,
        content_id=content_id,
        content_conf=content_conf,
        skeleton=skeleton,
        line_features=rb.line_features.clone() if rb.line_features is not None else None,
        line_valid=rb.line_valid.clone() if rb.line_valid is not None else None,
    )


def _compose_real_lines_to_photo(lines: Sequence[np.ndarray]) -> np.ndarray:
    """Stack 2-4 real handwritten line images onto a clean A4-like photo sheet for enrollment."""
    target_w = 960
    pad_x = 36
    pad_y = 28
    line_gap = 26
    resized_lines: list[Image.Image] = []
    for arr in lines:
        im = Image.fromarray(arr).convert("RGB")
        scale = min(1.0, float(target_w - 2 * pad_x) / float(max(im.width, 1)))
        new_w = max(32, int(round(im.width * scale)))
        new_h = max(24, int(round(im.height * scale)))
        resized_lines.append(im.resize((new_w, new_h), Image.BILINEAR))

    total_h = pad_y * 2 + sum(im.height for im in resized_lines) + line_gap * max(len(resized_lines) - 1, 0)
    canvas = Image.new("RGB", (target_w, max(240, total_h)), (248, 247, 243))
    y = pad_y
    for im in resized_lines:
        canvas.paste(im, (pad_x, y))
        y += im.height + line_gap
    return np.asarray(canvas, dtype=np.uint8)


def _load_real_writer_photos(
    *,
    real_writer_photos: Sequence[str] | None,
    real_writer_dir: str | Path | None,
    real_ocr_ref_dir: str | Path | None,
    enrollment_ckpt_provided: bool,
    num_writers: int,
    smoke: bool,
    seed: int,
) -> tuple[str, list[np.ndarray]]:
    """Load real unseen-writer reference photos (zero fabrication; clean fallback)."""
    photos: list[np.ndarray] = []

    if real_writer_photos:
        for p_str in real_writer_photos:
            p = Path(p_str)
            if p.is_file():
                try:
                    photos.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
                except Exception:
                    continue
        if photos:
            return "real_writer_photos", photos

    if real_writer_dir:
        d = Path(real_writer_dir)
        if d.is_dir():
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
                    try:
                        photos.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
                    except Exception:
                        continue
                    if len(photos) >= max(num_writers, 1):
                        break
            if photos:
                return "real_writer_dir", photos

    # When a real trained enrollment checkpoint is provided on Colab, auto-compose real unseen
    # reference photos directly from held-out CASIA-HWDB2-line test shards (never synthetic!).
    if enrollment_ckpt_provided and not smoke and real_ocr_ref_dir:
        ref_path = Path(real_ocr_ref_dir)
        if ref_path.exists():
            prov, line_samples = _iter_real_human_ocr_samples(
                ref_path, max_lines=max(num_writers * 3, 12), seed=seed + 777
            )
            if len(line_samples) >= 2:
                lines_per_writer = max(1, min(3, len(line_samples) // max(num_writers, 1)))
                for w_i in range(num_writers):
                    start = (w_i * lines_per_writer) % len(line_samples)
                    chunk = [line_samples[(start + k) % len(line_samples)][0] for k in range(lines_per_writer)]
                    photos.append(_compose_real_lines_to_photo(chunk))
                if photos:
                    return f"real_photo_from_{prov}", photos

    return "synthetic_heldout_fallback", []


def _enroll_real_photo_to_ref_batch(
    pipe: EnrollmentPipeline,
    photo_rgb: np.ndarray,
) -> ReferenceBatch:
    """Run real EnrollmentPipeline preprocessing on a photo with safe real-pixel crop fallback."""
    ref_b = pipe.preprocess(photo_rgb).to_torch()
    if int(ref_b.valid.sum().item()) >= 1:
        return ref_b

    # Safe fallback using real 96x96 tiles cropped directly from the photo (still 100% real pixels)
    h, w, _ = photo_rgb.shape
    n_max = 64
    rgb = np.ones((1, n_max, 3, 96, 96), dtype=np.float32)
    hw = np.zeros((1, n_max, 1, 96, 96), dtype=np.float32)
    occ = np.zeros((1, n_max, 1, 96, 96), dtype=np.float32)
    valid = np.zeros((1, n_max), dtype=bool)
    boxes = np.zeros((1, n_max, 4), dtype=np.float32)
    line_id = np.zeros((1, n_max), dtype=np.int32)
    content_id = np.full((1, n_max), -1, dtype=np.int32)
    content_conf = np.zeros((1, n_max), dtype=np.float32)
    tile_h = max(24, min(96, h // 2 if h >= 48 else h))
    tile_w = max(24, min(96, w // 4 if w >= 96 else w))
    idx = 0
    for y0 in range(0, max(1, h - tile_h + 1), max(1, tile_h)):
        for x0 in range(0, max(1, w - tile_w + 1), max(1, tile_w)):
            if idx >= n_max:
                break
            crop = Image.fromarray(photo_rgb[y0 : y0 + tile_h, x0 : x0 + tile_w]).resize((96, 96), Image.BILINEAR)
            arr = np.asarray(crop, dtype=np.float32) / 255.0
            rgb[0, idx] = np.transpose(arr, (2, 0, 1))
            gray = arr.mean(axis=-1)
            hw[0, idx, 0] = np.clip((0.92 - gray) * 1.4, 0.0, 1.0)
            valid[0, idx] = True
            boxes[0, idx] = [float(x0), float(y0), float(x0 + tile_w), float(y0 + tile_h)]
            line_id[0, idx] = y0 // max(1, tile_h)
            idx += 1
        if idx >= n_max:
            break
    if idx == 0:
        crop = Image.fromarray(photo_rgb).resize((96, 96), Image.BILINEAR)
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        rgb[0, 0] = np.transpose(arr, (2, 0, 1))
        hw[0, 0, 0] = np.clip((0.92 - arr.mean(axis=-1)) * 1.4, 0.0, 1.0)
        valid[0, 0] = True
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
    ).to_torch()


def _parse_route_selection(routes_arg: Sequence[str] | None) -> list[str]:
    """Normalize CLI `--routes` into canonical display order."""
    canonical = {
        "motorfield": "MotorField",
        "motorhybrid": "MotorHybrid",
        "hybrid": "MotorHybrid",
        "motorflow": "MotorFlow",
        "motorcode": "MotorCode",
    }
    if not routes_arg:
        return ["MotorField", "MotorHybrid", "MotorFlow", "MotorCode"]
    out: list[str] = []
    for raw in routes_arg:
        for tok in str(raw).split(","):
            key = tok.strip().lower()
            if not key:
                continue
            if key not in canonical:
                raise ValueError(f"Unknown route {tok!r}; expected one of {sorted(canonical)}")
            name = canonical[key]
            if name not in out:
                out.append(name)
    return out or ["MotorField", "MotorHybrid", "MotorFlow", "MotorCode"]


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


@functools.lru_cache(maxsize=1)
def _discover_cjk_font_path() -> str | None:
    """Discover a real CJK TrueType/OpenType font on Linux/Ubuntu/Colab (zero tofu boxes)."""
    candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.otf",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        "/usr/share/fonts/opentype/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
    )
    for path in candidates:
        if Path(path).is_file():
            return path
    # Dynamic fontconfig lookup for any installed Chinese font on Linux/Colab
    for pattern in ("sans:lang=zh", "serif:lang=zh", ":lang=zh-cn"):
        try:
            proc = subprocess.run(
                ["fc-match", "-f", "%{file}", pattern],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            found = proc.stdout.strip()
            if found and Path(found).is_file():
                return found
        except Exception:
            continue
    if Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").is_file():
        return "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return None


def _load_font(size_px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    font_path = _discover_cjk_font_path()
    if font_path is not None:
        try:
            return ImageFont.truetype(font_path, size=size_px)
        except Exception:
            pass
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
    title_font = _load_font(max(12, int(round(5.6 * px_per_mm))))
    heading_font = _load_font(max(10, int(round(3.8 * px_per_mm))))
    cell_font = _load_font(max(9, int(round(3.4 * px_per_mm))))
    tick_font = _load_font(max(8, int(round(2.8 * px_per_mm))))

    for nid in range(graph.num_nodes):
        nt = int(graph.node_type[nid])
        flags = int(graph.constraints[nid])
        is_locked = bool(flags & int(ConstraintFlag.TEMPLATE_LOCKED))
        role = str(graph.payload[nid].get("role", ""))
        x0, y0, x1, y1 = [float(v) * px_per_mm for v in graph.box_xyxy_mm[nid]]
        text = graph.content_of(nid)

        if nt == int(NodeType.REGION) and is_locked and role == "title":
            draw.text((x0, y0), text, fill=(28, 32, 38), font=title_font)
            draw.line([(x0, y1 + 2), (x1, y1 + 2)], fill=(90, 96, 108), width=max(1, dpi // 100))
        elif nt == int(NodeType.REGION) and is_locked and role == "section_heading":
            draw.text((x0, y0), text, fill=(32, 38, 48), font=heading_font)
        elif nt == int(NodeType.CELL):
            if is_locked:
                draw.rectangle([x0, y0, x1, y1], fill=(236, 240, 246), outline=(70, 76, 86), width=1)
                if text:
                    draw.text((x0 + 3, y0 + 3), text, fill=(25, 30, 38), font=cell_font)
            else:
                draw.rectangle([x0, y0, x1, y1], outline=(85, 92, 102), width=1)
        elif nt == int(NodeType.RULE) and is_locked:
            if role == "answer_underline":
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(182, 194, 212), width=1)
            elif graph.payload[nid].get("orientation") == "vertical":
                xm = 0.5 * (x0 + x1)
                draw.line([(xm, y0), (xm, y1)], fill=(80, 86, 96), width=1)
            else:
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

    # 1. Load optional real StrokeBank cache (shared identically across all 3 routes!)
    stroke_bank = None
    stroke_bank_status = "builtin_fallback"
    sb_candidate: Path | None = None
    if args.stroke_bank:
        sb_candidate = Path(args.stroke_bank)
    elif not args.smoke:
        default_sb = Path("/content/openwriting/processed/stroke_bank_real.npz")
        if default_sb.is_file():
            sb_candidate = default_sb
    if sb_candidate is not None and sb_candidate.is_file():
        from openwriting.models.shared.stroke_bank import StrokeBank

        sb = StrokeBank()
        sb.load_cache(sb_candidate)
        stroke_bank = sb
        stroke_bank_status = f"loaded:{sb_candidate.name}"
    elif args.stroke_bank:
        stroke_bank_status = f"missing:{args.stroke_bank}"

    # 2. Load Enrollment, selected Generator Routes (up to 4: MotorField, MotorHybrid, MotorFlow, MotorCode),
    #    and Frozen Independent WriterVerifier
    selected_routes = _parse_route_selection(getattr(args, "routes", None))
    pipe = EnrollmentPipeline(preset=preset).to(device).eval()

    routes: dict[str, torch.nn.Module] = {}
    ckpt_status: dict[str, str] = {
        "enrollment": _load_state_dict_flexible(pipe, args.enrollment_ckpt, device=device),
    }

    if "MotorField" in selected_routes:
        mf = MotorFieldModel(MotorFieldConfig.from_preset(preset), stroke_bank=stroke_bank).to(device).eval()
        ckpt_status["MotorField"] = _load_state_dict_flexible(mf, args.motorfield_ckpt, device=device)
        routes["MotorField"] = mf

    if "MotorHybrid" in selected_routes:
        mh = MotorHybridModel(MotorHybridConfig.from_preset(preset), stroke_bank=stroke_bank).to(device).eval()
        ckpt_status["MotorHybrid"] = _load_motorhybrid_checkpoints(
            mh,
            hybrid_ckpt=getattr(args, "hybrid_ckpt", None),
            motorfield_ckpt=args.motorfield_ckpt,
            device=device,
        )
        routes["MotorHybrid"] = mh

    if "MotorFlow" in selected_routes:
        mfl = MotorFlowModel(MotorFlowConfig.from_preset(preset)).to(device).eval()
        if stroke_bank is not None and hasattr(mfl, "stroke_bank"):
            mfl.stroke_bank = stroke_bank
        ckpt_status["MotorFlow"] = _load_motorflow_checkpoint(mfl, args.motorflow_ckpt, device=device)
        routes["MotorFlow"] = mfl

    if "MotorCode" in selected_routes:
        mc = MotorCodeModel(MotorCodeConfig.from_preset(preset)).to(device).eval()
        if stroke_bank is not None and hasattr(mc, "executor") and hasattr(mc.executor, "stroke_bank"):
            mc.executor.stroke_bank = stroke_bank
        ckpt_status["MotorCode"] = _load_state_dict_flexible(mc, args.motorcode_ckpt, device=device)
        routes["MotorCode"] = mc

    verifier_preset = "tiny" if (args.smoke or args.verifier_preset == "tiny") else args.verifier_preset
    verifier = WriterVerifier(VerifierConfig.from_preset(verifier_preset)).to(device).eval()  # type: ignore[arg-type]
    ckpt_status["WriterVerifier"] = _load_state_dict_flexible(verifier, args.verifier_ckpt, device=device)
    ckpt_status["StrokeBank"] = stroke_bank_status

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

    # Optional Frozen Disjoint EvalHumanDetector (P_human + Beat-AI margin vs held-out NanoBanana3/AI)
    eval_detector: EvalHumanDetector | None = None
    eval_det_ckpt = getattr(args, "eval_human_detector_ckpt", None)
    if eval_det_ckpt and Path(eval_det_ckpt).is_file():
        eval_detector = load_eval_human_detector(eval_det_ckpt, device=device)
        ckpt_status["EvalHumanDetector"] = f"loaded:{Path(eval_det_ckpt).name}"
    elif eval_det_ckpt:
        ckpt_status["EvalHumanDetector"] = f"missing:{eval_det_ckpt}"
    else:
        ckpt_status["EvalHumanDetector"] = "not_provided"

    eval_ai_path: str | Path | None = getattr(args, "eval_ai_dir", None)
    if eval_ai_path is None and eval_detector is not None and not args.smoke:
        default_ai_npz = Path("/content/openwriting/raw/ai_handwriting/eval_ai_strips.npz")
        default_ai_dir = Path("/content/openwriting/raw/ai_handwriting/eval_ai")
        if default_ai_npz.is_file():
            eval_ai_path = default_ai_npz
        elif default_ai_dir.is_dir():
            eval_ai_path = default_ai_dir

    eval_ai_strips = _load_eval_strips_from_path(eval_ai_path, max_strips=64, seed=args.seed + 501)
    eval_ai_p_human, eval_ai_forensics = _score_strips_authenticity(eval_ai_strips, eval_detector, device)

    real_human_strips: list[np.ndarray] = []
    if eval_detector is not None and not args.smoke and args.real_ocr_ref_dir:
        real_human_strips = _load_eval_strips_from_path(args.real_ocr_ref_dir, max_strips=64, seed=args.seed + 502)
    real_human_p_human, real_human_forensics = _score_strips_authenticity(real_human_strips, eval_detector, device)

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

    # 3. E02 Enrollment scaling across 20 / 30 / 50 char budgets + real/held-out writers
    e02_res = run_e02_enrollment_fidelity(
        encode_fn=lambda ref: pipe.encode(ref.to(device) if hasattr(ref, "to") else ref, seed=args.seed)
    )
    e05_res = run_e05_material_and_physics(
        r0_fd_check_fn=_r0_fd_check,
        r1_resample_check_fn=_r1_resample_check,
        pen_render_fn=_render_pen_tile,
    )

    enroll_source_prov, real_photos = _load_real_writer_photos(
        real_writer_photos=getattr(args, "real_writer_photos", None),
        real_writer_dir=getattr(args, "real_writer_dir", None),
        real_ocr_ref_dir=args.real_ocr_ref_dir,
        enrollment_ckpt_provided=bool(args.enrollment_ckpt and Path(args.enrollment_ckpt).exists()),
        num_writers=num_writers,
        smoke=args.smoke,
        seed=args.seed,
    )

    real_photo_ref_batches: list[ReferenceBatch] = []
    if real_photos:
        for w_idx in range(num_writers):
            photo = real_photos[w_idx % len(real_photos)]
            real_photo_ref_batches.append(_enroll_real_photo_to_ref_batch(pipe, photo))

    enroll_fn = getattr(pipe, "enroll", None) if callable(getattr(pipe, "enroll", None)) else pipe.encode

    enrolled_writers: dict[tuple[int, int], tuple[WriterPosterior, MaterialPosterior, np.ndarray]] = {}
    enrollment_scaling: dict[int, dict[str, float]] = {}

    for budget in enroll_budgets:
        logvars: list[float] = []
        evidences: list[float] = []
        for w_idx in range(num_writers):
            if real_photo_ref_batches:
                ref_b = _mask_reference_batch_budget(real_photo_ref_batches[w_idx], budget).to(device)
            else:
                ref_b = build_heldout_writer_reference_batch(w_idx, budget, seed=args.seed).to(device)
            with torch.no_grad():
                wp, mp = enroll_fn(ref_b, seed=args.seed)
                # Extract independent frozen verifier embedding directly on enrollment reference patches!
                ref_emb = verifier(ref_b.rgb, patch_mask=ref_b.valid)[0].detach().cpu().numpy()
            enrolled_writers[(w_idx, budget)] = (wp, mp, ref_emb)
            logvars.append(float(torch.as_tensor(wp.gesture_logvar).mean().item()))
            evidences.append(float(torch.as_tensor(wp.gesture_evidence).sum().item()))
        enrollment_scaling[budget] = {
            "mean_gesture_logvar": float(np.mean(logvars)),
            "mean_gesture_evidence": float(np.mean(evidences)),
        }

    # 4. Run ALL SELECTED ROUTES on identical held-out writers & identical DocumentGraph!
    route_order = list(routes.keys())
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
        same_cosines: list[float] = []
        diff_cosines: list[float] = []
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
                    ir = _call_model_generate(
                        model,
                        graph,
                        wp,
                        seed=args.seed + w_idx,
                        casualness=float(getattr(args, "casualness", 1.0)),
                    )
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
                        ir_rep = _call_model_generate(
                            model,
                            graph,
                            wp,
                            seed=args.seed + w_idx,
                            casualness=float(getattr(args, "casualness", 1.0)),
                        )
                    det_all = bool(
                        np.allclose(ir.bezier_mm, ir_rep.bezier_mm, atol=1e-5)
                        and np.array_equal(ir.operation, ir_rep.operation)
                    )
                    rep_ir = ir
                    rep_mat = mp

                # Frozen independent WriterVerifier LLR & cosine style similarity
                p_t, pm_t, r_t, rm_t = build_verifier_inputs_from_motor_ir(ir)
                with torch.no_grad():
                    gen_emb = verifier(
                        p_t.to(device), r_t.to(device), patch_mask=pm_t.to(device), rhythm_mask=rm_t.to(device)
                    )[0].cpu().numpy()
                same_res = scorer.score_pair(ref_emb, gen_emb)
                same_llrs.append(same_res.llr)
                same_cosines.append(same_res.cosine_similarity)
                if num_writers >= 2:
                    other_idx = (w_idx + 1) % num_writers
                    _, _, other_emb = enrolled_writers[(other_idx, budget)]
                    diff_res = scorer.score_pair(other_emb, gen_emb)
                    diff_llrs.append(diff_res.llr)
                    diff_cosines.append(diff_res.cosine_similarity)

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

        # Optional pluggable real OCR evaluation:
        # 1) Primary (apples-to-apples with CASIA-HWDB2-line): per-line 300 DPI tight-crop OCR
        # 2) Secondary diagnostic: full-page handwriting-only (template=None) OCR
        line_ocr_res = evaluate_cropped_line_ocr(
            ocr,
            graph,
            rep_ir,
            rep_mat,
            line_dpi=(150 if args.smoke else 300),
            seed=args.seed,
            device=device,
        )
        full_page_ocr_cer: float | None = None
        if ocr.available and expected_text:
            res_ocr = render(
                rep_ir,
                rep_mat,
                template=None,
                mode="print",
                dpi=dpi,
                seed=args.seed,
                page_size_mm=(210.0, 297.0),
                device=device,
            )
            ocr_text = ocr.recognize_text(res_ocr.image_uint8)
            if ocr_text is not None:
                full_page_ocr_cer = character_error_rate(_strip_ocr_ws(expected_text), _strip_ocr_ws(ocr_text))
                ocr_cers.append(full_page_ocr_cer)

        # Frozen EvalHumanDetector P_human + 7 physical forensic signatures
        auth_res = evaluate_route_human_authenticity(
            graph,
            rep_ir,
            rep_mat,
            eval_detector,
            line_dpi=(120 if args.smoke else 200),
            seed=args.seed,
            device=device,
        )
        route_p_human = auth_res["p_human_mean"]
        beat_ai_margin = (
            round(route_p_human - eval_ai_p_human, 5)
            if (route_p_human is not None and eval_ai_p_human is not None)
            else None
        )
        gap_vs_real_p = (
            round(route_p_human - real_human_p_human, 5)
            if (route_p_human is not None and real_human_p_human is not None)
            else None
        )

        e03_rep = run_e03_structural_fidelity(graph, rep_ir)
        pdf_w, pdf_h = read_pdf_page_size_mm(pdf_path)

        mean_lat = float(np.mean(latencies_ms))
        mean_drep = float(np.mean(d_repeats))
        mean_same_llr = float(np.mean(same_llrs))
        mean_diff_llr = float(np.mean(diff_llrs)) if diff_llrs else 0.0
        mean_same_cos = float(np.mean(same_cosines))
        mean_diff_cos = float(np.mean(diff_cosines)) if diff_cosines else 0.0

        subtitle = (
            f"9/9={invariants_pass}/{total_runs} | Drep={mean_drep:.3f} | "
            f"cos={mean_same_cos:.3f} | {mean_lat:.0f}ms"
        )
        print_panels.append((f"{route_name} (Print)", res_print.image, subtitle))
        photo_panels.append((f"{route_name} (Photo)", res_photo.image, subtitle))

        # Use cropped-line 300 DPI CER as primary metric when available (apples-to-apples with CASIA-HWDB2-line!)
        route_ocr_cer = (
            line_ocr_res["cer"]
            if line_ocr_res["cer"] is not None
            else (float(np.mean(ocr_cers)) if ocr_cers else None)
        )
        ocr_delta = compute_delta_car(route_ocr_cer, human_ocr_ceiling["real_human_cer"])
        full_page_ocr_car = (
            None if full_page_ocr_cer is None else float(max(0.0, min(1.0, 1.0 - full_page_ocr_cer)))
        )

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
            "verifier_same_writer_cosine_mean": mean_same_cos,
            "verifier_cross_writer_cosine_mean": mean_diff_cos,
            "verifier_delta_cosine": mean_same_cos - mean_diff_cos,
            "ocr_backend": ocr.backend_name,
            "ocr_cer": route_ocr_cer,
            "ocr_car": ocr_delta["route_car"],
            "ocr_cropped_line_300dpi": line_ocr_res,
            "ocr_full_page_cer": full_page_ocr_cer,
            "ocr_full_page_car": full_page_ocr_car,
            "ocr_real_human_car": ocr_delta["real_human_car"],
            "ocr_delta_car_vs_human": ocr_delta["delta_car"],
            "ocr_delta_cer_vs_human": ocr_delta["delta_cer"],
            "p_human_eval_detector": route_p_human,
            "beat_ai_p_human_margin": beat_ai_margin,
            "gap_vs_real_human_p": gap_vs_real_p,
            "human_forensics": auth_res["forensics"],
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
        "casualness": float(getattr(args, "casualness", 1.0)),
        "num_writers": num_writers,
        "enrollment_source_provenance": enroll_source_prov,
        "char_budgets": enroll_budgets,
        "eval_gen_budgets": gen_budgets,
        "route_order": route_order,
        "checkpoints": ckpt_status,
        "calibrator": calibrator_status,
        "ocr_backend": ocr.backend_name,
        "ocr_real_human_ceiling": human_ocr_ceiling,
        "human_authenticity_eval": {
            "detector_loaded": eval_detector is not None,
            "detector_status": ckpt_status["EvalHumanDetector"],
            "real_human_num_strips": len(real_human_strips),
            "real_human_p_human": real_human_p_human,
            "real_human_forensics": real_human_forensics,
            "eval_ai_source": str(eval_ai_path) if eval_ai_path is not None else None,
            "eval_ai_num_strips": len(eval_ai_strips),
            "eval_ai_p_human": eval_ai_p_human,
            "eval_ai_forensics": eval_ai_forensics,
        },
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

    # 6. Write benchmark_report.md (dynamic columns supporting all 4 routes: MotorField, MotorHybrid, MotorFlow, MotorCode)
    route_titles = {
        "MotorField": "Route C: MotorField",
        "MotorHybrid": "Route C+A: MotorHybrid",
        "MotorFlow": "Route A: MotorFlow",
        "MotorCode": "Route B: MotorCode",
    }
    header_cols = " | ".join(route_titles.get(r, r) for r in route_order)
    sep_cols = " | ".join("-" * max(len(route_titles.get(r, r)), 10) for r in route_order)
    md: list[str] = [
        f"# OpenWriting-Bench: {len(route_order)}-Route Head-to-Head Race Report",
        "",
        f"- **Status**: **{'PASS' if overall_pass else 'FAIL'}** | Preset: `{preset}` | Document: `{graph_name}` | Device: `{device}`",
        f"- **Writers / Budgets**: `{num_writers}` held-out writers (`{enroll_source_prov}`) × `{enroll_budgets}` chars | OCR: `{ocr.backend_name}` | Elapsed: `{results['elapsed_seconds']}s`",
        "",
        "## Head-to-Head Route Comparison",
        "",
        f"| Metric | {header_cols} |",
        f"|--------| {sep_cols} |",
    ]

    def _row(label: str, key: str, fmt: Callable[[Any], str] = str) -> str:
        vals = [fmt(route_agg[r][key]) for r in route_order]
        return f"| {label} | " + " | ".join(vals) + " |"

    human_car_str = (
        "N/A"
        if human_ocr_ceiling["real_human_car"] is None
        else f"{human_ocr_ceiling['real_human_car'] * 100:.2f}%"
    )
    real_p_str = "N/A" if real_human_p_human is None else f"{real_human_p_human:.4f}"
    eval_ai_p_str = "N/A" if eval_ai_p_human is None else f"{eval_ai_p_human:.4f}"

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
            _row("Verifier Cosine (same)", "verifier_same_writer_cosine_mean", lambda v: f"`{v:+.4f}`"),
            _row("Verifier Delta-Cosine", "verifier_delta_cosine", lambda v: f"`{v:+.4f}`"),
            _row("Verifier LLR (same)", "verifier_same_writer_llr_mean", lambda v: f"`{v:.3f}`"),
            _row("Verifier Delta-LLR", "verifier_delta_llr", lambda v: f"`{v:+.3f}`"),
            _row("Cropped-Line 300 DPI OCR CER", "ocr_cer", lambda v: "`N/A (no OCR backend)`" if v is None else f"`{v*100:.2f}%`"),
            _row("Cropped-Line 300 DPI OCR CAR", "ocr_car", lambda v: "`N/A`" if v is None else f"`{v*100:.2f}%`"),
            _row("Full-Page OCR CAR (diag)", "ocr_full_page_car", lambda v: "`N/A`" if v is None else f"`{v*100:.2f}%`"),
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
            _row(
                "P_human (EvalHumanDetector)",
                "p_human_eval_detector",
                lambda v: "`N/A (no detector ckpt)`" if v is None else f"`{v:.4f}`",
            ),
            _row(
                "Beat-AI Margin (vs NanoBanana3/AI)",
                "beat_ai_p_human_margin",
                lambda v: "`N/A`" if v is None else f"`{v:+.4f}`",
            ),
            _row("Forensic: char_height_cv", "human_forensics", lambda d: f"`{d.get('char_height_cv', 0.0):.3f}`"),
            _row("Forensic: spacing_cv", "human_forensics", lambda d: f"`{d.get('spacing_cv', 0.0):.3f}`"),
            _row("Forensic: baseline_ar1_wander", "human_forensics", lambda d: f"`{d.get('baseline_ar1_wander', 0.0):.3f}`"),
            _row("Forensic: repeat_glyph_div", "human_forensics", lambda d: f"`{d.get('repeat_glyph_divergence', 0.0):.3f}`"),
            _row("Latency (ms/page)", "mean_latency_ms_per_page", lambda v: f"`{v:.1f} ms`"),
            _row("Peak VRAM (MB)", "peak_vram_mb", lambda v: f"`{v:.1f} MB`"),
            "",
            "## Human-vs-AI Authenticity Benchmark (`EvalHumanDetector`)",
            "",
            (
                f"- **Detector**: `{ckpt_status['EvalHumanDetector']}` | "
                f"**Real Human `P_human`** (`N={len(real_human_strips)}`): `{real_p_str}` | "
                f"**Held-Out Frontier AI `P_human`** (`N={len(eval_ai_strips)}`): `{eval_ai_p_str}`"
            ),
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
            f"cos={route_agg[r]['verifier_same_writer_cosine_mean']:+.3f}, "
            f"lat={route_agg[r]['mean_latency_ms_per_page']:.0f}ms"
            for r in route_order
        )
    )
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="OpenWriting-Bench head-to-head race across MotorField, MotorHybrid, MotorFlow, and MotorCode."
    )
    p.add_argument("--output-dir", type=str, default="/tmp/openwriting_race")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--verifier-preset", choices=("tiny", "full"), default="full")
    p.add_argument(
        "--routes",
        nargs="+",
        default=None,
        help="Subset of routes to evaluate (default: motorfield motorhybrid motorflow motorcode).",
    )
    p.add_argument("--enrollment-ckpt", type=str, default=None)
    p.add_argument("--motorfield-ckpt", type=str, default=None)
    p.add_argument("--hybrid-ckpt", type=str, default=None, help="MotorHybrid checkpoint (standalone hybrid_best.pt or residual-only).")
    p.add_argument("--motorflow-ckpt", type=str, default=None)
    p.add_argument("--motorcode-ckpt", type=str, default=None)
    p.add_argument("--verifier-ckpt", type=str, default=None)
    p.add_argument("--plda-calibrator", type=str, default=None)
    p.add_argument(
        "--eval-human-detector-ckpt",
        type=str,
        default=None,
        help="Optional frozen disjoint EvalHumanDetector checkpoint for P_human & Beat-AI authenticity scoring.",
    )
    p.add_argument(
        "--eval-ai-dir",
        type=str,
        default=None,
        help="Optional held-out frontier AI strips/images directory or .npz (e.g. eval_ai/ NanoBanana3) for Beat-AI margin.",
    )
    p.add_argument("--stroke-bank", type=str, default=None, help="Path to real StrokeBank .npz cache (auto-detects /content/openwriting/processed/stroke_bank_real.npz).")
    p.add_argument("--real-writer-photos", nargs="+", default=None, help="Optional real unseen-writer reference photo paths to enroll via EnrollmentPipeline.")
    p.add_argument("--real-writer-dir", type=str, default=None, help="Optional directory of real unseen-writer reference photos.")
    p.add_argument("--num-writers", type=int, default=4)
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--casualness", type=float, default=1.0, help="Human casualness dial forwarded to routes supporting casualness (MotorFlow/MotorField/MotorHybrid).")
    p.add_argument("--ocr-backend", choices=("auto", "rapidocr", "cnocr", "paddleocr", "none"), default="auto")
    p.add_argument(
        "--real-ocr-ref-dir",
        type=str,
        default="/content/openwriting/raw/casia_hwdb2_line",
        help="Optional directory of real human handwritten lines (CASIA-HWDB2 parquet or png+txt) for ΔCAR ceiling.",
    )
    p.add_argument("--real-ocr-max-lines", type=int, default=64)
    p.add_argument("--use-full-report", "--full-report", dest="use_full_report", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--smoke", action="store_true", help="Fast local CPU/GPU smoke race across all 4 routes.")
    return p.parse_args(argv)


def main() -> int:
    args = parse_args()
    res = run_three_route_race(args)
    return 0 if res["overall_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
