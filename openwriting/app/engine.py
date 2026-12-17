"""Headless OpenWriting Studio engine connecting compiler, enrollment, 3 routes, and renderer.

Supports:
- Built-in Full-Page University Physics Lab Report (`full_lab_report`), compact
  vertical slice (`vertical_slice`), and custom uploaded PDF/PNG blank templates (`custom`).
- Casual 20–50 character reference photo enrollment + optional 15s latent TTA.
- All three generative routes (`motorfield`, `motorflow`, `motorcode`).
- All four physical pen instruments (`gel`, `ballpoint`, `fountain`, `pencil`) + arbitrary hex/RGB ink.
- Controllable imperfections (`baseline_wobble`, `cell_squeeze`, `cross_out_prob`).
- Configurable `--checkpoint-dir` loading with graceful fallback to baseline weights.
- Dual output modes (`print` PDF + PNG, `photo` smartphone capture PNG) + 9-invariant validation.
"""

from __future__ import annotations

import csv
import inspect
import io
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from openwriting.compiler import (
    FullPhysicsLabReportSpec,
    PageSpec,
    PhysicsLabReportSpec,
    PlotSpec,
    TableSpec,
    add_correction_annotation,
    compile_full_physics_lab_report,
    compile_math,
    compile_onto_template,
    compile_physics_lab_report,
    compute_glyph_box_mm,
    default_full_lab_plot,
    default_full_lab_table,
    layout_text_line,
    load_cjk_font,
)
from openwriting.contracts import (
    HAS_TORCH,
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    MaterialPosterior,
    MotorIR,
    NodeType,
    PenType,
    WriterPosterior,
    make_sample_material_posterior,
    make_sample_motor_ir,
    make_sample_writer_posterior,
    validate,
)

VALID_ROUTES: tuple[str, ...] = ("inkflow_v2", "motorfield", "motorhybrid", "motorflow", "motorcode")
VALID_INKFLOW_MODES: tuple[str, ...] = ("elastic", "neat")
VALID_PENS: tuple[str, ...] = ("gel", "ballpoint", "fountain", "pencil")
VALID_MODES: tuple[str, ...] = ("print", "photo")
VALID_TEMPLATES: tuple[str, ...] = (
    "full_lab_report",
    "vertical_slice",
    "lined_essay",
    "grid_notebook",
    "custom",
)


def _srgb_channel_to_linear(c: float) -> float:
    c = float(np.clip(c, 0.0, 1.0))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def parse_hex_or_rgb_to_linear(color: str | Sequence[float]) -> tuple[float, float, float]:
    """Convert hex ('#141928', '#336') or 'r,g,b' sRGB specification to linear RGB [0, 1]^3."""
    if isinstance(color, str):
        s = color.strip()
        if s.startswith("#"):
            h = s[1:]
            if len(h) == 3:
                h = "".join(ch * 2 for ch in h)
            if len(h) != 6:
                raise ValueError(f"Invalid hex color: {color!r}")
            r = int(h[0:2], 16) / 255.0
            g = int(h[2:4], 16) / 255.0
            b = int(h[4:6], 16) / 255.0
        elif "," in s:
            parts = [float(p.strip()) for p in s.split(",")]
            if len(parts) != 3:
                raise ValueError(f"Invalid RGB triplet: {color!r}")
            if max(parts) > 1.0:
                parts = [p / 255.0 for p in parts]
            r, g, b = parts
        else:
            named = {
                "black": (0.08, 0.09, 0.11),
                "blue-black": (0.07, 0.11, 0.25),
                "navy": (0.07, 0.11, 0.28),
                "blue": (0.08, 0.20, 0.62),
                "red": (0.72, 0.10, 0.14),
                "green": (0.09, 0.42, 0.18),
                "graphite": (0.28, 0.28, 0.30),
            }
            if s.lower() not in named:
                raise ValueError(f"Unrecognized ink color: {color!r}")
            r, g, b = named[s.lower()]
    else:
        vals = [float(v) for v in color]
        if len(vals) != 3:
            raise ValueError(f"Expected 3 color components, got {len(vals)}")
        if max(vals) > 1.0:
            vals = [v / 255.0 for v in vals]
        r, g, b = vals

    return (
        _srgb_channel_to_linear(r),
        _srgb_channel_to_linear(g),
        _srgb_channel_to_linear(b),
    )


def parse_table_csv(csv_text: str) -> TableSpec | None:
    """Parse multiline CSV into a TableSpec (row 0 = headers, remaining rows = data)."""
    lines = [ln for ln in csv_text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    parsed = [list(row) for row in csv.reader(lines)]
    headers = [c.strip() for c in parsed[0]]
    n_cols = len(headers)
    if n_cols == 0:
        return None
    rows: list[list[str]] = []
    for raw_row in parsed[1:]:
        cleaned = [c.strip() for c in raw_row[:n_cols]]
        while len(cleaned) < n_cols:
            cleaned.append("")
        rows.append(cleaned)
    return TableSpec(
        headers=headers,
        rows=rows,
        header_height_mm=7.5,
        row_height_mm=7.5,
        header_template_locked=True,
        handwritten_rows=True,
        grid_template_locked=True,
    )


def parse_plot_points_text(
    text: str,
    *,
    x_label: str = "t (s)",
    y_label: str = "x (m)",
    title: str = "x-t 关系曲线",
    seed: int = 42,
) -> PlotSpec | None:
    """Parse lines of 'x, y' or 'x, y, y_err' into a PlotSpec with clean auto ticks."""
    pts: list[tuple[float, float]] = []
    y_errs: list[float] = []
    has_err = False
    for raw_line in text.strip().splitlines():
        ln = raw_line.strip()
        if not ln or ln.startswith("#"):
            continue
        sep = "," if "," in ln else None
        parts = [p.strip() for p in (ln.split(sep) if sep else ln.split()) if p.strip()]
        if len(parts) < 2:
            continue
        try:
            x_v = float(parts[0])
            y_v = float(parts[1])
            e_v = float(parts[2]) if len(parts) >= 3 else 0.0
        except ValueError:
            continue
        pts.append((x_v, y_v))
        y_errs.append(max(0.0, e_v))
        if e_v > 0.0:
            has_err = True

    if len(pts) < 2:
        return None
    pts_sorted = sorted(zip(pts, y_errs), key=lambda item: item[0][0])
    pts = [p for p, _ in pts_sorted]
    y_errs = [e for _, e in pts_sorted]

    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    x_lo, x_hi = min(xs), max(xs)
    y_lo, y_hi = min(0.0, min(ys)), max(ys)
    x_span = max(x_hi - x_lo, 1.0)
    y_span = max(y_hi - y_lo, 1.0)
    x_range = (x_lo, x_hi + 0.06 * x_span)
    y_range = (y_lo, y_hi + 0.12 * y_span)
    x_ticks = [round(v, 3) for v in np.linspace(x_lo, x_hi, 5).tolist()]
    y_ticks = [round(v, 3) for v in np.linspace(y_lo, y_hi, 5).tolist()]

    return PlotSpec(
        data_points=pts,
        y_errors=y_errs if has_err else None,
        x_range=x_range,
        y_range=y_range,
        x_ticks=x_ticks,
        y_ticks=y_ticks,
        x_label=x_label,
        y_label=y_label,
        title=title,
        width_mm=134.0,
        height_mm=60.0,
        seed=seed,
    )


def build_sample_reference_photo(seed: int = 42, num_chars: int = 24) -> np.ndarray:
    """Synthesize a clean 24-character casual notebook photo for zero-upload studio testing."""
    rng = np.random.default_rng(seed)
    h, w = 360, 720
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    illum = 0.96 - 0.07 * (xx / w) - 0.05 * (yy / h)
    bg = np.stack([illum * 0.985, illum * 0.97, illum * 0.935], axis=-1)
    img = Image.fromarray(np.clip(bg * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    for y in (88, 174, 260, 336):
        draw.line([(20, y), (w - 20, y)], fill=(186, 202, 224), width=1)

    ink = (22, 34, 82)
    cols = 8
    for idx in range(num_chars):
        row = idx // cols
        col = idx % cols
        cx = 58 + col * 82 + int(rng.integers(-4, 5))
        cy = 62 + row * 86 + int(rng.integers(-3, 4))
        draw.line([(cx - 14, cy - 11), (cx + 15, cy - 9)], fill=ink, width=3)
        draw.line([(cx - 1, cy - 16), (cx + 2, cy + 14)], fill=ink, width=3)
        if idx % 2 == 0:
            draw.line([(cx - 11, cy + 1), (cx + 12, cy + 3)], fill=ink, width=2)
        if idx % 3 == 0:
            draw.line([(cx - 9, cy - 2), (cx - 15, cy + 14)], fill=ink, width=2)
            draw.line([(cx + 6, cy - 3), (cx + 14, cy + 14)], fill=ink, width=2)
        else:
            draw.arc([cx - 11, cy - 5, cx + 11, cy + 13], start=15, end=215, fill=ink, width=2)

    noisy = np.asarray(img, dtype=np.float32) + rng.normal(0.0, 1.8, size=(h, w, 3))
    return np.clip(noisy, 0.0, 255.0).astype(np.uint8)


def _load_cjk_or_default_font(size_px: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return load_cjk_font(size_px)


def render_template_background(graph: DocumentGraph, dpi: int = 150) -> Image.Image:
    """Rasterize TEMPLATE_LOCKED printed text, ruled lines, tables, and plot axes."""
    page_w_mm = float(graph.metadata.get("page_width_mm", 210.0))
    page_h_mm = float(graph.metadata.get("page_height_mm", 297.0))
    px_per_mm = dpi / 25.4
    w_px = max(64, int(round(page_w_mm * px_per_mm)))
    h_px = max(64, int(round(page_h_mm * px_per_mm)))

    img = Image.new("RGB", (w_px, h_px), (251, 250, 246))
    draw = ImageDraw.Draw(img)

    title_font = _load_cjk_or_default_font(max(13, int(round(5.4 * px_per_mm))))
    heading_font = _load_cjk_or_default_font(max(10, int(round(3.8 * px_per_mm))))
    cell_font = _load_cjk_or_default_font(max(9, int(round(3.3 * px_per_mm))))
    tick_font = _load_cjk_or_default_font(max(8, int(round(2.7 * px_per_mm))))

    margin = int(round(10.0 * px_per_mm))
    draw.rectangle(
        [margin, margin, w_px - margin, h_px - margin],
        outline=(218, 222, 228),
        width=max(1, dpi // 120),
    )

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
                draw.rectangle(
                    [x0, y0, x1, y1],
                    fill=(238, 241, 247),
                    outline=(74, 80, 92),
                    width=max(1, dpi // 120),
                )
                if text:
                    draw.text((x0 + 3, y0 + 3), text, fill=(26, 32, 42), font=cell_font)
            else:
                draw.rectangle(
                    [x0, y0, x1, y1],
                    outline=(96, 102, 114),
                    width=max(1, dpi // 120),
                )

        elif nt == int(NodeType.RULE) and is_locked:
            if role == "answer_underline":
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(182, 194, 212), width=max(1, dpi // 150))
            elif role == "grid_line":
                if payload.get("orientation") == "vertical":
                    xm = 0.5 * (x0 + x1)
                    draw.line([(xm, y0), (xm, y1)], fill=(188, 208, 194), width=max(1, dpi // 160))
                else:
                    ym = 0.5 * (y0 + y1)
                    draw.line([(x0, ym), (x1, ym)], fill=(188, 208, 194), width=max(1, dpi // 160))
            elif payload.get("orientation") == "vertical":
                xm = 0.5 * (x0 + x1)
                draw.line([(xm, y0), (xm, y1)], fill=(84, 90, 102), width=max(1, dpi // 120))
            else:
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(84, 90, 102), width=max(1, dpi // 120))

        elif nt == int(NodeType.AXIS) and is_locked:
            if payload.get("axis") == "x":
                ym = 0.5 * (y0 + y1)
                draw.line([(x0, ym), (x1, ym)], fill=(34, 38, 46), width=max(2, dpi // 80))
            else:
                xm = 0.5 * (x0 + x1)
                draw.line([(xm, y0), (xm, y1)], fill=(34, 38, 46), width=max(2, dpi // 80))

        elif nt == int(NodeType.TICK) and is_locked:
            draw.line([(x0, y0), (x1, y1)], fill=(45, 50, 58), width=max(1, dpi // 120))

        elif nt == int(NodeType.LABEL) and is_locked and text:
            draw.text((x0, y0), text, fill=(42, 48, 58), font=tick_font)

    return img


@dataclass
class GenerationRequest:
    """User-editable studio generation request."""

    template_kind: str = "full_lab_report"  # "full_lab_report" | "vertical_slice" | "lined_essay" | "grid_notebook" | "custom"
    title: str | None = None
    prose_text: str | None = None
    formulas_text: str | None = None
    table_csv: str | None = None
    plot_points_text: str | None = None
    template_bytes: bytes | None = None
    template_filename: str | None = None
    reference_image_bytes: bytes | None = None
    reference_images_bytes: list[bytes] | None = None
    profile_bytes: bytes | None = None
    profile_name: str | None = None
    route: str = "motorfield"
    inkflow_mode: str = "elastic"  # "elastic" (Stage 3c/3d continuous lines) | "neat" (Stage 2A neat 行楷)
    pen_type: str = "gel"
    ink_color: str = "#141928"
    baseline_wobble: float = 0.25
    cell_squeeze: float = 0.20
    cross_out_prob: float = 0.0
    casualness: float = 1.0
    enable_adapt: bool = False
    adapt_budget_seconds: float = 15.0
    ode_steps: int = 16
    residual_scale: float = 1.0
    cfg_scale: float | None = None
    content_cfg_scale: float | None = None
    output_mode: str = "print"
    dpi: int = 150
    seed: int = 42

    def validate_fields(self) -> None:
        if self.template_kind not in VALID_TEMPLATES:
            raise ValueError(f"template_kind must be one of {VALID_TEMPLATES}, got {self.template_kind!r}")
        if self.route not in VALID_ROUTES:
            raise ValueError(f"route must be one of {VALID_ROUTES}, got {self.route!r}")
        if self.inkflow_mode not in VALID_INKFLOW_MODES:
            raise ValueError(f"inkflow_mode must be one of {VALID_INKFLOW_MODES}, got {self.inkflow_mode!r}")
        if self.pen_type not in VALID_PENS:
            raise ValueError(f"pen_type must be one of {VALID_PENS}, got {self.pen_type!r}")
        if self.output_mode not in VALID_MODES:
            raise ValueError(f"output_mode must be one of {VALID_MODES}, got {self.output_mode!r}")
        if not (50 <= int(self.dpi) <= 600):
            raise ValueError(f"dpi must be in [50, 600], got {self.dpi}")
        if not (0.0 <= float(self.cross_out_prob) <= 1.0):
            raise ValueError(f"cross_out_prob must be in [0, 1], got {self.cross_out_prob}")
        if not (0.0 <= float(self.casualness) <= 2.0):
            raise ValueError(f"casualness must be in [0.0, 2.0], got {self.casualness}")


@dataclass
class GenerationResponse:
    """Complete output of an OpenWriting Studio generation run."""

    png_bytes: bytes
    pdf_bytes: bytes | None
    validation: dict[str, Any]
    metadata: dict[str, Any]
    graph: DocumentGraph
    motor_ir: MotorIR


class CheckpointRegistry:
    """Discovers and loads optional trained checkpoints & StrokeBank caches from `--checkpoint-dir`."""

    COMPONENTS: tuple[str, ...] = (
        "inkflow_v2",
        "enrollment",
        "motorfield",
        "motorhybrid",
        "motorflow",
        "motorcode",
        "verifier",
    )

    def __init__(
        self,
        checkpoint_dir: str | Path | None = None,
        stroke_bank_path: str | Path | None = None,
        hybrid_ckpt_path: str | Path | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None
        self.explicit_stroke_bank_path = Path(stroke_bank_path) if stroke_bank_path else None
        self.explicit_hybrid_ckpt_path = Path(hybrid_ckpt_path) if hybrid_ckpt_path else None

    def find_checkpoint(self, component: str) -> Path | None:
        if component == "motorhybrid" and self.explicit_hybrid_ckpt_path is not None:
            if self.explicit_hybrid_ckpt_path.is_file():
                return self.explicit_hybrid_ckpt_path
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            return None
        if component == "inkflow_v2":
            candidates = [
                self.checkpoint_dir / "inkflow_v2_stage3" / "stage3d_elastic_ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage3" / "stage3c_elastic_ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage3" / "stage3b_elastic_ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage3" / "stage3_elastic_ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage2" / "stage2b_50px_ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage2" / "stage2a_ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage2" / "stage2a_fm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage2" / "ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage2" / "ms_rdfm_ckpt.pt",
                self.checkpoint_dir / "inkflow_v2_poc" / "rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_poc" / "rdfm_implicit_ema.pt",
                self.checkpoint_dir / "inkflow_v2" / "best.pt",
                self.checkpoint_dir / "inkflow_v2.pt",
            ]
        elif component == "inkflow_v2_neat":
            candidates = [
                self.checkpoint_dir / "inkflow_v2_stage2" / "stage2a_ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage2" / "stage2a_fm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_stage2" / "ms_rdfm_ema.pt",
                self.checkpoint_dir / "inkflow_v2_poc" / "rdfm_ema.pt",
            ]
        elif component == "motorhybrid":
            candidates = [
                self.checkpoint_dir / "hybrid_p4_grpo" / "grpo_best.pt",
                self.checkpoint_dir / "motorhybrid_p4_grpo" / "grpo_best.pt",
                self.checkpoint_dir / "hybrid_p4_grpo" / "grpo_latest.pt",
                self.checkpoint_dir / "hybrid_p4_sft" / "hybrid_best.pt",
                self.checkpoint_dir / "hybrid" / "hybrid_best.pt",
                self.checkpoint_dir / "motorhybrid" / "hybrid_best.pt",
                self.checkpoint_dir / "motorhybrid" / "motorhybrid_best.pt",
                self.checkpoint_dir / "motorhybrid" / "best.pt",
                self.checkpoint_dir / "hybrid" / "best.pt",
                self.checkpoint_dir / "hybrid" / "hybrid_latest.pt",
                self.checkpoint_dir / "motorhybrid" / "hybrid_latest.pt",
                self.checkpoint_dir / "motorhybrid" / "latest.pt",
                self.checkpoint_dir / "hybrid" / "latest.pt",
                self.checkpoint_dir / "hybrid_best.pt",
                self.checkpoint_dir / "motorhybrid_best.pt",
                self.checkpoint_dir / "hybrid_latest.pt",
                self.checkpoint_dir / "motorhybrid.pt",
            ]
        elif component == "motorflow":
            candidates = [
                self.checkpoint_dir / "motorflow_p4_grpo" / "grpo_best.pt",
                self.checkpoint_dir / "motorflow_p4_grpo" / "grpo_latest.pt",
                self.checkpoint_dir / "motorflow_p4_sft" / "motorflow_best.pt",
                self.checkpoint_dir / "motorflow" / "motorflow_best.pt",
                self.checkpoint_dir / "motorflow" / "best.pt",
                self.checkpoint_dir / "motorflow" / "motorflow_latest.pt",
                self.checkpoint_dir / "motorflow" / "latest.pt",
                self.checkpoint_dir / "motorflow_best.pt",
                self.checkpoint_dir / "motorflow_latest.pt",
                self.checkpoint_dir / "motorflow.pt",
            ]
        else:
            candidates = [
                self.checkpoint_dir / component / f"{component}_best.pt",
                self.checkpoint_dir / component / "best.pt",
                self.checkpoint_dir / component / f"{component}_latest.pt",
                self.checkpoint_dir / component / "latest.pt",
                self.checkpoint_dir / f"{component}_best.pt",
                self.checkpoint_dir / f"{component}_latest.pt",
                self.checkpoint_dir / f"{component}.pt",
            ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    def find_stroke_bank(self) -> Path | None:
        if self.explicit_stroke_bank_path is not None and self.explicit_stroke_bank_path.is_file():
            return self.explicit_stroke_bank_path
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            return None
        candidates = [
            self.checkpoint_dir / "stroke_bank_real.npz",
            self.checkpoint_dir / "stroke_bank_cache.npz",
            self.checkpoint_dir / "motorfield" / "stroke_bank_real.npz",
            self.checkpoint_dir / "motorfield" / "stroke_bank_cache.npz",
            self.checkpoint_dir / "processed" / "stroke_bank_real.npz",
            self.checkpoint_dir.parent / "processed" / "stroke_bank_real.npz",
        ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    def find_sufficiency_calibration(self) -> Path | None:
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            return None
        candidates = [
            self.checkpoint_dir / "enrollment" / "sufficiency_calibration.json",
            self.checkpoint_dir / "sufficiency_calibration.json",
            self.checkpoint_dir / "processed" / "sufficiency_calibration.json",
            self.checkpoint_dir.parent / "processed" / "sufficiency_calibration.json",
        ]
        for path in candidates:
            if path.is_file():
                return path
        return None

    def peek_preset(self, component: str, default_preset: str = "tiny") -> str:
        path = self.find_checkpoint(component)
        if path is None or not HAS_TORCH:
            return default_preset
        import torch

        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if isinstance(payload, Mapping):
                for key in ("preset", "model_preset"):
                    if key in payload and isinstance(payload[key], str):
                        return payload[key]
                cfg = payload.get("config")
                if isinstance(cfg, Mapping) and isinstance(cfg.get("preset"), str):
                    return str(cfg["preset"])
        except Exception:
            return default_preset
        return default_preset

    def load_into(self, component: str, module: Any) -> dict[str, Any]:
        path = self.find_checkpoint(component)
        if path is None:
            return {
                "component": component,
                "loaded": False,
                "path": None,
                "reason": "baseline_fallback",
            }
        if not HAS_TORCH:
            return {
                "component": component,
                "loaded": False,
                "path": str(path),
                "reason": "torch_unavailable",
            }
        import torch

        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            state_dict = payload
            if isinstance(payload, Mapping):
                for key in (
                    "model_state_dict",
                    "pipeline",
                    "pipeline_state_dict",
                    "verifier_state_dict",
                    "state_dict",
                    "model",
                ):
                    if key in payload and isinstance(payload[key], Mapping):
                        state_dict = payload[key]
                        break
            incompatible = module.load_state_dict(state_dict, strict=False)
            return {
                "component": component,
                "loaded": True,
                "path": str(path),
                "missing_keys": len(incompatible.missing_keys),
                "unexpected_keys": len(incompatible.unexpected_keys),
            }
        except Exception as exc:
            return {
                "component": component,
                "loaded": False,
                "path": str(path),
                "reason": f"load_error:{type(exc).__name__}:{exc}",
            }

    def load_motorhybrid(self, model: Any) -> dict[str, Any]:
        """Load Route C+A MotorHybrid weights (full hybrid_best.pt, residual-only + motorfield,
        or motorfield backbone warm-start fallback).
        """
        hybrid_path = self.find_checkpoint("motorhybrid")
        mf_path = self.find_checkpoint("motorfield")

        if hybrid_path is None and mf_path is None:
            return {
                "component": "motorhybrid",
                "loaded": False,
                "path": None,
                "backbone_path": None,
                "reason": "baseline_fallback",
            }
        if not HAS_TORCH:
            return {
                "component": "motorhybrid",
                "loaded": False,
                "path": str(hybrid_path) if hybrid_path else None,
                "backbone_path": str(mf_path) if mf_path else None,
                "reason": "torch_unavailable",
            }
        import torch

        try:
            backbone_loaded_from: str | None = None
            if mf_path is not None:
                model.load_motorfield_checkpoint(mf_path, map_location="cpu", strict=False)
                backbone_loaded_from = str(mf_path)

            if hybrid_path is None:
                return {
                    "component": "motorhybrid",
                    "loaded": True,
                    "path": None,
                    "backbone_path": backbone_loaded_from,
                    "missing_keys": 0,
                    "unexpected_keys": 0,
                    "mode": "motorfield_backbone_only",
                }

            payload = torch.load(hybrid_path, map_location="cpu", weights_only=False)
            if isinstance(payload, Mapping) and isinstance(payload.get("model_state_dict"), Mapping):
                incompatible = model.load_state_dict(payload["model_state_dict"], strict=False)
                return {
                    "component": "motorhybrid",
                    "loaded": True,
                    "path": str(hybrid_path),
                    "backbone_path": backbone_loaded_from or str(hybrid_path),
                    "missing_keys": len(incompatible.missing_keys),
                    "unexpected_keys": len(incompatible.unexpected_keys),
                    "mode": "full_hybrid",
                }
            if isinstance(payload, Mapping) and isinstance(payload.get("residual_flow_state_dict"), Mapping):
                incompatible = model.residual_flow.load_state_dict(
                    payload["residual_flow_state_dict"], strict=False
                )
                return {
                    "component": "motorhybrid",
                    "loaded": True,
                    "path": str(hybrid_path),
                    "backbone_path": backbone_loaded_from,
                    "missing_keys": len(incompatible.missing_keys),
                    "unexpected_keys": len(incompatible.unexpected_keys),
                    "mode": "residual_plus_backbone",
                }
            incompatible = model.load_state_dict(payload, strict=False)
            return {
                "component": "motorhybrid",
                "loaded": True,
                "path": str(hybrid_path),
                "backbone_path": backbone_loaded_from or str(hybrid_path),
                "missing_keys": len(incompatible.missing_keys),
                "unexpected_keys": len(incompatible.unexpected_keys),
                "mode": "raw_state_dict",
            }
        except Exception as exc:
            return {
                "component": "motorhybrid",
                "loaded": False,
                "path": str(hybrid_path) if hybrid_path else None,
                "backbone_path": str(mf_path) if mf_path else None,
                "reason": f"load_error:{type(exc).__name__}:{exc}",
            }


class OpenWritingService:
    """Stateful studio service coordinating enrollment, compilation, generation, and rendering."""

    def __init__(
        self,
        *,
        checkpoint_dir: str | Path | None = None,
        stroke_bank_path: str | Path | None = None,
        hybrid_ckpt_path: str | Path | None = None,
        preset: str = "tiny",
        device: str = "cpu",
    ) -> None:
        self.registry = CheckpointRegistry(
            checkpoint_dir=checkpoint_dir,
            stroke_bank_path=stroke_bank_path,
            hybrid_ckpt_path=hybrid_ckpt_path,
        )
        self.default_preset = preset
        self.device = device
        self._enrollment: Any = None
        self._verifier: Any = None
        self._stroke_bank: Any = None
        self._stroke_bank_checked: bool = False
        self._inkflow_synth: Any = None
        self._inkflow_synth_neat: Any = None
        self._generators: dict[str, Any] = {}
        self._checkpoint_status: dict[str, dict[str, Any]] = {}

    def checkpoint_status(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for comp in CheckpointRegistry.COMPONENTS:
            if comp in self._checkpoint_status:
                out[comp] = dict(self._checkpoint_status[comp])
            else:
                found = self.registry.find_checkpoint(comp)
                out[comp] = {
                    "component": comp,
                    "loaded": False,
                    "path": str(found) if found else None,
                    "reason": "not_loaded_yet" if found else "baseline_fallback",
                }
        if "stroke_bank" in self._checkpoint_status:
            out["stroke_bank"] = dict(self._checkpoint_status["stroke_bank"])
        else:
            sb_path = self.registry.find_stroke_bank()
            out["stroke_bank"] = {
                "component": "stroke_bank",
                "loaded": False,
                "path": str(sb_path) if sb_path else None,
                "reason": "not_loaded_yet" if sb_path else "builtin_fallback",
            }
        return out

    def _get_stroke_bank(self) -> Any:
        if self._stroke_bank_checked:
            return self._stroke_bank
        self._stroke_bank_checked = True
        sb_path = self.registry.find_stroke_bank()
        if sb_path is None:
            self._checkpoint_status["stroke_bank"] = {
                "component": "stroke_bank",
                "loaded": False,
                "path": None,
                "reason": "builtin_fallback",
            }
            return None
        try:
            from openwriting.models.shared.stroke_bank import StrokeBank

            sb = StrokeBank()
            sb.load_cache(sb_path)
            self._stroke_bank = sb
            self._checkpoint_status["stroke_bank"] = {
                "component": "stroke_bank",
                "loaded": True,
                "path": str(sb_path),
                "stats": sb.stats() if hasattr(sb, "stats") else {},
            }
        except Exception as exc:
            self._stroke_bank = None
            self._checkpoint_status["stroke_bank"] = {
                "component": "stroke_bank",
                "loaded": False,
                "path": str(sb_path),
                "reason": f"load_error:{type(exc).__name__}:{exc}",
            }
        return self._stroke_bank

    def get_verifier(self) -> Any:
        """Lazily instantiate & load optional trained WriterVerifier from `--checkpoint-dir`."""
        if self._verifier is None:
            from openwriting.verification import VerifierConfig, WriterVerifier

            preset = self.registry.peek_preset("verifier", self.default_preset)
            cfg = (
                VerifierConfig.from_preset(preset)
                if hasattr(VerifierConfig, "from_preset")
                else VerifierConfig(preset=preset)
            )
            model = WriterVerifier(cfg)
            self._checkpoint_status["verifier"] = self.registry.load_into("verifier", model)
            model.to(self.device)
            model.eval()
            self._verifier = model
        return self._verifier

    def _get_inkflow_synthesizer(self, *, inkflow_mode: str = "elastic") -> Any:
        if inkflow_mode == "neat":
            if self._inkflow_synth_neat is None:
                from openwriting.models.inkflow import InkFlowSynthesizer

                ckpt_neat = self.registry.find_checkpoint("inkflow_v2_neat")
                if ckpt_neat is not None:
                    self._inkflow_synth_neat = InkFlowSynthesizer.from_checkpoint(ckpt_neat, device=self.device)
                else:
                    return self._get_inkflow_synthesizer(inkflow_mode="elastic")
            return self._inkflow_synth_neat

        if self._inkflow_synth is None:
            from openwriting.models.inkflow import InkFlowConfig, InkFlowModel, InkFlowSynthesizer

            ckpt = self.registry.find_checkpoint("inkflow_v2")
            if ckpt is not None:
                synth = InkFlowSynthesizer.from_checkpoint(ckpt, device=self.device)
                self._checkpoint_status["inkflow_v2"] = {
                    "component": "inkflow_v2",
                    "loaded": True,
                    "path": str(ckpt),
                    "supports_lines": synth.supports_lines,
                    "is_elastic_line": synth.is_elastic_line,
                    "encoder_version": synth.encoder_version,
                }
            else:
                cfg = InkFlowConfig.tiny() if self.default_preset == "tiny" else InkFlowConfig.poc()
                synth = InkFlowSynthesizer(InkFlowModel(cfg), device=self.device, supports_lines=False)
                self._checkpoint_status["inkflow_v2"] = {
                    "component": "inkflow_v2",
                    "loaded": False,
                    "path": None,
                    "reason": "baseline_fallback",
                }
            self._inkflow_synth = synth
        return self._inkflow_synth

    def enroll_profile_v2(
        self,
        reference_photos: Any,
        *,
        display_name: str = "My Handwriting",
        profile_id: str | None = None,
        use_ocr: bool = True,
        inkflow_mode: str = "elastic",
        enable_adapt: bool = False,
        adapt_budget_seconds: float = 20.0,
        seed: int = 42,
    ) -> tuple[bytes, dict[str, Any]]:
        """Enroll casual photo(s) into a safe pure-data `.owprofile` v2 archive (JSON + safetensors)."""
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for .owprofile v2 enrollment.")
        from openwriting.enrollment.profile_v2 import save_profile_v2

        imgs = _coerce_reference_images(reference_photos)
        synth = self._get_inkflow_synthesizer(inkflow_mode=inkflow_mode)
        enrolled, prof = synth.enroll_images(
            imgs,
            use_ocr=use_ocr,
            profile_id=profile_id,
            display_name=display_name,
        )
        if enable_adapt:
            enrolled = synth.adapt_style_lora(
                enrolled,
                budget_seconds=float(adapt_budget_seconds),
                seed=int(seed),
                profile=prof,
            )
        with tempfile.TemporaryDirectory(prefix="ow_prof_") as td:
            out_p = save_profile_v2(Path(td) / f"{prof.profile_id}.owprofile", prof)
            raw_bytes = out_p.read_bytes()
        info = {
            "profile_id": prof.profile_id,
            "display_name": prof.display_name,
            "encoder_version": prof.encoder_version,
            "num_patches": enrolled.num_patches,
            "num_ocr_matched": enrolled.num_ocr_matched,
            "ocr_chars": enrolled.ocr_chars,
            "quality_score": round(enrolled.quality_score, 4),
            "measured_pacing": round(enrolled.measured_pacing, 4) if enrolled.measured_pacing is not None else None,
            "estimated_neatness": round(enrolled.estimated_neatness, 4),
            "lora_adapted": bool(enrolled.adapted),
            "lora_tta": enrolled.tta_metrics,
            "size_bytes": len(raw_bytes),
        }
        return raw_bytes, info

    def _get_enrollment(self) -> Any:
        if self._enrollment is None:
            from openwriting.enrollment import EnrollmentPipeline

            preset = self.registry.peek_preset("enrollment", self.default_preset)
            pipe = EnrollmentPipeline(preset=preset, device=self.device)
            pipe.eval()
            self._checkpoint_status["enrollment"] = self.registry.load_into("enrollment", pipe)
            self._enrollment = pipe
        return self._enrollment

    def _get_generator(self, route: str) -> Any:
        if route not in self._generators:
            preset = self.registry.peek_preset(route, self.default_preset)
            stroke_bank = self._get_stroke_bank()
            if route == "motorfield":
                from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel

                model = MotorFieldModel(
                    MotorFieldConfig.from_preset(preset),
                    stroke_bank=stroke_bank,
                )
                self._checkpoint_status[route] = self.registry.load_into(route, model)
            elif route == "motorhybrid":
                from openwriting.models.hybrid import MotorHybridConfig, MotorHybridModel

                mf_preset = self.registry.peek_preset("motorfield", preset)
                hyb_preset = self.registry.peek_preset("motorhybrid", mf_preset)
                model = MotorHybridModel(
                    MotorHybridConfig.from_preset(hyb_preset),
                    stroke_bank=stroke_bank,
                )
                sb_path = self.registry.find_stroke_bank()
                if stroke_bank is None and sb_path is not None:
                    model.load_stroke_bank(sb_path)
                self._checkpoint_status[route] = self.registry.load_motorhybrid(model)
            elif route == "motorflow":
                from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel

                model = MotorFlowModel(MotorFlowConfig.from_preset(preset))
                if stroke_bank is not None and hasattr(model, "stroke_bank"):
                    model.stroke_bank = stroke_bank
                self._checkpoint_status[route] = self.registry.load_into(route, model)
            elif route == "motorcode":
                from openwriting.models.motorcode import MotorCodeConfig, MotorCodeModel

                model = MotorCodeModel(MotorCodeConfig.from_preset(preset))
                if stroke_bank is not None and hasattr(model, "executor") and hasattr(model.executor, "stroke_bank"):
                    model.executor.stroke_bank = stroke_bank
                self._checkpoint_status[route] = self.registry.load_into(route, model)
            else:
                raise ValueError(f"Unsupported route: {route!r}")
            model.to(self.device)
            model.eval()
            self._generators[route] = model
        return self._generators[route]

    def compile_request_graph(
        self,
        req: GenerationRequest,
        *,
        template_disk_path: Path | None = None,
    ) -> DocumentGraph:
        """Build a verified DocumentGraph from the user's GenerationRequest."""
        include_corr = float(req.cross_out_prob) > 0.0
        corr_count = max(1, int(round(float(req.cross_out_prob) * 8.0))) if include_corr else 0

        custom_table = parse_table_csv(req.table_csv) if req.table_csv else None
        custom_plot = parse_plot_points_text(req.plot_points_text, seed=req.seed) if req.plot_points_text else None

        if req.template_kind == "custom" or template_disk_path is not None:
            src: Path | np.ndarray
            if template_disk_path is not None:
                src = template_disk_path
            else:
                # Synthesize a clean blank A4 template array when custom chosen without upload
                src = np.full((594, 420, 3), 252, dtype=np.uint8)
                src[26:40, 30:260, :] = 35  # header band
                for y in (90, 120, 150):
                    src[y : y + 2, 30:390, :] = 120  # ruled lines

            prose_list = (
                [ln.strip() for ln in req.prose_text.splitlines() if ln.strip()]
                if req.prose_text
                else ["实验目的：验证自定义空白模板自动检测与个性化手写填充效果。"]
            )
            formulas_list = (
                [ln.strip() for ln in req.formulas_text.splitlines() if ln.strip()]
                if req.formulas_text
                else [r"v = \frac{\Delta x}{\Delta t}"]
            )
            return compile_onto_template(
                src,
                prose_paragraphs=prose_list,
                formulas=formulas_list,
                table=custom_table,
                plot=custom_plot,
                include_correction=include_corr,
                seed=req.seed,
            )

        if req.template_kind == "lined_essay":
            return _compile_lined_essay_graph(req, include_corr=include_corr, corr_count=corr_count)

        if req.template_kind == "grid_notebook":
            return _compile_grid_notebook_graph(req, include_corr=include_corr, corr_count=corr_count)

        if req.template_kind == "vertical_slice":
            vspec = PhysicsLabReportSpec(
                title=req.title or "实验名称：匀加速直线运动",
                display_formula=(
                    req.formulas_text.strip().splitlines()[0]
                    if req.formulas_text and req.formulas_text.strip()
                    else r"v = \frac{\Delta x}{\Delta t}"
                ),
                table=custom_table if custom_table is not None else PhysicsLabReportSpec().table,
                plot=custom_plot if custom_plot is not None else PhysicsLabReportSpec(seed=req.seed).plot,
                include_correction=include_corr,
                seed=req.seed,
            )
            return compile_physics_lab_report(vspec)

        # Default: full_lab_report
        fspec = FullPhysicsLabReportSpec(seed=req.seed, include_correction=include_corr, correction_count=corr_count)
        if req.title and req.title.strip():
            fspec.title = req.title.strip()
        if req.prose_text and req.prose_text.strip():
            paras = [p.strip() for p in req.prose_text.strip().splitlines() if p.strip()]
            if len(paras) >= 1:
                fspec.purpose_text = paras[0]
            if len(paras) >= 2:
                fspec.principle_text = paras[1]
            if len(paras) >= 3:
                fspec.procedure_text = paras[2]
            if len(paras) >= 4:
                fspec.analysis_text = paras[3]
        if req.formulas_text and req.formulas_text.strip():
            flines = [ln.strip() for ln in req.formulas_text.strip().splitlines() if ln.strip()]
            if flines:
                fspec.display_formula = flines[0]
        if custom_table is not None:
            fspec.table = custom_table
        if custom_plot is not None:
            fspec.plot = custom_plot
        return compile_full_physics_lab_report(fspec)

    def _build_material(self, req: GenerationRequest, enrolled: MaterialPosterior | None) -> MaterialPosterior:
        pen_enum = PenType[req.pen_type.upper()]
        ink_lin = parse_hex_or_rgb_to_linear(req.ink_color)
        base_mat = make_sample_material_posterior(
            batch_size=1,
            pen_type=pen_enum,
            ink_rgb_linear=ink_lin,
            as_torch=HAS_TORCH,
            seed=req.seed,
        )
        if enrolled is not None and HAS_TORCH:
            import torch

            # Keep explicit user pen_type and ink_rgb_linear, preserving enrolled style params
            return MaterialPosterior(
                pen_logits=base_mat.pen_logits,
                ink_rgb_linear=base_mat.ink_rgb_linear,
                params=enrolled.params[:1].detach().to(dtype=torch.float32),
                logvar=enrolled.logvar[:1].detach().to(dtype=torch.float32),
                metadata={
                    "pen_type": req.pen_type,
                    "ink_hex": req.ink_color,
                    "source_provenance": "studio_user_material",
                },
            )
        return base_mat

    def _load_reference_images(self, req: GenerationRequest) -> tuple[list[np.ndarray], bool]:
        if req.reference_images_bytes:
            non_empty = [b for b in req.reference_images_bytes if b]
            if non_empty:
                return _coerce_reference_images(non_empty), True
        if req.reference_image_bytes:
            return _coerce_reference_images(req.reference_image_bytes), True
        return [build_sample_reference_photo(seed=req.seed)], False

    def _load_reference_image(self, req: GenerationRequest) -> np.ndarray:
        imgs, _ = self._load_reference_images(req)
        return imgs[0]

    def assess_reference_photos(
        self,
        reference_photos: Any,
        *,
        calibration_path: str | Path | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Evaluate upload sufficiency & expected personal similarity for one or more photos.

        Accepts a single photo (file path, raw bytes, PIL.Image, or RGB ndarray) or a
        sequence of photos, returning ``UploadSufficiencyReport.to_dict()``.
        """
        imgs = _coerce_reference_images(reference_photos)
        if not HAS_TORCH:
            return _fallback_sufficiency_dict(num_photos=len(imgs))
        pipe = self._get_enrollment()
        calib = calibration_path or self.registry.find_sufficiency_calibration()
        payload = imgs if len(imgs) > 1 else imgs[0]
        report = pipe.assess_sufficiency(payload, calibration_path=calib, seed=seed)
        return report.to_dict()

    def _generate_motor_ir(
        self,
        route: str,
        graph: DocumentGraph,
        writer: WriterPosterior,
        req: GenerationRequest,
    ) -> MotorIR:
        imperfections: dict[str, Any] = {
            "baseline_wobble": float(req.baseline_wobble),
            "cell_squeeze": float(req.cell_squeeze),
            "cross_out_prob": float(req.cross_out_prob),
        }
        if not HAS_TORCH:
            return make_sample_motor_ir(graph, seed=req.seed)

        model = self._get_generator(route)
        sig = inspect.signature(model.generate)
        kwargs: dict[str, Any] = {"seed": int(req.seed)}
        if "imperfections" in sig.parameters:
            kwargs["imperfections"] = imperfections
        if route in ("motorfield", "motorhybrid") and "casualness" in sig.parameters:
            kwargs["casualness"] = float(req.casualness)
        if route == "motorhybrid":
            if "ode_steps" in sig.parameters:
                kwargs["ode_steps"] = int(req.ode_steps)
            if "residual_scale" in sig.parameters:
                kwargs["residual_scale"] = float(req.residual_scale)
            if "cfg_scale" in sig.parameters:
                kwargs["cfg_scale"] = float(req.cfg_scale) if req.cfg_scale is not None else 2.6
        return model.generate(graph, writer, **kwargs)

    def generate(self, req: GenerationRequest) -> GenerationResponse:
        """Execute end-to-end enrollment -> compilation -> generation -> rendering -> validation."""
        req.validate_fields()
        t_start = time.perf_counter()
        timings: dict[str, float] = {}

        with tempfile.TemporaryDirectory(prefix="ow_studio_") as tmp_dir:
            template_disk_path: Path | None = None
            if req.template_bytes:
                fname = req.template_filename or "uploaded_template.png"
                suffix = Path(fname).suffix.lower() or ".png"
                template_disk_path = Path(tmp_dir) / f"template{suffix}"
                template_disk_path.write_bytes(req.template_bytes)

            # 1. Compile DocumentGraph
            t0 = time.perf_counter()
            graph = self.compile_request_graph(req, template_disk_path=template_disk_path)
            timings["compile_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 1b. Fast-path OpenWriting-v2 InkFlow route (visual style memory + MS-RDFM + R2 Kubelka-Munk)
            if req.route == "inkflow_v2" and HAS_TORCH:
                from openwriting.enrollment.profile_v2 import load_profile_v2
                from openwriting.models.inkflow import render_document_graph_with_inkflow

                t0 = time.perf_counter()
                synth = self._get_inkflow_synthesizer(inkflow_mode=req.inkflow_mode)
                ref_imgs, user_uploaded_ref = self._load_reference_images(req)
                profile_source = "user_upload" if user_uploaded_ref else "builtin_sample"
                if req.profile_bytes:
                    prof_path = Path(tmp_dir) / "uploaded.owprofile"
                    prof_path.write_bytes(req.profile_bytes)
                    loaded_prof = load_profile_v2(prof_path, device=self.device)
                    enrolled_style = synth.style_from_profile(loaded_prof)
                    profile_source = f"owprofile_v2:{loaded_prof.profile_id}"
                else:
                    enrolled_style, _ = synth.enroll_images(
                        ref_imgs,
                        display_name=req.profile_name or "Studio Session",
                    )
                    if req.enable_adapt:
                        enrolled_style = synth.adapt_style_lora(
                            enrolled_style,
                            budget_seconds=float(req.adapt_budget_seconds),
                            seed=int(req.seed),
                        )
                timings["enroll_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

                t0 = time.perf_counter()
                page_size_mm = (
                    float(graph.metadata.get("page_width_mm", 210.0)),
                    float(graph.metadata.get("page_height_mm", 297.0)),
                )
                if template_disk_path is not None and template_disk_path.suffix.lower() in {
                    ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".webp",
                }:
                    template_bg_v2: Any = template_disk_path
                else:
                    template_bg_v2 = render_template_background(graph, dpi=int(req.dpi))

                # Auto-match user's photo neatness by default (`casualness == 1.0`), or obey explicit Studio slider!
                neat_override: float | None = None
                if abs(float(req.casualness) - 1.0) > 1e-3:
                    neat_override = float(np.clip(1.0 - float(req.casualness) / 1.8, 0.12, 0.98))

                png_bytes, pdf_bytes, ink_meta = render_document_graph_with_inkflow(
                    graph,
                    synth,
                    enrolled_style,
                    template_bg_v2,
                    pen_type=req.pen_type,
                    ink_color=req.ink_color,
                    output_mode=req.output_mode,
                    dpi=int(req.dpi),
                    ode_steps=max(4, int(req.ode_steps)),
                    cfg_scale=float(req.cfg_scale) if req.cfg_scale is not None else None,
                    content_cfg_scale=float(req.content_cfg_scale) if req.content_cfg_scale is not None else None,
                    neatness=neat_override,
                    baseline_wobble=float(req.baseline_wobble),
                    seed=int(req.seed),
                )
                timings["generate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
                timings["render_ms"] = 0.0

                t0 = time.perf_counter()
                motor_ir = make_sample_motor_ir(graph, seed=req.seed)
                val_report = validate(graph, motor_ir)
                timings["validate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

                total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                ink_lin = parse_hex_or_rgb_to_linear(req.ink_color)
                meta = {
                    "template_kind": req.template_kind,
                    "route": req.route,
                    "inkflow_mode": req.inkflow_mode,
                    "pen_type": req.pen_type,
                    "ink_color": req.ink_color,
                    "ink_rgb_linear": [round(v, 5) for v in ink_lin],
                    "output_mode": req.output_mode,
                    "dpi": int(req.dpi),
                    "seed": int(req.seed),
                    "casualness": float(req.casualness),
                    "adapted": bool(enrolled_style.adapted),
                    "reference_source": profile_source,
                    "reference_photo_count": len(ref_imgs) if not req.profile_bytes else 0,
                    "upload_sufficiency": None,
                    "inkflow_v2": ink_meta,
                    "layout_overflow": graph.metadata.get("layout_overflow"),
                    "num_nodes": graph.num_nodes,
                    "num_edges": graph.num_edges,
                    "num_segments": motor_ir.num_segments,
                    "page_size_mm": list(page_size_mm),
                    "elapsed_ms": total_ms,
                    "stage_timings_ms": timings,
                    "checkpoint_status": self.checkpoint_status(),
                    "detected_template_regions": int(graph.payload[0].get("detected_regions", 0)) if graph.num_nodes else 0,
                }
                return GenerationResponse(
                    png_bytes=png_bytes,
                    pdf_bytes=pdf_bytes,
                    validation=val_report.to_dict(),
                    metadata=meta,
                    graph=graph,
                    motor_ir=motor_ir,
                )

            # 2. Enroll casual handwriting photo(s) (+ quantify upload sufficiency & optional 15s latent TTA)
            t0 = time.perf_counter()
            ref_imgs, user_uploaded_ref = self._load_reference_images(req)
            adapted = False
            enrolled_mat: MaterialPosterior | None = None
            upload_sufficiency: dict[str, Any] | None = None
            if HAS_TORCH:
                from openwriting.enrollment import merge_reference_batches

                pipe = self._get_enrollment()
                if len(ref_imgs) > 1:
                    ref_batch = merge_reference_batches([pipe.preprocess(im) for im in ref_imgs])
                else:
                    ref_batch = pipe.preprocess(ref_imgs[0])
                writer, enrolled_mat = pipe.encode(ref_batch, seed=req.seed)
                calib_path = self.registry.find_sufficiency_calibration()
                upload_sufficiency = pipe.assess_sufficiency(
                    ref_batch,
                    posterior=writer,
                    calibration_path=calib_path,
                    seed=req.seed,
                ).to_dict()
                if req.enable_adapt:
                    writer = pipe.adapt(
                        ref_batch,
                        writer,
                        budget_seconds=float(req.adapt_budget_seconds),
                        seed=req.seed,
                    )
                    adapted = True
            else:
                writer = make_sample_writer_posterior(batch_size=1, as_torch=False, seed=req.seed)
                if user_uploaded_ref:
                    upload_sufficiency = _fallback_sufficiency_dict(num_photos=len(ref_imgs))
            timings["enroll_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            material = self._build_material(req, enrolled_mat)

            # 3. Generate MotorIR via selected route
            t0 = time.perf_counter()
            motor_ir = self._generate_motor_ir(req.route, graph, writer, req)
            timings["generate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 4. Validate all 9 Frozen Contract v1.0 invariants
            t0 = time.perf_counter()
            val_report = validate(graph, motor_ir)
            timings["validate_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

            # 5. Render print PDF / photo PNG via physical renderer (or PIL fallback if torch absent)
            t0 = time.perf_counter()
            page_size_mm = (
                float(graph.metadata.get("page_width_mm", 210.0)),
                float(graph.metadata.get("page_height_mm", 297.0)),
            )
            if template_disk_path is not None and template_disk_path.suffix.lower() in {
                ".pdf", ".png", ".jpg", ".jpeg", ".bmp", ".webp",
            }:
                template_bg: Any = template_disk_path
            else:
                template_bg = render_template_background(graph, dpi=int(req.dpi))

            if HAS_TORCH:
                from openwriting.renderer import render

                # Keep physical tile size ~14 mm so dense full-page documents stay fast at any DPI
                tile_px = max(32, min(128, int(round(14.0 * int(req.dpi) / 25.4))))
                render_kwargs: dict[str, Any] = {
                    "motor_ir": motor_ir,
                    "material": material,
                    "template": template_bg,
                    "mode": req.output_mode,
                    "dpi": int(req.dpi),
                    "seed": int(req.seed),
                    "page_size_mm": page_size_mm,
                    "tile_size_px": tile_px,
                    "device": self.device,
                }
                if int(req.dpi) <= 120:
                    render_kwargs["samples_per_segment"] = 8
                r_res = render(**render_kwargs)
                png_bytes = r_res.png_bytes
                pdf_bytes = r_res.pdf_bytes
            else:
                png_bytes, pdf_bytes = _fallback_cpu_render(graph, motor_ir, template_bg, req)
            timings["render_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        ink_lin = parse_hex_or_rgb_to_linear(req.ink_color)
        meta = {
            "template_kind": req.template_kind,
            "route": req.route,
            "pen_type": req.pen_type,
            "ink_color": req.ink_color,
            "ink_rgb_linear": [round(v, 5) for v in ink_lin],
            "output_mode": req.output_mode,
            "dpi": int(req.dpi),
            "seed": int(req.seed),
            "casualness": float(req.casualness),
            "adapted": adapted,
            "reference_source": "user_upload" if user_uploaded_ref else "builtin_sample",
            "reference_photo_count": len(ref_imgs),
            "upload_sufficiency": upload_sufficiency,
            "num_nodes": graph.num_nodes,
            "num_edges": graph.num_edges,
            "num_segments": motor_ir.num_segments,
            "page_size_mm": list(page_size_mm),
            "elapsed_ms": total_ms,
            "stage_timings_ms": timings,
            "checkpoint_status": self.checkpoint_status(),
            "detected_template_regions": int(graph.payload[0].get("detected_regions", 0)) if graph.num_nodes else 0,
        }
        return GenerationResponse(
            png_bytes=png_bytes,
            pdf_bytes=pdf_bytes,
            validation=val_report.to_dict(),
            metadata=meta,
            graph=graph,
            motor_ir=motor_ir,
        )


def _fallback_cpu_render(
    graph: DocumentGraph,
    motor_ir: MotorIR,
    template_bg: Any,
    req: GenerationRequest,
) -> tuple[bytes, bytes | None]:
    """Lightweight Pillow fallback when running in a PyTorch-less environment."""
    if isinstance(template_bg, Image.Image):
        img = template_bg.copy()
    elif isinstance(template_bg, Path) and template_bg.suffix.lower() != ".pdf":
        img = Image.open(template_bg).convert("RGB")
    else:
        img = render_template_background(graph, dpi=int(req.dpi))

    page_w_mm = float(graph.metadata.get("page_width_mm", 210.0))
    page_h_mm = float(graph.metadata.get("page_height_mm", 297.0))
    sx = img.width / max(page_w_mm, 1.0)
    sy = img.height / max(page_h_mm, 1.0)

    draw = ImageDraw.Draw(img)
    lin = parse_hex_or_rgb_to_linear(req.ink_color)
    rgb = tuple(int(np.clip((c ** (1.0 / 2.2)) * 255.0, 0, 255)) for c in lin)
    contact = motor_ir.is_contact_mask()
    t = np.linspace(0.0, 1.0, 9, dtype=np.float32)
    u = 1.0 - t
    for idx in np.flatnonzero(contact).tolist():
        c = motor_ir.bezier_mm[idx]
        pts = (
            (u**3)[:, None] * c[0]
            + (3 * u**2 * t)[:, None] * c[1]
            + (3 * u * t**2)[:, None] * c[2]
            + (t**3)[:, None] * c[3]
        )
        xy = [(float(p[0]) * sx, float(p[1]) * sy) for p in pts]
        draw.line(xy, fill=rgb, width=max(1, int(req.dpi // 90)))

    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    pdf_bytes: bytes | None = None
    if req.output_mode == "print":
        pdf_buf = io.BytesIO()
        img.save(pdf_buf, format="PDF", resolution=float(req.dpi))
        pdf_bytes = pdf_buf.getvalue()
    return png_buf.getvalue(), pdf_bytes


# Public alias matching architecture naming
OpenWritingEngine = OpenWritingService


def _coerce_reference_images(reference_photos: Any) -> list[np.ndarray]:
    """Decode single or multiple photo inputs (bytes, path, PIL.Image, ndarray) into RGB uint8 arrays."""
    if isinstance(reference_photos, (list, tuple)):
        items = list(reference_photos)
    else:
        items = [reference_photos]
    if not items:
        raise ValueError("At least one reference photo must be provided.")

    images: list[np.ndarray] = []
    for item in items:
        if isinstance(item, np.ndarray):
            arr = item
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[-1] == 4:
                arr = arr[:, :, :3]
            if arr.dtype != np.uint8:
                scale = 255.0 if float(arr.max()) <= 1.0 else 1.0
                arr = np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)
            images.append(np.ascontiguousarray(arr))
        elif isinstance(item, Image.Image):
            images.append(np.asarray(item.convert("RGB"), dtype=np.uint8))
        elif isinstance(item, (bytes, bytearray, memoryview)):
            with Image.open(io.BytesIO(bytes(item))) as img:
                images.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
        elif isinstance(item, (str, Path)):
            p = Path(item)
            if not p.is_file():
                raise FileNotFoundError(f"Reference photo does not exist: {p}")
            with Image.open(p) as img:
                images.append(np.asarray(img.convert("RGB"), dtype=np.uint8))
        else:
            raise TypeError(f"Unsupported reference photo type: {type(item).__name__}")
    return images


def _fallback_sufficiency_dict(*, num_photos: int = 1) -> dict[str, Any]:
    """Minimal UploadSufficiencyReport-shaped fallback when PyTorch is unavailable."""
    cats = {
        "横竖基础": 0.0,
        "撇捺舒展": 0.0,
        "折钩转角": 0.0,
        "复杂左右偏旁": 0.0,
        "上下包围结构": 0.0,
        "数字标点与连笔": 0.0,
    }
    return {
        "n_valid_chars": 0,
        "n_lines": 0,
        "primitive_coverage_pct": 0.0,
        "category_coverage": cats,
        "image_quality_score": 0.0,
        "entropy_reduction_bits": 0.0,
        "expected_similarity_low_pct": 32.0,
        "expected_similarity_high_pct": 40.0,
        "confidence_grade": "D",
        "missing_categories": list(cats.keys()),
        "recommendations_zh": [
            f"当前环境未安装 PyTorch，无法对已上传的 {num_photos} 张照片执行完整字迹充分度评估。"
        ],
        "bayesian_primitive_coverage_pct": 0.0,
        "geometric_primitive_coverage_pct": 0.0,
        "recommended_additional_chars": 30,
        "calibration_source": "torch_unavailable_fallback",
        "quality_breakdown": {"contrast": 0.0, "sharpness": 0.0, "snr": 0.0},
    }


def _compile_lined_essay_graph(
    req: GenerationRequest,
    *,
    include_corr: bool = False,
    corr_count: int = 0,
) -> DocumentGraph:
    """Built-in A4 ruled notebook / composition paper preset (`横线作文纸`)."""
    spec = PageSpec(
        width_mm=210.0,
        height_mm=297.0,
        margin_left_mm=18.0,
        margin_right_mm=18.0,
        margin_top_mm=16.0,
        margin_bottom_mm=16.0,
        line_height_mm=10.5,
        paragraph_gap_mm=2.0,
    )
    builder = DocumentGraphBuilder(
        metadata={
            "page_width_mm": spec.width_mm,
            "page_height_mm": spec.height_mm,
            "template_kind": "lined_essay",
            "seed": int(req.seed),
        }
    )
    page_id = builder.add_node(
        NodeType.PAGE,
        [0.0, 0.0, spec.width_mm, spec.height_mm],
        content="lined_essay",
        constraints=ConstraintFlag.NONE,
        payload={"role": "page", "template_kind": "lined_essay"},
    )
    x0 = spec.margin_left_mm
    x1 = spec.width_mm - spec.margin_right_mm
    title = (req.title or "手写笔记与随笔").strip()
    builder.add_node(
        NodeType.REGION,
        [x0, 16.0, x1, 24.5],
        parent_id=page_id,
        content=title,
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"role": "title"},
    )

    # Emit full-page horizontal ruled lines (TEMPLATE_LOCKED answer_underline)
    first_line_top = 31.0
    line_step = spec.line_height_mm
    num_rules = int((spec.height_mm - spec.margin_bottom_mm - first_line_top) // line_step)
    for r_idx in range(num_rules):
        rule_y = first_line_top + r_idx * line_step + spec.glyph_height_mm + 1.2
        builder.add_node(
            NodeType.RULE,
            [x0, rule_y - 0.25, x1, rule_y + 0.25],
            parent_id=page_id,
            content="",
            constraints=ConstraintFlag.TEMPLATE_LOCKED,
            payload={"role": "answer_underline", "orientation": "horizontal", "line_index": r_idx},
        )

    prose_raw = (
        req.prose_text.strip()
        if req.prose_text and req.prose_text.strip()
        else "实验与日常记录：采用物理约束笔迹合成技术，在标准横线笔记本页面上保持自然连贯的书写节奏、真实个人字形特征与清晰版面秩序。\n字迹风格会随参考样本中横竖、撇捺、折钩、偏旁及标点覆盖率同步提升，支持打印导出与实拍效果预览。"
    )
    paragraphs = [p.strip() for p in prose_raw.splitlines() if p.strip()]
    body_reg = builder.add_node(
        NodeType.REGION,
        [x0, first_line_top, x1, spec.height_mm - spec.margin_bottom_mm],
        parent_id=page_id,
        content="essay_body",
        constraints=ConstraintFlag.NONE,
        payload={"role": "prose_region"},
    )

    y_cur = first_line_top
    all_glyph_ids: list[int] = []
    for para in paragraphs:
        if y_cur + spec.glyph_height_mm > spec.height_mm - spec.margin_bottom_mm - 6.0:
            break
        lines = layout_text_line(
            builder,
            body_reg,
            para,
            x0 + 1.0,
            y_cur,
            spec.content_width_mm - 2.0,
            spec=spec,
            handwritten=True,
            role="prose",
        )
        for ln in lines:
            all_glyph_ids.extend(ln.glyph_node_ids)
        y_cur += max(1, len(lines)) * line_step

    if req.formulas_text and req.formulas_text.strip():
        flines = [ln.strip() for ln in req.formulas_text.strip().splitlines() if ln.strip()]
        if flines and y_cur + 20.0 < spec.height_mm - spec.margin_bottom_mm:
            compile_math(
                builder,
                body_reg,
                flines[0],
                x0 + 10.0,
                y_cur + 3.0,
                spec=spec,
                scale=1.05,
                role="display_math",
            )

    if include_corr and all_glyph_ids:
        step = max(1, len(all_glyph_ids) // max(1, corr_count + 1))
        for idx in range(min(corr_count, len(all_glyph_ids))):
            target = all_glyph_ids[min(len(all_glyph_ids) - 1, (idx + 1) * step)]
            add_correction_annotation(builder, target, spec=spec)

    return builder.build()


def _compile_grid_notebook_graph(
    req: GenerationRequest,
    *,
    include_corr: bool = False,
    corr_count: int = 0,
) -> DocumentGraph:
    """Built-in A4 Chinese squared manuscript paper preset (`方格稿纸 / 作文纸`)."""
    page_w, page_h = 210.0, 297.0
    cols = 16
    rows = 19
    cell_mm = 10.5
    row_gap_mm = 1.8
    grid_w = cols * cell_mm
    x0 = round(0.5 * (page_w - grid_w), 2)
    x1 = x0 + grid_w
    y_top = 31.0
    spec = PageSpec(width_mm=page_w, height_mm=page_h)

    builder = DocumentGraphBuilder(
        metadata={
            "page_width_mm": page_w,
            "page_height_mm": page_h,
            "template_kind": "grid_notebook",
            "grid_cols": cols,
            "grid_rows": rows,
            "cell_mm": cell_mm,
            "seed": int(req.seed),
        }
    )
    page_id = builder.add_node(
        NodeType.PAGE,
        [0.0, 0.0, page_w, page_h],
        content="grid_notebook",
        constraints=ConstraintFlag.NONE,
        payload={"role": "page", "template_kind": "grid_notebook"},
    )
    title = (req.title or "方格作文稿纸").strip()
    builder.add_node(
        NodeType.REGION,
        [x0, 15.5, x1, 24.5],
        parent_id=page_id,
        content=title,
        constraints=ConstraintFlag.TEMPLATE_LOCKED,
        payload={"role": "title"},
    )

    # Emit locked Chinese manuscript paper rows (top/bottom horizontal rules + cell vertical dividers)
    for r in range(rows):
        ry0 = y_top + r * (cell_mm + row_gap_mm)
        ry1 = ry0 + cell_mm
        builder.add_node(
            NodeType.RULE,
            [x0, ry0 - 0.15, x1, ry0 + 0.15],
            parent_id=page_id,
            content="",
            constraints=ConstraintFlag.TEMPLATE_LOCKED,
            payload={"role": "grid_line", "orientation": "horizontal", "row": r},
        )
        builder.add_node(
            NodeType.RULE,
            [x0, ry1 - 0.15, x1, ry1 + 0.15],
            parent_id=page_id,
            content="",
            constraints=ConstraintFlag.TEMPLATE_LOCKED,
            payload={"role": "grid_line", "orientation": "horizontal", "row": r},
        )
        for c in range(cols + 1):
            cx = x0 + c * cell_mm
            builder.add_node(
                NodeType.RULE,
                [cx - 0.15, ry0, cx + 0.15, ry1],
                parent_id=page_id,
                content="",
                constraints=ConstraintFlag.TEMPLATE_LOCKED,
                payload={"role": "grid_line", "orientation": "vertical", "row": r, "col": c},
            )

    prose_raw = (
        req.prose_text.strip()
        if req.prose_text and req.prose_text.strip()
        else "日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。\n床前明月光，疑是地上霜。举头望明月，低头思故乡。"
    )
    paragraphs = [p.strip() for p in prose_raw.splitlines() if p.strip()]
    grid_region = builder.add_node(
        NodeType.REGION,
        [x0, y_top, x1, y_top + rows * (cell_mm + row_gap_mm)],
        parent_id=page_id,
        content="grid_body",
        constraints=ConstraintFlag.NONE,
        payload={"role": "grid_region"},
    )

    cur_row = 0
    all_glyph_ids: list[int] = []
    for para in paragraphs:
        chars = [ch for ch in para if not ch.isspace()]
        if not chars:
            continue
        # Classic 2-grid Chinese paragraph indent when paragraph fits cleanly
        col = 2 if len(chars) > 6 else 0
        row_glyphs: list[tuple[int, str]] = []
        idx = 0
        while idx < len(chars) and cur_row < rows:
            ry0 = y_top + cur_row * (cell_mm + row_gap_mm)
            ry1 = ry0 + cell_mm
            line_id = builder.add_node(
                NodeType.LINE,
                [x0, ry0, x1, ry1],
                parent_id=grid_region,
                content="",
                constraints=ConstraintFlag.NONE,
                payload={"role": "grid_line_text", "row": cur_row},
            )
            prev_gid: int | None = None
            while col < cols and idx < len(chars):
                ch = chars[idx]
                cx0 = x0 + col * cell_mm
                gy0 = ry0 + 1.85
                gy1 = ry1 - 1.85
                baseline_y = ry1 - 1.95
                gx0, gy0_b, gx1, gy1_b = compute_glyph_box_mm(
                    ch,
                    cx0 + 1.7,
                    cell_mm - 3.4,
                    gy0,
                    gy1,
                    baseline_y,
                )
                gid = builder.add_node(
                    NodeType.GLYPH,
                    [gx0, gy0_b, gx1, gy1_b],
                    parent_id=line_id,
                    content=ch,
                    constraints=(
                        ConstraintFlag.MANDATORY
                        | ConstraintFlag.HANDWRITTEN
                        | ConstraintFlag.LOCK_BOX
                    ),
                    payload={"role": "grid_glyph", "row": cur_row, "col": col},
                )
                if prev_gid is not None:
                    builder.add_edge(prev_gid, gid, EdgeType.NEXT)
                prev_gid = gid
                all_glyph_ids.append(gid)
                row_glyphs.append((gid, ch))
                col += 1
                idx += 1
            cur_row += 1
            col = 0

    if include_corr and all_glyph_ids:
        step = max(1, len(all_glyph_ids) // max(1, corr_count + 1))
        for i in range(min(corr_count, len(all_glyph_ids))):
            target = all_glyph_ids[min(len(all_glyph_ids) - 1, (i + 1) * step)]
            add_correction_annotation(builder, target, spec=spec)

    return builder.build()
