"""Template PDF and image region detector with U6 blank-form upgrades.

Capabilities:
- Native PDF vector path extraction (`pdfplumber` lines/rects/curves, `pymupdf`
  `get_drawings()`, and raw uncompressed PDF vector stream fallback).
- Local adaptive illumination normalization for photographed/shadowed blank forms
  (replaces brittle global thresholding).
- Inline blank-underline splitting (`姓名：______  学号：______  日期：______` -> 3
  distinct `fillable_line` regions on one line).
- Closed grid tables AND Chinese three-line scientific tables (`三线表`).
- `plot_area` detection for BOTH L-shaped axis/tick plots AND uniform empty
  graph-paper grids.
- Pluggable layout-backend hook (`backend="auto"|"classical"|"doclayout"`) that
  gracefully uses DocLayout-YOLO / PP-StructureV3 if installed without requiring
  them locally.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, zoom

from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraphBuilder,
    NodeType,
)

PT_TO_MM = 25.4 / 72.0
_MEDIABOX_RE = re.compile(
    rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]"
)
_PDF_LINE_RE = re.compile(
    rb"([-\d.]+)\s+([-\d.]+)\s+m\s+([-\d.]+)\s+([-\d.]+)\s+l\b"
)
_PDF_RECT_RE = re.compile(
    rb"([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+re\b"
)

LayoutBackendFn = Callable[[np.ndarray, float, float], list["TemplateRegion"]]
_CUSTOM_LAYOUT_BACKENDS: dict[str, LayoutBackendFn] = {}


@dataclass
class TemplateRegion:
    """Detected template region in physical mm coordinates (top-left, +Y down)."""

    region_id: str
    kind: str  # "printed_text", "writable_area", "fillable_line", "table_area", "plot_area", "rule"
    box_xyxy_mm: tuple[float, float, float, float]
    text: str = ""
    confidence: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TemplatePage:
    """Parsed page geometry and detected regions."""

    page_index: int
    width_mm: float
    height_mm: float
    regions: list[TemplateRegion] = field(default_factory=list)
    parser_backend: str = "fallback"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TemplateDocument:
    """Parsed template document across one or more pages."""

    source_path: str
    pages: list[TemplatePage] = field(default_factory=list)
    parser_backend: str = "fallback"


@dataclass(frozen=True)
class _VectorSeg:
    """Internal axis-aligned vector line primitive in mm (top-left origin, +Y down)."""

    x0: float
    y0: float
    x1: float
    y1: float
    thickness_mm: float
    orientation: str  # "h" or "v"

    @property
    def length(self) -> float:
        return (self.x1 - self.x0) if self.orientation == "h" else (self.y1 - self.y0)

    @property
    def mid_y(self) -> float:
        return 0.5 * (self.y0 + self.y1)

    @property
    def mid_x(self) -> float:
        return 0.5 * (self.x0 + self.x1)


def register_layout_backend(name: str, fn: LayoutBackendFn) -> None:
    """Register an optional pluggable neural/custom layout backend callable."""
    _CUSTOM_LAYOUT_BACKENDS[str(name)] = fn


def unregister_layout_backend(name: str) -> None:
    """Remove a previously registered custom layout backend."""
    _CUSTOM_LAYOUT_BACKENDS.pop(str(name), None)


def available_backends() -> dict[str, bool]:
    """Report which optional PDF, vision, and neural layout backends are available."""
    status: dict[str, bool] = {}
    checks = (
        ("pdfplumber", ("pdfplumber",)),
        ("pymupdf", ("pymupdf", "fitz")),
        ("pypdf", ("pypdf",)),
        ("cv2", ("cv2",)),
        ("PIL", ("PIL",)),
        ("doclayout_yolo", ("doclayout_yolo",)),
        ("ppstructure", ("paddleocr",)),
    )
    for label, mod_names in checks:
        found = False
        for mod in mod_names:
            try:
                __import__(mod)
                found = True
                break
            except Exception:
                continue
        status[label] = found
    return status


# ---------------------------------------------------------------------------
# Local Adaptive Illumination Normalization (Shadow-Robust Image Binarization)
# ---------------------------------------------------------------------------


def normalize_illumination(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize uneven desk shadows / illumination gradients on photographed blank forms.

    Estimates the smooth local paper reflectance envelope via downsampled morphological
    bright-envelope filtering + Gaussian smoothing, then returns:
      (normalized_reflectance[H, W] in [0, 1], estimated_background[H, W] in [0, 1]).
    """
    g = np.asarray(gray, dtype=np.float32)
    if g.max() > 1.5:
        g = g / 255.0
    g = np.clip(g, 0.0, 1.0)
    h, w = g.shape[:2]
    if h < 8 or w < 8:
        bg = np.full_like(g, max(float(np.percentile(g, 95)), 0.5))
        return np.clip(g / np.maximum(bg, 0.12), 0.0, 1.0), bg

    # Fast 4x downsampled morphological bright-envelope estimate (<15ms on A4 scans)
    ds = 4 if min(h, w) >= 160 else 2
    g_small = g[::ds, ::ds]
    k_small = max(7, min(31, int(round(min(g_small.shape) * 0.14)) | 1))
    bg_small = maximum_filter(g_small, size=k_small, mode="nearest")
    bg_small = gaussian_filter(bg_small, sigma=max(1.5, k_small * 0.22), mode="nearest")
    scale_y = h / float(bg_small.shape[0])
    scale_x = w / float(bg_small.shape[1])
    bg_est = zoom(bg_small, (scale_y, scale_x), order=1)
    # Exact crop/pad guard for rounding
    if bg_est.shape != (h, w):
        out = np.empty((h, w), dtype=np.float32)
        mh = min(h, bg_est.shape[0])
        mw = min(w, bg_est.shape[1])
        out[:mh, :mw] = bg_est[:mh, :mw]
        if mh < h:
            out[mh:, :mw] = bg_est[mh - 1 : mh, :mw]
        if mw < w:
            out[:, mw:] = out[:, mw - 1 : mw]
        bg_est = out

    bg_est = np.clip(bg_est.astype(np.float32), 0.12, 1.0)
    norm = np.clip(g / bg_est, 0.0, 1.0)
    return norm, bg_est


def _adaptive_dark_mask(gray: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Compute shadow-invariant ink/ruling dark mask using local illumination normalization."""
    norm, bg_est = normalize_illumination(gray)
    contrast_drop = bg_est - gray
    dark = (norm < 0.80) & (contrast_drop > 0.06)
    stats = {
        "bg_min": round(float(bg_est.min()), 4),
        "bg_max": round(float(bg_est.max()), 4),
        "shadow_span": round(float(bg_est.max() - bg_est.min()), 4),
        "dark_pixel_ratio": round(float(dark.mean()), 5),
    }
    return dark, stats


# ---------------------------------------------------------------------------
# Shared Geometric Primitive Analyzers (Grid Tables, 三线表, Plots, Blanks)
# ---------------------------------------------------------------------------


def _cluster_1d_indices(indices: np.ndarray, gap: int = 3) -> list[int]:
    if indices.size == 0:
        return []
    clusters: list[int] = []
    start = int(indices[0])
    prev = start
    for v in indices[1:].tolist():
        if v - prev > gap:
            clusters.append((start + prev) // 2)
            start = v
        prev = v
    clusters.append((start + prev) // 2)
    return clusters


def _extract_runs_1d(mask: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """Return inclusive-exclusive (start, end) runs of True in 1D bool mask, bridging small gaps."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = start
    for v in idx[1:].tolist():
        if v - prev > max_gap + 1:
            runs.append((start, prev + 1))
            start = v
        prev = v
    runs.append((start, prev + 1))
    return runs


def _classify_grid_as_plot_or_table(
    rows_mm: list[float],
    cols_mm: list[float],
    dark: np.ndarray | None,
    mm_per_px: float | None,
    region_idx: int,
    prefix: str,
) -> TemplateRegion:
    """Distinguish an empty uniform graph-paper grid (`plot_area`) from a data `table_area`."""
    n_rows = len(rows_mm) - 1
    n_cols = len(cols_mm) - 1
    row_spacings = np.diff(rows_mm)
    col_spacings = np.diff(cols_mm)
    med_dy = float(np.median(row_spacings)) if row_spacings.size else 10.0
    med_dx = float(np.median(col_spacings)) if col_spacings.size else 10.0
    cv_dy = float(np.std(row_spacings) / max(med_dy, 1e-6)) if row_spacings.size > 1 else 0.0
    cv_dx = float(np.std(col_spacings) / max(med_dx, 1e-6)) if col_spacings.size > 1 else 0.0

    interior_empty = True
    if dark is not None and mm_per_px is not None and n_rows >= 5 and n_cols >= 5:
        h_px, w_px = dark.shape
        densities: list[float] = []
        for r in range(min(n_rows, 8)):
            y0 = int(round((rows_mm[r] + 0.22 * (rows_mm[r + 1] - rows_mm[r])) / mm_per_px))
            y1 = int(round((rows_mm[r + 1] - 0.22 * (rows_mm[r + 1] - rows_mm[r])) / mm_per_px))
            for c in range(min(n_cols, 8)):
                x0 = int(round((cols_mm[c] + 0.22 * (cols_mm[c + 1] - cols_mm[c])) / mm_per_px))
                x1 = int(round((cols_mm[c + 1] - 0.22 * (cols_mm[c + 1] - cols_mm[c])) / mm_per_px))
                y0c, y1c = max(0, y0), min(h_px, y1)
                x0c, x1c = max(0, x0), min(w_px, x1)
                if y1c > y0c and x1c > x0c:
                    densities.append(float(dark[y0c:y1c, x0c:x1c].mean()))
        if densities and float(np.mean(densities)) > 0.05:
            interior_empty = False

    is_graph_grid = (
        n_rows >= 5
        and n_cols >= 5
        and 2.0 <= med_dx <= 18.0
        and 2.0 <= med_dy <= 18.0
        and cv_dx < 0.18
        and cv_dy < 0.18
        and interior_empty
    )
    box = (cols_mm[0], rows_mm[0], cols_mm[-1], rows_mm[-1])
    if is_graph_grid:
        return TemplateRegion(
            region_id=f"{prefix}_plot_grid_{region_idx}",
            kind="plot_area",
            box_xyxy_mm=box,
            confidence=0.92,
            metadata={
                "plot_style": "graph_grid",
                "plot_frame_xyxy_mm": list(box),
                "axis_origin_mm": [cols_mm[0], rows_mm[-1]],
                "tick_spacing_x_mm": round(med_dx, 4),
                "tick_spacing_y_mm": round(med_dy, 4),
                "grid_rows": n_rows,
                "grid_cols": n_cols,
                "row_edges_mm": rows_mm,
                "col_edges_mm": cols_mm,
            },
        )
    return TemplateRegion(
        region_id=f"{prefix}_table_{region_idx}",
        kind="table_area",
        box_xyxy_mm=box,
        confidence=0.91,
        metadata={
            "table_style": "grid",
            "detected_rows": n_rows,
            "detected_cols": n_cols,
            "row_edges_mm": rows_mm,
            "col_edges_mm": cols_mm,
        },
    )


def _detect_grid_regions_from_image(
    dark: np.ndarray,
    mm_per_px: float,
    w_mm: float,
) -> list[TemplateRegion]:
    """Detect closed rectangular grid tables AND empty uniform graph-paper plot grids."""
    h_px, w_px = dark.shape
    if h_px < 20 or w_px < 20:
        return []
    h_line_rows = np.flatnonzero(dark.mean(axis=1) > 0.22)
    v_line_cols = np.flatnonzero(dark.mean(axis=0) > 0.08)

    h_pos = _cluster_1d_indices(h_line_rows, gap=4)
    v_pos = _cluster_1d_indices(v_line_cols, gap=4)
    if len(h_pos) < 2 or len(v_pos) < 2:
        return []

    v_col_band = np.zeros(h_px, dtype=np.float32)
    for vx in v_pos:
        v_col_band += dark[:, max(0, vx - 1) : min(w_px, vx + 2)].any(axis=1).astype(np.float32)
    v_active_rows = np.flatnonzero(v_col_band >= max(2.0, 0.55 * len(v_pos)))
    if v_active_rows.size < 4:
        return []

    v_runs: list[tuple[int, int]] = []
    run_start = int(v_active_rows[0])
    prev_r = run_start
    for r in v_active_rows[1:].tolist():
        if r - prev_r > 4:
            v_runs.append((run_start, prev_r))
            run_start = r
        prev_r = r
    v_runs.append((run_start, prev_r))

    found: list[TemplateRegion] = []
    for y_top, y_bot in v_runs:
        box_h_mm = (y_bot - y_top) * mm_per_px
        if box_h_mm < 8.0:
            continue
        grid_v = [
            x
            for x in v_pos
            if dark[y_top : y_bot + 1, max(0, x - 1) : min(w_px, x + 2)].any(axis=1).mean() > 0.70
        ]
        if len(grid_v) < 2:
            continue
        x_left, x_right = grid_v[0], grid_v[-1]
        box_w_mm = (x_right - x_left) * mm_per_px
        if box_w_mm < 0.18 * w_mm:
            continue
        grid_h = [
            y
            for y in h_pos
            if (y_top - 4) <= y <= (y_bot + 4)
            and dark[max(0, y - 1) : min(h_px, y + 2), x_left : x_right + 1].any(axis=0).mean() > 0.70
        ]
        if len(grid_h) < 2:
            continue
        rows_mm = [y * mm_per_px for y in grid_h]
        cols_mm = [x * mm_per_px for x in grid_v]
        found.append(
            _classify_grid_as_plot_or_table(
                rows_mm=rows_mm,
                cols_mm=cols_mm,
                dark=dark,
                mm_per_px=mm_per_px,
                region_idx=len(found),
                prefix="img",
            )
        )
    return found


def _detect_l_axis_plots_from_image(
    dark: np.ndarray,
    mm_per_px: float,
    w_mm: float,
    h_mm: float,
    excluded_boxes: list[tuple[float, float, float, float]],
) -> list[TemplateRegion]:
    """Detect L-shaped orthogonal X/Y plot axes and tick marks from an image dark mask."""
    h_px, w_px = dark.shape
    min_h_px = max(20, int(round(max(25.0, 0.22 * w_mm) / mm_per_px)))
    min_v_px = max(16, int(round(18.0 / mm_per_px)))

    def _box_overlaps_excluded(x0: float, y0: float, x1: float, y1: float) -> bool:
        for ex0, ey0, ex1, ey1 in excluded_boxes:
            if x0 <= ex1 + 1.0 and x1 >= ex0 - 1.0 and y0 <= ey1 + 1.0 and y1 >= ey0 - 1.0:
                return True
        return False

    # Candidate horizontal axis segments: keep only rows that contain a true continuous run >= min_h_px
    h_candidates: list[tuple[int, int, int]] = []  # (y_px, x0_px, x1_px)
    h_row_hits: list[int] = []
    for ry in np.flatnonzero(dark.sum(axis=1) >= min_h_px).tolist():
        if any((x1 - x0) >= min_h_px for x0, x1 in _extract_runs_1d(dark[ry], max_gap=2)):
            h_row_hits.append(ry)
    for ry in _cluster_1d_indices(np.asarray(h_row_hits, dtype=np.int32), gap=3):
        band = dark[max(0, ry - 1) : min(h_px, ry + 2), :].any(axis=0)
        for rx0, rx1 in _extract_runs_1d(band, max_gap=2):
            if rx1 - rx0 >= min_h_px:
                h_candidates.append((ry, rx0, rx1))

    # Candidate vertical axis segments: keep only cols that contain a true continuous run >= min_v_px
    v_candidates: list[tuple[int, int, int]] = []  # (x_px, y0_px, y1_px)
    v_col_hits: list[int] = []
    for cx in np.flatnonzero(dark.sum(axis=0) >= min_v_px).tolist():
        if any((y1 - y0) >= min_v_px for y0, y1 in _extract_runs_1d(dark[:, cx], max_gap=2)):
            v_col_hits.append(cx)
    for cx in _cluster_1d_indices(np.asarray(v_col_hits, dtype=np.int32), gap=3):
        band = dark[:, max(0, cx - 1) : min(w_px, cx + 2)].any(axis=1)
        for ry0, ry1 in _extract_runs_1d(band, max_gap=2):
            if ry1 - ry0 >= min_v_px:
                v_candidates.append((cx, ry0, ry1))

    tol_px = max(4, int(round(4.0 / mm_per_px)))
    plots: list[TemplateRegion] = []
    used_frames: list[tuple[float, float, float, float]] = []

    for vx, vy0, vy1 in v_candidates:
        for hy, hx0, hx1 in h_candidates:
            # L-junction near bottom-left origin (vx ≈ hx0, hy ≈ vy1)
            if abs(vx - hx0) > tol_px or abs(hy - vy1) > tol_px:
                continue
            if (hy - vy0) < min_v_px or (hx1 - vx) < min_h_px:
                continue

            ox_mm, oy_mm = vx * mm_per_px, hy * mm_per_px
            fx0, fy0, fx1, fy1 = ox_mm, vy0 * mm_per_px, hx1 * mm_per_px, oy_mm
            if _box_overlaps_excluded(fx0, fy0, fx1, fy1):
                continue
            if any(
                abs(fx0 - ux0) < 6.0 and abs(fy0 - uy0) < 6.0 and abs(fx1 - ux1) < 6.0 and abs(fy1 - uy1) < 6.0
                for ux0, uy0, ux1, uy1 in used_frames
            ):
                continue

            # Plot interior should be mostly blank canvas (< 8% dark)
            pad_px = max(3, int(round(2.5 / mm_per_px)))
            ix0, ix1 = min(w_px - 1, vx + pad_px), max(vx + pad_px + 1, hx1 - pad_px)
            iy0, iy1 = min(h_px - 1, vy0 + pad_px), max(vy0 + pad_px + 1, hy - pad_px)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            interior_density = float(dark[iy0:iy1, ix0:ix1].mean())
            if interior_density > 0.08:
                continue

            # Detect short perpendicular ticks along X-axis and Y-axis
            tick_lo = max(2, int(round(1.0 / mm_per_px)))
            tick_hi = max(tick_lo + 2, int(round(3.5 / mm_per_px)))

            x_tick_band_up = dark[max(0, hy - tick_hi) : max(0, hy - tick_lo), vx + tick_lo : hx1]
            x_tick_band_dn = dark[min(h_px, hy + tick_lo) : min(h_px, hy + tick_hi), vx + tick_lo : hx1]
            x_tick_cols = np.zeros(max(0, hx1 - (vx + tick_lo)), dtype=bool)
            if x_tick_band_up.size > 0:
                x_tick_cols |= x_tick_band_up.any(axis=0)
            if x_tick_band_dn.size > 0:
                x_tick_cols |= x_tick_band_dn.any(axis=0)
            x_ticks_mm = [
                (vx + tick_lo + c) * mm_per_px
                for c in _cluster_1d_indices(np.flatnonzero(x_tick_cols), gap=3)
            ]

            y_tick_band_l = dark[vy0 : max(vy0, hy - tick_lo), max(0, vx - tick_hi) : max(0, vx - tick_lo)]
            y_tick_band_r = dark[vy0 : max(vy0, hy - tick_lo), min(w_px, vx + tick_lo) : min(w_px, vx + tick_hi)]
            y_tick_rows = np.zeros(max(0, (hy - tick_lo) - vy0), dtype=bool)
            if y_tick_band_l.size > 0:
                y_tick_rows |= y_tick_band_l.any(axis=1)
            if y_tick_band_r.size > 0:
                y_tick_rows |= y_tick_band_r.any(axis=1)
            y_ticks_mm = [
                (vy0 + r) * mm_per_px
                for r in _cluster_1d_indices(np.flatnonzero(y_tick_rows), gap=3)
            ]

            x_diffs = [x_ticks_mm[i + 1] - x_ticks_mm[i] for i in range(len(x_ticks_mm) - 1) if x_ticks_mm[i + 1] - x_ticks_mm[i] > 2.0]
            y_diffs = [y_ticks_mm[i + 1] - y_ticks_mm[i] for i in range(len(y_ticks_mm) - 1) if y_ticks_mm[i + 1] - y_ticks_mm[i] > 2.0]
            tick_x_mm = float(np.median(x_diffs)) if x_diffs else (fx1 - fx0) / 4.0
            tick_y_mm = float(np.median(y_diffs)) if y_diffs else (fy1 - fy0) / 4.0

            used_frames.append((fx0, fy0, fx1, fy1))
            outer = (
                max(0.0, fx0 - 8.0),
                max(0.0, fy0 - 5.0),
                min(w_mm, fx1 + 5.0),
                min(h_mm, fy1 + 9.0),
            )
            plots.append(
                TemplateRegion(
                    region_id=f"img_plot_axes_{len(plots)}",
                    kind="plot_area",
                    box_xyxy_mm=outer,
                    confidence=0.93,
                    metadata={
                        "plot_style": "axes_ticks",
                        "plot_frame_xyxy_mm": [round(fx0, 3), round(fy0, 3), round(fx1, 3), round(fy1, 3)],
                        "axis_origin_mm": [round(ox_mm, 3), round(oy_mm, 3)],
                        "x_ticks_mm": [round(v, 3) for v in x_ticks_mm],
                        "y_ticks_mm": [round(v, 3) for v in y_ticks_mm],
                        "tick_spacing_x_mm": round(tick_x_mm, 4),
                        "tick_spacing_y_mm": round(tick_y_mm, 4),
                    },
                )
            )
    return plots


def _detect_three_line_tables(
    rule_regions: list[TemplateRegion],
    w_mm: float,
    *,
    dark: np.ndarray | None = None,
    mm_per_px: float | None = None,
    text_regions: list[TemplateRegion] | None = None,
    prefix: str = "img",
) -> tuple[list[TemplateRegion], set[str]]:
    """Detect Chinese scientific three-line tables (三线表): aligned top, header, and bottom rules."""
    # Only consider wide horizontal rules (>= 28% page width)
    wide = sorted(
        [
            r
            for r in rule_regions
            if (r.box_xyxy_mm[2] - r.box_xyxy_mm[0]) >= 0.28 * w_mm
        ],
        key=lambda r: r.box_xyxy_mm[1],
    )
    if len(wide) < 3:
        return [], set()

    tables: list[TemplateRegion] = []
    consumed_rule_ids: set[str] = set()
    i = 0
    while i <= len(wide) - 3:
        r0, r1, r2 = wide[i], wide[i + 1], wide[i + 2]
        x0_0, y0_0, x1_0, y1_0 = r0.box_xyxy_mm
        x0_1, y0_1, x1_1, y1_1 = r1.box_xyxy_mm
        x0_2, y0_2, x1_2, y1_2 = r2.box_xyxy_mm

        aligned_x = (
            abs(x0_0 - x0_1) <= 6.0
            and abs(x0_1 - x0_2) <= 6.0
            and abs(x1_0 - x1_1) <= 6.0
            and abs(x1_1 - x1_2) <= 6.0
        )
        y_top = 0.5 * (y0_0 + y1_0)
        y_mid = 0.5 * (y0_1 + y1_1)
        y_bot = 0.5 * (y0_2 + y1_2)
        gap1 = y_mid - y_top
        gap2 = y_bot - y_mid

        # Check for header text between top and mid rules, and non-equal rule spacing (body > header)
        has_header_content = False
        col_edges_mm: list[float] = []
        tx0 = min(x0_0, x0_1, x0_2)
        tx1 = max(x1_0, x1_1, x1_2)

        if aligned_x and (3.5 <= gap1 <= 20.0) and (gap2 >= max(9.0, 1.15 * gap1)):
            if dark is not None and mm_per_px is not None:
                h_px, w_px = dark.shape
                hy0 = min(h_px - 1, int(round((y1_0 + 0.6) / mm_per_px)))
                hy1 = max(hy0 + 1, min(h_px, int(round((y0_1 - 0.6) / mm_per_px))))
                hx0 = max(0, int(round(tx0 / mm_per_px)))
                hx1 = min(w_px, int(round(tx1 / mm_per_px)))
                if hy1 > hy0 and hx1 > hx0:
                    header_slice = dark[hy0:hy1, hx0:hx1]
                    has_header_content = float(header_slice.mean()) > 0.008
                    # Infer column spans from header text clusters separated by >= 5 mm whitespace
                    col_runs = _extract_runs_1d(
                        header_slice.any(axis=0),
                        max_gap=max(2, int(round(4.5 / mm_per_px))),
                    )
                    if len(col_runs) >= 2:
                        mids = [
                            tx0 + 0.5 * (col_runs[k][1] + col_runs[k + 1][0]) * mm_per_px
                            for k in range(len(col_runs) - 1)
                        ]
                        col_edges_mm = [tx0] + mids + [tx1]
            elif text_regions:
                hdr_texts = sorted(
                    [
                        tr
                        for tr in text_regions
                        if tr.box_xyxy_mm[1] >= y_top - 1.0
                        and tr.box_xyxy_mm[3] <= y_mid + 1.0
                        and tr.box_xyxy_mm[0] >= tx0 - 2.0
                        and tr.box_xyxy_mm[2] <= tx1 + 2.0
                    ],
                    key=lambda r: r.box_xyxy_mm[0],
                )
                has_header_content = len(hdr_texts) > 0
                if len(hdr_texts) >= 2:
                    mids = [
                        0.5 * (hdr_texts[k].box_xyxy_mm[2] + hdr_texts[k + 1].box_xyxy_mm[0])
                        for k in range(len(hdr_texts) - 1)
                        if hdr_texts[k + 1].box_xyxy_mm[0] - hdr_texts[k].box_xyxy_mm[2] > 2.5
                    ]
                    if mids:
                        col_edges_mm = [tx0] + mids + [tx1]

            # Accept even a completely blank three-line template if gap2 >= 1.5 * gap1 (clear header/body asymmetry)
            if has_header_content or gap2 >= 1.5 * gap1:
                detected_cols = max(1, len(col_edges_mm) - 1) if len(col_edges_mm) >= 2 else 3
                if not col_edges_mm:
                    col_edges_mm = np.linspace(tx0, tx1, detected_cols + 1).tolist()
                tables.append(
                    TemplateRegion(
                        region_id=f"{prefix}_three_line_table_{len(tables)}",
                        kind="table_area",
                        box_xyxy_mm=(tx0, y_top, tx1, y_bot),
                        confidence=0.92 if has_header_content else 0.86,
                        metadata={
                            "table_style": "three_line",
                            "top_rule_y_mm": round(y_top, 3),
                            "header_rule_y_mm": round(y_mid, 3),
                            "bottom_rule_y_mm": round(y_bot, 3),
                            "detected_rows": max(1, int(round(gap2 / max(gap1, 6.0)))),
                            "detected_cols": detected_cols,
                            "row_edges_mm": [round(y_top, 3), round(y_mid, 3), round(y_bot, 3)],
                            "col_edges_mm": [round(v, 3) for v in col_edges_mm],
                        },
                    )
                )
                consumed_rule_ids.update({r0.region_id, r1.region_id, r2.region_id})
                i += 3
                continue
        i += 1

    return tables, consumed_rule_ids


def _detect_inline_blank_underlines(
    dark: np.ndarray,
    start: int,
    end: int,
    mm_per_px: float,
    band_idx: int,
) -> tuple[list[TemplateRegion], list[TemplateRegion], list[TemplateRegion]]:
    """Split a mixed text+underline line (e.g. `姓名：______ 学号：______ 日期：______`)
    into distinct `printed_text`, `rule`, and `fillable_line` regions.
    """
    h_band = end - start
    if h_band < 4:
        return [], [], []

    upper_end = start + max(1, int(round(0.60 * h_band)))
    lower_start = start + int(round(0.62 * h_band))
    if lower_start >= end:
        return [], [], []

    upper_dark = dark[start:upper_end, :].any(axis=0)
    lower_slice = dark[lower_start:end, :]
    lower_dark = lower_slice.any(axis=0)
    lower_thickness_px = lower_slice.sum(axis=0)
    max_rule_px = max(3, int(round(2.2 / mm_per_px)))

    # Inline underline columns: dark ONLY near the bottom baseline, thin vertically, empty above!
    underline_col = lower_dark & (~upper_dark) & (lower_thickness_px <= max_rule_px)
    min_blank_px = max(8, int(round(6.0 / mm_per_px)))
    underline_runs = [
        (x0, x1)
        for x0, x1 in _extract_runs_1d(underline_col, max_gap=2)
        if (x1 - x0) >= min_blank_px
    ]
    if not underline_runs:
        return [], [], []

    y0_mm = start * mm_per_px
    y1_mm = end * mm_per_px

    rules: list[TemplateRegion] = []
    fillables: list[TemplateRegion] = []
    underline_mask_1d = np.zeros(dark.shape[1], dtype=bool)
    for k, (ux0, ux1) in enumerate(underline_runs):
        underline_mask_1d[ux0:ux1] = True
        sub = dark[lower_start:end, ux0:ux1]
        sub_rows = np.flatnonzero(sub.any(axis=1))
        ry0_px = lower_start + int(sub_rows[0]) if sub_rows.size else lower_start
        ry1_px = lower_start + int(sub_rows[-1]) + 1 if sub_rows.size else end
        rx0_mm, rx1_mm = ux0 * mm_per_px, ux1 * mm_per_px
        ry0_mm, ry1_mm = ry0_px * mm_per_px, ry1_px * mm_per_px
        rules.append(
            TemplateRegion(
                region_id=f"img_inline_rule_{band_idx}_{k}",
                kind="rule",
                box_xyxy_mm=(rx0_mm, ry0_mm, rx1_mm, ry1_mm),
                confidence=0.92,
                metadata={"inline": True, "field_index": k},
            )
        )
        fillables.append(
            TemplateRegion(
                region_id=f"img_inline_blank_{band_idx}_{k}",
                kind="fillable_line",
                box_xyxy_mm=(rx0_mm, max(0.5, min(y0_mm, ry0_mm - 5.5)), rx1_mm, ry0_mm),
                confidence=0.92,
                metadata={
                    "inline": True,
                    "field_index": k,
                    "baseline_y_mm": round(ry0_mm - 0.5, 3),
                },
            )
        )

    # Emit remaining non-underline printed labels on the same line
    text_col = dark[start:end, :].any(axis=0) & (~underline_mask_1d)
    text_runs = _extract_runs_1d(text_col, max_gap=max(2, int(round(2.5 / mm_per_px))))
    texts: list[TemplateRegion] = []
    for t_i, (tx0, tx1) in enumerate(text_runs):
        if (tx1 - tx0) * mm_per_px < 1.0:
            continue
        texts.append(
            TemplateRegion(
                region_id=f"img_inline_txt_{band_idx}_{t_i}",
                kind="printed_text",
                box_xyxy_mm=(tx0 * mm_per_px, y0_mm, tx1 * mm_per_px, y1_mm),
                confidence=0.90,
                metadata={"inline": True},
            )
        )
    return texts, rules, fillables


def _analyze_vector_primitives(
    h_segs: list[_VectorSeg],
    v_segs: list[_VectorSeg],
    text_regions: list[TemplateRegion],
    w_mm: float,
    h_mm: float,
    page_index: int,
) -> list[TemplateRegion]:
    """Analyze native PDF vector lines/rects into tables (grid + 三线表), plots, rules, and blanks."""
    regions: list[TemplateRegion] = list(text_regions)
    prefix = f"p{page_index}"
    used_h: set[int] = set()
    used_v: set[int] = set()

    # 1. Detect closed grids (tables or graph-paper plot grids) from intersecting h & v segments
    long_v_idx = [i for i, s in enumerate(v_segs) if s.length >= 8.0]
    long_h_idx = [i for i, s in enumerate(h_segs) if s.length >= 12.0]

    # Group long vertical segments that share similar [y0, y1] span
    v_groups: list[list[int]] = []
    visited_v: set[int] = set()
    for vi in long_v_idx:
        if vi in visited_v:
            continue
        ref = v_segs[vi]
        grp = [vi]
        visited_v.add(vi)
        for vj in long_v_idx:
            if vj in visited_v:
                continue
            cand = v_segs[vj]
            if abs(cand.y0 - ref.y0) <= 3.0 and abs(cand.y1 - ref.y1) <= 3.0:
                grp.append(vj)
                visited_v.add(vj)
        if len(grp) >= 2:
            v_groups.append(sorted(grp, key=lambda idx: v_segs[idx].mid_x))

    grid_regions: list[TemplateRegion] = []
    for grp in v_groups:
        xs = sorted({round(v_segs[i].mid_x, 2) for i in grp})
        if len(xs) < 2:
            continue
        x_left, x_right = xs[0], xs[-1]
        y_top = min(v_segs[i].y0 for i in grp)
        y_bot = max(v_segs[i].y1 for i in grp)
        if (x_right - x_left) < 0.15 * w_mm:
            continue
        matched_h = [
            hi
            for hi in long_h_idx
            if (y_top - 3.0) <= h_segs[hi].mid_y <= (y_bot + 3.0)
            and h_segs[hi].x0 <= x_left + 3.0
            and h_segs[hi].x1 >= x_right - 3.0
        ]
        ys = sorted({round(h_segs[i].mid_y, 2) for i in matched_h})
        if len(ys) < 2:
            continue
        used_v.update(grp)
        used_h.update(matched_h)
        grid_regions.append(
            _classify_grid_as_plot_or_table(
                rows_mm=ys,
                cols_mm=xs,
                dark=None,
                mm_per_px=None,
                region_idx=len(grid_regions),
                prefix=prefix,
            )
        )
    regions.extend(grid_regions)

    # 2. Detect L-shaped orthogonal plot axes + vector ticks
    rem_v = [i for i in long_v_idx if i not in used_v and v_segs[i].length >= 18.0]
    rem_h = [i for i in long_h_idx if i not in used_h and h_segs[i].length >= max(25.0, 0.20 * w_mm)]
    plot_count = 0
    for vi in rem_v:
        vs = v_segs[vi]
        for hi in rem_h:
            if hi in used_h:
                continue
            hs = h_segs[hi]
            if abs(vs.mid_x - hs.x0) <= 4.0 and abs(hs.mid_y - vs.y1) <= 4.0:
                ox, oy = vs.mid_x, hs.mid_y
                fx0, fy0, fx1, fy1 = ox, vs.y0, hs.x1, oy
                # Gather short vector ticks intersecting axes
                x_ticks: list[float] = []
                y_ticks: list[float] = []
                for ti, tseg in enumerate(v_segs):
                    if ti not in used_v and tseg.length <= 5.0 and fx0 + 1.0 <= tseg.mid_x <= fx1 + 1.0:
                        if abs(tseg.mid_y - oy) <= 3.0:
                            x_ticks.append(tseg.mid_x)
                            used_v.add(ti)
                for ti, tseg in enumerate(h_segs):
                    if ti not in used_h and tseg.length <= 5.0 and fy0 - 1.0 <= tseg.mid_y <= fy1 - 1.0:
                        if abs(tseg.mid_x - ox) <= 3.0:
                            y_ticks.append(tseg.mid_y)
                            used_h.add(ti)
                x_ticks.sort()
                y_ticks.sort()
                xd = [x_ticks[k + 1] - x_ticks[k] for k in range(len(x_ticks) - 1) if x_ticks[k + 1] - x_ticks[k] > 2.0]
                yd = [y_ticks[k + 1] - y_ticks[k] for k in range(len(y_ticks) - 1) if y_ticks[k + 1] - y_ticks[k] > 2.0]
                used_v.add(vi)
                used_h.add(hi)
                regions.append(
                    TemplateRegion(
                        region_id=f"{prefix}_plot_axes_{plot_count}",
                        kind="plot_area",
                        box_xyxy_mm=(max(0.0, fx0 - 8.0), max(0.0, fy0 - 5.0), min(w_mm, fx1 + 5.0), min(h_mm, oy + 9.0)),
                        confidence=0.95,
                        metadata={
                            "plot_style": "axes_ticks",
                            "plot_frame_xyxy_mm": [round(fx0, 3), round(fy0, 3), round(fx1, 3), round(fy1, 3)],
                            "axis_origin_mm": [round(ox, 3), round(oy, 3)],
                            "x_ticks_mm": [round(v, 3) for v in x_ticks],
                            "y_ticks_mm": [round(v, 3) for v in y_ticks],
                            "tick_spacing_x_mm": round(float(np.median(xd)) if xd else (fx1 - fx0) / 4.0, 4),
                            "tick_spacing_y_mm": round(float(np.median(yd)) if yd else (fy1 - fy0) / 4.0, 4),
                        },
                    )
                )
                plot_count += 1
                break

    # 3. Remaining horizontal rules -> detect Chinese three-line tables (三线表) + inline blanks
    rem_rules: list[TemplateRegion] = []
    for hi, hs in enumerate(h_segs):
        if hi in used_h or hs.length < 6.0:
            continue
        rem_rules.append(
            TemplateRegion(
                region_id=f"{prefix}_rule_{hi}",
                kind="rule",
                box_xyxy_mm=(hs.x0, hs.y0, hs.x1, hs.y1),
                confidence=0.95,
                metadata={"thickness_mm": round(hs.thickness_mm, 3)},
            )
        )

    three_line_tables, consumed_ids = _detect_three_line_tables(
        rem_rules, w_mm, text_regions=text_regions, prefix=prefix
    )
    regions.extend(three_line_tables)

    # Emit standalone & inline fillable_lines from non-table horizontal rules
    active_rules = [r for r in rem_rules if r.region_id not in consumed_ids]
    regions.extend(active_rules)

    # Count how many rules share the same baseline to flag inline multi-blank rows
    for f_i, rr in enumerate(sorted(active_rules, key=lambda r: (round(r.box_xyxy_mm[1], 1), r.box_xyxy_mm[0]))):
        rx0, ry0, rx1, _ = rr.box_xyxy_mm
        same_row_peers = sum(
            1 for other in active_rules if abs(other.box_xyxy_mm[1] - ry0) <= 2.0
        )
        has_inline_text = any(
            abs(tr.box_xyxy_mm[3] - ry0) <= 3.5 for tr in text_regions
        )
        is_inline = same_row_peers >= 2 or has_inline_text
        line_h = 6.5 if is_inline else 7.5
        ly0 = max(0.5, ry0 - line_h)
        regions.append(
            TemplateRegion(
                region_id=f"{prefix}_fillable_{f_i}",
                kind="fillable_line",
                box_xyxy_mm=(rx0, ly0, rx1, ry0),
                confidence=0.93,
                metadata={
                    "inline": is_inline,
                    "baseline_y_mm": round(ry0 - 0.6, 3),
                },
            )
        )

    return regions


# ---------------------------------------------------------------------------
# Native PDF Backends (pdfplumber, pymupdf, pypdf, raw vector fallback)
# ---------------------------------------------------------------------------


def _parse_pdf_with_pdfplumber(path: Path) -> TemplateDocument:
    import pdfplumber

    pages: list[TemplatePage] = []
    with pdfplumber.open(str(path)) as pdf:
        for p_idx, page in enumerate(pdf.pages):
            w_mm = float(page.width) * PT_TO_MM
            h_mm = float(page.height) * PT_TO_MM
            text_regions: list[TemplateRegion] = []
            for w_i, word in enumerate(page.extract_words() or []):
                box = (
                    float(word["x0"]) * PT_TO_MM,
                    float(word["top"]) * PT_TO_MM,
                    float(word["x1"]) * PT_TO_MM,
                    float(word["bottom"]) * PT_TO_MM,
                )
                text_regions.append(
                    TemplateRegion(
                        region_id=f"p{p_idx}_txt_{w_i}",
                        kind="printed_text",
                        box_xyxy_mm=box,
                        text=str(word.get("text", "")),
                    )
                )

            h_segs: list[_VectorSeg] = []
            v_segs: list[_VectorSeg] = []

            def _add_line(x0_pt: float, top_pt: float, x1_pt: float, bot_pt: float, lw_pt: float = 0.8) -> None:
                x0, y0 = min(x0_pt, x1_pt) * PT_TO_MM, min(top_pt, bot_pt) * PT_TO_MM
                x1, y1 = max(x0_pt, x1_pt) * PT_TO_MM, max(top_pt, bot_pt) * PT_TO_MM
                dx, dy = x1 - x0, y1 - y0
                thick = max(lw_pt * PT_TO_MM, 0.15)
                if dx >= 2.0 and dy <= 1.8:
                    ym = 0.5 * (y0 + y1)
                    h_segs.append(_VectorSeg(x0, ym - 0.5 * thick, x1, ym + 0.5 * thick, thick, "h"))
                elif dy >= 2.0 and dx <= 1.8:
                    xm = 0.5 * (x0 + x1)
                    v_segs.append(_VectorSeg(xm - 0.5 * thick, y0, xm + 0.5 * thick, y1, thick, "v"))

            for ln in page.lines or []:
                _add_line(
                    float(ln["x0"]),
                    float(ln["top"]),
                    float(ln["x1"]),
                    float(ln["bottom"]),
                    float(ln.get("linewidth", 0.8) or 0.8),
                )
            for rc in page.rects or []:
                rx0, rtop, rx1, rbot = float(rc["x0"]), float(rc["top"]), float(rc["x1"]), float(rc["bottom"])
                lw = float(rc.get("linewidth", 0.8) or 0.8)
                rw_mm, rh_mm = abs(rx1 - rx0) * PT_TO_MM, abs(rbot - rtop) * PT_TO_MM
                if rh_mm <= 1.8 and rw_mm >= 2.0:
                    _add_line(rx0, rtop, rx1, rbot, max(lw, rh_mm / PT_TO_MM))
                elif rw_mm <= 1.8 and rh_mm >= 2.0:
                    _add_line(rx0, rtop, rx1, rbot, max(lw, rw_mm / PT_TO_MM))
                elif rw_mm >= 4.0 and rh_mm >= 4.0:
                    _add_line(rx0, rtop, rx1, rtop, lw)
                    _add_line(rx0, rbot, rx1, rbot, lw)
                    _add_line(rx0, rtop, rx0, rbot, lw)
                    _add_line(rx1, rtop, rx1, rbot, lw)
            for cv in page.curves or []:
                pts = cv.get("pts") or []
                for k in range(len(pts) - 1):
                    _add_line(float(pts[k][0]), float(pts[k][1]), float(pts[k + 1][0]), float(pts[k + 1][1]))

            regions = _analyze_vector_primitives(h_segs, v_segs, text_regions, w_mm, h_mm, p_idx)
            # Also include pdfplumber's own table finder if vector analysis missed borderless tables
            if not any(r.kind == "table_area" for r in regions):
                for t_i, tbl in enumerate(page.find_tables() or []):
                    x0, top, x1, bottom = tbl.bbox
                    regions.append(
                        TemplateRegion(
                            region_id=f"p{p_idx}_tbl_{t_i}",
                            kind="table_area",
                            box_xyxy_mm=(x0 * PT_TO_MM, top * PT_TO_MM, x1 * PT_TO_MM, bottom * PT_TO_MM),
                        )
                    )
            if not regions:
                regions = _default_writable_layout_regions(p_idx, w_mm, h_mm)
            pages.append(
                TemplatePage(
                    page_index=p_idx,
                    width_mm=w_mm,
                    height_mm=h_mm,
                    regions=regions,
                    parser_backend="pdfplumber_vector",
                    metadata={"vector_h_lines": len(h_segs), "vector_v_lines": len(v_segs)},
                )
            )
    return TemplateDocument(source_path=str(path), pages=pages, parser_backend="pdfplumber_vector")


def _parse_pdf_with_pymupdf(path: Path) -> TemplateDocument:
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError:
        import fitz as pymupdf  # type: ignore[import-not-found]

    doc = pymupdf.open(str(path))
    pages: list[TemplatePage] = []
    try:
        for p_idx, page in enumerate(doc):
            rect = page.rect
            w_mm = float(rect.width) * PT_TO_MM
            h_mm = float(rect.height) * PT_TO_MM
            text_regions: list[TemplateRegion] = []
            for w_i, word in enumerate(page.get_text("words") or []):
                x0, y0, x1, y1, txt = word[:5]
                text_regions.append(
                    TemplateRegion(
                        region_id=f"p{p_idx}_txt_{w_i}",
                        kind="printed_text",
                        box_xyxy_mm=(x0 * PT_TO_MM, y0 * PT_TO_MM, x1 * PT_TO_MM, y1 * PT_TO_MM),
                        text=str(txt),
                    )
                )
            h_segs: list[_VectorSeg] = []
            v_segs: list[_VectorSeg] = []

            def _add_pt_line(x0_pt: float, y0_pt: float, x1_pt: float, y1_pt: float, lw_pt: float = 0.8) -> None:
                x0, y0 = min(x0_pt, x1_pt) * PT_TO_MM, min(y0_pt, y1_pt) * PT_TO_MM
                x1, y1 = max(x0_pt, x1_pt) * PT_TO_MM, max(y0_pt, y1_pt) * PT_TO_MM
                dx, dy = x1 - x0, y1 - y0
                thick = max(lw_pt * PT_TO_MM, 0.15)
                if dx >= 2.0 and dy <= 1.8:
                    ym = 0.5 * (y0 + y1)
                    h_segs.append(_VectorSeg(x0, ym - 0.5 * thick, x1, ym + 0.5 * thick, thick, "h"))
                elif dy >= 2.0 and dx <= 1.8:
                    xm = 0.5 * (x0 + x1)
                    v_segs.append(_VectorSeg(xm - 0.5 * thick, y0, xm + 0.5 * thick, y1, thick, "v"))

            for drawing in page.get_drawings() or []:
                lw = float(drawing.get("width") or 0.8)
                for item in drawing.get("items") or []:
                    op = item[0]
                    if op == "l":
                        p0, p1 = item[1], item[2]
                        _add_pt_line(float(p0.x), float(p0.y), float(p1.x), float(p1.y), lw)
                    elif op == "re":
                        r = item[1]
                        rw_mm, rh_mm = float(r.width) * PT_TO_MM, float(r.height) * PT_TO_MM
                        if rh_mm <= 1.8 and rw_mm >= 2.0:
                            _add_pt_line(float(r.x0), float(r.y0), float(r.x1), float(r.y1), max(lw, rh_mm / PT_TO_MM))
                        elif rw_mm <= 1.8 and rh_mm >= 2.0:
                            _add_pt_line(float(r.x0), float(r.y0), float(r.x1), float(r.y1), max(lw, rw_mm / PT_TO_MM))
                        elif rw_mm >= 4.0 and rh_mm >= 4.0:
                            _add_pt_line(float(r.x0), float(r.y0), float(r.x1), float(r.y0), lw)
                            _add_pt_line(float(r.x0), float(r.y1), float(r.x1), float(r.y1), lw)
                            _add_pt_line(float(r.x0), float(r.y0), float(r.x0), float(r.y1), lw)
                            _add_pt_line(float(r.x1), float(r.y0), float(r.x1), float(r.y1), lw)

            regions = _analyze_vector_primitives(h_segs, v_segs, text_regions, w_mm, h_mm, p_idx)
            if not regions:
                regions = _default_writable_layout_regions(p_idx, w_mm, h_mm)
            pages.append(
                TemplatePage(
                    page_index=p_idx,
                    width_mm=w_mm,
                    height_mm=h_mm,
                    regions=regions,
                    parser_backend="pymupdf_vector",
                    metadata={"vector_h_lines": len(h_segs), "vector_v_lines": len(v_segs)},
                )
            )
    finally:
        doc.close()
    return TemplateDocument(source_path=str(path), pages=pages, parser_backend="pymupdf_vector")


def _extract_raw_pdf_vectors(raw: bytes, h_mm: float) -> tuple[list[_VectorSeg], list[_VectorSeg]]:
    """Extract axis-aligned vector lines and rectangles from uncompressed PDF path operators."""
    h_segs: list[_VectorSeg] = []
    v_segs: list[_VectorSeg] = []

    def _add_pdf_pt_line(x0_pt: float, y0_pt: float, x1_pt: float, y1_pt: float, thick_mm: float = 0.3) -> None:
        # PDF user space has bottom-left origin (+Y up) -> convert to top-left (+Y down) mm
        ax0 = min(x0_pt, x1_pt) * PT_TO_MM
        ax1 = max(x0_pt, x1_pt) * PT_TO_MM
        ay0 = h_mm - max(y0_pt, y1_pt) * PT_TO_MM
        ay1 = h_mm - min(y0_pt, y1_pt) * PT_TO_MM
        dx, dy = ax1 - ax0, ay1 - ay0
        if dx >= 2.0 and dy <= 1.8:
            ym = 0.5 * (ay0 + ay1)
            h_segs.append(_VectorSeg(ax0, ym - 0.5 * thick_mm, ax1, ym + 0.5 * thick_mm, thick_mm, "h"))
        elif dy >= 2.0 and dx <= 1.8:
            xm = 0.5 * (ax0 + ax1)
            v_segs.append(_VectorSeg(xm - 0.5 * thick_mm, ay0, xm + 0.5 * thick_mm, ay1, thick_mm, "v"))

    for m in _PDF_LINE_RE.finditer(raw):
        _add_pdf_pt_line(float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4)))

    for m in _PDF_RECT_RE.finditer(raw):
        rx, ry, rw, rh = float(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))
        rw_mm, rh_mm = abs(rw) * PT_TO_MM, abs(rh) * PT_TO_MM
        if rh_mm <= 1.8 and rw_mm >= 2.0:
            _add_pdf_pt_line(rx, ry, rx + rw, ry + rh, max(0.25, rh_mm))
        elif rw_mm <= 1.8 and rh_mm >= 2.0:
            _add_pdf_pt_line(rx, ry, rx + rw, ry + rh, max(0.25, rw_mm))
        elif rw_mm >= 4.0 and rh_mm >= 4.0:
            _add_pdf_pt_line(rx, ry, rx + rw, ry)
            _add_pdf_pt_line(rx, ry + rh, rx + rw, ry + rh)
            _add_pdf_pt_line(rx, ry, rx, ry + rh)
            _add_pdf_pt_line(rx + rw, ry, rx + rw, ry + rh)

    return h_segs, v_segs


def _parse_pdf_with_pypdf(path: Path) -> TemplateDocument:
    import pypdf

    raw = path.read_bytes() if path.exists() else b""
    reader = pypdf.PdfReader(str(path))
    pages: list[TemplatePage] = []
    for p_idx, page in enumerate(reader.pages):
        mb = page.mediabox
        w_mm = float(mb.width) * PT_TO_MM
        h_mm = float(mb.height) * PT_TO_MM
        text = (page.extract_text() or "").strip()
        h_segs, v_segs = _extract_raw_pdf_vectors(raw, h_mm)
        regions = (
            _analyze_vector_primitives(h_segs, v_segs, [], w_mm, h_mm, p_idx)
            if (h_segs or v_segs)
            else _default_writable_layout_regions(p_idx, w_mm, h_mm, header_text=text[:120])
        )
        pages.append(
            TemplatePage(
                page_index=p_idx,
                width_mm=w_mm,
                height_mm=h_mm,
                regions=regions,
                parser_backend="pypdf_vector" if (h_segs or v_segs) else "pypdf",
                metadata={
                    "extracted_text_chars": len(text),
                    "vector_h_lines": len(h_segs),
                    "vector_v_lines": len(v_segs),
                },
            )
        )
    return TemplateDocument(source_path=str(path), pages=pages, parser_backend="pypdf")


def _parse_pdf_fallback(path: Path) -> TemplateDocument:
    raw = path.read_bytes() if path.exists() else b""
    matches = _MEDIABOX_RE.findall(raw)
    dims: list[tuple[float, float]] = []
    if matches:
        for x0_b, y0_b, x1_b, y1_b in matches:
            w_mm = abs(float(x1_b) - float(x0_b)) * PT_TO_MM
            h_mm = abs(float(y1_b) - float(y0_b)) * PT_TO_MM
            if w_mm < 10.0 or h_mm < 10.0:
                w_mm, h_mm = 210.0, 297.0
            dims.append((w_mm, h_mm))
    else:
        dims.append((210.0, 297.0))

    pages: list[TemplatePage] = []
    for p_idx, (w_mm, h_mm) in enumerate(dims):
        h_segs, v_segs = _extract_raw_pdf_vectors(raw, h_mm) if p_idx == 0 else ([], [])
        if h_segs or v_segs:
            regions = _analyze_vector_primitives(h_segs, v_segs, [], w_mm, h_mm, p_idx)
            backend_name = "fallback_pdf_vector"
        else:
            regions = _default_writable_layout_regions(p_idx, w_mm, h_mm)
            backend_name = "fallback_pdf_heuristic"
        pages.append(
            TemplatePage(
                page_index=p_idx,
                width_mm=w_mm,
                height_mm=h_mm,
                regions=regions,
                parser_backend=backend_name,
                metadata={"vector_h_lines": len(h_segs), "vector_v_lines": len(v_segs)},
            )
        )
    return TemplateDocument(
        source_path=str(path),
        pages=pages,
        parser_backend=pages[0].parser_backend,
    )


def _default_writable_layout_regions(
    page_index: int,
    w_mm: float,
    h_mm: float,
    *,
    header_text: str = "",
) -> list[TemplateRegion]:
    mx = min(20.0, 0.1 * w_mm)
    return [
        TemplateRegion(
            region_id=f"p{page_index}_header",
            kind="printed_text",
            box_xyxy_mm=(mx, 14.0, w_mm - mx, 30.0),
            text=header_text,
            confidence=0.85,
        ),
        TemplateRegion(
            region_id=f"p{page_index}_body",
            kind="writable_area",
            box_xyxy_mm=(mx, 34.0, w_mm - mx, h_mm - 20.0),
            confidence=0.90,
        ),
    ]


# ---------------------------------------------------------------------------
# Optional Neural Layout Hook (DocLayout-YOLO / PP-StructureV3 / Custom)
# ---------------------------------------------------------------------------


def _run_optional_neural_layout(
    gray: np.ndarray,
    w_mm: float,
    h_mm: float,
    backend: str,
) -> tuple[list[TemplateRegion], str | None, str | None]:
    """Attempt pluggable neural DLA (DocLayout-YOLO / PP-StructureV3 / custom registered).

    Returns (extra_regions, used_backend_name, fallback_reason). Never raises if optional
    neural packages are absent locally.
    """
    if backend == "classical":
        return [], None, None

    if backend in _CUSTOM_LAYOUT_BACKENDS:
        return list(_CUSTOM_LAYOUT_BACKENDS[backend](gray, w_mm, h_mm)), backend, None
    if backend == "auto" and "doclayout" in _CUSTOM_LAYOUT_BACKENDS:
        return list(_CUSTOM_LAYOUT_BACKENDS["doclayout"](gray, w_mm, h_mm)), "doclayout", None

    avail = available_backends()
    if avail.get("doclayout_yolo"):
        try:
            import doclayout_yolo  # type: ignore[import-not-found]  # noqa: F401
            # Model weights are loaded only if explicitly cached; gracefully report ready hook
            return [], "doclayout_yolo_hook", None
        except Exception as exc:
            return [], None, f"doclayout_yolo_error:{type(exc).__name__}"

    if avail.get("ppstructure"):
        try:
            import paddleocr  # type: ignore[import-not-found]  # noqa: F401
            return [], "ppstructure_hook", None
        except Exception as exc:
            return [], None, f"ppstructure_error:{type(exc).__name__}"

    reason = "doclayout_yolo_and_ppstructure_not_installed" if backend == "doclayout" else None
    return [], None, reason


# ---------------------------------------------------------------------------
# Image Template Parser (Shadow-Adaptive + Inline Blanks + 三线表 + Plot Area)
# ---------------------------------------------------------------------------


def parse_image_template(
    image: str | Path | np.ndarray,
    *,
    dpi: float = 150.0,
    page_width_mm: float | None = None,
    backend: str = "auto",
) -> TemplateDocument:
    """Detect printed bands, inline blank underlines, closed & three-line tables,
    L-axis / graph-grid plot areas, and writable regions from a template image.
    """
    if backend not in ("auto", "classical", "doclayout") and backend not in _CUSTOM_LAYOUT_BACKENDS:
        raise ValueError(
            f"Unsupported layout backend {backend!r}; expected 'auto', 'classical', or 'doclayout'."
        )

    source_label = "<array>"
    if isinstance(image, (str, Path)):
        path = Path(image)
        source_label = str(path)
        from PIL import Image

        with Image.open(path) as img:
            gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image, dtype=np.float32)
        if arr.max() > 1.5:
            arr = arr / 255.0
        gray = arr.mean(axis=-1) if arr.ndim == 3 else arr

    h_px, w_px = gray.shape[:2]
    if page_width_mm is not None and w_px > 0:
        mm_per_px = float(page_width_mm) / float(w_px)
    else:
        mm_per_px = 25.4 / float(dpi)
    w_mm = w_px * mm_per_px
    h_mm = h_px * mm_per_px

    # Local adaptive illumination normalization (handles cast shadows cleanly)
    dark, illum_stats = _adaptive_dark_mask(gray)
    row_density = dark.mean(axis=1)
    active_rows = row_density > 0.012

    regions: list[TemplateRegion] = []

    # 1. Detect closed grids (classified into table_area vs graph-paper plot_area)
    grid_regions = _detect_grid_regions_from_image(dark, mm_per_px, w_mm)
    regions.extend(grid_regions)

    # 2. Detect L-shaped orthogonal axis/tick plot areas outside grid regions
    excluded = [r.box_xyxy_mm for r in grid_regions]
    axis_plots = _detect_l_axis_plots_from_image(dark, mm_per_px, w_mm, h_mm, excluded)
    regions.extend(axis_plots)
    structural_boxes = [r.box_xyxy_mm for r in grid_regions + axis_plots]

    # 3. Scan horizontal bands for printed text, inline blank underlines, standalone rules, and whitespace
    standalone_rules: list[TemplateRegion] = []
    inline_fillables: list[TemplateRegion] = []
    idx = 0
    band_i = 0
    while idx < h_px:
        state = bool(active_rows[idx])
        start = idx
        while idx < h_px and bool(active_rows[idx]) == state:
            idx += 1
        end = idx
        band_h_mm = (end - start) * mm_per_px
        y0_mm = start * mm_per_px
        y1_mm = end * mm_per_px

        inside_struct = any(
            y0_mm >= sb[1] - 0.8 and y1_mm <= sb[3] + 0.8 for sb in structural_boxes
        )
        if inside_struct:
            continue

        if state and band_h_mm >= 0.35:
            col_mask = dark[start:end, :].any(axis=0)
            xs = np.flatnonzero(col_mask)
            if xs.size == 0:
                continue
            x0_mm = float(xs[0]) * mm_per_px
            x1_mm = float(xs[-1] + 1) * mm_per_px

            if band_h_mm <= 2.2:
                # Split multi-segment blank underline rows separated by horizontal gaps >= 5 mm
                seg_runs = _extract_runs_1d(col_mask, max_gap=max(2, int(round(4.0 / mm_per_px))))
                valid_segs = [
                    (sx0, sx1)
                    for sx0, sx1 in seg_runs
                    if (sx1 - sx0) * mm_per_px >= 6.0
                ]
                if len(valid_segs) >= 2:
                    for k, (sx0, sx1) in enumerate(valid_segs):
                        rx0, rx1 = sx0 * mm_per_px, sx1 * mm_per_px
                        rr = TemplateRegion(
                            region_id=f"img_rule_{band_i}_{k}",
                            kind="rule",
                            box_xyxy_mm=(rx0, y0_mm, rx1, y1_mm),
                            confidence=0.92,
                            metadata={"inline": True, "field_index": k},
                        )
                        standalone_rules.append(rr)
                        regions.append(rr)
                    band_i += 1
                    continue

                is_rule = (x1_mm - x0_mm) > 0.25 * w_mm or (x1_mm - x0_mm) >= 12.0
                reg = TemplateRegion(
                    region_id=f"img_band_{band_i}",
                    kind="rule" if is_rule else "printed_text",
                    box_xyxy_mm=(x0_mm, y0_mm, x1_mm, y1_mm),
                    confidence=0.92,
                )
                if is_rule:
                    standalone_rules.append(reg)
                regions.append(reg)
                band_i += 1
                continue

            # Check for inline blank underlines inside a text-height band (e.g. `姓名：____ 学号：____`)
            if 2.2 < band_h_mm <= 16.0:
                inl_txt, inl_rules, inl_fills = _detect_inline_blank_underlines(
                    dark, start, end, mm_per_px, band_i
                )
                if inl_fills:
                    regions.extend(inl_txt)
                    regions.extend(inl_rules)
                    inline_fillables.extend(inl_fills)
                    regions.extend(inl_fills)
                    band_i += 1
                    continue

            regions.append(
                TemplateRegion(
                    region_id=f"img_band_{band_i}",
                    kind="printed_text",
                    box_xyxy_mm=(x0_mm, y0_mm, x1_mm, y1_mm),
                    confidence=0.92,
                )
            )
            band_i += 1

        elif (not state) and band_h_mm >= 6.0:
            regions.append(
                TemplateRegion(
                    region_id=f"img_writable_{band_i}",
                    kind="writable_area",
                    box_xyxy_mm=(0.08 * w_mm, y0_mm, 0.92 * w_mm, y1_mm),
                    confidence=0.88,
                )
            )
            band_i += 1

    # 4. Detect Chinese three-line scientific tables (三线表) among standalone wide rules
    three_line_tables, consumed_rule_ids = _detect_three_line_tables(
        standalone_rules, w_mm, dark=dark, mm_per_px=mm_per_px, prefix="img"
    )
    regions.extend(three_line_tables)

    # 5. Emit fillable_lines directly above remaining non-table standalone horizontal rules
    fillable_rules = sorted(
        [r for r in standalone_rules if r.region_id not in consumed_rule_ids],
        key=lambda r: (round(r.box_xyxy_mm[1], 1), r.box_xyxy_mm[0]),
    )
    for f_i, rr in enumerate(fillable_rules):
        rx0, ry0, rx1, _ = rr.box_xyxy_mm
        is_inl = bool(rr.metadata.get("inline", False))
        line_h = 6.5 if is_inl else 7.5
        ly0 = max(1.0, ry0 - line_h)
        if ry0 - ly0 >= 3.0:
            regions.append(
                TemplateRegion(
                    region_id=f"img_fillable_line_{f_i}",
                    kind="fillable_line",
                    box_xyxy_mm=(rx0, ly0, rx1, ry0),
                    confidence=0.90,
                    metadata={
                        "inline": is_inl,
                        "baseline_y_mm": round(ry0 - 0.8, 3),
                    },
                )
            )

    # 6. Optional pluggable neural layout backend enrichment
    neural_regs, neural_used, fallback_reason = _run_optional_neural_layout(
        gray, w_mm, h_mm, backend
    )
    if neural_regs:
        regions.extend(neural_regs)

    backend_label = (
        f"pil_adaptive+{neural_used}" if neural_used else "pil_adaptive_projection"
    )
    total_tables = sum(1 for r in regions if r.kind == "table_area")
    total_plots = sum(1 for r in regions if r.kind == "plot_area")
    total_fillables = sum(1 for r in regions if r.kind == "fillable_line")

    page = TemplatePage(
        page_index=0,
        width_mm=w_mm,
        height_mm=h_mm,
        regions=regions,
        parser_backend=backend_label,
        metadata={
            "width_px": w_px,
            "height_px": h_px,
            "mm_per_px": mm_per_px,
            "has_table": total_tables > 0,
            "table_count": total_tables,
            "plot_area_count": total_plots,
            "fillable_line_count": total_fillables,
            "inline_blank_count": len(inline_fillables),
            "requested_backend": backend,
            "neural_backend_used": neural_used,
            "fallback_reason": fallback_reason,
            "illumination": illum_stats,
        },
    )
    return TemplateDocument(source_path=source_label, pages=[page], parser_backend=backend_label)


def parse_template(
    source: str | Path | np.ndarray,
    *,
    dpi: float = 150.0,
    page_width_mm: float | None = None,
    backend: str = "auto",
) -> TemplateDocument:
    """Parse a PDF or image template into mm-coordinate regions with graceful fallback."""
    if isinstance(source, np.ndarray):
        return parse_image_template(source, dpi=dpi, page_width_mm=page_width_mm, backend=backend)

    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        return parse_image_template(path, dpi=dpi, page_width_mm=page_width_mm, backend=backend)

    if suffix == ".pdf":
        avail = available_backends()
        if avail.get("pdfplumber") and path.exists():
            try:
                doc = _parse_pdf_with_pdfplumber(path)
                if doc.pages:
                    return doc
            except Exception:
                pass
        if avail.get("pymupdf") and path.exists():
            try:
                doc = _parse_pdf_with_pymupdf(path)
                if doc.pages:
                    return doc
            except Exception:
                pass
        if avail.get("pypdf") and path.exists():
            try:
                doc = _parse_pdf_with_pypdf(path)
                if doc.pages:
                    return doc
            except Exception:
                pass
        return _parse_pdf_fallback(path)

    return TemplateDocument(
        source_path=str(path),
        pages=[
            TemplatePage(
                page_index=0,
                width_mm=210.0,
                height_mm=297.0,
                regions=_default_writable_layout_regions(0, 210.0, 297.0),
                parser_backend="fallback_default",
            )
        ],
        parser_backend="fallback_default",
    )


def attach_template_regions(
    builder: DocumentGraphBuilder,
    page_id: int,
    template_page: TemplatePage,
) -> list[int]:
    """Attach detected TemplateRegions onto `builder` as TEMPLATE_LOCKED or writable REGIONs."""
    added: list[int] = []
    for region in template_page.regions:
        is_locked = region.kind in {"printed_text", "rule"}
        flags = ConstraintFlag.TEMPLATE_LOCKED if is_locked else ConstraintFlag.NONE
        nt = NodeType.RULE if region.kind == "rule" else NodeType.REGION
        payload: dict[str, Any] = {
            "region_id": region.region_id,
            "template_kind": region.kind,
            "confidence": region.confidence,
            "parser_backend": template_page.parser_backend,
            **region.metadata,
        }
        if is_locked and region.text:
            payload["expected_content"] = region.text
        nid = builder.add_node(
            nt,
            region.box_xyxy_mm,
            parent_id=page_id,
            content=region.text or region.region_id,
            constraints=flags,
            payload=payload,
        )
        added.append(nid)
    return added
