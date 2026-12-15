"""Tiled full-page compositor for OpenWriting's physical rendering engine (`compositor.py`).

Renders arbitrary physical page dimensions (e.g. A4 210x297 mm at 300-600 DPI) in
bounded-memory tiles without ever allocating dense [N_samples, H_full, W_full] buffers.

Key properties:
- Tile-consistent world-space procedural textures (zero seams across tile boundaries).
- Spatial tile culling: empty tiles skip stroke rasterization completely.
- Preserves template backgrounds (clean paper, raster images, numpy/torch arrays, or PDF
  pages rasterized via PyMuPDF when available, while carrying the original PDF path forward
  for vector-preserving print PDF overlay export).
- Produces both the composited linear-RGB page and a crisp RGBA handwriting-only overlay
  suitable for transparent PDF merging.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from openwriting.renderer.camera import linear_to_srgb, srgb_to_linear
from openwriting.renderer.graphite import paper_heightmap_mm
from openwriting.renderer.ink_refiner import refine_r1_tile
from openwriting.renderer.r1_deposition import (
    PEN_PENCIL,
    R1TileOutput,
    decode_material,
    render_r1_tile,
)
from openwriting.renderer.r2_kubelka_munk import R2TileOutput, apply_r2_tile
from openwriting.renderer.sampling import (
    SampledStrokes,
    infer_page_size_mm,
    make_tile_grid_mm,
    sample_motor_ir,
)


@dataclass
class LoadedTemplate:
    """Resolved background template image + physical metadata."""

    background_linear: Tensor         # [3, H, W] linear RGB reflectance in [0, 1]
    page_size_mm: tuple[float, float] # (width_mm, height_mm)
    source_pdf_path: Path | None = None
    source_pdf_page: int = 0
    is_blank_paper: bool = False


@dataclass
class CompositedPage:
    """Output of full-page tiled compositing (before camera acquisition or PDF export)."""

    rgb_linear: Tensor                # [3, H, W] composited linear RGB reflectance
    overlay_rgba_srgb: np.ndarray     # [H, W, 4] uint8 transparent handwriting overlay
    density: Tensor                   # [H, W] total optical density D(u)
    alpha: Tensor                     # [H, W] effective ink opacity mask in [0, 1]
    page_size_mm: tuple[float, float]
    dpi: int
    source_pdf_path: Path | None
    source_pdf_page: int
    active_segments: int
    tiles_rendered: int
    tiles_skipped: int
    intermediates: dict[str, Tensor] | None = None


def _page_pixels(page_size_mm: tuple[float, float], dpi: int) -> tuple[int, int]:
    """Compute exact (H_px, W_px) for physical page dimensions at given DPI."""
    w_mm, h_mm = float(page_size_mm[0]), float(page_size_mm[1])
    w_px = max(1, int(round(w_mm * float(dpi) / 25.4)))
    h_px = max(1, int(round(h_mm * float(dpi) / 25.4)))
    return h_px, w_px


def _make_blank_paper_linear(
    H: int,
    W: int,
    *,
    base_paper_rgb: tuple[float, float, float] = (0.975, 0.970, 0.955),
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Create clean warm-white physical paper base reflectance [3, H, W] in linear RGB."""
    return (
        torch.tensor(base_paper_rgb, dtype=dtype, device=device)
        .view(3, 1, 1)
        .expand(3, H, W)
        .clone()
    )


def _pil_to_linear_tensor(
    img: Image.Image,
    target_hw: tuple[int, int],
    *,
    dtype: torch.dtype,
    device: torch.device | str | None,
) -> Tensor:
    rgb_img = img.convert("RGB")
    target_h, target_w = target_hw
    if rgb_img.size != (target_w, target_h):
        rgb_img = rgb_img.resize((target_w, target_h), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb_img, dtype=np.float32) / 255.0
    t_srgb = torch.from_numpy(arr).permute(2, 0, 1).to(device=device, dtype=dtype)
    return srgb_to_linear(t_srgb)


def _rasterize_pdf_page(
    pdf_path: Path,
    page_index: int,
    dpi: int,
) -> tuple[Image.Image | None, tuple[float, float] | None]:
    """Rasterize a PDF page and extract its exact physical mm dimensions if PyMuPDF is installed."""
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[import-not-found]
        except ImportError:
            return None, None

    doc = pymupdf.open(str(pdf_path))
    try:
        idx = max(0, min(page_index, len(doc) - 1))
        page = doc[idx]
        rect = page.rect
        w_mm = float(rect.width) * 25.4 / 72.0
        h_mm = float(rect.height) * 25.4 / 72.0
        zoom = float(dpi) / 72.0
        pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return img, (w_mm, h_mm)
    finally:
        doc.close()


def load_template(
    template: Any,
    *,
    page_size_mm: tuple[float, float],
    dpi: int,
    base_paper_rgb: tuple[float, float, float] = (0.975, 0.970, 0.955),
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> LoadedTemplate:
    """Resolve `template` (None, PDF path, image path, PIL Image, ndarray, Tensor, or dict)
    into a linear-RGB [3, H, W] background tensor and physical page size in mm.
    """
    source_pdf_path: Path | None = None
    source_pdf_page = 0

    if isinstance(template, dict):
        if "page_size_mm" in template and template["page_size_mm"] is not None:
            ps = template["page_size_mm"]
            page_size_mm = (float(ps[0]), float(ps[1]))
        if template.get("pdf_path") is not None:
            source_pdf_path = Path(template["pdf_path"])
        source_pdf_page = int(template.get("pdf_page", 0))
        inner = template.get("image", None)
        if inner is None and source_pdf_path is not None:
            inner = source_pdf_path
        template = inner

    if template is None:
        H, W = _page_pixels(page_size_mm, dpi)
        bg = _make_blank_paper_linear(H, W, base_paper_rgb=base_paper_rgb, dtype=dtype, device=device)
        return LoadedTemplate(
            background_linear=bg,
            page_size_mm=page_size_mm,
            source_pdf_path=source_pdf_path,
            source_pdf_page=source_pdf_page,
            is_blank_paper=True,
        )

    if isinstance(template, (str, Path)):
        path = Path(template)
        if path.suffix.lower() == ".pdf":
            source_pdf_path = path
            pil_img, pdf_mm = _rasterize_pdf_page(path, source_pdf_page, dpi)
            if pdf_mm is not None:
                page_size_mm = pdf_mm
            H, W = _page_pixels(page_size_mm, dpi)
            if pil_img is not None:
                bg = _pil_to_linear_tensor(pil_img, (H, W), dtype=dtype, device=device)
                return LoadedTemplate(
                    background_linear=bg,
                    page_size_mm=page_size_mm,
                    source_pdf_path=source_pdf_path,
                    source_pdf_page=source_pdf_page,
                    is_blank_paper=False,
                )
            # Fallback if PDF rasterizer is unavailable: preserve source_pdf_path for vector overlay
            bg = _make_blank_paper_linear(H, W, base_paper_rgb=base_paper_rgb, dtype=dtype, device=device)
            return LoadedTemplate(
                background_linear=bg,
                page_size_mm=page_size_mm,
                source_pdf_path=source_pdf_path,
                source_pdf_page=source_pdf_page,
                is_blank_paper=True,
            )
        with Image.open(path) as img:
            H, W = _page_pixels(page_size_mm, dpi)
            bg = _pil_to_linear_tensor(img, (H, W), dtype=dtype, device=device)
            return LoadedTemplate(
                background_linear=bg,
                page_size_mm=page_size_mm,
                source_pdf_path=source_pdf_path,
                source_pdf_page=source_pdf_page,
                is_blank_paper=False,
            )

    if isinstance(template, Image.Image):
        H, W = _page_pixels(page_size_mm, dpi)
        bg = _pil_to_linear_tensor(template, (H, W), dtype=dtype, device=device)
        return LoadedTemplate(
            background_linear=bg,
            page_size_mm=page_size_mm,
            source_pdf_path=source_pdf_path,
            source_pdf_page=source_pdf_page,
            is_blank_paper=False,
        )

    # numpy array or torch Tensor
    H, W = _page_pixels(page_size_mm, dpi)
    if isinstance(template, Tensor):
        t = template.to(device=device if device is not None else template.device, dtype=dtype)
        if t.ndim == 3 and t.shape[2] == 3 and t.shape[0] != 3:
            t = t.permute(2, 0, 1)
        if t.max().item() > 1.5:
            t = srgb_to_linear(t / 255.0)
        if t.shape[1] != H or t.shape[2] != W:
            t = torch.nn.functional.interpolate(
                t.unsqueeze(0), size=(H, W), mode="bilinear", align_corners=False
            ).squeeze(0)
        return LoadedTemplate(
            background_linear=torch.clamp(t, 0.0, 1.0),
            page_size_mm=page_size_mm,
            source_pdf_path=source_pdf_path,
            source_pdf_page=source_pdf_page,
            is_blank_paper=False,
        )

    arr = np.asarray(template)
    if arr.ndim == 3 and arr.shape[2] == 3:
        if arr.dtype == np.uint8:
            pil = Image.fromarray(arr, mode="RGB")
        else:
            arr_u8 = np.clip(arr * (255.0 if arr.max() <= 1.5 else 1.0), 0, 255).astype(np.uint8)
            pil = Image.fromarray(arr_u8, mode="RGB")
        bg = _pil_to_linear_tensor(pil, (H, W), dtype=dtype, device=device)
        return LoadedTemplate(
            background_linear=bg,
            page_size_mm=page_size_mm,
            source_pdf_path=source_pdf_path,
            source_pdf_page=source_pdf_page,
            is_blank_paper=False,
        )

    raise TypeError(f"Unsupported template type: {type(template)!r}")


def composite_page_tiled(
    motor_ir: Any,
    material: Any,
    *,
    template: Any = None,
    page_size_mm: tuple[float, float] | None = None,
    dpi: int = 300,
    seed: int = 42,
    tier: str = "r2",
    tile_size_px: int = 128,
    samples_per_mm: float = 8.0,
    samples_per_segment: int | None = None,
    use_kubelka_munk: bool = True,
    enable_specular: bool = True,
    enable_relief: bool = True,
    relief_strength: float = 1.0,
    specular_strength: float = 1.0,
    light_dir: tuple[float, float, float] = (-0.42, -0.35, 0.84),
    view_dir: tuple[float, float, float] = (0.05, 0.14, 0.99),
    refiner: Any = None,
    return_intermediates: bool = False,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> CompositedPage:
    """Composite a full physical page in bounded-memory tiles using R1 or R2 physics."""
    resolved_mm = page_size_mm if page_size_mm is not None else infer_page_size_mm(motor_ir)
    loaded = load_template(
        template,
        page_size_mm=resolved_mm,
        dpi=dpi,
        dtype=dtype,
        device=device,
    )
    bg_linear = loaded.background_linear
    page_mm = loaded.page_size_mm
    _, H, W = bg_linear.shape
    pixel_size_mm = 25.4 / float(dpi)

    # Pre-sample all ink-depositing segments once
    sampled: SampledStrokes = sample_motor_ir(
        motor_ir,
        samples_per_segment=samples_per_segment,
        samples_per_mm=samples_per_mm,
        dtype=dtype,
        device=bg_linear.device,
    )

    out_rgb = bg_linear.clone()
    out_density = torch.zeros((H, W), dtype=dtype, device=bg_linear.device)
    out_alpha = torch.zeros((H, W), dtype=dtype, device=bg_linear.device)
    overlay_rgb_linear = torch.ones((3, H, W), dtype=dtype, device=bg_linear.device)

    mat = decode_material(material, dtype=dtype, device=bg_linear.device)

    inter_normals = torch.zeros((3, H, W), dtype=dtype, device=bg_linear.device) if return_intermediates else None
    inter_spec = torch.zeros((3, H, W), dtype=dtype, device=bg_linear.device) if return_intermediates else None
    inter_height = torch.zeros((H, W), dtype=dtype, device=bg_linear.device) if return_intermediates else None

    if inter_normals is not None:
        inter_normals[2] = 1.0

    # Pre-fetch sample coordinates on CPU for fast tile culling
    if sampled.pos_mm.shape[0] > 0:
        pts_np = sampled.pos_mm.detach().cpu().numpy()
        pts_x_np = pts_np[:, 0]
        pts_y_np = pts_np[:, 1]
    else:
        pts_x_np = np.zeros((0,), dtype=np.float32)
        pts_y_np = np.zeros((0,), dtype=np.float32)

    cull_margin_mm = 3.5
    tiles_rendered = 0
    tiles_skipped = 0

    for y0_px in range(0, H, tile_size_px):
        y1_px = min(y0_px + tile_size_px, H)
        th = y1_px - y0_px
        y0_mm = y0_px * pixel_size_mm
        y1_mm = y1_px * pixel_size_mm

        for x0_px in range(0, W, tile_size_px):
            x1_px = min(x0_px + tile_size_px, W)
            tw = x1_px - x0_px
            x0_mm = x0_px * pixel_size_mm
            x1_mm = x1_px * pixel_size_mm

            # Fast tile-level skip when zero quadrature points fall near this tile
            has_stroke = False
            if pts_x_np.size > 0:
                mask = (
                    (pts_x_np >= x0_mm - cull_margin_mm)
                    & (pts_x_np <= x1_mm + cull_margin_mm)
                    & (pts_y_np >= y0_mm - cull_margin_mm)
                    & (pts_y_np <= y1_mm + cull_margin_mm)
                )
                has_stroke = bool(mask.any())

            if not has_stroke:
                tiles_skipped += 1
                # In R2 photo mode with relief enabled, apply subtle paper micro-relief to blank tiles too
                if tier == "r2" and enable_relief and relief_strength > 0.0:
                    xx, yy, px_mm = make_tile_grid_mm(
                        (x0_mm, y0_mm), (th, tw), dpi, dtype=dtype, device=bg_linear.device
                    )
                    ph = paper_heightmap_mm(xx, yy, seed=seed)
                    zero_t = torch.zeros((th, tw), dtype=dtype, device=bg_linear.device)
                    empty_r1 = R1TileOutput(
                        density=zero_t,
                        rgb_linear=bg_linear[:, y0_px:y1_px, x0_px:x1_px],
                        alpha=zero_t,
                        indentation=zero_t,
                        paper_height=ph,
                        pen_weights=mat.pen_weights,
                        per_pen_density={},
                    )
                    r2_tile = apply_r2_tile(
                        empty_r1,
                        bg_linear[:, y0_px:y1_px, x0_px:x1_px],
                        material,
                        pixel_size_mm=px_mm,
                        use_kubelka_munk=False,
                        light_dir=light_dir,
                        view_dir=view_dir,
                        enable_specular=False,
                        enable_relief=True,
                        relief_strength=relief_strength,
                        specular_strength=0.0,
                    )
                    out_rgb[:, y0_px:y1_px, x0_px:x1_px] = r2_tile.rgb_linear
                    if inter_normals is not None:
                        inter_normals[:, y0_px:y1_px, x0_px:x1_px] = r2_tile.normal_map
                    if inter_height is not None:
                        inter_height[y0_px:y1_px, x0_px:x1_px] = r2_tile.surface_height_mm
                continue

            tiles_rendered += 1
            xx, yy, px_mm = make_tile_grid_mm(
                (x0_mm, y0_mm), (th, tw), dpi, dtype=dtype, device=bg_linear.device
            )
            bg_tile = bg_linear[:, y0_px:y1_px, x0_px:x1_px]

            r1_tile = render_r1_tile(
                sampled=sampled,
                material=material,
                x_mm=xx,
                y_mm=yy,
                pixel_size_mm=px_mm,
                paper_rgb_linear=bg_tile,
                seed=seed,
                cull_margin_mm=cull_margin_mm,
                return_kinematic_maps=(refiner is not None),
            )
            if refiner is not None:
                r1_tile = refine_r1_tile(refiner, r1_tile, material, bg_tile)

            if tier == "r2":
                r2_tile: R2TileOutput = apply_r2_tile(
                    r1_tile,
                    bg_tile,
                    material,
                    pixel_size_mm=px_mm,
                    use_kubelka_munk=use_kubelka_munk,
                    light_dir=light_dir,
                    view_dir=view_dir,
                    enable_specular=enable_specular,
                    enable_relief=enable_relief,
                    relief_strength=relief_strength,
                    specular_strength=specular_strength,
                )
                tile_rgb = r2_tile.rgb_linear
                if inter_normals is not None:
                    inter_normals[:, y0_px:y1_px, x0_px:x1_px] = r2_tile.normal_map
                if inter_spec is not None:
                    inter_spec[:, y0_px:y1_px, x0_px:x1_px] = r2_tile.specular_map
                if inter_height is not None:
                    inter_height[y0_px:y1_px, x0_px:x1_px] = r2_tile.surface_height_mm
            else:
                tile_rgb = r1_tile.rgb_linear

            out_rgb[:, y0_px:y1_px, x0_px:x1_px] = tile_rgb
            out_density[y0_px:y1_px, x0_px:x1_px] = r1_tile.density
            out_alpha[y0_px:y1_px, x0_px:x1_px] = r1_tile.alpha

            # Build handwriting-only color over pure white for transparent PDF overlay merging
            white_tile = torch.ones_like(bg_tile)
            trans_tile = torch.exp(-r1_tile.density.unsqueeze(0) * mat.k_beer_lambert.view(3, 1, 1))
            pw = mat.pen_weights[PEN_PENCIL]
            eff_trans = (0.11 * pw) + (1.0 - 0.11 * pw) * trans_tile
            overlay_rgb_linear[:, y0_px:y1_px, x0_px:x1_px] = white_tile * eff_trans

    # Convert overlay to straight-alpha RGBA uint8 for vector-preserving PDF overlay export
    # Using perceptual opacity a = 1 - min(R_over_white, G, B) -> exact multiply feel on white!
    ov_srgb = linear_to_srgb(torch.clamp(overlay_rgb_linear, 0.0, 1.0))
    ov_alpha = torch.clamp(1.0 - torch.amin(ov_srgb, dim=0), 0.0, 1.0)
    # Straight RGB color recovered from premultiplied white composite: C = (S - (1 - a)) / a
    safe_a = torch.clamp(ov_alpha, min=1e-4).unsqueeze(0)
    straight_rgb = torch.where(
        ov_alpha.unsqueeze(0) > 1e-3,
        torch.clamp((ov_srgb - (1.0 - ov_alpha.unsqueeze(0))) / safe_a, 0.0, 1.0),
        torch.zeros_like(ov_srgb),
    )
    rgba = torch.cat((straight_rgb, ov_alpha.unsqueeze(0)), dim=0)  # [4, H, W]
    overlay_rgba_u8 = (
        rgba.detach().permute(1, 2, 0).mul(255.0).round().to(torch.uint8).cpu().numpy()
    )

    intermediates = None
    if return_intermediates:
        intermediates = {
            "density": out_density,
            "alpha": out_alpha,
            "normal_map": inter_normals if inter_normals is not None else torch.zeros((3, H, W), dtype=dtype),
            "specular_map": inter_spec if inter_spec is not None else torch.zeros((3, H, W), dtype=dtype),
            "surface_height_mm": inter_height if inter_height is not None else torch.zeros((H, W), dtype=dtype),
        }

    return CompositedPage(
        rgb_linear=out_rgb,
        overlay_rgba_srgb=overlay_rgba_u8,
        density=out_density,
        alpha=out_alpha,
        page_size_mm=page_mm,
        dpi=dpi,
        source_pdf_path=loaded.source_pdf_path,
        source_pdf_page=loaded.source_pdf_page,
        active_segments=sampled.num_active_segments,
        tiles_rendered=tiles_rendered,
        tiles_skipped=tiles_skipped,
        intermediates=intermediates,
    )
