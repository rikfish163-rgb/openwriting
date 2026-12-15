"""High-level public rendering pipeline (`pipeline.py`).

Exposes OpenWriting's Frozen Contract v1.0 renderer API:
  - `render(motor_ir, material, template=None, mode="print"|"photo", dpi=300, seed=42)`
  - `render_counterfactual(motor_ir, materials, backgrounds=None, seeds=None, ...)`
  - `render_counterfactual_tiles(motor_ir, materials, ...)` (differentiable E05 helper)
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor

from openwriting.renderer.camera import CameraConfig, apply_camera_pipeline, linear_to_srgb
from openwriting.renderer.compositor import CompositedPage, composite_page_tiled
from openwriting.renderer.ink_refiner import refine_r1_tile
from openwriting.renderer.pdf_export import export_print_pdf
from openwriting.renderer.r1_deposition import render_r1_tile
from openwriting.renderer.r2_kubelka_munk import apply_r2_tile
from openwriting.renderer.sampling import make_tile_grid_mm, sample_motor_ir


@dataclass
class RenderResult:
    """Structured output returned by `openwriting.renderer.render(...)`."""

    mode: str                                  # "print" or "photo"
    image: Image.Image                         # RGB uint8 PIL Image
    image_uint8: np.ndarray                    # [H, W, 3] uint8 sRGB numpy array
    rgb_linear: Tensor                         # [3, H, W] linear-RGB tensor
    png_bytes: bytes                           # PNG-encoded bytes
    pdf_bytes: bytes | None                    # Populated in "print" mode (real exact-mm PDF)
    page_size_mm: tuple[float, float]          # Exact physical page size (width_mm, height_mm)
    dpi: int
    seed: int
    overlay_rgba_srgb: np.ndarray | None = None  # [H, W, 4] transparent handwriting layer for multi-page PDF overlay
    metadata: dict[str, Any] = field(default_factory=dict)
    intermediates: dict[str, Tensor] | None = None

    def save_png(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.png_bytes)
        return target

    def save_pdf(self, path: str | Path) -> Path:
        if self.pdf_bytes is None:
            raise ValueError("pdf_bytes is only generated in mode='print'.")
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.pdf_bytes)
        return target

    def save(self, path: str | Path) -> Path:
        """Save PDF if path ends in .pdf (in print mode), else save image (PNG/JPG)."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".pdf":
            if self.pdf_bytes is not None:
                target.write_bytes(self.pdf_bytes)
            else:
                pdf_b = export_print_pdf(self.image, self.page_size_mm)
                target.write_bytes(pdf_b)
            return target
        self.image.save(target)
        return target


def _srgb_tensor_to_pil_and_png(rgb_srgb: Tensor) -> tuple[Image.Image, np.ndarray, bytes]:
    arr = (
        torch.clamp(rgb_srgb, 0.0, 1.0)
        .detach()
        .permute(1, 2, 0)
        .mul(255.0)
        .round()
        .to(torch.uint8)
        .cpu()
        .numpy()
    )
    pil = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return pil, arr, buf.getvalue()


def render(
    motor_ir: Any,
    material: Any,
    template: Any = None,
    mode: str = "print",
    dpi: int = 300,
    seed: int = 42,
    *,
    tier: str | None = None,
    page_size_mm: tuple[float, float] | None = None,
    output_path: str | Path | None = None,
    tile_size_px: int = 128,
    samples_per_mm: float = 8.0,
    samples_per_segment: int | None = None,
    use_kubelka_munk: bool | None = None,
    camera_config: CameraConfig | None = None,
    refiner: Any = None,
    return_intermediates: bool = False,
    pdf_compression: str = "flate",
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> RenderResult:
    """Render MotorIR + MaterialPosterior + optional template into print PDF or photo PNG.

    Args:
        motor_ir: Contract v1.0 MotorIR (or compatible dict).
        material: Contract v1.0 MaterialPosterior (or compatible dict).
        template: Optional background template (None, PDF path, PNG/JPG path, PIL Image,
                  numpy array, torch Tensor, or dict with image/pdf_path/page_size_mm).
        mode: "print" (clean high-res physical PDF + PNG) or "photo" (unified photographed
              smartphone acquisition with page curl, perspective, lighting, lens PSF, noise, JPEG).
        dpi: Physical output resolution (typically 300-600 for print, 150-300 for photo).
        seed: Deterministic random seed governing procedural paper grain & camera parameters.
        tier: Optional override ("r1" or "r2"); defaults to "r2" for both print (subtle KM
              optics without angled-lamp specular/curl) and photo (full relief + specular + camera).
        page_size_mm: Optional explicit (width_mm, height_mm) overriding MotorIR metadata / A4.
        output_path: Optional file path to immediately write (.pdf or .png).

    Returns:
        RenderResult containing PIL image, uint8 array, linear tensor, PNG bytes, and PDF bytes.
    """
    mode_norm = str(mode).lower().strip()
    if mode_norm not in ("print", "photo"):
        raise ValueError(f"mode must be 'print' or 'photo', got {mode!r}")

    resolved_tier = tier if tier is not None else "r2"
    resolved_km = True if use_kubelka_munk is None else bool(use_kubelka_munk)

    if mode_norm == "print":
        # Print mode: flat uncurled page, exact physical mm dimensions, clean KM/Beer-Lambert
        # ink absorption with no angled desk specular glare or camera distortion.
        comp: CompositedPage = composite_page_tiled(
            motor_ir=motor_ir,
            material=material,
            template=template,
            page_size_mm=page_size_mm,
            dpi=dpi,
            seed=seed,
            tier=resolved_tier,
            tile_size_px=tile_size_px,
            samples_per_mm=samples_per_mm,
            samples_per_segment=samples_per_segment,
            use_kubelka_munk=resolved_km,
            enable_specular=False,
            enable_relief=False,
            relief_strength=0.0,
            specular_strength=0.0,
            refiner=refiner,
            return_intermediates=return_intermediates,
            dtype=dtype,
            device=device,
        )
        rgb_srgb = linear_to_srgb(comp.rgb_linear)
        pil_img, arr_u8, png_bytes = _srgb_tensor_to_pil_and_png(rgb_srgb)
        pdf_bytes = export_print_pdf(
            pil_img,
            page_size_mm=comp.page_size_mm,
            overlay_rgba_srgb=comp.overlay_rgba_srgb,
            template_pdf_path=comp.source_pdf_path,
            template_pdf_page=comp.source_pdf_page,
            compression=pdf_compression,
        )
        final_linear = comp.rgb_linear
    else:
        # Photo mode: full R2 micro-relief + indentation normals + angled specular sheen
        # followed by unified camera acquisition over BOTH template and handwriting together!
        cfg = camera_config if camera_config is not None else CameraConfig.from_seed(seed)
        # Angled side-desk lamp (~40-50 deg off vertical) so specular highlights accentuate
        # stroke meniscus ridges & grooves without washing out flat ink cores
        lx = (cfg.light_center_xy[0] - 0.5) * 2.0
        ly = (cfg.light_center_xy[1] - 0.5) * 2.0
        if abs(lx) + abs(ly) < 0.35:
            lx, ly = -0.55, -0.45
        comp = composite_page_tiled(
            motor_ir=motor_ir,
            material=material,
            template=template,
            page_size_mm=page_size_mm,
            dpi=dpi,
            seed=seed,
            tier=resolved_tier,
            tile_size_px=tile_size_px,
            samples_per_mm=samples_per_mm,
            samples_per_segment=samples_per_segment,
            use_kubelka_munk=resolved_km,
            enable_specular=True,
            enable_relief=True,
            relief_strength=1.0,
            specular_strength=1.0,
            light_dir=(lx, ly, 0.72),
            view_dir=(0.04, 0.10, 0.99),
            refiner=refiner,
            return_intermediates=return_intermediates,
            dtype=dtype,
            device=device,
        )
        photo_srgb, photo_linear = apply_camera_pipeline(comp.rgb_linear, config=cfg, seed=seed)
        pil_img, arr_u8, png_bytes = _srgb_tensor_to_pil_and_png(photo_srgb)
        pdf_bytes = None
        final_linear = photo_linear

    total_od = float(comp.density.sum().item())
    ink_cov_ratio = float((comp.density > 0.05).float().mean().item())
    metadata: dict[str, Any] = {
        "mode": mode_norm,
        "tier": resolved_tier,
        "use_kubelka_munk": resolved_km,
        "dpi": int(dpi),
        "seed": int(seed),
        "page_size_mm": comp.page_size_mm,
        "active_segments": comp.active_segments,
        "tiles_rendered": comp.tiles_rendered,
        "tiles_skipped": comp.tiles_skipped,
        "total_optical_density": total_od,
        "ink_coverage_ratio": ink_cov_ratio,
        "used_refiner": refiner is not None,
    }

    result = RenderResult(
        mode=mode_norm,
        image=pil_img,
        image_uint8=arr_u8,
        rgb_linear=final_linear,
        png_bytes=png_bytes,
        pdf_bytes=pdf_bytes,
        page_size_mm=comp.page_size_mm,
        dpi=int(dpi),
        seed=int(seed),
        overlay_rgba_srgb=comp.overlay_rgba_srgb,
        metadata=metadata,
        intermediates=comp.intermediates,
    )

    if output_path is not None:
        result.save(output_path)

    return result


def render_counterfactual(
    motor_ir: Any,
    materials: Sequence[Any],
    backgrounds: Sequence[Any] | None = None,
    seeds: Sequence[int] | None = None,
    *,
    mode: str = "photo",
    dpi: int = 150,
    page_size_mm: tuple[float, float] | None = None,
    tile_size_px: int = 128,
    use_kubelka_munk: bool = True,
    refiner: Any = None,
    return_intermediates: bool = False,
) -> list[RenderResult]:
    """Counterfactual re-rendering helper for E05 writer/material disentanglement.

    Re-renders the EXACT same MotorIR geometry across paired/broadcast lists of
    (material, background template, camera/paper seed) so downstream enrollment models
    can train and evaluate invariance (`L_inv`) and material swap (`L_swap`) losses.
    """
    n_mat = len(materials)
    if n_mat == 0:
        return []

    if backgrounds is None:
        bg_list: list[Any] = [None] * n_mat
    elif len(backgrounds) == 1 and n_mat > 1:
        bg_list = [backgrounds[0]] * n_mat
    elif len(backgrounds) == n_mat:
        bg_list = list(backgrounds)
    else:
        raise ValueError(
            f"backgrounds length ({len(backgrounds)}) must be 1 or match materials ({n_mat})"
        )

    if seeds is None:
        seed_list = [42 + i for i in range(n_mat)]
    elif len(seeds) == 1 and n_mat > 1:
        seed_list = [int(seeds[0])] * n_mat
    elif len(seeds) == n_mat:
        seed_list = [int(s) for s in seeds]
    else:
        raise ValueError(f"seeds length ({len(seeds)}) must be 1 or match materials ({n_mat})")

    results: list[RenderResult] = []
    for mat, bg, sd in zip(materials, bg_list, seed_list):
        results.append(
            render(
                motor_ir=motor_ir,
                material=mat,
                template=bg,
                mode=mode,
                dpi=dpi,
                seed=sd,
                page_size_mm=page_size_mm,
                tile_size_px=tile_size_px,
                use_kubelka_munk=use_kubelka_munk,
                refiner=refiner,
                return_intermediates=return_intermediates,
            )
        )
    return results


def render_counterfactual_tiles(
    motor_ir: Any,
    materials: Sequence[Any],
    *,
    backgrounds: Sequence[Tensor | tuple[float, float, float]] | None = None,
    seeds: Sequence[int] | None = None,
    tile_origin_mm: tuple[float, float] = (0.0, 0.0),
    tile_size_px: tuple[int, int] = (96, 96),
    dpi: float = 150.0,
    use_r2: bool = True,
    apply_camera: bool = True,
    apply_jpeg: bool = False,
    refiner: Any = None,
    samples_per_segment: int | None = 20,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> Tensor:
    """Differentiable local-tile counterfactual re-rendering for E05 training batches.

    Returns stacked sRGB tensors [K, 3, H, W] preserving PyTorch autograd gradients through
    `materials` (pen_logits, ink_rgb_linear, params) and optional camera shading.
    """
    n_mat = len(materials)
    if n_mat == 0:
        H, W = int(tile_size_px[0]), int(tile_size_px[1])
        return torch.zeros((0, 3, H, W), dtype=dtype, device=device)

    bg_list: list[Any]
    if backgrounds is None:
        bg_list = [(0.97, 0.965, 0.945)] * n_mat
    elif len(backgrounds) == 1:
        bg_list = [backgrounds[0]] * n_mat
    else:
        bg_list = list(backgrounds)

    seed_list = [42 + i for i in range(n_mat)] if seeds is None else [int(s) for s in seeds]

    sampled = sample_motor_ir(
        motor_ir,
        samples_per_segment=samples_per_segment,
        dtype=dtype,
        device=device,
    )
    x_mm, y_mm, px_mm = make_tile_grid_mm(
        tile_origin_mm, tile_size_px, dpi, dtype=dtype, device=sampled.pos_mm.device
    )

    tiles: list[Tensor] = []
    for mat, bg, sd in zip(materials, bg_list, seed_list):
        if isinstance(bg, Tensor):
            bg_t = bg.to(dtype=dtype, device=x_mm.device)
            if bg_t.ndim == 1:
                bg_t = bg_t.view(3, 1, 1).expand(3, x_mm.shape[0], x_mm.shape[1])
        else:
            bg_t = torch.tensor(bg, dtype=dtype, device=x_mm.device).view(3, 1, 1).expand(
                3, x_mm.shape[0], x_mm.shape[1]
            )

        r1 = render_r1_tile(
            sampled=sampled,
            material=mat,
            x_mm=x_mm,
            y_mm=y_mm,
            pixel_size_mm=px_mm,
            paper_rgb_linear=bg_t,
            seed=sd,
            return_kinematic_maps=(refiner is not None),
        )
        if refiner is not None:
            r1 = refine_r1_tile(refiner, r1, mat, bg_t)
        if use_r2:
            r2 = apply_r2_tile(
                r1,
                bg_t,
                mat,
                pixel_size_mm=px_mm,
                use_kubelka_munk=True,
                enable_specular=True,
                enable_relief=True,
            )
            tile_lin = r2.rgb_linear
        else:
            tile_lin = r1.rgb_linear

        if apply_camera:
            cfg = CameraConfig.from_seed(sd)
            cfg.apply_jpeg = apply_jpeg
            tile_srgb, _ = apply_camera_pipeline(tile_lin, config=cfg, seed=sd)
        else:
            tile_srgb = linear_to_srgb(tile_lin)
        tiles.append(tile_srgb)

    return torch.stack(tiles, dim=0)
