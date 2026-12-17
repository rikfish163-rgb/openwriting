"""Physical print-mode PDF exporter with exact millimeter dimensions (`pdf_export.py`).

Supports three clean backends in priority order:
1. Vector-preserving PDF overlay via PyMuPDF (`pymupdf` / `fitz`) when an original
   PDF template is supplied (keeps all original vector text/lines/tables crisp and
   composites the high-DPI transparent RGBA handwriting layer on top).
2. Vector-preserving PDF overlay via `pypdf` + `reportlab` when installed.
3. Built-in, zero-dependency, standards-compliant PDF 1.4 writer embedding lossless
   FlateDecode (or JPEG DCTDecode) RGB imagery at EXACT physical mm dimensions:
       MediaBox = [0, 0, width_mm * 72 / 25.4, height_mm * 72 / 25.4]
   Works identically across every Python environment (with or without reportlab/pypdf).
"""

from __future__ import annotations

import io
import re
import zlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

MM_PER_INCH = 25.4
PT_PER_INCH = 72.0
PT_PER_MM = PT_PER_INCH / MM_PER_INCH
MM_PER_PT = MM_PER_INCH / PT_PER_INCH


def mm_to_pt(mm: float) -> float:
    return float(mm) * PT_PER_MM


def pt_to_mm(pt: float) -> float:
    return float(pt) * MM_PER_PT


def _encode_pdf_image_stream(
    rgb_image: Image.Image | np.ndarray,
    *,
    compression: str = "flate",
    jpeg_quality: int = 94,
) -> tuple[int, int, bytes, str]:
    if isinstance(rgb_image, np.ndarray):
        pil = Image.fromarray(np.asarray(rgb_image, dtype=np.uint8), mode="RGB")
    else:
        pil = rgb_image.convert("RGB")
    img_w, img_h = pil.size
    if compression == "jpeg":
        img_buf = io.BytesIO()
        pil.save(img_buf, format="JPEG", quality=int(jpeg_quality), subsampling=0)
        return img_w, img_h, img_buf.getvalue(), "/DCTDecode"
    if compression == "flate":
        raw_rgb = pil.tobytes("raw", "RGB")
        return img_w, img_h, zlib.compress(raw_rgb, level=6), "/FlateDecode"
    raise ValueError(f"Unsupported PDF image compression: {compression!r}")


def write_multipage_exact_mm_pdf(
    pages: Sequence[tuple[Image.Image | np.ndarray, tuple[float, float]]],
    *,
    compression: str = "flate",
    jpeg_quality: int = 94,
    title: str = "OpenWriting Physical Render",
) -> bytes:
    """Write a standards-compliant multi-page PDF 1.4 with exact physical mm MediaBox per page."""
    if not pages:
        raise ValueError("pages must contain at least one page.")

    safe_title = title.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    # Object layout:
    # 1: Catalog, 2: Pages, 3..3+3N-1: (Page_i, Image_i, Content_i), last: Info
    page_obj_nums: list[int] = []
    page_objects: list[bytes] = []
    next_obj = 3

    for rgb_image, page_size_mm in pages:
        img_w, img_h, img_stream, filter_name = _encode_pdf_image_stream(
            rgb_image, compression=compression, jpeg_quality=jpeg_quality
        )
        w_pt = mm_to_pt(page_size_mm[0])
        h_pt = mm_to_pt(page_size_mm[1])
        content_str = f"q\n{w_pt:.6f} 0 0 {h_pt:.6f} 0 0 cm\n/Im0 Do\nQ\n".encode("ascii")

        page_id = next_obj
        img_id = next_obj + 1
        cnt_id = next_obj + 2
        next_obj += 3
        page_obj_nums.append(page_id)

        page_objects.append(
            (
                f"<< /Type /Page /Parent 2 0 R "
                f"/MediaBox [0 0 {w_pt:.6f} {h_pt:.6f}] "
                f"/Resources << /XObject << /Im0 {img_id} 0 R >> >> "
                f"/Contents {cnt_id} 0 R >>"
            ).encode("ascii")
        )
        page_objects.append(
            (
                f"<< /Type /XObject /Subtype /Image "
                f"/Width {img_w} /Height {img_h} "
                f"/ColorSpace /DeviceRGB /BitsPerComponent 8 "
                f"/Filter {filter_name} /Length {len(img_stream)} >>\n"
                f"stream\n"
            ).encode("ascii")
            + img_stream
            + b"\nendstream"
        )
        page_objects.append(
            f"<< /Length {len(content_str)} >>\nstream\n".encode("ascii")
            + content_str
            + b"endstream"
        )

    info_id = next_obj
    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_nums)
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_nums)} >>".encode("ascii"),
        *page_objects,
        f"<< /Title ({safe_title}) /Creator (OpenWriting Renderer v1.0) >>".encode("latin-1", errors="replace"),
    ]

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{obj_num} 0 obj\n".encode("ascii"))
        out.write(body)
        out.write(b"\nendobj\n")

    xref_offset = out.tell()
    num_objs = len(objects) + 1
    out.write(f"xref\n0 {num_objs}\n".encode("ascii"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode("ascii"))

    out.write(
        (
            f"trailer\n<< /Size {num_objs} /Root 1 0 R /Info {info_id} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return out.getvalue()


def write_exact_mm_pdf(
    rgb_image: Image.Image | np.ndarray,
    page_size_mm: tuple[float, float],
    *,
    compression: str = "flate",
    jpeg_quality: int = 94,
    title: str = "OpenWriting Physical Render",
) -> bytes:
    """Write a standards-compliant single-page PDF 1.4 with exact physical mm MediaBox."""
    return write_multipage_exact_mm_pdf(
        [(rgb_image, page_size_mm)],
        compression=compression,
        jpeg_quality=jpeg_quality,
        title=title,
    )


def _overlay_pdf_pymupdf(
    template_pdf_path: Path,
    overlay_rgba_srgb: np.ndarray,
    page_index: int = 0,
) -> bytes | None:
    """Overlay transparent handwriting RGBA layer onto original vector PDF via PyMuPDF."""
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[import-not-found]
        except ImportError:
            return None

    png_buf = io.BytesIO()
    Image.fromarray(overlay_rgba_srgb, mode="RGBA").save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    doc = pymupdf.open(str(template_pdf_path))
    try:
        idx = max(0, min(page_index, len(doc) - 1))
        page = doc[idx]
        page.insert_image(page.rect, stream=png_bytes, overlay=True)
        return doc.tobytes(deflate=True)
    finally:
        doc.close()


def _overlay_pdf_pypdf_reportlab(
    template_pdf_path: Path,
    overlay_rgba_srgb: np.ndarray,
    page_index: int = 0,
) -> bytes | None:
    """Overlay transparent handwriting RGBA layer onto original vector PDF via pypdf + reportlab."""
    try:
        from pypdf import PdfReader, PdfWriter  # type: ignore[import-not-found]
        from reportlab.lib.utils import ImageReader  # type: ignore[import-not-found]
        from reportlab.pdfgen import canvas  # type: ignore[import-not-found]
    except ImportError:
        return None

    reader = PdfReader(str(template_pdf_path))
    idx = max(0, min(page_index, len(reader.pages) - 1))
    base_page = reader.pages[idx]
    w_pt = float(base_page.mediabox.width)
    h_pt = float(base_page.mediabox.height)

    png_buf = io.BytesIO()
    Image.fromarray(overlay_rgba_srgb, mode="RGBA").save(png_buf, format="PNG")
    png_buf.seek(0)

    ov_buf = io.BytesIO()
    c = canvas.Canvas(ov_buf, pagesize=(w_pt, h_pt))
    c.drawImage(ImageReader(png_buf), 0, 0, width=w_pt, height=h_pt, mask="auto")
    c.save()
    ov_buf.seek(0)

    ov_reader = PdfReader(ov_buf)
    base_page.merge_page(ov_reader.pages[0])

    writer = PdfWriter()
    for p in reader.pages:
        writer.add_page(p)
    out_buf = io.BytesIO()
    writer.write(out_buf)
    return out_buf.getvalue()


def export_print_pdf(
    rgb_image: Image.Image | np.ndarray,
    page_size_mm: tuple[float, float],
    *,
    overlay_rgba_srgb: np.ndarray | None = None,
    template_pdf_path: Path | str | None = None,
    template_pdf_page: int = 0,
    compression: str = "flate",
    output_path: Path | str | None = None,
    title: str = "OpenWriting Physical Render",
) -> bytes:
    """Export physical print-mode PDF with exact millimeter page dimensions.

    When `template_pdf_path` and `overlay_rgba_srgb` are supplied, preserves the original
    vector PDF content using PyMuPDF or pypdf+reportlab if available, falling back cleanly
    to our exact-mm PDF 1.4 writer with the full composited print image.
    """
    pdf_bytes: bytes | None = None

    if template_pdf_path is not None and overlay_rgba_srgb is not None:
        t_path = Path(template_pdf_path)
        if t_path.exists():
            pdf_bytes = _overlay_pdf_pymupdf(t_path, overlay_rgba_srgb, page_index=template_pdf_page)
            if pdf_bytes is None:
                pdf_bytes = _overlay_pdf_pypdf_reportlab(
                    t_path, overlay_rgba_srgb, page_index=template_pdf_page
                )

    if pdf_bytes is None:
        pdf_bytes = write_exact_mm_pdf(
            rgb_image,
            page_size_mm=page_size_mm,
            compression=compression,
            title=title,
        )

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pdf_bytes)

    return pdf_bytes


def _unpack_multipage_entry(
    entry: Any,
) -> tuple[Image.Image | np.ndarray, tuple[float, float], np.ndarray | None]:
    """Normalize a page entry (RenderResult, dict, or tuple) for multi-page PDF batch export."""
    if isinstance(entry, dict):
        img = entry["image"]
        size = (float(entry["page_size_mm"][0]), float(entry["page_size_mm"][1]))
        ov = entry.get("overlay_rgba_srgb")
        return img, size, ov
    if isinstance(entry, tuple):
        if len(entry) == 2:
            img, size = entry
            return img, (float(size[0]), float(size[1])), None
        if len(entry) == 3:
            img, size, ov = entry
            return img, (float(size[0]), float(size[1])), ov
        raise ValueError(f"Expected 2-tuple or 3-tuple page entry, got len={len(entry)}")
    # RenderResult / CompositedPage duck-typed object
    img = getattr(entry, "image")
    size_raw = getattr(entry, "page_size_mm")
    ov = getattr(entry, "overlay_rgba_srgb", None)
    return img, (float(size_raw[0]), float(size_raw[1])), ov


def _overlay_multipage_pymupdf(
    template_pdf_path: Path,
    overlays: Sequence[tuple[int, np.ndarray]],
) -> bytes | None:
    """Overlay transparent handwriting RGBA layers onto multiple vector PDF pages via PyMuPDF."""
    try:
        import pymupdf  # type: ignore[import-not-found]
    except ImportError:
        try:
            import fitz as pymupdf  # type: ignore[import-not-found]
        except ImportError:
            return None

    doc = pymupdf.open(str(template_pdf_path))
    try:
        for page_idx, overlay_rgba in overlays:
            if 0 <= page_idx < len(doc):
                png_buf = io.BytesIO()
                Image.fromarray(overlay_rgba, mode="RGBA").save(png_buf, format="PNG")
                page = doc[page_idx]
                page.insert_image(page.rect, stream=png_buf.getvalue(), overlay=True)
        return doc.tobytes(deflate=True)
    finally:
        doc.close()


def _overlay_multipage_pypdf_reportlab(
    template_pdf_path: Path,
    overlays: Sequence[tuple[int, np.ndarray]],
) -> bytes | None:
    """Overlay transparent handwriting RGBA layers onto multiple vector PDF pages via pypdf+reportlab."""
    try:
        from pypdf import PdfReader, PdfWriter  # type: ignore[import-not-found]
        from reportlab.lib.utils import ImageReader  # type: ignore[import-not-found]
        from reportlab.pdfgen import canvas  # type: ignore[import-not-found]
    except ImportError:
        return None

    reader = PdfReader(str(template_pdf_path))
    overlay_by_idx = dict(overlays)
    writer = PdfWriter()
    for p_idx, base_page in enumerate(reader.pages):
        if p_idx in overlay_by_idx:
            w_pt = float(base_page.mediabox.width)
            h_pt = float(base_page.mediabox.height)
            png_buf = io.BytesIO()
            Image.fromarray(overlay_by_idx[p_idx], mode="RGBA").save(png_buf, format="PNG")
            png_buf.seek(0)
            ov_buf = io.BytesIO()
            c = canvas.Canvas(ov_buf, pagesize=(w_pt, h_pt))
            c.drawImage(ImageReader(png_buf), 0, 0, width=w_pt, height=h_pt, mask="auto")
            c.save()
            ov_buf.seek(0)
            ov_reader = PdfReader(ov_buf)
            base_page.merge_page(ov_reader.pages[0])
        writer.add_page(base_page)
    out_buf = io.BytesIO()
    writer.write(out_buf)
    return out_buf.getvalue()


def export_multipage_pdf(
    pages: Sequence[Any],
    *,
    template_pdf_path: Path | str | None = None,
    page_indices: Sequence[int] | None = None,
    compression: str = "flate",
    jpeg_quality: int = 94,
    output_path: Path | str | None = None,
    title: str = "OpenWriting Multi-Page Physical Render",
) -> bytes:
    """Batch-export a multi-page lab report PDF preserving native vector templates & exact mm sizes.

    Args:
        pages: Sequence of `RenderResult`, `(rgb_image, page_size_mm)`,
               `(rgb_image, page_size_mm, overlay_rgba_srgb)`, or dicts with those keys.
        template_pdf_path: Optional multi-page vector template PDF onto which transparent
                           handwriting RGBA overlays are composited while preserving vector content.
        page_indices: Optional mapping from `pages[i]` to template PDF page index (defaults to 0..N-1).
        compression: "flate" (lossless) or "jpeg" for fallback PDF 1.4 image streams.
        output_path: Optional output `.pdf` path to write on disk.

    Returns:
        Raw valid multi-page PDF bytes.
    """
    if not pages:
        raise ValueError("export_multipage_pdf requires at least one page.")

    unpacked = [_unpack_multipage_entry(p) for p in pages]
    pdf_bytes: bytes | None = None

    if template_pdf_path is not None:
        t_path = Path(template_pdf_path)
        indices = list(range(len(unpacked))) if page_indices is None else [int(i) for i in page_indices]
        if len(indices) != len(unpacked):
            raise ValueError(
                f"page_indices length ({len(indices)}) must equal pages length ({len(unpacked)}); "
                "refusing silent overlay truncation."
            )
        if any(i < 0 for i in indices):
            raise ValueError(f"page_indices must be non-negative, got {indices!r}")
        if len(set(indices)) != len(indices):
            raise ValueError(f"page_indices contains duplicate target page indices: {indices!r}")
        if t_path.exists():
            tpl_sizes = read_pdf_all_page_sizes_mm(t_path)
            if tpl_sizes and any(i >= len(tpl_sizes) for i in indices):
                raise ValueError(
                    f"page_indices {indices!r} out of range for template PDF with {len(tpl_sizes)} page(s)."
                )
        overlays = [
            (idx, ov)
            for idx, (_img, _sz, ov) in zip(indices, unpacked)
            if ov is not None
        ]
        if t_path.exists() and overlays:
            pdf_bytes = _overlay_multipage_pymupdf(t_path, overlays)
            if pdf_bytes is None:
                pdf_bytes = _overlay_multipage_pypdf_reportlab(t_path, overlays)

    if pdf_bytes is None:
        pdf_bytes = write_multipage_exact_mm_pdf(
            [(img, sz) for img, sz, _ov in unpacked],
            compression=compression,
            jpeg_quality=jpeg_quality,
            title=title,
        )

    if output_path is not None:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(pdf_bytes)

    return pdf_bytes


_MEDIABOX_RE = re.compile(
    rb"/MediaBox\s*\[\s*([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s+([-+]?\d*\.?\d+)\s*\]"
)


def read_pdf_all_page_sizes_mm(pdf_source: bytes | str | Path) -> list[tuple[float, float]]:
    """Read exact physical page sizes (width_mm, height_mm) for ALL pages in a PDF."""
    raw = pdf_source if isinstance(pdf_source, (bytes, bytearray)) else Path(pdf_source).read_bytes()

    try:
        import pymupdf  # type: ignore[import-not-found]

        doc = pymupdf.open(stream=bytes(raw), filetype="pdf")
        try:
            return [
                (pt_to_mm(float(page.rect.width)), pt_to_mm(float(page.rect.height)))
                for page in doc
            ]
        finally:
            doc.close()
    except Exception:
        pass

    matches = _MEDIABOX_RE.findall(bytes(raw))
    if not matches:
        raise ValueError("Could not locate /MediaBox in PDF payload.")
    return [
        (pt_to_mm(abs(float(x1) - float(x0))), pt_to_mm(abs(float(y1) - float(y0))))
        for x0, y0, x1, y1 in matches
    ]


def read_pdf_page_count(pdf_source: bytes | str | Path) -> int:
    """Return the number of pages in a PDF bytes payload or file path."""
    return len(read_pdf_all_page_sizes_mm(pdf_source))


def read_pdf_page_size_mm(pdf_source: bytes | str | Path, page_index: int = 0) -> tuple[float, float]:
    """Read exact physical page size (width_mm, height_mm) from PDF bytes or file path."""
    sizes = read_pdf_all_page_sizes_mm(pdf_source)
    idx = max(0, min(page_index, len(sizes) - 1))
    return sizes[idx]
