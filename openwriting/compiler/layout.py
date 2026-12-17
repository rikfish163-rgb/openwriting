"""Deterministic page layout, prose line breaking, and correction annotations."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)

_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")

_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/usr/share/fonts/opentype/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
    "/usr/share/fonts/opentype/adobe-source-han-serif/SourceHanSerifCN-Regular.otf",
    "/System/Library/Fonts/PingFang.ttc",
)

_CJK_FONT_PATTERNS: tuple[str, ...] = (
    "*NotoSansCJK*",
    "*NotoSerifCJK*",
    "*SourceHanSans*",
    "*SourceHanSerif*",
    "*wqy-zenhei*",
    "*wqy-microhei*",
    "*DroidSansFallback*",
    "*uming*",
    "*ukai*",
    "*SimHei*",
    "*SimSun*",
)


@lru_cache(maxsize=1)
def find_cjk_font_path() -> str | None:
    """Locate a CJK-capable TrueType/OpenType font on Linux/Colab/macOS."""
    for cand in _CJK_FONT_CANDIDATES:
        if Path(cand).is_file():
            return cand

    for root_str in ("/usr/share/fonts", "/usr/local/share/fonts"):
        root = Path(root_str)
        if not root.is_dir():
            continue
        for pat in _CJK_FONT_PATTERNS:
            matches = sorted(
                p
                for p in root.rglob(pat)
                if p.is_file() and p.suffix.lower() in {".ttc", ".ttf", ".otf"}
            )
            if matches:
                regular = [p for p in matches if "regular" in p.name.lower()]
                return str(regular[0] if regular else matches[0])

    try:
        proc = subprocess.run(
            ["fc-match", "-f", "%{file}\n", "sans:lang=zh"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        matched = proc.stdout.strip().splitlines()[0].strip() if proc.stdout.strip() else ""
        if matched and Path(matched).is_file():
            return matched
    except Exception:
        pass

    for fallback in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ):
        if Path(fallback).is_file():
            return fallback
    return None


def load_cjk_font(size_px: int) -> Any:
    """Load a PIL FreeType font covering Chinese CJK + ASCII glyphs cleanly."""
    from PIL import ImageFont

    px = max(8, int(size_px))
    font_path = find_cjk_font_path()
    if font_path is not None:
        try:
            return ImageFont.truetype(font_path, size=px)
        except Exception:
            pass
    return ImageFont.load_default()


@dataclass(frozen=True)
class PageSpec:
    """Physical page geometry and typographic defaults in millimeters (mm)."""

    width_mm: float = 210.0
    height_mm: float = 297.0
    margin_left_mm: float = 18.0
    margin_right_mm: float = 18.0
    margin_top_mm: float = 16.0
    margin_bottom_mm: float = 16.0
    line_height_mm: float = 10.2
    paragraph_gap_mm: float = 3.6
    cjk_advance_mm: float = 6.6
    ascii_advance_mm: float = 3.8
    space_advance_mm: float = 2.2
    glyph_height_mm: float = 6.8

    @property
    def content_width_mm(self) -> float:
        return self.width_mm - self.margin_left_mm - self.margin_right_mm

    @property
    def content_bottom_mm(self) -> float:
        return self.height_mm - self.margin_bottom_mm


@dataclass
class LineLayoutResult:
    """Output metadata for a single laid-out line."""

    line_node_id: int
    glyph_node_ids: list[int] = field(default_factory=list)
    box_xyxy_mm: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    baseline_y_mm: float = 0.0


def is_cjk_char(ch: str) -> bool:
    """Return True if ch is a CJK Unified Ideograph or full-width punctuation."""
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_char_advance_mm(ch: str, spec: PageSpec, scale: float = 1.0) -> float:
    """Deterministic character advance width in mm."""
    if ch.isspace():
        return spec.space_advance_mm * scale
    if ch in "，。、；：！？":
        return spec.cjk_advance_mm * 0.62 * scale
    if ch in "（）【】《》“”‘’":
        return spec.cjk_advance_mm * 0.68 * scale
    if is_cjk_char(ch):
        return spec.cjk_advance_mm * scale
    if ch in "ΔΣΩΠαβγθπσω±×÷≈≤≥≠→":
        return spec.ascii_advance_mm * 1.25 * scale
    if ch in ".,·":
        return max(1.3 * scale, spec.ascii_advance_mm * 0.48 * scale)
    if ch in "ilI:;'|!()[]":
        return spec.ascii_advance_mm * 0.62 * scale
    if ch in "mwMW":
        return spec.ascii_advance_mm * 1.25 * scale
    return spec.ascii_advance_mm * scale


def compute_glyph_box_mm(
    ch: str,
    cursor_x: float,
    adv: float,
    gy0: float,
    gy1: float,
    baseline_y: float,
) -> tuple[float, float, float, float]:
    """Compute realistic glyph bounding box [x0, y0, x1, y1] in mm."""
    glyph_h = max(gy1 - gy0, 1.0)

    if ch == ".":
        h = max(0.80, min(1.6, 0.22 * glyph_h))
        w = max(0.80, min(adv * 0.72, 0.24 * glyph_h))
        cx = cursor_x + 0.5 * adv
        by1 = min(gy1, baseline_y)
        by0 = max(gy0, by1 - h)
        return (cx - 0.5 * w, by0, cx + 0.5 * w, by1)

    if ch == "·":
        h = max(0.80, min(1.5, 0.22 * glyph_h))
        w = max(0.80, min(adv * 0.70, 0.22 * glyph_h))
        cx = cursor_x + 0.5 * adv
        cy = 0.5 * (gy0 + gy1)
        return (cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)

    if ch == "。":
        h = max(1.05, min(2.3, 0.32 * glyph_h))
        w = max(1.05, min(adv * 0.65, 0.34 * glyph_h))
        gx0 = cursor_x + 0.14 * adv
        by1 = min(gy1, baseline_y)
        by0 = max(gy0, by1 - h)
        return (gx0, by0, gx0 + w, by1)

    if ch in ",，、":
        h = max(1.05, min(2.4, 0.35 * glyph_h))
        w = max(0.95, min(adv * 0.62, 0.32 * glyph_h))
        gx0 = cursor_x + (0.14 * adv if ch in "，、" else 0.5 * (adv - w))
        by1 = min(gy1 + 0.2, baseline_y + 0.15 * h)
        by0 = max(gy0, by1 - h)
        return (gx0, by0, gx0 + w, by1)

    if ch in ":：;；":
        h = max(1.5, min(3.6, 0.54 * glyph_h))
        w = max(0.90, min(adv * 0.52, 0.28 * glyph_h))
        gx0 = cursor_x + (0.16 * adv if ch in "：；" else 0.5 * (adv - w))
        cy = gy0 + 0.58 * glyph_h
        by0 = max(gy0, cy - 0.5 * h)
        by1 = min(gy1, by0 + h)
        return (gx0, by0, gx0 + w, by1)

    pad = min(0.22 * adv, 0.45)
    gx0 = cursor_x + 0.3 * pad
    gx1 = max(gx0 + 0.8, cursor_x + adv - 0.3 * pad)
    return (gx0, gy0, gx1, gy1)


def _numeric_char_spans(text: str) -> dict[int, str]:
    """Map character indices belonging to numeric literals to the full literal string."""
    mapping: dict[int, str] = {}
    for match in _NUMERIC_TOKEN_RE.finditer(text):
        token = match.group(0)
        for idx in range(match.start(), match.end()):
            mapping[idx] = token
    return mapping


def layout_text_line(
    builder: DocumentGraphBuilder,
    parent_id: int,
    text: str,
    x0_mm: float,
    y0_mm: float,
    max_width_mm: float,
    spec: PageSpec | None = None,
    *,
    font_scale: float = 1.0,
    handwritten: bool = True,
    template_locked: bool = False,
    preserve_numeric: bool = True,
    role: str = "prose",
    max_y_mm: float | None = None,
    overflow_out: list[str] | None = None,
) -> list[LineLayoutResult]:
    """Deterministically wrap and emit LINE + GLYPH nodes for a text string."""
    spec = spec or PageSpec()
    line_h = spec.line_height_mm * font_scale
    glyph_h = spec.glyph_height_mm * font_scale

    # Partition characters into wrapped lines deterministically (with Chinese kinsoku
    # no-line-start punctuation hanging so orphan periods/commas never start a new line).
    no_line_start = "，。、；：！？）》】”’.,;:!?)]}"
    wrapped_lines: list[list[tuple[int, str, float]]] = []
    cur_line: list[tuple[int, str, float]] = []
    cur_w = 0.0
    for idx, ch in enumerate(text):
        adv = estimate_char_advance_mm(ch, spec, scale=font_scale)
        is_kinsoku = ch in no_line_start and (cur_w + adv <= max_width_mm + 4.5 * font_scale)
        if cur_line and cur_w + adv > max_width_mm and not ch.isspace() and not is_kinsoku:
            wrapped_lines.append(cur_line)
            cur_line = []
            cur_w = 0.0
        cur_line.append((idx, ch, adv))
        cur_w += adv
    if cur_line:
        wrapped_lines.append(cur_line)

    num_map = _numeric_char_spans(text) if preserve_numeric else {}
    results: list[LineLayoutResult] = []

    for line_idx, chars in enumerate(wrapped_lines):
        ly0 = y0_mm + line_idx * line_h
        ly1 = ly0 + line_h
        if max_y_mm is not None and ly1 > max_y_mm + 1e-6:
            if overflow_out is not None:
                rem = "".join(
                    ch for rem_line in wrapped_lines[line_idx:] for _, ch, _ in rem_line
                ).strip()
                if rem:
                    overflow_out.append(rem)
            break
        baseline_y = ly0 + 0.78 * line_h
        gy0 = ly0 + 0.5 * (line_h - glyph_h)
        gy1 = gy0 + glyph_h
        line_text = "".join(ch for _, ch, _ in chars).strip()
        total_w = sum(adv for _, _, adv in chars)
        lx1 = x0_mm + max(total_w, 1.0)

        line_flags = ConstraintFlag.ALIGN_BASELINE
        line_payload: dict[str, object] = {"role": role, "baseline_y_mm": baseline_y}
        if template_locked:
            line_flags |= ConstraintFlag.TEMPLATE_LOCKED
            line_payload["expected_content"] = line_text
        elif handwritten:
            line_flags |= ConstraintFlag.HANDWRITTEN

        line_node = builder.add_node(
            NodeType.LINE,
            [x0_mm, ly0, lx1, ly1],
            parent_id=parent_id,
            content=line_text,
            anchor_mm=[x0_mm, baseline_y],
            constraints=line_flags,
            payload=line_payload,
        )

        glyph_ids: list[int] = []
        cursor_x = x0_mm
        prev_glyph: int | None = None
        for orig_idx, ch, adv in chars:
            if ch.isspace():
                cursor_x += adv
                continue
            gx0, g_y0, gx1, g_y1 = compute_glyph_box_mm(
                ch, cursor_x, adv, gy0, gy1, baseline_y
            )
            g_flags = ConstraintFlag.ALIGN_BASELINE
            g_payload: dict[str, object] = {"role": role, "char_index": orig_idx}
            if template_locked:
                g_flags |= ConstraintFlag.TEMPLATE_LOCKED
                g_payload["expected_content"] = ch
            elif handwritten:
                g_flags |= ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN

            if orig_idx in num_map:
                g_flags |= ConstraintFlag.PRESERVE_NUMERIC
                g_payload["expected_numeric"] = ch
                g_payload["numeric_token"] = num_map[orig_idx]

            gid = builder.add_node(
                NodeType.GLYPH,
                [gx0, g_y0, gx1, g_y1],
                parent_id=line_node,
                content=ch,
                anchor_mm=[0.5 * (gx0 + gx1), baseline_y],
                constraints=g_flags,
                payload=g_payload,
            )
            if prev_glyph is not None:
                builder.add_edge(prev_glyph, gid, EdgeType.NEXT)
                builder.add_edge(prev_glyph, gid, EdgeType.ALIGNED_WITH)
            prev_glyph = gid
            glyph_ids.append(gid)
            cursor_x += adv

        results.append(
            LineLayoutResult(
                line_node_id=line_node,
                glyph_node_ids=glyph_ids,
                box_xyxy_mm=(x0_mm, ly0, lx1, ly1),
                baseline_y_mm=baseline_y,
            )
        )

    return results


def add_correction_annotation(
    builder: DocumentGraphBuilder,
    target_node_id: int,
    *,
    correction_type: str = "cross_out",
    reason: str = "writer_revision",
    replacement_text: str | None = None,
    spec: PageSpec | None = None,
) -> int:
    """Attach an explicit CORRECTION node anchored to `target_node_id` (Invariant 9)."""
    spec = spec or PageSpec()
    # Read target box and parent directly from builder internal state
    t_box = builder._boxes[target_node_id]
    t_parent = builder._parent_ids[target_node_id]
    pad = 0.4
    c_box = [t_box[0] - pad, t_box[1] - pad, t_box[2] + pad, t_box[3] + pad]
    corr_payload: dict[str, object] = {
        "correction_type": correction_type,
        "target_node_id": int(target_node_id),
        "reason": reason,
    }
    if replacement_text is not None:
        corr_payload["replacement_text"] = replacement_text

    corr_id = builder.add_node(
        NodeType.CORRECTION,
        c_box,
        parent_id=t_parent,
        content=correction_type,
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
        payload=corr_payload,
    )
    builder.add_edge(corr_id, target_node_id, EdgeType.ANCHORED_TO)

    if replacement_text:
        # Place replacement glyphs slightly above the crossed-out target
        rep_h = spec.glyph_height_mm * 0.72
        rep_y0 = max(0.5, t_box[1] - rep_h - 1.0)
        cursor_x = t_box[0]
        prev_gid: int | None = None
        for ch in replacement_text:
            if ch.isspace():
                cursor_x += spec.space_advance_mm * 0.72
                continue
            adv = estimate_char_advance_mm(ch, spec, scale=0.72)
            gid = builder.add_node(
                NodeType.GLYPH,
                [cursor_x, rep_y0, cursor_x + max(adv - 0.3, 1.0), rep_y0 + rep_h],
                parent_id=corr_id,
                content=ch,
                constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
                payload={"role": "correction_replacement", "target_node_id": int(target_node_id)},
            )
            builder.add_edge(gid, target_node_id, EdgeType.ABOVE)
            if prev_gid is not None:
                builder.add_edge(prev_gid, gid, EdgeType.NEXT)
            prev_gid = gid
            cursor_x += adv

    return corr_id
