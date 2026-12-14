"""Deterministic page layout, prose line breaking, and correction annotations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)

_NUMERIC_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")


@dataclass(frozen=True)
class PageSpec:
    """Physical page geometry and typographic defaults in millimeters (mm)."""

    width_mm: float = 210.0
    height_mm: float = 297.0
    margin_left_mm: float = 20.0
    margin_right_mm: float = 20.0
    margin_top_mm: float = 18.0
    margin_bottom_mm: float = 18.0
    line_height_mm: float = 10.0
    paragraph_gap_mm: float = 4.0
    cjk_advance_mm: float = 6.2
    ascii_advance_mm: float = 3.5
    space_advance_mm: float = 2.2
    glyph_height_mm: float = 6.2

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
    if is_cjk_char(ch):
        return spec.cjk_advance_mm * scale
    if ch in "ΔΣΩΠαβγθπσω±×÷≈≤≥≠→":
        return spec.ascii_advance_mm * 1.25 * scale
    if ch in "ilI.,:;'|!()[]":
        return spec.ascii_advance_mm * 0.65 * scale
    if ch in "mwMW":
        return spec.ascii_advance_mm * 1.25 * scale
    return spec.ascii_advance_mm * scale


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
) -> list[LineLayoutResult]:
    """Deterministically wrap and emit LINE + GLYPH nodes for a text string."""
    spec = spec or PageSpec()
    line_h = spec.line_height_mm * font_scale
    glyph_h = spec.glyph_height_mm * font_scale

    # Partition characters into wrapped lines deterministically
    wrapped_lines: list[list[tuple[int, str, float]]] = []
    cur_line: list[tuple[int, str, float]] = []
    cur_w = 0.0
    for idx, ch in enumerate(text):
        adv = estimate_char_advance_mm(ch, spec, scale=font_scale)
        if cur_line and cur_w + adv > max_width_mm and not ch.isspace():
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
            pad = min(0.25 * adv, 0.5)
            gx0 = cursor_x + 0.3 * pad
            gx1 = max(gx0 + 0.8, cursor_x + adv - 0.3 * pad)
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
                [gx0, gy0, gx1, gy1],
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
