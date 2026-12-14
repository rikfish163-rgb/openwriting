"""Deterministic table compiler emitting TABLE, CELL, RULE, and numeric GLYPH nodes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from openwriting.compiler.layout import PageSpec, compute_glyph_box_mm, estimate_char_advance_mm
from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)

_NUMERIC_CELL_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")


@dataclass
class TableSpec:
    """Structured specification for a tabular region."""

    headers: list[str]
    rows: list[list[str]]
    col_widths_mm: list[float] | None = None
    header_height_mm: float = 10.0
    row_height_mm: float = 11.0
    header_template_locked: bool = True
    handwritten_rows: bool = True
    grid_template_locked: bool = True
    per_char_glyphs: bool = True
    title: str | None = None


@dataclass
class TableCompileResult:
    """Result returned by compile_table()."""

    table_node_id: int
    box_xyxy_mm: tuple[float, float, float, float]
    header_cell_ids: list[int] = field(default_factory=list)
    data_cell_ids: list[list[int]] = field(default_factory=list)
    rule_node_ids: list[int] = field(default_factory=list)


def is_numeric_value(text: str) -> bool:
    return bool(_NUMERIC_CELL_RE.match(text.strip()))


def compile_table(
    builder: DocumentGraphBuilder,
    parent_id: int,
    spec: TableSpec,
    x0_mm: float,
    y0_mm: float,
    max_width_mm: float = 170.0,
    page_spec: PageSpec | None = None,
) -> TableCompileResult:
    """Compile a TableSpec into DocumentGraph TABLE, RULE, CELL, and GLYPH nodes."""
    page_spec = page_spec or PageSpec()
    n_cols = len(spec.headers) if spec.headers else (max((len(r) for r in spec.rows), default=0))
    if n_cols == 0:
        raise ValueError("TableSpec must contain at least one column.")
    for r_idx, row in enumerate(spec.rows):
        if len(row) != n_cols:
            raise ValueError(
                f"TableSpec row {r_idx} has {len(row)} cols, expected {n_cols}."
            )

    if spec.col_widths_mm is not None:
        if len(spec.col_widths_mm) != n_cols:
            raise ValueError("col_widths_mm length must equal number of columns.")
        col_widths = [float(w) for w in spec.col_widths_mm]
    else:
        if max_width_mm <= 0.0:
            raise ValueError(f"max_width_mm must be positive, got {max_width_mm}")
        col_w = max(8.0, min(max_width_mm / n_cols, 48.0))
        col_widths = [col_w] * n_cols

    total_w = sum(col_widths)
    has_header = len(spec.headers) > 0
    total_rows = len(spec.rows) + (1 if has_header else 0)
    row_heights = (
        ([spec.header_height_mm] if has_header else [])
        + [spec.row_height_mm] * len(spec.rows)
    )
    total_h = sum(row_heights)

    tx0, ty0 = x0_mm, y0_mm
    tx1, ty1 = tx0 + total_w, ty0 + total_h

    table_id = builder.add_node(
        NodeType.TABLE,
        [tx0, ty0, tx1, ty1],
        parent_id=parent_id,
        content=spec.title or "data_table",
        constraints=ConstraintFlag.LOCK_BOX,
        payload={
            "rows": total_rows,
            "data_rows": len(spec.rows),
            "cols": n_cols,
            "headers": list(spec.headers),
            "has_header": has_header,
        },
    )

    # Emit horizontal and vertical table grid RULEs
    rule_ids: list[int] = []
    rule_flags = (
        ConstraintFlag.TEMPLATE_LOCKED
        if spec.grid_template_locked
        else (ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN)
    )
    rule_thickness = 0.35

    y_acc = ty0
    for r_idx in range(total_rows + 1):
        rid = builder.add_node(
            NodeType.RULE,
            [tx0, y_acc - 0.5 * rule_thickness, tx1, y_acc + 0.5 * rule_thickness],
            parent_id=table_id,
            content=f"h_rule_{r_idx}",
            constraints=rule_flags,
            payload={"orientation": "horizontal", "rule_index": r_idx},
        )
        rule_ids.append(rid)
        if r_idx < total_rows:
            y_acc += row_heights[r_idx]

    x_acc = tx0
    for c_idx in range(n_cols + 1):
        rid = builder.add_node(
            NodeType.RULE,
            [x_acc - 0.5 * rule_thickness, ty0, x_acc + 0.5 * rule_thickness, ty1],
            parent_id=table_id,
            content=f"v_rule_{c_idx}",
            constraints=rule_flags,
            payload={"orientation": "vertical", "rule_index": c_idx},
        )
        rule_ids.append(rid)
        if c_idx < n_cols:
            x_acc += col_widths[c_idx]

    # Emit cells row by row
    header_cell_ids: list[int] = []
    data_cell_ids: list[list[int]] = []
    all_rows_grid: list[list[int]] = []

    def emit_cell_glyphs(
        cell_id: int,
        text: str,
        cx0: float,
        cy0: float,
        cx1: float,
        cy1: float,
        *,
        is_locked: bool,
        is_handwritten: bool,
        is_num: bool,
    ) -> None:
        clean = text.strip()
        if not clean:
            return
        cell_w = cx1 - cx0
        cell_h = cy1 - cy0
        pad_x = min(2.0, 0.12 * cell_w)
        avail_w = max(cell_w - 2.0 * pad_x, 2.0)

        # Compute fitting scale so glyphs stay well inside the cell box
        raw_w = sum(estimate_char_advance_mm(ch, page_spec, scale=0.82) for ch in clean)
        scale = 0.82
        if raw_w > avail_w and raw_w > 0:
            scale *= avail_w / raw_w
        glyph_h = min(page_spec.glyph_height_mm * scale, cell_h * 0.68)
        gy0 = cy0 + 0.5 * (cell_h - glyph_h)
        gy1 = gy0 + glyph_h
        baseline_y = gy0 + 0.80 * glyph_h

        flags = ConstraintFlag.LOCK_BOX | ConstraintFlag.ALIGN_BASELINE
        if is_locked:
            flags |= ConstraintFlag.TEMPLATE_LOCKED
        elif is_handwritten:
            flags |= ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN
        if is_num:
            flags |= ConstraintFlag.PRESERVE_NUMERIC

        if not spec.per_char_glyphs:
            fitted_w = min(avail_w, max(raw_w * (scale / 0.82), 2.0))
            gx0 = cx0 + 0.5 * (cell_w - fitted_w)
            gx1 = gx0 + fitted_w
            payload: dict[str, object] = {"role": "table_cell_value"}
            if is_locked:
                payload["expected_content"] = clean
            if is_num:
                payload["expected_numeric"] = clean
            builder.add_node(
                NodeType.GLYPH,
                [gx0, gy0, gx1, gy1],
                parent_id=cell_id,
                content=clean,
                anchor_mm=[0.5 * (gx0 + gx1), baseline_y],
                constraints=flags,
                payload=payload,
            )
            return

        advances = [estimate_char_advance_mm(ch, page_spec, scale=scale) for ch in clean]
        total_adv = sum(advances)
        cursor_x = cx0 + 0.5 * (cell_w - total_adv)
        prev_gid: int | None = None
        for ch, adv in zip(clean, advances):
            if ch.isspace():
                cursor_x += adv
                continue
            gx0, g_y0, gx1, g_y1 = compute_glyph_box_mm(
                ch, cursor_x, adv, gy0, gy1, baseline_y
            )
            gx0 = max(cx0 + 0.4, gx0)
            gx1 = min(cx1 - 0.4, max(gx0 + 0.6, gx1))
            g_y0 = max(cy0 + 0.3, g_y0)
            g_y1 = min(cy1 - 0.3, max(g_y0 + 0.6, g_y1))
            payload = {"role": "table_cell_glyph", "cell_text": clean}
            if is_locked:
                payload["expected_content"] = ch
            if is_num:
                payload["expected_numeric"] = ch
                payload["numeric_token"] = clean
            gid = builder.add_node(
                NodeType.GLYPH,
                [gx0, g_y0, gx1, g_y1],
                parent_id=cell_id,
                content=ch,
                anchor_mm=[0.5 * (gx0 + gx1), baseline_y],
                constraints=flags,
                payload=payload,
            )
            if prev_gid is not None:
                builder.add_edge(prev_gid, gid, EdgeType.NEXT)
                builder.add_edge(prev_gid, gid, EdgeType.ALIGNED_WITH)
            prev_gid = gid
            cursor_x += adv

    cur_y = ty0
    row_cursor = 0
    if has_header:
        cur_x = tx0
        h_h = row_heights[row_cursor]
        row_ids: list[int] = []
        for c_idx, h_text in enumerate(spec.headers):
            cw = col_widths[c_idx]
            cflags = ConstraintFlag.LOCK_BOX
            if spec.header_template_locked:
                cflags |= ConstraintFlag.TEMPLATE_LOCKED
            else:
                cflags |= ConstraintFlag.HANDWRITTEN
            cid = builder.add_node(
                NodeType.CELL,
                [cur_x, cur_y, cur_x + cw, cur_y + h_h],
                parent_id=table_id,
                content=h_text,
                constraints=cflags,
                payload={
                    "row": 0,
                    "col": c_idx,
                    "is_header": True,
                    "expected_content": h_text,
                },
            )
            emit_cell_glyphs(
                cid,
                h_text,
                cur_x,
                cur_y,
                cur_x + cw,
                cur_y + h_h,
                is_locked=spec.header_template_locked,
                is_handwritten=not spec.header_template_locked,
                is_num=False,
            )
            if c_idx > 0:
                builder.add_edge(row_ids[-1], cid, EdgeType.NEXT)
                builder.add_edge(row_ids[-1], cid, EdgeType.ALIGNED_WITH)
            row_ids.append(cid)
            cur_x += cw
        header_cell_ids = row_ids
        all_rows_grid.append(row_ids)
        cur_y += h_h
        row_cursor += 1

    for d_idx, d_row in enumerate(spec.rows):
        cur_x = tx0
        r_h = row_heights[row_cursor]
        row_ids = []
        for c_idx, val in enumerate(d_row):
            cw = col_widths[c_idx]
            is_num = is_numeric_value(val)
            cflags = ConstraintFlag.LOCK_BOX
            if spec.handwritten_rows:
                cflags |= ConstraintFlag.HANDWRITTEN
            else:
                cflags |= ConstraintFlag.TEMPLATE_LOCKED
            if is_num:
                cflags |= ConstraintFlag.PRESERVE_NUMERIC
            payload: dict[str, object] = {
                "row": row_cursor,
                "data_row": d_idx,
                "col": c_idx,
                "is_header": False,
                "expected_content": val,
            }
            if is_num:
                payload["expected_numeric"] = val

            cid = builder.add_node(
                NodeType.CELL,
                [cur_x, cur_y, cur_x + cw, cur_y + r_h],
                parent_id=table_id,
                content=val,
                constraints=cflags,
                payload=payload,
            )
            emit_cell_glyphs(
                cid,
                val,
                cur_x,
                cur_y,
                cur_x + cw,
                cur_y + r_h,
                is_locked=not spec.handwritten_rows,
                is_handwritten=spec.handwritten_rows,
                is_num=is_num,
            )
            if c_idx > 0:
                builder.add_edge(row_ids[-1], cid, EdgeType.NEXT)
                builder.add_edge(row_ids[-1], cid, EdgeType.ALIGNED_WITH)
            if all_rows_grid:
                above_cid = all_rows_grid[-1][c_idx]
                builder.add_edge(above_cid, cid, EdgeType.ABOVE)
                builder.add_edge(above_cid, cid, EdgeType.ALIGNED_WITH)
            row_ids.append(cid)
            cur_x += cw
        data_cell_ids.append(row_ids)
        all_rows_grid.append(row_ids)
        cur_y += r_h
        row_cursor += 1

    return TableCompileResult(
        table_node_id=table_id,
        box_xyxy_mm=(tx0, ty0, tx1, ty1),
        header_cell_ids=header_cell_ids,
        data_cell_ids=data_cell_ids,
        rule_node_ids=rule_ids,
    )
