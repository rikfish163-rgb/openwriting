"""Deterministic 2D Mathematical AST parser and DocumentGraph compiler.

Supports sequences, symbols/Greek macros, fractions (\\frac{a}{b}),
roots (\\sqrt{x}, \\sqrt[n]{x}), superscripts (^), subscripts (_),
and matrices (\\begin{matrix}...\\end{matrix}) with exact +Y-down mm layout
satisfying all DocumentGraph math spatial invariants.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

from openwriting.compiler.layout import compute_glyph_box_mm
from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)

LATEX_SYMBOL_MAP: dict[str, str] = {
    "Delta": "Δ",
    "Sigma": "Σ",
    "Omega": "Ω",
    "Pi": "Π",
    "alpha": "α",
    "beta": "β",
    "gamma": "γ",
    "delta": "δ",
    "epsilon": "ε",
    "theta": "θ",
    "lambda": "λ",
    "mu": "μ",
    "pi": "π",
    "rho": "ρ",
    "sigma": "σ",
    "tau": "τ",
    "phi": "φ",
    "omega": "ω",
    "times": "×",
    "cdot": "·",
    "div": "÷",
    "pm": "±",
    "mp": "∓",
    "approx": "≈",
    "le": "≤",
    "leq": "≤",
    "ge": "≥",
    "geq": "≥",
    "neq": "≠",
    "to": "→",
    "rightarrow": "→",
    "infty": "∞",
    "partial": "∂",
}

_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)?$")


@dataclass(frozen=True)
class MathNode:
    """Base node for the 2D math AST."""


@dataclass(frozen=True)
class MathSymbol(MathNode):
    text: str
    is_numeric: bool = False


@dataclass(frozen=True)
class MathSeq(MathNode):
    items: tuple[MathNode, ...]


@dataclass(frozen=True)
class MathFraction(MathNode):
    numerator: MathNode
    denominator: MathNode


@dataclass(frozen=True)
class MathRoot(MathNode):
    radicand: MathNode
    degree: MathNode | None = None


@dataclass(frozen=True)
class MathScript(MathNode):
    base: MathNode
    superscript: MathNode | None = None
    subscript: MathNode | None = None


@dataclass(frozen=True)
class MathMatrix(MathNode):
    rows: tuple[tuple[MathNode, ...], ...]


@dataclass(frozen=True)
class MathBox:
    """Measured 2D layout metrics relative to the math axis/baseline."""

    width_mm: float
    ascent_mm: float
    descent_mm: float

    @property
    def height_mm(self) -> float:
        return self.ascent_mm + self.descent_mm


@dataclass
class MathCompileResult:
    """Result returned by compile_math()."""

    formula_node_id: int
    box_xyxy_mm: tuple[float, float, float, float]
    baseline_y_mm: float
    leaf_node_ids: list[int] = field(default_factory=list)


class _MathParser:
    def __init__(self, expr: str) -> None:
        self.expr = expr
        self.pos = 0
        self.n = len(expr)

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.expr[self.pos].isspace():
            self.pos += 1

    def _peek(self) -> str:
        return self.expr[self.pos] if self.pos < self.n else ""

    def parse(self) -> MathNode:
        node = self._parse_sequence(stop_tokens=())
        return node

    def _parse_sequence(self, stop_tokens: Sequence[str]) -> MathNode:
        items: list[MathNode] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            if any(self.expr.startswith(tok, self.pos) for tok in stop_tokens):
                break
            if self._peek() == "}":
                break
            atom = self._parse_atom_with_scripts()
            if atom is not None:
                items.append(atom)
        if not items:
            return MathSymbol("")
        if len(items) == 1:
            return items[0]
        return MathSeq(tuple(items))

    def _parse_group(self) -> MathNode:
        self._skip_ws()
        if self._peek() == "{":
            self.pos += 1
            node = self._parse_sequence(stop_tokens=("}",))
            if self._peek() == "}":
                self.pos += 1
            return node
        atom = self._parse_primary()
        return atom if atom is not None else MathSymbol("")

    def _parse_atom_with_scripts(self) -> MathNode | None:
        base = self._parse_primary()
        if base is None:
            return None
        sup: MathNode | None = None
        sub: MathNode | None = None
        while True:
            self._skip_ws()
            ch = self._peek()
            if ch == "^":
                self.pos += 1
                sup = self._parse_group()
            elif ch == "_":
                self.pos += 1
                sub = self._parse_group()
            else:
                break
        if sup is not None or sub is not None:
            return MathScript(base=base, superscript=sup, subscript=sub)
        return base

    def _parse_primary(self) -> MathNode | None:
        self._skip_ws()
        if self.pos >= self.n:
            return None
        ch = self._peek()

        if ch == "{":
            return self._parse_group()

        if ch == "\\":
            return self._parse_command()

        # Parse full numeric literal (e.g., 1.25, 0.50) as a sequence of numeric glyph nodes
        if ch.isdigit():
            start = self.pos
            while self.pos < self.n and (self.expr[self.pos].isdigit() or self.expr[self.pos] == "."):
                self.pos += 1
            token = self.expr[start : self.pos]
            if len(token) == 1:
                return MathSymbol(token, is_numeric=True)
            return MathSeq(tuple(MathSymbol(c, is_numeric=True) for c in token))

        self.pos += 1
        return MathSymbol(ch, is_numeric=False)

    def _parse_command(self) -> MathNode:
        assert self.expr[self.pos] == "\\"
        self.pos += 1
        if self.pos >= self.n:
            return MathSymbol("\\")

        if not self.expr[self.pos].isalpha():
            sym = self.expr[self.pos]
            self.pos += 1
            if sym in {",", ";", ":", "!"}:
                return MathSymbol(" ")
            return MathSymbol(sym)

        start = self.pos
        while self.pos < self.n and self.expr[self.pos].isalpha():
            self.pos += 1
        cmd = self.expr[start : self.pos]

        if cmd in {"quad", "qquad", "enspace", "thinspace"}:
            return MathSymbol(" ")

        if cmd == "frac":
            num = self._parse_group()
            den = self._parse_group()
            return MathFraction(numerator=num, denominator=den)

        if cmd == "sqrt":
            self._skip_ws()
            degree: MathNode | None = None
            if self._peek() == "[":
                self.pos += 1
                degree = self._parse_sequence(stop_tokens=("]",))
                if self._peek() == "]":
                    self.pos += 1
            radicand = self._parse_group()
            return MathRoot(radicand=radicand, degree=degree)

        if cmd in {"text", "mathrm", "mathbf", "mathit"}:
            self._skip_ws()
            if self._peek() == "{":
                self.pos += 1
                buf_start = self.pos
                depth = 1
                while self.pos < self.n and depth > 0:
                    if self.expr[self.pos] == "{":
                        depth += 1
                    elif self.expr[self.pos] == "}":
                        depth -= 1
                    if depth > 0:
                        self.pos += 1
                raw = self.expr[buf_start : self.pos].strip()
                if self._peek() == "}":
                    self.pos += 1
                if not raw:
                    return MathSymbol("")
                is_num = bool(_NUMBER_RE.match(raw))
                syms = tuple(MathSymbol(c, is_numeric=is_num) for c in raw if not c.isspace())
                return syms[0] if len(syms) == 1 else MathSeq(syms)
            return self._parse_group()

        if cmd == "begin":
            env_node = self._parse_group()
            env_name = _flatten_text(env_node)
            if "matrix" in env_name:
                return self._parse_matrix(env_name)
            return self._parse_sequence(stop_tokens=(f"\\end{{{env_name}}}",))

        if cmd in LATEX_SYMBOL_MAP:
            return MathSymbol(LATEX_SYMBOL_MAP[cmd])

        return MathSymbol(cmd)

    def _parse_matrix(self, env_name: str) -> MathMatrix:
        end_tok = f"\\end{{{env_name}}}"
        rows: list[tuple[MathNode, ...]] = []
        current_row: list[MathNode] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.expr.startswith(end_tok, self.pos):
                self.pos += len(end_tok)
                break
            cell = self._parse_sequence(stop_tokens=("&", "\\\\", end_tok))
            current_row.append(cell)
            self._skip_ws()
            if self.expr.startswith("&", self.pos):
                self.pos += 1
            elif self.expr.startswith("\\\\", self.pos):
                self.pos += 2
                rows.append(tuple(current_row))
                current_row = []
            elif self.expr.startswith(end_tok, self.pos):
                self.pos += len(end_tok)
                break
        if current_row:
            rows.append(tuple(current_row))
        return MathMatrix(tuple(rows))


def _flatten_text(node: MathNode) -> str:
    if isinstance(node, MathSymbol):
        return node.text
    if isinstance(node, MathSeq):
        return "".join(_flatten_text(item) for item in node.items)
    if isinstance(node, MathFraction):
        return f"({_flatten_text(node.numerator)})/({_flatten_text(node.denominator)})"
    if isinstance(node, MathRoot):
        return f"sqrt({_flatten_text(node.radicand)})"
    if isinstance(node, MathScript):
        out = _flatten_text(node.base)
        if node.subscript is not None:
            out += f"_{_flatten_text(node.subscript)}"
        if node.superscript is not None:
            out += f"^{_flatten_text(node.superscript)}"
        return out
    if isinstance(node, MathMatrix):
        return "[" + "; ".join(",".join(_flatten_text(c) for c in r) for r in node.rows) + "]"
    return ""


def parse_math_ast(expr: str) -> MathNode:
    """Parse a LaTeX / Unicode math string into a typed 2D MathNode AST."""
    return _MathParser(expr).parse()


def _symbol_width(text: str, font_mm: float) -> float:
    if not text:
        return 0.0
    if text.isspace():
        return font_mm * 0.55
    if text in "=+−-≈≤≥≠×÷":
        return font_mm * 0.78
    if text in ".,:;|()[]":
        return font_mm * 0.42
    if text in "ΔΣΩΠ":
        return font_mm * 0.76
    return font_mm * 0.62 * max(1, len(text))


def _measure(node: MathNode, font_mm: float) -> MathBox:
    if isinstance(node, MathSymbol):
        w = _symbol_width(node.text, font_mm)
        return MathBox(width_mm=max(w, font_mm * 0.35), ascent_mm=0.68 * font_mm, descent_mm=0.32 * font_mm)

    if isinstance(node, MathSeq):
        if not node.items:
            return MathBox(0.0, 0.68 * font_mm, 0.32 * font_mm)
        gap = 0.16 * font_mm
        boxes = [_measure(it, font_mm) for it in node.items]
        total_w = sum(b.width_mm for b in boxes) + gap * max(0, len(boxes) - 1)
        asc = max(b.ascent_mm for b in boxes)
        desc = max(b.descent_mm for b in boxes)
        return MathBox(total_w, asc, desc)

    if isinstance(node, MathFraction):
        sub_font = font_mm * 0.86
        num_box = _measure(node.numerator, sub_font)
        den_box = _measure(node.denominator, sub_font)
        pad_x = 0.35 * font_mm
        rule_gap = 0.28 * font_mm
        rule_h = max(0.35, 0.08 * font_mm)
        w = max(num_box.width_mm, den_box.width_mm) + 2.0 * pad_x
        ascent = 0.5 * rule_h + rule_gap + num_box.height_mm
        descent = 0.5 * rule_h + rule_gap + den_box.height_mm
        return MathBox(w, ascent, descent)

    if isinstance(node, MathRoot):
        rad_box = _measure(node.radicand, font_mm * 0.94)
        radical_w = 0.65 * font_mm
        pad_top = 0.38 * font_mm
        deg_w = 0.0
        if node.degree is not None:
            deg_w = _measure(node.degree, font_mm * 0.55).width_mm * 0.6
        return MathBox(
            width_mm=deg_w + radical_w + rad_box.width_mm + 0.28 * font_mm,
            ascent_mm=rad_box.ascent_mm + pad_top,
            descent_mm=rad_box.descent_mm,
        )

    if isinstance(node, MathScript):
        base_box = _measure(node.base, font_mm)
        script_font = font_mm * 0.66
        sup_box = _measure(node.superscript, script_font) if node.superscript is not None else None
        sub_box = _measure(node.subscript, script_font) if node.subscript is not None else None
        script_w = max(
            sup_box.width_mm if sup_box is not None else 0.0,
            sub_box.width_mm if sub_box is not None else 0.0,
        )
        ascent = base_box.ascent_mm
        if sup_box is not None:
            ascent = max(ascent, 0.45 * base_box.ascent_mm + sup_box.height_mm)
        descent = base_box.descent_mm
        if sub_box is not None:
            descent = max(descent, 0.35 * base_box.descent_mm + sub_box.height_mm)
        return MathBox(base_box.width_mm + 0.10 * font_mm + script_w, ascent, descent)

    if isinstance(node, MathMatrix):
        if not node.rows:
            return MathBox(font_mm, 0.68 * font_mm, 0.32 * font_mm)
        sub_font = font_mm * 0.85
        n_rows = len(node.rows)
        n_cols = max(len(r) for r in node.rows)
        col_w = [0.0] * n_cols
        row_h = [0.0] * n_rows
        for r_idx, row in enumerate(node.rows):
            for c_idx, cell in enumerate(row):
                mb = _measure(cell, sub_font)
                col_w[c_idx] = max(col_w[c_idx], mb.width_mm)
                row_h[r_idx] = max(row_h[r_idx], mb.height_mm)
        col_gap = 0.7 * font_mm
        row_gap = 0.45 * font_mm
        total_w = sum(col_w) + col_gap * max(0, n_cols - 1) + 0.8 * font_mm
        total_h = sum(row_h) + row_gap * max(0, n_rows - 1)
        return MathBox(total_w, 0.5 * total_h, 0.5 * total_h)

    return MathBox(font_mm, 0.68 * font_mm, 0.32 * font_mm)


def _emit(
    node: MathNode,
    builder: DocumentGraphBuilder,
    parent_id: int,
    x0: float,
    axis_y: float,
    font_mm: float,
    *,
    handwritten: bool,
    template_locked: bool,
    leaf_ids: list[int],
) -> tuple[int, MathBox]:
    box = _measure(node, font_mm)
    base_flags = ConstraintFlag.PRESERVE_MATH_RELATIONS
    leaf_flags = ConstraintFlag.PRESERVE_MATH_RELATIONS
    if template_locked:
        base_flags |= ConstraintFlag.TEMPLATE_LOCKED
        leaf_flags |= ConstraintFlag.TEMPLATE_LOCKED
    elif handwritten:
        leaf_flags |= ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN

    if isinstance(node, MathSymbol):
        if not node.text or node.text.isspace():
            # Spacing token advances horizontal cursor without emitting an empty glyph node
            return parent_id, box
        flags = leaf_flags
        payload: dict[str, object] = {"role": "math_symbol"}
        if template_locked:
            payload["expected_content"] = node.text
        if node.is_numeric:
            flags |= ConstraintFlag.PRESERVE_NUMERIC
            payload["expected_numeric"] = node.text
        y0 = axis_y - box.ascent_mm
        y1 = axis_y + box.descent_mm
        gx0, g_y0, gx1, g_y1 = (
            compute_glyph_box_mm(node.text, x0, box.width_mm, y0, y1, axis_y + 0.16 * font_mm)
            if len(node.text) == 1 and node.text in ".,·，。、:：;；"
            else (x0, y0, x0 + box.width_mm, y1)
        )
        nid = builder.add_node(
            NodeType.GLYPH,
            [gx0, g_y0, gx1, g_y1],
            parent_id=parent_id,
            content=node.text,
            anchor_mm=[0.5 * (gx0 + gx1), axis_y],
            constraints=flags,
            payload=payload,
        )
        leaf_ids.append(nid)
        return nid, box

    if isinstance(node, MathSeq):
        gap = 0.16 * font_mm
        cursor_x = x0
        prev_id: int | None = None
        first_id: int | None = None
        # Emit children directly under parent_id (chained with NEXT)
        for item in node.items:
            cid, item_box = _emit(
                item,
                builder,
                parent_id,
                cursor_x,
                axis_y,
                font_mm,
                handwritten=handwritten,
                template_locked=template_locked,
                leaf_ids=leaf_ids,
            )
            if first_id is None and cid != parent_id:
                first_id = cid
            if prev_id is not None and cid != parent_id and prev_id != cid:
                builder.add_edge(prev_id, cid, EdgeType.NEXT)
            if cid != parent_id:
                prev_id = cid
            cursor_x += item_box.width_mm + gap
        return (first_id if first_id is not None else parent_id), box

    if isinstance(node, MathFraction):
        sub_font = font_mm * 0.86
        num_box = _measure(node.numerator, sub_font)
        den_box = _measure(node.denominator, sub_font)
        rule_gap = 0.28 * font_mm
        rule_h = max(0.35, 0.08 * font_mm)

        fy0 = axis_y - box.ascent_mm
        fy1 = axis_y + box.descent_mm
        frac_id = builder.add_node(
            NodeType.FRACTION,
            [x0, fy0, x0 + box.width_mm, fy1],
            parent_id=parent_id,
            content=_flatten_text(node),
            anchor_mm=[x0 + 0.5 * box.width_mm, axis_y],
            constraints=base_flags,
            payload={"role": "fraction"},
        )

        # Numerator container (centered horizontally, strictly above rule)
        num_x0 = x0 + 0.5 * (box.width_mm - num_box.width_mm)
        num_y1 = axis_y - 0.5 * rule_h - rule_gap
        num_y0 = num_y1 - num_box.height_mm
        num_axis = num_y0 + num_box.ascent_mm
        num_group = builder.add_node(
            NodeType.FORMULA,
            [num_x0, num_y0, num_x0 + num_box.width_mm, num_y1],
            parent_id=frac_id,
            content=_flatten_text(node.numerator),
            anchor_mm=[num_x0 + 0.5 * num_box.width_mm, num_axis],
            constraints=base_flags,
            payload={"role": "numerator"},
        )
        _emit(
            node.numerator,
            builder,
            num_group,
            num_x0,
            num_axis,
            sub_font,
            handwritten=handwritten,
            template_locked=template_locked,
            leaf_ids=leaf_ids,
        )

        # Fraction bar RULE centered at axis_y
        rule_id = builder.add_node(
            NodeType.RULE,
            [x0 + 0.15 * font_mm, axis_y - 0.5 * rule_h, x0 + box.width_mm - 0.15 * font_mm, axis_y + 0.5 * rule_h],
            parent_id=frac_id,
            content="—",
            anchor_mm=[x0 + 0.5 * box.width_mm, axis_y],
            constraints=leaf_flags,
            payload={"role": "fraction_bar"},
        )
        leaf_ids.append(rule_id)

        # Denominator container (centered horizontally, strictly below rule)
        den_x0 = x0 + 0.5 * (box.width_mm - den_box.width_mm)
        den_y0 = axis_y + 0.5 * rule_h + rule_gap
        den_y1 = den_y0 + den_box.height_mm
        den_axis = den_y0 + den_box.ascent_mm
        den_group = builder.add_node(
            NodeType.FORMULA,
            [den_x0, den_y0, den_x0 + den_box.width_mm, den_y1],
            parent_id=frac_id,
            content=_flatten_text(node.denominator),
            anchor_mm=[den_x0 + 0.5 * den_box.width_mm, den_axis],
            constraints=base_flags,
            payload={"role": "denominator"},
        )
        _emit(
            node.denominator,
            builder,
            den_group,
            den_x0,
            den_axis,
            sub_font,
            handwritten=handwritten,
            template_locked=template_locked,
            leaf_ids=leaf_ids,
        )

        builder.add_edge(num_group, frac_id, EdgeType.NUMERATOR_OF)
        builder.add_edge(den_group, frac_id, EdgeType.DENOMINATOR_OF)
        builder.add_edge(num_group, rule_id, EdgeType.ABOVE)
        builder.add_edge(den_group, rule_id, EdgeType.BELOW)
        return frac_id, box

    if isinstance(node, MathRoot):
        rad_font = font_mm * 0.94
        rad_box = _measure(node.radicand, rad_font)
        radical_w = 0.65 * font_mm
        overbar_h = max(0.32, 0.07 * font_mm)
        deg_w = 0.0
        if node.degree is not None:
            deg_w = _measure(node.degree, font_mm * 0.55).width_mm * 0.6

        ry0 = axis_y - box.ascent_mm
        ry1 = axis_y + box.descent_mm
        hook_x0 = x0 + deg_w
        hook_x1 = hook_x0 + radical_w
        root_id = builder.add_node(
            NodeType.ROOT,
            [x0, ry0, x0 + box.width_mm, ry1],
            parent_id=parent_id,
            content=_flatten_text(node),
            anchor_mm=[x0 + 0.5 * box.width_mm, axis_y],
            constraints=base_flags,
            payload={"role": "root"},
        )
        rad_sym_id = builder.add_node(
            NodeType.RADICAL,
            [hook_x0, ry0, hook_x1, ry1],
            parent_id=root_id,
            content="√",
            anchor_mm=[hook_x1, ry0 + 0.5 * overbar_h],
            constraints=leaf_flags,
            payload={"role": "radical_sign"},
        )
        leaf_ids.append(rad_sym_id)

        # Explicit connected horizontal overbar RULE spanning the full radicand width
        overbar_x0 = max(hook_x0, hook_x1 - 0.08 * font_mm)
        overbar_x1 = x0 + box.width_mm
        overbar_id = builder.add_node(
            NodeType.RULE,
            [overbar_x0, ry0, overbar_x1, ry0 + overbar_h],
            parent_id=root_id,
            content="—",
            anchor_mm=[0.5 * (overbar_x0 + overbar_x1), ry0 + 0.5 * overbar_h],
            constraints=leaf_flags,
            payload={"role": "radical_overbar", "orientation": "horizontal"},
        )
        leaf_ids.append(overbar_id)
        builder.add_edge(rad_sym_id, overbar_id, EdgeType.CONNECTED_TO)

        radicand_x0 = hook_x1 + 0.08 * font_mm
        rad_y0 = max(ry0 + overbar_h + 0.14 * font_mm, axis_y - rad_box.ascent_mm)
        rad_y1 = axis_y + rad_box.descent_mm
        radicand_group = builder.add_node(
            NodeType.FORMULA,
            [radicand_x0, rad_y0, radicand_x0 + rad_box.width_mm, rad_y1],
            parent_id=root_id,
            content=_flatten_text(node.radicand),
            anchor_mm=[radicand_x0 + 0.5 * rad_box.width_mm, axis_y],
            constraints=base_flags,
            payload={"role": "radicand"},
        )
        _emit(
            node.radicand,
            builder,
            radicand_group,
            radicand_x0,
            axis_y,
            rad_font,
            handwritten=handwritten,
            template_locked=template_locked,
            leaf_ids=leaf_ids,
        )
        builder.add_edge(rad_sym_id, radicand_group, EdgeType.CONNECTED_TO)
        builder.add_edge(overbar_id, radicand_group, EdgeType.ABOVE)
        if node.degree is not None:
            deg_font = font_mm * 0.55
            deg_id, _ = _emit(
                node.degree,
                builder,
                root_id,
                x0,
                ry0 + 0.35 * font_mm,
                deg_font,
                handwritten=handwritten,
                template_locked=template_locked,
                leaf_ids=leaf_ids,
            )
            builder.add_edge(deg_id, root_id, EdgeType.SCRIPT_OF)
        return root_id, box

    if isinstance(node, MathScript):
        base_id, base_box = _emit(
            node.base,
            builder,
            parent_id,
            x0,
            axis_y,
            font_mm,
            handwritten=handwritten,
            template_locked=template_locked,
            leaf_ids=leaf_ids,
        )
        script_font = font_mm * 0.66
        script_x0 = x0 + base_box.width_mm + 0.10 * font_mm
        if node.superscript is not None:
            sup_box = _measure(node.superscript, script_font)
            sup_axis = axis_y - 0.55 * base_box.ascent_mm - 0.35 * sup_box.descent_mm
            sup_y0 = sup_axis - sup_box.ascent_mm
            sup_y1 = sup_axis + sup_box.descent_mm
            sup_container = builder.add_node(
                NodeType.SUPERSCRIPT,
                [script_x0, sup_y0, script_x0 + sup_box.width_mm, sup_y1],
                parent_id=parent_id,
                content=_flatten_text(node.superscript),
                anchor_mm=[script_x0 + 0.5 * sup_box.width_mm, sup_axis],
                constraints=base_flags,
                payload={"role": "superscript"},
            )
            _emit(
                node.superscript,
                builder,
                sup_container,
                script_x0,
                sup_axis,
                script_font,
                handwritten=handwritten,
                template_locked=template_locked,
                leaf_ids=leaf_ids,
            )
            builder.add_edge(sup_container, base_id, EdgeType.SCRIPT_OF)
            builder.add_edge(sup_container, base_id, EdgeType.ABOVE)

        if node.subscript is not None:
            sub_box = _measure(node.subscript, script_font)
            sub_axis = axis_y + 0.55 * base_box.descent_mm + 0.45 * sub_box.ascent_mm
            sub_y0 = sub_axis - sub_box.ascent_mm
            sub_y1 = sub_axis + sub_box.descent_mm
            sub_container = builder.add_node(
                NodeType.SUBSCRIPT,
                [script_x0, sub_y0, script_x0 + sub_box.width_mm, sub_y1],
                parent_id=parent_id,
                content=_flatten_text(node.subscript),
                anchor_mm=[script_x0 + 0.5 * sub_box.width_mm, sub_axis],
                constraints=base_flags,
                payload={"role": "subscript"},
            )
            _emit(
                node.subscript,
                builder,
                sub_container,
                script_x0,
                sub_axis,
                script_font,
                handwritten=handwritten,
                template_locked=template_locked,
                leaf_ids=leaf_ids,
            )
            builder.add_edge(sub_container, base_id, EdgeType.SCRIPT_OF)
            builder.add_edge(sub_container, base_id, EdgeType.BELOW)

        return base_id, box

    if isinstance(node, MathMatrix):
        sub_font = font_mm * 0.85
        n_rows = len(node.rows)
        n_cols = max((len(r) for r in node.rows), default=0)
        col_w = [0.0] * n_cols
        row_h = [0.0] * n_rows
        for r_idx, row in enumerate(node.rows):
            for c_idx, cell in enumerate(row):
                mb = _measure(cell, sub_font)
                col_w[c_idx] = max(col_w[c_idx], mb.width_mm)
                row_h[r_idx] = max(row_h[r_idx], mb.height_mm)
        col_gap = 0.7 * font_mm
        row_gap = 0.45 * font_mm
        my0 = axis_y - box.ascent_mm
        my1 = axis_y + box.descent_mm
        mat_id = builder.add_node(
            NodeType.MATRIX,
            [x0, my0, x0 + box.width_mm, my1],
            parent_id=parent_id,
            content=_flatten_text(node),
            anchor_mm=[x0 + 0.5 * box.width_mm, axis_y],
            constraints=base_flags,
            payload={"rows": n_rows, "cols": n_cols},
        )
        cur_y = my0
        cell_grid: list[list[int]] = []
        for r_idx, row in enumerate(node.rows):
            cur_x = x0 + 0.4 * font_mm
            row_ids: list[int] = []
            for c_idx, cell in enumerate(row):
                mb = _measure(cell, sub_font)
                cx0 = cur_x + 0.5 * (col_w[c_idx] - mb.width_mm)
                c_axis = cur_y + 0.5 * row_h[r_idx] - 0.5 * mb.height_mm + mb.ascent_mm
                cell_id = builder.add_node(
                    NodeType.CELL,
                    [cur_x, cur_y, cur_x + col_w[c_idx], cur_y + row_h[r_idx]],
                    parent_id=mat_id,
                    content=_flatten_text(cell),
                    constraints=base_flags,
                    payload={"row": r_idx, "col": c_idx},
                )
                _emit(
                    cell,
                    builder,
                    cell_id,
                    cx0,
                    c_axis,
                    sub_font,
                    handwritten=handwritten,
                    template_locked=template_locked,
                    leaf_ids=leaf_ids,
                )
                if c_idx > 0:
                    builder.add_edge(row_ids[-1], cell_id, EdgeType.ALIGNED_WITH)
                if r_idx > 0 and c_idx < len(cell_grid[r_idx - 1]):
                    builder.add_edge(cell_grid[r_idx - 1][c_idx], cell_id, EdgeType.ABOVE)
                row_ids.append(cell_id)
                cur_x += col_w[c_idx] + col_gap
            cell_grid.append(row_ids)
            cur_y += row_h[r_idx] + row_gap
        return mat_id, box

    raise TypeError(f"Unsupported MathNode type: {type(node)!r}")


def compile_math(
    builder: DocumentGraphBuilder,
    parent_id: int,
    expr: str,
    x0_mm: float,
    y0_mm: float,
    *,
    font_size_mm: float = 6.5,
    display: bool = True,
    handwritten: bool = True,
    template_locked: bool = False,
    center_width_mm: float | None = None,
    max_width_mm: float | None = None,
) -> MathCompileResult:
    """Compile a 2D LaTeX/Unicode math expression into `builder` under `parent_id`."""
    ast = parse_math_ast(expr)
    pad = 0.6 if display else 0.25
    effective_font = float(font_size_mm)
    box = _measure(ast, effective_font)
    if max_width_mm is not None and (box.width_mm + 2.0 * pad) > max_width_mm and box.width_mm > 0:
        avail = max(4.0, float(max_width_mm) - 2.0 * pad)
        effective_font = max(3.6, effective_font * (avail / box.width_mm))
        box = _measure(ast, effective_font)

    start_x = x0_mm
    if display and center_width_mm is not None and center_width_mm > box.width_mm:
        start_x = x0_mm + 0.5 * (center_width_mm - box.width_mm)

    fx0 = start_x
    fy0 = y0_mm
    fx1 = fx0 + box.width_mm + 2.0 * pad
    fy1 = fy0 + box.height_mm + 2.0 * pad
    axis_y = fy0 + pad + box.ascent_mm

    formula_flags = ConstraintFlag.PRESERVE_MATH_RELATIONS
    if template_locked:
        formula_flags |= ConstraintFlag.TEMPLATE_LOCKED
    elif handwritten:
        formula_flags |= ConstraintFlag.HANDWRITTEN

    formula_id = builder.add_node(
        NodeType.FORMULA,
        [fx0, fy0, fx1, fy1],
        parent_id=parent_id,
        content=expr,
        anchor_mm=[0.5 * (fx0 + fx1), axis_y],
        constraints=formula_flags,
        payload={"latex": expr, "display": display},
    )

    leaf_ids: list[int] = []
    _emit(
        ast,
        builder,
        formula_id,
        fx0 + pad,
        axis_y,
        effective_font,
        handwritten=handwritten,
        template_locked=template_locked,
        leaf_ids=leaf_ids,
    )

    return MathCompileResult(
        formula_node_id=formula_id,
        box_xyxy_mm=(fx0, fy0, fx1, fy1),
        baseline_y_mm=axis_y,
        leaf_node_ids=leaf_ids,
    )


def compile_math_standalone(
    expr: str,
    *,
    display: bool = True,
    font_size_mm: float = 6.5,
) -> DocumentGraph:
    """Compile a standalone math expression into a single-page DocumentGraph."""
    b = DocumentGraphBuilder(metadata={"source_provenance": "math_compiler"})
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 297.0], parent_id=-1, content="page_0")
    compile_math(
        b,
        page,
        expr,
        x0_mm=20.0,
        y0_mm=20.0,
        font_size_mm=font_size_mm,
        display=display,
        center_width_mm=170.0 if display else None,
    )
    return b.build()
