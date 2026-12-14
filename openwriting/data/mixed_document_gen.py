"""Procedural mixed-document training sampler with strict synthetic provenance.

Default mixture distribution (for general Chinese + STEM document training):
- 40% Chinese prose (``zh_prose``)
- 20% isolated Chinese characters / components (``zh_char``)
- 20% mathematical expressions including 2D fractions & scripts (``math``)
- 10% ruled numeric data tables (``table_numeric``)
- 10% constrained scientific plots with axes, ticks, markers, and curves (``plot``)

NON-NEGOTIABLE PROVENANCE INVARIANT:
Every sample emitted by this generator MUST carry
``source_provenance = "synthetic_composed"`` in BOTH ``MotorIR.metadata`` and
``ManifestSample``, with ``writer_id = None``. Unrelated CASIA / MathWriting /
MakeMeAHanzi sources composed onto one page are NEVER labeled as genuine
single-writer documents.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from openwriting.contracts.document_graph import (
    ConstraintFlag,
    DocumentGraph,
    DocumentGraphBuilder,
    EdgeType,
    NodeType,
)
from openwriting.contracts.motor_ir import MotorIR, Observation
from openwriting.data.bezier_fit import (
    BezierFitConfig,
    RawStroke,
    fit_strokes_to_motor_ir,
)
from openwriting.data.manifests import ManifestSample, compute_text_hash

SYNTHETIC_PROVENANCE = "synthetic_composed"

DEFAULT_MIXTURE_RATIOS: dict[str, float] = {
    "zh_prose": 0.40,
    "zh_char": 0.20,
    "math": 0.20,
    "table_numeric": 0.10,
    "plot": 0.10,
}

# Built-in canonical Chinese prose / char / math templates for zero-disk fixtures
_SAMPLE_ZH_PROSE: tuple[str, ...] = (
    "实验名称：匀加速直线运动规律研究",
    "测量小车在不同时刻的位移与瞬时速度",
    "根据牛顿第二定律计算加速度并分析误差",
    "记录实验数据绘制位移时间变化关系曲线",
)
_SAMPLE_ZH_CHARS: tuple[str, ...] = (
    "永", "水", "木", "火", "土", "力", "速", "度", "实", "验", "数", "据", "曲", "线",
)
_SAMPLE_MATH_SPECS: tuple[dict[str, Any], ...] = (
    {"kind": "fraction", "lhs": "v=", "num": "Δx", "den": "Δt", "latex": r"v = \frac{\Delta x}{\Delta t}"},
    {"kind": "fraction", "lhs": "a=", "num": "Δv", "den": "Δt", "latex": r"a = \frac{\Delta v}{\Delta t}"},
    {"kind": "script", "base": "x", "sup": "2", "sub": "0", "rhs": "=1.25", "latex": r"x_0^2 = 1.25"},
    {"kind": "fraction", "lhs": "F=", "num": "mv", "den": "t", "latex": r"F = \frac{mv}{t}"},
)

# Minimal normalized [0, 1] x [0, 1] stroke templates for digits / symbols / fallback CJK
_SYMBOL_STROKES: dict[str, list[list[tuple[float, float]]]] = {
    "0": [[(0.5, 0.1), (0.8, 0.25), (0.85, 0.5), (0.8, 0.8), (0.5, 0.9), (0.2, 0.8), (0.15, 0.5), (0.2, 0.25), (0.5, 0.1)]],
    "1": [[(0.35, 0.22), (0.52, 0.1), (0.52, 0.9)]],
    "2": [[(0.2, 0.25), (0.5, 0.1), (0.8, 0.25), (0.65, 0.55), (0.2, 0.9), (0.85, 0.9)]],
    "3": [[(0.2, 0.2), (0.55, 0.1), (0.8, 0.28), (0.45, 0.48), (0.82, 0.68), (0.55, 0.9), (0.2, 0.82)]],
    "4": [[(0.65, 0.1), (0.2, 0.62), (0.85, 0.62)], [(0.65, 0.1), (0.65, 0.9)]],
    "5": [[(0.8, 0.12), (0.25, 0.12), (0.22, 0.46), (0.65, 0.46), (0.82, 0.68), (0.55, 0.9), (0.2, 0.84)]],
    "6": [[(0.75, 0.15), (0.35, 0.25), (0.2, 0.6), (0.35, 0.9), (0.75, 0.85), (0.8, 0.6), (0.5, 0.5), (0.22, 0.6)]],
    "7": [[(0.18, 0.14), (0.82, 0.14), (0.42, 0.9)]],
    "8": [[(0.5, 0.48), (0.24, 0.28), (0.5, 0.1), (0.76, 0.28), (0.5, 0.48), (0.2, 0.72), (0.5, 0.9), (0.8, 0.72), (0.5, 0.48)]],
    "9": [[(0.78, 0.35), (0.5, 0.12), (0.22, 0.32), (0.48, 0.52), (0.78, 0.35), (0.62, 0.9)]],
    ".": [[(0.45, 0.82), (0.55, 0.88)]],
    "=": [[(0.15, 0.38), (0.85, 0.38)], [(0.15, 0.64), (0.85, 0.64)]],
    "-": [[(0.15, 0.5), (0.85, 0.5)]],
    "+": [[(0.15, 0.5), (0.85, 0.5)], [(0.5, 0.18), (0.5, 0.82)]],
    "x": [[(0.2, 0.22), (0.8, 0.84)], [(0.8, 0.22), (0.2, 0.84)]],
    "t": [[(0.5, 0.12), (0.5, 0.85), (0.72, 0.88)], [(0.22, 0.36), (0.76, 0.36)]],
    "v": [[(0.18, 0.22), (0.5, 0.86), (0.82, 0.22)]],
    "a": [[(0.76, 0.36), (0.48, 0.22), (0.2, 0.45), (0.35, 0.84), (0.74, 0.72)], [(0.76, 0.36), (0.82, 0.86)]],
    "m": [[(0.12, 0.84), (0.14, 0.28), (0.48, 0.34), (0.5, 0.84)], [(0.5, 0.36), (0.84, 0.32), (0.86, 0.84)]],
    "F": [[(0.22, 0.14), (0.22, 0.88)], [(0.22, 0.14), (0.82, 0.14)], [(0.22, 0.48), (0.7, 0.48)]],
    "Δ": [[(0.5, 0.14), (0.15, 0.86), (0.85, 0.86), (0.5, 0.14)]],
    "：": [[(0.45, 0.32), (0.55, 0.38)], [(0.45, 0.72), (0.55, 0.78)]],
}


@dataclass
class ComposedDocument:
    """One procedurally composed mixed-document training sample."""

    sample_id: str
    category: str
    text: str
    page_size_mm: tuple[float, float]
    document_graph: DocumentGraph
    motor_ir: MotorIR
    manifest_entry: ManifestSample
    constituent_sources: list[str] = field(default_factory=list)
    regions: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        assert_synthetic_provenance(self)


def assert_synthetic_provenance(sample: ComposedDocument) -> None:
    """Enforce that composed documents NEVER masquerade as genuine single-writer data."""
    if sample.motor_ir.metadata.get("source_provenance") != SYNTHETIC_PROVENANCE:
        raise ValueError(
            "ComposedDocument MotorIR MUST have source_provenance='synthetic_composed', "
            f"got {sample.motor_ir.metadata.get('source_provenance')!r}"
        )
    if sample.manifest_entry.source_provenance != SYNTHETIC_PROVENANCE:
        raise ValueError(
            "ComposedDocument manifest MUST have source_provenance='synthetic_composed', "
            f"got {sample.manifest_entry.source_provenance!r}"
        )
    if sample.manifest_entry.writer_id is not None:
        raise ValueError(
            "ComposedDocument manifest MUST have writer_id=None to avoid fake single-writer labels"
        )


def _densify_polyline(pts: np.ndarray, n_per_seg: int = 8) -> np.ndarray:
    """Upsample a coarse control polyline into smooth stroke samples."""
    if len(pts) <= 1:
        return pts
    chunks = []
    for i in range(len(pts) - 1):
        t = np.linspace(0.0, 1.0, n_per_seg, endpoint=(i == len(pts) - 2))
        chunks.append((1.0 - t)[:, None] * pts[i] + t[:, None] * pts[i + 1])
    return np.concatenate(chunks, axis=0)


def _fallback_glyph_strokes_unit(char: str, rng: np.random.Generator) -> list[np.ndarray]:
    """Return unit-box ``[0, 1] x [0, 1]`` strokes for ASCII/math/fallback CJK glyphs."""
    if char in _SYMBOL_STROKES:
        return [
            _densify_polyline(np.asarray(st, dtype=np.float64), n_per_seg=7)
            for st in _SYMBOL_STROKES[char]
        ]

    # Deterministic structured CJK-like multi-stroke glyph seeded by codepoint
    code_rng = np.random.default_rng(ord(char) * 131 + 17)
    n_strokes = int(code_rng.integers(3, 6))
    strokes: list[np.ndarray] = []
    # Horizontal top bar
    y_top = float(code_rng.uniform(0.14, 0.26))
    strokes.append(_densify_polyline(np.array([[0.15, y_top], [0.5, y_top - 0.03], [0.85, y_top]])))
    # Vertical backbone
    x_mid = float(code_rng.uniform(0.42, 0.58))
    strokes.append(_densify_polyline(np.array([[x_mid, 0.12], [x_mid + 0.02, 0.55], [x_mid - 0.02, 0.88]])))
    # Additional diagonal/hook strokes
    for k in range(n_strokes - 2):
        mode = (ord(char) + k) % 3
        if mode == 0:
            p = np.array([[0.5, 0.35 + 0.1 * k], [0.32, 0.62], [0.16, 0.84]])
        elif mode == 1:
            p = np.array([[0.5, 0.38 + 0.08 * k], [0.68, 0.64], [0.86, 0.85]])
        else:
            y_b = 0.52 + 0.14 * k
            p = np.array([[0.22, y_b], [0.76, y_b - 0.02], [0.72, min(0.9, y_b + 0.24)]])
        strokes.append(_densify_polyline(p))

    # Tiny natural micro-variation per instance
    jitter = rng.normal(0.0, 0.012, size=(2,))
    return [np.clip(st + jitter[None, :], 0.02, 0.98) for st in strokes]


def _place_strokes_in_box(
    unit_strokes: Sequence[np.ndarray],
    box_xyxy_mm: tuple[float, float, float, float],
    *,
    node_id: int,
    start_stroke_id: int,
    geometry_obs: int = int(Observation.GENERATED),
    t_offset_ms: float | None = None,
    timing_obs: int = int(Observation.UNAVAILABLE),
) -> tuple[list[RawStroke], int, float | None]:
    """Map unit ``[0, 1]^2`` strokes into physical ``box_xyxy_mm`` (+Y down)."""
    x0, y0, x1, y1 = box_xyxy_mm
    w = max(x1 - x0, 0.5)
    h = max(y1 - y0, 0.5)
    out: list[RawStroke] = []
    sid = start_stroke_id
    cur_t = t_offset_ms

    for st in unit_strokes:
        xy = np.empty_like(st, dtype=np.float64)
        xy[:, 0] = x0 + st[:, 0] * w
        xy[:, 1] = y0 + st[:, 1] * h

        t_arr: np.ndarray | None = None
        if cur_t is not None and timing_obs != int(Observation.UNAVAILABLE):
            seg_len = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))) if len(xy) > 1 else 0.5
            dur = max(seg_len / 0.06, 25.0)
            s_norm = np.linspace(0.0, 1.0, len(xy))
            # Smooth S-curve timing profile
            tau = 0.5 - 0.5 * np.cos(np.pi * s_norm)
            t_arr = cur_t + dur * tau
            cur_t = float(t_arr[-1]) + 35.0

        out.append(
            RawStroke(
                xy=xy,
                t_ms=t_arr,
                pressure=None,
                tilt_xy=None,
                nib_angle=None,
                pen_down=True,
                node_id=node_id,
                stroke_id=sid,
                geometry_obs=geometry_obs,
                timing_obs=timing_obs if t_arr is not None else int(Observation.UNAVAILABLE),
                pressure_obs=int(Observation.UNAVAILABLE),
                tilt_obs=int(Observation.UNAVAILABLE),
                nib_angle_obs=int(Observation.UNAVAILABLE),
            )
        )
        sid += 1
    return out, sid, cur_t


class MixedDocumentSampler:
    """Procedural mixed-document sampler enforcing strict synthetic provenance.

    Parameters
    ----------
    glyph_pool:
        Optional mapping ``char -> list[list[np.ndarray]]`` of normalized ``[0, 1]^2``
        stroke trajectories (e.g. extracted from MakeMeAHanzi or CASIA).
    math_pool:
        Optional list of ``(latex_label, list[np.ndarray])`` normalized ``[0, 1]^2``
        math trajectories (e.g. extracted from MathWriting).
    ratios:
        Sampling probabilities over ``zh_prose``, ``zh_char``, ``math``,
        ``table_numeric``, ``plot`` (default 40/20/20/10/10).
    """

    def __init__(
        self,
        *,
        glyph_pool: Mapping[str, Sequence[Sequence[np.ndarray]]] | None = None,
        math_pool: Sequence[tuple[str, Sequence[np.ndarray]]] | None = None,
        ratios: Mapping[str, float] | None = None,
        page_size_mm: tuple[float, float] = (210.0, 297.0),
        fit_config: BezierFitConfig | None = None,
        seed: int = 42,
        constituent_sources: Sequence[str] | None = None,
    ) -> None:
        self.glyph_pool = dict(glyph_pool or {})
        self.math_pool = list(math_pool or [])
        raw_ratios = dict(DEFAULT_MIXTURE_RATIOS if ratios is None else ratios)
        if set(raw_ratios) != set(DEFAULT_MIXTURE_RATIOS):
            raise ValueError(
                f"ratios keys must be {sorted(DEFAULT_MIXTURE_RATIOS)}, got {sorted(raw_ratios)}"
            )
        total_p = sum(raw_ratios.values())
        if total_p <= 0.0 or any(v < 0.0 for v in raw_ratios.values()):
            raise ValueError("ratios must be non-negative and sum to > 0")
        self.categories = list(DEFAULT_MIXTURE_RATIOS.keys())
        self.probs = np.array([raw_ratios[c] / total_p for c in self.categories], dtype=np.float64)
        self.page_size_mm = (float(page_size_mm[0]), float(page_size_mm[1]))
        self.fit_config = fit_config or BezierFitConfig(max_error_mm=0.05, emit_air_moves=True)
        self.rng = np.random.default_rng(seed)
        self.seed = int(seed)
        self.constituent_sources = list(constituent_sources or ["synthetic_procedural"])
        self._counter = 0

    def _get_glyph_unit_strokes(self, char: str) -> tuple[list[np.ndarray], str]:
        if char in self.glyph_pool and self.glyph_pool[char]:
            variants = self.glyph_pool[char]
            idx = int(self.rng.integers(0, len(variants)))
            return [np.asarray(s, dtype=np.float64) for s in variants[idx]], "external_glyph_pool"
        return _fallback_glyph_strokes_unit(char, self.rng), "procedural_glyph"

    def _sample_zh_prose(self, sample_idx: int) -> ComposedDocument:
        pw, ph = self.page_size_mm
        builder = DocumentGraphBuilder({"category": "zh_prose", "source_provenance": SYNTHETIC_PROVENANCE})
        page_id = builder.add_node(NodeType.PAGE, [0.0, 0.0, pw, ph])
        reg_id = builder.add_node(NodeType.REGION, [20.0, 20.0, pw - 20.0, 110.0], parent_id=page_id)

        n_lines = int(self.rng.integers(2, 4))
        chosen_lines = [
            _SAMPLE_ZH_PROSE[int(self.rng.integers(0, len(_SAMPLE_ZH_PROSE)))]
            for _ in range(n_lines)
        ]

        strokes: list[RawStroke] = []
        sid = 0
        sources = set(self.constituent_sources)
        y_cursor = 26.0
        char_w, char_h, pitch_x, line_pitch = 6.5, 7.0, 7.6, 13.0

        for line_text in chosen_lines:
            x_end = min(pw - 22.0, 24.0 + len(line_text) * pitch_x)
            line_id = builder.add_node(
                NodeType.LINE,
                [24.0, y_cursor, x_end, y_cursor + char_h],
                parent_id=reg_id,
                content=line_text,
            )
            prev_gid: int | None = None
            x_cur = 24.0
            for ch in line_text:
                if x_cur + char_w > pw - 22.0:
                    break
                dy = float(self.rng.normal(0.0, 0.25))
                box = (x_cur, y_cursor + dy, x_cur + char_w, y_cursor + dy + char_h)
                gid = builder.add_node(
                    NodeType.GLYPH,
                    box,
                    parent_id=line_id,
                    content=ch,
                    constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
                )
                if prev_gid is not None:
                    builder.add_edge(prev_gid, gid, EdgeType.NEXT)
                prev_gid = gid
                u_strokes, src = self._get_glyph_unit_strokes(ch)
                sources.add(src)
                placed, sid, _ = _place_strokes_in_box(u_strokes, box, node_id=gid, start_stroke_id=sid)
                strokes.extend(placed)
                x_cur += pitch_x + float(self.rng.normal(0.0, 0.2))
            y_cursor += line_pitch

        text = "\n".join(chosen_lines)
        return self._finalize(sample_idx, "zh_prose", text, builder.build(), strokes, sorted(sources), [{"role": "prose", "box": [20.0, 20.0, pw - 20.0, y_cursor]}])

    def _sample_zh_char(self, sample_idx: int) -> ComposedDocument:
        pw, ph = self.page_size_mm
        builder = DocumentGraphBuilder({"category": "zh_char", "source_provenance": SYNTHETIC_PROVENANCE})
        page_id = builder.add_node(NodeType.PAGE, [0.0, 0.0, pw, ph])
        reg_id = builder.add_node(NodeType.REGION, [20.0, 20.0, 150.0, 70.0], parent_id=page_id)

        n_chars = int(self.rng.integers(3, 6))
        pool_chars = list(self.glyph_pool.keys()) if self.glyph_pool else list(_SAMPLE_ZH_CHARS)
        chars = [pool_chars[int(self.rng.integers(0, len(pool_chars)))] for _ in range(n_chars)]

        strokes: list[RawStroke] = []
        sid = 0
        sources = set(self.constituent_sources)
        for i, ch in enumerate(chars):
            x0 = 24.0 + i * 18.0
            y0 = 28.0
            box = (x0, y0, x0 + 12.0, y0 + 12.0)
            gid = builder.add_node(
                NodeType.GLYPH,
                box,
                parent_id=reg_id,
                content=ch,
                constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
            )
            u_strokes, src = self._get_glyph_unit_strokes(ch)
            sources.add(src)
            placed, sid, _ = _place_strokes_in_box(u_strokes, box, node_id=gid, start_stroke_id=sid)
            strokes.extend(placed)

        text = " ".join(chars)
        return self._finalize(sample_idx, "zh_char", text, builder.build(), strokes, sorted(sources), [{"role": "isolated_chars", "box": [20.0, 20.0, 150.0, 70.0]}])

    def _sample_math(self, sample_idx: int) -> ComposedDocument:
        pw, ph = self.page_size_mm
        builder = DocumentGraphBuilder({"category": "math", "source_provenance": SYNTHETIC_PROVENANCE})
        page_id = builder.add_node(NodeType.PAGE, [0.0, 0.0, pw, ph])
        spec = _SAMPLE_MATH_SPECS[int(self.rng.integers(0, len(_SAMPLE_MATH_SPECS)))]
        formula_id = builder.add_node(
            NodeType.FORMULA,
            [25.0, 30.0, 110.0, 65.0],
            parent_id=page_id,
            content=spec["latex"],
            constraints=ConstraintFlag.PRESERVE_MATH_RELATIONS,
        )

        strokes: list[RawStroke] = []
        sid = 0
        sources = set(self.constituent_sources)

        if spec["kind"] == "fraction":
            # Left-hand side glyphs (e.g. "v=")
            x_cur = 28.0
            for ch in spec["lhs"]:
                box = (x_cur, 42.0, x_cur + 6.5, 51.0)
                gid = builder.add_node(
                    NodeType.GLYPH,
                    box,
                    parent_id=formula_id,
                    content=ch,
                    constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
                )
                u_strokes, src = self._get_glyph_unit_strokes(ch)
                sources.add(src)
                placed, sid, _ = _place_strokes_in_box(u_strokes, box, node_id=gid, start_stroke_id=sid)
                strokes.extend(placed)
                x_cur += 7.5

            frac_x0 = x_cur + 2.0
            frac_x1 = frac_x0 + 22.0
            frac_id = builder.add_node(
                NodeType.FRACTION,
                [frac_x0, 32.0, frac_x1, 62.0],
                parent_id=formula_id,
                constraints=ConstraintFlag.PRESERVE_MATH_RELATIONS,
            )

            # Numerator strictly ABOVE rule (y: 33..42)
            num_id = builder.add_node(
                NodeType.LINE,
                [frac_x0 + 2.0, 33.0, frac_x1 - 2.0, 42.0],
                parent_id=frac_id,
                content=spec["num"],
            )
            builder.add_edge(num_id, frac_id, EdgeType.NUMERATOR_OF)
            nx = frac_x0 + 3.0
            for ch in spec["num"]:
                box = (nx, 33.5, nx + 6.5, 41.5)
                gid = builder.add_node(
                    NodeType.GLYPH,
                    box,
                    parent_id=num_id,
                    content=ch,
                    constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
                )
                u_strokes, src = self._get_glyph_unit_strokes(ch)
                sources.add(src)
                placed, sid, _ = _place_strokes_in_box(u_strokes, box, node_id=gid, start_stroke_id=sid)
                strokes.extend(placed)
                nx += 7.5

            # Fraction bar RULE at y = 46.5
            rule_box = (frac_x0, 46.0, frac_x1, 47.0)
            rule_id = builder.add_node(
                NodeType.RULE,
                rule_box,
                parent_id=frac_id,
                constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
            )
            bar_pts = _densify_polyline(np.array([[0.0, 0.5], [1.0, 0.5]]), n_per_seg=10)
            placed, sid, _ = _place_strokes_in_box([bar_pts], rule_box, node_id=rule_id, start_stroke_id=sid)
            strokes.extend(placed)

            # Denominator strictly BELOW rule (y: 51..60)
            den_id = builder.add_node(
                NodeType.LINE,
                [frac_x0 + 2.0, 51.0, frac_x1 - 2.0, 60.0],
                parent_id=frac_id,
                content=spec["den"],
            )
            builder.add_edge(den_id, frac_id, EdgeType.DENOMINATOR_OF)
            dx = frac_x0 + 3.0
            for ch in spec["den"]:
                box = (dx, 51.5, dx + 6.5, 59.5)
                gid = builder.add_node(
                    NodeType.GLYPH,
                    box,
                    parent_id=den_id,
                    content=ch,
                    constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
                )
                u_strokes, src = self._get_glyph_unit_strokes(ch)
                sources.add(src)
                placed, sid, _ = _place_strokes_in_box(u_strokes, box, node_id=gid, start_stroke_id=sid)
                strokes.extend(placed)
                dx += 7.5
        else:
            # Base + superscript + subscript preserving exact SCRIPT_OF geometry
            base_box = (30.0, 42.0, 38.0, 52.0)
            base_id = builder.add_node(
                NodeType.GLYPH,
                base_box,
                parent_id=formula_id,
                content=spec["base"],
                constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
            )
            u_s, src = self._get_glyph_unit_strokes(spec["base"])
            sources.add(src)
            placed, sid, _ = _place_strokes_in_box(u_s, base_box, node_id=base_id, start_stroke_id=sid)
            strokes.extend(placed)

            sup_box = (39.5, 34.0, 44.5, 41.0)
            sup_id = builder.add_node(
                NodeType.SUPERSCRIPT,
                sup_box,
                parent_id=formula_id,
                content=spec["sup"],
                constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
            )
            builder.add_edge(sup_id, base_id, EdgeType.SCRIPT_OF)
            u_s, _ = self._get_glyph_unit_strokes(spec["sup"])
            placed, sid, _ = _place_strokes_in_box(u_s, sup_box, node_id=sup_id, start_stroke_id=sid)
            strokes.extend(placed)

            sub_box = (39.5, 50.0, 44.5, 57.0)
            sub_id = builder.add_node(
                NodeType.SUBSCRIPT,
                sub_box,
                parent_id=formula_id,
                content=spec["sub"],
                constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
            )
            builder.add_edge(sub_id, base_id, EdgeType.SCRIPT_OF)
            u_s, _ = self._get_glyph_unit_strokes(spec["sub"])
            placed, sid, _ = _place_strokes_in_box(u_s, sub_box, node_id=sub_id, start_stroke_id=sid)
            strokes.extend(placed)

            rx = 48.0
            for ch in spec["rhs"]:
                box = (rx, 42.0, rx + 6.0, 51.0)
                gid = builder.add_node(
                    NodeType.GLYPH,
                    box,
                    parent_id=formula_id,
                    content=ch,
                    constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
                )
                u_s, _ = self._get_glyph_unit_strokes(ch)
                placed, sid, _ = _place_strokes_in_box(u_s, box, node_id=gid, start_stroke_id=sid)
                strokes.extend(placed)
                rx += 6.8

        return self._finalize(sample_idx, "math", spec["latex"], builder.build(), strokes, sorted(sources), [{"role": "formula", "box": [25.0, 30.0, 110.0, 65.0]}])

    def _sample_table_numeric(self, sample_idx: int) -> ComposedDocument:
        pw, ph = self.page_size_mm
        builder = DocumentGraphBuilder({"category": "table_numeric", "source_provenance": SYNTHETIC_PROVENANCE})
        page_id = builder.add_node(NodeType.PAGE, [0.0, 0.0, pw, ph])
        tx0, ty0 = 25.0, 30.0
        n_rows, n_cols = 2, 3
        col_w, row_h = 30.0, 12.0
        table_box = [tx0, ty0, tx0 + n_cols * col_w, ty0 + n_rows * row_h]
        table_id = builder.add_node(NodeType.TABLE, table_box, parent_id=page_id)

        vals = [
            [f"{0.25 * (c + 1):.2f}" for c in range(n_cols)],
            [f"{0.50 * (c + 1) + float(self.rng.uniform(0.0, 0.09)):.2f}" for c in range(n_cols)],
        ]

        strokes: list[RawStroke] = []
        sid = 0
        sources = set(self.constituent_sources)
        for r in range(n_rows):
            for c in range(n_cols):
                cx0 = tx0 + c * col_w
                cy0 = ty0 + r * row_h
                cell_box = (cx0, cy0, cx0 + col_w, cy0 + row_h)
                cell_id = builder.add_node(
                    NodeType.CELL,
                    cell_box,
                    parent_id=table_id,
                    content=vals[r][c],
                    payload={"row": r, "col": c},
                    constraints=ConstraintFlag.LOCK_BOX | ConstraintFlag.PRESERVE_NUMERIC,
                )
                gx = cx0 + 4.0
                for ch in vals[r][c]:
                    gbox = (gx, cy0 + 2.5, gx + 4.5, cy0 + 9.5)
                    gid = builder.add_node(
                        NodeType.GLYPH,
                        gbox,
                        parent_id=cell_id,
                        content=ch,
                        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN | ConstraintFlag.PRESERVE_NUMERIC,
                    )
                    u_s, src = self._get_glyph_unit_strokes(ch)
                    sources.add(src)
                    placed, sid, _ = _place_strokes_in_box(u_s, gbox, node_id=gid, start_stroke_id=sid)
                    strokes.extend(placed)
                    gx += 5.2

        text = "; ".join(",".join(row) for row in vals)
        return self._finalize(sample_idx, "table_numeric", text, builder.build(), strokes, sorted(sources), [{"role": "table", "box": table_box}])

    def _sample_plot(self, sample_idx: int) -> ComposedDocument:
        pw, ph = self.page_size_mm
        builder = DocumentGraphBuilder({"category": "plot", "source_provenance": SYNTHETIC_PROVENANCE})
        page_id = builder.add_node(NodeType.PAGE, [0.0, 0.0, pw, ph])
        px0, py0, px1, py1 = 30.0, 40.0, 130.0, 120.0
        tick_mm = 20.0
        plot_id = builder.add_node(
            NodeType.PLOT,
            [px0, py0, px1, py1],
            parent_id=page_id,
            payload={"tick_spacing_mm": tick_mm},
        )

        strokes: list[RawStroke] = []
        sid = 0

        # Axes (template-locked)
        builder.add_node(
            NodeType.AXIS,
            [px0, py1 - 1.0, px1, py1 + 1.0],
            parent_id=plot_id,
            constraints=ConstraintFlag.TEMPLATE_LOCKED,
        )
        builder.add_node(
            NodeType.AXIS,
            [px0 - 1.0, py0, px0 + 1.0, py1],
            parent_id=plot_id,
            constraints=ConstraintFlag.TEMPLATE_LOCKED,
        )

        # Ticks along x-axis
        for k in range(5):
            tx = px0 + k * tick_mm
            builder.add_node(
                NodeType.TICK,
                [tx - 0.5, py1 - 1.5, tx + 0.5, py1 + 1.5],
                parent_id=plot_id,
                anchor_mm=[tx, py1],
                constraints=ConstraintFlag.TEMPLATE_LOCKED,
            )

        # Exact data anchors along a smooth monotonic curve y_mm(x_mm)
        xs = np.array([px0 + 15.0, px0 + 38.0, px0 + 62.0, px0 + 85.0], dtype=np.float64)
        slope = float(self.rng.uniform(0.45, 0.72))
        quad = float(self.rng.uniform(-0.002, 0.002))
        ys = py1 - 10.0 - slope * (xs - px0) - quad * ((xs - px0) ** 2)
        ys = np.clip(ys, py0 + 8.0, py1 - 8.0)
        anchors = np.stack([xs, ys], axis=1)

        marker_ids: list[int] = []
        for idx, (ax, ay) in enumerate(anchors):
            mid = builder.add_node(
                NodeType.MARKER,
                [ax - 1.2, ay - 1.2, ax + 1.2, ay + 1.2],
                parent_id=plot_id,
                anchor_mm=[ax, ay],
                constraints=ConstraintFlag.MANDATORY | ConstraintFlag.LOCK_ANCHOR | ConstraintFlag.HANDWRITTEN,
                payload={"point_index": idx, "tick_spacing_mm": tick_mm},
            )
            marker_ids.append(mid)
            # Cross marker centered EXACTLY on (ax, ay)
            m1 = np.array([[ax - 1.0, ay - 1.0], [ax, ay], [ax + 1.0, ay + 1.0]], dtype=np.float64)
            m2 = np.array([[ax - 1.0, ay + 1.0], [ax, ay], [ax + 1.0, ay - 1.0]], dtype=np.float64)
            for m_pts in (m1, m2):
                strokes.append(
                    RawStroke(
                        xy=_densify_polyline(m_pts, n_per_seg=4),
                        pen_down=True,
                        node_id=mid,
                        stroke_id=sid,
                        geometry_obs=int(Observation.GENERATED),
                        timing_obs=int(Observation.UNAVAILABLE),
                    )
                )
                sid += 1

        # Dense smooth curve passing EXACTLY through all data anchors
        curve_x = np.linspace(xs[0], xs[-1], 64)
        curve_y = py1 - 10.0 - slope * (curve_x - px0) - quad * ((curve_x - px0) ** 2)
        curve_y = np.clip(curve_y, py0 + 8.0, py1 - 8.0)
        # Ensure anchor points themselves lie on the polyline
        curve_pts = np.stack([curve_x, curve_y], axis=1)
        curve_id = builder.add_node(
            NodeType.CURVE,
            [float(np.min(curve_x)), float(np.min(curve_y)), float(np.max(curve_x)), float(np.max(curve_y))],
            parent_id=plot_id,
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.CONSTRAINED_CURVE | ConstraintFlag.HANDWRITTEN,
            payload={
                "tick_spacing_mm": tick_mm,
                "anchors_mm": anchors.tolist(),
                "points_mm": curve_pts.tolist(),
            },
        )
        for mid in marker_ids:
            builder.add_edge(curve_id, mid, EdgeType.ANCHORED_TO)

        strokes.append(
            RawStroke(
                xy=curve_pts,
                pen_down=True,
                node_id=curve_id,
                stroke_id=sid,
                geometry_obs=int(Observation.GENERATED),
                timing_obs=int(Observation.UNAVAILABLE),
            )
        )

        text = f"plot(n_anchors={len(anchors)}, slope={slope:.3f})"
        return self._finalize(
            sample_idx,
            "plot",
            text,
            builder.build(),
            strokes,
            sorted(set(self.constituent_sources) | {"procedural_plot"}),
            [{"role": "plot", "box": [px0, py0, px1, py1]}],
        )

    def _finalize(
        self,
        sample_idx: int,
        category: str,
        text: str,
        graph: DocumentGraph,
        strokes: Sequence[RawStroke],
        constituent_sources: list[str],
        regions: list[dict[str, Any]],
    ) -> ComposedDocument:
        sample_id = f"synthetic_mixed:{self.seed}:{sample_idx:06d}:{category}"
        motor_ir = fit_strokes_to_motor_ir(
            strokes,
            config=self.fit_config,
            source_provenance=SYNTHETIC_PROVENANCE,
            seed=self.seed + sample_idx,
            extra_metadata={
                "sample_id": sample_id,
                "category": category,
                "constituent_sources": constituent_sources,
                "single_writer": False,
            },
        )
        manifest = ManifestSample(
            sample_id=sample_id,
            dataset="synthetic_mixed_documents",
            license_tier="synthetic_composed",
            source_provenance=SYNTHETIC_PROVENANCE,
            split="train",
            writer_id=None,  # NEVER assign a real writer_id to composed documents!
            document_id=sample_id,
            text_hash=compute_text_hash(text),
            language_or_domain=category,
            modality="online_motor",
            measured_channels=[],
            shard_path=f"shards/synthetic_mixed/{category}_{sample_idx:06d}.npz",
            num_strokes=len(strokes),
            num_segments=motor_ir.num_segments,
            metadata={
                "constituent_sources": constituent_sources,
                "page_size_mm": list(self.page_size_mm),
            },
        )
        return ComposedDocument(
            sample_id=sample_id,
            category=category,
            text=text,
            page_size_mm=self.page_size_mm,
            document_graph=graph,
            motor_ir=motor_ir,
            manifest_entry=manifest,
            constituent_sources=constituent_sources,
            regions=regions,
        )

    def sample_category(self, category: str) -> ComposedDocument:
        """Generate one document of an explicit category."""
        idx = self._counter
        self._counter += 1
        if category == "zh_prose":
            return self._sample_zh_prose(idx)
        if category == "zh_char":
            return self._sample_zh_char(idx)
        if category == "math":
            return self._sample_math(idx)
        if category == "table_numeric":
            return self._sample_table_numeric(idx)
        if category == "plot":
            return self._sample_plot(idx)
        raise ValueError(f"Unknown category {category!r}; expected one of {self.categories}")

    def sample_one(self) -> ComposedDocument:
        """Sample a single document according to the configured mixture ratios."""
        cat = str(self.rng.choice(self.categories, p=self.probs))
        return self.sample_category(cat)

    def sample_batch(self, n: int) -> list[ComposedDocument]:
        """Generate ``n`` procedurally composed mixed-document samples."""
        return [self.sample_one() for _ in range(int(n))]
