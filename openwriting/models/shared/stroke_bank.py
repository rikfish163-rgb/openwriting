"""Structural Variant Stroke Bank V_c = {G_{c,1}, ..., G_{c,K}}.

Provides multi-variant cubic Bézier stroke prototypes in normalized [0, 1]^2
glyph coordinates (top-left origin, +Y down) AND procedural mm-space strokes
for scientific tables, math structures, plots, and explicit cross-out
corrections.

Supports:
1. Built-in legible multi-stroke prototypes for Chinese lab-report vocabulary,
   common CJK characters, deterministic structural CJK fallback, digits 0-9,
   Latin a-z / A-Z, punctuation, Greek & math symbols.
2. External MakeMeAHanzi (`graphics.txt` JSONL) ingestion.
3. External aligned real-trajectory cluster registration per character.
4. Procedural table rules, fraction bars, radical signs, plot axes/ticks/
   markers/constrained data curves, and explicit CROSS_OUT correction strokes.
5. Automatic mapping of every stroke to one of the 96 gesture families in the
   Personal Motor Dictionary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from openwriting.contracts.motor_ir import Operation
from openwriting.contracts.writer_posterior import NUM_GESTURE_FAMILIES

OP_CONTACT = int(Operation.CONTACT)
OP_DRAW = int(Operation.DRAW)
OP_LIFT = int(Operation.LIFT)
OP_AIR_MOVE = int(Operation.AIR_MOVE)
OP_DOT = int(Operation.DOT)
OP_RETRACE = int(Operation.RETRACE)
OP_CROSS_OUT = int(Operation.CROSS_OUT)


@dataclass
class StrokePrototype:
    """Single structural variant G_{c,k} for a glyph or structural node."""

    bezier: np.ndarray  # float32 [S, 4, 2] in [0, 1]^2 (or mm if is_mm_space=True)
    operation: np.ndarray  # uint8 [S]
    stroke_id: np.ndarray  # int32 [S]
    component_id: np.ndarray  # int32 [S]
    gesture_family: np.ndarray  # int32 [S] in [0, 95]
    variant_id: int = 0
    is_mm_space: bool = False
    anchor_indices: List[Tuple[int, int, Tuple[float, float]]] = field(default_factory=list)


def _line_to_bezier(p0: Tuple[float, float], p1: Tuple[float, float]) -> np.ndarray:
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    return np.stack([a, a + (b - a) / 3.0, a + 2.0 * (b - a) / 3.0, b], axis=0)


def _quad_to_cubic(
    p0: Tuple[float, float], p1: Tuple[float, float], p2: Tuple[float, float]
) -> np.ndarray:
    a = np.array(p0, dtype=np.float32)
    b = np.array(p1, dtype=np.float32)
    c = np.array(p2, dtype=np.float32)
    c1 = a + (2.0 / 3.0) * (b - a)
    c2 = c + (2.0 / 3.0) * (b - c)
    return np.stack([a, c1, c2, c], axis=0)


def _polyline_to_beziers(pts: Sequence[Tuple[float, float]]) -> List[np.ndarray]:
    """Convert a 2D polyline into smooth cubic Bézier segments."""
    arr = np.asarray(pts, dtype=np.float32)
    if len(arr) < 2:
        p = arr[0] if len(arr) == 1 else np.array([0.5, 0.5], dtype=np.float32)
        return [_line_to_bezier((float(p[0]), float(p[1])), (float(p[0]) + 0.04, float(p[1]) + 0.04))]
    if len(arr) == 2:
        return [_line_to_bezier(tuple(arr[0]), tuple(arr[1]))]
    if len(arr) == 3:
        return [_quad_to_cubic(tuple(arr[0]), tuple(arr[1]), tuple(arr[2]))]

    # Catmull-Rom to cubic Bézier for >= 4 points so curves pass cleanly through every knot
    segs: List[np.ndarray] = []
    n = len(arr)
    for i in range(n - 1):
        p0 = arr[max(i - 1, 0)]
        p1 = arr[i]
        p2 = arr[i + 1]
        p3 = arr[min(i + 2, n - 1)]
        c1 = p1 + (p2 - p0) / 6.0
        c2 = p2 - (p3 - p1) / 6.0
        segs.append(np.stack([p1, c1, c2, p2], axis=0).astype(np.float32))
    return segs


def _arc_beziers(
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    start_deg: float,
    end_deg: float,
    n_segs: int = 4,
) -> List[np.ndarray]:
    angles = np.linspace(math.radians(start_deg), math.radians(end_deg), n_segs + 1)
    segs: List[np.ndarray] = []
    for i in range(n_segs):
        a0, a1 = float(angles[i]), float(angles[i + 1])
        da = a1 - a0
        alpha = (4.0 / 3.0) * math.tan(da / 4.0)
        p0 = np.array([cx + rx * math.cos(a0), cy + ry * math.sin(a0)], dtype=np.float32)
        p3 = np.array([cx + rx * math.cos(a1), cy + ry * math.sin(a1)], dtype=np.float32)
        t0 = np.array([-rx * math.sin(a0), ry * math.cos(a0)], dtype=np.float32)
        t1 = np.array([-rx * math.sin(a1), ry * math.cos(a1)], dtype=np.float32)
        segs.append(np.stack([p0, p0 + alpha * t0, p3 - alpha * t1, p3], axis=0))
    return segs


def classify_gesture_family(bezier: np.ndarray) -> int:
    """Map a single cubic Bézier segment [4, 2] into one of 96 gesture families.

    Combines quantized primary direction (8 bins), curvature sign/magnitude
    (3 bins), relative length (2 bins), and vertical zone (2 bins):
    8 * 3 * 2 * 2 = 96 families.
    """
    p0, p1, p2, p3 = bezier[0], bezier[1], bezier[2], bezier[3]
    chord = p3 - p0
    length = float(np.linalg.norm(chord))
    if length < 1e-4:
        return 0
    angle = math.atan2(float(chord[1]), float(chord[0]))  # [-pi, pi]
    dir_bin = int(((angle + math.pi) / (2.0 * math.pi)) * 8.0) % 8

    # Signed deviation of interior control points from chord
    unit = chord / length
    normal = np.array([-unit[1], unit[0]], dtype=np.float32)
    mid_dev = float(0.5 * (np.dot(p1 - p0, normal) + np.dot(p2 - p0, normal))) / (length + 1e-3)
    if mid_dev < -0.10:
        curv_bin = 0
    elif mid_dev > 0.10:
        curv_bin = 2
    else:
        curv_bin = 1

    len_bin = 1 if length > 0.35 else 0
    zone_bin = 1 if float(0.5 * (p0[1] + p3[1])) > 0.5 else 0
    fid = ((dir_bin * 3 + curv_bin) * 2 + len_bin) * 2 + zone_bin
    return int(fid % NUM_GESTURE_FAMILIES)


def _pack_strokes(
    stroke_list: Sequence[Tuple[List[np.ndarray], int, int]],
    variant_id: int = 0,
    is_mm_space: bool = False,
    anchor_indices: Optional[List[Tuple[int, int, Tuple[float, float]]]] = None,
) -> StrokePrototype:
    """Pack a list of (segments, op, component_id) into a StrokePrototype."""
    all_bez: List[np.ndarray] = []
    all_op: List[int] = []
    all_sid: List[int] = []
    all_cid: List[int] = []
    all_gf: List[int] = []

    for s_idx, (segs, op, comp_id) in enumerate(stroke_list):
        for seg in segs:
            seg32 = np.asarray(seg, dtype=np.float32).reshape(4, 2)
            all_bez.append(seg32)
            all_op.append(op)
            all_sid.append(s_idx)
            all_cid.append(comp_id)
            all_gf.append(classify_gesture_family(seg32))

    if not all_bez:
        fallback = _line_to_bezier((0.2, 0.5), (0.8, 0.5))
        all_bez = [fallback]
        all_op = [OP_DRAW]
        all_sid = [0]
        all_cid = [0]
        all_gf = [classify_gesture_family(fallback)]

    return StrokePrototype(
        bezier=np.stack(all_bez, axis=0).astype(np.float32),
        operation=np.asarray(all_op, dtype=np.uint8),
        stroke_id=np.asarray(all_sid, dtype=np.int32),
        component_id=np.asarray(all_cid, dtype=np.int32),
        gesture_family=np.asarray(all_gf, dtype=np.int32),
        variant_id=variant_id,
        is_mm_space=is_mm_space,
        anchor_indices=list(anchor_indices or []),
    )


def _build_builtin_glyph_strokes() -> Dict[str, List[List[Tuple[float, float]]]]:
    """Canonical multi-stroke polylines in [0, 1]^2 for ASCII, digits, Greek, math, and key CJK."""
    g: Dict[str, List[List[Tuple[float, float]]]] = {}

    # Digits 0-9
    g["0"] = [[(0.50, 0.12), (0.22, 0.25), (0.18, 0.55), (0.28, 0.85), (0.52, 0.90), (0.78, 0.78), (0.82, 0.45), (0.72, 0.18), (0.50, 0.12)]]
    g["1"] = [[(0.32, 0.28), (0.52, 0.12), (0.52, 0.88)], [(0.30, 0.88), (0.74, 0.88)]]
    g["2"] = [[(0.22, 0.30), (0.35, 0.14), (0.65, 0.14), (0.78, 0.30), (0.68, 0.52), (0.22, 0.88), (0.82, 0.88)]]
    g["3"] = [[(0.24, 0.22), (0.55, 0.12), (0.76, 0.26), (0.62, 0.46), (0.44, 0.48), (0.70, 0.54), (0.78, 0.74), (0.56, 0.90), (0.22, 0.82)]]
    g["4"] = [[(0.64, 0.12), (0.20, 0.62), (0.84, 0.62)], [(0.64, 0.14), (0.64, 0.90)]]
    g["5"] = [[(0.76, 0.14), (0.28, 0.14), (0.24, 0.48), (0.56, 0.44), (0.78, 0.60), (0.74, 0.82), (0.46, 0.90), (0.22, 0.82)]]
    g["6"] = [[(0.72, 0.16), (0.44, 0.18), (0.22, 0.48), (0.22, 0.76), (0.48, 0.90), (0.76, 0.78), (0.74, 0.56), (0.48, 0.48), (0.24, 0.60)]]
    g["7"] = [[(0.20, 0.16), (0.80, 0.16), (0.42, 0.90)]]
    g["8"] = [[(0.50, 0.48), (0.26, 0.34), (0.32, 0.14), (0.68, 0.14), (0.74, 0.34), (0.50, 0.48), (0.22, 0.66), (0.30, 0.88), (0.70, 0.88), (0.78, 0.66), (0.50, 0.48)]]
    g["9"] = [[(0.76, 0.34), (0.60, 0.14), (0.32, 0.18), (0.22, 0.38), (0.42, 0.54), (0.74, 0.44), (0.76, 0.34), (0.66, 0.72), (0.46, 0.90), (0.24, 0.86)]]

    # Common lowercase & uppercase Latin + physics symbols
    g["a"] = [[(0.70, 0.44), (0.48, 0.36), (0.24, 0.52), (0.26, 0.80), (0.52, 0.88), (0.72, 0.70)], [(0.72, 0.40), (0.72, 0.88)]]
    g["b"] = [[(0.24, 0.12), (0.24, 0.88)], [(0.24, 0.52), (0.54, 0.40), (0.76, 0.58), (0.68, 0.84), (0.36, 0.88), (0.24, 0.78)]]
    g["c"] = [[(0.74, 0.44), (0.48, 0.36), (0.24, 0.56), (0.28, 0.82), (0.54, 0.88), (0.76, 0.78)]]
    g["d"] = [[(0.72, 0.48), (0.44, 0.38), (0.22, 0.58), (0.28, 0.84), (0.56, 0.88), (0.72, 0.74)], [(0.72, 0.12), (0.72, 0.88)]]
    g["e"] = [[(0.24, 0.62), (0.76, 0.60), (0.70, 0.40), (0.42, 0.38), (0.22, 0.58), (0.28, 0.84), (0.58, 0.88), (0.76, 0.80)]]
    g["f"] = [[(0.72, 0.16), (0.52, 0.12), (0.42, 0.28), (0.42, 0.88)], [(0.24, 0.46), (0.68, 0.46)]]
    g["g"] = [[(0.72, 0.44), (0.46, 0.36), (0.24, 0.54), (0.30, 0.78), (0.58, 0.80), (0.72, 0.64)], [(0.72, 0.40), (0.72, 0.90), (0.50, 0.98), (0.26, 0.92)]]
    g["h"] = [[(0.24, 0.12), (0.24, 0.88)], [(0.24, 0.56), (0.46, 0.40), (0.72, 0.48), (0.74, 0.88)]]
    g["i"] = [[(0.50, 0.42), (0.50, 0.88)], [(0.48, 0.20), (0.52, 0.24)]]
    g["j"] = [[(0.56, 0.42), (0.56, 0.88), (0.42, 0.96), (0.26, 0.90)], [(0.54, 0.20), (0.58, 0.24)]]
    g["k"] = [[(0.24, 0.12), (0.24, 0.88)], [(0.74, 0.40), (0.26, 0.64)], [(0.42, 0.56), (0.76, 0.88)]]
    g["l"] = [[(0.48, 0.12), (0.48, 0.86), (0.60, 0.88)]]
    g["m"] = [[(0.14, 0.42), (0.14, 0.88)], [(0.14, 0.54), (0.34, 0.40), (0.50, 0.52), (0.50, 0.88)], [(0.50, 0.54), (0.70, 0.40), (0.86, 0.52), (0.86, 0.88)]]
    g["n"] = [[(0.24, 0.42), (0.24, 0.88)], [(0.24, 0.54), (0.48, 0.40), (0.74, 0.50), (0.76, 0.88)]]
    g["o"] = [[(0.50, 0.38), (0.24, 0.50), (0.24, 0.78), (0.50, 0.88), (0.76, 0.78), (0.76, 0.50), (0.50, 0.38)]]
    g["p"] = [[(0.24, 0.40), (0.24, 0.96)], [(0.24, 0.50), (0.54, 0.38), (0.76, 0.54), (0.70, 0.80), (0.36, 0.84), (0.24, 0.76)]]
    g["q"] = [[(0.74, 0.48), (0.48, 0.38), (0.24, 0.54), (0.30, 0.80), (0.60, 0.82), (0.74, 0.72)], [(0.74, 0.40), (0.74, 0.96)]]
    g["r"] = [[(0.28, 0.42), (0.28, 0.88)], [(0.28, 0.56), (0.50, 0.40), (0.74, 0.44)]]
    g["s"] = [[(0.74, 0.44), (0.50, 0.36), (0.26, 0.46), (0.34, 0.60), (0.66, 0.66), (0.74, 0.80), (0.48, 0.88), (0.24, 0.82)]]
    g["t"] = [[(0.46, 0.16), (0.46, 0.82), (0.60, 0.88), (0.74, 0.84)], [(0.26, 0.42), (0.70, 0.42)]]
    g["u"] = [[(0.24, 0.42), (0.26, 0.78), (0.46, 0.88), (0.70, 0.74)], [(0.72, 0.42), (0.74, 0.88)]]
    g["v"] = [[(0.20, 0.42), (0.48, 0.88), (0.80, 0.42)]]
    g["w"] = [[(0.14, 0.42), (0.32, 0.88), (0.50, 0.56), (0.68, 0.88), (0.86, 0.42)]]
    g["x"] = [[(0.22, 0.42), (0.78, 0.88)], [(0.78, 0.42), (0.22, 0.88)]]
    g["y"] = [[(0.22, 0.42), (0.50, 0.78)], [(0.78, 0.42), (0.36, 0.96)]]
    g["z"] = [[(0.22, 0.44), (0.76, 0.44), (0.22, 0.88), (0.78, 0.88)]]

    # Uppercase Latin (common physics variables + general fallback)
    g["A"] = [[(0.50, 0.12), (0.18, 0.88)], [(0.50, 0.12), (0.82, 0.88)], [(0.30, 0.62), (0.70, 0.62)]]
    g["B"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.64, 0.16), (0.72, 0.34), (0.56, 0.48), (0.24, 0.48), (0.68, 0.54), (0.78, 0.72), (0.60, 0.88), (0.24, 0.88)]]
    g["C"] = [[(0.78, 0.24), (0.50, 0.12), (0.22, 0.34), (0.20, 0.66), (0.46, 0.88), (0.78, 0.78)]]
    g["D"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.62, 0.18), (0.80, 0.50), (0.62, 0.84), (0.24, 0.88)]]
    g["E"] = [[(0.26, 0.14), (0.26, 0.88)], [(0.26, 0.14), (0.76, 0.14)], [(0.26, 0.50), (0.66, 0.50)], [(0.26, 0.88), (0.78, 0.88)]]
    g["F"] = [[(0.26, 0.14), (0.26, 0.88)], [(0.26, 0.14), (0.76, 0.14)], [(0.26, 0.50), (0.66, 0.50)]]
    g["G"] = [[(0.76, 0.24), (0.48, 0.12), (0.22, 0.36), (0.24, 0.72), (0.52, 0.88), (0.78, 0.76), (0.78, 0.54), (0.52, 0.54)]]
    g["H"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.76, 0.14), (0.76, 0.88)], [(0.24, 0.50), (0.76, 0.50)]]
    g["I"] = [[(0.32, 0.14), (0.68, 0.14)], [(0.50, 0.14), (0.50, 0.88)], [(0.32, 0.88), (0.68, 0.88)]]
    g["L"] = [[(0.26, 0.14), (0.26, 0.88), (0.78, 0.88)]]
    g["M"] = [[(0.16, 0.88), (0.20, 0.14), (0.50, 0.62), (0.80, 0.14), (0.84, 0.88)]]
    g["N"] = [[(0.22, 0.88), (0.22, 0.14), (0.78, 0.88), (0.78, 0.14)]]
    g["O"] = g["0"]
    g["P"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.68, 0.18), (0.76, 0.38), (0.60, 0.54), (0.24, 0.54)]]
    g["R"] = [[(0.24, 0.14), (0.24, 0.88)], [(0.24, 0.14), (0.68, 0.18), (0.74, 0.38), (0.56, 0.52), (0.24, 0.52)], [(0.48, 0.52), (0.78, 0.88)]]
    g["S"] = [[(0.74, 0.24), (0.48, 0.12), (0.24, 0.26), (0.34, 0.46), (0.68, 0.56), (0.76, 0.76), (0.48, 0.88), (0.22, 0.78)]]
    g["T"] = [[(0.18, 0.16), (0.82, 0.16)], [(0.50, 0.16), (0.50, 0.88)]]
    g["U"] = [[(0.22, 0.14), (0.24, 0.74), (0.50, 0.88), (0.76, 0.74), (0.78, 0.14)]]
    g["V"] = [[(0.20, 0.14), (0.50, 0.88), (0.80, 0.14)]]
    g["W"] = [[(0.14, 0.14), (0.32, 0.88), (0.50, 0.42), (0.68, 0.88), (0.86, 0.14)]]
    g["X"] = [[(0.20, 0.14), (0.80, 0.88)], [(0.80, 0.14), (0.20, 0.88)]]
    g["Y"] = [[(0.20, 0.14), (0.50, 0.52)], [(0.80, 0.14), (0.50, 0.52), (0.50, 0.88)]]
    g["Z"] = [[(0.20, 0.16), (0.80, 0.16), (0.20, 0.88), (0.80, 0.88)]]

    # Punctuation, operators, Greek & math symbols
    g["."] = [[(0.46, 0.82), (0.54, 0.86)]]
    g[","] = [[(0.52, 0.78), (0.44, 0.94)]]
    g[":"] = [[(0.48, 0.34), (0.52, 0.38)], [(0.48, 0.74), (0.52, 0.78)]]
    g["："] = g[":"]
    g["；"] = [[(0.48, 0.34), (0.52, 0.38)], [(0.52, 0.72), (0.44, 0.90)]]
    g[";"] = g["；"]
    g["，"] = g[","]
    g["。"] = [[(0.32, 0.76), (0.24, 0.84), (0.34, 0.90), (0.42, 0.82), (0.32, 0.76)]]
    g["("] = [[(0.64, 0.12), (0.38, 0.38), (0.38, 0.64), (0.64, 0.90)]]
    g[")"] = [[(0.36, 0.12), (0.62, 0.38), (0.62, 0.64), (0.36, 0.90)]]
    g["（"] = g["("]
    g["）"] = g[")"]
    g["["] = [[(0.66, 0.12), (0.34, 0.12), (0.34, 0.88), (0.66, 0.88)]]
    g["]"] = [[(0.34, 0.12), (0.66, 0.12), (0.66, 0.88), (0.34, 0.88)]]
    g["+"] = [[(0.20, 0.52), (0.80, 0.52)], [(0.50, 0.22), (0.50, 0.82)]]
    g["-"] = [[(0.20, 0.52), (0.80, 0.52)]]
    g["−"] = g["-"]
    g["="] = [[(0.18, 0.40), (0.82, 0.40)], [(0.18, 0.64), (0.82, 0.64)]]
    g["/"] = [[(0.74, 0.12), (0.26, 0.90)]]
    g["×"] = [[(0.24, 0.26), (0.76, 0.78)], [(0.76, 0.26), (0.24, 0.78)]]
    g["÷"] = [[(0.20, 0.52), (0.80, 0.52)], [(0.48, 0.28), (0.52, 0.32)], [(0.48, 0.74), (0.52, 0.78)]]
    g["±"] = [[(0.22, 0.42), (0.78, 0.42)], [(0.50, 0.18), (0.50, 0.66)], [(0.22, 0.80), (0.78, 0.80)]]
    g["Δ"] = [[(0.50, 0.14), (0.16, 0.86), (0.84, 0.86), (0.50, 0.14)]]
    g["δ"] = [[(0.64, 0.22), (0.40, 0.14), (0.34, 0.30), (0.64, 0.52), (0.70, 0.76), (0.46, 0.88), (0.24, 0.74), (0.34, 0.50), (0.56, 0.46)]]
    g["α"] = [[(0.76, 0.42), (0.52, 0.76), (0.26, 0.82), (0.18, 0.62), (0.34, 0.40), (0.56, 0.52), (0.76, 0.86)]]
    g["β"] = [[(0.28, 0.92), (0.34, 0.18), (0.62, 0.14), (0.68, 0.34), (0.42, 0.48), (0.72, 0.58), (0.72, 0.80), (0.44, 0.86), (0.32, 0.78)]]
    g["θ"] = [[(0.50, 0.14), (0.24, 0.34), (0.22, 0.72), (0.48, 0.88), (0.76, 0.68), (0.76, 0.30), (0.50, 0.14)], [(0.26, 0.50), (0.74, 0.50)]]
    g["π"] = [[(0.18, 0.40), (0.82, 0.40)], [(0.36, 0.40), (0.32, 0.86)], [(0.64, 0.40), (0.68, 0.86)]]
    g["μ"] = [[(0.24, 0.36), (0.20, 0.94)], [(0.24, 0.66), (0.44, 0.82), (0.68, 0.64)], [(0.68, 0.36), (0.68, 0.82), (0.82, 0.84)]]
    g["Ω"] = [[(0.14, 0.86), (0.38, 0.86), (0.24, 0.56), (0.28, 0.24), (0.50, 0.14), (0.72, 0.24), (0.76, 0.56), (0.62, 0.86), (0.86, 0.86)]]
    g["ω"] = [[(0.16, 0.42), (0.24, 0.84), (0.48, 0.72), (0.50, 0.50), (0.54, 0.76), (0.76, 0.84), (0.84, 0.42)]]
    g["γ"] = [[(0.20, 0.38), (0.50, 0.76)], [(0.80, 0.38), (0.50, 0.76), (0.44, 0.94)]]
    g["λ"] = [[(0.24, 0.16), (0.42, 0.20), (0.76, 0.88)], [(0.52, 0.48), (0.22, 0.88)]]
    g["σ"] = [[(0.84, 0.38), (0.44, 0.38), (0.22, 0.54), (0.24, 0.80), (0.50, 0.86), (0.70, 0.72), (0.66, 0.44), (0.44, 0.38)]]
    g["τ"] = [[(0.18, 0.38), (0.82, 0.38)], [(0.50, 0.38), (0.48, 0.84), (0.64, 0.88)]]
    g["≤"] = [[(0.78, 0.20), (0.22, 0.46), (0.78, 0.70)], [(0.22, 0.84), (0.78, 0.84)]]
    g["≥"] = [[(0.22, 0.20), (0.78, 0.46), (0.22, 0.70)], [(0.22, 0.84), (0.78, 0.84)]]
    g["≈"] = [[(0.16, 0.42), (0.36, 0.32), (0.64, 0.50), (0.84, 0.40)], [(0.16, 0.66), (0.36, 0.56), (0.64, 0.74), (0.84, 0.64)]]
    g["∞"] = [[(0.50, 0.52), (0.28, 0.34), (0.14, 0.52), (0.28, 0.70), (0.50, 0.52), (0.72, 0.34), (0.86, 0.52), (0.72, 0.70), (0.50, 0.52)]]
    g["·"] = [[(0.46, 0.50), (0.54, 0.54)]]
    g["°"] = [[(0.50, 0.16), (0.38, 0.24), (0.50, 0.34), (0.62, 0.24), (0.50, 0.16)]]
    g["√"] = [[(0.10, 0.56), (0.24, 0.52), (0.38, 0.88), (0.62, 0.14), (0.94, 0.14)]]
    g["∑"] = [[(0.80, 0.16), (0.20, 0.16), (0.56, 0.52), (0.20, 0.86), (0.80, 0.86)]]
    g["∫"] = [[(0.68, 0.14), (0.54, 0.16), (0.48, 0.50), (0.42, 0.86), (0.28, 0.88)]]

    # Key Chinese characters for the physics lab report vertical slice
    # ("实验名称：匀加速直线运动测量距离时间表数据结果分析速度误差图坐标轴单位秒米")
    g["实"] = [
        [(0.48, 0.10), (0.54, 0.22)],
        [(0.22, 0.24), (0.18, 0.40)],
        [(0.22, 0.24), (0.82, 0.24), (0.76, 0.38)],
        [(0.32, 0.36), (0.44, 0.44)],
        [(0.28, 0.48), (0.40, 0.56)],
        [(0.18, 0.64), (0.84, 0.62)],
        [(0.52, 0.32), (0.48, 0.66), (0.20, 0.90)],
        [(0.54, 0.68), (0.82, 0.90)],
    ]
    g["验"] = [
        [(0.16, 0.22), (0.40, 0.22), (0.36, 0.54)],
        [(0.22, 0.24), (0.18, 0.56), (0.42, 0.54), (0.38, 0.86), (0.28, 0.82)],
        [(0.12, 0.72), (0.44, 0.66)],
        [(0.66, 0.16), (0.48, 0.50)],
        [(0.66, 0.16), (0.88, 0.48)],
        [(0.54, 0.56), (0.60, 0.74)],
        [(0.78, 0.54), (0.72, 0.78)],
        [(0.46, 0.86), (0.90, 0.86)],
    ]
    g["名"] = [
        [(0.46, 0.12), (0.24, 0.42)],
        [(0.42, 0.24), (0.72, 0.22), (0.54, 0.50), (0.18, 0.68)],
        [(0.34, 0.36), (0.48, 0.46)],
        [(0.34, 0.62), (0.34, 0.90)],
        [(0.34, 0.62), (0.78, 0.62), (0.74, 0.88)],
        [(0.36, 0.88), (0.76, 0.88)],
    ]
    g["称"] = [
        [(0.42, 0.16), (0.18, 0.26)],
        [(0.14, 0.44), (0.46, 0.42)],
        [(0.30, 0.24), (0.30, 0.90)],
        [(0.30, 0.44), (0.14, 0.74)],
        [(0.32, 0.52), (0.44, 0.64)],
        [(0.64, 0.14), (0.50, 0.46)],
        [(0.58, 0.34), (0.86, 0.34), (0.78, 0.48)],
        [(0.68, 0.36), (0.68, 0.90), (0.58, 0.82)],
        [(0.54, 0.58), (0.46, 0.78)],
        [(0.78, 0.58), (0.88, 0.78)],
    ]
    g["匀"] = [
        [(0.38, 0.12), (0.18, 0.44)],
        [(0.34, 0.28), (0.82, 0.26), (0.78, 0.86), (0.64, 0.82)],
        [(0.38, 0.46), (0.52, 0.56)],
        [(0.30, 0.74), (0.60, 0.62)],
    ]
    g["加"] = [
        [(0.14, 0.36), (0.46, 0.34), (0.42, 0.86), (0.32, 0.80)],
        [(0.32, 0.16), (0.28, 0.56), (0.14, 0.86)],
        [(0.56, 0.32), (0.56, 0.84)],
        [(0.56, 0.32), (0.86, 0.32), (0.84, 0.82)],
        [(0.58, 0.82), (0.84, 0.82)],
    ]
    g["速"] = [
        [(0.38, 0.24), (0.86, 0.24)],
        [(0.42, 0.36), (0.42, 0.56)],
        [(0.42, 0.36), (0.82, 0.36), (0.80, 0.54)],
        [(0.44, 0.54), (0.80, 0.54)],
        [(0.62, 0.12), (0.62, 0.78)],
        [(0.60, 0.54), (0.38, 0.74)],
        [(0.64, 0.56), (0.84, 0.74)],
        [(0.16, 0.24), (0.26, 0.34)],
        [(0.12, 0.50), (0.26, 0.50), (0.22, 0.76)],
        [(0.12, 0.80), (0.34, 0.84), (0.90, 0.88)],
    ]
    g["直"] = [
        [(0.18, 0.20), (0.84, 0.20)],
        [(0.50, 0.10), (0.48, 0.32)],
        [(0.30, 0.32), (0.30, 0.84)],
        [(0.30, 0.32), (0.72, 0.32), (0.72, 0.84)],
        [(0.32, 0.48), (0.70, 0.48)],
        [(0.32, 0.64), (0.70, 0.64)],
        [(0.14, 0.86), (0.88, 0.86)],
    ]
    g["线"] = [
        [(0.28, 0.16), (0.14, 0.44), (0.34, 0.44)],
        [(0.36, 0.32), (0.16, 0.64), (0.36, 0.62)],
        [(0.12, 0.82), (0.38, 0.74)],
        [(0.46, 0.38), (0.84, 0.34)],
        [(0.46, 0.56), (0.88, 0.50)],
        [(0.58, 0.14), (0.66, 0.62), (0.86, 0.88), (0.90, 0.78)],
        [(0.82, 0.60), (0.48, 0.84)],
        [(0.74, 0.18), (0.84, 0.26)],
    ]
    g["运"] = [
        [(0.42, 0.24), (0.82, 0.24)],
        [(0.36, 0.44), (0.88, 0.44)],
        [(0.58, 0.44), (0.42, 0.70), (0.80, 0.66)],
        [(0.72, 0.56), (0.84, 0.74)],
        [(0.16, 0.24), (0.26, 0.34)],
        [(0.12, 0.52), (0.26, 0.52), (0.22, 0.76)],
        [(0.12, 0.80), (0.36, 0.86), (0.90, 0.88)],
    ]
    g["动"] = [
        [(0.18, 0.28), (0.46, 0.28)],
        [(0.12, 0.48), (0.50, 0.46)],
        [(0.30, 0.48), (0.16, 0.78), (0.46, 0.72)],
        [(0.40, 0.62), (0.48, 0.78)],
        [(0.54, 0.40), (0.86, 0.38), (0.82, 0.86), (0.70, 0.80)],
        [(0.70, 0.16), (0.66, 0.58), (0.48, 0.88)],
    ]
    g["测"] = [
        [(0.14, 0.20), (0.22, 0.28)],
        [(0.10, 0.46), (0.20, 0.54)],
        [(0.12, 0.82), (0.22, 0.64)],
        [(0.32, 0.20), (0.32, 0.68)],
        [(0.32, 0.20), (0.58, 0.20), (0.58, 0.68)],
        [(0.45, 0.32), (0.43, 0.66), (0.30, 0.86)],
        [(0.48, 0.72), (0.58, 0.84)],
        [(0.72, 0.24), (0.72, 0.68)],
        [(0.86, 0.14), (0.86, 0.88), (0.76, 0.82)],
    ]
    g["量"] = [
        [(0.28, 0.14), (0.28, 0.38)],
        [(0.28, 0.14), (0.74, 0.14), (0.72, 0.38)],
        [(0.30, 0.26), (0.72, 0.26)],
        [(0.30, 0.38), (0.72, 0.38)],
        [(0.14, 0.48), (0.88, 0.48)],
        [(0.26, 0.56), (0.26, 0.74)],
        [(0.26, 0.56), (0.76, 0.56), (0.74, 0.74)],
        [(0.28, 0.65), (0.74, 0.65)],
        [(0.28, 0.74), (0.74, 0.74)],
        [(0.50, 0.56), (0.50, 0.88)],
        [(0.16, 0.88), (0.86, 0.88)],
    ]
    g["距"] = [
        [(0.16, 0.20), (0.16, 0.44)],
        [(0.16, 0.20), (0.40, 0.20), (0.38, 0.44)],
        [(0.18, 0.44), (0.38, 0.44)],
        [(0.28, 0.44), (0.28, 0.78)],
        [(0.28, 0.58), (0.42, 0.58)],
        [(0.16, 0.56), (0.16, 0.82)],
        [(0.12, 0.84), (0.44, 0.74)],
        [(0.52, 0.22), (0.88, 0.22)],
        [(0.52, 0.22), (0.52, 0.86)],
        [(0.52, 0.46), (0.82, 0.46), (0.82, 0.66)],
        [(0.52, 0.66), (0.82, 0.66)],
        [(0.52, 0.86), (0.88, 0.86)],
    ]
    g["离"] = [
        [(0.48, 0.10), (0.52, 0.18)],
        [(0.16, 0.22), (0.86, 0.22)],
        [(0.26, 0.30), (0.26, 0.50), (0.76, 0.50)],
        [(0.76, 0.30), (0.76, 0.50)],
        [(0.36, 0.30), (0.64, 0.46)],
        [(0.64, 0.30), (0.36, 0.46)],
        [(0.20, 0.60), (0.20, 0.90)],
        [(0.20, 0.60), (0.82, 0.60), (0.80, 0.90), (0.70, 0.84)],
        [(0.50, 0.52), (0.40, 0.78), (0.66, 0.74)],
        [(0.60, 0.66), (0.68, 0.82)],
    ]
    g["时"] = [
        [(0.16, 0.22), (0.16, 0.78)],
        [(0.16, 0.22), (0.38, 0.22), (0.38, 0.78)],
        [(0.18, 0.48), (0.36, 0.48)],
        [(0.18, 0.76), (0.36, 0.76)],
        [(0.46, 0.40), (0.88, 0.40)],
        [(0.74, 0.14), (0.74, 0.88), (0.62, 0.82)],
        [(0.52, 0.54), (0.62, 0.66)],
    ]
    g["间"] = [
        [(0.22, 0.14), (0.30, 0.24)],
        [(0.18, 0.30), (0.18, 0.90)],
        [(0.42, 0.20), (0.84, 0.20), (0.84, 0.90), (0.74, 0.84)],
        [(0.36, 0.42), (0.36, 0.78)],
        [(0.36, 0.42), (0.66, 0.42), (0.66, 0.78)],
        [(0.38, 0.58), (0.64, 0.58)],
        [(0.38, 0.76), (0.64, 0.76)],
    ]
    g["度"] = [
        [(0.48, 0.10), (0.54, 0.18)],
        [(0.22, 0.22), (0.86, 0.22)],
        [(0.24, 0.22), (0.20, 0.62), (0.12, 0.88)],
        [(0.30, 0.40), (0.84, 0.40)],
        [(0.44, 0.28), (0.44, 0.54)],
        [(0.68, 0.28), (0.68, 0.54)],
        [(0.44, 0.52), (0.68, 0.52)],
        [(0.36, 0.62), (0.74, 0.62), (0.56, 0.78), (0.28, 0.90)],
        [(0.40, 0.66), (0.84, 0.90)],
    ]
    g["数"] = [
        [(0.16, 0.18), (0.24, 0.28)],
        [(0.46, 0.18), (0.38, 0.28)],
        [(0.14, 0.36), (0.50, 0.36)],
        [(0.32, 0.14), (0.32, 0.54)],
        [(0.30, 0.36), (0.14, 0.54)],
        [(0.34, 0.40), (0.48, 0.50)],
        [(0.32, 0.56), (0.22, 0.74), (0.48, 0.84)],
        [(0.42, 0.60), (0.32, 0.80), (0.14, 0.88)],
        [(0.12, 0.68), (0.50, 0.64)],
        [(0.66, 0.16), (0.54, 0.48)],
        [(0.62, 0.36), (0.88, 0.36)],
        [(0.80, 0.38), (0.68, 0.72), (0.52, 0.88)],
        [(0.58, 0.48), (0.88, 0.88)],
    ]
    g["据"] = [
        [(0.12, 0.36), (0.38, 0.36)],
        [(0.26, 0.14), (0.26, 0.88), (0.16, 0.82)],
        [(0.12, 0.62), (0.38, 0.52)],
        [(0.46, 0.18), (0.84, 0.18), (0.82, 0.34)],
        [(0.46, 0.34), (0.82, 0.34)],
        [(0.46, 0.18), (0.44, 0.62), (0.36, 0.88)],
        [(0.48, 0.52), (0.88, 0.52)],
        [(0.68, 0.38), (0.68, 0.68)],
        [(0.52, 0.68), (0.52, 0.88)],
        [(0.52, 0.68), (0.84, 0.68), (0.82, 0.88)],
        [(0.54, 0.86), (0.82, 0.86)],
    ]
    g["表"] = [
        [(0.20, 0.24), (0.82, 0.24)],
        [(0.50, 0.12), (0.50, 0.50)],
        [(0.24, 0.38), (0.76, 0.38)],
        [(0.14, 0.52), (0.88, 0.52)],
        [(0.48, 0.52), (0.16, 0.78)],
        [(0.38, 0.64), (0.38, 0.88), (0.56, 0.78)],
        [(0.78, 0.58), (0.62, 0.70)],
        [(0.54, 0.62), (0.88, 0.88)],
    ]
    g["次"] = [
        [(0.18, 0.24), (0.30, 0.34)],
        [(0.16, 0.76), (0.32, 0.54)],
        [(0.52, 0.14), (0.38, 0.46)],
        [(0.48, 0.32), (0.86, 0.32), (0.78, 0.48)],
        [(0.60, 0.42), (0.56, 0.70), (0.34, 0.90)],
        [(0.60, 0.58), (0.88, 0.90)],
    ]
    g["序"] = [
        [(0.48, 0.10), (0.54, 0.18)],
        [(0.22, 0.22), (0.86, 0.22)],
        [(0.24, 0.22), (0.20, 0.62), (0.12, 0.88)],
        [(0.36, 0.34), (0.76, 0.34), (0.56, 0.48)],
        [(0.50, 0.44), (0.62, 0.54)],
        [(0.30, 0.58), (0.84, 0.58), (0.76, 0.70)],
        [(0.58, 0.58), (0.58, 0.90), (0.46, 0.82)],
    ]
    g["图"] = [
        [(0.18, 0.16), (0.18, 0.88)],
        [(0.18, 0.16), (0.84, 0.16), (0.84, 0.88)],
        [(0.46, 0.24), (0.30, 0.48)],
        [(0.44, 0.32), (0.68, 0.32), (0.50, 0.56), (0.28, 0.66)],
        [(0.38, 0.42), (0.74, 0.66)],
        [(0.46, 0.66), (0.56, 0.72)],
        [(0.44, 0.76), (0.58, 0.82)],
        [(0.18, 0.86), (0.84, 0.86)],
    ]
    g["坐"] = [
        [(0.32, 0.20), (0.16, 0.54)],
        [(0.28, 0.38), (0.42, 0.52)],
        [(0.72, 0.20), (0.56, 0.54)],
        [(0.68, 0.38), (0.84, 0.54)],
        [(0.50, 0.14), (0.50, 0.84)],
        [(0.26, 0.66), (0.74, 0.66)],
        [(0.14, 0.86), (0.88, 0.86)],
    ]
    g["标"] = [
        [(0.14, 0.36), (0.42, 0.36)],
        [(0.28, 0.14), (0.28, 0.88)],
        [(0.28, 0.38), (0.14, 0.70)],
        [(0.30, 0.48), (0.42, 0.60)],
        [(0.52, 0.24), (0.84, 0.24)],
        [(0.46, 0.46), (0.90, 0.46)],
        [(0.68, 0.46), (0.68, 0.88), (0.58, 0.82)],
        [(0.54, 0.60), (0.46, 0.78)],
        [(0.78, 0.60), (0.88, 0.78)],
    ]
    g["轴"] = [
        [(0.14, 0.30), (0.42, 0.30)],
        [(0.24, 0.16), (0.14, 0.58), (0.40, 0.56)],
        [(0.28, 0.36), (0.28, 0.88)],
        [(0.12, 0.74), (0.42, 0.66)],
        [(0.50, 0.34), (0.50, 0.86)],
        [(0.50, 0.34), (0.86, 0.34), (0.86, 0.86)],
        [(0.68, 0.14), (0.68, 0.84)],
        [(0.52, 0.58), (0.84, 0.58)],
        [(0.52, 0.84), (0.84, 0.84)],
    ]
    g["结"] = [
        [(0.28, 0.16), (0.14, 0.44), (0.34, 0.44)],
        [(0.36, 0.32), (0.16, 0.64), (0.36, 0.62)],
        [(0.12, 0.82), (0.38, 0.74)],
        [(0.46, 0.34), (0.88, 0.34)],
        [(0.66, 0.14), (0.66, 0.52)],
        [(0.50, 0.52), (0.84, 0.52)],
        [(0.50, 0.64), (0.50, 0.88)],
        [(0.50, 0.64), (0.84, 0.64), (0.82, 0.88)],
        [(0.52, 0.86), (0.82, 0.86)],
    ]
    g["果"] = [
        [(0.24, 0.16), (0.24, 0.48)],
        [(0.24, 0.16), (0.76, 0.16), (0.76, 0.48)],
        [(0.26, 0.32), (0.74, 0.32)],
        [(0.26, 0.46), (0.74, 0.46)],
        [(0.14, 0.60), (0.86, 0.60)],
        [(0.50, 0.18), (0.50, 0.90)],
        [(0.48, 0.60), (0.16, 0.86)],
        [(0.52, 0.60), (0.86, 0.86)],
    ]
    g["秒"] = [
        [(0.42, 0.16), (0.18, 0.26)],
        [(0.14, 0.44), (0.46, 0.44)],
        [(0.30, 0.24), (0.30, 0.90)],
        [(0.30, 0.46), (0.14, 0.74)],
        [(0.32, 0.52), (0.44, 0.64)],
        [(0.68, 0.16), (0.68, 0.62)],
        [(0.56, 0.34), (0.48, 0.56)],
        [(0.78, 0.34), (0.88, 0.52)],
        [(0.84, 0.52), (0.66, 0.78), (0.44, 0.90)],
    ]
    g["米"] = [
        [(0.24, 0.22), (0.34, 0.36)],
        [(0.76, 0.22), (0.66, 0.36)],
        [(0.16, 0.50), (0.86, 0.50)],
        [(0.50, 0.14), (0.50, 0.90)],
        [(0.48, 0.50), (0.16, 0.82)],
        [(0.52, 0.50), (0.86, 0.82)],
    ]
    g["一"] = [[(0.16, 0.52), (0.84, 0.52)]]
    g["二"] = [[(0.24, 0.34), (0.76, 0.34)], [(0.16, 0.74), (0.84, 0.74)]]
    g["三"] = [[(0.24, 0.24), (0.76, 0.24)], [(0.28, 0.52), (0.72, 0.52)], [(0.16, 0.80), (0.84, 0.80)]]
    g["十"] = [[(0.16, 0.46), (0.84, 0.46)], [(0.50, 0.16), (0.50, 0.86)]]
    g["的"] = [
        [(0.30, 0.14), (0.24, 0.28)],
        [(0.16, 0.30), (0.16, 0.82)],
        [(0.16, 0.30), (0.42, 0.30), (0.42, 0.82)],
        [(0.18, 0.54), (0.40, 0.54)],
        [(0.18, 0.80), (0.40, 0.80)],
        [(0.60, 0.16), (0.48, 0.48)],
        [(0.56, 0.34), (0.86, 0.34), (0.82, 0.86), (0.68, 0.82)],
        [(0.56, 0.52), (0.66, 0.64)],
    ]
    return g


def _deterministic_cjk_fallback(ch: str) -> List[List[Tuple[float, float]]]:
    """Generate a deterministic, balanced multi-stroke CJK-style character for any unseen Unicode char."""
    cp = ord(ch)
    rng = np.random.default_rng(cp * 1315423911 & 0xFFFFFFFF)
    layout = cp % 3  # 0: left-right, 1: top-bottom, 2: unified frame
    strokes: List[List[Tuple[float, float]]] = []
    if layout == 0:
        # Left radical (vertical + cross strokes)
        strokes.append([(0.16, 0.28), (0.40, 0.26)])
        strokes.append([(0.28, 0.16), (0.28, 0.86)])
        strokes.append([(0.14, 0.64), (0.42, 0.56)])
        # Right component
        x0, x1 = 0.48, 0.86
        strokes.append([(x0, 0.22), (x1, 0.22)])
        strokes.append([(x0 + 0.04, 0.44), (x1 - 0.02, 0.44)])
        strokes.append([(0.5 * (x0 + x1), 0.22), (0.5 * (x0 + x1), 0.84)])
        if rng.random() > 0.35:
            strokes.append([(x0, 0.84), (x1, 0.84)])
        else:
            strokes.append([(0.66, 0.48), (0.48, 0.84)])
            strokes.append([(0.68, 0.50), (0.88, 0.84)])
    elif layout == 1:
        # Top cap
        strokes.append([(0.20, 0.22), (0.80, 0.22)])
        strokes.append([(0.34, 0.12), (0.34, 0.34)])
        strokes.append([(0.66, 0.12), (0.66, 0.34)])
        # Bottom body
        strokes.append([(0.24, 0.44), (0.24, 0.84)])
        strokes.append([(0.24, 0.44), (0.76, 0.44), (0.76, 0.84)])
        strokes.append([(0.26, 0.64), (0.74, 0.64)])
        strokes.append([(0.26, 0.84), (0.74, 0.84)])
    else:
        # Enclosure / cross structure
        strokes.append([(0.18, 0.22), (0.82, 0.22)])
        strokes.append([(0.50, 0.12), (0.50, 0.88)])
        strokes.append([(0.26, 0.44), (0.74, 0.44)])
        strokes.append([(0.50, 0.44), (0.20, 0.84)])
        strokes.append([(0.50, 0.44), (0.82, 0.84)])
    # Subtle codepoint-unique stroke modulation so distinct unseen chars stay distinct
    dx = float((rng.random() - 0.5) * 0.06)
    dy = float((rng.random() - 0.5) * 0.06)
    out: List[List[Tuple[float, float]]] = []
    for s in strokes:
        out.append([(float(np.clip(x + dx, 0.08, 0.92)), float(np.clip(y + dy, 0.08, 0.92))) for x, y in s])
    return out


def _apply_structural_variant(
    base_polylines: Sequence[Sequence[Tuple[float, float]]],
    variant_id: int,
) -> List[Tuple[List[np.ndarray], int, int]]:
    """Construct structural variant k in {0, 1, 2, 3} from canonical polylines."""
    n_strokes = len(base_polylines)
    packed: List[Tuple[List[np.ndarray], int, int]] = []
    for idx, poly in enumerate(base_polylines):
        arr = np.asarray(poly, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 2:
            continue
        # Assign coarse component id (left/right or top/bottom half)
        mean_x = float(arr[:, 0].mean())
        mean_y = float(arr[:, 1].mean())
        comp_id = (0 if mean_x < 0.5 else 1) + (0 if mean_y < 0.5 else 2)

        pts = arr.copy()
        if variant_id == 1:
            # Flowing / slightly cursive: gentle forward slant + curved mid-lift + entry/exit flare
            pts[:, 0] = pts[:, 0] - 0.08 * (pts[:, 1] - 0.5)
            if len(pts) == 2:
                mid = 0.5 * (pts[0] + pts[1]) + np.array([0.02, -0.025], dtype=np.float32)
                pts = np.stack([pts[0], mid, pts[1]], axis=0)
            # Subtle upward flick on final stroke
            if idx == n_strokes - 1:
                pts[-1] = pts[-1] + np.array([0.03, -0.02], dtype=np.float32)
        elif variant_id == 2:
            # Compact / brisk: slightly narrower, tighter stroke endpoints
            pts[:, 0] = 0.5 + 0.88 * (pts[:, 0] - 0.5)
            pts[:, 1] = 0.5 + 0.94 * (pts[:, 1] - 0.5)
        elif variant_id == 3:
            # Wide / expressive: broader stance, slight clockwise rotation, rounded corners
            dx = pts[:, 0] - 0.5
            dy = pts[:, 1] - 0.5
            pts[:, 0] = 0.5 + 1.07 * dx + 0.04 * dy
            pts[:, 1] = 0.5 - 0.03 * dx + 0.98 * dy
            if len(pts) == 2:
                mid = 0.5 * (pts[0] + pts[1]) + np.array([-0.015, 0.025], dtype=np.float32)
                pts = np.stack([pts[0], mid, pts[1]], axis=0)

        pts = np.clip(pts, 0.03, 0.97)
        segs = _polyline_to_beziers([tuple(p) for p in pts])
        # Mark very short strokes as DOT
        chord_len = float(np.linalg.norm(pts[-1] - pts[0]))
        op = OP_DOT if (len(segs) == 1 and chord_len < 0.09) else OP_DRAW
        packed.append((segs, op, comp_id))
    return packed


LATEX_SYMBOL_TO_UNICODE: Dict[str, str] = {
    r"\Delta": "Δ",
    r"\delta": "δ",
    r"\pi": "π",
    r"\mu": "μ",
    r"\Omega": "Ω",
    r"\omega": "ω",
    r"\alpha": "α",
    r"\beta": "β",
    r"\gamma": "γ",
    r"\theta": "θ",
    r"\lambda": "λ",
    r"\sigma": "σ",
    r"\tau": "τ",
    r"\sum": "∑",
    r"\int": "∫",
    r"\sqrt": "√",
    r"\times": "×",
    r"\cdot": "·",
    r"\div": "÷",
    r"\pm": "±",
    r"\leq": "≤",
    r"\le": "≤",
    r"\geq": "≥",
    r"\ge": "≥",
    r"\approx": "≈",
    r"\infty": "∞",
    r"\circ": "°",
    "-": "-",
    "+": "+",
    "=": "=",
    "/": "/",
    "(": "(",
    ")": ")",
    "[": "[",
    "]": "]",
    ".": ".",
    ",": ",",
    ":": ":",
    ";": ";",
}


def normalize_math_symbol_label(label: str) -> Optional[str]:
    """Map a MathWriting InkML label to a single canonical symbol key, or None if multi-token expr."""
    s = label.strip()
    if not s:
        return None
    # Strip enclosing braces if single token wrapped like {\Delta} or {x}
    while len(s) >= 2 and s[0] == "{" and s[-1] == "}":
        inner = s[1:-1].strip()
        if "{" in inner or "}" in inner:
            break
        s = inner
    if s in LATEX_SYMBOL_TO_UNICODE:
        return LATEX_SYMBOL_TO_UNICODE[s]
    if len(s) == 1 and not s.isspace():
        return s
    # Support common single-command LaTeX forms like "\Delta" with trailing space
    parts = s.split()
    if len(parts) == 1 and parts[0] in LATEX_SYMBOL_TO_UNICODE:
        return LATEX_SYMBOL_TO_UNICODE[parts[0]]
    return None


def _resample_stroke_polyline(pts: np.ndarray, max_knots: int = 7) -> List[Tuple[float, float]]:
    """Subsample a raw tablet polyline by arc-length to <= `max_knots` crisp knots."""
    arr = np.asarray(pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) == 0:
        return []
    xy = arr[:, :2]
    if len(xy) == 1:
        x, y = float(xy[0, 0]), float(xy[0, 1])
        return [(x, y), (x + 0.02, y + 0.02)]
    diffs = np.diff(xy, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=-1)
    total_len = float(seg_lens.sum())
    if total_len < 1e-5:
        x, y = float(xy[0, 0]), float(xy[0, 1])
        return [(x, y), (x + 0.02, y + 0.02)]
    if len(xy) <= max_knots:
        return [(float(p[0]), float(p[1])) for p in xy]
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    # Choose knot count proportional to stroke length (2..max_knots)
    n_knots = max(3, min(max_knots, int(round(2 + total_len * 6.0))))
    targets = np.linspace(0.0, total_len, n_knots)
    xs = np.interp(targets, cum, xy[:, 0])
    ys = np.interp(targets, cum, xy[:, 1])
    return [(float(x), float(y)) for x, y in zip(xs, ys)]


def _normalize_raw_strokes_to_prototype(
    raw_strokes: Sequence[np.ndarray],
    *,
    variant_id: int = 0,
    max_knots_per_stroke: int = 7,
) -> Optional[StrokePrototype]:
    """Convert raw 2D strokes (top-left +Y down) into a normalized [0.06, 0.94]^2 StrokePrototype."""
    valid = [np.asarray(st, dtype=np.float32)[:, :2] for st in raw_strokes if len(st) > 0]
    if not valid:
        return None
    all_pts = np.concatenate(valid, axis=0)
    if not np.all(np.isfinite(all_pts)):
        return None
    xy_min = all_pts.min(axis=0)
    xy_max = all_pts.max(axis=0)
    span = xy_max - xy_min
    max_span = float(max(span[0], span[1], 1e-4))
    scale = 0.86 / max_span
    offset_x = 0.5 - 0.5 * float(span[0]) * scale
    offset_y = 0.5 - 0.5 * float(span[1]) * scale

    packed: List[Tuple[List[np.ndarray], int, int]] = []
    for st in valid:
        norm = np.empty_like(st, dtype=np.float32)
        norm[:, 0] = np.clip((st[:, 0] - xy_min[0]) * scale + offset_x, 0.03, 0.97)
        norm[:, 1] = np.clip((st[:, 1] - xy_min[1]) * scale + offset_y, 0.03, 0.97)
        knots = _resample_stroke_polyline(norm, max_knots=max_knots_per_stroke)
        if len(knots) < 2:
            continue
        segs = _polyline_to_beziers(knots)
        k_arr = np.asarray(knots, dtype=np.float32)
        mean_x, mean_y = float(k_arr[:, 0].mean()), float(k_arr[:, 1].mean())
        comp_id = (0 if mean_x < 0.5 else 1) + (0 if mean_y < 0.5 else 2)
        chord_len = float(np.linalg.norm(k_arr[-1] - k_arr[0]))
        op = OP_DOT if (len(segs) == 1 and chord_len < 0.08) else OP_DRAW
        packed.append((segs, op, comp_id))
    if not packed:
        return None
    return _pack_strokes(packed, variant_id=variant_id, is_mm_space=False)


def _prototype_cluster_signature(proto: StrokePrototype) -> np.ndarray:
    """Compact 32-dim descriptor for real human structural variant medoid clustering."""
    bez = proto.bezier  # [S, 4, 2]
    pts = bez.reshape(-1, 2)
    p0 = bez[:, 0, :]
    p3 = bez[:, 3, :]
    chords = p3 - p0
    lengths = np.linalg.norm(chords, axis=-1)
    mid_bend = np.linalg.norm(0.5 * (bez[:, 1, :] + bez[:, 2, :]) - 0.5 * (p0 + p3), axis=-1)
    n_strokes = int(proto.stroke_id.max()) + 1 if len(proto.stroke_id) > 0 else 1
    mn, mx = pts.min(axis=0), pts.max(axis=0)
    span = np.maximum(mx - mn, 1e-4)
    mean_xy = pts.mean(axis=0)
    dx, dy = pts[:, 0] - mean_xy[0], pts[:, 1] - mean_xy[1]
    slant = float(np.mean(dx * dy))

    # 16 coarse direction/zone histogram bins from gesture_family
    hist16 = np.zeros((16,), dtype=np.float32)
    n_s = max(len(proto.gesture_family), 1)
    for gf in proto.gesture_family:
        hist16[(int(gf) // 6) % 16] += 1.0 / float(n_s)

    stats = np.array(
        [
            math.log1p(n_strokes) * 0.8,
            math.log1p(len(bez)) * 0.5,
            float(span[0] / span[1]),
            float(mean_xy[0]),
            float(mean_xy[1]),
            float(pts[:, 0].std()),
            float(pts[:, 1].std()),
            slant * 4.0,
            float(lengths.mean()),
            float(lengths.std()),
            float(mid_bend.mean()) * 3.0,
            float(chords[:, 0].mean()),
            float(chords[:, 1].mean()),
            float(p0[0, 0]),
            float(p0[0, 1]),
            float(p3[-1, 0]),
        ],
        dtype=np.float32,
    )
    return np.nan_to_num(np.concatenate([stats, hist16], axis=0), 0.0)


def _select_k_medoids(protos: Sequence[StrokePrototype], k: int) -> List[StrokePrototype]:
    """Deterministically select up to `k` diverse real human exemplar medoids.

    Variant 0 is the global medoid (most typical real human writing of the char);
    variants 1..k-1 are chosen via farthest-point k-medoids refinement so they
    capture genuinely distinct personal structural styles (stroke merges, slant,
    proportions) while keeping every exemplar a crisp real human trajectory.
    """
    n = len(protos)
    if n == 0 or k <= 0:
        return []
    if n <= k:
        out: List[StrokePrototype] = []
        for v_id, p in enumerate(protos):
            out.append(
                StrokePrototype(
                    bezier=p.bezier.copy(),
                    operation=p.operation.copy(),
                    stroke_id=p.stroke_id.copy(),
                    component_id=p.component_id.copy(),
                    gesture_family=p.gesture_family.copy(),
                    variant_id=v_id,
                    is_mm_space=False,
                )
            )
        return out

    feats = np.stack([_prototype_cluster_signature(p) for p in protos], axis=0)  # [N, 32]
    # Standardize features mildly for balanced distance across stroke count + shape
    std = np.maximum(feats.std(axis=0, keepdims=True), 1e-3)
    z = (feats - feats.mean(axis=0, keepdims=True)) / std
    # Pairwise squared Euclidean distance matrix [N, N]
    sq = np.sum(z * z, axis=1, keepdims=True)
    dist2 = np.maximum(sq + sq.T - 2.0 * (z @ z.T), 0.0)

    # Seed 0: exact global medoid
    medoids: List[int] = [int(np.argmin(dist2.sum(axis=1)))]
    # Remaining k-1 seeds: greedy farthest-point sampling from chosen medoids
    while len(medoids) < k:
        min_d = dist2[:, medoids].min(axis=1)
        min_d[medoids] = -1.0
        nxt = int(np.argmax(min_d))
        if min_d[nxt] < 0.0:
            break
        medoids.append(nxt)

    # 2 steps of PAM/k-medoids cluster medoid refinement (preserving medoid 0 = largest cluster)
    for _ in range(2):
        assign = np.argmin(dist2[:, medoids], axis=1)
        new_medoids: List[int] = []
        for c_idx in range(len(medoids)):
            members = np.flatnonzero(assign == c_idx)
            if len(members) == 0:
                new_medoids.append(medoids[c_idx])
            else:
                sub = dist2[np.ix_(members, members)]
                best_local = int(np.argmin(sub.sum(axis=1)))
                new_medoids.append(int(members[best_local]))
        medoids = new_medoids

    # Order clusters by decreasing membership count so variant 0 is the most common real style
    assign = np.argmin(dist2[:, medoids], axis=1)
    counts = [int(np.sum(assign == c)) for c in range(len(medoids))]
    order = sorted(range(len(medoids)), key=lambda c: (-counts[c], medoids[c]))

    selected: List[StrokePrototype] = []
    seen_idx: set[int] = set()
    for c_idx in order:
        m_idx = medoids[c_idx]
        if m_idx in seen_idx:
            continue
        seen_idx.add(m_idx)
        p = protos[m_idx]
        selected.append(
            StrokePrototype(
                bezier=p.bezier.copy(),
                operation=p.operation.copy(),
                stroke_id=p.stroke_id.copy(),
                component_id=p.component_id.copy(),
                gesture_family=p.gesture_family.copy(),
                variant_id=len(selected),
                is_mm_space=False,
            )
        )
    return selected


class StrokeBank:
    """Population of valid structural variants V_c = {G_{c,1}, ..., G_{c,K}}.

    Supports:
    - Real MakeMeAHanzi `graphics.txt` (9,500+ Chinese characters) + optional `dictionary.txt`
    - Real CASIA-OLHWDB 1.x `.pot` & 2.x DiffInk `.h5` multi-writer human variant clusters
    - Real MathWriting `.tgz` / `.inkml` handwritten math symbols, Greek letters, digits, Latin
    - Fast `.npz` cache save/load & compact offline built-in fallback
    """

    def __init__(self, num_variants: int = 4) -> None:
        self.num_variants = max(1, int(num_variants))
        self._builtin_polylines = _build_builtin_glyph_strokes()
        self._cache: Dict[str, List[StrokePrototype]] = {}
        self._real_clusters: Dict[str, List[StrokePrototype]] = {}
        self._makemeahanzi_chars: set[str] = set()
        self._casia_chars: set[str] = set()
        self._mathwriting_symbols: set[str] = set()

    def stats(self) -> Dict[str, int]:
        """Return inventory counts of loaded real datasets & clusters."""
        return {
            "num_variants": self.num_variants,
            "builtin_and_canonical_chars": len(self._builtin_polylines),
            "makemeahanzi_chars": len(self._makemeahanzi_chars),
            "real_cluster_chars": len(self._real_clusters),
            "real_cluster_variants": sum(len(v) for v in self._real_clusters.values()),
            "casia_clustered_chars": len(self._casia_chars),
            "mathwriting_clustered_symbols": len(self._mathwriting_symbols),
        }

    def has_real_variants(self, char: str) -> bool:
        return char in self._real_clusters and len(self._real_clusters[char]) > 0

    def register_real_cluster(
        self,
        char: str,
        prototypes: Sequence[StrokePrototype],
        *,
        source: str = "real",
    ) -> None:
        """Register aligned real-trajectory cluster exemplars for a character."""
        reindexed: List[StrokePrototype] = []
        for idx, proto in enumerate(prototypes[: self.num_variants]):
            reindexed.append(
                StrokePrototype(
                    bezier=proto.bezier.astype(np.float32, copy=False),
                    operation=proto.operation.astype(np.uint8, copy=False),
                    stroke_id=proto.stroke_id.astype(np.int32, copy=False),
                    component_id=proto.component_id.astype(np.int32, copy=False),
                    gesture_family=proto.gesture_family.astype(np.int32, copy=False),
                    variant_id=idx,
                    is_mm_space=False,
                )
            )
        if reindexed:
            self._real_clusters[char] = reindexed
            self._cache.pop(char, None)
            if source == "casia":
                self._casia_chars.add(char)
            elif source == "mathwriting":
                self._mathwriting_symbols.add(char)

    def load_makemeahanzi(
        self,
        graphics_jsonl_path: str | Path,
        max_chars: Optional[int] = None,
    ) -> int:
        """Load MakeMeAHanzi `graphics.txt` (file or directory) into canonical stroke polylines."""
        path = Path(graphics_jsonl_path)
        if path.is_dir():
            cand = path / "graphics.txt"
            if not cand.exists():
                matches = sorted(path.rglob("graphics.txt"))
                if not matches:
                    raise FileNotFoundError(f"No graphics.txt found under {path}")
                cand = matches[0]
            path = cand

        loaded = 0
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                ch = rec.get("character")
                medians = rec.get("medians")
                if not ch or not medians:
                    continue
                polylines: List[List[Tuple[float, float]]] = []
                for med in medians:
                    if len(med) < 2:
                        continue
                    # MakeMeAHanzi y is Cartesian up in [-124, 900]; flip to top-left +Y down
                    pts = [
                        (
                            float(np.clip(pt[0] / 1024.0, 0.04, 0.96)),
                            float(np.clip((900.0 - pt[1]) / 1024.0, 0.04, 0.96)),
                        )
                        for pt in med
                    ]
                    polylines.append(pts)
                if polylines:
                    self._builtin_polylines[ch] = polylines
                    self._makemeahanzi_chars.add(ch)
                    self._cache.pop(ch, None)
                    loaded += 1
                    if max_chars is not None and loaded >= max_chars:
                        break
        return loaded

    def load_casia_olhwdb_clusters(
        self,
        source_path: str | Path,
        *,
        max_samples: Optional[int] = None,
        max_per_char: int = 32,
        num_clusters: Optional[int] = None,
        writer_filter: Optional[set[str]] = None,
    ) -> int:
        """Cluster real CASIA-OLHWDB 1.x (.pot) and/or 2.x DiffInk (.h5) trajectories into K variants/char.

        Returns the number of unique characters populated with real human variant clusters.
        """
        from openwriting.data.casia_loader import iter_diffink_h5_chars, iter_pot_file

        root = Path(source_path)
        if not root.exists():
            raise FileNotFoundError(f"CASIA source path not found: {root}")

        k_target = int(num_clusters) if num_clusters is not None else self.num_variants
        buckets: Dict[str, List[StrokePrototype]] = {}
        seen_total = 0

        def _ingest_char(ch: str, strokes_xy: Sequence[np.ndarray], wid: Optional[str]) -> bool:
            nonlocal seen_total
            if not ch or len(ch) != 1 or ch.isspace():
                return True
            if writer_filter is not None and wid not in writer_filter:
                return True
            bucket = buckets.setdefault(ch, [])
            if len(bucket) >= max_per_char:
                return True
            proto = _normalize_raw_strokes_to_prototype(strokes_xy, variant_id=len(bucket))
            if proto is not None:
                bucket.append(proto)
                seen_total += 1
            if max_samples is not None and seen_total >= max_samples:
                return False
            return True

        pot_files: List[Path] = []
        h5_files: List[Path] = []
        if root.is_file():
            if root.suffix.lower() == ".pot":
                pot_files = [root]
            elif root.suffix.lower() in (".h5", ".hdf5"):
                h5_files = [root]
        else:
            pot_files = sorted(root.rglob("*.pot"))
            all_h5 = sorted(list(root.rglob("*.h5")) + list(root.rglob("*.hdf5")))
            # Prefer training HDF5s over val.h5 when both exist so cluster bank stays strictly train-only
            train_h5 = [p for p in all_h5 if "train" in p.name.lower()]
            # Prioritize train_original.h5 first if present (real unmodified trajectories)
            train_h5.sort(key=lambda p: (0 if "original" in p.name.lower() else 1, str(p)))
            h5_files = train_h5 if train_h5 else all_h5

        keep_going = True
        for pf in pot_files:
            if not keep_going:
                break
            for sample in iter_pot_file(pf):
                if not _ingest_char(sample.tag, sample.strokes, sample.writer_id):
                    keep_going = False
                    break

        for hf in h5_files:
            if not keep_going:
                break
            try:
                for wid, ch, raw_strokes in iter_diffink_h5_chars(hf):
                    xy_list = [rs.xy for rs in raw_strokes if len(rs.xy) > 0]
                    if not _ingest_char(ch, xy_list, wid):
                        keep_going = False
                        break
            except ImportError:
                break

        clustered_chars = 0
        for ch, protos in buckets.items():
            medoids = _select_k_medoids(protos, k_target)
            if medoids:
                self.register_real_cluster(ch, medoids, source="casia")
                clustered_chars += 1
        return clustered_chars

    def load_mathwriting_symbols(
        self,
        source_path: str | Path,
        *,
        max_samples: Optional[int] = None,
        max_per_symbol: int = 32,
        num_clusters: Optional[int] = None,
        split_prefix: Optional[str] = None,
    ) -> int:
        """Cluster real MathWriting (.tgz or .inkml dir/file) single symbols into K variants/symbol.

        Supports Greek letters (Δ, π, μ, Ω, ...), digits 0-9, Latin letters, and math operators.
        Returns the number of unique symbols populated with real human variant clusters.
        """
        from openwriting.data.mathwriting_loader import (
            iter_mathwriting_dir,
            iter_mathwriting_tgz,
            parse_inkml_file,
        )

        root = Path(source_path)
        if not root.exists():
            raise FileNotFoundError(f"MathWriting source path not found: {root}")

        k_target = int(num_clusters) if num_clusters is not None else self.num_variants
        buckets: Dict[str, List[StrokePrototype]] = {}
        seen_total = 0

        if root.is_file() and root.name.endswith((".tgz", ".tar.gz")):
            stream = iter_mathwriting_tgz(root, split_prefix=split_prefix)
        elif root.is_file() and root.suffix.lower() == ".inkml":
            stream = iter([parse_inkml_file(root)])
        else:
            # Prefer MathWriting's dedicated `symbols/` directory (6,423 single real symbols) if extracted
            sym_dirs = sorted([d for d in root.rglob("symbols") if d.is_dir()])
            if sym_dirs:
                stream = iter_mathwriting_dir(sym_dirs[0])
            else:
                tgz_candidates = sorted(root.rglob("*.tgz"))
                inkml_candidates = list(root.rglob("*.inkml"))
                if inkml_candidates:
                    stream = iter_mathwriting_dir(root)
                elif tgz_candidates:
                    stream = iter_mathwriting_tgz(tgz_candidates[0], split_prefix=split_prefix or "symbols")
                else:
                    return 0

        for sample in stream:
            sym = normalize_math_symbol_label(sample.normalized_label or sample.label)
            if sym is None:
                continue
            bucket = buckets.setdefault(sym, [])
            if len(bucket) >= max_per_symbol:
                continue
            xy_list = [tr.xy for tr in sample.traces if len(tr.xy) > 0]
            proto = _normalize_raw_strokes_to_prototype(xy_list, variant_id=len(bucket))
            if proto is not None:
                bucket.append(proto)
                seen_total += 1
                if max_samples is not None and seen_total >= max_samples:
                    break

        clustered_syms = 0
        for sym, protos in buckets.items():
            medoids = _select_k_medoids(protos, k_target)
            if medoids:
                self.register_real_cluster(sym, medoids, source="mathwriting")
                clustered_syms += 1
        return clustered_syms

    def save_cache(self, path: str | Path) -> Path:
        """Save loaded MakeMeAHanzi canonical polylines + real CASIA/MathWriting clusters to .npz."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)

        # Pack all real cluster prototypes into contiguous flat arrays + JSON index (allow_pickle=False)
        cluster_index: Dict[str, List[Dict[str, Any]]] = {}
        all_bez: List[np.ndarray] = []
        all_op: List[np.ndarray] = []
        all_sid: List[np.ndarray] = []
        all_cid: List[np.ndarray] = []
        all_gf: List[np.ndarray] = []
        offset = 0

        for ch, protos in self._real_clusters.items():
            entries = []
            for p in protos:
                n = int(p.bezier.shape[0])
                all_bez.append(p.bezier.astype(np.float32))
                all_op.append(p.operation.astype(np.uint8))
                all_sid.append(p.stroke_id.astype(np.int32))
                all_cid.append(p.component_id.astype(np.int32))
                all_gf.append(p.gesture_family.astype(np.int32))
                entries.append({"start": offset, "end": offset + n, "variant_id": int(p.variant_id)})
                offset += n
            cluster_index[ch] = entries

        mmh_polylines = {
            ch: self._builtin_polylines[ch]
            for ch in self._makemeahanzi_chars
            if ch in self._builtin_polylines
        }
        meta = {
            "num_variants": self.num_variants,
            "casia_chars": sorted(self._casia_chars),
            "mathwriting_symbols": sorted(self._mathwriting_symbols),
            "cluster_index": cluster_index,
        }

        tmp = target.with_suffix(target.suffix + ".tmp")
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                bezier=np.concatenate(all_bez, axis=0) if all_bez else np.zeros((0, 4, 2), dtype=np.float32),
                operation=np.concatenate(all_op, axis=0) if all_op else np.zeros((0,), dtype=np.uint8),
                stroke_id=np.concatenate(all_sid, axis=0) if all_sid else np.zeros((0,), dtype=np.int32),
                component_id=np.concatenate(all_cid, axis=0) if all_cid else np.zeros((0,), dtype=np.int32),
                gesture_family=np.concatenate(all_gf, axis=0) if all_gf else np.zeros((0,), dtype=np.int32),
                meta_json=np.array(json.dumps(meta, ensure_ascii=False), dtype=np.str_),
                mmh_json=np.array(json.dumps(mmh_polylines, ensure_ascii=False), dtype=np.str_),
            )
        tmp.replace(target)
        return target

    def load_cache(self, path: str | Path) -> Dict[str, int]:
        """Load cached MakeMeAHanzi polylines + real CASIA/MathWriting clusters from .npz."""
        with np.load(Path(path), allow_pickle=False) as arc:
            meta = json.loads(str(arc["meta_json"].item()))
            mmh = json.loads(str(arc["mmh_json"].item()))
            bezier = arc["bezier"]
            operation = arc["operation"]
            stroke_id = arc["stroke_id"]
            component_id = arc["component_id"]
            gesture_family = arc["gesture_family"]

        for ch, polys in mmh.items():
            self._builtin_polylines[ch] = [[(float(p[0]), float(p[1])) for p in st] for st in polys]
            self._makemeahanzi_chars.add(ch)
            self._cache.pop(ch, None)

        casia_set = set(meta.get("casia_chars", []))
        mw_set = set(meta.get("mathwriting_symbols", []))
        for ch, entries in meta.get("cluster_index", {}).items():
            protos: List[StrokePrototype] = []
            for e in entries:
                s, t = int(e["start"]), int(e["end"])
                protos.append(
                    StrokePrototype(
                        bezier=bezier[s:t].astype(np.float32, copy=True),
                        operation=operation[s:t].astype(np.uint8, copy=True),
                        stroke_id=stroke_id[s:t].astype(np.int32, copy=True),
                        component_id=component_id[s:t].astype(np.int32, copy=True),
                        gesture_family=gesture_family[s:t].astype(np.int32, copy=True),
                        variant_id=int(e.get("variant_id", len(protos))),
                        is_mm_space=False,
                    )
                )
            src = "casia" if ch in casia_set else ("mathwriting" if ch in mw_set else "real")
            self.register_real_cluster(ch, protos, source=src)
        return self.stats()

    @classmethod
    def from_real_datasets(
        cls,
        *,
        num_variants: int = 4,
        makemeahanzi_path: Optional[str | Path] = None,
        casia_path: Optional[str | Path] = None,
        mathwriting_path: Optional[str | Path] = None,
        cache_path: Optional[str | Path] = None,
        max_casia_samples: Optional[int] = 60000,
        max_mathwriting_samples: Optional[int] = 20000,
        writer_filter: Optional[set[str]] = None,
        rebuild_cache: bool = False,
    ) -> "StrokeBank":
        """Build or load a StrokeBank backed by real MakeMeAHanzi, CASIA-OLHWDB, and MathWriting data.

        Gracefully falls back to compact built-in prototypes whenever real paths are None or absent.
        """
        bank = cls(num_variants=num_variants)
        if cache_path is not None and Path(cache_path).exists() and not rebuild_cache:
            bank.load_cache(cache_path)
            return bank

        loaded_any = False
        if makemeahanzi_path is not None and Path(makemeahanzi_path).exists():
            bank.load_makemeahanzi(makemeahanzi_path)
            loaded_any = True
        if casia_path is not None and Path(casia_path).exists():
            bank.load_casia_olhwdb_clusters(
                casia_path,
                max_samples=max_casia_samples,
                writer_filter=writer_filter,
            )
            loaded_any = True
        if mathwriting_path is not None and Path(mathwriting_path).exists():
            bank.load_mathwriting_symbols(
                mathwriting_path,
                max_samples=max_mathwriting_samples,
            )
            loaded_any = True

        if loaded_any and cache_path is not None:
            bank.save_cache(cache_path)
        return bank

    def get_variants(self, text: str) -> List[StrokePrototype]:
        """Return K structural variants V_c = {G_{c,1}, ..., G_{c,K}} for a glyph or short token."""
        key = text.strip()
        if not key:
            key = "-"
        if key in self._cache:
            return self._cache[key]

        # If multi-character token (e.g. "1.25" or "Δx" in a single node), tile sub-glyphs horizontally
        if len(key) > 1 and key not in self._builtin_polylines and key not in self._real_clusters:
            return self._compose_multi_char_variants(key)

        variants: List[StrokePrototype] = []
        if key in self._real_clusters:
            for k, proto in enumerate(self._real_clusters[key][: self.num_variants]):
                variants.append(proto)

        base_poly = self._builtin_polylines.get(key)
        if base_poly is None:
            # Handle uppercase fallback to lowercase or vice versa, else CJK/generic deterministic
            if key.lower() in self._builtin_polylines:
                base_poly = self._builtin_polylines[key.lower()]
            elif key.upper() in self._builtin_polylines:
                base_poly = self._builtin_polylines[key.upper()]
            else:
                base_poly = _deterministic_cjk_fallback(key[0])

        while len(variants) < self.num_variants:
            v_id = len(variants)
            packed = _apply_structural_variant(base_poly, v_id)
            variants.append(_pack_strokes(packed, variant_id=v_id, is_mm_space=False))

        self._cache[key] = variants
        return variants

    def _compose_multi_char_variants(self, text: str) -> List[StrokePrototype]:
        chars = [c for c in text if not c.isspace()]
        if not chars:
            return self.get_variants("-")
        n = len(chars)
        per_char_variants = [self.get_variants(c) for c in chars]
        composed: List[StrokePrototype] = []
        for k in range(self.num_variants):
            all_bez: List[np.ndarray] = []
            all_op: List[int] = []
            all_sid: List[int] = []
            all_cid: List[int] = []
            all_gf: List[int] = []
            sid_offset = 0
            for idx, v_list in enumerate(per_char_variants):
                proto = v_list[k % len(v_list)]
                b = proto.bezier.copy()
                b[..., 0] = (idx + b[..., 0]) / float(n)
                all_bez.append(b)
                all_op.extend(proto.operation.tolist())
                all_sid.extend((proto.stroke_id + sid_offset).tolist())
                all_cid.extend([idx] * len(proto.stroke_id))
                all_gf.extend(proto.gesture_family.tolist())
                sid_offset += int(proto.stroke_id.max()) + 1
            composed.append(
                StrokePrototype(
                    bezier=np.concatenate(all_bez, axis=0).astype(np.float32),
                    operation=np.asarray(all_op, dtype=np.uint8),
                    stroke_id=np.asarray(all_sid, dtype=np.int32),
                    component_id=np.asarray(all_cid, dtype=np.int32),
                    gesture_family=np.asarray(all_gf, dtype=np.int32),
                    variant_id=k,
                    is_mm_space=False,
                )
            )
        self._cache[text] = composed
        return composed

    # ---- Procedural structural & scientific strokes (mm-space or normalized) ----

    def make_fraction_bar(self, box_xyxy_mm: np.ndarray) -> StrokePrototype:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        ym = 0.5 * (y1 + y2)
        seg = _line_to_bezier((x1, ym), (x2, ym))
        return _pack_strokes([([seg], OP_DRAW, 0)], is_mm_space=True)

    def make_root_radical(self, box_xyxy_mm: np.ndarray) -> StrokePrototype:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        w = max(x2 - x1, 2.0)
        h = max(y2 - y1, 2.0)
        pts = [
            (x1, y1 + 0.58 * h),
            (x1 + 0.10 * w, y1 + 0.52 * h),
            (x1 + 0.22 * w, y2),
            (x1 + 0.34 * w, y1),
            (x2, y1),
        ]
        segs = _polyline_to_beziers(pts)
        return _pack_strokes([(segs, OP_DRAW, 0)], is_mm_space=True)

    def make_rule_stroke(self, box_xyxy_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> StrokePrototype:
        payload = payload or {}
        if "start_mm" in payload and "end_mm" in payload:
            p0 = tuple(float(v) for v in payload["start_mm"][:2])
            p1 = tuple(float(v) for v in payload["end_mm"][:2])
        else:
            x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
            if abs(x2 - x1) >= abs(y2 - y1):
                ym = 0.5 * (y1 + y2)
                p0, p1 = (x1, ym), (x2, ym)
            else:
                xm = 0.5 * (x1 + x2)
                p0, p1 = (xm, y1), (xm, y2)
        seg = _line_to_bezier(p0, p1)
        return _pack_strokes([([seg], OP_DRAW, 0)], is_mm_space=True)

    def make_axis_stroke(self, box_xyxy_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None) -> StrokePrototype:
        payload = payload or {}
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        if "start_mm" in payload and "end_mm" in payload:
            p0 = np.array(payload["start_mm"][:2], dtype=np.float32)
            p1 = np.array(payload["end_mm"][:2], dtype=np.float32)
        else:
            if abs(x2 - x1) >= abs(y2 - y1):
                ym = 0.5 * (y1 + y2)
                p0 = np.array([x1, ym], dtype=np.float32)
                p1 = np.array([x2, ym], dtype=np.float32)
            else:
                xm = 0.5 * (x1 + x2)
                # Y-axis points upward (-Y in top-left mm coords)
                p0 = np.array([xm, y2], dtype=np.float32)
                p1 = np.array([xm, y1], dtype=np.float32)

        vec = p1 - p0
        length = float(np.linalg.norm(vec))
        unit = vec / max(length, 1e-4)
        perp = np.array([-unit[1], unit[0]], dtype=np.float32)
        arrow_len = min(2.2, 0.12 * max(length, 1.0))
        a1 = p1 - arrow_len * unit + 0.45 * arrow_len * perp
        a2 = p1 - arrow_len * unit - 0.45 * arrow_len * perp

        strokes = [
            ([_line_to_bezier(tuple(p0), tuple(p1))], OP_DRAW, 0),
            ([_line_to_bezier(tuple(a1), tuple(p1)), _line_to_bezier(tuple(p1), tuple(a2))], OP_DRAW, 1),
        ]
        anchors = [(0, 0, (float(p0[0]), float(p0[1]))), (0, 3, (float(p1[0]), float(p1[1])))]
        return _pack_strokes(strokes, is_mm_space=True, anchor_indices=anchors)

    def make_tick_stroke(
        self, box_xyxy_mm: np.ndarray, anchor_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None
    ) -> StrokePrototype:
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        ax, ay = float(anchor_mm[0]), float(anchor_mm[1])
        w, h = abs(x2 - x1), abs(y2 - y1)
        if w >= h and w > 0.1:
            p0, p1 = (x1, ay), (x2, ay)
        elif h > 0.1:
            p0, p1 = (ax, y1), (ax, y2)
        else:
            p0, p1 = (ax, ay - 1.0), (ax, ay + 1.0)
        seg = _line_to_bezier(p0, p1)
        anchors = [(0, 0, p0), (0, 3, p1)]
        return _pack_strokes([([seg], OP_DRAW, 0)], is_mm_space=True, anchor_indices=anchors)

    def make_marker_stroke(
        self, box_xyxy_mm: np.ndarray, anchor_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None
    ) -> StrokePrototype:
        payload = payload or {}
        ax, ay = float(anchor_mm[0]), float(anchor_mm[1])
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        r = float(np.clip(0.35 * min(max(x2 - x1, 0.8), max(y2 - y1, 0.8)), 0.45, 1.5))
        style = str(payload.get("marker", "cross")).lower()
        if style in ("circle", "o", "dot"):
            segs = _arc_beziers(ax, ay, r, r, 0.0, 360.0, n_segs=4)
            # Include center anchor reference via centroid projection
            return _pack_strokes([(segs, OP_DRAW, 0)], is_mm_space=True, anchor_indices=[])
        # Default: crisp hand-drawn 'x' centered exactly at (ax, ay)
        s1 = _line_to_bezier((ax - r, ay - r), (ax + r, ay + r))
        s2 = _line_to_bezier((ax + r, ay - r), (ax - r, ay + r))
        return _pack_strokes([([s1], OP_DRAW, 0), ([s2], OP_DRAW, 0)], is_mm_space=True, anchor_indices=[])

    def make_curve_stroke(
        self, box_xyxy_mm: np.ndarray, anchor_mm: np.ndarray, payload: Optional[Dict[str, Any]] = None
    ) -> StrokePrototype:
        """Build piecewise cubic Bézier passing strictly through constrained plot curve points."""
        payload = payload or {}
        raw_pts = None
        for key in ("curve_mm", "points_mm", "sample_points_mm", "anchors_mm", "waypoints_mm"):
            if key in payload and payload[key] is not None and len(payload[key]) >= 2:
                raw_pts = payload[key]
                break
        if raw_pts is None:
            x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
            raw_pts = [(x1, y2), (float(anchor_mm[0]), float(anchor_mm[1])), (x2, y1)]

        pts = [(float(p[0]), float(p[1])) for p in raw_pts]
        # Preserve every explicit anchor point if polyline is very dense (> 24 pts)
        if len(pts) > 24:
            anchors_raw = payload.get("anchors_mm") or []
            keep: set[int] = {0, len(pts) - 1}
            stride = max(1, len(pts) // 16)
            for idx in range(0, len(pts), stride):
                keep.add(idx)
            pts_arr = np.asarray(pts, dtype=np.float64)
            for anc in anchors_raw:
                anc_arr = np.asarray(anc[:2], dtype=np.float64)
                nearest = int(np.argmin(np.linalg.norm(pts_arr - anc_arr[None, :], axis=-1)))
                keep.add(nearest)
                # Snap nearest knot to exact anchor coordinate if within 0.5 mm
                if float(np.linalg.norm(pts_arr[nearest] - anc_arr)) < 0.5:
                    pts[nearest] = (float(anc_arr[0]), float(anc_arr[1]))
            pts = [pts[i] for i in sorted(keep)]

        segs = _polyline_to_beziers(pts)
        # Pin start and end of every segment to exact curve knots so anchor error == 0
        anchor_indices: List[Tuple[int, int, Tuple[float, float]]] = []
        for s_idx in range(len(segs)):
            anchor_indices.append((s_idx, 0, pts[s_idx]))
            anchor_indices.append((s_idx, 3, pts[s_idx + 1]))
        return _pack_strokes([(segs, OP_DRAW, 0)], is_mm_space=True, anchor_indices=anchor_indices)

    def make_cross_out_stroke(
        self, box_xyxy_mm: np.ndarray, style: str = "double_strike"
    ) -> StrokePrototype:
        """Create explicit Operation.CROSS_OUT correction strokes over a target box."""
        x1, y1, x2, y2 = [float(v) for v in box_xyxy_mm]
        w = max(x2 - x1, 2.0)
        h = max(y2 - y1, 2.0)
        if style == "wave":
            pts = [
                (x1 - 0.05 * w, y1 + 0.55 * h),
                (x1 + 0.25 * w, y1 + 0.30 * h),
                (x1 + 0.50 * w, y1 + 0.70 * h),
                (x1 + 0.75 * w, y1 + 0.32 * h),
                (x2 + 0.05 * w, y1 + 0.52 * h),
            ]
            segs = _polyline_to_beziers(pts)
            return _pack_strokes([(segs, OP_CROSS_OUT, 0)], is_mm_space=True)
        # Double diagonal/horizontal strike-through
        s1 = _line_to_bezier((x1, y1 + 0.35 * h), (x2, y1 + 0.65 * h))
        s2 = _line_to_bezier((x1, y1 + 0.70 * h), (x2, y1 + 0.30 * h))
        return _pack_strokes([([s1], OP_CROSS_OUT, 0), ([s2], OP_CROSS_OUT, 1)], is_mm_space=True)
