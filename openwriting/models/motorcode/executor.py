"""Deterministic MotorCode-to-MotorIR compiler & executor for Route B (MotorCode).

Translates discrete typed MotorCode programs (with R-FSQ gesture codes and
continuous kinematic heads) into Frozen Contract v1.0 ``MotorIR`` segments,
including explicit ``MERGE_NEXT`` cursive stroke merges, ``BOUNDARY_JOIN``
transitions, ``MATH_NODE`` layout alignment, ``PLOT_ANCHOR`` locking, and
explicit ``CROSS_OUT`` corrections.

Also provides ``compile_motor_ir_to_program`` to convert ground-truth
``(DocumentGraph, MotorIR)`` pairs into teacher-forcing MotorCode sequences.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from openwriting.contracts.document_graph import DocumentGraph, EdgeType, NodeType
from openwriting.contracts.motor_ir import (
    NUM_CHANNELS,
    MotorIR,
    Observation,
    Operation,
    default_motor_metadata,
)
from openwriting.models.motorflow.model import (
    _ensure_non_degenerate_draw,
    _map_normalized_bezier_to_box,
    _node_prototype,
)
from openwriting.models.motorflow.sampler import (
    enforce_physical_dynamics,
    project_motor_ir_constraints,
)
from openwriting.models.shared import StrokeBank

from .grammar import ProgramOp, validate_program_ops
from .rfsq import RFSQGestureCodec


@dataclass
class MotorCodeProgram:
    """Typed executable handwriting program emitted by ProgramLM or compiled from MotorIR."""

    ops: List[int]
    variants: List[int]
    rfsq_codes: List[List[int]]
    cont_params: List[Dict[str, Any]]
    node_bindings: List[int] = field(default_factory=list)

    def validate(self, min_glyphs: int = 1) -> Tuple[bool, str]:
        return validate_program_ops(self.ops, min_glyphs=min_glyphs)


def _as_np(val: Any, shape: Tuple[int, ...], default: float = 0.0) -> np.ndarray:
    if val is None:
        return np.full(shape, default, dtype=np.float32)
    if isinstance(val, torch.Tensor):
        arr = val.detach().float().cpu().numpy()
    else:
        arr = np.asarray(val, dtype=np.float32)
    return arr.reshape(shape).astype(np.float32)


def _collect_correction_allowed_nodes(graph: DocumentGraph) -> set[int]:
    """Return node IDs permitted to carry Operation.CROSS_OUT under Contract Invariant 9."""
    allowed: set[int] = set(graph.nodes_of_type(NodeType.CORRECTION).tolist())
    for cid in list(allowed):
        payload = graph.payload[cid]
        tid = payload.get("target_node_id")
        if isinstance(tid, int) and 0 <= tid < graph.num_nodes:
            allowed.add(tid)
    anchored = graph.edges_of_type(EdgeType.ANCHORED_TO)
    for k in range(anchored.shape[1]):
        src, dst = int(anchored[0, k]), int(anchored[1, k])
        if src in allowed and 0 <= dst < graph.num_nodes:
            allowed.add(dst)
    return allowed


def _blend_gesture_into_box(
    rfsq_bez: np.ndarray,
    box_xyxy_mm: np.ndarray,
    rel_offset: np.ndarray,
    scale: np.ndarray,
    anchor_bez: Optional[np.ndarray] = None,
    rfsq_blend: float = 0.14,
    comp_offset_xy: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Combine R-FSQ decoded gesture shape with structural anchor & continuous offset/scale."""
    x0, y0, x1, y1 = [float(v) for v in box_xyxy_mm]
    w = max(x1 - x0, 0.5)
    h = max(y1 - y0, 0.5)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    if anchor_bez is not None:
        # Anchor-guided composition: keep character topology clear while modulating
        # curve handles/trajectory using decoded R-FSQ gesture and continuous params
        mean_rfsq = rfsq_bez.mean(axis=0, keepdims=True)
        centered_rfsq = rfsq_bez - mean_rfsq
        shift_mm = np.array(
            [
                float(rel_offset[0]) * 0.08 * w + comp_offset_xy[0] * 0.04 * w,
                float(rel_offset[1]) * 0.08 * h + comp_offset_xy[1] * 0.04 * h,
            ],
            dtype=np.float32,
        )
        local_scale = np.clip(scale, 0.85, 1.15)
        bez = anchor_bez.copy()
        a_center = bez.mean(axis=0, keepdims=True)
        bez = a_center + (bez - a_center) * local_scale[None, :]
        bez = bez + shift_mm[None, :] + centered_rfsq * (rfsq_blend * np.array([w, h], dtype=np.float32))[None, :]
        return bez.astype(np.float32)

    # Pure R-FSQ gesture placement inside node box
    # rfsq_bez is in [-1.2, 1.2]; map into [0.1, 0.9] of box with offset/scale
    unit = (rfsq_bez / 2.4) + 0.5  # ~ [0, 1]
    sx = float(np.clip(scale[0], 0.4, 1.2))
    sy = float(np.clip(scale[1], 0.4, 1.2))
    dx = float(rel_offset[0]) * 0.25 * w + comp_offset_xy[0] * 0.12 * w
    dy = float(rel_offset[1]) * 0.25 * h + comp_offset_xy[1] * 0.12 * h
    out = np.empty((4, 2), dtype=np.float32)
    out[:, 0] = cx + (unit[:, 0] - 0.5) * w * 0.75 * sx + dx
    out[:, 1] = cy + (unit[:, 1] - 0.5) * h * 0.75 * sy + dy
    return out


class MotorCodeExecutor:
    """Deterministic interpreter compiling MotorCodeProgram -> Contract v1.0 MotorIR."""

    def __init__(self, stroke_bank: Optional[StrokeBank] = None) -> None:
        self.stroke_bank = stroke_bank or StrokeBank(num_variants=4)

    def execute(
        self,
        program: MotorCodeProgram,
        graph: DocumentGraph,
        rfsq_codec: RFSQGestureCodec,
        *,
        seed: int = 42,
        preset: str = "full",
        target_nodes: Optional[Sequence[int]] = None,
        project_constraints: bool = True,
    ) -> MotorIR:
        """Deterministically execute a syntactically valid MotorCodeProgram into MotorIR."""
        ok, reason = program.validate(min_glyphs=0)
        if not ok:
            raise ValueError(f"Cannot execute invalid MotorCodeProgram: {reason}")

        mandatory = (
            [int(n) for n in target_nodes]
            if target_nodes is not None
            else graph.mandatory_node_indices().tolist()
        )
        if not mandatory:
            return MotorIR.empty(
                metadata={
                    "source_provenance": "motorcode_v1",
                    "seed": int(seed),
                    "route": "motorcode",
                }
            )

        cross_out_allowed = _collect_correction_allowed_nodes(graph)
        rfsq_device = next(rfsq_codec.parameters()).device

        # Pre-decode all R-FSQ gesture codes in one vectorized pass
        if program.rfsq_codes:
            codes_t = torch.tensor(
                program.rfsq_codes, dtype=torch.long, device=rfsq_device
            )
            with torch.no_grad():
                decoded_gestures = (
                    rfsq_codec.decode_codes(codes_t).float().cpu().numpy()
                )  # [T, 4, 2]
        else:
            decoded_gestures = np.zeros((0, 4, 2), dtype=np.float32)

        node_ids: List[int] = []
        stroke_ids: List[int] = []
        ops_out: List[int] = []
        beziers: List[np.ndarray] = []
        durations: List[float] = []
        time_warps: List[np.ndarray] = []
        pressures: List[np.ndarray] = []
        tilts: List[np.ndarray] = []
        nib_angles: List[np.ndarray] = []

        stroke_counter = 0
        last_end: Optional[np.ndarray] = None
        last_contact_stroke_id: Optional[int] = None

        realized_nodes: set[int] = set()
        bind_cursor = 0
        active_node_id: Optional[int] = None
        active_variant: int = 0
        active_proto_bez: Optional[np.ndarray] = None
        active_proto_ops: Optional[np.ndarray] = None
        active_proto_sids: Optional[np.ndarray] = None
        active_proto_idx: int = 0
        active_precision: bool = False

        in_component = False
        component_idx = 0
        merge_next_pending = False
        boundary_join_pending = False
        math_context_active = False
        plot_anchor_active = False
        merge_count = 0
        cross_out_count = 0

        def _append_segment(
            nid: int,
            sid: int,
            op_val: int,
            ctrl: np.ndarray,
            dur: float,
            tw: np.ndarray,
            press: np.ndarray,
            tilt: np.ndarray,
            nib: np.ndarray,
        ) -> None:
            nonlocal last_end, last_contact_stroke_id
            node_ids.append(int(nid))
            stroke_ids.append(int(sid))
            ops_out.append(int(op_val))
            beziers.append(ctrl.astype(np.float32))
            durations.append(float(dur))
            time_warps.append(tw.astype(np.float32))
            pressures.append(press.astype(np.float32))
            tilts.append(tilt.astype(np.float32))
            nib_angles.append(nib.astype(np.float32))
            last_end = ctrl[3].astype(np.float32)
            if op_val not in (int(Operation.LIFT), int(Operation.AIR_MOVE)):
                last_contact_stroke_id = int(sid)

        def _emit_air_move(nid: int, target_p0: np.ndarray, fast_join: bool = False) -> None:
            nonlocal stroke_counter
            if last_end is None:
                return
            p0 = last_end.copy()
            p3 = target_p0.astype(np.float32)
            air_bez = np.stack(
                [p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3],
                axis=0,
            ).astype(np.float32)
            _append_segment(
                nid=nid,
                sid=stroke_counter,
                op_val=int(Operation.AIR_MOVE),
                ctrl=air_bez,
                dur=22.0 if fast_join else 45.0,
                tw=np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32),
                press=np.zeros((4,), dtype=np.float32),
                tilt=np.zeros((4, 2), dtype=np.float32),
                nib=np.zeros((4,), dtype=np.float32),
            )
            stroke_counter += 1

        def _bind_next_node(prefer_types: Optional[set[int]] = None) -> int:
            nonlocal bind_cursor
            if program.node_bindings and bind_cursor < len(program.node_bindings):
                nid = int(program.node_bindings[bind_cursor])
                bind_cursor += 1
                return nid
            if prefer_types is not None:
                for cand in mandatory:
                    if cand not in realized_nodes and int(graph.node_type[cand]) in prefer_types:
                        return cand
            for cand in mandatory:
                if cand not in realized_nodes:
                    return cand
            # Fallback if program emits extra glyphs beyond mandatory count
            nid = mandatory[bind_cursor % len(mandatory)]
            bind_cursor += 1
            return nid

        def _load_node_anchor(nid: int, variant_id: int) -> None:
            nonlocal active_proto_bez, active_proto_ops, active_proto_sids, active_proto_idx, active_precision
            nt = int(graph.node_type[nid])
            box = graph.box_xyxy_mm[nid]
            proto = _node_prototype(self.stroke_bank, graph, nid, variant_id)
            active_proto_bez = (
                proto.bezier.copy()
                if proto.is_mm_space
                else _map_normalized_bezier_to_box(proto.bezier, box)
            )
            active_proto_ops = proto.operation.copy()
            active_proto_sids = proto.stroke_id.copy()
            active_proto_idx = 0
            active_precision = nt in (
                int(NodeType.CURVE),
                int(NodeType.MARKER),
                int(NodeType.AXIS),
                int(NodeType.TICK),
                int(NodeType.RULE),
            )

        def _extract_step_kinematics(
            step_idx: int,
        ) -> Tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            cp = program.cont_params[step_idx] if step_idx < len(program.cont_params) else {}
            rel_offset = _as_np(cp.get("rel_offset"), (2,), 0.0)
            scale = _as_np(cp.get("scale"), (2,), 1.0)
            dur_arr = _as_np(cp.get("duration_ms"), (1,), 80.0)
            dur = float(np.clip(dur_arr[0], 5.0, 2000.0))
            tw = _as_np(cp.get("time_warp"), (4,), 0.5)
            press = _as_np(cp.get("pressure"), (4,), 0.6)
            tilt = _as_np(cp.get("tilt_xy"), (4, 2), 0.0)
            nib = _as_np(cp.get("nib_angle"), (4,), 0.35)
            return rel_offset, scale, dur, tw, press, tilt, nib

        def _emit_remaining_anchor_strokes(nid: int, step_idx: int) -> None:
            """Flush remaining multi-stroke anchor segments of the currently bound node."""
            nonlocal active_proto_idx, stroke_counter
            if active_proto_bez is None or active_proto_ops is None or active_proto_sids is None:
                return
            rel_offset, scale, dur, tw, press, tilt, nib = _extract_step_kinematics(step_idx)
            nt = int(graph.node_type[nid])
            box = graph.box_xyxy_mm[nid]
            rfsq_bez = decoded_gestures[step_idx] if step_idx < len(decoded_gestures) else np.zeros((4, 2), dtype=np.float32)

            prev_psid = (
                int(active_proto_sids[active_proto_idx - 1])
                if active_proto_idx > 0
                else None
            )
            cur_sid = last_contact_stroke_id if last_contact_stroke_id is not None else stroke_counter

            while active_proto_idx < active_proto_bez.shape[0]:
                k = active_proto_idx
                psid = int(active_proto_sids[k])
                a_bez = active_proto_bez[k]
                a_op = int(active_proto_ops[k])
                if nt == int(NodeType.CORRECTION):
                    a_op = int(Operation.CROSS_OUT)

                if active_precision:
                    ctrl = a_bez.copy()
                else:
                    ctrl = _blend_gesture_into_box(
                        rfsq_bez=rfsq_bez,
                        box_xyxy_mm=box,
                        rel_offset=rel_offset,
                        scale=scale,
                        anchor_bez=a_bez,
                    )
                if a_op in (int(Operation.DRAW), int(Operation.RETRACE), int(Operation.CROSS_OUT)):
                    ctrl = _ensure_non_degenerate_draw(ctrl, box)

                if prev_psid is None or psid != prev_psid:
                    _emit_air_move(nid, ctrl[0])
                    cur_sid = stroke_counter
                    stroke_counter += 1
                    prev_psid = psid

                _append_segment(nid, cur_sid, a_op, ctrl, dur, tw, press, tilt, nib)
                realized_nodes.add(nid)
                active_proto_idx += 1

        # Execute each opcode in program order
        for step_idx, op_val in enumerate(program.ops):
            op = ProgramOp(int(op_val))
            if op in (ProgramOp.BOS, ProgramOp.PAD):
                continue
            if op == ProgramOp.EOS:
                break

            if op == ProgramOp.BOUNDARY_JOIN:
                boundary_join_pending = True
                continue

            if op == ProgramOp.MATH_NODE:
                math_context_active = True
                continue

            if op == ProgramOp.PLOT_ANCHOR:
                plot_anchor_active = True
                continue

            if op == ProgramOp.BEGIN_GLYPH:
                prefer = None
                if math_context_active:
                    prefer = {
                        int(NodeType.RULE),
                        int(NodeType.FRACTION),
                        int(NodeType.ROOT),
                        int(NodeType.SUPERSCRIPT),
                        int(NodeType.SUBSCRIPT),
                        int(NodeType.GLYPH),
                    }
                active_node_id = _bind_next_node(prefer_types=prefer)
                active_variant = 0
                in_component = False
                component_idx = 0
                merge_next_pending = False
                _load_node_anchor(active_node_id, active_variant)
                continue

            if op == ProgramOp.SELECT_VARIANT:
                active_variant = (
                    int(program.variants[step_idx])
                    if step_idx < len(program.variants)
                    else 0
                )
                if active_node_id is not None:
                    _load_node_anchor(active_node_id, active_variant)
                continue

            if op == ProgramOp.COMPONENT:
                in_component = True
                component_idx += 1
                continue

            if op == ProgramOp.END_COMPONENT:
                in_component = False
                continue

            if op == ProgramOp.MERGE_NEXT:
                merge_next_pending = True
                continue

            if op == ProgramOp.GESTURE:
                rel_offset, scale, dur, tw, press, tilt, nib = _extract_step_kinematics(step_idx)
                rfsq_bez = (
                    decoded_gestures[step_idx]
                    if step_idx < len(decoded_gestures)
                    else np.zeros((4, 2), dtype=np.float32)
                )

                # Standalone gesture directly following MATH_NODE or PLOT_ANCHOR
                standalone_node = active_node_id is None
                if standalone_node:
                    if plot_anchor_active:
                        nid = _bind_next_node(
                            prefer_types={
                                int(NodeType.CURVE),
                                int(NodeType.MARKER),
                                int(NodeType.AXIS),
                                int(NodeType.TICK),
                            }
                        )
                    elif math_context_active:
                        nid = _bind_next_node(
                            prefer_types={
                                int(NodeType.RULE),
                                int(NodeType.FRACTION),
                                int(NodeType.ROOT),
                                int(NodeType.GLYPH),
                            }
                        )
                    else:
                        nid = _bind_next_node()
                    _load_node_anchor(nid, 0)
                else:
                    nid = active_node_id

                nt = int(graph.node_type[nid])
                box = graph.box_xyxy_mm[nid]
                comp_off = (
                    (-0.5 if component_idx % 2 == 1 else 0.5, 0.0)
                    if in_component
                    else (0.0, 0.0)
                )

                anchor_bez = None
                seg_op = int(Operation.DRAW)
                if active_proto_bez is not None and active_proto_idx < active_proto_bez.shape[0]:
                    anchor_bez = active_proto_bez[active_proto_idx]
                    assert active_proto_ops is not None
                    seg_op = int(active_proto_ops[active_proto_idx])
                    active_proto_idx += 1

                if nt == int(NodeType.CORRECTION):
                    seg_op = int(Operation.CROSS_OUT)
                    cross_out_count += 1

                if active_precision and anchor_bez is not None:
                    ctrl = anchor_bez.copy()
                else:
                    ctrl = _blend_gesture_into_box(
                        rfsq_bez=rfsq_bez,
                        box_xyxy_mm=box,
                        rel_offset=rel_offset,
                        scale=scale,
                        anchor_bez=anchor_bez,
                        comp_offset_xy=comp_off,
                    )

                # Explicit cursive stroke merge: keep same stroke_id and stitch start to last_end!
                if merge_next_pending and last_end is not None and last_contact_stroke_id is not None and not active_precision:
                    sid = last_contact_stroke_id
                    p0 = last_end.copy()
                    p3 = ctrl[3].copy()
                    p1 = p0 + 0.35 * (ctrl[1] - p0)
                    p2 = p3 + 0.35 * (ctrl[2] - p3)
                    ctrl = np.stack([p0, p1, p2, p3], axis=0).astype(np.float32)
                    merge_next_pending = False
                    merge_count += 1
                else:
                    _emit_air_move(nid, ctrl[0], fast_join=boundary_join_pending)
                    boundary_join_pending = False
                    merge_next_pending = False
                    sid = stroke_counter
                    stroke_counter += 1

                if seg_op in (
                    int(Operation.DRAW),
                    int(Operation.RETRACE),
                    int(Operation.CROSS_OUT),
                ):
                    ctrl = _ensure_non_degenerate_draw(ctrl, box)

                _append_segment(nid, sid, seg_op, ctrl, dur, tw, press, tilt, nib)
                realized_nodes.add(nid)

                if standalone_node:
                    _emit_remaining_anchor_strokes(nid, step_idx)
                    plot_anchor_active = False
                    math_context_active = False
                continue

            if op == ProgramOp.CROSS_OUT:
                rel_offset, scale, dur, tw, press, tilt, nib = _extract_step_kinematics(step_idx)
                # Bind to explicit CORRECTION node if available, else active node
                target_nid = active_node_id
                if target_nid is None or target_nid not in cross_out_allowed:
                    corr_candidates = [
                        c for c in mandatory if int(graph.node_type[c]) == int(NodeType.CORRECTION)
                    ]
                    if corr_candidates:
                        target_nid = corr_candidates[0]
                    elif cross_out_allowed:
                        target_nid = min(cross_out_allowed)
                    elif target_nid is None:
                        target_nid = mandatory[0]

                box = graph.box_xyxy_mm[target_nid]
                cross_proto = self.stroke_bank.make_cross_out_stroke(box)
                # Only emit Operation.CROSS_OUT if explicitly authorized by Contract Invariant 9
                emit_op = (
                    int(Operation.CROSS_OUT)
                    if target_nid in cross_out_allowed
                    else int(Operation.RETRACE)
                )
                if emit_op == int(Operation.CROSS_OUT):
                    cross_out_count += 1

                for k in range(cross_proto.bezier.shape[0]):
                    ctrl = _ensure_non_degenerate_draw(cross_proto.bezier[k], box)
                    _emit_air_move(target_nid, ctrl[0])
                    sid = stroke_counter
                    stroke_counter += 1
                    _append_segment(target_nid, sid, emit_op, ctrl, dur, tw, press, tilt, nib)
                realized_nodes.add(target_nid)
                continue

            if op == ProgramOp.END_GLYPH:
                if active_node_id is not None:
                    _emit_remaining_anchor_strokes(active_node_id, step_idx)
                active_node_id = None
                active_proto_bez = None
                active_proto_ops = None
                active_proto_sids = None
                active_proto_idx = 0
                math_context_active = False
                plot_anchor_active = False
                continue

        # Realize any remaining mandatory nodes not yet covered by the program length
        last_step_idx = max(len(program.cont_params) - 1, 0)
        for nid in mandatory:
            if nid in realized_nodes:
                continue
            _load_node_anchor(nid, active_variant)
            _emit_remaining_anchor_strokes(nid, last_step_idx)

        dur_arr, tw_arr, press_arr = enforce_physical_dynamics(
            np.asarray(durations, dtype=np.float32),
            np.stack(time_warps, axis=0).astype(np.float32),
            np.stack(pressures, axis=0).astype(np.float32),
            np.asarray(ops_out, dtype=np.uint8),
        )
        num_seg = len(node_ids)
        motor_ir = MotorIR(
            node_id=np.asarray(node_ids, dtype=np.int32),
            stroke_id=np.asarray(stroke_ids, dtype=np.int32),
            operation=np.asarray(ops_out, dtype=np.uint8),
            bezier_mm=np.stack(beziers, axis=0).astype(np.float32),
            duration_ms=dur_arr,
            time_warp=tw_arr,
            pressure=press_arr,
            tilt_xy=np.stack(tilts, axis=0).astype(np.float32),
            nib_angle=np.stack(nib_angles, axis=0).astype(np.float32),
            observation=np.full(
                (num_seg, NUM_CHANNELS), int(Observation.GENERATED), dtype=np.uint8
            ),
            confidence=np.full((num_seg, NUM_CHANNELS), 0.90, dtype=np.float32),
            metadata=default_motor_metadata(
                {
                    "source_provenance": "motorcode_v1",
                    "seed": int(seed),
                    "route": "motorcode",
                    "preset": preset,
                    "program_len": len(program.ops),
                    "stroke_merges": merge_count,
                    "cross_out_ops": cross_out_count,
                }
            ),
        )
        if project_constraints:
            motor_ir = project_motor_ir_constraints(motor_ir, graph)
            for i in range(motor_ir.num_segments):
                if int(motor_ir.operation[i]) in (
                    int(Operation.DRAW),
                    int(Operation.RETRACE),
                    int(Operation.CROSS_OUT),
                ):
                    motor_ir.bezier_mm[i] = _ensure_non_degenerate_draw(
                        motor_ir.bezier_mm[i],
                        graph.box_xyxy_mm[int(motor_ir.node_id[i])],
                    )
        return motor_ir

    def execute_chunked(
        self,
        programs: Sequence[MotorCodeProgram],
        chunk_node_lists: Sequence[Sequence[int]],
        graph: DocumentGraph,
        rfsq_codec: RFSQGestureCodec,
        *,
        seed: int = 42,
        preset: str = "full",
        use_cache: bool = True,
    ) -> MotorIR:
        """Execute line/region-chunked MotorCode programs and assemble full-page MotorIR."""
        assert len(programs) == len(chunk_node_lists)
        if not programs:
            return MotorIR.empty(
                metadata={
                    "source_provenance": "motorcode_v1",
                    "seed": int(seed),
                    "route": "motorcode",
                    "preset": preset,
                    "num_chunks": 0,
                    "kv_cache": use_cache,
                }
            )

        pieces: List[MotorIR] = []
        total_prog_len = 0
        total_merges = 0
        total_cross_outs = 0
        last_chunk_end: Optional[np.ndarray] = None

        for idx, (prog, nodes) in enumerate(zip(programs, chunk_node_lists)):
            if not nodes:
                continue
            chunk_ir = self.execute(
                program=prog,
                graph=graph,
                rfsq_codec=rfsq_codec,
                seed=seed + idx * 10007,
                preset=preset,
                target_nodes=nodes,
                project_constraints=False,
            )
            if chunk_ir.num_segments == 0:
                continue
            # Insert clean zero-pressure AIR_MOVE bridge between consecutive chunks
            if last_chunk_end is not None:
                p0 = last_chunk_end.copy()
                p3 = chunk_ir.bezier_mm[0, 0].copy()
                air_bez = np.stack(
                    [p0, p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0, p3],
                    axis=0,
                ).astype(np.float32)
                bridge = MotorIR(
                    node_id=np.array([int(chunk_ir.node_id[0])], dtype=np.int32),
                    stroke_id=np.array([0], dtype=np.int32),
                    operation=np.array([int(Operation.AIR_MOVE)], dtype=np.uint8),
                    bezier_mm=air_bez[None, :, :],
                    duration_ms=np.array([55.0], dtype=np.float32),
                    time_warp=np.array([[0.0, 0.33, 0.67, 1.0]], dtype=np.float32),
                    pressure=np.zeros((1, 4), dtype=np.float32),
                    tilt_xy=np.zeros((1, 4, 2), dtype=np.float32),
                    nib_angle=np.zeros((1, 4), dtype=np.float32),
                    observation=np.full(
                        (1, NUM_CHANNELS), int(Observation.GENERATED), dtype=np.uint8
                    ),
                    confidence=np.full((1, NUM_CHANNELS), 0.90, dtype=np.float32),
                )
                pieces.append(bridge)
            pieces.append(chunk_ir)
            last_chunk_end = chunk_ir.bezier_mm[-1, 3].copy()
            total_prog_len += len(prog.ops)
            total_merges += int(chunk_ir.metadata.get("stroke_merges", 0))
            total_cross_outs += int(chunk_ir.metadata.get("cross_out_ops", 0))

        if not pieces:
            return MotorIR.empty(
                metadata={
                    "source_provenance": "motorcode_v1",
                    "seed": int(seed),
                    "route": "motorcode",
                }
            )

        merged = MotorIR.concat(
            pieces,
            reindex_strokes=True,
            metadata=default_motor_metadata(
                {
                    "source_provenance": "motorcode_v1",
                    "seed": int(seed),
                    "route": "motorcode",
                    "preset": preset,
                    "chunked": True,
                    "num_chunks": len(programs),
                    "kv_cache": use_cache,
                    "program_len": total_prog_len,
                    "stroke_merges": total_merges,
                    "cross_out_ops": total_cross_outs,
                }
            ),
        )
        merged = project_motor_ir_constraints(merged, graph)
        for i in range(merged.num_segments):
            if int(merged.operation[i]) in (
                int(Operation.DRAW),
                int(Operation.RETRACE),
                int(Operation.CROSS_OUT),
            ):
                merged.bezier_mm[i] = _ensure_non_degenerate_draw(
                    merged.bezier_mm[i],
                    graph.box_xyxy_mm[int(merged.node_id[i])],
                )
        return merged


def compile_motor_ir_to_program(
    graph: DocumentGraph,
    motor_ir: MotorIR,
    rfsq_codec: RFSQGestureCodec,
    *,
    max_steps: int = 512,
) -> Dict[str, torch.Tensor]:
    """Compile a ground-truth (DocumentGraph, MotorIR) pair into teacher-forcing tensors.

    Produces a 100% grammar-valid opcode sequence with R-FSQ gesture codes and
    aligned continuous kinematic targets + observation masks.
    """
    device = next(rfsq_codec.parameters()).device
    dtype = next(rfsq_codec.parameters()).dtype
    num_stages = rfsq_codec.num_stages

    # Group contact segments by node_id in execution order
    grouped: List[Tuple[int, List[int]]] = []
    for s in range(motor_ir.num_segments):
        op_s = int(motor_ir.operation[s])
        if op_s in (int(Operation.LIFT), int(Operation.AIR_MOVE)):
            continue
        nid = int(motor_ir.node_id[s])
        if grouped and grouped[-1][0] == nid:
            grouped[-1][1].append(s)
        else:
            grouped.append((nid, [s]))

    ops: List[int] = [int(ProgramOp.BOS)]
    variants: List[int] = [0]
    codes: List[List[int]] = [[0] * num_stages]
    rel_offsets: List[np.ndarray] = [np.zeros(2, dtype=np.float32)]
    scales: List[np.ndarray] = [np.ones(2, dtype=np.float32)]
    durations: List[float] = [60.0]
    time_warps: List[np.ndarray] = [np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32)]
    pressures: List[np.ndarray] = [np.full(4, 0.5, dtype=np.float32)]
    tilts: List[np.ndarray] = [np.zeros((4, 2), dtype=np.float32)]
    nibs: List[np.ndarray] = [np.zeros(4, dtype=np.float32)]
    obs_list: List[np.ndarray] = [np.zeros(NUM_CHANNELS, dtype=np.int64)]
    canon_beziers: List[np.ndarray] = []

    def _push_control(op_id: int, variant_id: int = 0) -> None:
        ops.append(op_id)
        variants.append(variant_id)
        codes.append([0] * num_stages)
        rel_offsets.append(np.zeros(2, dtype=np.float32))
        scales.append(np.ones(2, dtype=np.float32))
        durations.append(50.0)
        time_warps.append(np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32))
        pressures.append(np.full(4, 0.5, dtype=np.float32))
        tilts.append(np.zeros((4, 2), dtype=np.float32))
        nibs.append(np.zeros(4, dtype=np.float32))
        obs_list.append(np.zeros(NUM_CHANNELS, dtype=np.int64))

    for g_idx, (nid, seg_indices) in enumerate(grouped):
        if len(ops) + 6 >= max_steps:
            break
        nt = int(graph.node_type[nid]) if 0 <= nid < graph.num_nodes else int(NodeType.GLYPH)
        box = graph.box_xyxy_mm[nid] if 0 <= nid < graph.num_nodes else np.array([0, 0, 10, 10], dtype=np.float32)
        x0, y0, x1, y1 = [float(v) for v in box]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        bw, bh = max(x1 - x0, 1.0), max(y1 - y0, 1.0)

        # Prefix math / plot marker when appropriate
        if nt in (int(NodeType.CURVE), int(NodeType.MARKER)) and len(seg_indices) == 1:
            _push_control(int(ProgramOp.PLOT_ANCHOR))
            seg_i = seg_indices[0]
            bez = motor_ir.bezier_mm[seg_i]
            bez_c = np.clip((bez - np.array([cx, cy])) / np.array([0.5 * bw, 0.5 * bh]), -1.2, 1.2)
            canon_beziers.append(bez_c.astype(np.float32))
            with torch.no_grad():
                c_t, _ = rfsq_codec.encode(
                    torch.from_numpy(bez_c.astype(np.float32)).to(device=device, dtype=dtype)
                )
            ops.append(int(ProgramOp.GESTURE))
            variants.append(0)
            codes.append(c_t.cpu().tolist())
            rel_offsets.append(np.zeros(2, dtype=np.float32))
            scales.append(np.ones(2, dtype=np.float32))
            durations.append(float(motor_ir.duration_ms[seg_i]))
            time_warps.append(motor_ir.time_warp[seg_i].astype(np.float32))
            pressures.append(motor_ir.pressure[seg_i].astype(np.float32))
            tilts.append(motor_ir.tilt_xy[seg_i].astype(np.float32))
            nibs.append(motor_ir.nib_angle[seg_i].astype(np.float32))
            obs_list.append(motor_ir.observation[seg_i].astype(np.int64))
            continue

        if g_idx > 0 and len(ops) + 6 < max_steps:
            # Occasionally emit BOUNDARY_JOIN between consecutive glyphs
            if nt == int(NodeType.GLYPH):
                _push_control(int(ProgramOp.BOUNDARY_JOIN))

        _push_control(int(ProgramOp.BEGIN_GLYPH))
        _push_control(int(ProgramOp.SELECT_VARIANT), variant_id=0)

        emitted_in_glyph = False
        prev_sid: Optional[int] = None
        for seg_i in seg_indices:
            if len(ops) + 4 >= max_steps:
                break
            op_s = int(motor_ir.operation[seg_i])
            sid_s = int(motor_ir.stroke_id[seg_i])
            bez = motor_ir.bezier_mm[seg_i]
            b_mean = bez.mean(axis=0)
            rel_off = np.clip(
                np.array([(b_mean[0] - cx) / bw, (b_mean[1] - cy) / bh], dtype=np.float32),
                -0.45,
                0.45,
            )
            span = np.maximum(bez.max(axis=0) - bez.min(axis=0), 0.2)
            sc = np.clip(
                np.array([span[0] / bw, span[1] / bh], dtype=np.float32),
                0.25,
                2.0,
            )
            bez_c = np.clip(
                (bez - b_mean[None, :]) / (0.5 * span[None, :]),
                -1.2,
                1.2,
            ).astype(np.float32)
            canon_beziers.append(bez_c)
            with torch.no_grad():
                c_t, _ = rfsq_codec.encode(
                    torch.from_numpy(bez_c).to(device=device, dtype=dtype)
                )

            if op_s == int(Operation.CROSS_OUT) and emitted_in_glyph:
                step_op = int(ProgramOp.CROSS_OUT)
            else:
                if emitted_in_glyph and prev_sid is not None and sid_s == prev_sid and len(ops) + 4 < max_steps:
                    _push_control(int(ProgramOp.MERGE_NEXT))
                step_op = int(ProgramOp.GESTURE)

            ops.append(step_op)
            variants.append(0)
            codes.append(c_t.cpu().tolist())
            rel_offsets.append(rel_off)
            scales.append(sc)
            durations.append(float(motor_ir.duration_ms[seg_i]))
            time_warps.append(motor_ir.time_warp[seg_i].astype(np.float32))
            pressures.append(motor_ir.pressure[seg_i].astype(np.float32))
            tilts.append(motor_ir.tilt_xy[seg_i].astype(np.float32))
            nibs.append(motor_ir.nib_angle[seg_i].astype(np.float32))
            obs_list.append(motor_ir.observation[seg_i].astype(np.int64))
            emitted_in_glyph = True
            prev_sid = sid_s

        if not emitted_in_glyph:
            _push_control(int(ProgramOp.GESTURE))
        _push_control(int(ProgramOp.END_GLYPH))

    _push_control(int(ProgramOp.EOS))

    canon_tensor = (
        torch.from_numpy(np.stack(canon_beziers, axis=0)).to(device=device, dtype=dtype)
        if canon_beziers
        else torch.zeros((1, 4, 2), device=device, dtype=dtype)
    )

    return {
        "ops": torch.tensor([ops], dtype=torch.long, device=device),
        "variants": torch.tensor([variants], dtype=torch.long, device=device),
        "rfsq_codes": torch.tensor([codes], dtype=torch.long, device=device),
        "rel_offset": torch.from_numpy(np.stack(rel_offsets, axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=dtype),
        "scale": torch.from_numpy(np.stack(scales, axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=dtype),
        "duration_ms": torch.tensor([durations], dtype=dtype, device=device),
        "time_warp": torch.from_numpy(np.stack(time_warps, axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=dtype),
        "pressure": torch.from_numpy(np.stack(pressures, axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=dtype),
        "tilt_xy": torch.from_numpy(np.stack(tilts, axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=dtype),
        "nib_angle": torch.from_numpy(np.stack(nibs, axis=0))
        .unsqueeze(0)
        .to(device=device, dtype=dtype),
        "observation": torch.from_numpy(np.stack(obs_list, axis=0))
        .unsqueeze(0)
        .to(device=device),
        "canon_beziers": canon_tensor,
    }
