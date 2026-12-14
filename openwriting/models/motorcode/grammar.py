"""Typed executable handwriting program vocabulary & hard logit grammar mask for Route B (MotorCode).

Enforces syntactic validity during autoregressive decoding via a deterministic
finite-state automaton (FSA) that masks illegal opcodes to ``-inf`` at every step,
guaranteeing 100% syntactically valid, balanced, executable programs.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Sequence, Tuple

import torch


class ProgramOp(IntEnum):
    """Typed executable MotorCode opcode vocabulary."""

    PAD = 0
    BOS = 1
    EOS = 2
    BEGIN_GLYPH = 3
    END_GLYPH = 4
    SELECT_VARIANT = 5
    COMPONENT = 6
    END_COMPONENT = 7
    GESTURE = 8
    MERGE_NEXT = 9
    BOUNDARY_JOIN = 10
    MATH_NODE = 11
    PLOT_ANCHOR = 12
    CROSS_OUT = 13


NUM_PROGRAM_OPS = len(ProgramOp)


class GrammarPhase(IntEnum):
    """Finite-state automaton phases governing legal next MotorCode opcodes."""

    START = 0  # Expect BOS
    TOP_LEVEL = 1  # Outside glyph/component; ready for next top-level construct or EOS
    EXPECT_GLYPH = 2  # After BOUNDARY_JOIN; must emit BEGIN_GLYPH
    IN_GLYPH_START = 3  # Just emitted BEGIN_GLYPH; must emit SELECT_VARIANT
    IN_GLYPH_EMPTY = 4  # After SELECT_VARIANT; must emit >=1 gesture/component/cross_out
    IN_GLYPH_BODY = 5  # Inside glyph with >=1 emitted element (after END_COMPONENT/CROSS_OUT)
    IN_GLYPH_AFTER_GESTURE = 6  # Inside glyph right after GESTURE (allows MERGE_NEXT)
    AFTER_MERGE_IN_GLYPH = 7  # After MERGE_NEXT in glyph; must emit GESTURE
    IN_COMPONENT_START = 8  # Just emitted COMPONENT; must emit GESTURE
    IN_COMPONENT_BODY = 9  # Inside component with >=1 GESTURE (allows MERGE_NEXT/END_COMPONENT)
    AFTER_MERGE_IN_COMPONENT = 10  # After MERGE_NEXT in component; must emit GESTURE
    EXPECT_MATH_BODY = 11  # After MATH_NODE; must emit GESTURE or BEGIN_GLYPH
    EXPECT_PLOT_GESTURE = 12  # After PLOT_ANCHOR; must emit GESTURE
    DONE = 13  # Emitted EOS; only PAD allowed


@dataclass
class GrammarState:
    """Mutable FSA state for one MotorCode sequence."""

    phase: GrammarPhase = GrammarPhase.START
    in_glyph: bool = False
    in_component: bool = False
    glyph_has_content: bool = False
    glyph_count: int = 0
    total_gestures: int = 0
    min_glyphs: int = 1
    max_glyphs: int = 512
    steps_in_glyph: int = 0
    max_steps_per_glyph: int = 24
    steps_in_component: int = 0
    max_steps_per_component: int = 8
    allow_cross_out: bool = True

    def clone(self) -> "GrammarState":
        return GrammarState(
            phase=self.phase,
            in_glyph=self.in_glyph,
            in_component=self.in_component,
            glyph_has_content=self.glyph_has_content,
            glyph_count=self.glyph_count,
            total_gestures=self.total_gestures,
            min_glyphs=self.min_glyphs,
            max_glyphs=self.max_glyphs,
            steps_in_glyph=self.steps_in_glyph,
            max_steps_per_glyph=self.max_steps_per_glyph,
            steps_in_component=self.steps_in_component,
            max_steps_per_component=self.max_steps_per_component,
            allow_cross_out=self.allow_cross_out,
        )

    def min_steps_to_close(self) -> int:
        """Exact minimum tokens required from current state to cleanly reach EOS
        with glyph_count >= min_glyphs along the deterministic closing path.
        """
        p = self.phase
        if p == GrammarPhase.DONE:
            return 0
        if p == GrammarPhase.START:
            return 1 + 4 * max(0, self.min_glyphs) + 1
        if p == GrammarPhase.TOP_LEVEL:
            rem_glyphs = max(0, self.min_glyphs - self.glyph_count)
            return 4 * rem_glyphs + 1

        # All remaining phases are inside or committed to producing one glyph/construct
        rem_after = max(0, self.min_glyphs - (self.glyph_count + 1))
        tail = 4 * rem_after + 1
        if p == GrammarPhase.EXPECT_GLYPH:
            return 4 + tail  # BEGIN_GLYPH + SELECT_VARIANT + GESTURE + END_GLYPH + tail
        if p == GrammarPhase.IN_GLYPH_START:
            return 3 + tail  # SELECT_VARIANT + GESTURE + END_GLYPH + tail
        if p == GrammarPhase.IN_GLYPH_EMPTY:
            return 2 + tail  # GESTURE + END_GLYPH + tail
        if p in (GrammarPhase.IN_GLYPH_BODY, GrammarPhase.IN_GLYPH_AFTER_GESTURE):
            return 1 + tail  # END_GLYPH + tail
        if p == GrammarPhase.AFTER_MERGE_IN_GLYPH:
            return 2 + tail  # GESTURE + END_GLYPH + tail
        if p == GrammarPhase.IN_COMPONENT_START:
            return 3 + tail  # GESTURE + END_COMPONENT + END_GLYPH + tail
        if p == GrammarPhase.IN_COMPONENT_BODY:
            return 2 + tail  # END_COMPONENT + END_GLYPH + tail
        if p == GrammarPhase.AFTER_MERGE_IN_COMPONENT:
            return 3 + tail  # GESTURE + END_COMPONENT + END_GLYPH + tail
        if p in (GrammarPhase.EXPECT_MATH_BODY, GrammarPhase.EXPECT_PLOT_GESTURE):
            return 1 + tail  # GESTURE + tail
        return 1

    def _raw_allowed_ops(self) -> List[int]:
        """Return structurally legal next ops ignoring sequence length budget."""
        p = self.phase
        if p == GrammarPhase.DONE:
            return [int(ProgramOp.PAD)]
        if p == GrammarPhase.START:
            return [int(ProgramOp.BOS)]

        if p == GrammarPhase.TOP_LEVEL:
            ops: List[int] = []
            if self.glyph_count < self.max_glyphs:
                ops.append(int(ProgramOp.BEGIN_GLYPH))
                ops.append(int(ProgramOp.MATH_NODE))
                ops.append(int(ProgramOp.PLOT_ANCHOR))
                if self.glyph_count > 0:
                    ops.append(int(ProgramOp.BOUNDARY_JOIN))
            if self.allow_cross_out and self.glyph_count > 0:
                ops.append(int(ProgramOp.CROSS_OUT))
            if self.glyph_count >= self.min_glyphs or not ops:
                ops.append(int(ProgramOp.EOS))
            return ops

        if p == GrammarPhase.EXPECT_GLYPH:
            return [int(ProgramOp.BEGIN_GLYPH)]

        if p == GrammarPhase.IN_GLYPH_START:
            return [int(ProgramOp.SELECT_VARIANT)]

        if p == GrammarPhase.IN_GLYPH_EMPTY:
            ops = [int(ProgramOp.GESTURE)]
            if self.steps_in_glyph + 3 <= self.max_steps_per_glyph:
                ops.append(int(ProgramOp.COMPONENT))
            return ops

        if p == GrammarPhase.IN_GLYPH_BODY:
            if self.steps_in_glyph >= self.max_steps_per_glyph:
                return [int(ProgramOp.END_GLYPH)]
            ops = [int(ProgramOp.END_GLYPH), int(ProgramOp.GESTURE)]
            if self.steps_in_glyph + 3 <= self.max_steps_per_glyph:
                ops.append(int(ProgramOp.COMPONENT))
            if self.allow_cross_out:
                ops.append(int(ProgramOp.CROSS_OUT))
            return ops

        if p == GrammarPhase.IN_GLYPH_AFTER_GESTURE:
            if self.steps_in_glyph >= self.max_steps_per_glyph:
                return [int(ProgramOp.END_GLYPH)]
            ops = [int(ProgramOp.END_GLYPH), int(ProgramOp.GESTURE)]
            if self.steps_in_glyph + 2 <= self.max_steps_per_glyph:
                ops.append(int(ProgramOp.MERGE_NEXT))
            if self.steps_in_glyph + 3 <= self.max_steps_per_glyph:
                ops.append(int(ProgramOp.COMPONENT))
            if self.allow_cross_out:
                ops.append(int(ProgramOp.CROSS_OUT))
            return ops

        if p == GrammarPhase.AFTER_MERGE_IN_GLYPH:
            return [int(ProgramOp.GESTURE)]

        if p == GrammarPhase.IN_COMPONENT_START:
            return [int(ProgramOp.GESTURE)]

        if p == GrammarPhase.IN_COMPONENT_BODY:
            if (
                self.steps_in_component >= self.max_steps_per_component
                or self.steps_in_glyph >= self.max_steps_per_glyph - 1
            ):
                return [int(ProgramOp.END_COMPONENT)]
            ops = [int(ProgramOp.END_COMPONENT), int(ProgramOp.GESTURE)]
            if (
                self.steps_in_component + 2 <= self.max_steps_per_component
                and self.steps_in_glyph + 3 <= self.max_steps_per_glyph
            ):
                ops.append(int(ProgramOp.MERGE_NEXT))
            return ops

        if p == GrammarPhase.AFTER_MERGE_IN_COMPONENT:
            return [int(ProgramOp.GESTURE)]

        if p == GrammarPhase.EXPECT_MATH_BODY:
            return [int(ProgramOp.GESTURE), int(ProgramOp.BEGIN_GLYPH)]

        if p == GrammarPhase.EXPECT_PLOT_GESTURE:
            return [int(ProgramOp.GESTURE)]

        return [int(ProgramOp.EOS)]

    def allowed_ops(self, remaining_steps: Optional[int] = None) -> List[int]:
        """Return list of strictly legal ProgramOp ids from current state.

        When ``remaining_steps`` is given (number of tokens still to be generated
        including the current step), filters candidates by exact 1-step lookahead
        ``next_state.min_steps_to_close() <= remaining_steps - 1``, proving by
        induction that EVERY rollout terminates cleanly with balanced blocks and EOS.
        """
        raw = self._raw_allowed_ops()
        if remaining_steps is None or self.phase in (GrammarPhase.DONE, GrammarPhase.START):
            return raw

        feasible: List[int] = []
        for op_id in raw:
            nxt = self.clone()
            nxt.step(op_id)
            if nxt.min_steps_to_close() <= remaining_steps - 1:
                feasible.append(op_id)

        if feasible:
            return feasible
        return self._closing_ops()

    def _closing_ops(self) -> List[int]:
        """Fastest legal closure path to EOS."""
        p = self.phase
        if p == GrammarPhase.TOP_LEVEL:
            if self.glyph_count < self.min_glyphs:
                return [int(ProgramOp.BEGIN_GLYPH)]
            return [int(ProgramOp.EOS)]
        if p == GrammarPhase.EXPECT_GLYPH:
            return [int(ProgramOp.BEGIN_GLYPH)]
        if p == GrammarPhase.IN_GLYPH_START:
            return [int(ProgramOp.SELECT_VARIANT)]
        if p in (
            GrammarPhase.IN_GLYPH_EMPTY,
            GrammarPhase.AFTER_MERGE_IN_GLYPH,
            GrammarPhase.IN_COMPONENT_START,
            GrammarPhase.AFTER_MERGE_IN_COMPONENT,
            GrammarPhase.EXPECT_MATH_BODY,
            GrammarPhase.EXPECT_PLOT_GESTURE,
        ):
            return [int(ProgramOp.GESTURE)]
        if p == GrammarPhase.IN_COMPONENT_BODY:
            return [int(ProgramOp.END_COMPONENT)]
        if p in (GrammarPhase.IN_GLYPH_BODY, GrammarPhase.IN_GLYPH_AFTER_GESTURE):
            return [int(ProgramOp.END_GLYPH)]
        return [int(ProgramOp.EOS)]

    def step(self, op_id: int) -> None:
        """Advance FSA state by one opcode; raises ValueError on illegal transition."""
        allowed = self.allowed_ops(remaining_steps=None)
        if op_id not in allowed:
            op_name = ProgramOp(op_id).name if op_id in ProgramOp._value2member_map_ else str(op_id)
            allowed_names = [ProgramOp(a).name for a in allowed]
            raise ValueError(
                f"Illegal MotorCode op {op_name} in phase {self.phase.name}; "
                f"allowed={allowed_names}"
            )

        op = ProgramOp(op_id)
        if op == ProgramOp.BOS:
            self.phase = GrammarPhase.TOP_LEVEL
        elif op == ProgramOp.EOS:
            self.phase = GrammarPhase.DONE
        elif op == ProgramOp.PAD:
            self.phase = GrammarPhase.DONE
        elif op == ProgramOp.BEGIN_GLYPH:
            self.in_glyph = True
            self.glyph_has_content = False
            self.steps_in_glyph = 0
            self.phase = GrammarPhase.IN_GLYPH_START
        elif op == ProgramOp.SELECT_VARIANT:
            self.steps_in_glyph += 1
            self.phase = GrammarPhase.IN_GLYPH_EMPTY
        elif op == ProgramOp.COMPONENT:
            self.in_component = True
            self.steps_in_component = 0
            self.steps_in_glyph += 1
            self.phase = GrammarPhase.IN_COMPONENT_START
        elif op == ProgramOp.END_COMPONENT:
            self.in_component = False
            self.glyph_has_content = True
            self.steps_in_glyph += 1
            self.phase = GrammarPhase.IN_GLYPH_BODY
        elif op == ProgramOp.END_GLYPH:
            self.in_glyph = False
            self.glyph_count += 1
            self.phase = GrammarPhase.TOP_LEVEL
        elif op == ProgramOp.BOUNDARY_JOIN:
            self.phase = GrammarPhase.EXPECT_GLYPH
        elif op == ProgramOp.MATH_NODE:
            self.phase = GrammarPhase.EXPECT_MATH_BODY
        elif op == ProgramOp.PLOT_ANCHOR:
            self.phase = GrammarPhase.EXPECT_PLOT_GESTURE
        elif op == ProgramOp.MERGE_NEXT:
            self.steps_in_glyph += 1
            if self.in_component:
                self.steps_in_component += 1
                self.phase = GrammarPhase.AFTER_MERGE_IN_COMPONENT
            else:
                self.phase = GrammarPhase.AFTER_MERGE_IN_GLYPH
        elif op == ProgramOp.GESTURE:
            self.total_gestures += 1
            if self.in_component:
                self.steps_in_component += 1
                self.steps_in_glyph += 1
                self.phase = GrammarPhase.IN_COMPONENT_BODY
            elif self.in_glyph:
                self.glyph_has_content = True
                self.steps_in_glyph += 1
                self.phase = GrammarPhase.IN_GLYPH_AFTER_GESTURE
            else:
                # Gesture following MATH_NODE or PLOT_ANCHOR
                self.glyph_count += 1
                self.phase = GrammarPhase.TOP_LEVEL
        elif op == ProgramOp.CROSS_OUT:
            self.total_gestures += 1
            if self.in_glyph:
                self.glyph_has_content = True
                self.steps_in_glyph += 1
                self.phase = GrammarPhase.IN_GLYPH_BODY
            else:
                self.phase = GrammarPhase.TOP_LEVEL


def build_grammar_mask(
    state: GrammarState,
    remaining_steps: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Return boolean mask [NUM_PROGRAM_OPS] where True marks legal next ops."""
    mask = torch.zeros(NUM_PROGRAM_OPS, dtype=torch.bool, device=device)
    for op_id in state.allowed_ops(remaining_steps=remaining_steps):
        mask[op_id] = True
    return mask


def apply_grammar_mask(
    logits: torch.Tensor,
    states: Sequence[GrammarState] | GrammarState,
    remaining_steps: Optional[int] = None,
) -> torch.Tensor:
    """Apply hard logit mask (-inf on illegal ops) to op logits [..., NUM_PROGRAM_OPS]."""
    if isinstance(states, GrammarState):
        mask = build_grammar_mask(states, remaining_steps, device=logits.device)
        return logits.masked_fill(~mask, float("-inf"))

    masks = torch.stack(
        [
            build_grammar_mask(st, remaining_steps, device=logits.device)
            for st in states
        ],
        dim=0,
    )
    return logits.masked_fill(~masks, float("-inf"))


def validate_program_ops(
    ops: Sequence[int], min_glyphs: int = 1
) -> Tuple[bool, str]:
    """Independently verify full syntactic validity of a MotorCode opcode sequence."""
    if not ops:
        return False, "Empty program sequence"
    if int(ops[0]) != int(ProgramOp.BOS):
        return False, f"Program must start with BOS, got {ops[0]}"

    state = GrammarState(
        min_glyphs=min_glyphs,
        max_glyphs=10**6,
        max_steps_per_glyph=10**6,
        max_steps_per_component=10**6,
    )
    saw_eos = False
    for idx, op_val in enumerate(ops):
        op_int = int(op_val)
        if op_int not in ProgramOp._value2member_map_:
            return False, f"Unknown opcode {op_int} at step {idx}"
        try:
            state.step(op_int)
        except ValueError as exc:
            return False, f"Step {idx}: {exc}"
        if op_int == int(ProgramOp.EOS):
            saw_eos = True

    if not saw_eos:
        return False, "Program terminated without EOS"
    if state.in_glyph:
        return False, "Unclosed BEGIN_GLYPH block"
    if state.in_component:
        return False, "Unclosed COMPONENT block"
    if state.glyph_count < min_glyphs:
        return False, f"Program has {state.glyph_count} glyphs < min_glyphs={min_glyphs}"
    return True, "OK"
