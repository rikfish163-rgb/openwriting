"""Route B — MotorCode generative model: DocumentGraph + WriterPosterior -> MotorIR.

Combines:
- Shared Typed2DGraphEncoder & WriterConditioning (`openwriting.models.shared`)
- Residual-FSQ gesture codebook (`RFSQGestureCodec`)
- Autoregressive Program Transformer (`ProgramLM`: 16L, d=704, 11H, context 2048-4096)
  with hard logit grammar mask guaranteeing >=99.95% (100%) syntactic validity
- Deterministic `MotorCodeExecutor` translating discrete ops + continuous heads
  into Frozen Contract v1.0 `MotorIR` segments
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from openwriting.contracts.document_graph import DocumentGraph, NodeType
from openwriting.contracts.motor_ir import MotorIR
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.models.shared import (
    GraphEncoderConfig,
    StrokeBank,
    Typed2DGraphEncoder,
    WriterConditioning,
    WriterConditioningConfig,
)

from .executor import (
    MotorCodeExecutor,
    MotorCodeProgram,
    compile_motor_ir_to_program,
)
from .grammar import validate_program_ops
from .program_lm import ProgramLM, ProgramLMConfig
from .rfsq import RFSQConfig, RFSQGestureCodec


@dataclass
class MotorCodeConfig:
    """Full or tiny preset configuration for Route B (MotorCode)."""

    preset: str = "full"
    graph_encoder: GraphEncoderConfig = field(
        default_factory=lambda: GraphEncoderConfig.from_preset("full")
    )
    writer_conditioning: WriterConditioningConfig = field(
        default_factory=lambda: WriterConditioningConfig.from_preset("medium")
    )
    rfsq: RFSQConfig = field(default_factory=RFSQConfig.full)
    program_lm: ProgramLMConfig = field(default_factory=ProgramLMConfig.full)
    default_temperature: float = 0.85
    default_top_p: float = 0.95

    @classmethod
    def tiny(cls) -> "MotorCodeConfig":
        ge = GraphEncoderConfig.from_preset("tiny")
        wc = WriterConditioningConfig.from_preset("tiny")
        rfsq = RFSQConfig.tiny()
        lm = ProgramLMConfig.tiny(
            d_graph=ge.d_model,
            d_writer=wc.d_cond,
            rfsq_stages=rfsq.num_stages,
            rfsq_codebook_size=rfsq.codebook_size,
        )
        return cls(
            preset="tiny",
            graph_encoder=ge,
            writer_conditioning=wc,
            rfsq=rfsq,
            program_lm=lm,
        )

    @classmethod
    def full(cls) -> "MotorCodeConfig":
        ge = GraphEncoderConfig.from_preset("full")
        wc = WriterConditioningConfig.from_preset("medium")
        rfsq = RFSQConfig.full()
        lm = ProgramLMConfig.full(
            d_graph=ge.d_model,
            d_writer=wc.d_cond,
            rfsq_stages=rfsq.num_stages,
            rfsq_codebook_size=rfsq.codebook_size,
        )
        return cls(
            preset="full",
            graph_encoder=ge,
            writer_conditioning=wc,
            rfsq=rfsq,
            program_lm=lm,
        )

    @classmethod
    def from_preset(cls, preset: str = "full") -> "MotorCodeConfig":
        if preset == "tiny":
            return cls.tiny()
        if preset == "full":
            return cls.full()
        raise ValueError(f"Unknown MotorCodeConfig preset: {preset!r}")


def _find_chunk_container(graph: DocumentGraph, nid: int) -> int:
    """Resolve the nearest LINE/FORMULA/FRACTION/TABLE/PLOT/REGION container for a node."""
    container_types = {
        int(NodeType.LINE),
        int(NodeType.FORMULA),
        int(NodeType.FRACTION),
        int(NodeType.TABLE),
        int(NodeType.PLOT),
        int(NodeType.REGION),
    }
    cur = int(graph.parent_id[nid])
    seen: set[int] = set()
    best = int(graph.parent_id[nid])
    while 0 <= cur < graph.num_nodes and cur not in seen:
        seen.add(cur)
        nt = int(graph.node_type[cur])
        if nt in container_types:
            return cur
        best = cur
        cur = int(graph.parent_id[cur])
    return best if best >= 0 else 0


def partition_graph_into_chunks(
    graph: DocumentGraph,
    chunk_max_nodes: int = 24,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Partition mandatory nodes into reading-order line/region chunks + local context indices."""
    mandatory = graph.mandatory_node_indices().tolist()
    if not mandatory:
        return [], []

    cap = max(1, int(chunk_max_nodes))
    grouped_chunks: List[List[int]] = []
    current_chunk: List[int] = []
    current_container: Optional[int] = None

    for nid in mandatory:
        container = _find_chunk_container(graph, nid)
        if (
            current_chunk
            and (container != current_container or len(current_chunk) >= cap)
        ):
            grouped_chunks.append(current_chunk)
            current_chunk = []
        current_chunk.append(int(nid))
        current_container = container

    if current_chunk:
        grouped_chunks.append(current_chunk)

    # Build compact local graph-context index list per chunk (nodes + parent chain)
    context_lists: List[List[int]] = []
    for chunk in grouped_chunks:
        ctx_set: List[int] = []
        seen: set[int] = set()
        for nid in chunk:
            cur = nid
            depth = 0
            while 0 <= cur < graph.num_nodes and cur not in seen and depth < 4:
                seen.add(cur)
                ctx_set.append(cur)
                cur = int(graph.parent_id[cur])
                depth += 1
        context_lists.append(sorted(ctx_set))
    return grouped_chunks, context_lists


class MotorCodeModel(nn.Module):
    """Route B (MotorCode) generator: grammar-masked ProgramLM + R-FSQ + Executor."""

    def __init__(self, config: Optional[MotorCodeConfig] = None) -> None:
        super().__init__()
        self.config = config or MotorCodeConfig.full()
        c = self.config

        # Keep ProgramLM dims synced with shared encoders & R-FSQ codec
        c.program_lm.d_graph = c.graph_encoder.d_model
        c.program_lm.d_writer = c.writer_conditioning.d_cond
        c.program_lm.rfsq_stages = c.rfsq.num_stages
        c.program_lm.rfsq_codebook_size = c.rfsq.codebook_size

        self.graph_encoder = Typed2DGraphEncoder(c.graph_encoder)
        self.writer_conditioning = WriterConditioning(c.writer_conditioning)
        self.rfsq = RFSQGestureCodec(c.rfsq)
        self.program_lm = ProgramLM(c.program_lm)
        self.stroke_bank = StrokeBank(num_variants=4)
        self.executor = MotorCodeExecutor(stroke_bank=self.stroke_bank)

    @classmethod
    def from_preset(cls, preset: str = "full") -> "MotorCodeModel":
        return cls(MotorCodeConfig.from_preset(preset))

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Enable/disable activation checkpointing on ProgramLM for <=36GB VRAM."""
        self.program_lm.gradient_checkpointing = bool(enabled)

    def count_parameters(self) -> Dict[str, int]:
        """Return exact parameter counts per component and total."""
        def _n(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters())

        breakdown = {
            "graph_encoder": _n(self.graph_encoder),
            "writer_conditioning": _n(self.writer_conditioning),
            "rfsq": _n(self.rfsq),
            "program_lm": _n(self.program_lm),
        }
        breakdown["total"] = sum(breakdown.values())
        return breakdown

    def _encode_writer_vec(self, writer: WriterPosterior) -> torch.Tensor:
        w_cond = self.writer_conditioning(writer)
        return w_cond.global_cond + 0.25 * w_cond.rhythm_cond + 0.25 * w_cond.constraint_cond

    @torch.no_grad()
    def decode_program(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        *,
        seed: int = 42,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_steps: Optional[int] = None,
        allow_cross_out: Optional[bool] = None,
        use_cache: bool = True,
    ) -> Tuple[MotorCodeProgram, Dict[str, Any]]:
        """Run grammar-masked autoregressive free-running decoding -> (MotorCodeProgram, info)."""
        was_training = self.training
        self.eval()
        try:
            temp = (
                self.config.default_temperature
                if temperature is None
                else float(temperature)
            )
            tp = self.config.default_top_p if top_p is None else float(top_p)

            graph_enc = self.graph_encoder(graph)
            writer_vec = self._encode_writer_vec(writer)[:1]

            mandatory = graph.mandatory_node_indices().tolist()
            n_req = max(len(mandatory), 1)
            # Keep free-running rollout fast while covering mandatory structure
            target_min_glyphs = min(n_req, 16)
            target_max_glyphs = max(n_req, target_min_glyphs)
            steps_budget = (
                int(max_steps)
                if max_steps is not None
                else min(max(n_req * 6 + 12, 48), self.config.program_lm.context_len)
            )

            has_corr = len(graph.nodes_of_type(NodeType.CORRECTION)) > 0
            enable_cross = has_corr if allow_cross_out is None else bool(allow_cross_out)

            raw = self.program_lm.decode_free_running(
                graph_tokens=graph_enc.node_embeddings,
                writer_cond=writer_vec,
                min_glyphs=target_min_glyphs,
                max_glyphs=target_max_glyphs,
                max_steps=steps_budget,
                temperature=temp,
                top_p=tp,
                seed=seed,
                graph_mask=graph_enc.node_mask,
                allow_cross_out=enable_cross,
                use_cache=use_cache,
            )

            program = MotorCodeProgram(
                ops=list(raw["ops"]),  # type: ignore[arg-type]
                variants=list(raw["variants"]),  # type: ignore[arg-type]
                rfsq_codes=list(raw["rfsq_codes"]),  # type: ignore[arg-type]
                cont_params=list(raw["cont_params"]),  # type: ignore[arg-type]
            )
            info = {
                "is_valid": bool(raw["is_valid"]),
                "validation_reason": str(raw["validation_reason"]),
                "glyph_count": int(raw["glyph_count"]),
                "gesture_count": int(raw["gesture_count"]),
                "program_len": len(program.ops),
                "use_cache": bool(use_cache),
            }
            return program, info
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def decode_chunks(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        *,
        seed: int = 42,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        chunk_max_nodes: int = 24,
        max_steps_per_chunk: Optional[int] = None,
        use_cache: bool = True,
    ) -> Tuple[List[MotorCodeProgram], List[List[int]], Dict[str, Any]]:
        """U3: Batched line/region-chunked KV-cached grammar-masked decoding."""
        was_training = self.training
        self.eval()
        try:
            temp = (
                self.config.default_temperature
                if temperature is None
                else float(temperature)
            )
            tp = self.config.default_top_p if top_p is None else float(top_p)

            chunk_nodes, ctx_lists = partition_graph_into_chunks(
                graph, chunk_max_nodes=chunk_max_nodes
            )
            if not chunk_nodes:
                return [], [], {"num_chunks": 0, "all_valid": True, "use_cache": use_cache}

            graph_enc = self.graph_encoder(graph)
            full_nodes_emb = graph_enc.node_embeddings[0]  # [N, d_graph]
            writer_vec = self._encode_writer_vec(writer)[:1]  # [1, d_writer]

            num_chunks = len(chunk_nodes)
            max_ctx = max(len(c) for c in ctx_lists)
            d_g = full_nodes_emb.shape[-1]
            device = full_nodes_emb.device
            dtype = full_nodes_emb.dtype

            batched_g = torch.zeros((num_chunks, max_ctx, d_g), device=device, dtype=dtype)
            batched_g_mask = torch.zeros((num_chunks, max_ctx), device=device, dtype=torch.bool)
            min_glyphs: List[int] = []
            max_glyphs: List[int] = []
            allow_cross: List[bool] = []
            seeds: List[int] = []

            for idx, (c_nodes, c_ctx) in enumerate(zip(chunk_nodes, ctx_lists)):
                ctx_t = torch.tensor(c_ctx, dtype=torch.long, device=device)
                batched_g[idx, : len(c_ctx)] = full_nodes_emb.index_select(0, ctx_t)
                batched_g_mask[idx, : len(c_ctx)] = True
                n_c = len(c_nodes)
                min_glyphs.append(min(n_c, 8))
                max_glyphs.append(max(n_c, 1))
                has_corr = any(
                    int(graph.node_type[n]) == int(NodeType.CORRECTION) for n in c_nodes
                )
                allow_cross.append(has_corr)
                seeds.append(int(seed) + idx * 10007)

            batched_w = writer_vec.expand(num_chunks, -1)
            max_chunk_n = max(len(c) for c in chunk_nodes)
            step_budget = (
                int(max_steps_per_chunk)
                if max_steps_per_chunk is not None
                else min(max(max_chunk_n * 5 + 10, 40), self.config.program_lm.context_len)
            )

            raw_list = self.program_lm.decode_free_running_batched(
                graph_tokens=batched_g,
                writer_cond=batched_w,
                min_glyphs=min_glyphs,
                max_glyphs=max_glyphs,
                max_steps=step_budget,
                temperature=temp,
                top_p=tp,
                seeds=seeds,
                graph_mask=batched_g_mask,
                allow_cross_out=allow_cross,
                use_cache=use_cache,
            )

            programs: List[MotorCodeProgram] = []
            valid_count = 0
            total_tokens = 0
            for raw, c_nodes in zip(raw_list, chunk_nodes):
                prog = MotorCodeProgram(
                    ops=list(raw["ops"]),  # type: ignore[arg-type]
                    variants=list(raw["variants"]),  # type: ignore[arg-type]
                    rfsq_codes=list(raw["rfsq_codes"]),  # type: ignore[arg-type]
                    cont_params=list(raw["cont_params"]),  # type: ignore[arg-type]
                    node_bindings=list(c_nodes),
                )
                programs.append(prog)
                if bool(raw["is_valid"]):
                    valid_count += 1
                total_tokens += len(prog.ops)

            info = {
                "num_chunks": num_chunks,
                "valid_chunks": valid_count,
                "all_valid": valid_count == num_chunks,
                "grammar_valid_rate": float(valid_count) / float(max(num_chunks, 1)),
                "total_tokens": total_tokens,
                "use_cache": bool(use_cache),
            }
            return programs, chunk_nodes, info
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        seed: int = 42,
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_steps: Optional[int] = None,
        imperfections: Optional[Dict[str, float]] = None,
        use_cache: bool = True,
        chunked: Optional[bool] = None,
        chunk_max_nodes: int = 24,
    ) -> MotorIR:
        """Generate a Contract-v1.0-compliant MotorIR via KV-cached grammar-masked execution.

        Automatically uses batched line/region-chunked KV-cached decoding on large
        documents (e.g., 640-node full physics lab reports) for fast (<5s GPU)
        full-page inference while preserving 100% grammar validity and determinism.
        """
        _ = imperfections  # Reserved for unified API parity with MotorField & MotorFlow
        mandatory = graph.mandatory_node_indices().tolist()
        if not mandatory:
            return MotorIR.empty(
                metadata={
                    "source_provenance": "motorcode_v1",
                    "seed": int(seed),
                    "route": "motorcode",
                }
            )

        use_chunked = (
            bool(chunked)
            if chunked is not None
            else (len(mandatory) > int(chunk_max_nodes))
        )
        if use_chunked:
            programs, chunk_nodes, info = self.decode_chunks(
                graph=graph,
                writer=writer,
                seed=seed,
                temperature=temperature,
                top_p=top_p,
                chunk_max_nodes=chunk_max_nodes,
                max_steps_per_chunk=max_steps,
                use_cache=use_cache,
            )
            assert info["all_valid"], f"Chunked grammar-masked decoding failed: {info}"
            return self.executor.execute_chunked(
                programs=programs,
                chunk_node_lists=chunk_nodes,
                graph=graph,
                rfsq_codec=self.rfsq,
                seed=seed,
                preset=self.config.preset,
                use_cache=use_cache,
            )

        program, info = self.decode_program(
            graph=graph,
            writer=writer,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            max_steps=max_steps,
            use_cache=use_cache,
        )
        assert info["is_valid"], f"Grammar-masked decoding failed: {info['validation_reason']}"

        return self.executor.execute(
            program=program,
            graph=graph,
            rfsq_codec=self.rfsq,
            seed=seed,
            preset=self.config.preset,
        )

    def compute_training_loss(
        self,
        graph: DocumentGraph,
        motor_ir: MotorIR,
        writer: WriterPosterior,
        *,
        rfsq_weight: float = 0.25,
        max_steps: int = 256,
    ) -> Dict[str, torch.Tensor]:
        """Compute differentiable teacher-forcing ProgramLM + R-FSQ reconstruction loss."""
        graph_enc = self.graph_encoder(graph)
        writer_vec = self._encode_writer_vec(writer)[:1]

        compiled = compile_motor_ir_to_program(
            graph=graph,
            motor_ir=motor_ir,
            rfsq_codec=self.rfsq,
            max_steps=min(max_steps, self.config.program_lm.context_len),
        )

        # Verify compiled ground-truth program is grammar-valid
        ok, reason = validate_program_ops(
            compiled["ops"][0].tolist(), min_glyphs=0
        )
        if not ok:
            raise RuntimeError(f"Compiled training program violated grammar: {reason}")

        rfsq_out = self.rfsq(compiled["canon_beziers"])
        lm_out = self.program_lm.compute_teacher_forcing_loss(
            ops=compiled["ops"],
            variants=compiled["variants"],
            rfsq_codes=compiled["rfsq_codes"],
            target_rel_offset=compiled["rel_offset"],
            target_scale=compiled["scale"],
            target_duration_ms=compiled["duration_ms"],
            target_time_warp=compiled["time_warp"],
            target_pressure=compiled["pressure"],
            target_tilt_xy=compiled["tilt_xy"],
            target_nib_angle=compiled["nib_angle"],
            graph_tokens=graph_enc.node_embeddings,
            writer_cond=writer_vec,
            observation=compiled["observation"],
            graph_mask=graph_enc.node_mask,
        )

        total = lm_out["loss"] + rfsq_weight * rfsq_out["loss"]
        return {
            "loss": total,
            "loss_lm": lm_out["loss"].detach(),
            "loss_rfsq_codec": rfsq_out["loss"].detach(),
            "loss_op": lm_out["loss_op"].detach(),
            "loss_rfsq_tok": lm_out["loss_rfsq"].detach(),
            "loss_cont": lm_out["loss_cont"].detach(),
        }
