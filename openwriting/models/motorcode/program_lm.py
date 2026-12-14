"""Autoregressive executable Program Transformer (ProgramLM) for Route B (MotorCode).

Full configuration: 16 layers, d=704, 11 heads, context 2048-4096 (RoPE).
Jointly predicts discrete program opcodes (hard grammar-masked), variant IDs,
multi-stage Residual-FSQ gesture codes, and structured continuous kinematic
parameter heads (relative offset, scale, duration, time_warp, pressure, tilt,
nib_angle) conditioned on DocumentGraph cross-attention and WriterPosterior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from openwriting.models.motorflow.motor_vae import (
    OBS_MEASURED,
    RMSNorm,
    _logits_to_monotonic_time_warp,
)

from .grammar import (
    NUM_PROGRAM_OPS,
    GrammarPhase,
    GrammarState,
    ProgramOp,
    apply_grammar_mask,
    validate_program_ops,
)

# Packed continuous parameter layout per program step (total = 25 floats):
#   [0:2]   rel_offset (dx, dy in normalized node frame)
#   [2:4]   scale (sx, sy)
#   [4:5]   log_duration (log(max(duration_ms, 1.0) / 100.0))
#   [5:9]   time_warp [4]
#   [9:13]  pressure [4]
#   [13:21] tilt_xy [4, 2]
#   [21:25] nib_angle [4]
CONT_PARAM_DIM = 25


@dataclass
class ProgramLMConfig:
    """Configuration for MotorCode ProgramLM (full: 16 layers, d=704, 11 heads)."""

    num_layers: int = 16
    d_model: int = 704
    num_heads: int = 11
    ffn_hidden: int = 1280
    film_bottleneck: int = 128
    context_len: int = 2048
    max_context_len: int = 4096
    d_graph: int = 384
    d_writer: int = 256
    num_ops: int = NUM_PROGRAM_OPS
    num_variants: int = 8
    rfsq_stages: int = 2
    rfsq_codebook_size: int = 256
    dropout: float = 0.0
    min_duration_ms: float = 5.0

    @classmethod
    def tiny(
        cls,
        d_graph: int = 128,
        d_writer: int = 128,
        rfsq_stages: int = 2,
        rfsq_codebook_size: int = 256,
    ) -> "ProgramLMConfig":
        return cls(
            num_layers=2,
            d_model=128,
            num_heads=4,
            ffn_hidden=256,
            film_bottleneck=32,
            context_len=512,
            max_context_len=1024,
            d_graph=d_graph,
            d_writer=d_writer,
            rfsq_stages=rfsq_stages,
            rfsq_codebook_size=rfsq_codebook_size,
            dropout=0.0,
        )

    @classmethod
    def full(
        cls,
        d_graph: int = 384,
        d_writer: int = 256,
        rfsq_stages: int = 2,
        rfsq_codebook_size: int = 256,
    ) -> "ProgramLMConfig":
        return cls(
            num_layers=16,
            d_model=704,
            num_heads=11,
            ffn_hidden=1280,
            film_bottleneck=128,
            context_len=2048,
            max_context_len=4096,
            d_graph=d_graph,
            d_writer=d_writer,
            rfsq_stages=rfsq_stages,
            rfsq_codebook_size=rfsq_codebook_size,
            dropout=0.0,
        )


def pack_continuous_params(
    rel_offset: torch.Tensor,
    scale: torch.Tensor,
    duration_ms: torch.Tensor,
    time_warp: torch.Tensor,
    pressure: torch.Tensor,
    tilt_xy: torch.Tensor,
    nib_angle: torch.Tensor,
) -> torch.Tensor:
    """Pack continuous step parameters into [B, T, 25]."""
    b, t = duration_ms.shape
    log_dur = torch.log(duration_ms.clamp(min=1.0) / 100.0).unsqueeze(-1)
    tilt_flat = tilt_xy.reshape(b, t, 8)
    return torch.cat(
        [rel_offset, scale, log_dur, time_warp, pressure, tilt_flat, nib_angle],
        dim=-1,
    )


def _build_rope_cache(
    max_len: int,
    head_dim: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    base: float = 10000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute 1D RoPE (cos, sin) tables of shape [1, 1, max_len, head_dim // 2]."""
    half = head_dim // 2
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    pos = torch.arange(0, max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return (
        freqs.cos().to(dtype)[None, None, :, :].contiguous(),
        freqs.sin().to(dtype)[None, None, :, :].contiguous(),
    )


def _apply_rope_1d_offset(
    q: torch.Tensor,
    k: torch.Tensor,
    position_offset: int = 0,
    base: float = 10000.0,
    rope_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D Rotary Positional Embeddings with explicit cache position offset."""
    seq_len = q.shape[2]
    head_dim = q.shape[3]
    half = head_dim // 2

    if rope_cache is not None and position_offset + seq_len <= rope_cache[0].shape[2]:
        cos = rope_cache[0][:, :, position_offset : position_offset + seq_len, :]
        sin = rope_cache[1][:, :, position_offset : position_offset + seq_len, :]
    else:
        device = q.device
        inv_freq = 1.0 / (
            base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
        )
        pos = torch.arange(
            position_offset, position_offset + seq_len, device=device, dtype=torch.float32
        )
        freqs = torch.outer(pos, inv_freq)  # [T, half]
        cos = freqs.cos().to(q.dtype)[None, None, :, :]
        sin = freqs.sin().to(q.dtype)[None, None, :, :]

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        if 2 * half < head_dim:
            return torch.cat([rotated, x[..., 2 * half :]], dim=-1)
        return rotated

    return _rotate(q), _rotate(k)


class _SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.drop(self.w_down(F.silu(gate) * up))


class ProgramDecoderBlock(nn.Module):
    """Causal decoder block with RoPE self-attention, graph cross-attention, and SwiGLU."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_hidden: int,
        film_bottleneck: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        self.norm1 = RMSNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.self_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm_cross_q = RMSNorm(d_model)
        self.norm_cross_kv = RMSNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.cross_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.ffn = _SwiGLU(d_model, ffn_hidden, dropout=dropout)

        # Bottleneck writer FiLM scale/shift per block (zero-init)
        self.writer_film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, film_bottleneck),
            nn.SiLU(),
            nn.Linear(film_bottleneck, 2 * d_model),
        )
        nn.init.zeros_(self.writer_film[-1].weight)
        nn.init.zeros_(self.writer_film[-1].bias)

    def precompute_static_context(
        self,
        writer_ctx: torch.Tensor,
        graph_ctx: torch.Tensor,
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Precompute step-invariant writer FiLM and cross-attention (K, V) once per rollout."""
        scale, shift = self.writer_film(writer_ctx).chunk(2, dim=-1)
        cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if graph_ctx.shape[1] > 0:
            b = graph_ctx.shape[0]
            hkv = self.norm_cross_kv(graph_ctx)
            ckv = self.cross_kv(hkv).view(
                b, graph_ctx.shape[1], 2, self.num_heads, self.head_dim
            )
            ck, cv = ckv.unbind(dim=2)
            cross_kv = (ck.transpose(1, 2).contiguous(), cv.transpose(1, 2).contiguous())
        return (scale, shift), cross_kv

    def forward(
        self,
        x: torch.Tensor,
        writer_ctx: torch.Tensor,
        graph_ctx: torch.Tensor,
        graph_mask: Optional[torch.Tensor] = None,
        *,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        position_offset: int = 0,
        precomputed_film: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_cross_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        kv_buffer: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rope_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        precomputed_cross_mask: Optional[torch.Tensor] = None,
    ) -> Any:
        b, t, d = x.shape

        # 1. Causal Self-Attention with offset-aware 1D RoPE + optional KV-Cache
        if precomputed_film is not None:
            scale, shift = precomputed_film
        else:
            scale, shift = self.writer_film(writer_ctx).chunk(2, dim=-1)
        h = self.norm1(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        qkv = self.self_qkv(h).view(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope_1d_offset(
            q, k, position_offset=position_offset, rope_cache=rope_cache
        )

        if kv_buffer is not None:
            k_buf, v_buf = kv_buffer
            end_pos = position_offset + t
            k_buf[:, :, position_offset:end_pos, :] = k
            v_buf[:, :, position_offset:end_pos, :] = v
            k_full = k_buf[:, :, :end_pos, :]
            v_full = v_buf[:, :, :end_pos, :]
        elif past_kv is not None:
            k_full = torch.cat([past_kv[0], k], dim=2)
            v_full = torch.cat([past_kv[1], v], dim=2)
        else:
            k_full = k
            v_full = v

        total_k = k_full.shape[2]
        if t == 1:
            # Single incremental token attends to all cached past + current keys
            self_out = F.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                is_causal=False,
                dropout_p=self.dropout if self.training else 0.0,
            )
        elif total_k == t:
            self_out = F.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            q_pos = torch.arange(position_offset, position_offset + t, device=x.device)
            k_pos = torch.arange(total_k, device=x.device)
            causal_mask = k_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [t, total_k]
            self_out = F.scaled_dot_product_attention(
                q,
                k_full,
                v_full,
                attn_mask=causal_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )

        self_out = self_out.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.self_proj(self_out)

        # 2. Cross-Attention to DocumentGraph tokens (reusing cached K, V when available)
        if precomputed_cross_kv is not None or graph_ctx.shape[1] > 0:
            hq = self.norm_cross_q(x)
            cq = self.cross_q(hq).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
            if precomputed_cross_kv is not None:
                ck, cv = precomputed_cross_kv
            else:
                hkv = self.norm_cross_kv(graph_ctx)
                ckv = self.cross_kv(hkv).view(
                    b, graph_ctx.shape[1], 2, self.num_heads, self.head_dim
                )
                ck, cv = ckv.unbind(dim=2)
                ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)

            if precomputed_cross_mask is not None:
                cross_mask = precomputed_cross_mask
            elif graph_mask is not None:
                valid = graph_mask[:, None, None, :]
                any_v = valid.any(dim=-1, keepdim=True)
                cross_mask = torch.where(any_v, valid, torch.ones_like(valid))
            else:
                cross_mask = None

            cross_out = F.scaled_dot_product_attention(
                cq,
                ck,
                cv,
                attn_mask=cross_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
            cross_out = cross_out.transpose(1, 2).contiguous().view(b, t, d)
            x = x + self.cross_proj(cross_out)

        # 3. SwiGLU FFN
        x = x + self.ffn(self.norm2(x))
        if use_cache:
            return x, (k_full, v_full)
        return x


class ContinuousParamHeads(nn.Module):
    """Typed continuous parameter heads predicting bounded physical stroke attributes."""

    def __init__(self, d_model: int, min_duration_ms: float = 5.0) -> None:
        super().__init__()
        self.min_duration_ms = min_duration_ms
        hidden = max(d_model // 2, 64)
        self.trunk = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            RMSNorm(hidden),
        )
        self.offset_head = nn.Linear(hidden, 2)
        self.scale_head = nn.Linear(hidden, 2)
        self.duration_head = nn.Linear(hidden, 1)
        self.time_warp_head = nn.Linear(hidden, 4)
        self.pressure_head = nn.Linear(hidden, 4)
        self.tilt_head = nn.Linear(hidden, 8)
        self.nib_angle_head = nn.Linear(hidden, 4)

    def forward(self, h: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.trunk(h)
        rel_offset = torch.tanh(self.offset_head(z)) * 0.45
        scale = (F.softplus(self.scale_head(z)) + 0.25).clamp(max=2.0)
        duration_ms = (
            F.softplus(self.duration_head(z).squeeze(-1)) * 80.0
            + self.min_duration_ms
        )
        time_warp = _logits_to_monotonic_time_warp(self.time_warp_head(z))
        pressure = torch.sigmoid(self.pressure_head(z))
        tilt_xy = torch.tanh(self.tilt_head(z)).reshape(*h.shape[:-1], 4, 2) * 0.75
        nib_angle = torch.tanh(self.nib_angle_head(z)) * math.pi
        return {
            "rel_offset": rel_offset,
            "scale": scale,
            "duration_ms": duration_ms,
            "time_warp": time_warp,
            "pressure": pressure,
            "tilt_xy": tilt_xy,
            "nib_angle": nib_angle,
        }


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_p: float = 0.95,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Deterministic nucleus (top-p) sampling supporting masked -inf entries."""
    if temperature <= 1e-5:
        return logits.argmax(dim=-1)

    scaled = logits.float() / temperature
    # Handle all-inf defensive fallback (never expected under valid GrammarState)
    finite_any = torch.isfinite(scaled).any(dim=-1, keepdim=True)
    if not finite_any.all():
        scaled = torch.where(finite_any, scaled, torch.zeros_like(scaled))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs_sorted = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs_sorted, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled_sorted = torch.multinomial(
            probs.reshape(-1, probs.shape[-1]),
            num_samples=1,
            generator=generator,
        ).reshape(probs.shape[:-1])
        return sorted_idx.gather(-1, sampled_sorted.unsqueeze(-1)).squeeze(-1)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(
        probs.reshape(-1, probs.shape[-1]),
        num_samples=1,
        generator=generator,
    ).reshape(probs.shape[:-1])


class ProgramLM(nn.Module):
    """Autoregressive MotorCode Program Transformer (16L, d=704, 11H at full)."""

    def __init__(self, config: Optional[ProgramLMConfig] = None) -> None:
        super().__init__()
        self.config = config or ProgramLMConfig.full()
        c = self.config
        self.gradient_checkpointing: bool = False

        self.op_emb = nn.Embedding(c.num_ops, c.d_model)
        self.variant_emb = nn.Embedding(c.num_variants, c.d_model)
        self.rfsq_in_embs = nn.ModuleList(
            [nn.Embedding(c.rfsq_codebook_size, c.d_model) for _ in range(c.rfsq_stages)]
        )
        self.cont_in_proj = nn.Linear(CONT_PARAM_DIM, c.d_model)

        self.graph_proj = nn.Linear(c.d_graph, c.d_model)
        self.writer_proj = nn.Sequential(
            nn.Linear(c.d_writer, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )

        self.blocks = nn.ModuleList(
            [
                ProgramDecoderBlock(
                    d_model=c.d_model,
                    num_heads=c.num_heads,
                    ffn_hidden=c.ffn_hidden,
                    film_bottleneck=c.film_bottleneck,
                    dropout=c.dropout,
                )
                for _ in range(c.num_layers)
            ]
        )
        self.final_norm = RMSNorm(c.d_model)

        # Discrete heads
        self.op_head = nn.Linear(c.d_model, c.num_ops)
        self.variant_head = nn.Linear(c.d_model, c.num_variants)
        self.rfsq_heads = nn.ModuleList(
            [nn.Linear(c.d_model, c.rfsq_codebook_size) for _ in range(c.rfsq_stages)]
        )
        self.rfsq_cond_embs = nn.ModuleList(
            [
                nn.Embedding(c.rfsq_codebook_size, c.d_model)
                for _ in range(max(c.rfsq_stages - 1, 0))
            ]
        )

        # Continuous parameter heads
        self.cont_heads = ContinuousParamHeads(c.d_model, c.min_duration_ms)

    def encode_step_inputs(
        self,
        ops: torch.Tensor,
        variants: torch.Tensor,
        rfsq_codes: torch.Tensor,
        cont_params: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse discrete op/variant/R-FSQ tokens and continuous params into [B, T, d]."""
        x = self.op_emb(ops.clamp(0, self.config.num_ops - 1))
        x = x + self.variant_emb(variants.clamp(0, self.config.num_variants - 1))
        for r, emb in enumerate(self.rfsq_in_embs):
            x = x + emb(rfsq_codes[..., r].clamp(0, self.config.rfsq_codebook_size - 1))
        x = x + self.cont_in_proj(cont_params)
        return x

    def forward_hidden(
        self,
        ops: torch.Tensor,
        variants: torch.Tensor,
        rfsq_codes: torch.Tensor,
        cont_params: torch.Tensor,
        graph_tokens: torch.Tensor,
        writer_cond: torch.Tensor,
        graph_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute causal hidden representations [B, T, d_model]."""
        x = self.encode_step_inputs(ops, variants, rfsq_codes, cont_params)
        g_ctx = self.graph_proj(graph_tokens)
        w_ctx = self.writer_proj(writer_cond)

        for blk in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = grad_checkpoint(
                    lambda h_in, w_in, g_in, _blk=blk: _blk(
                        h_in,
                        writer_ctx=w_in,
                        graph_ctx=g_in,
                        graph_mask=graph_mask,
                    ),
                    x,
                    w_ctx,
                    g_ctx,
                    use_reentrant=False,
                )
            else:
                x = blk(x, writer_ctx=w_ctx, graph_ctx=g_ctx, graph_mask=graph_mask)
        return self.final_norm(x)

    def predict_heads(
        self,
        hidden: torch.Tensor,
        target_rfsq_codes: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Project decoder hidden states into op, variant, R-FSQ, and continuous outputs."""
        op_logits = self.op_head(hidden)
        variant_logits = self.variant_head(hidden)

        rfsq_logits_list: List[torch.Tensor] = []
        stage_h = hidden
        for r, head in enumerate(self.rfsq_heads):
            logits_r = head(stage_h)
            rfsq_logits_list.append(logits_r)
            if r < len(self.rfsq_cond_embs):
                if target_rfsq_codes is not None:
                    prev_code = target_rfsq_codes[..., r].clamp(
                        0, self.config.rfsq_codebook_size - 1
                    )
                else:
                    prev_code = logits_r.argmax(dim=-1)
                stage_h = stage_h + self.rfsq_cond_embs[r](prev_code)

        cont_preds = self.cont_heads(hidden)
        return {
            "op_logits": op_logits,
            "variant_logits": variant_logits,
            "rfsq_logits": torch.stack(rfsq_logits_list, dim=-2),  # [B, T, R, V]
            "cont": cont_preds,
        }

    def compute_teacher_forcing_loss(
        self,
        ops: torch.Tensor,
        variants: torch.Tensor,
        rfsq_codes: torch.Tensor,
        target_rel_offset: torch.Tensor,
        target_scale: torch.Tensor,
        target_duration_ms: torch.Tensor,
        target_time_warp: torch.Tensor,
        target_pressure: torch.Tensor,
        target_tilt_xy: torch.Tensor,
        target_nib_angle: torch.Tensor,
        graph_tokens: torch.Tensor,
        writer_cond: torch.Tensor,
        step_mask: Optional[torch.Tensor] = None,
        observation: Optional[torch.Tensor] = None,
        graph_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute autoregressive next-step discrete + masked continuous losses.

        Sequences have length T >= 2; inputs are [:, :-1] and targets are [:, 1:].
        """
        b, t = ops.shape
        device = ops.device
        assert t >= 2, "Program sequence must have length >= 2 for teacher forcing"

        cont_in = pack_continuous_params(
            target_rel_offset,
            target_scale,
            target_duration_ms,
            target_time_warp,
            target_pressure,
            target_tilt_xy,
            target_nib_angle,
        )

        hidden = self.forward_hidden(
            ops=ops[:, :-1],
            variants=variants[:, :-1],
            rfsq_codes=rfsq_codes[:, :-1],
            cont_params=cont_in[:, :-1],
            graph_tokens=graph_tokens,
            writer_cond=writer_cond,
            graph_mask=graph_mask,
        )

        tgt_ops = ops[:, 1:]
        tgt_vars = variants[:, 1:]
        tgt_codes = rfsq_codes[:, 1:]

        preds = self.predict_heads(hidden, target_rfsq_codes=tgt_codes)
        op_logits: torch.Tensor = preds["op_logits"]  # type: ignore[assignment]
        var_logits: torch.Tensor = preds["variant_logits"]  # type: ignore[assignment]
        rfsq_logits: torch.Tensor = preds["rfsq_logits"]  # type: ignore[assignment]
        cont: Dict[str, torch.Tensor] = preds["cont"]  # type: ignore[assignment]

        if step_mask is None:
            valid_tgt = tgt_ops != int(ProgramOp.PAD)
        else:
            valid_tgt = step_mask[:, 1:] & (tgt_ops != int(ProgramOp.PAD))

        # 1. Opcode CE loss
        if valid_tgt.any():
            l_op = F.cross_entropy(op_logits[valid_tgt], tgt_ops[valid_tgt].long())
        else:
            l_op = op_logits.sum() * 0.0

        # 2. Variant selection CE loss (only at SELECT_VARIANT steps)
        var_mask = valid_tgt & (tgt_ops == int(ProgramOp.SELECT_VARIANT))
        if var_mask.any():
            l_var = F.cross_entropy(var_logits[var_mask], tgt_vars[var_mask].long())
        else:
            l_var = var_logits.sum() * 0.0

        # 3. R-FSQ discrete gesture code CE loss (only at GESTURE / CROSS_OUT steps)
        gest_mask = valid_tgt & (
            (tgt_ops == int(ProgramOp.GESTURE)) | (tgt_ops == int(ProgramOp.CROSS_OUT))
        )
        if gest_mask.any():
            l_rfsq = F.cross_entropy(
                rfsq_logits[gest_mask].reshape(-1, self.config.rfsq_codebook_size),
                tgt_codes[gest_mask].reshape(-1).long(),
            )
        else:
            l_rfsq = rfsq_logits.sum() * 0.0

        # 4. Continuous parameter heads (strictly masked by gest_mask & MEASURED obs)
        def _masked_l1(p: torch.Tensor, tgt: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            mf = m.to(dtype=p.dtype)
            while mf.ndim < p.ndim:
                mf = mf.unsqueeze(-1)
            denom = mf.sum() * (p.numel() // max(m.numel(), 1))
            if denom.item() == 0:
                return p.sum() * 0.0
            return (F.smooth_l1_loss(p, tgt, reduction="none") * mf).sum() / denom.clamp(min=1.0)

        if observation is not None:
            obs_t = observation[:, 1:] == OBS_MEASURED
            m_geom = gest_mask & obs_t[..., 0]
            m_dur = gest_mask & obs_t[..., 1]
            m_warp = gest_mask & obs_t[..., 2]
            m_press = gest_mask & obs_t[..., 3]
            m_tiltx = gest_mask & obs_t[..., 4]
            m_tilty = gest_mask & obs_t[..., 5]
            m_nib = gest_mask & obs_t[..., 6]
        else:
            m_geom = m_dur = m_warp = m_press = m_tiltx = m_tilty = m_nib = gest_mask

        l_offset = _masked_l1(cont["rel_offset"], target_rel_offset[:, 1:], m_geom)
        l_scale = _masked_l1(cont["scale"], target_scale[:, 1:], m_geom)
        l_dur = _masked_l1(
            torch.log(cont["duration_ms"].clamp(min=1.0) / 100.0),
            torch.log(target_duration_ms[:, 1:].clamp(min=1.0) / 100.0),
            m_dur,
        )
        l_warp = _masked_l1(cont["time_warp"], target_time_warp[:, 1:], m_warp)
        l_press = _masked_l1(cont["pressure"], target_pressure[:, 1:], m_press)
        l_tilt = 0.5 * (
            _masked_l1(cont["tilt_xy"][..., 0], target_tilt_xy[:, 1:, :, 0], m_tiltx)
            + _masked_l1(cont["tilt_xy"][..., 1], target_tilt_xy[:, 1:, :, 1], m_tilty)
        )
        l_nib = _masked_l1(cont["nib_angle"], target_nib_angle[:, 1:], m_nib)

        l_cont = l_offset + l_scale + l_dur + l_warp + l_press + 0.5 * l_tilt + 0.5 * l_nib
        total = l_op + 0.5 * l_var + l_rfsq + 0.5 * l_cont

        return {
            "loss": total,
            "loss_op": l_op,
            "loss_variant": l_var,
            "loss_rfsq": l_rfsq,
            "loss_cont": l_cont,
            "loss_offset": l_offset,
            "loss_dur": l_dur,
            "loss_pressure": l_press,
        }

    def precompute_decode_context(
        self,
        graph_tokens: torch.Tensor,
        writer_cond: torch.Tensor,
        max_steps: int,
        graph_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Precompute step-invariant projections, RoPE, cross-KV caches, and self-KV buffers."""
        b = graph_tokens.shape[0]
        device = graph_tokens.device
        dtype = graph_tokens.dtype
        g_ctx = self.graph_proj(graph_tokens)
        w_ctx = self.writer_proj(writer_cond)

        films: List[Tuple[torch.Tensor, torch.Tensor]] = []
        cross_kvs: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = []
        kv_buffers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        head_dim = self.config.d_model // self.config.num_heads
        rope_cache = _build_rope_cache(max_steps, head_dim, device=device, dtype=dtype)
        cross_mask: Optional[torch.Tensor] = None
        if graph_mask is not None:
            valid = graph_mask[:, None, None, :]
            any_v = valid.any(dim=-1, keepdim=True)
            cross_mask = torch.where(any_v, valid, torch.ones_like(valid))

        for blk in self.blocks:
            film, ckv = blk.precompute_static_context(w_ctx, g_ctx)
            films.append(film)
            cross_kvs.append(ckv)
            kv_buffers.append(
                (
                    torch.empty(
                        (b, self.config.num_heads, max_steps, head_dim),
                        device=device,
                        dtype=dtype,
                    ),
                    torch.empty(
                        (b, self.config.num_heads, max_steps, head_dim),
                        device=device,
                        dtype=dtype,
                    ),
                )
            )
        return {
            "g_ctx": g_ctx,
            "w_ctx": w_ctx,
            "films": films,
            "cross_kvs": cross_kvs,
            "kv_buffers": kv_buffers,
            "rope_cache": rope_cache,
            "cross_mask": cross_mask,
        }

    def forward_step(
        self,
        ops: torch.Tensor,
        variants: torch.Tensor,
        rfsq_codes: torch.Tensor,
        cont_params: torch.Tensor,
        *,
        graph_tokens: torch.Tensor,
        writer_cond: torch.Tensor,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        position_offset: int = 0,
        graph_mask: Optional[torch.Tensor] = None,
        precomputed: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """Incremental KV-cached forward step returning (hidden [B, T_s, d], present_kv)."""
        x = self.encode_step_inputs(ops, variants, rfsq_codes, cont_params)
        if precomputed is not None:
            g_ctx = precomputed["g_ctx"]
            w_ctx = precomputed["w_ctx"]
            films = precomputed["films"]
            cross_kvs = precomputed["cross_kvs"]
            kv_buffers = precomputed["kv_buffers"]
            rope_cache = precomputed["rope_cache"]
            cross_mask = precomputed["cross_mask"]
            for i, blk in enumerate(self.blocks):
                x = blk(
                    x,
                    writer_ctx=w_ctx,
                    graph_ctx=g_ctx,
                    graph_mask=graph_mask,
                    position_offset=position_offset,
                    precomputed_film=films[i],
                    precomputed_cross_kv=cross_kvs[i],
                    kv_buffer=kv_buffers[i],
                    rope_cache=rope_cache,
                    precomputed_cross_mask=cross_mask,
                    use_cache=False,
                )
            return self.final_norm(x), None

        g_ctx = self.graph_proj(graph_tokens)
        w_ctx = self.writer_proj(writer_cond)
        present_kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for i, blk in enumerate(self.blocks):
            past_i = past_key_values[i] if past_key_values is not None else None
            x, present_i = blk(
                x,
                writer_ctx=w_ctx,
                graph_ctx=g_ctx,
                graph_mask=graph_mask,
                past_kv=past_i,
                position_offset=position_offset,
                use_cache=True,
            )
            present_kvs.append(present_i)
        return self.final_norm(x), present_kvs

    @torch.no_grad()
    def decode_free_running_batched(
        self,
        graph_tokens: torch.Tensor,
        writer_cond: torch.Tensor,
        min_glyphs: List[int],
        max_glyphs: List[int],
        max_steps: int = 192,
        temperature: float = 0.85,
        top_p: float = 0.95,
        seeds: Optional[List[int]] = None,
        graph_mask: Optional[torch.Tensor] = None,
        allow_cross_out: Optional[List[bool]] = None,
        use_cache: bool = True,
    ) -> List[Dict[str, object]]:
        """Batched grammar-masked free-running decoding with true KV-Cache (B >= 1).

        Runs all ``B`` chunks in parallel inside one batched Transformer rollout
        with per-chunk deterministic RNG, per-chunk ``GrammarState`` hard logit
        masking, and preallocated self-KV + static cross-KV caches.
        """
        device = graph_tokens.device
        dtype = graph_tokens.dtype
        bsz = int(graph_tokens.shape[0])
        assert len(min_glyphs) == bsz and len(max_glyphs) == bsz

        if seeds is None:
            seeds = [42 + i * 10007 for i in range(bsz)]
        if allow_cross_out is None:
            allow_cross_out = [True] * bsz

        max_steps = min(int(max_steps), self.config.max_context_len)
        max_min_needed = max(mg * 4 + 2 for mg in min_glyphs)
        if max_steps < max_min_needed:
            max_steps = min(max_min_needed, self.config.max_context_len)

        # Use CPU generators + batched single-transfer logits to avoid O(B*T) CUDA syncs
        # and ensure identical sampling behavior across CPU/CUDA devices.
        gens = [torch.Generator(device="cpu").manual_seed(int(s)) for s in seeds]
        states = [
            GrammarState(
                min_glyphs=int(min_glyphs[b]),
                max_glyphs=max(int(max_glyphs[b]), int(min_glyphs[b])),
                max_steps_per_glyph=12,
                max_steps_per_component=4,
                allow_cross_out=bool(allow_cross_out[b]),
            )
            for b in range(bsz)
        ]
        for st in states:
            st.step(int(ProgramOp.BOS))

        ops_lists: List[List[int]] = [[int(ProgramOp.BOS)] for _ in range(bsz)]
        var_lists: List[List[int]] = [[0] for _ in range(bsz)]
        code_lists: List[List[List[int]]] = [
            [[0] * self.config.rfsq_stages] for _ in range(bsz)
        ]
        init_cont = {
            "rel_offset": torch.zeros(2, device=device, dtype=dtype),
            "scale": torch.ones(2, device=device, dtype=dtype),
            "duration_ms": torch.tensor(60.0, device=device, dtype=dtype),
            "time_warp": torch.tensor([0.0, 0.33, 0.67, 1.0], device=device, dtype=dtype),
            "pressure": torch.full((4,), 0.5, device=device, dtype=dtype),
            "tilt_xy": torch.zeros((4, 2), device=device, dtype=dtype),
            "nib_angle": torch.zeros(4, device=device, dtype=dtype),
        }
        cont_records: List[List[Dict[str, torch.Tensor]]] = [
            [{k: v.clone() for k, v in init_cont.items()}] for _ in range(bsz)
        ]

        cur_ops = torch.full((bsz, 1), int(ProgramOp.BOS), dtype=torch.long, device=device)
        cur_vars = torch.zeros((bsz, 1), dtype=torch.long, device=device)
        cur_codes = torch.zeros(
            (bsz, 1, self.config.rfsq_stages), dtype=torch.long, device=device
        )
        cur_cont = torch.zeros((bsz, 1, CONT_PARAM_DIM), dtype=dtype, device=device)

        if use_cache:
            precomputed = self.precompute_decode_context(
                graph_tokens, writer_cond, max_steps=max_steps, graph_mask=graph_mask
            )
            ops_seq = cur_ops
            var_seq = cur_vars
            code_seq = cur_codes
            cont_seq = cur_cont
        else:
            precomputed = None
            g_ctx = self.graph_proj(graph_tokens)
            w_ctx = self.writer_proj(writer_cond)
            ops_seq = cur_ops
            var_seq = cur_vars
            code_seq = cur_codes
            cont_seq = cur_cont

        for step_idx in range(1, max_steps):
            remaining = max_steps - step_idx
            if use_cache:
                h_last, _ = self.forward_step(
                    cur_ops,
                    cur_vars,
                    cur_codes,
                    cur_cont,
                    graph_tokens=graph_tokens,
                    writer_cond=writer_cond,
                    position_offset=step_idx - 1,
                    graph_mask=graph_mask,
                    precomputed=precomputed,
                )  # [B, 1, d_model]
            else:
                x = self.encode_step_inputs(ops_seq, var_seq, code_seq, cont_seq)
                for blk in self.blocks:
                    x = blk(x, writer_ctx=w_ctx, graph_ctx=g_ctx, graph_mask=graph_mask)
                h_last = self.final_norm(x[:, -1:, :])

            h_flat = h_last[:, 0, :]  # [B, d_model]
            op_logits_raw = self.op_head(h_flat).detach().float().cpu()  # [B, num_ops]
            op_logits_cpu = apply_grammar_mask(
                op_logits_raw, states, remaining_steps=remaining
            )
            var_logits_cpu = self.variant_head(h_flat).detach().float().cpu()
            cont_step = self.cont_heads(h_last)
            packed = pack_continuous_params(
                cont_step["rel_offset"],
                cont_step["scale"],
                cont_step["duration_ms"],
                cont_step["time_warp"],
                cont_step["pressure"],
                cont_step["tilt_xy"],
                cont_step["nib_angle"],
            )  # [B, 1, CONT_PARAM_DIM]

            next_ops_b: List[int] = []
            next_vars_b: List[int] = []
            for b in range(bsz):
                if states[b].phase == GrammarPhase.DONE:
                    next_ops_b.append(int(ProgramOp.PAD))
                    next_vars_b.append(0)
                    continue
                op_b = int(
                    _sample_from_logits(
                        op_logits_cpu[b],
                        temperature=temperature,
                        top_p=top_p,
                        generator=gens[b],
                    ).item()
                )
                states[b].step(op_b)
                next_ops_b.append(op_b)
                if op_b == int(ProgramOp.SELECT_VARIANT):
                    v_b = int(
                        _sample_from_logits(
                            var_logits_cpu[b],
                            temperature=temperature,
                            top_p=top_p,
                            generator=gens[b],
                        ).item()
                    )
                else:
                    v_b = 0
                next_vars_b.append(v_b)

            # Conditioned multi-stage R-FSQ gesture codes (batched projection, single D2H sync)
            stage_h = h_flat
            step_codes_all: List[List[int]] = [[] for _ in range(bsz)]
            need_rfsq = [
                op in (int(ProgramOp.GESTURE), int(ProgramOp.CROSS_OUT))
                for op in next_ops_b
            ]
            any_rfsq = any(need_rfsq)
            for r, head in enumerate(self.rfsq_heads):
                if any_rfsq:
                    logits_r_cpu = head(stage_h).detach().float().cpu()  # [B, V]
                    chosen_r = [
                        int(
                            _sample_from_logits(
                                logits_r_cpu[b],
                                temperature=temperature,
                                top_p=top_p,
                                generator=gens[b],
                            ).item()
                        )
                        if need_rfsq[b]
                        else 0
                        for b in range(bsz)
                    ]
                else:
                    chosen_r = [0] * bsz
                for b in range(bsz):
                    step_codes_all[b].append(chosen_r[b])
                if r < len(self.rfsq_cond_embs):
                    c_tensor = torch.tensor(chosen_r, dtype=torch.long, device=device)
                    stage_h = stage_h + self.rfsq_cond_embs[r](c_tensor)

            all_done = True
            for b in range(bsz):
                if next_ops_b[b] != int(ProgramOp.PAD):
                    ops_lists[b].append(next_ops_b[b])
                    var_lists[b].append(next_vars_b[b])
                    code_lists[b].append(step_codes_all[b])
                    cont_records[b].append(
                        {k: v[b, 0].detach() for k, v in cont_step.items()}
                    )
                if states[b].phase != GrammarPhase.DONE:
                    all_done = False

            if all_done:
                break

            cur_ops = torch.tensor(next_ops_b, dtype=torch.long, device=device).unsqueeze(1)
            cur_vars = torch.tensor(next_vars_b, dtype=torch.long, device=device).unsqueeze(1)
            cur_codes = torch.tensor(
                step_codes_all, dtype=torch.long, device=device
            ).unsqueeze(1)
            cur_cont = packed

            if not use_cache:
                ops_seq = torch.cat([ops_seq, cur_ops], dim=1)
                var_seq = torch.cat([var_seq, cur_vars], dim=1)
                code_seq = torch.cat([code_seq, cur_codes], dim=1)
                cont_seq = torch.cat([cont_seq, cur_cont], dim=1)

        results: List[Dict[str, object]] = []
        for b in range(bsz):
            is_valid, reason = validate_program_ops(
                ops_lists[b], min_glyphs=int(min_glyphs[b])
            )
            results.append(
                {
                    "ops": ops_lists[b],
                    "variants": var_lists[b],
                    "rfsq_codes": code_lists[b],
                    "cont_params": cont_records[b],
                    "is_valid": is_valid,
                    "validation_reason": reason,
                    "glyph_count": states[b].glyph_count,
                    "gesture_count": states[b].total_gestures,
                }
            )
        return results

    @torch.no_grad()
    def decode_free_running(
        self,
        graph_tokens: torch.Tensor,
        writer_cond: torch.Tensor,
        min_glyphs: int = 1,
        max_glyphs: int = 64,
        max_steps: int = 192,
        temperature: float = 0.85,
        top_p: float = 0.95,
        seed: int = 42,
        graph_mask: Optional[torch.Tensor] = None,
        allow_cross_out: bool = True,
        use_cache: bool = True,
    ) -> Dict[str, object]:
        """Grammar-masked autoregressive free-running decoding (B=1) with true KV-Cache."""
        assert graph_tokens.shape[0] == 1, "decode_free_running expects batch size 1"
        return self.decode_free_running_batched(
            graph_tokens=graph_tokens,
            writer_cond=writer_cond,
            min_glyphs=[min_glyphs],
            max_glyphs=[max_glyphs],
            max_steps=max_steps,
            temperature=temperature,
            top_p=top_p,
            seeds=[seed],
            graph_mask=graph_mask,
            allow_cross_out=[allow_cross_out],
            use_cache=use_cache,
        )[0]
