"""Rectified Flow Diffusion Transformer (FlowDiT) for Route A (MotorFlow).

Predicts velocity field v_theta(z_t, t, G, z_w) along the straight rectified
flow path z_t = (1 - t) * eps + t * z_1, conditioned via AdaLN-Zero on timestep
t + WriterPosterior and cross-attention on DocumentGraph tokens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .motor_vae import RMSNorm


@dataclass
class FlowDiTConfig:
    """Configuration for FlowDiT (full: 12 layers, d=640, 10 heads)."""

    num_layers: int = 12
    d_model: int = 640
    num_heads: int = 10
    d_latent: int = 64
    d_graph: int = 256
    d_writer: int = 256
    mlp_ratio: float = 3.0
    adaln_bottleneck: int = 160
    dropout: float = 0.0
    max_seq_len: int = 2048
    cfg_drop_prob: float = 0.1

    @classmethod
    def tiny(
        cls, d_latent: int = 16, d_graph: int = 64, d_writer: int = 64
    ) -> "FlowDiTConfig":
        return cls(
            num_layers=2,
            d_model=128,
            num_heads=4,
            d_latent=d_latent,
            d_graph=d_graph,
            d_writer=d_writer,
            mlp_ratio=2.0,
            adaln_bottleneck=32,
            dropout=0.0,
            max_seq_len=512,
        )

    @classmethod
    def full(
        cls, d_latent: int = 64, d_graph: int = 384, d_writer: int = 256
    ) -> "FlowDiTConfig":
        return cls(
            num_layers=12,
            d_model=640,
            num_heads=10,
            d_latent=d_latent,
            d_graph=d_graph,
            d_writer=d_writer,
            mlp_ratio=2.5,
            adaln_bottleneck=128,
            dropout=0.0,
            max_seq_len=2048,
        )


def _apply_rope_1d(
    q: torch.Tensor, k: torch.Tensor, base: float = 10000.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D Rotary Positional Embeddings to q, k of shape [B, H, L, D]."""
    seq_len = q.shape[2]
    head_dim = q.shape[3]
    half = head_dim // 2
    device = q.device

    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half)
    )
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [L, half]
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


class TimestepEmbedder(nn.Module):
    """Sinusoidal continuous timestep t in [0, 1] -> d_model MLP."""

    def __init__(self, d_model: int, freq_dim: int = 256) -> None:
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half, 1)
        )
        args = (t.float() * 1000.0).unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.freq_dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb.to(self.mlp[0].weight.dtype))


class FlowDiTBlock(nn.Module):
    """DiT block with bottleneck AdaLN-Zero, RoPE self-attn, graph cross-attn, and FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        mlp_ratio: float = 3.0,
        adaln_bottleneck: int = 160,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout = dropout

        # Self-attention
        self.norm1 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_proj = nn.Linear(d_model, d_model)

        # Cross-attention to DocumentGraph tokens
        self.norm_cross_q = RMSNorm(d_model)
        self.norm_cross_kv = RMSNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model)
        self.cross_kv = nn.Linear(d_model, 2 * d_model)
        self.cross_proj = nn.Linear(d_model, d_model)

        # Feed-forward
        self.norm2 = nn.LayerNorm(d_model, elementwise_affine=False, eps=1e-6)
        hidden = int(round(d_model * mlp_ratio))
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

        # Bottleneck AdaLN-Zero modulation -> 6 * d_model:
        # (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        self.adaln_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, adaln_bottleneck),
            nn.SiLU(),
            nn.Linear(adaln_bottleneck, 6 * d_model),
        )
        nn.init.zeros_(self.adaln_mod[-1].weight)
        nn.init.zeros_(self.adaln_mod[-1].bias)

    @staticmethod
    def _modulate(
        x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        graph_ctx: torch.Tensor,
        latent_mask: Optional[torch.Tensor] = None,
        graph_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, l_len, d = x.shape
        mod = self.adaln_mod(cond).chunk(6, dim=-1)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod

        # 1. Self-Attention with AdaLN-Zero + 1D RoPE
        h = self._modulate(self.norm1(x), shift_msa, scale_msa)
        qkv = self.self_qkv(h).view(b, l_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = _apply_rope_1d(q, k)

        self_mask = None
        if latent_mask is not None:
            valid = latent_mask[:, None, None, :]
            any_v = valid.any(dim=-1, keepdim=True)
            self_mask = torch.where(any_v, valid, torch.ones_like(valid))

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=self_mask, dropout_p=self.dropout if self.training else 0.0
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, l_len, d)
        x = x + gate_msa.unsqueeze(1) * self.self_proj(attn_out)

        # 2. Cross-Attention to DocumentGraph tokens
        if graph_ctx.shape[1] > 0:
            hq = self.norm_cross_q(x)
            hkv = self.norm_cross_kv(graph_ctx)
            cq = self.cross_q(hq).view(b, l_len, self.num_heads, self.head_dim).transpose(1, 2)
            ckv = self.cross_kv(hkv).view(
                b, graph_ctx.shape[1], 2, self.num_heads, self.head_dim
            )
            ck, cv = ckv.unbind(dim=2)
            ck, cv = ck.transpose(1, 2), cv.transpose(1, 2)

            cross_mask = None
            if graph_mask is not None:
                valid_g = graph_mask[:, None, None, :]
                any_g = valid_g.any(dim=-1, keepdim=True)
                cross_mask = torch.where(any_g, valid_g, torch.ones_like(valid_g))

            cross_out = F.scaled_dot_product_attention(
                cq,
                ck,
                cv,
                attn_mask=cross_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
            cross_out = cross_out.transpose(1, 2).contiguous().view(b, l_len, d)
            x = x + self.cross_proj(cross_out)

        # 3. Feed-forward with AdaLN-Zero
        h2 = self._modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + gate_mlp.unsqueeze(1) * self.ffn(h2)
        return x


class FlowDiT(nn.Module):
    """Rectified Flow Diffusion Transformer predicting v_theta(z_t, t, G, z_w)."""

    def __init__(self, config: Optional[FlowDiTConfig] = None) -> None:
        super().__init__()
        self.config = config or FlowDiTConfig.full()
        c = self.config
        self.gradient_checkpointing: bool = False

        self.x_in = nn.Linear(c.d_latent, c.d_model)
        self.t_embedder = TimestepEmbedder(c.d_model)
        self.writer_proj = nn.Sequential(
            nn.Linear(c.d_writer, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, c.d_model),
        )
        self.graph_proj = nn.Linear(c.d_graph, c.d_model)
        self.null_writer = nn.Parameter(torch.zeros(1, c.d_model))

        self.blocks = nn.ModuleList(
            [
                FlowDiTBlock(
                    d_model=c.d_model,
                    num_heads=c.num_heads,
                    mlp_ratio=c.mlp_ratio,
                    adaln_bottleneck=c.adaln_bottleneck,
                    dropout=c.dropout,
                )
                for _ in range(c.num_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(c.d_model, elementwise_affine=False, eps=1e-6)
        self.final_adaln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(c.d_model, 2 * c.d_model),
        )
        self.x_out = nn.Linear(c.d_model, c.d_latent)
        nn.init.zeros_(self.final_adaln[-1].weight)
        nn.init.zeros_(self.final_adaln[-1].bias)
        nn.init.zeros_(self.x_out.weight)
        nn.init.zeros_(self.x_out.bias)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        graph_tokens: torch.Tensor,
        writer_cond: Optional[torch.Tensor] = None,
        latent_mask: Optional[torch.Tensor] = None,
        graph_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict velocity field v_theta(z_t, t, G, z_w) with same shape as z_t."""
        b = z_t.shape[0]
        x = self.x_in(z_t)
        t_emb = self.t_embedder(t)

        if writer_cond is None:
            w_emb = self.null_writer.expand(b, -1).to(dtype=t_emb.dtype)
        else:
            w_emb = self.writer_proj(writer_cond)
        cond = t_emb + w_emb

        g_ctx = self.graph_proj(graph_tokens)

        for blk in self.blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x = grad_checkpoint(
                    lambda h_in, c_in, g_in, _blk=blk: _blk(
                        h_in,
                        cond=c_in,
                        graph_ctx=g_in,
                        latent_mask=latent_mask,
                        graph_mask=graph_mask,
                    ),
                    x,
                    cond,
                    g_ctx,
                    use_reentrant=False,
                )
            else:
                x = blk(
                    x,
                    cond=cond,
                    graph_ctx=g_ctx,
                    latent_mask=latent_mask,
                    graph_mask=graph_mask,
                )

        shift, scale = self.final_adaln(cond).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        v_pred = self.x_out(x)
        if latent_mask is not None:
            v_pred = v_pred * latent_mask.unsqueeze(-1).to(v_pred.dtype)
        return v_pred

    def compute_flow_loss(
        self,
        z_1: torch.Tensor,
        graph_tokens: torch.Tensor,
        writer_cond: torch.Tensor,
        latent_mask: Optional[torch.Tensor] = None,
        graph_mask: Optional[torch.Tensor] = None,
        cfg_drop_prob: Optional[float] = None,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Rectified Flow velocity matching MSE loss on z_t = (1-t)*eps + t*z_1."""
        b = z_1.shape[0]
        device = z_1.device
        dtype = z_1.dtype

        if latent_mask is None:
            latent_mask = torch.ones(z_1.shape[:2], dtype=torch.bool, device=device)

        # Logit-normal timestep sampling (focusing capacity on mid-trajectories)
        u = torch.randn((b,), device=device, dtype=torch.float32, generator=generator)
        t = torch.sigmoid(u).clamp(1e-4, 1.0 - 1e-4).to(dtype)

        eps = torch.randn(z_1.shape, device=device, dtype=dtype, generator=generator)
        t_view = t[:, None, None]
        z_t = (1.0 - t_view) * eps + t_view * z_1
        target_v = z_1 - eps

        # Classifier-free guidance conditioning dropout during training
        drop_p = self.config.cfg_drop_prob if cfg_drop_prob is None else cfg_drop_prob
        w_in = writer_cond
        if self.training and drop_p > 0.0:
            keep = (
                torch.rand((b, 1), device=device, generator=generator) >= drop_p
            ).to(writer_cond.dtype)
            w_in = writer_cond * keep

        pred_v = self.forward(
            z_t=z_t,
            t=t,
            graph_tokens=graph_tokens,
            writer_cond=w_in,
            latent_mask=latent_mask,
            graph_mask=graph_mask,
        )

        m = latent_mask.unsqueeze(-1).to(pred_v.dtype)
        denom = (m.sum() * z_1.shape[-1]).clamp(min=1.0)
        loss = ((pred_v - target_v).pow(2) * m).sum() / denom
        return {
            "loss": loss,
            "t_mean": t.detach().mean(),
            "v_pred_norm": pred_v.detach().norm(dim=-1).mean(),
        }
