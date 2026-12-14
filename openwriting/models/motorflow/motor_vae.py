"""Structure-anchored continuous kinematic autoencoder (MotorVAE) for Route A (MotorFlow).

Compresses variable-length MotorIR Bezier + kinematic dynamics segments into
local latent blocks with geometry reconstruction and strictly masked dynamics
losses (supervising only ``Observation.MEASURED`` channels).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

# Segment kinematic feature layout (total = 29 continuous features):
#   [0:8]   bezier_local (4 control points x 2 coords, normalized to node frame)
#   [8:9]   log_duration (log(max(duration_ms, 1.0) / 100.0))
#   [9:13]  time_warp (4 monotonic values in [0, 1])
#   [13:17] pressure (4 values in [0, 1])
#   [17:25] tilt_xy (4 control points x 2)
#   [25:29] nib_angle (4 angles in radians)
SEGMENT_FEAT_DIM = 29
NUM_OPERATIONS = 7
OBS_MEASURED = 1  # Mirrors openwriting.contracts.motor_ir.Observation.MEASURED


@dataclass
class MotorVAEConfig:
    """Configuration for MotorVAE (~14M params at 'full', ~0.2M at 'tiny')."""

    d_model: int = 384
    enc_layers: int = 4
    dec_layers: int = 4
    num_heads: int = 6
    ffn_mult: float = 3.5
    d_latent: int = 64
    block_stride: int = 4
    dropout: float = 0.0
    kl_weight: float = 1e-4
    free_bits: float = 0.05
    min_duration_ms: float = 5.0
    max_bezier_residual: float = 1.5
    # U1: DiffInk/DiffMath-inspired perceptual content & writer-style latent regularization
    content_vocab_size: int = 1024
    num_struct_classes: int = 24
    d_aux: int = 128
    d_style: int = 256
    style_queue_size: int = 64
    style_temperature: float = 0.1
    content_reg_weight: float = 0.15
    style_reg_weight: float = 0.15

    @classmethod
    def tiny(cls) -> "MotorVAEConfig":
        return cls(
            d_model=64,
            enc_layers=2,
            dec_layers=2,
            num_heads=4,
            ffn_mult=2.0,
            d_latent=16,
            block_stride=2,
            dropout=0.0,
            d_aux=32,
            d_style=256,
        )

    @classmethod
    def full(cls) -> "MotorVAEConfig":
        return cls(
            d_model=384,
            enc_layers=4,
            dec_layers=4,
            num_heads=6,
            ffn_mult=3.0,
            d_latent=64,
            block_stride=4,
            dropout=0.05,
            d_aux=128,
            d_style=256,
        )


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).type_as(x) * self.weight


class _SinusoidalPosEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._build(max_len, d_model), persistent=False)

    @staticmethod
    def _build(length: int, d_model: int) -> torch.Tensor:
        pos = torch.arange(length, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(length, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        return pe

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        if seq_len > self.pe.shape[0]:
            pe = self._build(seq_len, self.d_model).to(device=x.device, dtype=x.dtype)
        else:
            pe = self.pe[:seq_len].to(dtype=x.dtype)
        return x + pe.unsqueeze(0)


class _TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_mult: float = 3.5,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = dropout

        hidden = int(round(d_model * ffn_mult))
        self.norm2 = RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        b, n, d = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, N, D]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None:
            # key_padding_mask: True for valid tokens
            valid = key_padding_mask[:, None, None, :]  # [B, 1, 1, N]
            # Avoid all-False rows producing NaN in softmax
            any_valid = valid.any(dim=-1, keepdim=True)
            valid = torch.where(any_valid, valid, torch.ones_like(valid))
            attn_mask = valid

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(b, n, d)
        x = x + self.proj(out)
        x = x + self.ffn(self.norm2(x))
        return x


def _logits_to_monotonic_time_warp(raw: torch.Tensor) -> torch.Tensor:
    """Convert raw [..., 4] logits into strictly monotonic time_warp in [0, 1].

    Guarantees: 0.0 == w[0] < w[1] < w[2] < w[3] == 1.0.
    """
    # Use first 3 logits as positive interval lengths summing to 1.0.
    gaps = F.softmax(raw[..., :3], dim=-1)
    # Mix with tiny uniform floor to ensure strict monotonicity under fp16/bf16.
    gaps = gaps * 0.94 + 0.02
    gaps = gaps / gaps.sum(dim=-1, keepdim=True)
    c1 = gaps[..., 0:1]
    c2 = c1 + gaps[..., 1:2]
    zeros = torch.zeros_like(c1)
    ones = torch.ones_like(c1)
    return torch.cat([zeros, c1, c2, ones], dim=-1)


def pack_segment_features(
    bezier_local: torch.Tensor,
    duration_ms: torch.Tensor,
    time_warp: torch.Tensor,
    pressure: torch.Tensor,
    tilt_xy: torch.Tensor,
    nib_angle: torch.Tensor,
) -> torch.Tensor:
    """Pack structured kinematic tensors into [B, S, 29] MotorVAE input tensor."""
    b, s = duration_ms.shape
    bez = bezier_local.reshape(b, s, 8)
    log_dur = torch.log(duration_ms.clamp(min=1.0) / 100.0).unsqueeze(-1)
    tilt = tilt_xy.reshape(b, s, 8)
    return torch.cat([bez, log_dur, time_warp, pressure, tilt, nib_angle], dim=-1)


class MotorVAE(nn.Module):
    """Structure-anchored kinematic VAE compressing MotorIR segments into latent blocks."""

    def __init__(self, config: Optional[MotorVAEConfig] = None) -> None:
        super().__init__()
        self.config = config or MotorVAEConfig.full()
        c = self.config
        self.gradient_checkpointing: bool = False

        self.in_proj = nn.Linear(SEGMENT_FEAT_DIM, c.d_model)
        self.op_emb = nn.Embedding(NUM_OPERATIONS, c.d_model)
        self.pos_enc_seg = _SinusoidalPosEncoding(c.d_model)
        self.pos_enc_blk = _SinusoidalPosEncoding(c.d_model)

        self.enc_conv_in = nn.Sequential(
            nn.Conv1d(c.d_model, c.d_model, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(
                c.d_model,
                c.d_model,
                kernel_size=c.block_stride,
                stride=c.block_stride,
            ),
        )
        self.encoder_blocks = nn.ModuleList(
            [
                _TransformerBlock(c.d_model, c.num_heads, c.ffn_mult, c.dropout)
                for _ in range(c.enc_layers)
            ]
        )
        self.enc_norm = RMSNorm(c.d_model)
        self.to_mu = nn.Linear(c.d_model, c.d_latent)
        self.to_logvar = nn.Linear(c.d_model, c.d_latent)

        self.from_latent = nn.Linear(c.d_latent, c.d_model)
        self.decoder_blocks = nn.ModuleList(
            [
                _TransformerBlock(c.d_model, c.num_heads, c.ffn_mult, c.dropout)
                for _ in range(c.dec_layers)
            ]
        )
        self.dec_norm = RMSNorm(c.d_model)
        self.dec_conv_up = nn.Sequential(
            nn.ConvTranspose1d(
                c.d_model,
                c.d_model,
                kernel_size=c.block_stride,
                stride=c.block_stride,
            ),
            nn.GELU(),
            nn.Conv1d(c.d_model, c.d_model, kernel_size=3, padding=1),
        )
        self.out_norm = RMSNorm(c.d_model)

        # Structured kinematic prediction heads
        self.bezier_head = nn.Linear(c.d_model, 8)
        self.duration_head = nn.Linear(c.d_model, 1)
        self.time_warp_head = nn.Linear(c.d_model, 4)
        self.pressure_head = nn.Linear(c.d_model, 4)
        self.tilt_head = nn.Linear(c.d_model, 8)
        self.nib_angle_head = nn.Linear(c.d_model, 4)
        self.op_head = nn.Linear(c.d_model, NUM_OPERATIONS)

        # U1: Lightweight latent-space perceptual content/structure & writer-style heads
        self.content_trunk = nn.Sequential(
            nn.Linear(c.d_latent, c.d_aux),
            nn.GELU(),
            RMSNorm(c.d_aux),
        )
        self.content_glyph_head = nn.Linear(c.d_aux, c.content_vocab_size)
        self.content_struct_head = nn.Linear(c.d_aux, c.num_struct_classes)

        self.style_pool_gate = nn.Linear(c.d_latent, 1)
        self.style_head = nn.Sequential(
            nn.Linear(c.d_latent, c.d_aux),
            nn.GELU(),
            RMSNorm(c.d_aux),
            nn.Linear(c.d_aux, c.d_style),
        )
        # Persistent detached writer-embedding queue for InfoNCE contrastive reg even at B=1
        self.register_buffer(
            "_style_queue",
            torch.zeros((c.style_queue_size, c.d_style), dtype=torch.float32),
            persistent=True,
        )
        self.register_buffer(
            "_style_queue_ids",
            torch.full((c.style_queue_size,), -1, dtype=torch.long),
            persistent=True,
        )
        self.register_buffer(
            "_style_queue_ptr",
            torch.zeros((1,), dtype=torch.long),
            persistent=True,
        )

    def predict_latent_aux(
        self,
        z: torch.Tensor,
        block_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Project VAE latent blocks [B, L, d_latent] to content/struct logits & style emb."""
        b, l_blk, _ = z.shape
        if block_mask is None:
            block_mask = torch.ones((b, l_blk), dtype=torch.bool, device=z.device)

        h_c = self.content_trunk(z)
        glyph_logits = self.content_glyph_head(h_c)  # [B, L, V]
        struct_logits = self.content_struct_head(h_c)  # [B, L, C]

        gate_logits = self.style_pool_gate(z).squeeze(-1)  # [B, L]
        any_valid = block_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(any_valid, block_mask, torch.ones_like(block_mask))
        gate_logits = gate_logits.masked_fill(~safe_mask, -1e4)
        pool_w = F.softmax(gate_logits.float(), dim=-1).to(z.dtype).unsqueeze(-1)
        z_pooled = (z * pool_w).sum(dim=1)  # [B, d_latent]
        style_emb = F.normalize(self.style_head(z_pooled).float(), dim=-1, eps=1e-6)
        return {
            "glyph_logits": glyph_logits,
            "struct_logits": struct_logits,
            "style_emb": style_emb,
        }

    @torch.no_grad()
    def _enqueue_style(
        self, emb: torch.Tensor, writer_ids: torch.Tensor
    ) -> None:
        """Push detached writer embeddings into persistent FIFO ring buffer."""
        q_size = int(self._style_queue.shape[0])
        if q_size <= 0:
            return
        ptr = int(self._style_queue_ptr.item())
        for i in range(emb.shape[0]):
            wid = int(writer_ids[i].item())
            if wid < 0:
                continue
            self._style_queue[ptr] = emb[i].detach().float()
            self._style_queue_ids[ptr] = wid
            ptr = (ptr + 1) % q_size
        self._style_queue_ptr.fill_(ptr)

    def _pad_to_stride(
        self, x: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], int]:
        stride = self.config.block_stride
        orig_len = x.shape[1]
        rem = orig_len % stride
        pad = (stride - rem) % stride
        if pad > 0:
            x = F.pad(x, (0, 0, 0, pad))
            if mask is not None:
                mask = F.pad(mask, (0, pad), value=False)
        return x, mask, orig_len

    def encode(
        self,
        seg_features: torch.Tensor,
        operations: Optional[torch.Tensor] = None,
        seg_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode variable-length segments [B, S, 29] into latent block params.

        Returns:
            mu: [B, L, d_latent]
            logvar: [B, L, d_latent]
            block_mask: BoolTensor[B, L]
        """
        b, s, _ = seg_features.shape
        device = seg_features.device
        if seg_mask is None:
            seg_mask = torch.ones((b, s), dtype=torch.bool, device=device)

        h = self.in_proj(seg_features)
        if operations is not None:
            h = h + self.op_emb(operations.clamp(0, NUM_OPERATIONS - 1))
        h = self.pos_enc_seg(h)
        h = h * seg_mask.unsqueeze(-1).to(h.dtype)

        h_pad, mask_pad, _ = self._pad_to_stride(h, seg_mask)
        assert mask_pad is not None
        stride = self.config.block_stride
        block_mask = mask_pad.view(b, -1, stride).any(dim=-1)  # [B, L]

        h_blk = self.enc_conv_in(h_pad.transpose(1, 2)).transpose(1, 2)
        h_blk = self.pos_enc_blk(h_blk)
        for blk in self.encoder_blocks:
            if self.gradient_checkpointing and self.training and h_blk.requires_grad:
                h_blk = grad_checkpoint(
                    lambda t, _blk=blk: _blk(t, key_padding_mask=block_mask),
                    h_blk,
                    use_reentrant=False,
                )
            else:
                h_blk = blk(h_blk, key_padding_mask=block_mask)
        h_blk = self.enc_norm(h_blk)

        mu = self.to_mu(h_blk)
        logvar = self.to_logvar(h_blk).clamp(min=-10.0, max=4.0)
        return mu, logvar, block_mask

    def reparameterize(
        self,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn(
            mu.shape, device=mu.device, dtype=mu.dtype, generator=generator
        )
        return mu + std * eps

    def decode(
        self,
        z: torch.Tensor,
        target_seq_len: Optional[int] = None,
        block_mask: Optional[torch.Tensor] = None,
        anchor_mode: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Decode latent blocks [B, L, d_latent] back into kinematic segment dict."""
        b, l_blk, _ = z.shape
        if block_mask is None:
            block_mask = torch.ones((b, l_blk), dtype=torch.bool, device=z.device)

        h = self.pos_enc_blk(self.from_latent(z))
        for blk in self.decoder_blocks:
            if self.gradient_checkpointing and self.training and h.requires_grad:
                h = grad_checkpoint(
                    lambda t, _blk=blk: _blk(t, key_padding_mask=block_mask),
                    h,
                    use_reentrant=False,
                )
            else:
                h = blk(h, key_padding_mask=block_mask)
        h = self.dec_norm(h)

        h_seg = self.dec_conv_up(h.transpose(1, 2)).transpose(1, 2)
        if target_seq_len is not None:
            h_seg = h_seg[:, :target_seq_len, :]
        h_seg = self.out_norm(h_seg)
        s = h_seg.shape[1]

        bezier_raw = self.bezier_head(h_seg).view(b, s, 4, 2)
        if anchor_mode:
            bezier_local = (
                torch.tanh(bezier_raw) * self.config.max_bezier_residual
            )
        else:
            bezier_local = bezier_raw

        duration_ms = (
            F.softplus(self.duration_head(h_seg).squeeze(-1)) * 80.0
            + self.config.min_duration_ms
        )
        time_warp = _logits_to_monotonic_time_warp(self.time_warp_head(h_seg))
        pressure = torch.sigmoid(self.pressure_head(h_seg))
        tilt_xy = torch.tanh(self.tilt_head(h_seg).view(b, s, 4, 2)) * 0.75
        nib_angle = torch.tanh(self.nib_angle_head(h_seg)) * math.pi
        op_logits = self.op_head(h_seg)

        return {
            "bezier_local": bezier_local,
            "duration_ms": duration_ms,
            "time_warp": time_warp,
            "pressure": pressure,
            "tilt_xy": tilt_xy,
            "nib_angle": nib_angle,
            "op_logits": op_logits,
        }

    def forward(
        self,
        seg_features: torch.Tensor,
        operations: Optional[torch.Tensor] = None,
        seg_mask: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        generator: Optional[torch.Generator] = None,
    ) -> Dict[str, torch.Tensor]:
        s = seg_features.shape[1]
        mu, logvar, block_mask = self.encode(seg_features, operations, seg_mask)
        z = self.reparameterize(
            mu, logvar, deterministic=deterministic, generator=generator
        )
        decoded = self.decode(z, target_seq_len=s, block_mask=block_mask)
        decoded["mu"] = mu
        decoded["logvar"] = logvar
        decoded["z"] = z
        decoded["block_mask"] = block_mask
        return decoded

    @staticmethod
    def _masked_mse(
        pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Compute MSE over boolean mask [B, S]; returns 0.0 when mask is empty."""
        m = mask.to(dtype=pred.dtype)
        while m.ndim < pred.ndim:
            m = m.unsqueeze(-1)
        denom = m.sum() * (pred.numel() // max(mask.numel(), 1))
        if denom.item() == 0:
            return pred.sum() * 0.0
        sq_err = (pred - target).pow(2) * m
        return sq_err.sum() / denom.clamp(min=1.0)

    def compute_loss(
        self,
        target_bezier: torch.Tensor,
        target_duration_ms: torch.Tensor,
        target_time_warp: torch.Tensor,
        target_pressure: torch.Tensor,
        target_tilt_xy: torch.Tensor,
        target_nib_angle: torch.Tensor,
        observation: torch.Tensor,
        operations: Optional[torch.Tensor] = None,
        seg_mask: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
        *,
        block_glyph_targets: Optional[torch.Tensor] = None,
        block_struct_targets: Optional[torch.Tensor] = None,
        ctc_targets: Optional[torch.Tensor] = None,
        ctc_target_lengths: Optional[torch.Tensor] = None,
        writer_target_emb: Optional[torch.Tensor] = None,
        writer_ids: Optional[torch.Tensor] = None,
        update_style_queue: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Compute geometry reconstruction + strictly masked dynamics + KL + U1 latent reg.

        ``observation`` has shape ``[B, S, 7]`` matching Frozen Contract v1.0:
        channel order: [geometry, duration, time_warp, pressure, tilt_x, tilt_y, nib_angle].
        Only channels with ``observation == OBS_MEASURED (1)`` are supervised.

        U1 Latent Regularization (per DiffInk ICLR 2026 & DiffMath 2026):
        - ``L_content_reg``: per-block glyph-class CE + structural-token CE + sequence CTC.
        - ``L_style_reg``: writer-embedding cosine alignment + FIFO-queue InfoNCE contrastive.
        """
        b, s = target_duration_ms.shape
        device = target_duration_ms.device
        if seg_mask is None:
            seg_mask = torch.ones((b, s), dtype=torch.bool, device=device)

        seg_features = pack_segment_features(
            target_bezier,
            target_duration_ms,
            target_time_warp,
            target_pressure,
            target_tilt_xy,
            target_nib_angle,
        )
        out = self.forward(
            seg_features,
            operations=operations,
            seg_mask=seg_mask,
            deterministic=False,
            generator=generator,
        )

        # Channel masks: strictly Observation.MEASURED == 1 & valid segment
        obs_m = observation == OBS_MEASURED
        m_geom = obs_m[..., 0] & seg_mask
        m_dur = obs_m[..., 1] & seg_mask
        m_warp = obs_m[..., 2] & seg_mask
        m_press = obs_m[..., 3] & seg_mask
        m_tiltx = obs_m[..., 4] & seg_mask
        m_tilty = obs_m[..., 5] & seg_mask
        m_nib = obs_m[..., 6] & seg_mask

        l_geom = self._masked_mse(out["bezier_local"], target_bezier, m_geom)
        l_dur = self._masked_mse(
            torch.log(out["duration_ms"].clamp(min=1.0) / 100.0),
            torch.log(target_duration_ms.clamp(min=1.0) / 100.0),
            m_dur,
        )
        l_warp = self._masked_mse(out["time_warp"], target_time_warp, m_warp)
        l_press = self._masked_mse(out["pressure"], target_pressure, m_press)
        l_tiltx = self._masked_mse(
            out["tilt_xy"][..., 0], target_tilt_xy[..., 0], m_tiltx
        )
        l_tilty = self._masked_mse(
            out["tilt_xy"][..., 1], target_tilt_xy[..., 1], m_tilty
        )
        l_nib = self._masked_mse(out["nib_angle"], target_nib_angle, m_nib)

        l_op = out["op_logits"].sum() * 0.0
        if operations is not None and seg_mask.any():
            l_op = F.cross_entropy(
                out["op_logits"][seg_mask],
                operations[seg_mask].long().clamp(0, NUM_OPERATIONS - 1),
            )

        # KL divergence with free-bits floor
        mu = out["mu"]
        logvar = out["logvar"]
        blk_bool = out["block_mask"]
        blk_mask = blk_bool.unsqueeze(-1).to(mu.dtype)
        kl_per_dim = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        kl_per_dim = torch.clamp(kl_per_dim, min=self.config.free_bits)
        denom = (blk_mask.sum() * mu.shape[-1]).clamp(min=1.0)
        l_kl = (kl_per_dim * blk_mask).sum() / denom

        # U1: Auxiliary content/structure & writer-style latent regularization
        l_content_reg = mu.sum() * 0.0
        l_style_reg = mu.sum() * 0.0
        need_content = (
            block_glyph_targets is not None
            or block_struct_targets is not None
            or (ctc_targets is not None and ctc_target_lengths is not None)
        )
        need_style = writer_target_emb is not None

        if need_content or need_style:
            aux = self.predict_latent_aux(out["z"], blk_bool)
            if need_content:
                terms: list[Tuple[float, torch.Tensor]] = []
                if block_glyph_targets is not None:
                    g_mask = blk_bool & (block_glyph_targets > 0)
                    if g_mask.any():
                        l_g = F.cross_entropy(
                            aux["glyph_logits"][g_mask],
                            block_glyph_targets[g_mask]
                            .long()
                            .clamp(0, self.config.content_vocab_size - 1),
                        )
                        terms.append((0.5, l_g))
                if block_struct_targets is not None:
                    s_mask = blk_bool & (block_struct_targets >= 0)
                    if s_mask.any():
                        l_s = F.cross_entropy(
                            aux["struct_logits"][s_mask],
                            block_struct_targets[s_mask]
                            .long()
                            .clamp(0, self.config.num_struct_classes - 1),
                        )
                        terms.append((0.2, l_s))
                if (
                    ctc_targets is not None
                    and ctc_target_lengths is not None
                    and ctc_targets.numel() > 0
                ):
                    in_lens = blk_bool.long().sum(dim=-1).clamp(min=1)
                    valid_ctc = (ctc_target_lengths > 0) & (in_lens >= ctc_target_lengths)
                    if valid_ctc.all():
                        log_probs = F.log_softmax(
                            aux["glyph_logits"].float(), dim=-1
                        ).transpose(0, 1)  # [L, B, V]
                        l_ctc = F.ctc_loss(
                            log_probs,
                            ctc_targets.long().clamp(1, self.config.content_vocab_size - 1),
                            in_lens.cpu(),
                            ctc_target_lengths.long().cpu(),
                            blank=0,
                            reduction="mean",
                            zero_infinity=True,
                        ).to(mu.dtype)
                        if torch.isfinite(l_ctc):
                            terms.append((0.3, l_ctc))
                if terms:
                    w_sum = sum(w for w, _ in terms)
                    l_content_reg = sum(w * t for w, t in terms) / max(w_sum, 1e-6)

            if need_style and writer_target_emb is not None:
                tgt_f = writer_target_emb.float()
                tgt_norm_val = tgt_f.norm(dim=-1)
                valid_w = tgt_norm_val > 1e-4
                if valid_w.any():
                    s_emb = aux["style_emb"][valid_w]  # [Bv, d_style], unit norm
                    t_emb = F.normalize(tgt_f[valid_w], dim=-1, eps=1e-6)
                    l_cos = (1.0 - (s_emb * t_emb).sum(dim=-1)).mean()

                    # Contrastive InfoNCE against FIFO writer queue (works even at B=1)
                    l_contrast = l_cos * 0.0
                    has_contrast = False
                    q_ids = self._style_queue_ids
                    q_valid = q_ids >= 0
                    if q_valid.any():
                        q_embs = F.normalize(
                            self._style_queue[q_valid].to(device=s_emb.device),
                            dim=-1,
                            eps=1e-6,
                        )
                        q_wids = q_ids[q_valid].to(device=s_emb.device)
                        tau = max(self.config.style_temperature, 1e-3)
                        pos_sim = (s_emb * t_emb).sum(dim=-1, keepdim=True) / tau
                        neg_sims_all = (s_emb @ q_embs.T) / tau  # [Bv, Qv]
                        if writer_ids is not None:
                            cur_wids = writer_ids[valid_w].to(device=s_emb.device)
                            same_mask = (cur_wids.unsqueeze(1) >= 0) & (
                                cur_wids.unsqueeze(1) == q_wids.unsqueeze(0)
                            )
                            neg_sims_all = neg_sims_all.masked_fill(same_mask, -1e4)
                            has_neg = (~same_mask).any(dim=-1)
                        else:
                            has_neg = torch.ones(
                                (s_emb.shape[0],), dtype=torch.bool, device=s_emb.device
                            )
                        if has_neg.any():
                            logits = torch.cat(
                                [pos_sim[has_neg], neg_sims_all[has_neg]], dim=-1
                            )
                            labels = torch.zeros(
                                (logits.shape[0],), dtype=torch.long, device=s_emb.device
                            )
                            l_contrast = F.cross_entropy(logits, labels)
                            has_contrast = True

                    if has_contrast:
                        l_style_reg = (0.6 * l_cos + 0.4 * l_contrast).to(mu.dtype)
                    else:
                        l_style_reg = l_cos.to(mu.dtype)

                    if self.training and update_style_queue:
                        if writer_ids is not None:
                            enq_ids = writer_ids[valid_w]
                        else:
                            # Derive stable pseudo-id from quantized target embedding
                            enq_ids = (
                                (t_emb[:, :4].sum(dim=-1) * 1e5).abs().long() % 1_000_000
                            )
                        self._enqueue_style(s_emb, enq_ids)

        l_dyn = l_dur + l_warp + l_press + 0.5 * (l_tiltx + l_tilty) + 0.5 * l_nib
        total = (
            l_geom
            + 0.5 * l_dyn
            + 0.1 * l_op
            + self.config.kl_weight * l_kl
            + self.config.content_reg_weight * l_content_reg
            + self.config.style_reg_weight * l_style_reg
        )

        return {
            "loss": total,
            "loss_geom": l_geom,
            "loss_dyn": l_dyn,
            "loss_dur": l_dur,
            "loss_warp": l_warp,
            "loss_pressure": l_press,
            "loss_tilt": 0.5 * (l_tiltx + l_tilty),
            "loss_nib": l_nib,
            "loss_op": l_op,
            "loss_kl": l_kl,
            "loss_content_reg": l_content_reg,
            "loss_style_reg": l_style_reg,
            "z": out["z"],
            "mu": mu,
            "block_mask": out["block_mask"],
        }
