"""Residual Finite Scalar Quantization (R-FSQ) gesture codec for Route B (MotorCode).

Encodes canonical normalized cubic Bezier gestures [..., 4, 2] into compact
multi-stage discrete FSQ codes (NOT raw text-tokenized coordinates), with
straight-through gradients and zero codebook collapse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RFSQConfig:
    """Configuration for Residual Finite Scalar Quantization."""

    levels: Tuple[int, ...] = (4, 4, 4, 4)  # Codebook size = 256 per stage
    num_stages: int = 2  # Effective discrete vocabulary = 256^2 = 65,536
    residual_decay: float = 0.5
    d_hidden: int = 256
    input_dim: int = 8  # 4 cubic Bezier points x 2 coords

    @property
    def latent_dim(self) -> int:
        return len(self.levels)

    @property
    def codebook_size(self) -> int:
        size = 1
        for lv in self.levels:
            size *= lv
        return size

    @classmethod
    def tiny(cls) -> "RFSQConfig":
        return cls(levels=(4, 4, 4, 4), num_stages=2, d_hidden=64)

    @classmethod
    def full(cls) -> "RFSQConfig":
        return cls(levels=(4, 4, 4, 4), num_stages=2, d_hidden=256)


class _SingleStageFSQ(nn.Module):
    """Finite Scalar Quantization (Mentzer et al.) for one residual stage."""

    def __init__(self, levels: Tuple[int, ...]) -> None:
        super().__init__()
        self.levels = tuple(int(v) for v in levels)
        lv_tensor = torch.tensor(self.levels, dtype=torch.float32)
        self.register_buffer("_levels", lv_tensor, persistent=False)

        basis: List[int] = []
        acc = 1
        for lv in self.levels:
            basis.append(acc)
            acc *= lv
        self.register_buffer(
            "_basis", torch.tensor(basis, dtype=torch.long), persistent=False
        )
        self.codebook_size = acc

    def bound(self, z: torch.Tensor) -> torch.Tensor:
        """Bound z smoothly onto the quantization grid support."""
        levels = self._levels.to(device=z.device, dtype=z.dtype)
        eps = 1e-3
        half_l = (levels - 1.0) * (1.0 - eps) / 2.0
        offset = torch.where((levels % 2) == 0, 0.5, 0.0)
        shift = torch.tan(offset / half_l.clamp(min=1e-4))
        return torch.tanh(z + shift) * half_l - offset

    def quantize(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize z [..., D] -> (z_q_normalized [..., D], flat_code [...])."""
        levels = self._levels.to(device=z.device, dtype=z.dtype)
        bounded = self.bound(z)
        # Straight-through rounding
        rounded = bounded + (torch.round(bounded) - bounded).detach()
        half_width = levels // 2
        z_q = rounded / half_width.clamp(min=1.0)

        # Convert rounded values to integer indices in [0, L_i - 1]
        idx_per_dim = torch.round(rounded + torch.floor(levels / 2.0)).long()
        idx_per_dim = torch.clamp(
            idx_per_dim,
            min=torch.zeros_like(idx_per_dim),
            max=(self._levels.long().to(z.device) - 1),
        )
        codes = (idx_per_dim * self._basis.to(z.device)).sum(dim=-1)
        return z_q, codes

    def codes_to_quantized(
        self, codes: torch.Tensor, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """Invert flat integer codes [...] back to normalized quantized vectors [..., D]."""
        codes_l = codes.long().clamp(0, self.codebook_size - 1)
        dims = []
        levels_l = self._levels.long().to(codes.device)
        basis = self._basis.to(codes.device)
        for i in range(len(self.levels)):
            digit = (codes_l // basis[i]) % levels_l[i]
            dims.append(digit)
        idx = torch.stack(dims, dim=-1).to(dtype=dtype)
        levels = self._levels.to(device=codes.device, dtype=dtype)
        rounded = idx - torch.floor(levels / 2.0)
        half_width = levels // 2
        return rounded / half_width.clamp(min=1.0)


class RFSQGestureCodec(nn.Module):
    """Residual-FSQ encoder/decoder mapping canonical Bezier gestures <-> discrete codes."""

    def __init__(self, config: Optional[RFSQConfig] = None) -> None:
        super().__init__()
        self.config = config or RFSQConfig.full()
        c = self.config

        self.encoder = nn.Sequential(
            nn.Linear(c.input_dim, c.d_hidden),
            nn.GELU(),
            nn.LayerNorm(c.d_hidden),
            nn.Linear(c.d_hidden, c.d_hidden),
            nn.GELU(),
            nn.Linear(c.d_hidden, c.latent_dim),
        )
        self.stages = nn.ModuleList(
            [_SingleStageFSQ(c.levels) for _ in range(c.num_stages)]
        )
        scales = [c.residual_decay ** i for i in range(c.num_stages)]
        self.register_buffer(
            "stage_scales", torch.tensor(scales, dtype=torch.float32), persistent=False
        )

        self.decoder = nn.Sequential(
            nn.Linear(c.latent_dim, c.d_hidden),
            nn.GELU(),
            nn.LayerNorm(c.d_hidden),
            nn.Linear(c.d_hidden, c.d_hidden),
            nn.GELU(),
            nn.Linear(c.d_hidden, c.input_dim),
        )

    @property
    def num_stages(self) -> int:
        return self.config.num_stages

    @property
    def codebook_size(self) -> int:
        return self.config.codebook_size

    def quantize_latent(
        self, z: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply multi-stage residual FSQ to continuous latent z [..., D].

        Returns:
            z_q_total: [..., D] summed quantized representation
            codes: LongTensor[..., num_stages]
        """
        residual = z
        z_q_total = torch.zeros_like(z)
        code_list: List[torch.Tensor] = []
        scales = self.stage_scales.to(device=z.device, dtype=z.dtype)

        for idx, stage in enumerate(self.stages):
            scale = scales[idx]
            q_i, code_i = stage.quantize(residual / scale)
            contrib = q_i * scale
            z_q_total = z_q_total + contrib
            residual = residual - contrib
            code_list.append(code_i)

        codes = torch.stack(code_list, dim=-1)
        return z_q_total, codes

    def encode(self, bezier_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode canonical Bezier curves [..., 4, 2] -> (codes [..., R], z_q [..., D])."""
        orig_prefix = bezier_norm.shape[:-2]
        flat = bezier_norm.reshape(*orig_prefix, self.config.input_dim)
        z = self.encoder(flat)
        z_q, codes = self.quantize_latent(z)
        return codes, z_q

    def decode_codes(
        self, codes: torch.Tensor, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        """Decode discrete R-FSQ codes [..., R] -> canonical Bezier [..., 4, 2]."""
        out_dtype = dtype or self.decoder[0].weight.dtype
        scales = self.stage_scales.to(device=codes.device, dtype=out_dtype)
        z_q_total = torch.zeros(
            (*codes.shape[:-1], self.config.latent_dim),
            device=codes.device,
            dtype=out_dtype,
        )
        for idx, stage in enumerate(self.stages):
            q_i = stage.codes_to_quantized(codes[..., idx], dtype=out_dtype)
            z_q_total = z_q_total + q_i * scales[idx]
        bez = self.decoder(z_q_total)
        # Bound canonical local Bezier coordinates within reasonable unit range [-1.2, 1.2]
        bez = torch.tanh(bez) * 1.2
        return bez.reshape(*codes.shape[:-1], 4, 2)

    def forward(self, bezier_norm: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Full encode -> quantize -> decode pass with reconstruction loss."""
        codes, z_q = self.encode(bezier_norm)
        bez_recon = torch.tanh(self.decoder(z_q)) * 1.2
        bez_recon = bez_recon.reshape_as(bezier_norm)
        recon_loss = F.mse_loss(bez_recon, bezier_norm)
        return {
            "bezier_recon": bez_recon,
            "codes": codes,
            "z_q": z_q,
            "loss": recon_loss,
        }
