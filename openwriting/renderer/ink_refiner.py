"""Optional lightweight residual ConvNeXt/U-Net ink refiner (`ink_refiner.py`).

Refines Tier R1 physical ink absorption maps using local physical context:
    input:  (B, 4, H, W) = [r1_ink_absorption, pressure_map, speed_map, paper_grain]
    output: (B, 1, H, W) = refined ink absorption in [0, 1]

Key guarantees:
  1. Compact ~4-6M parameter budget in `preset="full"` (~4.7M params) and fast
     `preset="smoke"` (~0.13M params) for local CI / smoke tests.
  2. Exact zero-initialized final residual 1x1 conv so before training the model
     acts as an exact bit-for-bit identity `y == x[:, 0:1]` (never degrading
     crisp physical R1 stroke geometry or contrast!).
  3. Arbitrary tile spatial size support: dynamically pads non-multiple-of-4
     `(H, W)` tiles and crops cleanly back to exact input `(H, W)`.
  4. Exact identity-preserving differential Beer-Lambert density update via
     `refine_r1_tile(...)` with full PyTorch autograd support.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from openwriting.renderer.r1_deposition import (
    PEN_PENCIL,
    R1TileOutput,
    beer_lambert_composite,
    decode_material,
)


@dataclass(frozen=True)
class InkRefinerConfig:
    """Architecture configuration for `NeuralInkRefiner`."""

    in_channels: int = 4
    dims: tuple[int, int, int] = (96, 192, 384)
    blocks_per_stage: tuple[int, int, int, int, int] = (2, 2, 3, 2, 2)
    mlp_expansion: int = 3
    kernel_size: int = 7
    layer_scale_init: float = 1e-2

    @classmethod
    def from_preset(cls, preset: str = "full") -> "InkRefinerConfig":
        key = str(preset).lower().strip()
        if key == "full":
            return cls(
                in_channels=4,
                dims=(96, 192, 384),
                blocks_per_stage=(2, 2, 3, 2, 2),
                mlp_expansion=3,
                kernel_size=7,
            )
        if key == "smoke":
            return cls(
                in_channels=4,
                dims=(24, 48, 96),
                blocks_per_stage=(1, 1, 1, 1, 1),
                mlp_expansion=2,
                kernel_size=5,
            )
        raise ValueError(f"Unknown NeuralInkRefiner preset {preset!r}; expected 'full' or 'smoke'.")


class _ConvNeXtBlock2d(nn.Module):
    """NCHW ConvNeXt block with depthwise 7x7 conv, GroupNorm(1), inverted MLP, and LayerScale."""

    def __init__(
        self,
        dim: int,
        *,
        mlp_expansion: int = 3,
        kernel_size: int = 7,
        layer_scale_init: float = 1e-2,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        hidden = int(dim * mlp_expansion)
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.pwconv1 = nn.Conv2d(dim, hidden, kernel_size=1)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(hidden, dim, kernel_size=1)
        self.gamma = nn.Parameter(torch.full((1, dim, 1, 1), float(layer_scale_init)))

    def forward(self, x: Tensor) -> Tensor:
        residual = x
        h = self.dwconv(x)
        h = self.norm(h)
        h = self.pwconv1(h)
        h = self.act(h)
        h = self.pwconv2(h)
        return residual + self.gamma * h


def _make_stage(
    dim: int,
    num_blocks: int,
    *,
    mlp_expansion: int,
    kernel_size: int,
    layer_scale_init: float,
) -> nn.Sequential:
    return nn.Sequential(
        *[
            _ConvNeXtBlock2d(
                dim,
                mlp_expansion=mlp_expansion,
                kernel_size=kernel_size,
                layer_scale_init=layer_scale_init,
            )
            for _ in range(num_blocks)
        ]
    )


class NeuralInkRefiner(nn.Module):
    """Compact residual ConvNeXt U-Net for refining physical R1 ink absorption maps.

    Input:
        x: Tensor of shape `(B, 4, H, W)` packing:
           `[r1_ink_absorption, pressure_map, speed_map, paper_grain]`, each in `[0, 1]`.

    Output:
        refined_absorption: Tensor of shape `(B, 1, H, W)` in `[0, 1]`.

    Initialization invariant:
        The final 1x1 residual projection `out_conv` is strictly zero-initialized
        (`weight == 0`, `bias == 0`), so an untrained instance computes exact
        identity `y = clamp(x[:, 0:1] + 0, 0, 1) == x[:, 0:1]`.
    """

    def __init__(
        self,
        preset: str = "full",
        *,
        config: InkRefinerConfig | None = None,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.preset = str(preset).lower().strip() if config is None else "custom"
        self.config = config if config is not None else InkRefinerConfig.from_preset(preset)
        self.residual_scale = float(residual_scale)

        c1, c2, c3 = self.config.dims
        b_e1, b_e2, b_mid, b_d2, b_d1 = self.config.blocks_per_stage
        kw = dict(
            mlp_expansion=self.config.mlp_expansion,
            kernel_size=self.config.kernel_size,
            layer_scale_init=self.config.layer_scale_init,
        )

        self.stem = nn.Conv2d(self.config.in_channels, c1, kernel_size=3, padding=1)
        self.enc1 = _make_stage(c1, b_e1, **kw)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=2, stride=2)
        self.enc2 = _make_stage(c2, b_e2, **kw)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=2, stride=2)

        self.bottleneck = _make_stage(c3, b_mid, **kw)

        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.fuse2 = nn.Conv2d(c2 * 2, c2, kernel_size=1)
        self.dec2 = _make_stage(c2, b_d2, **kw)

        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.fuse1 = nn.Conv2d(c1 * 2, c1, kernel_size=1)
        self.dec1 = _make_stage(c1, b_d1, **kw)

        self.out_norm = nn.GroupNorm(1, c1)
        self.out_conv = nn.Conv2d(c1, 1, kernel_size=1)

        # Strictly zero-initialize final residual conv -> exact identity y = x[:, 0:1] at init!
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    def num_parameters(self, trainable_only: bool = False) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"NeuralInkRefiner expects (B, {self.config.in_channels}, H, W), got {tuple(x.shape)}"
            )
        base_abs = x[:, 0:1]
        _, _, H, W = x.shape

        # Pad dynamically to multiple of 4 so arbitrary tile/edge sizes never fail
        pad_h = (4 - (H % 4)) % 4
        pad_w = (4 - (W % 4)) % 4
        if pad_h > 0 or pad_w > 0:
            mode = "reflect" if (H > pad_h and W > pad_w) else "replicate"
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
        else:
            x_in = x

        s1 = self.enc1(self.stem(x_in))
        s2 = self.enc2(self.down1(s1))
        mid = self.bottleneck(self.down2(s2))

        d2 = self.dec2(self.fuse2(torch.cat((self.up2(mid), s2), dim=1)))
        d1 = self.dec1(self.fuse1(torch.cat((self.up1(d2), s1), dim=1)))

        delta = self.out_conv(self.out_norm(d1))
        if pad_h > 0 or pad_w > 0:
            delta = delta[:, :, :H, :W]

        if self.residual_scale != 1.0:
            delta = delta * self.residual_scale

        return torch.clamp(base_abs + delta, 0.0, 1.0)


def build_refiner_input(r1_tile: R1TileOutput) -> Tensor:
    """Assemble the `(1, 4, H, W)` refiner feature tensor from an `R1TileOutput`.

    Channels: `[r1_ink_absorption, pressure_map, speed_map, paper_grain]`.
    """
    H, W = r1_tile.alpha.shape
    dtype = r1_tile.alpha.dtype
    device = r1_tile.alpha.device

    abs_map = torch.clamp(r1_tile.alpha, 0.0, 1.0)
    press_map = (
        torch.clamp(r1_tile.pressure_map.to(dtype=dtype, device=device), 0.0, 1.0)
        if r1_tile.pressure_map is not None
        else torch.zeros((H, W), dtype=dtype, device=device)
    )
    speed_map = (
        torch.clamp(r1_tile.speed_map.to(dtype=dtype, device=device), 0.0, 1.0)
        if r1_tile.speed_map is not None
        else torch.zeros((H, W), dtype=dtype, device=device)
    )
    paper_grain = torch.clamp(r1_tile.paper_height.to(dtype=dtype, device=device), 0.0, 1.0)
    return torch.stack((abs_map, press_map, speed_map, paper_grain), dim=0).unsqueeze(0)


def refine_r1_tile(
    refiner: nn.Module,
    r1_tile: R1TileOutput,
    material: Any,
    paper_rgb_linear: Tensor,
    *,
    batch_idx: int = 0,
) -> R1TileOutput:
    """Apply `NeuralInkRefiner` (or compatible `(B,4,H,W)->(B,1,H,W)` module) to an `R1TileOutput`.

    Uses a differential inverse Beer-Lambert density update so a zero-initialized refiner
    preserves `density`, `alpha`, and `rgb_linear` to exact bit-for-bit identity even inside
    deep saturated jet-black ink cores, while remaining fully differentiable during training.
    """
    dtype = r1_tile.density.dtype
    device = r1_tile.density.device
    H, W = r1_tile.density.shape

    mat = decode_material(material, batch_idx=batch_idx, dtype=dtype, device=device)
    if paper_rgb_linear.ndim == 1:
        paper_rgb = paper_rgb_linear.to(dtype=dtype, device=device).view(3, 1, 1).expand(3, H, W)
    else:
        paper_rgb = paper_rgb_linear.to(dtype=dtype, device=device)

    ref_in = build_refiner_input(r1_tile)
    ref_param = next(refiner.parameters(), None)
    if ref_param is not None and (ref_param.device != device or ref_param.dtype != dtype):
        ref_out = refiner(ref_in.to(device=ref_param.device, dtype=ref_param.dtype)).to(device=device, dtype=dtype)
    else:
        ref_out = refiner(ref_in)

    alpha_refined = torch.clamp(ref_out.squeeze(0).squeeze(0), 0.0, 1.0)
    alpha_base = torch.clamp(r1_tile.alpha, 0.0, 1.0)

    k_mean = torch.clamp(mat.k_beer_lambert.mean(), min=1e-4)
    # Exact differential inverse Beer-Lambert update:
    # when alpha_refined == alpha_base (zero-init refiner), d_delta == 0.0 identically!
    d_from_refined = -torch.log(torch.clamp(1.0 - alpha_refined, min=1e-4)) / k_mean
    d_from_base = -torch.log(torch.clamp(1.0 - alpha_base, min=1e-4)) / k_mean
    density_refined = torch.clamp(r1_tile.density + (d_from_refined - d_from_base), min=0.0)

    rgb_refined = beer_lambert_composite(
        density_refined,
        paper_rgb,
        mat.k_beer_lambert,
        pencil_weight=mat.pen_weights[PEN_PENCIL],
    )

    return R1TileOutput(
        density=density_refined,
        rgb_linear=rgb_refined,
        alpha=alpha_refined,
        indentation=r1_tile.indentation,
        paper_height=r1_tile.paper_height,
        pen_weights=r1_tile.pen_weights,
        per_pen_density=r1_tile.per_pen_density,
        pressure_map=r1_tile.pressure_map,
        speed_map=r1_tile.speed_map,
    )
