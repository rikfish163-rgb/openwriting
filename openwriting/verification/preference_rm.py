"""Dual-Axis Preference Reward Model (`DualAxisPreferenceRM`) for Phase 4 RLHF / Flow-GRPO.

Predicts two orthogonal scalar preference rewards from a ``(B, 1, 96, 512)`` ink-absorption
line strip and an optional reference writer embedding ``ref_writer_emb (B, D)``:

  1. ``r_human_aesthetic`` ``(B,)`` — Primary Axis (locked weight ``w_human = 0.65``):
     Double-sided preference score rewarding graceful, smooth, authentically casual
     human penmanship (``Tier-S > Tier-A > Tier-B``) while penalizing BOTH ugly messy
     scrawl AND uncanny/hard-prompted AI generations!
  2. ``r_writer_style`` ``(B,)`` — Secondary Axis (locked weight ``w_style = 0.35``):
     Writer-conditioned personal style alignment between the generated line strip and the
     user's reference writer embedding ``ref_writer_emb``.
  3. ``r_total = w_human * r_human_aesthetic + w_style * r_writer_style``

Architectural independence:
  - Uses GroupNorm + LayerNorm exclusively (zero BatchNorm drift, 100% differentiable).
  - Does NOT import ``openwriting.models`` or ``openwriting.enrollment``.
  - ``full`` preset targets ``~13.5M`` parameters (strictly in ``12M–15M``); ``smoke`` preset
    targets ``~0.8M`` parameters for fast RTX 3070 / CPU tests.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.verification.human_critic import (
    FORENSIC_FEATURE_NAMES,
    LINE_STRIP_H,
    LINE_STRIP_W,
    _ConvNeXtBlock2d,
    _gn_groups,
    _sinusoidal_1d_pe,
    _standardize_strip_tensor,
    extract_human_forensics,
)

DEFAULT_W_HUMAN: float = 0.65
DEFAULT_W_STYLE: float = 0.35

AESTHETIC_CUE_NAMES: tuple[str, ...] = (
    "ink_density_health",
    "laplacian_smoothness",
    "vertical_centering",
    "horizontal_fill_ratio",
)


def extract_aesthetic_ink_cues(strip: torch.Tensor) -> torch.Tensor:
    """Differentiable ``(B, 4)`` penmanship smoothness & layout-health cues on ``[B, 1, 96, 512]``."""
    x = _standardize_strip_tensor(strip)
    if x.shape[-2:] != (LINE_STRIP_H, LINE_STRIP_W):
        x = F.interpolate(x, size=(LINE_STRIP_H, LINE_STRIP_W), mode="bilinear", align_corners=False)

    dev = x.device
    # 1. Ink density health (penalizes both near-empty washed-out strips and blotted black blobs)
    ink_mean = x.mean(dim=(-2, -1)).squeeze(1)  # [B]
    ink_density_health = torch.exp(-((ink_mean - 0.085) / 0.065).pow(2)).clamp(0.0, 1.0)

    # 2. Laplacian smoothness relative to gradient magnitude (penalizes jagged tremor & speckles)
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=dev).view(1, 1, 3, 3) / 4.0
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=dev).view(1, 1, 3, 3) / 4.0
    klap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=dev).view(1, 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1)
    gy = F.conv2d(x, ky, padding=1)
    gmag = torch.sqrt((gx * gx + gy * gy).clamp(min=1e-5))
    lap_abs = F.conv2d(x, klap, padding=1).abs()
    active = torch.sigmoid((x - 0.14) * 18.0)
    act_sum = active.sum(dim=(-2, -1)).squeeze(1).clamp(min=4.0)
    mean_g = (gmag * active).sum(dim=(-2, -1)).squeeze(1) / act_sum
    mean_lap = (lap_abs * active).sum(dim=(-2, -1)).squeeze(1) / act_sum
    rough = mean_lap / (mean_g + 0.05)
    laplacian_smoothness = torch.exp(-F.relu(rough - 0.70) * 1.2).clamp(0.0, 1.0)

    # 3. Vertical centering health (characters cleanly centered rather than clipped at top/bottom)
    y_grid = torch.linspace(0.0, 1.0, LINE_STRIP_H, device=dev).view(1, 1, LINE_STRIP_H, 1)
    y_mass = x.sum(dim=(-2, -1)).squeeze(1).clamp(min=1e-3)
    y_com = (x * y_grid).sum(dim=(-2, -1)).squeeze(1) / y_mass
    vertical_centering = torch.exp(-((y_com - 0.50) / 0.22).pow(2)).clamp(0.0, 1.0)

    # 4. Horizontal active-column coverage ratio
    col_e = x.squeeze(1).mean(dim=1)  # [B, W]
    col_act = torch.sigmoid((col_e - 0.015) * 40.0).mean(dim=-1)
    horizontal_fill_ratio = col_act.clamp(0.0, 1.0)

    return torch.stack(
        [
            ink_density_health,
            laplacian_smoothness,
            vertical_centering,
            horizontal_fill_ratio,
        ],
        dim=-1,
    )


def _match_embedding_dim(emb: torch.Tensor, target_dim: int) -> torch.Tensor:
    """Adapt ``[B, D]`` embedding cleanly to ``[B, target_dim]`` (exact pass-through if equal)."""
    x = emb.float()
    if x.ndim == 1:
        x = x.unsqueeze(0)
    d = x.shape[-1]
    if d == target_dim:
        return x
    if d > target_dim:
        return F.adaptive_avg_pool1d(x.unsqueeze(1), target_dim).squeeze(1)
    return F.pad(x, (0, target_dim - d))


@dataclass(frozen=True)
class PreferenceRMConfig:
    """Configuration for ``DualAxisPreferenceRM`` (``full`` ~13.6M params, ``smoke`` ~0.8M)."""

    preset: Literal["smoke", "full"] = "full"
    dims: tuple[int, int, int, int] = (64, 144, 288, 416)
    blocks: tuple[int, int, int, int] = (2, 3, 4, 2)
    rhythm_dim: int = 416
    rhythm_heads: int = 8
    rhythm_layers: int = 4
    rhythm_ffn: int = 1280
    fft_hidden: int = 128
    forensic_dim: int = 128
    ref_embed_dim: int = 256
    style_dim: int = 256
    w_human: float = DEFAULT_W_HUMAN
    w_style: float = DEFAULT_W_STYLE
    reward_bound: float = 6.0
    dropout: float = 0.1

    @classmethod
    def from_preset(
        cls,
        preset: Literal["smoke", "full"] = "full",
        *,
        ref_embed_dim: int = 256,
        w_human: float = DEFAULT_W_HUMAN,
        w_style: float = DEFAULT_W_STYLE,
    ) -> PreferenceRMConfig:
        if preset == "full":
            return cls(
                preset="full",
                ref_embed_dim=int(ref_embed_dim),
                w_human=float(w_human),
                w_style=float(w_style),
            )
        if preset == "smoke":
            return cls(
                preset="smoke",
                dims=(24, 48, 80, 128),
                blocks=(1, 1, 1, 1),
                rhythm_dim=128,
                rhythm_heads=4,
                rhythm_layers=2,
                rhythm_ffn=256,
                fft_hidden=64,
                forensic_dim=64,
                ref_embed_dim=int(ref_embed_dim),
                style_dim=128,
                w_human=float(w_human),
                w_style=float(w_style),
                dropout=0.0,
            )
        raise ValueError(f"Unknown PreferenceRMConfig preset: {preset!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DualAxisPreferenceRM(nn.Module):
    """Dual-Axis Preference Reward Model (`0.65` Human+Aesthetic : `0.35` Writer-Style).

    Inputs:
      - ``line_strip``: ``(B, 1, 96, 512)`` (or ``(B, 96, 512)``) float ink absorption in ``[0, 1]``
      - ``ref_writer_emb``: optional ``(B, D)`` reference writer embedding (e.g. frozen
        ``EnrollmentPipeline`` 256-d or ``WriterVerifier`` 512-d embedding)

    Outputs dict:
      - ``r_human_aesthetic``: ``(B,)`` double-sided quality + human authenticity reward
      - ``r_writer_style``: ``(B,)`` reference-conditioned writer style similarity reward
      - ``r_total``: ``(B,)`` weighted total reward ``w_human * r_human_aesthetic + w_style * r_writer_style``
      - ``line_style_emb``: ``(B, style_dim)`` L2-normalized line style embedding
      - ``style_cosine``: ``(B,)`` cosine similarity between ``line_style_emb`` and projected reference
      - ``forensics``: ``(B, 7)`` differentiable physical forensics
      - ``aesthetic_cues``: ``(B, 4)`` differentiable smoothness & layout cues
    """

    def __init__(
        self,
        preset: Literal["smoke", "full"] = "full",
        *,
        config: PreferenceRMConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or PreferenceRMConfig.from_preset(preset)
        c = self.config
        d0, d1, d2, d3 = c.dims
        b0, b1, b2, b3 = c.blocks

        # Branch A: ConvNeXt-7x7 multi-scale spatial backbone (96x512 -> 6x64)
        self.stem = nn.Sequential(
            nn.Conv2d(1, d0, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(_gn_groups(d0), d0),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(*[_ConvNeXtBlock2d(d0) for _ in range(b0)])
        self.down2 = nn.Sequential(nn.GroupNorm(_gn_groups(d0), d0), nn.Conv2d(d0, d1, kernel_size=2, stride=2))
        self.stage2 = nn.Sequential(*[_ConvNeXtBlock2d(d1) for _ in range(b1)])
        self.down3 = nn.Sequential(nn.GroupNorm(_gn_groups(d1), d1), nn.Conv2d(d1, d2, kernel_size=2, stride=2))
        self.stage3 = nn.Sequential(*[_ConvNeXtBlock2d(d2) for _ in range(b2)])
        self.down4 = nn.Sequential(
            nn.GroupNorm(_gn_groups(d2), d2),
            nn.Conv2d(d2, d3, kernel_size=(2, 1), stride=(2, 1)),
        )
        self.stage4 = nn.Sequential(*[_ConvNeXtBlock2d(d3) for _ in range(b3)])

        # Branch B: Horizontal 1D Transformer rhythm & penmanship flow encoder (64 slots)
        self.rhythm_in = nn.Linear(d3 * 2, c.rhythm_dim)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=c.rhythm_dim,
            nhead=c.rhythm_heads,
            dim_feedforward=c.rhythm_ffn,
            dropout=c.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.rhythm_transformer = nn.TransformerEncoder(
            enc_layer,
            num_layers=c.rhythm_layers,
            enable_nested_tensor=False,
        )
        self.rhythm_attn = nn.Linear(c.rhythm_dim, 1)

        # Branch C: 2D FFT spectral authenticity encoder
        self.fft_encoder = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, c.fft_hidden),
            nn.GELU(),
            nn.Linear(c.fft_hidden, c.fft_hidden),
            nn.GELU(),
        )

        # Branch D: 7 physical forensics + 4 aesthetic smoothness cues = 11 differentiable cues
        cue_in = len(FORENSIC_FEATURE_NAMES) + len(AESTHETIC_CUE_NAMES)
        self.forensic_mlp = nn.Sequential(
            nn.LayerNorm(cue_in),
            nn.Linear(cue_in, c.forensic_dim),
            nn.GELU(),
            nn.Linear(c.forensic_dim, c.forensic_dim),
            nn.GELU(),
        )

        # Shared line representation
        shared_dim = d3 + c.rhythm_dim * 2 + c.fft_hidden + c.forensic_dim

        # Head 1: Primary Human + Aesthetic Preference Head (weight = 0.65)
        self.human_aesthetic_head = nn.Sequential(
            nn.LayerNorm(shared_dim),
            nn.Linear(shared_dim, c.rhythm_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.rhythm_dim, c.rhythm_dim // 2),
            nn.GELU(),
            nn.Linear(c.rhythm_dim // 2, 1),
        )

        # Head 2: Secondary Reference-Conditioned Writer-Style Head (weight = 0.35)
        self.line_style_proj = nn.Sequential(
            nn.LayerNorm(d3 + c.rhythm_dim * 2),
            nn.Linear(d3 + c.rhythm_dim * 2, c.style_dim),
            nn.GELU(),
            nn.Linear(c.style_dim, c.style_dim),
        )
        self.ref_style_proj = nn.Sequential(
            nn.LayerNorm(c.ref_embed_dim),
            nn.Linear(c.ref_embed_dim, c.style_dim),
            nn.GELU(),
            nn.Linear(c.style_dim, c.style_dim),
        )
        self.writer_style_head = nn.Sequential(
            nn.LayerNorm(c.style_dim * 3 + 1),
            nn.Linear(c.style_dim * 3 + 1, c.style_dim),
            nn.GELU(),
            nn.Dropout(c.dropout),
            nn.Linear(c.style_dim, 1),
        )
        self.style_cos_gain = nn.Parameter(torch.tensor(2.0, dtype=torch.float32))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _extract_fft(x: torch.Tensor) -> torch.Tensor:
        xf = x.float().squeeze(1)
        spec = torch.fft.rfft2(xf, norm="ortho")
        log_pow = torch.log1p(spec.real.pow(2) + spec.imag.pow(2)).unsqueeze(1)
        return F.adaptive_avg_pool2d(log_pow, (16, 16)).flatten(1)

    def _bound_reward(self, raw: torch.Tensor) -> torch.Tensor:
        b = float(self.config.reward_bound)
        if b <= 0.0:
            return raw
        return b * torch.tanh(raw / b)

    def forward(
        self,
        line_strip: torch.Tensor,
        ref_writer_emb: torch.Tensor | None = None,
        *,
        w_human: float | None = None,
        w_style: float | None = None,
    ) -> dict[str, torch.Tensor]:
        x = _standardize_strip_tensor(line_strip)
        if x.shape[-2:] != (LINE_STRIP_H, LINE_STRIP_W):
            x = F.interpolate(x, size=(LINE_STRIP_H, LINE_STRIP_W), mode="bilinear", align_corners=False)

        forensics = extract_human_forensics(x)  # [B, 7]
        cues = extract_aesthetic_ink_cues(x)  # [B, 4]
        fft_raw = self._extract_fft(x)  # [B, 256]

        h = self.stage1(self.stem(x))
        h = self.stage2(self.down2(h))
        h = self.stage3(self.down3(h))
        h = self.stage4(self.down4(h))  # [B, d3, 6, 64]

        spatial_vec = h.mean(dim=(-2, -1))  # [B, d3]
        h_mean = h.mean(dim=2)  # [B, d3, 64]
        h_max = h.amax(dim=2)  # [B, d3, 64]
        seq = self.rhythm_in(torch.cat([h_mean, h_max], dim=1).transpose(1, 2))  # [B, 64, rhythm_dim]
        pe = _sinusoidal_1d_pe(seq.shape[1], seq.shape[2], seq.device, seq.dtype)
        seq = self.rhythm_transformer(seq + pe.unsqueeze(0))

        attn_w = F.softmax(self.rhythm_attn(seq).squeeze(-1), dim=-1).unsqueeze(-1)
        r_mean = (seq * attn_w).sum(dim=1)
        r_std = torch.sqrt(((seq - r_mean.unsqueeze(1)).pow(2) * attn_w).sum(dim=1).clamp(min=1e-6))
        r_vec = torch.cat([r_mean, r_std], dim=-1)  # [B, 2*rhythm_dim]

        fft_vec = self.fft_encoder(fft_raw.to(spatial_vec.dtype))
        cue_vec = self.forensic_mlp(torch.cat([forensics, cues], dim=-1).to(spatial_vec.dtype))

        shared = torch.cat([spatial_vec, r_vec, fft_vec, cue_vec], dim=-1)
        raw_human = self.human_aesthetic_head(shared).squeeze(-1).float()
        r_human_aesthetic = self._bound_reward(raw_human)

        # Writer-style axis
        line_style_raw = self.line_style_proj(torch.cat([spatial_vec, r_vec], dim=-1))
        line_style_emb = F.normalize(line_style_raw.float(), p=2, dim=-1, eps=1e-6)

        if ref_writer_emb is None:
            style_cos = torch.zeros_like(r_human_aesthetic)
            r_writer_style = torch.zeros_like(r_human_aesthetic)
        else:
            ref_matched = _match_embedding_dim(ref_writer_emb.to(device=x.device), self.config.ref_embed_dim)
            if ref_matched.shape[0] == 1 and x.shape[0] > 1:
                ref_matched = ref_matched.expand(x.shape[0], -1)
            ref_proj = F.normalize(
                self.ref_style_proj(ref_matched.to(line_style_raw.dtype)).float(),
                p=2,
                dim=-1,
                eps=1e-6,
            )
            style_cos = (line_style_emb * ref_proj).sum(dim=-1)
            pair_feat = torch.cat(
                [
                    line_style_emb,
                    line_style_emb * ref_proj,
                    (line_style_emb - ref_proj).abs(),
                    style_cos.unsqueeze(-1),
                ],
                dim=-1,
            ).to(line_style_raw.dtype)
            raw_style = (
                self.writer_style_head(pair_feat).squeeze(-1).float()
                + self.style_cos_gain.float().clamp(min=0.1, max=6.0) * style_cos
            )
            r_writer_style = self._bound_reward(raw_style)

        wh = float(self.config.w_human if w_human is None else w_human)
        ws = float(self.config.w_style if w_style is None else w_style)
        r_total = wh * r_human_aesthetic + ws * r_writer_style

        return {
            "r_total": r_total,
            "r_human_aesthetic": r_human_aesthetic,
            "r_writer_style": r_writer_style,
            "line_style_emb": line_style_emb,
            "style_cosine": style_cos,
            "forensics": forensics,
            "aesthetic_cues": cues,
            "w_human": r_total.new_tensor(wh),
            "w_style": r_total.new_tensor(ws),
        }

    def save_checkpoint(self, path: str | Path, extra: Mapping[str, Any] | None = None) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "model_type": "DualAxisPreferenceRM",
            "preset": self.config.preset,
            "config": self.config.to_dict(),
            "w_human": float(self.config.w_human),
            "w_style": float(self.config.w_style),
            "model_state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = dict(extra)
        tmp = out_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp)
        tmp.replace(out_path)
        return out_path


def load_preference_rm(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    freeze: bool = True,
) -> DualAxisPreferenceRM:
    """Load a trained ``DualAxisPreferenceRM`` checkpoint onto ``device`` in eval mode."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    preset = str(payload.get("preset", "full"))
    cfg_dict = payload.get("config")
    if isinstance(cfg_dict, Mapping):
        cfg = PreferenceRMConfig(
            preset=preset,  # type: ignore[arg-type]
            dims=tuple(int(v) for v in cfg_dict.get("dims", (64, 144, 288, 416))),  # type: ignore[arg-type]
            blocks=tuple(int(v) for v in cfg_dict.get("blocks", (2, 3, 4, 2))),  # type: ignore[arg-type]
            rhythm_dim=int(cfg_dict.get("rhythm_dim", 416)),
            rhythm_heads=int(cfg_dict.get("rhythm_heads", 8)),
            rhythm_layers=int(cfg_dict.get("rhythm_layers", 4)),
            rhythm_ffn=int(cfg_dict.get("rhythm_ffn", 1280)),
            fft_hidden=int(cfg_dict.get("fft_hidden", 128)),
            forensic_dim=int(cfg_dict.get("forensic_dim", 128)),
            ref_embed_dim=int(cfg_dict.get("ref_embed_dim", 256)),
            style_dim=int(cfg_dict.get("style_dim", 256)),
            w_human=float(cfg_dict.get("w_human", DEFAULT_W_HUMAN)),
            w_style=float(cfg_dict.get("w_style", DEFAULT_W_STYLE)),
            reward_bound=float(cfg_dict.get("reward_bound", 6.0)),
            dropout=float(cfg_dict.get("dropout", 0.1)),
        )
    else:
        cfg = PreferenceRMConfig.from_preset(preset)  # type: ignore[arg-type]
    model = DualAxisPreferenceRM(preset=cfg.preset, config=cfg)
    sd = payload.get("model_state_dict", payload)
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    if freeze:
        for p in model.parameters():
            p.requires_grad_(False)
    return model


# ---------------------------------------------------------------------------
# Bradley-Terry Dual-Axis Pairwise Ranking Loss
# ---------------------------------------------------------------------------


def bradley_terry_dual_axis_loss(
    out_a: Mapping[str, torch.Tensor],
    out_b: Mapping[str, torch.Tensor],
    *,
    human_label: torch.Tensor,
    style_label: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
    w_human: float = DEFAULT_W_HUMAN,
    w_style: float = DEFAULT_W_STYLE,
    both_bad_margin: float = 1.25,
    reg_weight: float = 0.005,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute weighted Bradley-Terry ranking loss across both preference axes.

    Label encoding per pair ``i``:
      - ``human_label[i]``:
          ``+1`` -> Option A preferred on Human+Aesthetic
          ``-1`` -> Option B preferred on Human+Aesthetic
          `` 0`` -> Tie (soft 0.5 target)
          ``-2`` -> ``both_ugly`` (penalize BOTH A & B downward below ``-both_bad_margin``!)
          ``-3`` -> ``both_ai``   (penalize BOTH A & B downward below ``-both_bad_margin``!)
          ``-99`` -> ignore axis for this pair
      - ``style_label[i]``:
          ``+1`` -> Option A preferred on Writer-Style
          ``-1`` -> Option B preferred on Writer-Style
          `` 0`` -> Tie (soft 0.5 target)
          ``-99`` -> ignore axis for this pair
    """
    r_ha = out_a["r_human_aesthetic"].float()
    r_hb = out_b["r_human_aesthetic"].float()
    r_sa = out_a["r_writer_style"].float()
    r_sb = out_b["r_writer_style"].float()

    dev = r_ha.device
    h_lbl = human_label.to(device=dev)
    s_lbl = style_label.to(device=dev)
    weights = (
        torch.ones_like(r_ha)
        if sample_weight is None
        else sample_weight.to(device=dev, dtype=torch.float32).clamp(min=0.05)
    )

    # --- Axis 1: Human + Aesthetic ---
    h_diff = r_ha - r_hb
    h_pair_losses = torch.zeros_like(r_ha)
    h_active = torch.zeros_like(r_ha)

    # Strict winners (+1 -> A>B, -1 -> B>A)
    mask_h_a = h_lbl == 1
    mask_h_b = h_lbl == -1
    mask_h_tie = h_lbl == 0
    mask_h_bad = (h_lbl == -2) | (h_lbl == -3)

    if bool(mask_h_a.any()):
        h_pair_losses = torch.where(mask_h_a, F.softplus(-h_diff), h_pair_losses)
        h_active = torch.where(mask_h_a, torch.ones_like(h_active), h_active)
    if bool(mask_h_b.any()):
        h_pair_losses = torch.where(mask_h_b, F.softplus(h_diff), h_pair_losses)
        h_active = torch.where(mask_h_b, torch.ones_like(h_active), h_active)
    if bool(mask_h_tie.any()):
        tie_loss = 0.5 * (F.softplus(-h_diff) + F.softplus(h_diff))
        h_pair_losses = torch.where(mask_h_tie, tie_loss, h_pair_losses)
        h_active = torch.where(mask_h_tie, torch.ones_like(h_active), h_active)
    if bool(mask_h_bad.any()):
        # Push BOTH A and B strongly negative when human labels pair as both_ugly or both_ai
        bad_loss = 0.5 * (F.softplus(r_ha + both_bad_margin) + F.softplus(r_hb + both_bad_margin))
        h_pair_losses = torch.where(mask_h_bad, bad_loss, h_pair_losses)
        h_active = torch.where(mask_h_bad, torch.ones_like(h_active), h_active)

    h_w = weights * h_active
    l_human = (h_pair_losses * h_w).sum() / h_w.sum().clamp(min=1e-6) if bool(h_active.any()) else r_ha.new_zeros(())

    # --- Axis 2: Writer Style ---
    s_diff = r_sa - r_sb
    s_pair_losses = torch.zeros_like(r_sa)
    s_active = torch.zeros_like(r_sa)

    mask_s_a = s_lbl == 1
    mask_s_b = s_lbl == -1
    mask_s_tie = s_lbl == 0

    if bool(mask_s_a.any()):
        s_pair_losses = torch.where(mask_s_a, F.softplus(-s_diff), s_pair_losses)
        s_active = torch.where(mask_s_a, torch.ones_like(s_active), s_active)
    if bool(mask_s_b.any()):
        s_pair_losses = torch.where(mask_s_b, F.softplus(s_diff), s_pair_losses)
        s_active = torch.where(mask_s_b, torch.ones_like(s_active), s_active)
    if bool(mask_s_tie.any()):
        s_tie = 0.5 * (F.softplus(-s_diff) + F.softplus(s_diff))
        s_pair_losses = torch.where(mask_s_tie, s_tie, s_pair_losses)
        s_active = torch.where(mask_s_tie, torch.ones_like(s_active), s_active)

    s_w = weights * s_active
    l_style = (s_pair_losses * s_w).sum() / s_w.sum().clamp(min=1e-6) if bool(s_active.any()) else r_sa.new_zeros(())

    # Mild zero-mean score centering regularization to prevent drift
    l_reg = reg_weight * (r_ha.pow(2).mean() + r_hb.pow(2).mean() + r_sa.pow(2).mean() + r_sb.pow(2).mean())

    total = float(w_human) * l_human + float(w_style) * l_style + l_reg

    # Compute batch pairwise accuracy on strict winner pairs
    with torch.no_grad():
        h_strict = mask_h_a | mask_h_b
        h_acc = (
            float(((h_diff[h_strict] * h_lbl[h_strict].float()) > 0.0).float().mean().item())
            if bool(h_strict.any())
            else float("nan")
        )
        s_strict = mask_s_a | mask_s_b
        s_acc = (
            float(((s_diff[s_strict] * s_lbl[s_strict].float()) > 0.0).float().mean().item())
            if bool(s_strict.any())
            else float("nan")
        )

    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_human_aesthetic": float(l_human.detach().item()),
        "loss_writer_style": float(l_style.detach().item()),
        "loss_reg": float(l_reg.detach().item()),
        "human_acc": h_acc,
        "style_acc": s_acc,
    }
    return total, metrics


__all__ = [
    "DEFAULT_W_HUMAN",
    "DEFAULT_W_STYLE",
    "AESTHETIC_CUE_NAMES",
    "PreferenceRMConfig",
    "DualAxisPreferenceRM",
    "extract_aesthetic_ink_cues",
    "load_preference_rm",
    "bradley_terry_dual_axis_loss",
]
