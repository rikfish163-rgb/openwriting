"""Contextual Personal Structural Variant Selector: p(k | c, z_w, h, G).

Selects among K structural stroke variants V_c = {G_{c,1}, ..., G_{c,K}} for
each glyph node conditioned on writer posterior (global + 96-family gesture
dictionary), multi-timescale writing state h_j, and document graph context G_j.

Supports `force_canonical=True` for the E04 ablation comparing contextual
personal variant selection against a single canonical skeleton (k=0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.models.shared.stroke_bank import NUM_GESTURE_FAMILIES, StrokePrototype
from openwriting.models.shared.writer_conditioning import WriterCondition

VARIANT_GEOM_FEAT_DIM = NUM_GESTURE_FAMILIES + 32  # 128


@dataclass
class VariantSelectorConfig:
    """Configuration for contextual VariantSelector."""

    d_graph: int = 384
    d_cond: int = 512
    d_state: int = 384
    d_model: int = 512
    n_heads: int = 8
    d_hidden: int = 1024
    num_variants: int = 4
    dropout: float = 0.05

    @classmethod
    def from_preset(cls, preset: str = "full") -> "VariantSelectorConfig":
        if preset == "tiny":
            return cls(
                d_graph=128,
                d_cond=128,
                d_state=128,
                d_model=128,
                n_heads=4,
                d_hidden=256,
                dropout=0.0,
            )
        if preset == "medium":
            return cls(
                d_graph=256,
                d_cond=256,
                d_state=256,
                d_model=256,
                n_heads=4,
                d_hidden=512,
                dropout=0.05,
            )
        if preset == "full":
            return cls(
                d_graph=384,
                d_cond=512,
                d_state=384,
                d_model=512,
                n_heads=8,
                d_hidden=768,
                dropout=0.05,
            )
        raise ValueError(f"Unknown VariantSelectorConfig preset: {preset!r}")


def extract_variant_geometry_features(proto: StrokePrototype) -> np.ndarray:
    """Summarize a StrokePrototype into a fixed 128-dim descriptor vector."""
    feat = np.zeros((VARIANT_GEOM_FEAT_DIM,), dtype=np.float32)
    bez = proto.bezier  # [S, 4, 2]
    n_seg = max(len(bez), 1)

    # First 96 dims: normalized gesture family histogram
    for gf in proto.gesture_family:
        feat[int(gf) % NUM_GESTURE_FAMILIES] += 1.0 / float(n_seg)

    # Next 32 dims: geometric topology statistics
    pts = bez.reshape(-1, 2)
    p0 = bez[:, 0, :]
    p3 = bez[:, 3, :]
    chords = p3 - p0
    lengths = np.linalg.norm(chords, axis=-1)
    ctrl_mid = 0.5 * (bez[:, 1, :] + bez[:, 2, :])
    chord_mid = 0.5 * (p0 + p3)
    bend = np.linalg.norm(ctrl_mid - chord_mid, axis=-1)

    min_xy = pts.min(axis=0)
    max_xy = pts.max(axis=0)
    span = np.maximum(max_xy - min_xy, 1e-4)
    mean_xy = pts.mean(axis=0)
    std_xy = pts.std(axis=0)
    mean_chord = chords.mean(axis=0)
    std_chord = chords.std(axis=0)

    # Slant proxy: covariance between x and y
    dx = pts[:, 0] - mean_xy[0]
    dy = pts[:, 1] - mean_xy[1]
    slant_cov = float(np.mean(dx * dy))

    n_strokes = int(proto.stroke_id.max()) + 1 if len(proto.stroke_id) > 0 else 1
    n_comps = int(proto.component_id.max()) + 1 if len(proto.component_id) > 0 else 1

    stats = np.array(
        [
            math.log1p(n_seg) / 4.0,
            math.log1p(n_strokes) / 3.0,
            math.log1p(n_comps) / 2.5,
            float(proto.variant_id) / 4.0,
            float(min_xy[0]),
            float(min_xy[1]),
            float(max_xy[0]),
            float(max_xy[1]),
            float(span[0]),
            float(span[1]),
            float(np.clip(span[0] / span[1], 0.1, 10.0)) / 5.0,
            float(mean_xy[0]),
            float(mean_xy[1]),
            float(std_xy[0]),
            float(std_xy[1]),
            float(lengths.mean()),
            float(lengths.std()),
            float(lengths.max()),
            float(lengths.sum()) / 10.0,
            float(bend.mean()),
            float(bend.max()),
            float(mean_chord[0]),
            float(mean_chord[1]),
            float(std_chord[0]),
            float(std_chord[1]),
            slant_cov,
            float(p0[0, 0]),
            float(p0[0, 1]),
            float(p3[-1, 0]),
            float(p3[-1, 1]),
            float((proto.operation == 4).mean()),  # dot fraction
            1.0 if proto.is_mm_space else 0.0,
        ],
        dtype=np.float32,
    )
    feat[NUM_GESTURE_FAMILIES : NUM_GESTURE_FAMILIES + 32] = np.nan_to_num(stats, 0.0)
    return feat


class VariantSelector(nn.Module):
    """Contextual structural variant selector p(k | c, z_w, h, G)."""

    def __init__(self, config: Optional[VariantSelectorConfig] = None) -> None:
        super().__init__()
        self.config = config or VariantSelectorConfig.from_preset("full")
        d = self.config.d_model

        self.variant_geom_enc = nn.Sequential(
            nn.Linear(VARIANT_GEOM_FEAT_DIM, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        ctx_in = self.config.d_graph + self.config.d_cond + self.config.d_state
        self.context_proj = nn.Sequential(
            nn.Linear(ctx_in, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.gesture_proj = nn.Linear(self.config.d_cond, d)
        self.gesture_cross_attn = nn.MultiheadAttention(
            embed_dim=d,
            num_heads=self.config.n_heads,
            dropout=self.config.dropout,
            batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(d)

        self.scorer = nn.Sequential(
            nn.Linear(d * 2, self.config.d_hidden),
            nn.LayerNorm(self.config.d_hidden),
            nn.GELU(),
            nn.Dropout(self.config.dropout),
            nn.Linear(self.config.d_hidden, self.config.d_hidden),
            nn.LayerNorm(self.config.d_hidden),
            nn.GELU(),
            nn.Linear(self.config.d_hidden, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )
        # Small prior bias slightly favoring canonical variant 0 at initialization
        self.variant_prior = nn.Parameter(torch.tensor([0.15, 0.0, 0.0, 0.0]))

    def score_variants(
        self,
        node_emb: torch.Tensor,
        state_emb: torch.Tensor,
        writer_cond: WriterCondition,
        variant_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unnormalized variant logits `[B, N, K]`.

        Args:
            node_emb: `[B, N, d_graph]`
            state_emb: `[B, N, d_state]`
            writer_cond: WriterCondition with `global_cond [B, d_cond]` & `gesture_tokens [B, 96, d_cond]`
            variant_feats: `[B, N, K, 128]` candidate variant geometry descriptors
        """
        bsz, n_nodes, k_var, _ = variant_feats.shape
        g_exp = writer_cond.global_cond.unsqueeze(1).expand(bsz, n_nodes, -1)
        ctx = self.context_proj(torch.cat([node_emb, g_exp, state_emb], dim=-1))  # [B, N, d]

        # Query writer's 96-family gesture dictionary using node context
        gest_kv = self.gesture_proj(writer_cond.gesture_tokens)  # [B, 96, d]
        gest_ctx, _ = self.gesture_cross_attn(ctx, gest_kv, gest_kv, need_weights=False)
        ctx = self.cross_norm(ctx + gest_ctx)  # [B, N, d]

        v_enc = self.variant_geom_enc(variant_feats)  # [B, N, K, d]
        ctx_exp = ctx.unsqueeze(2).expand(bsz, n_nodes, k_var, -1)
        logits = self.scorer(torch.cat([v_enc, ctx_exp], dim=-1)).squeeze(-1)  # [B, N, K]

        if k_var <= self.variant_prior.numel():
            logits = logits + self.variant_prior[:k_var].view(1, 1, k_var)
        return logits

    def select(
        self,
        node_emb: torch.Tensor,
        state_emb: torch.Tensor,
        writer_cond: WriterCondition,
        candidate_variants: Sequence[Sequence[StrokePrototype]],
        *,
        generator: Optional[torch.Generator] = None,
        temperature: float = 0.85,
        force_canonical: bool = False,
        neatness: Optional[float] = None,
        cursiveness_scores: Optional[Sequence[Sequence[float]]] = None,
        aesthetic_scores: Optional[Sequence[Sequence[float]]] = None,
    ) -> Tuple[List[int], torch.Tensor]:
        """Select one variant index per node for a single document (B=1).

        Args:
            node_emb: `[1, M, d_graph]` embeddings of the M realized nodes
            state_emb: `[1, M, d_state]` writing states of the M realized nodes
            writer_cond: WriterCondition (`B=1`)
            candidate_variants: list of length M, each a list of K StrokePrototypes
            generator: optional seeded torch.Generator for reproducible sampling
            temperature: sampling temperature (> 0); <= 0 uses argmax
            force_canonical: if True (E04 ablation), forces k=0 for all nodes
            neatness: optional writer regularity index in [0, 1] matching variant cursiveness
            cursiveness_scores: optional per-node per-variant geometric cursiveness in [0, 1]
            aesthetic_scores: optional per-node per-variant aesthetic quality in [0, 1]

        Returns:
            (selected_indices: list[int], logits: Tensor[1, M, K])
        """
        m_nodes = len(candidate_variants)
        if m_nodes == 0:
            return [], node_emb.new_zeros((1, 0, self.config.num_variants))

        k_max = max(len(v) for v in candidate_variants)
        feats_np = np.zeros((1, m_nodes, k_max, VARIANT_GEOM_FEAT_DIM), dtype=np.float32)
        curs_np = np.zeros((m_nodes, k_max), dtype=np.float32)
        aes_np = np.ones((m_nodes, k_max), dtype=np.float32)
        valid_mask = torch.zeros((1, m_nodes, k_max), dtype=torch.bool, device=node_emb.device)
        for i, v_list in enumerate(candidate_variants):
            c_row = cursiveness_scores[i] if (cursiveness_scores is not None and i < len(cursiveness_scores)) else None
            a_row = aesthetic_scores[i] if (aesthetic_scores is not None and i < len(aesthetic_scores)) else None
            for k, proto in enumerate(v_list):
                feats_np[0, i, k] = extract_variant_geometry_features(proto)
                valid_mask[0, i, k] = True
                if c_row is not None and k < len(c_row):
                    curs_np[i, k] = float(c_row[k])
                else:
                    curs_np[i, k] = float(getattr(proto, "cursiveness_score", 0.0))
                if a_row is not None and k < len(a_row):
                    aes_np[i, k] = float(a_row[k])
                else:
                    aes_np[i, k] = float(getattr(proto, "aesthetic_quality", 1.0))

        variant_feats = torch.from_numpy(feats_np).to(device=node_emb.device, dtype=node_emb.dtype)
        logits = self.score_variants(node_emb, state_emb, writer_cond, variant_feats)
        logits = logits.masked_fill(~valid_mask, -1e4)

        if force_canonical:
            return [0] * m_nodes, logits

        eff_temp = float(temperature)
        sample_logits = logits[0]

        # Phase 4: Explicit aesthetic quality bonus + low-quality suppression (suppresses broken/jagged
        # CASIA/MathWriting clusters while preserving writer-matched fluent human variants!)
        if k_max > 1:
            aes_t = torch.from_numpy(aes_np).to(device=sample_logits.device, dtype=sample_logits.dtype)
            aes_bonus = 3.2 * (aes_t - 0.5) - 3.5 * (0.45 - aes_t).clamp_min(0.0)
            sample_logits = sample_logits + torch.where(valid_mask[0], aes_bonus, torch.zeros_like(aes_bonus))

        if neatness is not None:
            n_val = max(0.0, min(1.0, float(neatness)))
            if k_max > 1:
                curs_t = torch.from_numpy(curs_np).to(device=sample_logits.device, dtype=sample_logits.dtype)
                target_curs = max(0.0, min(0.85, ((1.0 - n_val) ** 2) * 0.85))
                beta = 4.5
                sample_logits = sample_logits - beta * (curs_t - target_curs).abs()

                # Hard-mask ultra-cursive clusters when neatness >= 0.35 (always keeping >= 1 valid variant!)
                if n_val >= 0.35:
                    v_m = valid_mask[0]
                    too_cursive = (curs_t > (target_curs + 0.22)) & v_m
                    # Ensure at least one valid variant survives per node
                    survives = (v_m & ~too_cursive).any(dim=-1, keepdim=True)
                    safe_mask = too_cursive & survives
                    sample_logits = sample_logits.masked_fill(safe_mask, -1e4)

                    # On nodes where ALL variants exceeded the threshold, keep only the least-cursive one
                    if not bool(survives.all().item()):
                        curs_valid = curs_t.masked_fill(~v_m, 1e4)
                        min_idx = curs_valid.argmin(dim=-1, keepdim=True)
                        is_min = torch.zeros_like(v_m).scatter_(1, min_idx, True)
                        fallback_mask = (~survives) & (~is_min) & v_m
                        sample_logits = sample_logits.masked_fill(fallback_mask, -1e4)

            eff_temp = eff_temp * (1.25 - 0.55 * n_val)

        if eff_temp <= 1e-4:
            chosen = torch.argmax(sample_logits, dim=-1).tolist()
            return [int(idx) for idx in chosen], logits

        probs = F.softmax(sample_logits / eff_temp, dim=-1)
        sampled = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
        return [int(idx) for idx in sampled.tolist()], logits
