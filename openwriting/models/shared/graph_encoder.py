"""Typed 2D Spatial DocumentGraph Encoder (~8M full / configurable small).

Encodes hierarchical DocumentGraph structures (prose, 2D math ASTs, tables,
scientific plots, and corrections) using:
- Node type, hashed Unicode content, 2D mm geometry (box + anchor + affine +
  Fourier positional features), and constraint-bit embeddings.
- Pre-LN Transformer layers with relative 2D mm spatial attention bias and
  directed typed edge attention (NEXT, CONTAINS, ABOVE, BELOW, ALIGNED_WITH,
  NUMERATOR_OF, DENOMINATOR_OF, SCRIPT_OF, CONNECTED_TO, ANCHORED_TO).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_NODE_TYPES = 32
NUM_EDGE_TYPES = 16
MAX_CONTENT_CHARS = 8
CONTENT_HASH_BUCKETS = 4096


@dataclass
class GraphEncoderConfig:
    """Configuration for Typed2DGraphEncoder."""

    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 8
    d_ff: int = 1536
    dropout: float = 0.05
    num_node_types: int = NUM_NODE_TYPES
    num_edge_types: int = NUM_EDGE_TYPES
    content_vocab_size: int = CONTENT_HASH_BUCKETS
    num_fourier_bands: int = 16
    num_constraint_bits: int = 16

    @classmethod
    def from_preset(cls, preset: str = "full") -> "GraphEncoderConfig":
        if preset == "tiny":
            return cls(d_model=128, n_layers=2, n_heads=4, d_ff=256, dropout=0.0)
        if preset == "medium":
            return cls(d_model=256, n_layers=3, n_heads=8, d_ff=1024, dropout=0.05)
        if preset == "full":
            return cls(d_model=384, n_layers=4, n_heads=8, d_ff=1536, dropout=0.05)
        raise ValueError(f"Unknown GraphEncoderConfig preset: {preset!r}")


@dataclass
class GraphEncoding:
    """Output of Typed2DGraphEncoder for a batch of DocumentGraphs."""

    node_embeddings: torch.Tensor  # [B, N, D]
    node_mask: torch.Tensor  # [B, N] bool
    graph_pooled: torch.Tensor  # [B, D]
    node_boxes_mm: torch.Tensor  # [B, N, 4]
    node_anchors_mm: torch.Tensor  # [B, N, 2]
    node_types: torch.Tensor  # [B, N] long
    parent_ids: torch.Tensor  # [B, N] long
    constraints: torch.Tensor  # [B, N] long


def hash_text_to_ids(
    text: str,
    max_chars: int = MAX_CONTENT_CHARS,
    vocab_size: int = CONTENT_HASH_BUCKETS,
) -> Tuple[List[int], float]:
    """Deterministically hash a UTF-8 string into codepoint token IDs in [1, vocab_size-1]."""
    if not text:
        return [0] * max_chars, 0.0
    ids: List[int] = []
    for ch in text[:max_chars]:
        cp = ord(ch)
        # Mix bits with FNV-like constant so CJK/ASCII/Greek spread uniformly
        h = ((cp * 2654435761) ^ (cp >> 7)) & 0xFFFFFFFF
        ids.append(1 + (h % (vocab_size - 1)))
    while len(ids) < max_chars:
        ids.append(0)
    length_feat = min(len(text), 64) / 64.0
    return ids, length_feat


def _as_numpy(arr: Any, dtype: Any) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().numpy().astype(dtype, copy=False)
    return np.asarray(arr, dtype=dtype)


def graph_to_tensors(
    graph: Any,
    device: Optional[torch.device] = None,
    vocab_size: int = CONTENT_HASH_BUCKETS,
) -> Dict[str, torch.Tensor]:
    """Convert a DocumentGraph (Contract v1.0) into batched [1, ...] PyTorch tensors."""
    node_type = _as_numpy(graph.node_type, np.int64)
    n_nodes = int(node_type.shape[0])
    content_id = _as_numpy(graph.content_id, np.int64)
    parent_id = _as_numpy(graph.parent_id, np.int64)
    box_xyxy = _as_numpy(graph.box_xyxy_mm, np.float32)
    anchor_mm = _as_numpy(graph.anchor_mm, np.float32)
    local_transform = _as_numpy(graph.local_transform, np.float32)
    constraints = _as_numpy(graph.constraints, np.int64)

    edge_index = _as_numpy(graph.edge_index, np.int64)
    if edge_index.size == 0:
        edge_index = np.zeros((2, 0), dtype=np.int64)
    else:
        edge_index = edge_index.reshape(2, -1)
    edge_type = _as_numpy(graph.edge_type, np.int64).reshape(-1)

    content_table: Sequence[str] = getattr(graph, "content_table", ()) or ()
    char_ids = np.zeros((n_nodes, MAX_CONTENT_CHARS), dtype=np.int64)
    char_lens = np.zeros((n_nodes, 1), dtype=np.float32)
    for i in range(n_nodes):
        cid = int(content_id[i])
        text = content_table[cid] if 0 <= cid < len(content_table) else ""
        ids, lfeat = hash_text_to_ids(text, MAX_CONTENT_CHARS, vocab_size)
        char_ids[i] = ids
        char_lens[i, 0] = lfeat

    dev = device or torch.device("cpu")
    return {
        "node_type": torch.from_numpy(node_type).unsqueeze(0).to(dev),
        "char_ids": torch.from_numpy(char_ids).unsqueeze(0).to(dev),
        "char_lens": torch.from_numpy(char_lens).unsqueeze(0).to(dev),
        "parent_id": torch.from_numpy(parent_id).unsqueeze(0).to(dev),
        "box_xyxy_mm": torch.from_numpy(box_xyxy).unsqueeze(0).to(dev),
        "anchor_mm": torch.from_numpy(anchor_mm).unsqueeze(0).to(dev),
        "local_transform": torch.from_numpy(local_transform).unsqueeze(0).to(dev),
        "constraints": torch.from_numpy(constraints).unsqueeze(0).to(dev),
        "edge_index": torch.from_numpy(edge_index).unsqueeze(0).to(dev),
        "edge_type": torch.from_numpy(edge_type).unsqueeze(0).to(dev),
        "node_mask": torch.ones((1, n_nodes), dtype=torch.bool, device=dev),
    }


class Fourier2DEncoder(nn.Module):
    """Multi-scale sinusoidal encoding for 2D mm coordinates (A4 scale: ~210x297 mm)."""

    def __init__(self, num_bands: int = 16, scale_mm: float = 300.0) -> None:
        super().__init__()
        freqs = torch.exp(
            torch.linspace(math.log(1.0), math.log(64.0), num_bands)
        ) * (math.pi / scale_mm)
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = num_bands * 4

    def forward(self, xy_mm: torch.Tensor) -> torch.Tensor:
        # xy_mm: [..., 2]
        x = xy_mm[..., 0:1] * self.freqs
        y = xy_mm[..., 1:2] * self.freqs
        return torch.cat([torch.sin(x), torch.cos(x), torch.sin(y), torch.cos(y)], dim=-1)


class Typed2DSpatialAttentionLayer(nn.Module):
    """Pre-LN multi-head attention with 2D mm relative bias and typed edge attention."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        num_edge_types: int,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.num_edge_types = num_edge_types

        self.norm1 = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

        # Pairwise relative 2D mm spatial bias: 8 geometric features -> n_heads
        self.rel_pos_mlp = nn.Sequential(
            nn.Linear(8, n_heads * 2),
            nn.SiLU(),
            nn.Linear(n_heads * 2, n_heads),
        )
        # Directed edge embeddings: forward edges [0..E-1] and reverse edges [E..2E-1]
        self.edge_attn_bias = nn.Embedding(num_edge_types * 2, n_heads)
        self.edge_val_proj = nn.Embedding(num_edge_types * 2, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        rel_geom: torch.Tensor,
        edge_bias_mat: Optional[torch.Tensor],
        edge_val_mat: Optional[torch.Tensor],
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: [B, N, D]
            rel_geom: [B, N, N, 8] pairwise 2D mm features
            edge_bias_mat: Optional [B, N, N, 2] int64 forward/reverse edge type + 1 (0 = no edge)
            edge_val_mat: Optional [B, N, N] bool indicating active typed edges
            node_mask: [B, N] bool
        """
        bsz, n_nodes, d_model = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, n_nodes, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Relative 2D spatial mm bias: [B, N, N, H] -> [B, H, N, N]
        pos_bias = self.rel_pos_mlp(rel_geom).permute(0, 3, 1, 2)
        scores = scores + pos_bias

        edge_v_agg = None
        if edge_bias_mat is not None:
            # edge_bias_mat: [B, N, N, 2] holding (fwd_edge_idx+1, rev_edge_idx+1)
            fwd_idx = edge_bias_mat[..., 0]
            rev_idx = edge_bias_mat[..., 1]
            fwd_mask = fwd_idx > 0
            rev_mask = rev_idx > 0
            if fwd_mask.any():
                fwd_b = self.edge_attn_bias((fwd_idx - 1).clamp_min(0)) * fwd_mask.unsqueeze(-1)
                scores = scores + fwd_b.permute(0, 3, 1, 2)
            if rev_mask.any():
                rev_e = (rev_idx - 1).clamp_min(0) + self.num_edge_types
                rev_b = self.edge_attn_bias(rev_e) * rev_mask.unsqueeze(-1)
                scores = scores + rev_b.permute(0, 3, 1, 2)

        # Mask padded keys
        key_mask = node_mask[:, None, None, :]  # [B, 1, 1, N]
        scores = scores.masked_fill(~key_mask, -1e4)
        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)  # [B, H, N, Dh]
        out = out.transpose(1, 2).contiguous().view(bsz, n_nodes, d_model)

        # Add typed edge value message passing along graph edges
        if edge_bias_mat is not None and edge_val_mat is not None and edge_val_mat.any():
            # Aggregate neighbor edge value embeddings weighted by mean attention across heads
            attn_mean = attn.mean(dim=1)  # [B, N, N]
            fwd_idx = edge_bias_mat[..., 0]
            rev_idx = edge_bias_mat[..., 1]
            fwd_mask = (fwd_idx > 0).to(x.dtype)
            rev_mask = (rev_idx > 0).to(x.dtype)
            edge_v = torch.zeros_like(out)
            if fwd_mask.sum() > 0:
                fv = self.edge_val_proj((fwd_idx - 1).clamp_min(0))  # [B, N, N, D]
                w = (attn_mean * fwd_mask).unsqueeze(-1)
                edge_v = edge_v + (w * fv).sum(dim=2)
            if rev_mask.sum() > 0:
                rv = self.edge_val_proj((rev_idx - 1).clamp_min(0) + self.num_edge_types)
                w = (attn_mean * rev_mask).unsqueeze(-1)
                edge_v = edge_v + (w * rv).sum(dim=2)
            edge_v_agg = edge_v

        out = self.o_proj(out)
        if edge_v_agg is not None:
            out = out + 0.25 * edge_v_agg

        x = x + out
        x = x + self.ffn(self.norm2(x))
        x = x * node_mask.unsqueeze(-1).to(x.dtype)
        return x


class Typed2DGraphEncoder(nn.Module):
    """Typed 2D Spatial DocumentGraph Encoder (~8.0M at full preset)."""

    def __init__(self, config: Optional[GraphEncoderConfig] = None) -> None:
        super().__init__()
        self.config = config or GraphEncoderConfig.from_preset("full")
        d = self.config.d_model

        self.node_type_emb = nn.Embedding(self.config.num_node_types, d)
        self.content_emb = nn.Embedding(self.config.content_vocab_size, d // 2, padding_idx=0)
        self.content_proj = nn.Sequential(
            nn.Linear(d // 2 + 1, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        self.fourier_box = Fourier2DEncoder(self.config.num_fourier_bands)
        self.fourier_anchor = Fourier2DEncoder(self.config.num_fourier_bands)
        geom_in_dim = 11 + 4 + 6 + self.fourier_box.out_dim + self.fourier_anchor.out_dim
        self.geom_proj = nn.Sequential(
            nn.Linear(geom_in_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.constraint_proj = nn.Sequential(
            nn.Linear(self.config.num_constraint_bits, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, d),
        )
        self.in_norm = nn.LayerNorm(d)

        self.layers = nn.ModuleList(
            [
                Typed2DSpatialAttentionLayer(
                    d_model=d,
                    n_heads=self.config.n_heads,
                    d_ff=self.config.d_ff,
                    num_edge_types=self.config.num_edge_types,
                    dropout=self.config.dropout,
                )
                for _ in range(self.config.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(d)
        self.pool_gate = nn.Linear(d, 1)

    def _compute_node_geometry(
        self,
        box_xyxy_mm: torch.Tensor,
        anchor_mm: torch.Tensor,
        local_transform: torch.Tensor,
    ) -> torch.Tensor:
        x1, y1, x2, y2 = box_xyxy_mm.unbind(dim=-1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        w = (x2 - x1).clamp_min(1e-3)
        h = (y2 - y1).clamp_min(1e-3)
        aspect = (w / h).clamp(0.05, 20.0)
        box_feats = torch.stack(
            [
                x1 / 210.0,
                y1 / 297.0,
                x2 / 210.0,
                y2 / 297.0,
                cx / 210.0,
                cy / 297.0,
                w / 50.0,
                h / 50.0,
                torch.log(w),
                torch.log(h),
                torch.log(aspect),
            ],
            dim=-1,
        )
        ax, ay = anchor_mm.unbind(dim=-1)
        anchor_feats = torch.stack(
            [
                ax / 210.0,
                ay / 297.0,
                (ax - cx) / w,
                (ay - cy) / h,
            ],
            dim=-1,
        )
        tf_flat = local_transform.reshape(*box_xyxy_mm.shape[:-1], 6)
        f_center = self.fourier_box(torch.stack([cx, cy], dim=-1))
        f_anchor = self.fourier_anchor(anchor_mm)
        return torch.cat([box_feats, anchor_feats, tf_flat, f_center, f_anchor], dim=-1)

    @staticmethod
    def _compute_relative_2d_features(box_xyxy_mm: torch.Tensor) -> torch.Tensor:
        # box_xyxy_mm: [B, N, 4] -> [B, N, N, 8]
        x1, y1, x2, y2 = box_xyxy_mm.unbind(dim=-1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        w = (x2 - x1).clamp_min(0.5)
        h = (y2 - y1).clamp_min(0.5)

        dx = cx[:, None, :] - cx[:, :, None]  # j - i
        dy = cy[:, None, :] - cy[:, :, None]
        dist = torch.sqrt(dx * dx + dy * dy + 1e-4)
        dx_norm = (dx / w[:, :, None]).clamp(-10.0, 10.0)
        dy_norm = (dy / h[:, :, None]).clamp(-10.0, 10.0)
        log_w_ratio = torch.log((w[:, None, :] / w[:, :, None]).clamp(0.05, 20.0))
        log_h_ratio = torch.log((h[:, None, :] / h[:, :, None]).clamp(0.05, 20.0))

        # Soft box containment / overlap ratio
        ix1 = torch.maximum(x1[:, :, None], x1[:, None, :])
        iy1 = torch.maximum(y1[:, :, None], y1[:, None, :])
        ix2 = torch.minimum(x2[:, :, None], x2[:, None, :])
        iy2 = torch.minimum(y2[:, :, None], y2[:, None, :])
        inter = (ix2 - ix1).clamp_min(0.0) * (iy2 - iy1).clamp_min(0.0)
        area_i = (w * h)[:, :, None].clamp_min(1e-3)
        overlap = (inter / area_i).clamp(0.0, 1.0)

        return torch.stack(
            [
                dx / 50.0,
                dy / 50.0,
                torch.log1p(dist) / 5.0,
                dx_norm / 5.0,
                dy_norm / 5.0,
                log_w_ratio,
                log_h_ratio,
                overlap,
            ],
            dim=-1,
        )

    def _build_edge_matrices(
        self,
        bsz: int,
        n_nodes: int,
        edge_index: Optional[torch.Tensor],
        edge_type: Optional[torch.Tensor],
        device: torch.device,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if edge_index is None or edge_type is None or edge_index.numel() == 0:
            return None, None
        edge_mat = torch.zeros((bsz, n_nodes, n_nodes, 2), dtype=torch.long, device=device)
        active = torch.zeros((bsz, n_nodes, n_nodes), dtype=torch.bool, device=device)
        max_et = self.config.num_edge_types - 1
        for b in range(bsz):
            src = edge_index[b, 0]
            dst = edge_index[b, 1]
            et = edge_type[b].clamp(0, max_et)
            valid = (src >= 0) & (src < n_nodes) & (dst >= 0) & (dst < n_nodes)
            if valid.any():
                s_v = src[valid]
                d_v = dst[valid]
                e_v = et[valid] + 1
                edge_mat[b, s_v, d_v, 0] = e_v
                edge_mat[b, d_v, s_v, 1] = e_v
                active[b, s_v, d_v] = True
                active[b, d_v, s_v] = True
        return edge_mat, active

    def _encode_constraint_bits(self, constraints: torch.Tensor) -> torch.Tensor:
        shifts = torch.arange(
            self.config.num_constraint_bits, device=constraints.device, dtype=torch.long
        )
        bits = ((constraints.unsqueeze(-1) >> shifts) & 1).float()
        return self.constraint_proj(bits)

    def forward_tensors(
        self,
        node_type: torch.Tensor,
        char_ids: torch.Tensor,
        char_lens: torch.Tensor,
        parent_id: torch.Tensor,
        box_xyxy_mm: torch.Tensor,
        anchor_mm: torch.Tensor,
        local_transform: torch.Tensor,
        constraints: torch.Tensor,
        edge_index: Optional[torch.Tensor] = None,
        edge_type: Optional[torch.Tensor] = None,
        node_mask: Optional[torch.Tensor] = None,
    ) -> GraphEncoding:
        bsz, n_nodes = node_type.shape
        device = node_type.device
        if node_mask is None:
            node_mask = torch.ones((bsz, n_nodes), dtype=torch.bool, device=device)

        nt_clamped = node_type.clamp(0, self.config.num_node_types - 1)
        h_type = self.node_type_emb(nt_clamped)

        # Mean-pool non-pad character hash embeddings
        c_emb = self.content_emb(char_ids.clamp(0, self.config.content_vocab_size - 1))
        c_valid = (char_ids > 0).float().unsqueeze(-1)
        c_pool = (c_emb * c_valid).sum(dim=2) / c_valid.sum(dim=2).clamp_min(1.0)
        h_content = self.content_proj(torch.cat([c_pool, char_lens], dim=-1))

        geom_raw = self._compute_node_geometry(box_xyxy_mm, anchor_mm, local_transform)
        h_geom = self.geom_proj(geom_raw)
        h_cons = self._encode_constraint_bits(constraints)

        x = self.in_norm(h_type + h_content + h_geom + h_cons)
        x = x * node_mask.unsqueeze(-1).to(x.dtype)

        rel_geom = self._compute_relative_2d_features(box_xyxy_mm)
        edge_mat, edge_active = self._build_edge_matrices(
            bsz, n_nodes, edge_index, edge_type, device
        )

        for layer in self.layers:
            x = layer(x, rel_geom, edge_mat, edge_active, node_mask)

        x = self.out_norm(x) * node_mask.unsqueeze(-1).to(x.dtype)

        # Attention-weighted graph pooling
        pool_logits = self.pool_gate(x).squeeze(-1).masked_fill(~node_mask, -1e4)
        pool_w = torch.softmax(pool_logits, dim=-1).unsqueeze(-1)
        pooled = (x * pool_w).sum(dim=1)

        return GraphEncoding(
            node_embeddings=x,
            node_mask=node_mask,
            graph_pooled=pooled,
            node_boxes_mm=box_xyxy_mm,
            node_anchors_mm=anchor_mm,
            node_types=node_type,
            parent_ids=parent_id,
            constraints=constraints,
        )

    def forward(self, graph: Any) -> GraphEncoding:
        """Encode a DocumentGraph contract object directly."""
        device = next(self.parameters()).device
        tensors = graph_to_tensors(graph, device=device, vocab_size=self.config.content_vocab_size)
        return self.forward_tensors(**tensors)
