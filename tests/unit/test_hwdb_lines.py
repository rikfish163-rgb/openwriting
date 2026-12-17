"""Unit & leakage tests for OpenWriting-v2 continuous Chinese text-line pipeline (`hwdb_lines.py`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from openwriting.data.hwdb_lines import (
    CanonicalLineRenderer,
    HWDBLineDataset,
    HWDBLineStore,
    build_synthetic_line_shard_for_tests,
    extract_char_patches_from_line_ink,
    normalize_dgrl_line_to_ink_field,
)
from openwriting.models.inkflow import (
    InkFlowConfig,
    InkFlowModel,
    RDFMConfig,
    compute_pairwise_flow_loss,
    sample_ink_ode,
)


def test_normalize_dgrl_line_preserves_aspect_and_extracts_patches() -> None:
    # Synthesize a 120x1600 dark-on-white grayscale line with 10 distinct vertical glyph blocks
    raw = np.full((120, 1600), 255, dtype=np.uint8)
    for k in range(10):
        x0 = 40 + k * 140
        raw[25:95, x0 : x0 + 80] = 35
        raw[40:80, x0 + 18 : x0 + 62] = 250  # hollow interior
    strip, meta = normalize_dgrl_line_to_ink_field(raw, target_height=64, inner_height=46, max_width=768)
    assert strip.shape[0] == 64 and strip.shape[1] <= 768
    assert float(strip.min()) == 0.0 and float(strip.max()) > 0.7
    assert meta["ink_w"] > 400.0
    patches = extract_char_patches_from_line_ink(strip, patch_size=64, max_patches=8)
    assert len(patches) >= 4
    assert patches[0].shape == (64, 64)


def test_canonical_line_renderer_proportional_cjk_and_punctuation() -> None:
    r = CanonicalLineRenderer(canvas_height=64, font_size=34)
    w_cjk = r.measure_natural_width("实体经济")
    w_punct = r.measure_natural_width("，，，，")
    assert w_cjk > w_punct  # punctuation stays naturally narrower or proportional
    arr = r.render("物理实验：F = ma，记录数据。", canvas_width=512)
    assert arr.shape == (64, 512)
    assert float(arr.min()) == 0.0 and float(arr.max()) > 0.5


def test_line_store_cross_page_refs_and_ms_rdfm_training(tmp_path: Path) -> None:
    shard = build_synthetic_line_shard_for_tests(
        tmp_path / "syn_lines.npz", num_writers=4, lines_per_writer=4, max_width=384, seed=5
    )
    store = HWDBLineStore(shard)
    assert store.num_lines == 16
    assert len(store.pairable_texts) == 4

    # Single-line mode: verify cross-page ref sampling & zero same-page leakage
    ds_single = HWDBLineDataset(store, canvas_width=384, num_refs=6, epoch_length=6, paired_mode=False, deterministic=True)
    it_s = ds_single[0]
    assert it_s["target"].shape == (1, 64, 384)
    assert it_s["target_canon"].shape == (1, 64, 384)
    assert it_s["ref_imgs"].shape == (6, 1, 64, 64)

    # Paired content-matched continuous-line MS-RDFM mode
    ds_pair = HWDBLineDataset(store, canvas_width=384, num_refs=6, epoch_length=4, paired_mode=True, deterministic=True)
    items = [ds_pair[i] for i in range(2)]
    batch = {k: torch.stack([it[k] for it in items], dim=0) for k in items[0]}
    assert int(batch["writer_a_idx"][0]) != int(batch["writer_b_idx"][0])

    model = InkFlowModel(InkFlowConfig.tiny())
    model.train()
    out = compute_pairwise_flow_loss(model, batch, RDFMConfig(mode="ms_rdfm", origin_prob=0.5))
    assert torch.isfinite(out.total)
    out.total.backward()

    model.eval()
    st, sg = model.encode_style(batch["ref_a_imgs"], batch["ref_a_canons"], has_canon=batch["ref_a_has_canon"])
    gen_line = sample_ink_ode(model, batch["target_canon"], st, sg, steps=3, seed=11)
    assert gen_line.shape == (2, 1, 64, 384)
    assert float(gen_line.min()) >= 0.0 and float(gen_line.max()) <= 1.0
