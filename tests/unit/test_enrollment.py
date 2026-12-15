"""Comprehensive unit tests for OpenWriting's casual offline handwriting enrollment pipeline.

Covers every Frozen Contract v1.0 invariant:
1. Soft multitask segmentation preserving faint pencil strokes (no early hard thresholding)
   plus skew/perspective rectification and ReferenceBatch extraction.
2. Exact zero-evidence population prior recovery in MotorDictionary and ReferenceEncoder.
3. Exact precision-weighted conjugate Gaussian update and intra-patch correlation downweighting.
4. Strict padding invariance (valid=False contributes exact zero to Writer & Material posteriors).
5. Unknown content_id == -1 (and arbitrary IDs / missing skeleton) clean handling.
6. Material/writer invariance (changing ink/material leaves WriterPosterior geometry untouched)
   and E05 counterfactual disentanglement loss (L_inv + L_swap + L_ortho).
7. Constrained 15s latent TTA with 80/20 holdout, KL regularization, frozen generator weights,
   and optional rank-2/4 LoRA hook gated behind held-out improvement.
8. Serialization round-trip preserving calibrated uncertainty (logvar & gesture_evidence).
9. Deterministic fixed-seed execution and messy 20-character photo enrollment smoke test.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402

from openwriting.contracts import (  # noqa: E402
    GestureEvidence,
    MaterialPosterior,
    PenType,
    ReferenceBatch,
    WriterPosterior,
    make_sample_reference_batch,
    validate_writer_posterior,
)
from openwriting.enrollment import (  # noqa: E402
    LINE_FEATURE_DIM,
    MAX_LINES,
    MAX_PATCHES,
    PATCH_SIZE,
    PEN_TYPES,
    AdaptationConfig,
    DirectionalHighFreqBranch,
    DisentanglementLoss,
    EnrollmentPipeline,
    MaterialEstimator,
    MotorDictionary,
    ReferenceEncoder,
    ReferencePreprocessor,
    SoftSegmentationNet,
    adapt,
    apply_drop_segment,
    classical_soft_segment,
    encode,
    extract_reference_batch,
    load_image_tensor,
    rectify_document,
    split_reference_batch,
)


def _make_messy_photo(
    *,
    num_chars: int = 20,
    ink_rgb: Tuple[int, int, int] = (20, 40, 150),
    paper_rgb: Tuple[float, float, float] = (0.95, 0.94, 0.91),
    add_ruling: bool = True,
    add_shadow: bool = True,
    add_printed: bool = True,
    pencil_grain: bool = False,
    skew_deg: float = 0.0,
    seed: int = 11,
) -> Tuple[np.ndarray, list[Tuple[float, float, float, float]]]:
    """Synthesize a messy notebook/exam reference photo with ground-truth character boxes."""
    w, h = 640, 400
    rng = np.random.default_rng(seed)
    base = np.ones((h, w, 3), dtype=np.float32) * np.asarray(paper_rgb, dtype=np.float32)
    pil = Image.fromarray((np.clip(base, 0.0, 1.0) * 255).astype(np.uint8))
    draw = ImageDraw.Draw(pil)

    if add_ruling:
        for y in range(68, h - 18, 52):
            draw.line([(12, y), (w - 12, y)], fill=(170, 195, 222), width=1)

    if add_printed:
        for i in range(8):
            x0 = 36 + i * 24
            draw.rectangle([x0, 20, x0 + 14, 38], outline=(28, 28, 28), width=2)

    cols = 5
    boxes: list[Tuple[float, float, float, float]] = []
    stroke_w = 2 if pencil_grain else 3
    for idx in range(num_chars):
        r, c = divmod(idx, cols)
        cx = 82 + c * 108 + int(rng.integers(-4, 5))
        cy = 96 + r * 76 + int(rng.integers(-3, 4))
        draw.line([(cx - 16, cy - 12), (cx + 16, cy - 10)], fill=ink_rgb, width=stroke_w)
        draw.line([(cx, cy - 18), (cx - 2, cy + 16)], fill=ink_rgb, width=stroke_w)
        draw.line([(cx - 14, cy + 2), (cx + 14, cy - 2), (cx + 8, cy + 14)], fill=ink_rgb, width=stroke_w)
        if idx % 2 == 0:
            draw.arc([cx - 12, cy - 10, cx + 12, cy + 12], start=20, end=215, fill=ink_rgb, width=stroke_w)
        boxes.append((float(cx - 18), float(cy - 20), float(cx + 18), float(cy + 18)))

    if abs(skew_deg) > 1e-3:
        pil = pil.rotate(
            skew_deg,
            resample=Image.BILINEAR,
            fillcolor=tuple(int(round(c * 255)) for c in paper_rgb),
        )

    arr = np.asarray(pil, dtype=np.float32) / 255.0
    if pencil_grain:
        stroke_mask = np.abs(arr - base).max(axis=-1) > 0.02
        grain = rng.normal(0.0, 0.05, size=(h, w, 1)).astype(np.float32)
        arr = np.where(stroke_mask[:, :, None], np.clip(arr + grain, 0.0, 1.0), arr)

    if add_shadow:
        xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        shadow = 1.0 - 0.35 * np.exp(-(((xx - 0.85) ** 2 + (yy - 0.82) ** 2) / 0.12))
        arr = arr * shadow[:, :, None]

    return (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8), boxes


def _make_clean_colored_reference_batch(
    *,
    batch_size: int = 2,
    num_patches: int = 12,
    ink_srgb: Tuple[float, float, float] = (0.08, 0.12, 0.65),
    paper_srgb: Tuple[float, float, float] = (0.95, 0.94, 0.92),
    seed: int = 7,
) -> ReferenceBatch:
    """Create a structured ReferenceBatch with realistic strokes & controlled ink color."""
    rng = np.random.default_rng(seed)
    rgb = np.zeros((batch_size, num_patches, 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    hw = np.zeros((batch_size, num_patches, 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    occ = np.zeros((batch_size, num_patches, 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    box_xyxy = np.zeros((batch_size, num_patches, 4), dtype=np.float32)
    line_id = np.zeros((batch_size, num_patches), dtype=np.int32)

    paper = np.asarray(paper_srgb, dtype=np.float32)[:, None, None]
    ink = np.asarray(ink_srgb, dtype=np.float32)[:, None, None]

    yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float32)
    for bi in range(batch_size):
        for pi in range(num_patches):
            cx = 48.0 + float(rng.uniform(-6.0, 6.0))
            cy = 48.0 + float(rng.uniform(-6.0, 6.0))
            # Soft diagonal + horizontal strokes
            d1 = np.abs((yy - cy) - 0.25 * (xx - cx))
            d2 = np.abs((xx - cx) + 0.15 * (yy - cy))
            s1 = np.exp(-0.5 * (d1 / 3.2) ** 2) * ((xx >= 18) & (xx <= 78))
            s2 = np.exp(-0.5 * (d2 / 3.0) ** 2) * ((yy >= 16) & (yy <= 80))
            mask = np.clip(np.maximum(s1, s2), 0.0, 1.0).astype(np.float32)
            hw[bi, pi, 0] = mask
            rgb[bi, pi] = paper * (1.0 - mask[None, :, :]) + ink * mask[None, :, :]
            occ[bi, pi, 0] = float(rng.uniform(0.0, 0.08))
            r, c = divmod(pi, 6)
            x0 = 40.0 + c * 64.0
            y0 = 50.0 + r * 72.0
            box_xyxy[bi, pi] = [x0, y0, x0 + 38.0, y0 + 42.0]
            line_id[bi, pi] = r

    valid = np.ones((batch_size, num_patches), dtype=np.bool_)
    content_id = np.full((batch_size, num_patches), -1, dtype=np.int32)
    content_conf = np.zeros((batch_size, num_patches), dtype=np.float32)
    num_lines = max(1, (num_patches + 5) // 6)
    line_features = rng.normal(0.0, 0.2, size=(batch_size, num_lines, LINE_FEATURE_DIM)).astype(np.float32)
    line_valid = np.ones((batch_size, num_lines), dtype=np.bool_)

    return ReferenceBatch(
        rgb=torch.from_numpy(rgb),
        handwriting=torch.from_numpy(hw),
        occlusion=torch.from_numpy(occ),
        valid=torch.from_numpy(valid),
        box_xyxy=torch.from_numpy(box_xyxy),
        line_id=torch.from_numpy(line_id),
        content_id=torch.from_numpy(content_id),
        content_conf=torch.from_numpy(content_conf),
        skeleton=None,
        line_features=torch.from_numpy(line_features),
        line_valid=torch.from_numpy(line_valid),
    )


# ---------------------------------------------------------------------------
# 1. Preprocessing, soft segmentation, and faint pencil preservation
# ---------------------------------------------------------------------------


def test_soft_segmentation_preserves_faint_pencil_and_all_five_maps() -> None:
    # Very faint pencil: paper ~242 vs pencil ~218 (~10% contrast) + ruling lines + shadow.
    page, boxes = _make_messy_photo(
        num_chars=10,
        ink_rgb=(216, 214, 208),
        add_ruling=True,
        add_shadow=True,
        add_printed=True,
        pencil_grain=True,
    )
    rgb = load_image_tensor(page)
    seg = classical_soft_segment(rgb)

    for field_name in ("handwriting", "printed_text", "ruling_grid", "background", "occlusion"):
        t = getattr(seg, field_name)
        assert t.shape == (1, 1, page.shape[0], page.shape[1])
        assert torch.isfinite(t).all()
        assert float(t.min().item()) >= 0.0
        assert float(t.max().item()) <= 1.0

    # Faint pencil strokes MUST NOT be destroyed by early hard thresholding.
    hw_map = seg.handwriting[0, 0]
    pencil_peaks = [
        float(hw_map[int(y1) : int(y2), int(x1) : int(x2)].max().item())
        for (x1, y1, x2, y2) in boxes
    ]
    assert min(pencil_peaks) > 0.15, f"Faint pencil stroke lost: peaks={pencil_peaks}"
    # Verify continuity (intermediate values strictly inside (0.05, 0.95) exist).
    intermediate = ((hw_map > 0.05) & (hw_map < 0.95)).sum().item()
    assert intermediate > 100

    # Ruling lines and cast shadow are detected in their dedicated continuous channels.
    assert float(seg.ruling_grid.max().item()) > 0.5
    assert float(seg.occlusion.max().item()) > 0.25
    assert float(seg.printed_text.max().item()) > 0.2


def test_preprocess_rectification_unnormalized_boxes_and_blank_fallback() -> None:
    page, gt_boxes = _make_messy_photo(num_chars=15, skew_deg=4.0, add_shadow=True)
    rgb = load_image_tensor(page)
    rect, skew_est = rectify_document(rgb, max_skew_deg=10.0)
    assert rect.shape == rgb.shape
    assert torch.isfinite(rect).all()
    assert skew_est.shape == (1,)

    # Quad perspective rectification smoke test.
    quad = torch.tensor([[[8.0, 6.0], [630.0, 10.0], [628.0, 392.0], [10.0, 388.0]]])
    persp, _ = rectify_document(rgb, quad_xy=quad)
    assert persp.shape == rgb.shape and torch.isfinite(persp).all()

    pre = ReferencePreprocessor(segmentation_mode="hybrid", include_skeleton=True)
    ref = pre(page)
    assert ref.num_patches <= MAX_PATCHES
    assert ref.num_lines <= MAX_LINES
    assert ref.rgb.shape[-3:] == (3, PATCH_SIZE, PATCH_SIZE)
    assert ref.skeleton is not None and ref.skeleton.shape == ref.handwriting.shape
    assert float(ref.skeleton.min().item()) >= 0.0 and float(ref.skeleton.max().item()) <= 1.0

    n_valid = int(ref.valid.sum().item())
    assert n_valid >= 10
    # Unnormalized pixel coordinates preserved (values exceed [0, 1] scale).
    valid_boxes = ref.box_xyxy[0, ref.valid[0]]
    assert float(valid_boxes[:, 2].max().item()) > 100.0
    assert float(valid_boxes[:, 3].max().item()) > 100.0
    # Unknown content_id defaults strictly to -1 with 0 confidence.
    assert bool((ref.content_id == -1).all().item())
    assert float(ref.content_conf.abs().max().item()) == 0.0

    # Blank white page produces 0 valid patches cleanly without crashing.
    blank = np.full((256, 256, 3), 245, dtype=np.uint8)
    blank_ref = pre(blank)
    assert int(blank_ref.valid.sum().item()) == 0
    assert int(blank_ref.line_valid.sum().item()) == 0

    # Verify hybrid neural segmenter is end-to-end differentiable for GPU training.
    net = SoftSegmentationNet(base_channels=12, mode="hybrid")
    rgb_grad = rgb[:, :, :128, :128].clone().requires_grad_(True)
    maps = net(rgb_grad)
    loss = maps.as_stacked().mean()
    loss.backward()
    assert net.residual_scale.grad is not None and torch.isfinite(net.residual_scale.grad).all()
    _ = gt_boxes


# ---------------------------------------------------------------------------
# 2. MotorDictionary: exact prior recovery, Bayesian update, intra-patch DEFF
# ---------------------------------------------------------------------------


def test_zero_evidence_returns_exact_learned_population_prior() -> None:
    md = MotorDictionary()
    with torch.no_grad():
        torch.manual_seed(101)
        md.prior_gesture_mean.copy_(torch.randn(96, 32) * 0.7)
        md.prior_gesture_logvar.copy_(torch.empty(96, 32).uniform_(-1.5, 1.0))
        md.prior_global_mean.copy_(torch.randn(256) * 0.5)
        md.prior_global_logvar.copy_(torch.empty(256).uniform_(-1.2, 0.8))
        md.prior_rhythm.copy_(torch.randn(32) * 0.3)
        md.prior_constraint_style.copy_(torch.randn(32) * 0.3)

    expected_prior = md.prior_posterior(batch_size=2)

    # Case A: M == 0 empty GestureEvidence
    empty_ev = GestureEvidence(
        family_prob=torch.zeros(2, 0, 96),
        mean=torch.zeros(2, 0, 32),
        logvar=torch.zeros(2, 0, 32),
        reliability=torch.zeros(2, 0),
        patch_id=torch.zeros(2, 0, dtype=torch.int32),
        valid=torch.zeros(2, 0, dtype=torch.bool),
    )
    post_empty = md(empty_ev)
    assert post_empty.equals(expected_prior, atol=0.0)

    # Case B: All valid=False, with NaN / extreme garbage in padded observation slots!
    bad_mean = torch.full((2, 8, 32), float("nan"))
    bad_lv = torch.full((2, 8, 32), float("inf"))
    all_invalid_ev = GestureEvidence(
        family_prob=torch.full((2, 8, 96), float("nan")),
        mean=bad_mean,
        logvar=bad_lv,
        reliability=torch.ones(2, 8),
        patch_id=torch.zeros(2, 8, dtype=torch.int32),
        valid=torch.zeros(2, 8, dtype=torch.bool),
    )
    post_invalid = md(all_invalid_ev)
    assert post_invalid.equals(expected_prior, atol=0.0)

    # Case C: valid=True but reliability == 0
    zero_rel_ev = GestureEvidence(
        family_prob=torch.full((2, 8, 96), 1.0 / 96.0),
        mean=torch.randn(2, 8, 32) * 5.0,
        logvar=torch.zeros(2, 8, 32),
        reliability=torch.zeros(2, 8),
        patch_id=torch.arange(8, dtype=torch.int32).unsqueeze(0).expand(2, -1),
        valid=torch.ones(2, 8, dtype=torch.bool),
    )
    post_zero_rel = md(zero_rel_ev)
    assert post_zero_rel.equals(expected_prior, atol=0.0)

    # Case D: End-to-end ReferenceEncoder with zero valid patches and zero valid lines
    enc = ReferenceEncoder(preset="tiny", motor_dictionary=md)
    enc.eval()
    ref = make_sample_reference_batch(batch_size=2, num_patches=8, num_lines=4, as_torch=True)
    ref_zero = ReferenceBatch(
        rgb=ref.rgb,
        handwriting=ref.handwriting,
        occlusion=ref.occlusion,
        valid=torch.zeros_like(ref.valid),
        box_xyxy=ref.box_xyxy,
        line_id=ref.line_id,
        content_id=ref.content_id,
        content_conf=ref.content_conf,
        skeleton=ref.skeleton,
        line_features=ref.line_features,
        line_valid=torch.zeros_like(ref.line_valid),
    )
    with torch.no_grad():
        w_zero = enc(ref_zero)
    assert isinstance(w_zero, WriterPosterior)
    assert w_zero.equals(expected_prior, atol=0.0)


def test_precision_weighted_update_and_intra_patch_correlation_downweighting() -> None:
    md = MotorDictionary(initial_intra_patch_corr=0.6)
    with torch.no_grad():
        md.prior_gesture_mean.fill_(1.0)
        md.prior_gesture_logvar.fill_(0.0)  # prior precision tau_0 = 1.0

    # 4 identical observations targeting family 5 with mean=3.0, logvar=0.0 (obs_prec=1.0), rel=1.0.
    fam = torch.zeros(1, 4, 96)
    fam[:, :, 5] = 1.0
    obs_m = torch.full((1, 4, 32), 3.0)
    obs_lv = torch.zeros(1, 4, 32)
    rel = torch.ones(1, 4)
    val = torch.ones(1, 4, dtype=torch.bool)

    ev_diff_patches = GestureEvidence(
        family_prob=fam,
        mean=obs_m,
        logvar=obs_lv,
        reliability=rel,
        patch_id=torch.tensor([[0, 1, 2, 3]], dtype=torch.int32),
        valid=val,
    )
    ev_same_patch = GestureEvidence(
        family_prob=fam,
        mean=obs_m,
        logvar=obs_lv,
        reliability=rel,
        patch_id=torch.tensor([[0, 0, 0, 0]], dtype=torch.int32),
        valid=val,
    )

    m_diff, lv_diff, e_diff = md.update_gestures(ev_diff_patches)
    m_same, lv_same, e_same = md.update_gestures(ev_same_patch)

    # Exact closed-form check for 4 independent patches:
    # tau_post = 1 + 4 = 5, mu_post = (1*1 + 4*3)/5 = 2.6, logvar = -log(5)
    assert torch.allclose(e_diff[:, 5], torch.tensor([4.0]), atol=1e-6)
    assert torch.allclose(m_diff[:, 5], torch.full((1, 32), 2.6), atol=1e-6)
    assert torch.allclose(lv_diff[:, 5], torch.full((1, 32), -float(np.log(5.0))), atol=1e-6)

    # Exact intra-patch DEFF check: DEFF = 1 + rho * (4 - 1), effective evidence = 4 / DEFF < 4
    rho = float(md.intra_patch_correlation.item())
    expected_eff = 4.0 / (1.0 + rho * 3.0)
    assert torch.allclose(e_same[:, 5], torch.tensor([expected_eff]), atol=1e-5)
    assert float(e_same[0, 5].item()) < float(e_diff[0, 5].item())
    # Correlated single-patch observations MUST preserve higher posterior uncertainty (larger logvar).
    assert bool((lv_same[:, 5] > lv_diff[:, 5]).all().item())

    # Unobserved families (all f != 5) remain bitwise equal to population prior.
    unobs = [f for f in range(96) if f != 5]
    assert torch.equal(m_diff[:, unobs], md.prior_gesture_mean[unobs].unsqueeze(0))
    assert torch.equal(lv_diff[:, unobs], md.prior_gesture_logvar[unobs].unsqueeze(0))
    assert float(e_diff[:, unobs].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 3. Padding invariance & unknown content_id == -1
# ---------------------------------------------------------------------------


def test_padding_invariance_end_to_end() -> None:
    torch.manual_seed(17)
    pipe = EnrollmentPipeline(preset="tiny")
    pipe.eval()

    base = _make_clean_colored_reference_batch(batch_size=2, num_patches=10, seed=19)
    n_pad = 30
    total_n = 10 + n_pad

    # Append 30 invalid padded patches filled with extreme random values + 6 invalid lines.
    torch.manual_seed(99)
    pad_rgb = torch.rand(2, n_pad, 3, PATCH_SIZE, PATCH_SIZE) * 100.0
    pad_hw = torch.rand(2, n_pad, 1, PATCH_SIZE, PATCH_SIZE) * 50.0
    pad_occ = torch.rand(2, n_pad, 1, PATCH_SIZE, PATCH_SIZE) * 50.0
    pad_valid = torch.zeros(2, n_pad, dtype=torch.bool)
    pad_box = torch.rand(2, n_pad, 4) * 5000.0
    pad_lid = torch.full((2, n_pad), 15, dtype=torch.int32)
    pad_cid = torch.full((2, n_pad), 77, dtype=torch.int32)
    pad_cconf = torch.ones(2, n_pad)

    pad_lf = torch.randn(2, 6, LINE_FEATURE_DIM) * 100.0
    pad_lv = torch.zeros(2, 6, dtype=torch.bool)

    padded = ReferenceBatch(
        rgb=torch.cat([base.rgb, pad_rgb], dim=1),
        handwriting=torch.cat([base.handwriting, pad_hw], dim=1),
        occlusion=torch.cat([base.occlusion, pad_occ], dim=1),
        valid=torch.cat([base.valid, pad_valid], dim=1),
        box_xyxy=torch.cat([base.box_xyxy, pad_box], dim=1),
        line_id=torch.cat([base.line_id, pad_lid], dim=1),
        content_id=torch.cat([base.content_id, pad_cid], dim=1),
        content_conf=torch.cat([base.content_conf, pad_cconf], dim=1),
        skeleton=None,
        line_features=torch.cat([base.line_features, pad_lf], dim=1),
        line_valid=torch.cat([base.line_valid, pad_lv], dim=1),
    )
    assert padded.num_patches == total_n

    with torch.no_grad():
        w_base, m_base = pipe.encode(base, seed=42)
        w_pad, m_pad = pipe.encode(padded, seed=42)

    assert w_base.equals(w_pad, atol=1e-5), "Padded valid=False patches altered WriterPosterior!"
    assert m_base.equals(m_pad, atol=1e-5), "Padded valid=False patches altered MaterialPosterior!"

    # Also verify MotorDictionary ignores NaN-filled valid=False GestureEvidence rows bitwise.
    md = pipe.motor_dictionary
    ev_small = GestureEvidence(
        family_prob=torch.softmax(torch.randn(2, 6, 96), dim=-1),
        mean=torch.randn(2, 6, 32),
        logvar=torch.zeros(2, 6, 32),
        reliability=torch.full((2, 6), 0.8),
        patch_id=torch.arange(6, dtype=torch.int32).unsqueeze(0).expand(2, -1),
        valid=torch.ones(2, 6, dtype=torch.bool),
    )
    ev_padded = GestureEvidence(
        family_prob=torch.cat([ev_small.family_prob, torch.full((2, 10, 96), float("nan"))], dim=1),
        mean=torch.cat([ev_small.mean, torch.full((2, 10, 32), float("nan"))], dim=1),
        logvar=torch.cat([ev_small.logvar, torch.full((2, 10, 32), float("inf"))], dim=1),
        reliability=torch.cat([ev_small.reliability, torch.ones(2, 10)], dim=1),
        patch_id=torch.cat([ev_small.patch_id, torch.zeros(2, 10, dtype=torch.int32)], dim=1),
        valid=torch.cat([ev_small.valid, torch.zeros(2, 10, dtype=torch.bool)], dim=1),
    )
    with torch.no_grad():
        p1 = md(ev_small)
        p2 = md(ev_padded)
    assert p1.equals(p2, atol=0.0)


def test_unknown_content_id_minus_one_and_parameter_budget() -> None:
    enc_tiny = ReferenceEncoder(preset="tiny")
    enc_tiny.eval()
    assert enc_tiny.parameter_count() < 2_000_000

    enc_full = ReferenceEncoder(preset="full")
    full_params = enc_full.parameter_count()
    assert 24_000_000 <= full_params <= 30_000_000, f"Unexpected full param budget: {full_params:,}"

    ref = _make_clean_colored_reference_batch(batch_size=2, num_patches=10, seed=5)
    # All content_id == -1
    assert bool((ref.content_id == -1).all().item())
    with torch.no_grad():
        w_unk = enc_tiny(ref)
    assert isinstance(w_unk, WriterPosterior)
    assert validate_writer_posterior(w_unk).passed

    # Mix of -1, 0, and large out-of-vocab content_id
    cid_mix = torch.tensor([[-1, 0, 42, 999999, -1, 17, -1, 3, -1, 500000]] * 2, dtype=torch.int32)
    cconf_mix = torch.where(cid_mix >= 0, torch.full_like(ref.content_conf, 0.9), torch.zeros_like(ref.content_conf))
    ref_mix = ReferenceBatch(
        rgb=ref.rgb,
        handwriting=ref.handwriting,
        occlusion=ref.occlusion,
        valid=ref.valid,
        box_xyxy=ref.box_xyxy,
        line_id=ref.line_id,
        content_id=cid_mix,
        content_conf=cconf_mix,
        skeleton=None,
        line_features=ref.line_features,
        line_valid=ref.line_valid,
    )
    with torch.no_grad():
        w_mix = enc_tiny(ref_mix)
    assert isinstance(w_mix, WriterPosterior)
    assert validate_writer_posterior(w_mix).passed


# ---------------------------------------------------------------------------
# 4. Material / Writer invariance & E05 counterfactual disentanglement loss
# ---------------------------------------------------------------------------


def test_material_writer_invariance_and_ink_color_recovery() -> None:
    torch.manual_seed(3)
    pipe = EnrollmentPipeline(preset="tiny")
    pipe.eval()

    ref_blue = _make_clean_colored_reference_batch(
        batch_size=2, num_patches=12, ink_srgb=(0.06, 0.12, 0.72), seed=23
    )
    # Exact same geometry, completely different ink color (bright red on warm paper).
    ref_red = _make_clean_colored_reference_batch(
        batch_size=2, num_patches=12, ink_srgb=(0.82, 0.08, 0.08), paper_srgb=(0.98, 0.95, 0.88), seed=23
    )
    # Confirm geometry fields are identical while rgb changed strongly.
    assert torch.equal(ref_blue.handwriting, ref_red.handwriting)
    assert float((ref_blue.rgb - ref_red.rgb).abs().max().item()) > 0.5

    with torch.no_grad():
        w_blue, m_blue = pipe.encode(ref_blue, seed=42)
        w_red, m_red = pipe.encode(ref_red, seed=42)

    # Changing material MUST NOT alter WriterPosterior geometry conditioning (bitwise exact!).
    assert w_blue.equals(w_red, atol=0.0), "Material change altered WriterPosterior!"

    # MaterialPosterior MUST track the true physical ink color accurately.
    blue_rgb = m_blue.ink_rgb_linear[0]
    red_rgb = m_red.ink_rgb_linear[0]
    assert float(blue_rgb[2].item()) > float(blue_rgb[0].item()) + 0.15
    assert float(red_rgb[0].item()) > float(red_rgb[2].item()) + 0.25
    assert m_blue.pen_logits.shape == (2, 4)
    assert m_blue.params.shape == (2, 24)
    assert m_blue.logvar.shape == (2, 24)


def test_counterfactual_disentanglement_loss_e05_gradients() -> None:
    torch.manual_seed(29)
    enc = ReferenceEncoder(preset="tiny")
    mat_est = MaterialEstimator(hidden_dim=32)
    loss_fn = DisentanglementLoss(lambda_inv=1.0, lambda_swap=1.0, lambda_ortho=0.1)

    ref_a = _make_clean_colored_reference_batch(batch_size=2, num_patches=8, ink_srgb=(0.05, 0.08, 0.65), seed=1)
    ref_a_mat_b = _make_clean_colored_reference_batch(batch_size=2, num_patches=8, ink_srgb=(0.75, 0.06, 0.06), seed=1)
    ref_b = _make_clean_colored_reference_batch(batch_size=2, num_patches=8, ink_srgb=(0.75, 0.06, 0.06), seed=2)

    w_a = enc(ref_a)
    m_a = mat_est(ref_a)
    w_a_cf = enc(ref_a_mat_b)
    m_a_cf = mat_est(ref_a_mat_b)
    w_b = enc(ref_b)
    m_b = mat_est(ref_b)
    assert isinstance(w_a, WriterPosterior) and isinstance(w_a_cf, WriterPosterior) and isinstance(w_b, WriterPosterior)

    z_c = torch.randn(2, 16)
    out = loss_fn(
        writer_orig=w_a,
        material_orig=m_a,
        writer_mat_cf=w_a_cf,
        material_writer_cf=m_b,
        writer_swap=w_a_cf,
        material_swap=m_a_cf,
        writer_swap_target=w_a,
        material_swap_target=m_b,
        z_content=z_c,
    )
    assert torch.isfinite(out.total)
    # Material-invariant encoder gives exact 0 writer invariance loss on identical geometry!
    assert float(out.l_writer_inv.item()) < 1e-6
    assert float(out.l_swap.item()) >= 0.0

    # Non-zero counterfactual mismatch must yield positive L_inv & finite gradients.
    out_mismatch = loss_fn(
        writer_orig=w_a,
        material_orig=m_a,
        writer_mat_cf=w_b,
        material_writer_cf=m_b,
        writer_swap=w_b,
        material_swap=m_a_cf,
        writer_swap_target=w_a,
        material_swap_target=m_b,
        z_content=z_c,
    )
    assert float(out_mismatch.l_writer_inv.item()) > 0.0
    out_mismatch.total.backward()
    enc_grads = [p.grad for p in enc.parameters() if p.grad is not None]
    mat_grads = [p.grad for p in mat_est.parameters() if p.grad is not None]
    assert len(enc_grads) > 0 and all(torch.isfinite(g).all() for g in enc_grads)
    assert len(mat_grads) > 0 and all(torch.isfinite(g).all() for g in mat_grads)


# ---------------------------------------------------------------------------
# 5. Constrained 15s Latent TTA (80/20 holdout, KL, frozen generator, LoRA gate)
# ---------------------------------------------------------------------------


class _DummyDifferentiableGenerator(nn.Module):
    """Lightweight differentiable generator mapping WriterPosterior -> target patch signature."""

    def __init__(self, target_bias: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Linear(256, 32)
        self.head = nn.Linear(32, 16)
        with torch.no_grad():
            self.proj.weight.normal_(0.0, 0.1)
            self.proj.bias.zero_()
            self.head.weight.normal_(0.0, 0.1)
            self.head.bias.fill_(target_bias)

    def adaptation_loss(
        self,
        writer: WriterPosterior,
        ref: ReferenceBatch,
        renderer: object = None,
    ) -> torch.Tensor:
        _ = renderer
        gm = writer.global_mean
        assert isinstance(gm, torch.Tensor)
        pred = self.head(torch.tanh(self.proj(gm)))  # [B, 16]
        hw = ref.handwriting
        valid = ref.valid
        assert isinstance(hw, torch.Tensor) and isinstance(valid, torch.Tensor)
        b, n = valid.shape
        pooled = torch.nn.functional.adaptive_avg_pool2d(hw.reshape(b * n, 1, PATCH_SIZE, PATCH_SIZE), (4, 4))
        pooled = pooled.reshape(b, n, 16)
        v = valid.to(pred.dtype).unsqueeze(-1)
        target = (pooled * v).sum(dim=1) / v.sum(dim=1).clamp(min=1.0)
        return ((pred - target) ** 2).mean()


def test_constrained_tta_80_20_holdout_kl_and_frozen_generator() -> None:
    torch.manual_seed(41)
    pipe = EnrollmentPipeline(preset="tiny")
    pipe.eval()

    ref = _make_clean_colored_reference_batch(batch_size=1, num_patches=20, seed=41)
    tr_ref, va_ref, n_tr, n_va = split_reference_batch(ref, holdout_ratio=0.2, seed=42)
    assert n_tr == 16 and n_va == 4 and va_ref is not None
    assert not bool((tr_ref.valid & va_ref.valid).any().item())

    with torch.no_grad():
        w0, _ = pipe.encode(ref, seed=42)

    gen = _DummyDifferentiableGenerator(target_bias=0.0)
    orig_weights = {k: v.detach().clone() for k, v in gen.state_dict().items()}

    cfg = AdaptationConfig(budget_seconds=5.0, max_steps=30, lr=0.08, kl_weight=1e-4, eval_every=2, seed=42)
    w_adapted, report, lora = pipe.adapt(
        ref,
        w0,
        generator=gen,
        config=cfg,
        return_details=True,
    )
    assert isinstance(w_adapted, WriterPosterior)
    assert lora is None
    assert report.train_patches == 16 and report.val_patches == 4
    assert report.steps_run > 0
    assert report.initial_val_loss is not None and report.best_val_loss is not None
    assert report.best_val_loss < report.initial_val_loss
    assert report.accepted is True
    assert report.final_kl > 0.0
    assert report.elapsed_seconds <= 5.5
    assert validate_writer_posterior(w_adapted).passed

    # Generator weights MUST remain bitwise frozen!
    for name, orig_tensor in orig_weights.items():
        assert torch.equal(gen.state_dict()[name], orig_tensor), f"Generator weight {name} mutated!"


def test_tta_optional_rank2_lora_hook_gated_by_holdout() -> None:
    torch.manual_seed(53)
    ref = _make_clean_colored_reference_batch(batch_size=1, num_patches=20, seed=53)
    pipe = EnrollmentPipeline(preset="tiny")
    pipe.eval()
    with torch.no_grad():
        w0, _ = pipe.encode(ref, seed=42)

    # Generator with strong output bias so latent optimization alone (with high KL) leaves
    # residual error that a rank-2 LoRA hook on the output linear layer improves on holdout!
    gen = _DummyDifferentiableGenerator(target_bias=1.5)
    orig_weights = {k: v.detach().clone() for k, v in gen.state_dict().items()}

    cfg_accept = AdaptationConfig(
        budget_seconds=5.0,
        max_steps=8,
        lr=0.02,
        kl_weight=5.0,
        enable_lora=True,
        lora_rank=2,
        lora_lr=0.05,
        lora_max_steps=20,
        min_lora_improvement=1e-4,
        seed=42,
    )
    w_lora, rep_lora, lora_group = adapt(
        ref,
        w0,
        generator=gen,
        pipeline=pipe,
        config=cfg_accept,
        return_details=True,
    )
    assert isinstance(w_lora, WriterPosterior)
    assert rep_lora.lora_enabled is True
    assert rep_lora.lora_accepted is True
    assert lora_group is not None and lora_group.active is True
    # Base generator weights STILL bitwise frozen even with LoRA active!
    for name, orig_tensor in orig_weights.items():
        assert torch.equal(gen.state_dict()[name], orig_tensor)
    lora_group.remove()

    # Now require an impossible holdout improvement threshold -> LoRA MUST be rejected & detached.
    cfg_reject = AdaptationConfig(
        budget_seconds=5.0,
        max_steps=4,
        lr=0.01,
        kl_weight=5.0,
        enable_lora=True,
        lora_rank=4,
        lora_lr=0.01,
        lora_max_steps=5,
        min_lora_improvement=1e6,
        seed=42,
    )
    _, rep_rej, lora_rej = adapt(
        ref,
        w0,
        generator=gen,
        pipeline=pipe,
        config=cfg_reject,
        return_details=True,
    )
    assert rep_rej.lora_accepted is False
    assert lora_rej is None


def test_tta_standalone_and_insufficient_patches_graceful() -> None:
    pipe = EnrollmentPipeline(preset="tiny")
    pipe.eval()
    ref = _make_clean_colored_reference_batch(batch_size=1, num_patches=12, seed=61)
    with torch.no_grad():
        w0, _ = pipe.encode(ref, seed=42)

    # Standalone adapt without generator/renderer works cleanly via internal evidence objective.
    w_sa = adapt(ref, w0, budget_seconds=2.0, pipeline=pipe, seed=42)
    assert isinstance(w_sa, WriterPosterior)
    assert validate_writer_posterior(w_sa).passed
    assert "adaptation" in w_sa.metadata

    # 1 valid patch cannot split 80/20 -> skips cleanly without NaNs in metadata.
    ref_one = _make_clean_colored_reference_batch(batch_size=1, num_patches=1, seed=61)
    w_one = adapt(ref_one, w0, budget_seconds=2.0, pipeline=pipe, seed=42)
    assert w_one.metadata["adaptation"]["skipped_reason"] is not None
    assert w_one.metadata["adaptation"]["initial_val_loss"] is None


# ---------------------------------------------------------------------------
# 6. Serialization uncertainty preservation, determinism & 20-char smoke test
# ---------------------------------------------------------------------------


def test_serialization_preserves_uncertainty(tmp_path: Path) -> None:
    ref = _make_clean_colored_reference_batch(batch_size=2, num_patches=16, seed=71)
    w, m = encode(ref, preset="tiny", seed=42)

    w_npz = tmp_path / "writer.npz"
    w_json = tmp_path / "writer.json"
    m_npz = tmp_path / "material.npz"
    m_json = tmp_path / "material.json"

    w.save(w_npz)
    w.save(w_json)
    m.save(m_npz)
    m.save(m_json)

    w_from_npz = WriterPosterior.load(w_npz, as_torch=True)
    w_from_json = WriterPosterior.load(w_json, as_torch=True)
    m_from_npz = MaterialPosterior.load(m_npz, as_torch=True)
    m_from_json = MaterialPosterior.load(m_json, as_torch=True)

    assert w.equals(w_from_npz, atol=0.0)
    assert w.equals(w_from_json, atol=1e-6)
    assert m.equals(m_from_npz, atol=0.0)
    assert m.equals(m_from_json, atol=1e-6)

    # Explicitly confirm calibrated uncertainty fields are non-trivial and preserved.
    assert torch.equal(w.global_logvar, w_from_npz.global_logvar)
    assert torch.equal(w.gesture_logvar, w_from_npz.gesture_logvar)
    assert torch.equal(w.gesture_evidence, w_from_npz.gesture_evidence)
    assert float(w_from_npz.gesture_evidence.sum().item()) > 0.0


def test_deterministic_fixed_seed_execution() -> None:
    page, _ = _make_messy_photo(num_chars=20, ink_rgb=(18, 36, 148), seed=77)
    w1, m1 = encode(page, preset="tiny", seed=123)
    w2, m2 = encode(page, preset="tiny", seed=123)
    assert w1.equals(w2, atol=0.0)
    assert m1.equals(m2, atol=0.0)

    cfg = AdaptationConfig(budget_seconds=10.0, max_steps=10, eval_every=2, seed=123)
    a1 = adapt(page, w1, config=cfg, preset="tiny", seed=123)
    a2 = adapt(page, w2, config=cfg, preset="tiny", seed=123)
    # Strip wall-clock elapsed_seconds before comparing deterministic posterior tensors & metadata.
    a1_meta = dict(a1.metadata)
    a2_meta = dict(a2.metadata)
    a1_meta["adaptation"] = {k: v for k, v in a1_meta["adaptation"].items() if k != "elapsed_seconds"}
    a2_meta["adaptation"] = {k: v for k, v in a2_meta["adaptation"].items() if k != "elapsed_seconds"}
    a1.metadata = a1_meta
    a2.metadata = a2_meta
    assert a1.equals(a2, atol=0.0)


def test_20_char_messy_photo_enrollment_smoke(tmp_path: Path) -> None:
    """Vertical-slice smoke test: messy 20-char photo -> encode -> adapt -> serialize."""
    page, _ = _make_messy_photo(
        num_chars=20,
        ink_rgb=(18, 34, 152),
        add_ruling=True,
        add_shadow=True,
        add_printed=True,
        skew_deg=2.5,
        seed=88,
    )
    pipe = EnrollmentPipeline(preset="tiny")
    pipe.eval()

    ref = pipe.preprocess(page)
    n_valid = int(ref.valid.sum().item())
    n_lines = int(ref.line_valid.sum().item())
    assert 12 <= n_valid <= MAX_PATCHES, f"Expected ~20 patches, got {n_valid}"
    assert 2 <= n_lines <= MAX_LINES

    writer, material = encode(page, pipeline=pipe, seed=42)
    assert validate_writer_posterior(writer).passed
    assert float(writer.gesture_evidence.sum().item()) > 0.0
    assert float(writer.quality.item()) > 0.2
    # Blue ink dominates over red/green channels.
    assert float(material.ink_rgb_linear[0, 2].item()) > float(material.ink_rgb_linear[0, 0].item())
    assert material.dominant_pen_types[0] in tuple(PenType)
    assert PEN_TYPES[int(material.dominant_pen_types[0])] in PEN_TYPES

    adapted = adapt(page, writer, budget_seconds=3.0, pipeline=pipe, seed=42)
    assert isinstance(adapted, WriterPosterior)
    assert validate_writer_posterior(adapted).passed

    # Adapted posterior serializes cleanly to both JSON and NPZ.
    p_json = tmp_path / "adapted.json"
    p_npz = tmp_path / "adapted.npz"
    adapted.save(p_json)
    adapted.save(p_npz)
    assert adapted.equals(WriterPosterior.load(p_json, as_torch=True), atol=1e-6)
    assert adapted.equals(WriterPosterior.load(p_npz, as_torch=True), atol=0.0)


# ---------------------------------------------------------------------------
# 7. Wave-2: Global-Only Ablation, Gradient Checkpointing, E02/E05 Colab Trainer
# ---------------------------------------------------------------------------


def test_global_only_ablation_and_gradient_checkpointing() -> None:
    torch.manual_seed(91)
    ref = _make_clean_colored_reference_batch(batch_size=2, num_patches=8, seed=91)

    pipe_glob = EnrollmentPipeline(preset="tiny", global_only=True)
    pipe_glob.eval()
    with torch.no_grad():
        w_glob, _ = pipe_glob.encode(ref, seed=42)
    prior = pipe_glob.motor_dictionary.prior_posterior(batch_size=2)
    # In global-only ablation mode, gesture dictionary stays strictly at population prior.
    assert torch.equal(w_glob.gesture_mean, prior.gesture_mean)
    assert torch.equal(w_glob.gesture_logvar, prior.gesture_logvar)
    assert float(w_glob.gesture_evidence.abs().max().item()) == 0.0
    # Global posterior & quality are still actively updated from valid patches.
    assert not torch.equal(w_glob.global_mean, prior.global_mean)
    assert float(w_glob.quality.min().item()) > 0.0
    assert validate_writer_posterior(w_glob).passed

    # Gradient checkpointing produces identical forward outputs & finite gradients.
    torch.manual_seed(92)
    enc_base = ReferenceEncoder(preset="tiny", gradient_checkpointing=False)
    enc_ckpt = ReferenceEncoder(preset="tiny", gradient_checkpointing=True)
    enc_ckpt.load_state_dict(enc_base.state_dict())
    enc_base.train()
    enc_ckpt.train()

    w1 = enc_base(ref)
    w2 = enc_ckpt(ref)
    assert isinstance(w1, WriterPosterior) and isinstance(w2, WriterPosterior)
    assert w1.equals(w2, atol=1e-5)
    loss_ckpt = w2.global_mean.pow(2).mean() + w2.gesture_mean.pow(2).mean()
    loss_ckpt.backward()
    grads = [p.grad for p in enc_ckpt.parameters() if p.grad is not None]
    assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)


def test_colab_trainer_e02_e05_ablation_and_checkpoint_resume(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train_enrollment_colab.py"
    spec = importlib.util.spec_from_file_location("train_enrollment_colab", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["train_enrollment_colab"] = mod
    spec.loader.exec_module(mod)

    corpus = mod.build_smoke_corpus(
        num_train_writers=6, num_val_writers=2, num_test_writers=6, chars_per_writer=16, seed=42
    )
    corpus.assert_writer_disjoint()

    # Run 2 steps -> save checkpoint -> run 2 more steps vs resume from checkpoint.
    cfg_a = mod.EnrollmentTrainConfig(
        output_dir=str(tmp_path / "run_a"),
        preset="tiny",
        ablation_global_only=False,
        gradient_checkpointing=True,
        min_enroll_chars=6,
        max_enroll_chars=8,
        query_chars=4,
        num_workers=0,
        drop_segment_prob=0.5,
        drop_patch_prob=0.1,
        clutter_prob=0.8,
        batch_size=3,
        grad_accum_steps=1,
        max_steps=4,
        warmup_steps=1,
        use_bf16=False,
        device="cpu",
        seed=42,
        cf_tiles_per_step=2,
        cf_use_r2=False,
        cf_apply_camera=False,
        cf_samples_per_segment=6,
        n_bootstrap=40,
        smoke=True,
    )
    tr_full = mod.EnrollmentTrainer(cfg_a, corpus)
    tr_full.train_step()
    tr_full.train_step()
    ckpt_path = tr_full.save_checkpoint(tmp_path / "ckpt_step2.pt")
    m3_orig = tr_full.train_step()
    m4_orig = tr_full.train_step()

    tr_resumed = mod.EnrollmentTrainer(cfg_a, corpus)
    restored_step = tr_resumed.load_checkpoint(ckpt_path)
    assert restored_step == 2
    m3_res = tr_resumed.train_step()
    m4_res = tr_resumed.train_step()
    assert abs(m3_orig["total"] - m3_res["total"]) < 1e-5
    assert abs(m4_orig["total"] - m4_res["total"]) < 1e-5
    for k, v in tr_full.pipeline.state_dict().items():
        assert torch.allclose(v, tr_resumed.pipeline.state_dict()[k], atol=1e-5), f"Mismatch in {k}"

    # Verify E02 (writer-bootstrap 95% CI + zero-evidence prior) & E05 counterfactual evaluation.
    ev = mod.evaluate_e02_and_e05(
        tr_full.pipeline, tr_full.aux_heads, corpus.test_writers, config=cfg_a, device=torch.device("cpu")
    )
    assert ev["e02"]["num_writers"] == 6
    assert ev["e02"]["zero_evidence_prior_max_diff"] == 0.0
    assert len(ev["e02"]["eer"]["ci95"]) == 2
    assert ev["e02"]["eer"]["ci95"][0] <= ev["e02"]["eer"]["ci95"][1]
    assert ev["e05"]["num_cf_samples"] >= 2
    assert 0.0 <= ev["e05"]["pen_type_accuracy"] <= 1.0
    assert np.isfinite(ev["e05"]["cf_writer_sym_kl"])

    # Verify global-only ablation step zeroes gesture predictive loss cleanly.
    cfg_g = mod.EnrollmentTrainConfig(**{**cfg_a.__dict__, "ablation_global_only": True, "output_dir": str(tmp_path / "run_g")})
    tr_glob = mod.EnrollmentTrainer(cfg_g, corpus)
    mg = tr_glob.train_step()
    assert mg["l_gest"] == 0.0
    assert np.isfinite(mg["total"])
    assert "cross_material_clutter_eer" in ev["e05"]


# ---------------------------------------------------------------------------
# 8. U4: Directional Sobel/Gabor HF Branch, DropSegment & Clutter Counterfactuals
# ---------------------------------------------------------------------------


def test_u4_directional_hf_branch_budget_and_invariants() -> None:
    hf = DirectionalHighFreqBranch(out_dim=64)
    # Blank zero patch produces exact zero directional maps (zero-mean kernels).
    blank = torch.zeros(2, 1, PATCH_SIZE, PATCH_SIZE)
    raw_blank = hf.extract_raw_maps(blank)
    assert raw_blank.shape == (2, 10, PATCH_SIZE, PATCH_SIZE)
    assert float(raw_blank.abs().max().item()) == 0.0

    # Horizontal vs vertical strokes produce distinct Sobel/Gabor directional responses.
    horiz = torch.zeros(1, 1, PATCH_SIZE, PATCH_SIZE)
    horiz[:, :, 44:52, 16:80] = 1.0
    vert = torch.zeros(1, 1, PATCH_SIZE, PATCH_SIZE)
    vert[:, :, 16:80, 44:52] = 1.0
    m_h = hf.extract_raw_maps(horiz)
    m_v = hf.extract_raw_maps(vert)
    # Channel 1 is |gx| (vertical edges), Channel 2 is |gy| (horizontal edges).
    assert float(m_h[:, 2].sum().item()) > float(m_h[:, 1].sum().item()) * 2.0
    assert float(m_v[:, 1].sum().item()) > float(m_v[:, 2].sum().item()) * 2.0
    # Gabor orientation channels [4..9] differ strongly between 0° and 90°.
    assert not torch.allclose(m_h[:, 4:].mean(dim=(-2, -1)), m_v[:, 4:].mean(dim=(-2, -1)), atol=1e-3)

    # Full ReferenceEncoder budget stays strictly within 27-29M.
    enc_full = ReferenceEncoder(preset="full")
    n_params = enc_full.parameter_count()
    assert 27_000_000 <= n_params <= 29_000_000, f"Full budget out of 27-29M: {n_params:,}"


def test_u4_drop_segment_training_only_and_clutter_counterfactuals() -> None:
    import importlib.util
    import sys

    torch.manual_seed(123)
    ref = _make_clean_colored_reference_batch(batch_size=2, num_patches=10, seed=123)
    skel = ref.handwriting.clone()
    hw_out, occ_out, skel_out, val_out = apply_drop_segment(
        ref.handwriting,
        ref.occlusion,
        skel,
        ref.valid,
        drop_prob=1.0,
        max_blocks=3,
        patch_drop_prob=0.25,
    )
    assert val_out.any(dim=1).all(), "DropSegment must never drop all valid patches in an item!"
    assert float(hw_out.sum().item()) < float(ref.handwriting.sum().item())
    assert float(occ_out.max().item()) >= 0.70
    assert float(skel_out.min().item()) >= 0.0

    # DropSegment MUST be inactive during eval() -> exact determinism & zero-evidence prior intact.
    enc = ReferenceEncoder(preset="tiny", drop_segment_prob=0.9, drop_patch_prob=0.3)
    enc.eval()
    with torch.no_grad():
        w_e1 = enc(ref)
        w_e2 = enc(ref)
    assert isinstance(w_e1, WriterPosterior) and isinstance(w_e2, WriterPosterior)
    assert w_e1.equals(w_e2, atol=0.0)

    # Verify GPU-native clutter synthesis + DataLoader episode batch + Seg aux loss gradients.
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train_enrollment_colab.py"
    spec = importlib.util.spec_from_file_location("train_enrollment_colab_u4", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_enrollment_colab_u4"] = mod
    spec.loader.exec_module(mod)

    clean_tiles = torch.full((4, 3, PATCH_SIZE, PATCH_SIZE), 0.94)
    clean_tiles[:, :, 30:66, 44:52] = 0.08
    clut_rgb, r_mask, p_mask, s_occ = mod.synthesize_messy_homework_clutter_gpu(
        clean_tiles, clutter_prob=1.0, max_rot_deg=6.0
    )
    assert clut_rgb.shape == clean_tiles.shape
    assert torch.isfinite(clut_rgb).all()
    assert float(clut_rgb.min().item()) >= 0.0 and float(clut_rgb.max().item()) <= 1.0
    assert float((clut_rgb - clean_tiles).abs().mean().item()) > 0.01
    assert r_mask.shape == (4, 1, PATCH_SIZE, PATCH_SIZE)
    assert p_mask.shape == (4, 1, PATCH_SIZE, PATCH_SIZE)
    assert s_occ.shape == (4, 1, PATCH_SIZE, PATCH_SIZE)

    corpus = mod.build_smoke_corpus(num_train_writers=4, num_val_writers=2, num_test_writers=2, chars_per_writer=14, seed=7)
    ds = mod.WriterEpisodeDataset(corpus.train_writers, min_enroll_chars=4, max_enroll_chars=6, query_chars=4, seed=7)
    loader = torch.utils.data.DataLoader(ds, batch_size=2, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    ref_gpu = mod.gpu_compose_episode_batch(
        batch["en_masks"],
        batch["en_valid"],
        batch["en_box_xyxy"],
        batch["en_line_id"],
        batch["en_content_id"],
        batch["en_content_conf"],
        batch["en_line_features"],
        batch["en_line_valid"],
        clutter_prob=1.0,
        randomize_appearance=True,
    )
    assert ref_gpu.batch_size == 2 and ref_gpu.num_patches == 6
    assert torch.isfinite(ref_gpu.rgb).all() and torch.isfinite(ref_gpu.handwriting).all()


def test_bf16_nll_kl_and_motor_dictionary_no_catastrophic_cancellation() -> None:
    """Regression test for BF16 catastrophic cancellation in predictive NLL, TTA NLL, and KL."""
    import importlib.util
    import math
    import sys

    from openwriting.enrollment.adapt import _expected_evidence_nll
    from openwriting.enrollment.motor_dictionary import gaussian_kl_divergence

    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train_enrollment_colab.py"
    spec = importlib.util.spec_from_file_location("train_enrollment_colab_bf16", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_enrollment_colab_bf16"] = mod
    spec.loader.exec_module(mod)

    device = torch.device("cuda" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "cpu")
    b, m = 4, 32

    # Stress-test large identical mean magnitudes (|mu| = |y| = 50.0) & sharp logvar (-6.0)
    # under BF16 autocast: algebraic t1 + t2 + t3 would suffer massive negative cancellation!
    mu = torch.full((b, 96, 32), 50.0, device=device, dtype=torch.float32, requires_grad=True)
    lv = torch.full((b, 96, 32), -6.0, device=device, dtype=torch.float32, requires_grad=True)
    y = torch.full((b, m, 32), 50.0, device=device, dtype=torch.float32, requires_grad=True)
    obs_lv = torch.full((b, m, 32), -6.0, device=device, dtype=torch.float32, requires_grad=True)
    fam_p = torch.full((b, m, 96), 1.0 / 96.0, device=device, dtype=torch.float32)
    rel = torch.ones((b, m), device=device, dtype=torch.float32)
    val = torch.ones((b, m), device=device, dtype=torch.bool)
    pid = torch.arange(m, device=device, dtype=torch.int32).unsqueeze(0).expand(b, -1)

    w_post = WriterPosterior(
        global_mean=torch.zeros(b, 256, device=device),
        global_logvar=torch.zeros(b, 256, device=device),
        gesture_mean=mu,
        gesture_logvar=lv,
        gesture_evidence=torch.ones(b, 96, device=device),
        rhythm=torch.zeros(b, 32, device=device),
        constraint_style=torch.zeros(b, 32, device=device),
        quality=torch.ones(b, 1, device=device),
    )
    ev = GestureEvidence(
        family_prob=fam_p,
        mean=y,
        logvar=obs_lv,
        reliability=rel,
        patch_id=pid,
        valid=val,
    )

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16):
        nll = mod.compute_gesture_predictive_nll(w_post, ev)
        tta_nll = _expected_evidence_nll(w_post, ev)
        kl = gaussian_kl_divergence(mu, lv, mu.detach(), lv.detach(), reduce_dims=(-2, -1))
        dict_mod = MotorDictionary().to(device)
        post_md = dict_mod(ev)
        gid = mod.compute_gesture_dictionary_contrastive_loss(w_post, w_post)

    # Exact mathematical lower bound for post_lv=-4, obs_lv=-3 (diff_sq == 0 here!).
    expected_lower = 0.5 * math.log(max(0.05, math.exp(-4.0) + math.exp(-3.0)))
    assert nll.dtype == torch.float32
    assert torch.isfinite(nll)
    assert abs(float(nll.item()) - expected_lower) < 1e-4, f"Expected {expected_lower}, got {nll.item()}"
    assert tta_nll.dtype == torch.float32 and float(tta_nll.item()) >= 0.0
    assert kl.dtype == torch.float32 and float(kl.min().item()) >= 0.0 and float(kl.max().item()) < 1e-4
    assert post_md.gesture_mean.dtype == torch.float32
    assert torch.isfinite(post_md.gesture_mean).all() and torch.isfinite(post_md.gesture_logvar).all()
    assert torch.isfinite(gid) and float(gid.item()) >= 0.0

    # Gradients must be finite and non-exploding.
    (nll + tta_nll + gid).backward()
    assert mu.grad is not None and torch.isfinite(mu.grad).all()
    assert lv.grad is not None and torch.isfinite(lv.grad).all()
    assert y.grad is not None and torch.isfinite(y.grad).all()


# ---------------------------------------------------------------------------
# 9. Phase 2: Real-Photo Radical Merging, Border Rejection & Biometric Fusion
# ---------------------------------------------------------------------------


def test_phase2_chinese_radical_merging_and_border_shadow_rejection() -> None:
    """Verify border desk shadows don't hijack deskew and split Chinese radicals merge whole."""
    w, h = 760, 420
    # Softly shaded white A4 paper with dark desk strips on top & left frame edges.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    paper = 0.86 - 0.14 * np.exp(-(((xx / w - 0.65) ** 2 + (yy / h - 0.78) ** 2) / 0.18))
    img = np.stack([paper, paper * 0.99, paper * 0.97], axis=-1)
    img[:10, :, :] = 0.32  # dark desk edge along top
    img[:, :14, :] = 0.36  # dark desk edge along left

    pil = Image.fromarray((np.clip(img, 0.0, 1.0) * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(pil)
    ink = (30, 32, 36)

    # Draw 2 lines of 8 multi-radical Chinese-like glyphs (left-right + 3-vertical 川 + top-bottom)
    # plus 2 punctuation marks = 18 total symbols.
    for row in range(2):
        y0 = 130 + row * 68
        for col in range(8):
            x0 = 150 + col * 56
            if col % 3 == 0:
                # Left-right split radical (like 炉 / 烟 / 瀑 / 河): narrow left + right half
                draw.line([(x0 + 3, y0 + 2), (x0 + 5, y0 + 24)], fill=ink, width=2)
                draw.line([(x0 + 1, y0 + 10), (x0 + 8, y0 + 10)], fill=ink, width=2)
                draw.rectangle([x0 + 12, y0 + 3, x0 + 25, y0 + 24], outline=ink, width=2)
            elif col % 3 == 1:
                # 3 separate vertical strokes (like 川)
                draw.line([(x0 + 3, y0 + 3), (x0 + 2, y0 + 24)], fill=ink, width=2)
                draw.line([(x0 + 10, y0 + 4), (x0 + 10, y0 + 22)], fill=ink, width=2)
                draw.line([(x0 + 18, y0 + 2), (x0 + 18, y0 + 25)], fill=ink, width=2)
            else:
                # Top-bottom stacked components (like 香 / 紫 / 三 / 落)
                draw.line([(x0 + 2, y0 + 4), (x0 + 24, y0 + 4)], fill=ink, width=2)
                draw.line([(x0 + 4, y0 + 13), (x0 + 22, y0 + 13)], fill=ink, width=2)
                draw.line([(x0 + 1, y0 + 23), (x0 + 25, y0 + 23)], fill=ink, width=2)
        # Standalone small period at end of line
        draw.ellipse([150 + 8 * 56 + 4, y0 + 19, 150 + 8 * 56 + 11, y0 + 26], outline=ink, width=2)

    pil = pil.rotate(2.0, resample=Image.BILINEAR, fillcolor=(180, 180, 178))
    arr = np.asarray(pil, dtype=np.uint8)

    rgb = load_image_tensor(arr)
    _, skew_est = rectify_document(rgb, max_skew_deg=12.0)
    # Deskew must track the ~2 deg text line tilt, NOT jump to +/-12 deg from the dark border!
    assert abs(float(skew_est.item())) < 5.0, f"Border hijacked skew estimate: {skew_est.item()}"

    prep = ReferencePreprocessor(segmentation_mode="hybrid")
    prep.eval()
    ref = prep(arr)
    n_valid = int(ref.valid.sum().item())
    n_lines = int(ref.line_valid.sum().item())
    assert n_lines == 2, f"Expected exactly 2 lines (zero phantom border lines), got {n_lines}"
    # 16 multi-radical chars + 2 punctuation = 18 (allow 16..19; splitting radicals would give 30+!)
    assert 16 <= n_valid <= 19, f"Radicals were split or border leaked: got n_valid={n_valid}"
    valid_boxes = ref.box_xyxy[0, ref.valid[0]]
    assert float(valid_boxes[:, 1].min().item()) > 40.0, "Top dark border leaked into extracted boxes!"


def test_phase2_biometric_fusion_invariants_and_tta() -> None:
    """Verify calibrated geometric biometric measurement, material invariance, and TTA report."""
    from openwriting.enrollment import (
        BIOMETRIC_SLOT_OFFSET,
        extract_writer_biometrics,
    )

    def _make_slanted_batch(slant_deg: float, aspect: float = 1.0, spacing: float = 0.35) -> ReferenceBatch:
        b, n = 1, 10
        hw = np.zeros((b, n, 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        rgb = np.ones((b, n, 3, PATCH_SIZE, PATCH_SIZE), dtype=np.float32) * 0.94
        occ = np.zeros((b, n, 1, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        boxes = np.zeros((b, n, 4), dtype=np.float32)
        lids = np.zeros((b, n), dtype=np.int32)
        yy, xx = np.mgrid[0:PATCH_SIZE, 0:PATCH_SIZE].astype(np.float32)
        slope = np.tan(np.deg2rad(slant_deg))
        for pi in range(n):
            # Vertical stroke leaning right (+slant_deg) or left (-slant_deg)
            dist = np.abs((xx - 48.0) + slope * (yy - 48.0))
            mask = np.exp(-0.5 * (dist / 2.6) ** 2) * ((yy >= 16) & (yy <= 80))
            hw[0, pi, 0] = mask
            rgb[0, pi] = 0.94 * (1.0 - mask[None]) + 0.08 * mask[None]
            bh = 36.0
            bw = bh * aspect
            x0 = 40.0 + pi * bw * (1.0 + spacing)
            y0 = 80.0
            boxes[0, pi] = [x0, y0, x0 + bw, y0 + bh]
            lids[0, pi] = 0
        return ReferenceBatch(
            rgb=torch.from_numpy(rgb),
            handwriting=torch.from_numpy(hw),
            occlusion=torch.from_numpy(occ),
            valid=torch.ones(b, n, dtype=torch.bool),
            box_xyxy=torch.from_numpy(boxes),
            line_id=torch.from_numpy(lids),
            content_id=torch.full((b, n), -1, dtype=torch.int32),
            content_conf=torch.zeros(b, n, dtype=torch.float32),
            skeleton=None,
            line_features=torch.zeros(b, 1, LINE_FEATURE_DIM, dtype=torch.float32),
            line_valid=torch.ones(b, 1, dtype=torch.bool),
        )

    ref_right = _make_slanted_batch(+12.0, aspect=0.80, spacing=0.20)
    ref_left = _make_slanted_batch(-12.0, aspect=1.25, spacing=0.65)
    bio_r = extract_writer_biometrics(ref_right)
    bio_l = extract_writer_biometrics(ref_left)

    assert float(bio_r.slant_deg.item()) > 8.0, f"Expected positive right slant, got {bio_r.slant_deg.item()}"
    assert float(bio_l.slant_deg.item()) < -8.0, f"Expected negative left slant, got {bio_l.slant_deg.item()}"
    assert abs(float(bio_r.aspect_ratio.item()) - 0.80) < 0.05
    assert abs(float(bio_l.aspect_ratio.item()) - 1.25) < 0.05
    assert abs(float(bio_r.spacing_ratio.item()) - 0.20) < 0.05
    assert abs(float(bio_l.spacing_ratio.item()) - 0.65) < 0.05
    assert 0.015 <= float(bio_r.stroke_width_ratio.item()) <= 0.25
    assert float(bio_r.neatness_index.item()) > 0.7

    # Material invariance: drastically altering RGB MUST NOT touch WriterPosterior or biometrics!
    ref_recolored = ReferenceBatch(
        rgb=(1.0 - ref_right.rgb).clamp(0.0, 1.0),
        handwriting=ref_right.handwriting,
        occlusion=ref_right.occlusion,
        valid=ref_right.valid,
        box_xyxy=ref_right.box_xyxy,
        line_id=ref_right.line_id,
        content_id=ref_right.content_id,
        content_conf=ref_right.content_conf,
        skeleton=ref_right.skeleton,
        line_features=ref_right.line_features,
        line_valid=ref_right.line_valid,
    )
    pipe = EnrollmentPipeline(preset="tiny")
    pipe.eval()
    with torch.no_grad():
        w1, m1 = pipe.encode(ref_right, seed=42)
        w2, m2 = pipe.encode(ref_recolored, seed=42)
    assert w1.equals(w2, atol=0.0)
    assert "biometrics" in w1.metadata and w1.metadata["biometrics"] == w2.metadata["biometrics"]
    assert "biometrics" in m1.metadata and "ink_chromaticity" in m1.metadata["biometrics"]
    assert not torch.allclose(m1.ink_rgb_linear, m2.ink_rgb_linear, atol=1e-2)
    # Biometric tail slots [:, 24:32] differ cleanly between right-slanted narrow vs left-slanted wide!
    with torch.no_grad():
        w_left, _ = pipe.encode(ref_left, seed=42)
    assert float(w1.rhythm[0, BIOMETRIC_SLOT_OFFSET].item()) > 0.4
    assert float(w_left.rhythm[0, BIOMETRIC_SLOT_OFFSET].item()) < -0.4

    # Real-photo TTA upgrade preserves biometrics and populates before/after loss diagnostics.
    w_ad, rep, _ = pipe.adapt(
        ref_right,
        w1,
        budget_seconds=3.0,
        config=AdaptationConfig(budget_seconds=3.0, max_steps=16, eval_every=4, verbose=False),
        return_details=True,
    )
    assert isinstance(w_ad, WriterPosterior)
    assert "biometrics" in w_ad.metadata
    assert rep.initial_train_loss is not None and rep.final_train_loss is not None
    assert rep.val_loss_delta is not None
    assert validate_writer_posterior(w_ad).passed


# ---------------------------------------------------------------------------
# 10. Phase 3: Closed-Loop Analysis-by-Synthesis TTA & <50KB .owprofile.pt
# ---------------------------------------------------------------------------


def test_phase3_closed_loop_tta_real_photo_and_owprofile_roundtrip(tmp_path: Path) -> None:
    """Verify closed-loop TTA (generator -> R0 -> frozen encoder), biometric preservation, and <50KB profile."""
    from openwriting.enrollment import (
        BIOMETRIC_SLOT_OFFSET,
        adapt_writer_closed_loop,
        load_profile,
        save_profile,
    )
    from openwriting.models.hybrid import MotorHybridModel
    from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
    from openwriting.models.motorflow import MotorFlowModel

    torch.manual_seed(123)
    use_cuda = False
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info()
            use_cuda = free_b > 1_500_000_000
        except Exception:
            use_cuda = False
    device = torch.device("cuda" if use_cuda else "cpu")

    # Use user's real smartphone handwriting photo when available on disk; clean fallback otherwise.
    real_photo = Path(
        "/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/"
        ".user_uploaded/media_1797225641189_5732341a.jpg"
    )
    if real_photo.exists():
        ref_input: object = real_photo
    else:
        ref_input, _ = _make_messy_photo(num_chars=24, ink_rgb=(24, 28, 34), seed=123)

    pipe = EnrollmentPipeline(preset="tiny", device=device)
    pipe.eval()
    enc_orig_weights = {k: v.detach().clone() for k, v in pipe.state_dict().items()}

    with torch.no_grad():
        w0, m0 = pipe.encode(ref_input, seed=42)
    assert validate_writer_posterior(w0).passed
    assert "biometrics" in w0.metadata

    # 1. Closed-loop TTA with real MotorFieldModel("tiny") on user's real photo
    mf = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).to(device)
    mf.eval()
    mf_orig_weights = {k: v.detach().clone() for k, v in mf.state_dict().items()}

    cfg = AdaptationConfig(
        budget_seconds=15.0,
        max_steps=12,
        eval_every=3,
        seed=42,
        probe_text="日照香炉飞流",
        r0_tile_px=40,
        r0_samples_per_segment=6,
        closed_loop_lr=0.12,
        closed_loop_kl_weight=0.002,
        max_kl_budget=25.0,
        verbose=False,
    )
    w_mf, rep_mf, _ = pipe.adapt(
        ref_input,
        w0,
        budget_seconds=15.0,
        generator=mf,
        config=cfg,
        return_details=True,
    )
    assert isinstance(w_mf, WriterPosterior)
    assert rep_mf.mode == "closed_loop"
    assert rep_mf.steps_run > 0
    assert rep_mf.elapsed_seconds <= 15.5
    assert rep_mf.initial_val_loss is not None and rep_mf.best_val_loss is not None
    assert rep_mf.val_initial_cosine is not None and rep_mf.val_best_cosine is not None
    assert rep_mf.accepted is True
    assert rep_mf.best_val_loss < rep_mf.initial_val_loss
    assert rep_mf.val_best_cosine >= rep_mf.val_initial_cosine
    assert 0.0 < rep_mf.final_kl <= cfg.max_kl_budget
    assert validate_writer_posterior(w_mf).passed

    # Exact bitwise preservation of calibrated biometric slots [:, 24:32], logvars, and metadata!
    assert torch.equal(w_mf.rhythm[:, BIOMETRIC_SLOT_OFFSET:], w0.rhythm[:, BIOMETRIC_SLOT_OFFSET:])
    assert torch.equal(
        w_mf.constraint_style[:, BIOMETRIC_SLOT_OFFSET:],
        w0.constraint_style[:, BIOMETRIC_SLOT_OFFSET:],
    )
    assert torch.equal(w_mf.global_logvar, w0.global_logvar)
    assert torch.equal(w_mf.gesture_logvar, w0.gesture_logvar)
    assert w_mf.metadata["biometrics"] == w0.metadata["biometrics"]

    # Generator AND enrollment pipeline weights MUST remain bitwise frozen!
    for name, orig_t in mf_orig_weights.items():
        assert torch.equal(mf.state_dict()[name], orig_t), f"Generator weight mutated: {name}"
    for name, orig_t in enc_orig_weights.items():
        assert torch.equal(pipe.state_dict()[name], orig_t), f"Enrollment weight mutated: {name}"

    # 2. Verify MotorFlowModel("tiny") (with non-zero post-training DiT weights) & MotorHybridModel("tiny")
    # both run closed-loop TTA, improve held-out loss, and strictly freeze generator & biometric slots!
    ref_batch = pipe.preprocess(ref_input)
    mflow = MotorFlowModel.from_preset("tiny").to(device)
    with torch.no_grad():
        # FlowDiT uses DiT AdaLN-Zero init (x_out & adaln_mod[-1] == 0 before step 1);
        # simulate a trained FlowDiT checkpoint with small non-zero output/modulation weights.
        for blk in mflow.flow_dit.blocks:
            blk.adaln_mod[-1].weight.normal_(0.0, 0.05)
        mflow.flow_dit.final_adaln[-1].weight.normal_(0.0, 0.05)
        mflow.flow_dit.x_out.weight.normal_(0.0, 0.05)
        if hasattr(mflow, "biometric_bridge"):
            mflow.biometric_bridge.mlp[-1].weight.normal_(0.0, 0.05)
    mflow.eval()
    mflow_orig = {k: v.detach().clone() for k, v in mflow.state_dict().items()}
    cfg_fast = AdaptationConfig(
        budget_seconds=10.0,
        max_steps=8,
        eval_every=2,
        seed=42,
        probe_text="日照香炉",
        r0_tile_px=32,
        r0_samples_per_segment=6,
        closed_loop_ode_steps=2,
        closed_loop_lr=0.12,
        closed_loop_kl_weight=0.002,
    )
    w_flow, rep_flow, _ = adapt_writer_closed_loop(
        ref_batch,
        w0,
        mflow,
        enrollment_pipeline=pipe,
        config=cfg_fast,
        return_details=True,
    )
    assert isinstance(w_flow, WriterPosterior)
    assert rep_flow.mode == "closed_loop" and rep_flow.steps_run > 0
    assert rep_flow.accepted is True
    assert rep_flow.best_val_loss is not None and rep_flow.initial_val_loss is not None
    assert rep_flow.best_val_loss < rep_flow.initial_val_loss
    assert torch.equal(w_flow.rhythm[:, BIOMETRIC_SLOT_OFFSET:], w0.rhythm[:, BIOMETRIC_SLOT_OFFSET:])
    assert torch.equal(
        w_flow.constraint_style[:, BIOMETRIC_SLOT_OFFSET:], w0.constraint_style[:, BIOMETRIC_SLOT_OFFSET:]
    )
    for name, orig_t in mflow_orig.items():
        assert torch.equal(mflow.state_dict()[name], orig_t)

    mhyb = MotorHybridModel.from_preset("tiny").to(device)
    mhyb.eval()
    mhyb_orig = {k: v.detach().clone() for k, v in mhyb.state_dict().items()}
    w_hyb, rep_hyb, _ = adapt_writer_closed_loop(
        ref_batch,
        w0,
        mhyb,
        enrollment_pipeline=pipe,
        config=cfg_fast,
        return_details=True,
    )
    assert isinstance(w_hyb, WriterPosterior)
    assert rep_hyb.mode == "closed_loop" and rep_hyb.steps_run > 0
    assert rep_hyb.accepted is True
    assert rep_hyb.best_val_loss is not None and rep_hyb.initial_val_loss is not None
    assert rep_hyb.best_val_loss < rep_hyb.initial_val_loss
    assert torch.equal(w_hyb.rhythm[:, BIOMETRIC_SLOT_OFFSET:], w0.rhythm[:, BIOMETRIC_SLOT_OFFSET:])
    for name, orig_t in mhyb_orig.items():
        assert torch.equal(mhyb.state_dict()[name], orig_t)

    # 3. Compact <50 KB .owprofile.pt save/load round-trip (both pipeline methods & top-level helpers)
    prof_path = tmp_path / "user_personal.owprofile.pt"
    saved = pipe.save_profile(prof_path, w_mf, m0, extra_metadata={"owner": "test_user"})
    assert saved.exists()
    size_bytes = saved.stat().st_size
    assert size_bytes < 50_000, f"Profile exceeded 50 KB budget: {size_bytes} bytes"

    w_loaded, m_loaded = pipe.load_profile(saved)
    assert m_loaded is not None
    assert w_mf.equals(w_loaded, atol=0.0)
    assert m0.equals(m_loaded, atol=0.0)
    assert w_loaded.metadata["biometrics"] == w_mf.metadata["biometrics"]
    assert w_loaded.metadata["adaptation"]["mode"] == "closed_loop"

    prof_path2 = tmp_path / "writer_only.owprofile.pt"
    save_profile(prof_path2, w_mf)
    assert prof_path2.stat().st_size < 50_000
    w_only, m_none = load_profile(prof_path2, device=device)
    assert m_none is None
    assert w_mf.equals(w_only, atol=0.0)


def test_phase4_upload_sufficiency_forecaster_monotonic_and_calibration(tmp_path: Path) -> None:
    """Verify Phase 4 upload-sufficiency forecaster: zero-prior, strict monotonicity, blur, multi-photo & calibration."""
    import json
    from PIL import Image, ImageFilter

    from openwriting.enrollment import (
        PENMANSHIP_CATEGORIES,
        UploadSufficiencyReport,
        evaluate_upload_sufficiency,
        fit_sufficiency_calibration,
    )

    torch.manual_seed(77)
    pipe = EnrollmentPipeline(preset="tiny", segmentation_mode="classical")
    pipe.eval()

    # 1. Zero-evidence ReferenceBatch returns exact zero coverage, zero ΔH, and grade D.
    ref_zero = _make_clean_colored_reference_batch(batch_size=1, num_patches=0, seed=77)
    with torch.no_grad():
        w_zero, _ = pipe.encode(ref_zero, seed=42)
    rep_zero = evaluate_upload_sufficiency(ref_zero, w_zero, motor_dictionary=pipe.motor_dictionary)
    assert rep_zero.n_valid_chars == 0
    assert rep_zero.n_lines == 0
    assert rep_zero.primitive_coverage_pct == 0.0
    assert rep_zero.entropy_reduction_bits == 0.0
    assert rep_zero.image_quality_score == 0.0
    assert rep_zero.confidence_grade == "D"
    assert set(rep_zero.category_coverage.keys()) == set(PENMANSHIP_CATEGORIES)
    assert all(v == 0.0 for v in rep_zero.category_coverage.values())
    assert len(rep_zero.missing_categories) == 6
    assert len(rep_zero.recommendations_zh) >= 1

    # 2. Real-photo (or messy-photo fallback) N = 5 < 10 < 20 < 32 strict monotonicity sweep.
    real_photo = Path(
        "/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/"
        ".user_uploaded/media_1797225641189_5732341a.jpg"
    )
    if real_photo.exists():
        img = Image.open(real_photo).convert("RGB")
    else:
        img, _ = _make_messy_photo(num_chars=32, ink_rgb=(20, 24, 30), seed=77)

    ref_full = pipe.preprocess(img)
    valid_idx = torch.nonzero(ref_full.valid[0], as_tuple=False).squeeze(-1)
    assert int(valid_idx.numel()) >= 24

    budgets = [5, 10, 20, min(32, int(valid_idx.numel()))]
    reports = []
    for n_sub in budgets:
        sub_valid = torch.zeros_like(ref_full.valid)
        sub_valid[0, valid_idx[:n_sub]] = True
        sub_ref = ReferenceBatch(
            rgb=ref_full.rgb,
            handwriting=ref_full.handwriting,
            occlusion=ref_full.occlusion,
            valid=sub_valid,
            box_xyxy=ref_full.box_xyxy,
            line_id=ref_full.line_id,
            content_id=ref_full.content_id,
            content_conf=ref_full.content_conf,
            skeleton=ref_full.skeleton,
            line_features=ref_full.line_features,
            line_valid=ref_full.line_valid,
        )
        rep = pipe.assess_sufficiency(sub_ref)
        reports.append(rep)
        assert rep.n_valid_chars == n_sub
        assert 0.0 <= rep.primitive_coverage_pct <= 100.0
        assert 0.0 <= rep.image_quality_score <= 100.0
        assert rep.expected_similarity_low_pct < rep.expected_similarity_high_pct
        assert rep.confidence_grade in ("A", "B+", "B", "C", "D")
        assert set(rep.category_coverage.keys()) == set(PENMANSHIP_CATEGORIES)
        assert all(0.0 <= v <= 1.0 for v in rep.category_coverage.values())
        assert len(rep.recommendations_zh) >= 1

    # Strict monotonicity across N = 5 < 10 < 20 < 32:
    for r_lo, r_hi in zip(reports[:-1], reports[1:]):
        assert r_hi.primitive_coverage_pct > r_lo.primitive_coverage_pct, (
            f"primitive_coverage did not strictly rise: {r_lo.primitive_coverage_pct} -> {r_hi.primitive_coverage_pct}"
        )
        assert r_hi.expected_similarity_low_pct > r_lo.expected_similarity_low_pct
        assert r_hi.expected_similarity_high_pct > r_lo.expected_similarity_high_pct
        assert r_hi.entropy_reduction_bits >= r_lo.entropy_reduction_bits

    # JSON serialization round-trip preserves exact fields & Chinese recommendations.
    rep_last = reports[-1]
    rt_json = UploadSufficiencyReport.from_dict(json.loads(rep_last.to_json()))
    assert rt_json == rep_last

    # 3. Optical image quality sensitivity: heavily blurred photo scores strictly lower than crisp photo.
    rep_sharp = pipe.assess_sufficiency(img)
    rep_blur = pipe.assess_sufficiency(img.filter(ImageFilter.GaussianBlur(radius=3.5)))
    assert rep_blur.image_quality_score < rep_sharp.image_quality_score - 10.0

    # 4. Multi-photo sequence upload merges valid chars & raises expected similarity over single half-crop.
    w_img, h_img = img.size
    crop_left = img.crop((0, 0, w_img // 2, h_img))
    crop_right = img.crop((w_img // 2, 0, w_img, h_img))
    rep_one = pipe.assess_sufficiency(crop_left)
    rep_two = pipe.assess_sufficiency([crop_left, crop_right])
    assert rep_two.n_valid_chars > rep_one.n_valid_chars
    assert rep_two.expected_similarity_low_pct > rep_one.expected_similarity_low_pct

    # 5. Monotonic calibration fitting + JSON reload (`fit_sufficiency_calibration`).
    calib_samples = [
        {"n_valid_chars": 5, "primitive_coverage_pct": 25.0, "image_quality_score": 78.0, "entropy_reduction_bits": 10.0, "similarity_pct": 58.0},
        {"n_valid_chars": 10, "primitive_coverage_pct": 42.0, "image_quality_score": 80.0, "entropy_reduction_bits": 30.0, "similarity_pct": 68.5},
        {"n_valid_chars": 20, "primitive_coverage_pct": 60.0, "image_quality_score": 82.0, "entropy_reduction_bits": 80.0, "similarity_pct": 78.0},
        {"n_valid_chars": 32, "primitive_coverage_pct": 72.0, "image_quality_score": 84.0, "entropy_reduction_bits": 140.0, "similarity_pct": 84.0},
        {"n_valid_chars": 50, "primitive_coverage_pct": 86.0, "image_quality_score": 88.0, "entropy_reduction_bits": 280.0, "similarity_pct": 90.5},
        {"n_valid_chars": 64, "primitive_coverage_pct": 93.0, "image_quality_score": 90.0, "entropy_reduction_bits": 420.0, "similarity_pct": 93.5},
    ]
    calib_file = tmp_path / "sufficiency_calib.json"
    fitted = fit_sufficiency_calibration(calib_samples, calib_file)
    assert calib_file.exists()
    assert all(float(v) >= 0.0 for v in fitted["weights"].values())
    assert fitted["fit_metrics"]["spearman_rho"] >= 0.95

    rep_cal_5 = pipe.assess_sufficiency(
        ReferenceBatch(
            rgb=ref_full.rgb,
            handwriting=ref_full.handwriting,
            occlusion=ref_full.occlusion,
            valid=torch.nn.functional.one_hot(valid_idx[:5], num_classes=ref_full.valid.shape[1]).any(dim=0, keepdim=True),
            box_xyxy=ref_full.box_xyxy,
            line_id=ref_full.line_id,
            content_id=ref_full.content_id,
            content_conf=ref_full.content_conf,
            skeleton=ref_full.skeleton,
            line_features=ref_full.line_features,
            line_valid=ref_full.line_valid,
        ),
        calibration_path=calib_file,
    )
    rep_cal_full = pipe.assess_sufficiency(ref_full, calibration_path=calib_file)
    assert rep_cal_full.calibration_source == "fitted_6_samples"
    assert rep_cal_full.expected_similarity_low_pct > rep_cal_5.expected_similarity_low_pct
    assert rep_cal_full.expected_similarity_high_pct > rep_cal_5.expected_similarity_high_pct






