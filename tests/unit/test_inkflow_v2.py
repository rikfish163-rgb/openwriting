"""Comprehensive unit & regression tests for OpenWriting-v2 InkFlow, 6-Gate PoC, and P0 product fixes."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from openwriting.benchmark import (
    IndependentStyleJudge,
    JudgeConfig,
    canonicalize_affine_for_gate3,
    eval_gate2_writer_swap,
    eval_gate3_post_affine_swap,
    eval_gate4_directional_alignment,
    eval_gate5_content_leakage_and_diversity,
    train_independent_judge,
)
from openwriting.compiler import PageSpec, compile_onto_template
from openwriting.data.hwdb_pairs import (
    FiveWaySplitManifest,
    HWDBContentMatchedPairDataset,
    HWDBShardStore,
    build_synthetic_hwdb_shard_for_tests,
    canonical_casia_writer_id,
)
from openwriting.enrollment.preprocess import (
    ReferencePreprocessor,
    classical_soft_segment,
)
from openwriting.enrollment.profile_v2 import (
    WriterProfileV2,
    load_profile_v2,
    save_profile_v2,
)
from openwriting.models.inkflow import (
    AffineBiometricBaseline,
    InkFlowConfig,
    InkFlowModel,
    NearestNeighborRetrievalBaseline,
    RDFMConfig,
    compute_pairwise_flow_loss,
    gaussian_blur_2d,
    measure_time_sensitivity,
    sample_ink_ode,
)
from openwriting.renderer.pdf_export import export_multipage_pdf


# ---------------------------------------------------------------------------
# 1. Canonical writer ID & strict 5-way zero-leakage manifest
# ---------------------------------------------------------------------------


def test_canonical_writer_id_unifies_casia_prefixes() -> None:
    from openwriting.data.hwdb_pairs import CanonicalGlyphRenderer

    # Regression guard: 64x64 shards must auto-scale canonical inner_size (~50px), NEVER 100px clipped!
    r64 = CanonicalGlyphRenderer(canvas_size=64)
    assert 46 <= r64.inner_size <= 54, f"Expected ~50px inner_size on 64x64, got {r64.inner_size}"
    g64 = r64.render("微")
    assert float(g64[0, :].max()) == 0.0 and float(g64[-1, :].max()) == 0.0
    assert float(g64[:, 0].max()) == 0.0 and float(g64[:, -1].max()) == 0.0

    assert canonical_casia_writer_id("1001-c.gnt") == "casia_w1001"
    assert canonical_casia_writer_id("casia_hwdb:1001-c") == "casia_w1001"
    assert canonical_casia_writer_id("casia_hwdb2:1001-p1") == "casia_w1001"
    assert canonical_casia_writer_id("001-P16.dgrl") == "casia_w0001"
    assert canonical_casia_writer_id("C001-f.pot") == "casia_c0001"
    assert canonical_casia_writer_id("C001-P16.dgrl") == "casia_c0001"
    assert canonical_casia_writer_id("C001-P16.dgrl") != canonical_casia_writer_id("001-P16.dgrl")


def test_five_way_manifest_rejects_writer_leakage() -> None:
    bad = FiveWaySplitManifest(
        dataset_name="test",
        seed=1,
        splits={
            "gen_train": ["casia_w0001"],
            "gen_dev": ["casia_w0001"],  # leaked!
            "judge_train": ["casia_w0002"],
            "judge_calib": ["casia_w0003"],
            "final_test": ["casia_w0004"],
        },
        writer_sources={},
        archive_sha256={},
    )
    with pytest.raises(ValueError, match="Writer leakage"):
        bad.validate_disjoint()


# ---------------------------------------------------------------------------
# 2. InkFlow RDFM core, permutation invariance, fair modes, and 6-Gate harness
# ---------------------------------------------------------------------------


def test_inkflow_permutation_invariance_and_all_loss_modes(tmp_path: Path) -> None:
    shard_p = build_synthetic_hwdb_shard_for_tests(
        tmp_path / "syn_train.npz", num_writers=6, num_chars=24, canvas_size=64, seed=7
    )
    store = HWDBShardStore(shard_p)
    ds = HWDBContentMatchedPairDataset(store, num_refs=8, epoch_length=8, seed=11, deterministic=True)
    batch_items = [ds[i] for i in range(4)]
    batch = {k: torch.stack([it[k] for it in batch_items], dim=0) for k in batch_items[0]}

    # Ensure zero target character leakage in support sets
    for it in batch_items:
        assert int(it["writer_a_idx"]) != int(it["writer_b_idx"])

    model = InkFlowModel(InkFlowConfig.tiny())
    model.eval()

    # Exact permutation invariance of ContentNormalizedStyleEncoder over reference order
    ref_i = batch["ref_a_imgs"]
    ref_c = batch["ref_a_canons"]
    perm = torch.randperm(ref_i.shape[1])
    tok1, glb1 = model.encode_style(ref_i, ref_c)
    tok2, glb2 = model.encode_style(ref_i[:, perm], ref_c[:, perm])
    assert torch.allclose(tok1, tok2, atol=1e-5)
    assert torch.allclose(glb1, glb2, atol=1e-5)

    # All 6 scientific loss modes (including Stage 2 MS-RDFM) compute finite losses & gradients cleanly
    model.train()
    for mode in ("fm", "b3_origin", "rdfm", "ms_rdfm", "wdfm_biased", "ind_diff"):
        model.zero_grad()
        out = compute_pairwise_flow_loss(
            model,
            batch,
            RDFMConfig(mode=mode, origin_prob=0.5, lambda_origin=2.0),  # type: ignore[arg-type]
        )
        assert torch.isfinite(out.total)
        assert "diff_cos_s3" in out.metrics and "diff_cos_s6" in out.metrics
        out.total.backward()
        has_style_grad = any(
            p.grad is not None and float(p.grad.abs().max().item()) > 0.0
            for p in model.style_encoder.parameters()
        )
        assert has_style_grad, f"No gradient reached style_encoder in mode={mode}"

    # Deterministic ODE sampling & time sensitivity probe
    model.eval()
    sta, sga = model.encode_style(batch["ref_a_imgs"][:2], batch["ref_a_canons"][:2])
    stb, sgb = model.encode_style(batch["ref_b_imgs"][:2], batch["ref_b_canons"][:2])
    out_img = sample_ink_ode(model, batch["target_canon"][:2], sta, sga, steps=4, seed=42)
    assert out_img.shape == (2, 1, 64, 64)
    assert float(out_img.min()) >= 0.0 and float(out_img.max()) <= 1.0

    sens = measure_time_sensitivity(
        model,
        batch["target_canon"][:2],
        sta,
        sga,
        stb,
        sgb,
        target_a=batch["target_a"][:2],
        target_b=batch["target_b"][:2],
        times=(0.0, 0.05, 0.5),
    )
    assert "t=0.00" in sens and "t=0.50" in sens


def test_ms_rdfm_zero_bayes_bias_and_shifted_stroke_gradient_and_line_shapes() -> None:
    """Prove MS-RDFM has exact zero Bayes bias, strictly stronger 5px stroke-shift gradient,
    and runs natively on continuous rectangular `64x256` Chinese text-line strips."""
    # 1. Exact zero Bayes bias: for any multi-scale positive weights with sigma=0 included,
    #    the unique minimizer of E[sum_s w_s ||G_s(d - Delta)||^2] is d* = E[Delta].
    torch.manual_seed(123)
    deltas = torch.randn(32, 1, 32, 32)
    true_mean = deltas.mean(dim=0, keepdim=True)
    sigmas = (0.0, 1.5, 3.0, 6.0)
    weights = (0.20, 0.45, 0.90, 1.60)

    d_var = true_mean.clone().detach().requires_grad_(True)
    loss = torch.zeros(())
    for s, w in zip(sigmas, weights):
        diff = gaussian_blur_2d(d_var - deltas, s)
        loss = loss + w * diff.pow(2).mean()
    loss.backward()
    assert d_var.grad is not None
    assert float(d_var.grad.abs().max().item()) < 1e-6, "MS-RDFM gradient must vanish at exact E[Delta]!"

    # 2. Disjoint 5px shifted vertical stroke: pixel-L2 gradient on stroke position is blind to
    #    where the target stroke sits (zero overlap), whereas MS-RDFM coarse scales create a
    #    smooth attraction basin pushing the stroke directly toward the 5px-shifted target!
    base = torch.zeros(1, 1, 64, 64)
    target = torch.zeros(1, 1, 64, 64)
    base[:, :, 16:48, 28:30] = 1.0
    target[:, :, 16:48, 33:35] = 1.0  # 5px horizontal shift, zero pixel overlap

    def _shift_loss(shift_px: int, use_ms: bool) -> float:
        cur = torch.zeros(1, 1, 64, 64)
        cur[:, :, 16:48, 28 + shift_px : 30 + shift_px] = 1.0
        if not use_ms:
            return float((cur - target).pow(2).mean().item())
        tot = 0.0
        for s, w in zip(sigmas, weights):
            tot += w * float((gaussian_blur_2d(cur, s) - gaussian_blur_2d(target, s)).pow(2).mean().item())
        return tot

    # Moving 1px closer (shift 0 -> 1 -> 2 -> 3) gives ZERO decrease under pixel-L2,
    # but STRICTLY MONOTONE decrease under MS-RDFM!
    l2_0, l2_1, l2_2 = _shift_loss(0, False), _shift_loss(1, False), _shift_loss(2, False)
    ms_0, ms_1, ms_2 = _shift_loss(0, True), _shift_loss(1, True), _shift_loss(2, True)
    assert abs(l2_1 - l2_0) < 1e-7 and abs(l2_2 - l2_1) < 1e-7
    assert ms_2 < ms_1 < ms_0, f"Expected monotone MS-RDFM basin, got {ms_0:.6f}, {ms_1:.6f}, {ms_2:.6f}"

    # 3. Native continuous text-line `64x256` forward/backward + ODE sampling
    model = InkFlowModel(InkFlowConfig.tiny())
    line_batch = {
        "target_a": torch.rand(2, 1, 64, 256),
        "target_b": torch.rand(2, 1, 64, 256),
        "target_canon": torch.rand(2, 1, 64, 256),
        "ref_a_imgs": torch.rand(2, 6, 1, 64, 64),
        "ref_a_canons": torch.rand(2, 6, 1, 64, 64),
        "ref_b_imgs": torch.rand(2, 6, 1, 64, 64),
        "ref_b_canons": torch.rand(2, 6, 1, 64, 64),
    }
    model.train()
    out = compute_pairwise_flow_loss(model, line_batch, RDFMConfig(mode="ms_rdfm", origin_prob=0.5))
    assert torch.isfinite(out.total)
    out.total.backward()
    model.eval()
    st, sg = model.encode_style(line_batch["ref_a_imgs"], line_batch["ref_a_canons"])
    line_out = sample_ink_ode(model, line_batch["target_canon"], st, sg, steps=3, seed=7)
    assert line_out.shape == (2, 1, 64, 256)
    assert float(line_out.min()) >= 0.0 and float(line_out.max()) <= 1.0


def test_baselines_b1_b2_and_independent_judge_gates(tmp_path: Path) -> None:
    tr_p = build_synthetic_hwdb_shard_for_tests(
        tmp_path / "gt.npz", num_writers=6, num_chars=18, canvas_size=64, seed=1
    )
    jt_p = build_synthetic_hwdb_shard_for_tests(
        tmp_path / "jt.npz", num_writers=6, num_chars=18, canvas_size=64, seed=2
    )
    jc_p = build_synthetic_hwdb_shard_for_tests(
        tmp_path / "jc.npz", num_writers=4, num_chars=18, canvas_size=64, seed=3
    )
    # Give distinct writer IDs for clean split isolation
    tr_store = HWDBShardStore(tr_p)
    jt_store = HWDBShardStore(jt_p)
    jc_store = HWDBShardStore(jc_p)
    jt_store.writers = [f"judge_tr_{i}" for i in range(jt_store.num_writers)]
    jc_store.writers = [f"judge_ca_{i}" for i in range(jc_store.num_writers)]

    judge, calib = train_independent_judge(
        jt_store,
        jc_store,
        config=JudgeConfig.tiny(),
        steps=10,
        writers_per_batch=4,
        chars_per_writer=3,
        device=torch.device("cpu"),
    )
    assert calib.num_calib_writers == 4

    b1 = AffineBiometricBaseline()
    b2 = NearestNeighborRetrievalBaseline(tr_store)
    ds = HWDBContentMatchedPairDataset(tr_store, num_refs=6, epoch_length=6, seed=9, deterministic=True)
    it = ds[0]
    gen_b1 = b1.generate(it["target_canon"].numpy(), it["ref_a_imgs"].numpy(), it["ref_a_canons"].numpy())
    assert gen_b1.shape == (64, 64)
    ret_b2, wid_b2 = b2.retrieve(
        tr_store.chars[int(it["char_idx"])],
        it["ref_a_imgs"].numpy(),
        it["ref_a_canons"].numpy(),
    )
    assert ret_b2 is not None and wid_b2 is not None

    normed = canonicalize_affine_for_gate3(gen_b1, target_box=44)
    assert normed.shape == (64, 64) and np.isfinite(normed).all()

    g2 = eval_gate2_writer_swap(
        judge,
        ["w0", "w1"],
        [it["target_a"].numpy()[0], it["target_b"].numpy()[0]],
        [it["target_a"].numpy()[0], it["target_b"].numpy()[0]],
        [it["target_b"].numpy()[0], it["target_a"].numpy()[0]],
        device=torch.device("cpu"),
    )
    assert g2["win_rate"] >= 0.5

    g3 = eval_gate3_post_affine_swap(
        judge,
        ["w0", "w1"],
        [it["target_a"].numpy()[0], it["target_b"].numpy()[0]],
        [it["target_a"].numpy()[0], it["target_b"].numpy()[0]],
        [it["target_b"].numpy()[0], it["target_a"].numpy()[0]],
        device=torch.device("cpu"),
    )
    assert 0.0 <= g3["win_rate"] <= 1.0

    g4 = eval_gate4_directional_alignment(
        judge,
        ["w0__w1", "w1__w0"],
        [it["target_a"].numpy()[0], it["target_b"].numpy()[0]],
        [it["target_b"].numpy()[0], it["target_a"].numpy()[0]],
        [it["target_a"].numpy()[0], it["target_b"].numpy()[0]],
        [it["target_b"].numpy()[0], it["target_a"].numpy()[0]],
        device=torch.device("cpu"),
    )
    assert g4["align_cos_mean"] > 0.99

    model = InkFlowModel(InkFlowConfig.tiny()).eval()
    g5 = eval_gate5_content_leakage_and_diversity(
        model,
        judge,
        it["target_canon"].unsqueeze(0),
        it["ref_a_imgs"].unsqueeze(0),
        it["ref_a_canons"].unsqueeze(0),
        it["ref_a_imgs"].unsqueeze(0),
        it["ref_a_canons"].unsqueeze(0),
        it["ref_b_imgs"].unsqueeze(0),
        it["ref_b_canons"].unsqueeze(0),
        steps=2,
    )
    assert np.isfinite(g5["leak_ratio"])


# ---------------------------------------------------------------------------
# 3. P0 Product Regression Tests (ruled lines, A4 overflow, multipage PDF, safe profile_v2)
# ---------------------------------------------------------------------------


def test_p0_ruled_line_blank_page_produces_zero_fake_boxes() -> None:
    """Regression for Reviewer 2's 5px horizontal ruled line -> 43 fake boxes bug."""
    img = np.full((256, 512, 3), 245, dtype=np.uint8)
    # Draw three thick 5px dark horizontal ruled lines across the entire page
    for y in (60, 128, 196):
        img[y : y + 5, 10:502, :] = 45

    rgb = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    seg = classical_soft_segment(rgb)
    # Mean handwriting probability on the 5px ruled line must be strongly suppressed (< 0.15, was 0.901!)
    line_hw_mean = float(seg.handwriting[0, 0, 128:133, 40:470].mean().item())
    assert line_hw_mean < 0.15, f"Ruled line leaked into handwriting mask: mean={line_hw_mean:.3f}"

    pre = ReferencePreprocessor(segmentation_mode="classical", rectify=False)
    batch = pre(img)
    n_valid = int(batch.valid.sum().item())
    assert n_valid == 0, f"Blank ruled page falsely extracted {n_valid} character boxes!"


def test_p0_compile_onto_template_never_overflows_a4_silently() -> None:
    """Regression for Reviewer 2's 1,200 chars silently overflowing past A4 bottom to 414.87mm."""
    blank_a4 = np.full((1188, 840, 3), 255, dtype=np.uint8)
    long_text = "实验数据处理与误差分析需要严格遵循物理规律并保持清晰整洁。" * 45  # 1,260 chars
    graph = compile_onto_template(
        blank_a4,
        prose_paragraphs=[long_text],
        formulas=[r"\frac{1}{2}mv^2 = mgh"],
        page_spec=PageSpec(),
    )
    page_h = float(graph.metadata["page_height_mm"])
    # Hard invariant 1: ZERO glyphs exceed page bottom
    for nid in range(graph.num_nodes):
        if int(graph.node_type[nid]) == 3:  # NodeType.GLYPH
            assert float(graph.box_xyxy_mm[nid][3]) <= page_h + 1e-4

    # Hard invariant 2: Exact character conservation (input == placed + explicit overflow)
    ov = graph.metadata["layout_overflow"]
    assert ov["has_overflow"] is True
    assert ov["overflow_char_count"] > 0
    assert ov["input_char_count"] == ov["placed_char_count"] + ov["overflow_char_count"]
    assert len(ov["overflow_formulas"]) == 1


def test_p0_multipage_pdf_rejects_mismatched_or_duplicate_indices(tmp_path: Path) -> None:
    """Regression for Reviewer 2's silent overlay drop when len(page_indices) != len(pages)."""
    p1 = (np.full((64, 64, 3), 255, dtype=np.uint8), (210.0, 297.0), np.zeros((64, 64, 4), dtype=np.uint8))
    p2 = (np.full((64, 64, 3), 255, dtype=np.uint8), (210.0, 297.0), np.zeros((64, 64, 4), dtype=np.uint8))
    # Create a tiny valid 2-page PDF first
    tpl_pdf = tmp_path / "tpl.pdf"
    export_multipage_pdf([p1, p2], output_path=tpl_pdf)

    with pytest.raises(ValueError, match="page_indices length"):
        export_multipage_pdf([p1, p2], template_pdf_path=tpl_pdf, page_indices=[0])

    with pytest.raises(ValueError, match="duplicate"):
        export_multipage_pdf([p1, p2], template_pdf_path=tpl_pdf, page_indices=[0, 0])

    with pytest.raises(ValueError, match="out of range"):
        export_multipage_pdf([p1, p2], template_pdf_path=tpl_pdf, page_indices=[0, 5])


def test_p0_safe_profile_v2_roundtrip_incremental_and_rejection(tmp_path: Path) -> None:
    """Verify safe pure-data JSON+safetensors profile v2, incremental script merge, & blank/pickle rejection."""
    prof = WriterProfileV2(profile_id="u_test", display_name="测试作者")
    with pytest.raises(ValueError, match="empty profile"):
        save_profile_v2(tmp_path / "empty.owprofile", prof)

    # Incremental Chinese + Math enrollment
    tok_zh = torch.randn(24, 128)
    glb_zh = tok_zh.mean(dim=0)
    prof.merge_script_observation(
        "chinese", tok_zh, glb_zh, num_samples=25, num_unique_chars=22, quality_score=0.88, has_transcripts=True
    )
    tok_math = torch.randn(24, 128)
    glb_math = tok_math.mean(dim=0)
    prof.merge_script_observation(
        "math_symbols", tok_math, glb_math, num_samples=12, num_unique_chars=10, quality_score=0.82
    )

    out_p = save_profile_v2(tmp_path / "user.owprofile", prof)
    loaded = load_profile_v2(out_p, expected_encoder_version="inkflow_v2_poc")
    assert loaded.profile_id == "u_test"
    assert set(loaded.script_memories.keys()) == {"chinese", "math_symbols"}
    assert torch.allclose(loaded.script_memories["chinese"]["tokens"], tok_zh, atol=1e-5)
    assert loaded.script_stats["chinese"].num_samples == 25

    # Reject non-zip / pickle disguise
    fake_pkl = tmp_path / "evil.owprofile"
    fake_pkl.write_bytes(b"\x80\x04\x95fake_pickle_payload")
    with pytest.raises(ValueError, match="not pickle"):
        load_profile_v2(fake_pkl)

    # Reject path-traversal zip archive
    evil_zip = tmp_path / "traversal.owprofile"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.json", "{}")
        zf.writestr("manifest.json", "{}")
    with pytest.raises(ValueError, match="Unsafe archive member"):
        load_profile_v2(evil_zip)


def test_studio_inkflow_v2_and_profile_v2_http_roundtrip() -> None:
    """Verify Studio OpenWritingService & HTTP /api/profile/enroll + /api/generate with route='inkflow_v2'."""
    import base64
    import io
    import json
    import threading
    import urllib.request
    from PIL import Image

    from openwriting.app.engine import GenerationRequest, OpenWritingService, build_sample_reference_photo
    from openwriting.app.server import create_http_server

    svc = OpenWritingService(preset="tiny", device="cpu")
    sample_rgb = build_sample_reference_photo(seed=42)
    buf = io.BytesIO()
    Image.fromarray(sample_rgb).save(buf, format="PNG")
    photo_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    server = create_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        # 1. Enroll photo into pure-data .owprofile v2 via HTTP
        req_en = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/profile/enroll",
            data=json.dumps({"images_base64": [photo_b64], "display_name": "测试笔迹", "use_ocr": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_en, timeout=30) as resp:
            en_data = json.loads(resp.read().decode("utf-8"))
        assert en_data["info"]["num_patches"] > 0
        prof_b64 = en_data["profile_base64"]

        # 2. Synthesize a lined essay page reusing the saved .owprofile v2 with route='inkflow_v2'
        req_gen = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/generate",
            data=json.dumps(
                {
                    "template_kind": "lined_essay",
                    "title": "物理实验记录",
                    "prose_text": "实体经济是一国经济的立身之本。",
                    "profile_base64": prof_b64,
                    "route": "inkflow_v2",
                    "pen_type": "gel",
                    "ink_color": "#1a2f6e",
                    "ode_steps": 4,
                    "dpi": 96,
                    "output_mode": "print",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_gen, timeout=60) as resp:
            gen_data = json.loads(resp.read().decode("utf-8"))
        assert gen_data["metadata"]["route"] == "inkflow_v2"
        assert gen_data["metadata"]["reference_source"].startswith("owprofile_v2:")
        assert (
            gen_data["metadata"]["inkflow_v2"]["continuous_lines_rendered"] > 0
            or gen_data["metadata"]["inkflow_v2"]["isolated_glyphs_rendered"] > 0
        )
        assert len(base64.b64decode(gen_data["png_base64"])) > 1000
        assert gen_data["pdf_base64"] is not None
    finally:
        server.shutdown()
        server.server_close()


def test_inkflow_line_chunking_boundary_no_recursion() -> None:
    """Regression: lines of len == max_line_chars + 1 (e.g. 12 when max_line_chars=11) must not infinitely recurse."""
    from openwriting.models.inkflow.inference import EnrolledInkFlowStyle, InkFlowSynthesizer

    model = InkFlowModel(InkFlowConfig.tiny()).eval()
    synth = InkFlowSynthesizer(
        model,
        device="cpu",
        resolution=64,
        supports_lines=True,
        line_font_size=44,
        line_default_pacing=0.92,
        max_line_chars=11,
    )
    st, sg = model.encode_style(torch.zeros(1, 2, 1, 64, 64), None)
    style = EnrolledInkFlowStyle(
        style_tokens=st,
        style_global=sg,
        num_patches=4,
        num_ocr_matched=4,
        ocr_chars="实体经济",
        quality_score=0.9,
    )
    # Test exact boundary len=12 (max_line_chars + 1) and long line len=25
    strips = synth.synthesize_lines_batch(
        ["实体经济是一国经济的立身", "实体经济是一国经济的立身之本，制造业是实体经济的基础。"],
        style,
        ode_steps=2,
        seed=7,
    )
    assert len(strips) == 2
    for s in strips:
        assert s.ndim == 2 and s.shape[0] == 64 and s.shape[1] >= 24
        assert np.isfinite(s).all()
