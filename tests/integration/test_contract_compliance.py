"""Integration contract-compliance, independent biometric verifier, and leakage-guard tests.

Verifies:
1. Frozen Contract v1.0 serialization round-trip (JSON & NPZ) for MotorIR,
   DocumentGraph, WriterPosterior (preserving uncertainty), MaterialPosterior.
2. Independent 25-45M three-branch WriterVerifier architecture, parameter budget,
   padding invariance, Sub-center ArcFace, and calibrated PLDA LLR scoring.
3. Frozen 10K-scalable biometric benchmark metrics (EER, TAR@FAR, Rank-1/5/10,
   B-cubed open-set clustering, ECE, C_llr).
4. Zero-leakage split auditing (writer/document/text/session disjointness) &
   synthetic-composition provenance enforcement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from openwriting.benchmark import (
    SplitRecord,
    audit_split_disjointness,
    baseline_and_spacing_autocorrelation,
    build_split_freeze_manifest,
    character_error_rate,
    compute_bcubed_clustering,
    compute_calibration_ece,
    compute_cer,
    compute_eer,
    compute_identification_ranks,
    compute_streaming_10k_biometrics,
    compute_tar_at_far,
    formula_exact_match,
    numeric_exact_match,
    open_set_llr_clustering,
    plot_anchor_error,
    repeated_character_diversity,
    run_e03_structural_fidelity,
    table_cell_assignment_accuracy,
    verify_split_freeze_manifest,
)
from openwriting.contracts import (
    DocumentGraph,
    HAS_TORCH,
    MaterialPosterior,
    MotorIR,
    Observation,
    Operation,
    WriterPosterior,
    make_sample_document_graph,
    make_sample_material_posterior,
    make_sample_motor_ir,
    make_sample_writer_posterior,
    validate,
)
from openwriting.verification.provenance import (
    ProvenanceLedger,
    ProvenanceRecord,
    verify_genuine_only,
)


def test_contract_v1_serialization_roundtrip_100_percent(tmp_path: Path) -> None:
    """Gate #1: 100% lossless JSON & NPZ serialization round-trip across all Contract v1.0 types."""
    graph = make_sample_document_graph(seed=42, include_correction=True)
    motor_ir = make_sample_motor_ir(graph, seed=42)
    writer = make_sample_writer_posterior(batch_size=2, as_torch=False, seed=42)
    material = make_sample_material_posterior(batch_size=2, as_torch=False, seed=42)

    # DocumentGraph JSON + NPZ
    g_json = tmp_path / "graph.json"
    g_npz = tmp_path / "graph.npz"
    graph.save_json(g_json)
    graph.save_npz(g_npz)
    assert graph.equals(DocumentGraph.load_json(g_json), atol=1e-6)
    assert graph.equals(DocumentGraph.load_npz(g_npz), atol=0.0)

    # MotorIR JSON + NPZ
    m_json = tmp_path / "motor.json"
    m_npz = tmp_path / "motor.npz"
    motor_ir.save_json(m_json)
    motor_ir.save_npz(m_npz)
    assert motor_ir.equals(MotorIR.load_json(m_json), atol=1e-6)
    assert motor_ir.equals(MotorIR.load_npz(m_npz), atol=0.0)

    # WriterPosterior JSON + NPZ preserving uncertainty (logvar & gesture_evidence)
    w_json = tmp_path / "writer.json"
    w_npz = tmp_path / "writer.npz"
    writer.save_json(w_json)
    writer.save_npz(w_npz)
    assert writer.equals(WriterPosterior.load_json(w_json, as_torch=False), atol=1e-6)
    assert writer.equals(WriterPosterior.load_npz(w_npz, as_torch=False), atol=0.0)

    # MaterialPosterior JSON + NPZ
    mat_json = tmp_path / "material.json"
    mat_npz = tmp_path / "material.npz"
    material.save_json(mat_json)
    material.save_npz(mat_npz)
    assert material.equals(MaterialPosterior.load_json(mat_json, as_torch=False), atol=1e-6)
    assert material.equals(MaterialPosterior.load_npz(mat_npz, as_torch=False), atol=0.0)


def test_contract_fixtures_pass_all_structural_and_benchmark_metrics() -> None:
    """Fixture DocumentGraph + MotorIR pass all 9 contract invariants and E03 benchmark gates."""
    graph = make_sample_document_graph(seed=42, include_correction=True)
    motor_ir = make_sample_motor_ir(graph, seed=42)

    report = validate(graph, motor_ir)
    assert report.passed, report.summary()

    e03 = run_e03_structural_fidelity(graph, motor_ir)
    assert e03.passed, f"E03 failed on valid fixtures: {e03.failures}"

    tbl = table_cell_assignment_accuracy(graph, motor_ir)
    assert tbl.passed and tbl.accuracy == 1.0

    plt = plot_anchor_error(graph, motor_ir)
    assert plt.passed and plt.max_error_tick <= 0.05

    auto = baseline_and_spacing_autocorrelation(graph, motor_ir)
    assert auto.num_lines >= 1


def test_leakage_guard_four_axes_and_provenance_hygiene(tmp_path: Path) -> None:
    """Leakage guard catches writer, document, text, session overlap & synthetic-composed contamination."""
    clean_records = [
        SplitRecord.from_raw_text(
            sample_id=f"{sp}_{i}",
            split=sp,
            writer_id=f"writer_{sp}_{i}",
            document_id=f"doc_{sp}_{i}",
            text=f"实验记录 {sp} 样本 {i} 距离 {i}.25 m",
            session_id=f"sess_{sp}_{i}",
            source_provenance="genuine_single_writer",
        )
        for sp in ("train", "val", "hidden_test")
        for i in range(6)
    ]

    rep = audit_split_disjointness(clean_records)
    assert rep.passed, rep.to_dict()

    # Freeze manifest save/load & drift detection
    manifest = build_split_freeze_manifest("openwriting_eval_v1", clean_records)
    mpath = tmp_path / "split_freeze.json"
    manifest.save(mpath)
    loaded = manifest.load(mpath)
    ok, errs = verify_split_freeze_manifest(loaded, clean_records)
    assert ok and not errs

    # Mutating one record triggers freeze manifest failure
    mutated = list(clean_records[:-1]) + [
        SplitRecord.from_raw_text(
            sample_id="hidden_test_5",
            split="hidden_test",
            writer_id="writer_hidden_test_999",
            document_id="doc_hidden_test_5",
            text="altered",
            session_id="sess_hidden_test_5",
        )
    ]
    ok_mut, errs_mut = verify_split_freeze_manifest(loaded, mutated)
    assert not ok_mut and len(errs_mut) >= 1

    # Leakage across all 4 axes + synthetic_composed in hidden_test MUST fail
    leaky = list(clean_records) + [
        SplitRecord.from_raw_text(
            sample_id="leaky_sample",
            split="hidden_test",
            writer_id="writer_train_0",
            document_id="doc_train_0",
            text="实验记录 train 样本 0 距离 0.25 m",
            session_id="sess_train_0",
            source_provenance="synthetic_composed",
        )
    ]
    rep_leak = audit_split_disjointness(leaky)
    assert not rep_leak.passed
    assert rep_leak.writer_overlaps
    assert rep_leak.document_overlaps
    assert rep_leak.text_overlaps
    assert rep_leak.session_overlaps
    assert rep_leak.provenance_violations

    # Provenance ledger tamper check & genuine-only filter
    ledger = ProvenanceLedger(
        [
            ProvenanceRecord(sample_id="g1", source_provenance="casia_olhwdb_genuine", writer_id="w1"),
            ProvenanceRecord(sample_id="s1", source_provenance="synthetic_composed", writer_id="w1"),
        ]
    )
    lpath = tmp_path / "provenance.json"
    ledger.save(lpath)
    reloaded = ProvenanceLedger.load(lpath, verify_digest=True)
    assert len(reloaded) == 2
    ok_gen, viols = verify_genuine_only(reloaded.records)
    assert not ok_gen and len(viols) == 1


def test_10k_scalable_biometric_metrics_and_calibration() -> None:
    """Biometric metrics scale cleanly to 10K writers with exact EER/TAR@FAR/Rank-k/B-cubed/ECE."""
    rng = np.random.default_rng(123)
    n_gallery = 10_000
    dim = 64
    gallery = rng.normal(size=(n_gallery, dim)).astype(np.float32)
    gallery /= np.linalg.norm(gallery, axis=-1, keepdims=True)
    queries = gallery[:200] + (0.20 / np.sqrt(dim)) * rng.normal(size=(200, dim)).astype(np.float32)
    queries /= np.linalg.norm(queries, axis=-1, keepdims=True)

    ranks = compute_identification_ranks(
        query_labels=np.arange(200),
        gallery_labels=np.arange(n_gallery),
        query_embeddings=queries,
        gallery_embeddings=gallery,
        ranks=(1, 5, 10),
        chunk_size=128,
    )
    assert ranks["Rank-1"] > 0.99
    assert ranks["Rank-10"] == 1.0

    pos = rng.normal(loc=4.5, scale=1.0, size=1000)
    neg = rng.normal(loc=-4.5, scale=1.0, size=10_000)
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(1000), np.zeros(10_000)])

    eer = compute_eer(scores, labels)
    tars = compute_tar_at_far(scores, labels)
    cal = compute_calibration_ece(scores, labels)
    assert eer.eer < 0.005
    assert tars["TAR@FAR=0.001"] > 0.85
    assert cal.c_llr < 0.1 and cal.ece < 0.1

    true_w = np.repeat(np.arange(12), 4)
    llr_mat = np.where(true_w[:, None] == true_w[None, :], 5.0, -5.0) + rng.normal(
        0.0, 0.4, size=(48, 48)
    )
    pred_w = open_set_llr_clustering(llr_mat, threshold=0.0)
    bc = compute_bcubed_clustering(true_w, pred_w)
    assert bc.f1 > 0.98

    assert character_error_rate("匀加速直线运动", "匀加速直线运动") == 0.0
    assert compute_cer(["1.25", "0.50"], ["1.25", "0.50"]) == 0.0
    assert numeric_exact_match(["1.25", "0.50"], ["1.25", "0.50"]).passed
    assert formula_exact_match([r"v = \frac{\Delta x}{\Delta t}"], [r"v=\frac{\Delta x}{\Delta t}"]).exact_match_rate == 1.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for independent WriterVerifier tests")
def test_independent_writer_verifier_budget_padding_and_plda_llr() -> None:
    """Verify independent 25-45M three-branch WriterVerifier, Sub-center ArcFace, and PLDA LLR."""
    import torch

    from openwriting.verification import (
        PLDACalibratedLLRScorer,
        SubCenterArcFace,
        VerifierConfig,
        WriterVerifier,
        build_verifier_inputs_from_motor_ir,
    )

    # 1. Verify full model parameter budget strictly in [25M, 45M]
    full_verifier = WriterVerifier(VerifierConfig.from_preset("full"))
    n_params = full_verifier.count_parameters()
    assert 25_000_000 <= n_params <= 45_000_000, f"Params {n_params:,} outside 25M-45M"

    # 2. Verify tiny preset forward pass, branch outputs, and zero padding leakage
    tiny = WriterVerifier(VerifierConfig.from_preset("tiny")).eval()
    g = torch.Generator().manual_seed(7)
    imgs = torch.rand((2, 6, 3, 96, 96), generator=g)
    mask = torch.tensor(
        [[True, True, True, False, False, False], [True, True, False, False, False, False]]
    )
    with torch.no_grad():
        out1 = tiny(imgs, patch_mask=mask, return_branches=True)
        imgs_corrupt = imgs.clone()
        imgs_corrupt[0, 3:] = 0.0
        imgs_corrupt[1, 2:] = 1.0
        out2 = tiny(imgs_corrupt, patch_mask=mask, return_branches=True)

    assert out1["embedding"].shape == (2, 128)
    assert torch.allclose(out1["embedding"], out2["embedding"], atol=1e-5)

    # 3. Verify MotorIR -> Verifier input adapter
    graph = make_sample_document_graph(seed=42)
    ir = make_sample_motor_ir(graph, seed=42)
    patches, pmask, rhythm, rmask = build_verifier_inputs_from_motor_ir(ir)
    with torch.no_grad():
        emb_ir = tiny(patches, rhythm, patch_mask=pmask, rhythm_mask=rmask)
    assert emb_ir.shape == (1, 128) and bool(torch.isfinite(emb_ir).all().item())

    # 4. Sub-center ArcFace head
    arcface = SubCenterArcFace(embed_dim=128, num_classes=16, num_subcenters=3)
    logits = arcface(out1["embedding"], torch.tensor([1, 5]))
    assert logits.shape == (2, 16) and bool(torch.isfinite(logits).all().item())

    # 5. Calibrated PLDA LLR scorer
    rng = np.random.default_rng(99)
    centers = rng.normal(size=(15, 48))
    embs, wids = [], []
    for w in range(15):
        for _ in range(5):
            embs.append(centers[w] + 0.25 * rng.normal(size=48))
            wids.append(f"w{w}")
    embs_arr = np.stack(embs)
    scorer = PLDACalibratedLLRScorer(latent_dim=24).fit_plda(embs_arr, wids)
    raw = scorer.raw_score_matrix(embs_arr, embs_arr)
    same = [raw[i, j] for i in range(len(wids)) for j in range(i + 1, len(wids)) if wids[i] == wids[j]]
    diff = [raw[i, j] for i in range(len(wids)) for j in range(i + 1, len(wids)) if wids[i] != wids[j]]
    scorer.fit_calibration(np.array(same + diff), np.array([1] * len(same) + [0] * len(diff)))

    res_same = scorer.score_pair(embs_arr[0], embs_arr[1])
    res_diff = scorer.score_pair(embs_arr[0], embs_arr[6])
    assert res_same.llr > 1.0 and res_diff.llr < -1.0
    assert res_same.posterior_same_prob > 0.7 and res_diff.posterior_same_prob < 0.3

    # Round-trip scorer state_dict
    scorer2 = PLDACalibratedLLRScorer.from_state_dict(scorer.state_dict())
    assert abs(scorer2.score_pair(embs_arr[0], embs_arr[1]).llr - res_same.llr) < 1e-9


def test_w3_w4_streaming_10k_biometrics_49995000_pairs() -> None:
    """Verify exact 10,000-writer streaming W3/W4 stress benchmark (49,995,000 impostor pairs)."""
    rng = np.random.default_rng(2026)
    n_writers = 10_000
    dim = 64
    centers = rng.normal(size=(n_writers, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    noise_scale = 0.22 / np.sqrt(dim)
    en = centers + noise_scale * rng.normal(size=(n_writers, dim)).astype(np.float32)
    pr = centers + noise_scale * rng.normal(size=(n_writers, dim)).astype(np.float32)
    en /= np.linalg.norm(en, axis=-1, keepdims=True)
    pr /= np.linalg.norm(pr, axis=-1, keepdims=True)

    res = compute_streaming_10k_biometrics(
        en,
        pr,
        num_real_writers=200,
        cohort_provenance="hybrid_stress_test_real_plus_biomechanical_synthetic",
        chunk_size=512,
    )
    assert res.num_total_writers == 10_000
    assert res.num_real_writers == 200
    assert res.num_synthetic_stress_writers == 9_800
    assert res.num_impostor_pairs == 49_995_000
    assert res.closed_set_ranks["Rank-1"] > 0.99
    assert res.closed_set_ranks["Rank-10"] == 1.0
    assert res.eer < 0.005
    assert res.tar_at_far["TAR@FAR=0.0001"] > 0.95
    assert res.open_set_dir_at_far["DIR@FAR=0.01"] > 0.95
    assert res.cohort_provenance == "hybrid_stress_test_real_plus_biomechanical_synthetic"


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for Wave-3 U5 verifier tests")
def test_wave3_u5_margin_warmup_supcon_gpu_aug_and_delta_car(tmp_path: Path) -> None:
    """Verify Wave-3 U5 components: ArcFace margin warmup, SupConLoss, GPU counterfactual aug, and ΔCAR."""
    import importlib.util
    import torch
    import torch.nn.functional as F

    from openwriting.verification import SubCenterArcFace, SupConLoss

    # 1. ArcFace margin warmup (m=0.0 -> scaled cosine; m=0.30 -> reduced target logit)
    torch.manual_seed(11)
    head = SubCenterArcFace(embed_dim=32, num_classes=8, num_subcenters=3, scale=20.0, margin=0.0)
    emb = F.normalize(torch.randn(4, 32), dim=-1)
    labels = torch.tensor([0, 2, 5, 7])
    logits_m0 = head(emb, labels)
    # With m=0.0, target logit equals inference logit (no angular penalty)
    logits_infer = head(emb, None)
    assert torch.allclose(logits_m0, logits_infer, atol=1e-5)

    head.set_margin(0.30)
    logits_m30 = head(emb, labels)
    assert float(logits_m30[torch.arange(4), labels].mean()) < float(logits_m0[torch.arange(4), labels].mean())

    # 2. SupConLoss: aligned same-writer pairs yield strictly lower loss than orthogonal/opposite pairs
    supcon = SupConLoss(temperature=0.10)
    e_raw = torch.randn(4, 32, requires_grad=True)
    e_base = F.normalize(e_raw, dim=-1)
    e_aligned = torch.cat([e_base, F.normalize(e_base.detach() + 0.05 * torch.randn(4, 32), dim=-1)], dim=0)
    e_opp = torch.cat([e_base, -e_base.detach()], dim=0)
    y_pair = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    loss_aligned = supcon(e_aligned, y_pair)
    loss_opp = supcon(e_opp, y_pair)
    assert torch.isfinite(loss_aligned) and float(loss_aligned) > 0.0
    assert float(loss_aligned) < float(loss_opp)
    loss_aligned.backward()
    assert e_raw.grad is not None and bool(torch.isfinite(e_raw.grad).all())

    # 3. GPUCounterfactualAugmentor (clean_black_gel vs adversarial_pencil_ballpoint_grid)
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    train_spec = importlib.util.spec_from_file_location(
        "train_verifier_colab_mod", repo_root / "scripts" / "train_verifier_colab.py"
    )
    assert train_spec is not None and train_spec.loader is not None
    train_mod = importlib.util.module_from_spec(train_spec)
    sys.modules[train_spec.name] = train_mod
    train_spec.loader.exec_module(train_mod)

    aug = train_mod.GPUCounterfactualAugmentor()
    patches = torch.full((2, 4, 96, 96), 255, dtype=torch.uint8)
    patches[:, :, 40:56, 20:76] = 20  # bold dark horizontal bar
    for mode in ("clean_black_gel", "adversarial_pencil_ballpoint_grid", "random_counterfactual", "clean_neutral"):
        out = aug(patches, mode=mode, seed=42)
        assert out.shape == (2, 4, 3, 96, 96)
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    gel_out = aug(patches, mode="clean_black_gel", seed=42)
    adv_out = aug(patches, mode="adversarial_pencil_ballpoint_grid", seed=42)
    # Adversarial pencil/ballpoint on shadowed grid paper must visibly diverge from clean black gel on white paper
    assert float((gel_out - adv_out).abs().mean()) > 0.04

    # 4. ΔCAR helper & honest unavailable ceiling reporting in eval_three_routes_colab.py
    eval_spec = importlib.util.spec_from_file_location(
        "eval_three_routes_colab_mod", repo_root / "scripts" / "eval_three_routes_colab.py"
    )
    assert eval_spec is not None and eval_spec.loader is not None
    eval_mod = importlib.util.module_from_spec(eval_spec)
    sys.modules[eval_spec.name] = eval_mod
    eval_spec.loader.exec_module(eval_mod)

    dc = eval_mod.compute_delta_car(route_cer=0.12, human_cer=0.08)
    assert abs(dc["route_car"] - 0.88) < 1e-9
    assert abs(dc["real_human_car"] - 0.92) < 1e-9
    assert abs(dc["delta_car"] - (-0.04)) < 1e-9
    assert abs(dc["delta_cer"] - 0.04) < 1e-9

    dc_none = eval_mod.compute_delta_car(route_cer=None, human_cer=0.08)
    assert dc_none["route_car"] is None and dc_none["delta_car"] is None

    # FakeOCR test for evaluate_real_human_ocr_ceiling on NESTED subdirectory (matches data/*.parquet layout!)
    from PIL import Image

    ref_dir = tmp_path / "real_lines"
    nested_dir = ref_dir / "data"
    nested_dir.mkdir(parents=True)
    Image.new("RGB", (64, 24), (245, 245, 245)).save(nested_dir / "line_01.png")
    (nested_dir / "line_01.txt").write_text("物理实验报告", encoding="utf-8")

    class _MockOCR:
        available = True
        backend_name = "mock_ocr"

        def recognize_text(self, image_uint8: np.ndarray) -> str:
            return "物理实验报"  # 1 deletion out of 6 chars -> CER = 1/6

    ceil_res = eval_mod.evaluate_real_human_ocr_ceiling(_MockOCR(), ref_dir, max_lines=8)
    assert ceil_res["status"] == "ok"
    assert ceil_res["num_lines"] == 1
    assert abs(ceil_res["real_human_cer"] - (1.0 / 6.0)) < 1e-5
    assert abs(ceil_res["real_human_car"] - (5.0 / 6.0)) < 1e-5

    # Also test recursive Parquet discovery under data/test-00000.parquet if pyarrow is installed
    try:
        import io as _io
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        pq_dir = tmp_path / "hwdb2_pq"
        (pq_dir / "data").mkdir(parents=True)
        buf = _io.BytesIO()
        Image.new("RGB", (96, 28), (250, 250, 250)).save(buf, format="PNG")
        tbl = pa.table({"image": [{"bytes": buf.getvalue()}], "text": ["物理实验报告"]})
        pq.write_table(tbl, pq_dir / "data" / "test-00000-of-00001.parquet")
        pq_res = eval_mod.evaluate_real_human_ocr_ceiling(_MockOCR(), pq_dir, max_lines=8)
        assert pq_res["status"] == "ok"
        assert pq_res["provenance"] == "real_casia_hwdb2_parquet"
        assert pq_res["num_lines"] == 1
        assert abs(pq_res["real_human_car"] - (5.0 / 6.0)) < 1e-5
    except ImportError:
        pass

    # 5. Per-line 300 DPI tight-crop OCR evaluator on DocumentGraph + MotorIR + CJK font discovery
    from openwriting.compiler import compile_physics_lab_report

    g_line = compile_physics_lab_report()
    ir_line = make_sample_motor_ir(g_line, seed=42)
    mat_line = make_sample_material_posterior(batch_size=1, as_torch=True, seed=42)

    class _EchoLineOCR:
        available = True
        backend_name = "mock_echo"
        seen_shapes: list[tuple[int, ...]] = []

        def recognize_text(self, image_uint8: np.ndarray) -> str:
            self.seen_shapes.append(tuple(image_uint8.shape))
            return "测量距离"

    echo = _EchoLineOCR()
    crop_res = eval_mod.evaluate_cropped_line_ocr(
        echo, g_line, ir_line, mat_line, line_dpi=150, seed=42, device="cpu", max_lines=4
    )
    assert crop_res["status"] == "ok" and crop_res["num_lines"] >= 1
    assert crop_res["cer"] is not None and crop_res["car"] is not None
    assert len(echo.seen_shapes) == crop_res["num_lines"]
    # Verify CJK font discovery returns a valid font (no crash, real font file on Linux)
    assert eval_mod._load_font(16) is not None
