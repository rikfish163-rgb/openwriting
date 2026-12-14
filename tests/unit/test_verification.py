"""Unit tests for independent WriterVerifier, biometric scorer, and Phase 2 4-route benchmark."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from openwriting.contracts import HAS_TORCH, make_sample_document_graph, make_sample_motor_ir

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_three_routes_colab_unit",
        REPO_ROOT / "scripts" / "eval_three_routes_colab.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_handwriting_photo(path: Path, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (640, 260), (246, 245, 240))
    draw = ImageDraw.Draw(img)
    ink = (25 + int(rng.integers(0, 20)), 28, 42 + int(rng.integers(0, 30)))
    for r in range(2):
        for c in range(8):
            cx = 54 + c * 74 + int(rng.integers(-3, 4))
            cy = 72 + r * 108 + int(rng.integers(-3, 4))
            draw.line([(cx - 14, cy - 12), (cx + 14, cy - 10)], fill=ink, width=3)
            draw.line([(cx, cy - 18), (cx + 2, cy + 16)], fill=ink, width=3)
            draw.line([(cx - 12, cy + 2), (cx + 12, cy + 4)], fill=ink, width=2)
    img.save(path)
    return path


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for WriterVerifier unit tests")
def test_writer_verifier_bnneck_padding_invariance_and_budget() -> None:
    import torch
    import torch.nn.functional as F

    from openwriting.verification import (
        SubCenterArcFace,
        SupConLoss,
        VerifierConfig,
        WriterVerifier,
    )

    full = WriterVerifier(VerifierConfig.from_preset("full"))
    n_params = full.count_parameters()
    assert 25_000_000 <= n_params <= 45_000_000

    tiny = WriterVerifier(VerifierConfig.from_preset("tiny"))
    tiny.train()
    g = torch.Generator().manual_seed(17)
    imgs = torch.rand((6, 5, 3, 96, 96), generator=g)
    mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, False, False, False],
            [True, True, True, True, False],
            [True, True, True, False, False],
            [True, True, False, False, False],
            [True, True, True, True, False],
        ]
    )
    out = tiny(imgs, patch_mask=mask, return_branches=True)
    emb = out["embedding"]
    # Zero-mean BNNeck eliminates step-0 positive-cone collapse across distinct bags
    cos_mat = emb @ emb.T
    off_mean = float(cos_mat[~torch.eye(6, dtype=torch.bool)].mean().item())
    assert off_mean < 0.25
    # Residual-floored branch gates cannot die to 0
    assert float(out["gates"].min().item()) >= 0.049

    # Strict padding invariance in eval mode
    tiny.eval()
    with torch.no_grad():
        e1 = tiny(imgs[:2], patch_mask=mask[:2])
        corrupt = imgs[:2].clone()
        corrupt[0, 3:] = 0.0
        corrupt[1, 2:] = 1.0
        e2 = tiny(corrupt, patch_mask=mask[:2])
    assert torch.allclose(e1, e2, atol=1e-5)

    # SubCenterArcFace dynamic set_scale & set_margin
    head = SubCenterArcFace(embed_dim=128, num_classes=12, scale=14.0, margin=0.0)
    lbl = torch.tensor([0, 1, 2, 3, 4, 5])
    l_s14 = head(emb.detach(), lbl)
    head.set_scale(28.0)
    l_s28 = head(emb.detach(), lbl)
    assert torch.allclose(l_s28, l_s14 * 2.0, atol=1e-4)

    # SupConLoss finiteness
    sc = SupConLoss(temperature=0.10)
    loss_sc = sc(F.normalize(torch.randn(6, 128), dim=-1), torch.tensor([0, 1, 2, 0, 1, 2]))
    assert torch.isfinite(loss_sc) and float(loss_sc) > 0.0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for MotorHybrid checkpoint loader tests")
def test_eval_benchmark_motorhybrid_checkpoint_loaders(tmp_path: Path) -> None:
    import torch

    from openwriting.models.hybrid import MotorHybridConfig, MotorHybridModel
    from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel

    eval_mod = _load_eval_module()
    device = torch.device("cpu")

    # 1. Standalone hybrid_best.pt containing BOTH backbone.* and residual_flow.*
    src_mh = MotorHybridModel(MotorHybridConfig.from_preset("tiny"))
    full_ckpt = tmp_path / "hybrid_best.pt"
    torch.save({"model_state_dict": src_mh.state_dict()}, full_ckpt)

    dst_mh1 = MotorHybridModel(MotorHybridConfig.from_preset("tiny"))
    status1 = eval_mod._load_motorhybrid_checkpoints(
        dst_mh1, hybrid_ckpt=full_ckpt, motorfield_ckpt=None, device=device
    )
    assert "loaded:hybrid_best.pt(missing=0,unexpected=0)" in status1
    for k, v in src_mh.state_dict().items():
        assert torch.allclose(dst_mh1.state_dict()[k], v)

    # 2. Separate --motorfield-ckpt + bare residual-only --hybrid-ckpt
    src_mf = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    mf_ckpt = tmp_path / "mf_best.pt"
    torch.save({"model_state_dict": src_mf.state_dict()}, mf_ckpt)

    res_only_ckpt = tmp_path / "residual_only.pt"
    torch.save({"model_state_dict": src_mh.residual_flow.state_dict()}, res_only_ckpt)

    dst_mh2 = MotorHybridModel(MotorHybridConfig.from_preset("tiny"))
    status2 = eval_mod._load_motorhybrid_checkpoints(
        dst_mh2, hybrid_ckpt=res_only_ckpt, motorfield_ckpt=mf_ckpt, device=device
    )
    assert "backbone:mf_best.pt(missing=0,unexpected=0)" in status2
    assert "loaded_residual:residual_only.pt(missing=0,unexpected=0)" in status2
    for k, v in src_mf.state_dict().items():
        assert torch.allclose(dst_mh2.backbone.state_dict()[k], v)
    for k, v in src_mh.residual_flow.state_dict().items():
        assert torch.allclose(dst_mh2.residual_flow.state_dict()[k], v)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for 4-route benchmark smoke test")
def test_phase2_four_route_benchmark_smoke_with_real_photo_enrollment(tmp_path: Path) -> None:
    """Verify 4-route race (MotorField, MotorHybrid, MotorFlow, MotorCode) with real photo enrollment."""
    import torch

    from openwriting.enrollment import EnrollmentPipeline

    eval_mod = _load_eval_module()

    photo1 = _make_synthetic_handwriting_photo(tmp_path / "writer_a.png", seed=1)
    photo2 = _make_synthetic_handwriting_photo(tmp_path / "writer_b.png", seed=2)

    # Save a tiny enrollment checkpoint under the real Colab `"pipeline"` key to verify flexible loading
    enroll_ckpt = tmp_path / "enrollment_best.pt"
    tiny_pipe = EnrollmentPipeline(preset="tiny")
    torch.save({"pipeline": tiny_pipe.state_dict(), "preset": "tiny"}, enroll_ckpt)

    out_dir = tmp_path / "race_4route_out"
    args = eval_mod.parse_args(
        [
            "--smoke",
            "--output-dir",
            str(out_dir),
            "--enrollment-ckpt",
            str(enroll_ckpt),
            "--real-writer-photos",
            str(photo1),
            str(photo2),
            "--device",
            "cpu",
            "--ocr-backend",
            "none",
        ]
    )
    results = eval_mod.run_three_route_race(args)

    assert results["overall_passed"] is True
    assert results["enrollment_source_provenance"] == "real_writer_photos"
    assert "loaded:enrollment_best.pt(missing=0,unexpected=0)" in results["checkpoints"]["enrollment"]
    assert results["route_order"] == ["MotorField", "MotorHybrid", "MotorFlow", "MotorCode"]

    for route_name in ("MotorField", "MotorHybrid", "MotorFlow", "MotorCode"):
        rm = results["routes"][route_name]
        assert rm["contract_9_of_9_pass_rate"] == 1.0
        assert rm["e03_passed"] is True
        assert rm["deterministic"] is True
        assert rm["numeric_errors_total"] == 0
        assert rm["plot_anchor_max_error_tick"] <= 0.05
        assert np.isfinite(rm["verifier_same_writer_llr_mean"])
        assert -1.0001 <= rm["verifier_same_writer_cosine_mean"] <= 1.0001
        assert Path(rm["artifacts"]["print_pdf"]).is_file()
        assert Path(rm["artifacts"]["print_png"]).is_file()
        assert Path(rm["artifacts"]["photo_png"]).is_file()

    report_md = (out_dir / "benchmark_report.md").read_text(encoding="utf-8")
    assert "4-Route Head-to-Head Race Report" in report_md
    assert "Route C+A: MotorHybrid" in report_md
    assert "Verifier Cosine (same)" in report_md
    assert Path(results["comparison_sheets"]["print_png"]).is_file()
    assert Path(results["comparison_sheets"]["photo_png"]).is_file()

    # Validate JSON artifact round-trip
    loaded_json = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))
    assert set(loaded_json["routes"].keys()) == {"MotorField", "MotorHybrid", "MotorFlow", "MotorCode"}


def _load_showcase_module():
    spec = importlib.util.spec_from_file_location(
        "eval_user_photo_showcase_unit",
        REPO_ROOT / "scripts" / "eval_user_photo_showcase.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_bordered_two_line_photo(path: Path, seed: int = 0) -> Path:
    """Create a realistic 2-line handwriting photo with huge blank margins & dark desk borders."""
    rng = np.random.default_rng(seed)
    w, h = 760, 460
    img = Image.new("RGB", (w, h), (235, 234, 228))
    draw = ImageDraw.Draw(img)
    # Dark wooden desk borders along outer 2% edges (must NOT corrupt line slicing!)
    draw.rectangle([0, 0, 12, h], fill=(70, 52, 34))
    draw.rectangle([w - 12, 0, w, h], fill=(70, 52, 34))
    ink = (22 + int(rng.integers(0, 18)), 26, 38 + int(rng.integers(0, 24)))
    for row_idx, cy in enumerate((155, 255)):
        for c in range(10):
            cx = 110 + c * 56 + int(rng.integers(-4, 5))
            cy_j = cy + int(rng.integers(-4, 5))
            draw.line([(cx - 14, cy_j - 12), (cx + 14, cy_j - 10)], fill=ink, width=3)
            draw.line([(cx - 1, cy_j - 17), (cx + 2, cy_j + 15)], fill=ink, width=3)
            draw.line([(cx - 11, cy_j + 3), (cx + 12, cy_j + 5)], fill=ink, width=2)
    img.save(path)
    return path


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for MotorFlow P3 loader tests")
def test_eval_three_routes_motorflow_p3_loader_and_casualness(tmp_path: Path) -> None:
    import torch

    from openwriting.contracts import make_sample_writer_posterior
    from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel

    eval_mod = _load_eval_module()
    device = torch.device("cpu")

    # 1. Phase 3 motorflow_best.pt (full state_dict including biometric_bridge.*)
    src_p3 = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    p3_dir = tmp_path / "motorflow_p3"
    p3_dir.mkdir()
    p3_ckpt = p3_dir / "motorflow_best.pt"
    torch.save({"model_state_dict": src_p3.state_dict(), "preset": "tiny"}, p3_ckpt)

    dst_p3 = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    status_p3 = eval_mod._load_motorflow_checkpoint(dst_p3, p3_ckpt, device=device)
    assert "loaded:motorflow_best.pt(missing=0,unexpected=0)" in status_p3
    for k, v in src_p3.state_dict().items():
        assert torch.allclose(dst_p3.state_dict()[k], v)

    # Directory resolution automatically picks motorflow_best.pt
    dst_dir = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    status_dir = eval_mod._load_motorflow_checkpoint(dst_dir, p3_dir, device=device)
    assert "loaded:motorflow_best.pt(missing=0,unexpected=0)" in status_dir

    # 2. Phase 1 motorflow_stage_flow.pt (missing biometric_bridge.* keys -> strict=False loads cleanly)
    sd_p1 = {k: v for k, v in src_p3.state_dict().items() if not k.startswith("biometric_bridge.")}
    p1_ckpt = tmp_path / "motorflow_stage_flow.pt"
    torch.save({"model_state_dict": sd_p1, "stage": "flow"}, p1_ckpt)

    dst_p1 = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    status_p1 = eval_mod._load_motorflow_checkpoint(dst_p1, p1_ckpt, device=device)
    assert "loaded:motorflow_stage_flow.pt(" in status_p1
    assert "unexpected=0)" in status_p1
    for k, v in sd_p1.items():
        assert torch.allclose(dst_p1.state_dict()[k], v)

    # 3. _call_model_generate forwards casualness when supported and safely omits when unsupported
    seen_kwargs: dict[str, object] = {}

    class _SupportsCasualness(torch.nn.Module):
        def generate(self, graph, writer, seed=42, *, casualness=1.0):
            seen_kwargs["with_cas"] = (seed, casualness)
            return make_sample_motor_ir(graph, seed=seed)

    class _NoCasualness(torch.nn.Module):
        def generate(self, graph, writer, seed=42):
            seen_kwargs["no_cas"] = (seed,)
            return make_sample_motor_ir(graph, seed=seed)

    g = make_sample_document_graph()
    w = make_sample_writer_posterior(batch_size=1, as_torch=True, seed=7)
    eval_mod._call_model_generate(_SupportsCasualness(), g, w, seed=11, casualness=1.25)
    eval_mod._call_model_generate(_NoCasualness(), g, w, seed=13, casualness=1.25)
    assert seen_kwargs["with_cas"] == (11, 1.25)
    assert seen_kwargs["no_cas"] == (13,)

    # Real tiny MotorFlowModel.generate works cleanly via _call_model_generate(casualness=1.0)
    ir = eval_mod._call_model_generate(dst_p3, g, w, seed=42, casualness=1.0)
    assert ir.num_segments > 0


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for showcase measurement tests")
def test_showcase_line_strip_slicing_and_isolated_valid_patches(tmp_path: Path) -> None:
    import torch

    from openwriting.enrollment import EnrollmentPipeline
    from openwriting.verification import (
        FORENSIC_FEATURE_NAMES,
        EvalHumanDetector,
        VerifierConfig,
        WriterVerifier,
    )

    show_mod = _load_showcase_module()
    device = torch.device("cpu")

    photo_path = _make_bordered_two_line_photo(tmp_path / "bordered_2line.png", seed=5)
    img = Image.open(photo_path).convert("RGB")

    # 1. Line-strip slicer isolates exact 2 tight (96, 512) strips despite huge blank margins & desk borders
    strips, boxes = show_mod.extract_tight_line_strips(img)
    assert len(strips) == 2
    assert len(boxes) == 2
    for st, (x0, y0, x1, y1) in zip(strips, boxes):
        assert st.shape == (96, 512)
        assert st.dtype == np.float32
        assert 0.0 <= float(st.min()) and float(st.max()) <= 1.0
        assert float(st.mean()) >= 0.005
        # Desk border strips (x < 12 or x > 748) must be excluded
        assert x0 >= 15 and x1 <= 745

    det = EvalHumanDetector(preset="smoke").to(device).eval()
    auth = show_mod.score_panel_human_authenticity(img, det, device)
    assert auth["n_lines"] == 2
    assert len(auth["p_human_per_line"]) == 2
    assert 0.0 <= auth["p_human_min"] <= auth["p_human_mean"] <= auth["p_human_max"] <= 1.0
    assert set(auth["forensics"].keys()) == set(FORENSIC_FEATURE_NAMES)

    # 2. Valid-patch isolator extracts strictly valid patches (< 64) and matches masked embedding
    pipe = EnrollmentPipeline(preset="tiny").to(device).eval()
    verifier = WriterVerifier(VerifierConfig.from_preset("tiny")).to(device).eval()
    rgb = np.asarray(img, dtype=np.uint8)
    valid_rgb, n_valid = show_mod.extract_isolated_valid_patches(pipe, rgb)
    assert valid_rgb.shape == (1, n_valid, 3, 96, 96)
    assert 1 <= n_valid <= 64

    with torch.no_grad():
        ref = pipe.preprocess(rgb).to_torch()
        raw_valid_count = int(ref.valid.sum().item())
        if raw_valid_count > 0:
            assert n_valid == raw_valid_count
            emb_iso, _ = show_mod.embed_panel_isolated_patches(pipe, verifier, rgb, device)
            emb_masked = verifier(ref.rgb.to(device), patch_mask=ref.valid.to(device))[0].cpu().numpy()
            assert np.allclose(emb_iso, emb_masked, atol=1e-4)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for showcase end-to-end test")
def test_user_photo_showcase_6panel_end_to_end_cpu(tmp_path: Path) -> None:
    import torch

    from openwriting.verification import EvalHumanDetector

    show_mod = _load_showcase_module()
    user_photo = _make_bordered_two_line_photo(tmp_path / "user_real.png", seed=1)
    ai_photo = _make_bordered_two_line_photo(tmp_path / "frontier_ai.png", seed=2)
    p1_photo = _make_bordered_two_line_photo(tmp_path / "phase1_mf.png", seed=3)

    det_ckpt = tmp_path / "eval_det_smoke.pt"
    EvalHumanDetector(preset="smoke").save_checkpoint(det_ckpt)

    out_dir = tmp_path / "showcase_out"
    args = show_mod.parse_args(
        [
            "--output-dir",
            str(out_dir),
            "--user-photo",
            str(user_photo),
            "--frontier-ai-img",
            str(ai_photo),
            "--phase1-img",
            str(p1_photo),
            "--eval-human-detector-ckpt",
            str(det_ckpt),
            "--preset",
            "tiny",
            "--enrollment-preset",
            "tiny",
            "--verifier-preset",
            "tiny",
            "--poem-dpi",
            "96",
            "--lab-dpi",
            "72",
            "--device",
            "cpu",
        ]
    )
    metrics = show_mod.run_showcase(args)

    expected_panels = {
        "user_real_photo",
        "frontier_ai_jingyesi",
        "phase1_motorfield",
        "phase3_motorfield",
        "phase3_motorhybrid",
        "phase3_motorflow",
    }
    assert set(metrics["panels"].keys()) == expected_panels
    for pk in expected_panels:
        rec = metrics["panels"][pk]
        assert rec["n_lines"] >= 1
        assert 0.0 <= rec["p_human_min"] <= rec["p_human_mean"] <= 1.0
        assert rec["chars_detected"] >= 1
        assert -1.0001 <= rec["verifier_p2_cosine_vs_user"] <= 1.0001
        assert np.isfinite(rec["verifier_p2_llr_vs_user"])

    # Verify all 6-panel showcase & 586-node physics lab report artifacts exist
    assert (out_dir / "user_b_phase3_poem_compare.png").is_file()
    assert (out_dir / "user_b_phase3_motorflow_photo.png").is_file()
    assert (out_dir / "user_b_phase3_motorflow_print.pdf").is_file()
    assert (out_dir / "user_b_phase3_motorfield_photo.png").is_file()
    assert (out_dir / "user_b_phase3_hybrid_photo.png").is_file()
    assert (out_dir / "user_b_phase3_metrics.json").is_file()
    assert (out_dir / "user_b_phase3_report.md").is_file()

    for rk in ("phase3_motorfield", "phase3_motorhybrid", "phase3_motorflow"):
        lr = metrics["lab_reports"][rk]
        assert lr["nodes"] >= 500
        assert lr["contract_9of9_passed"] is True
    pdf_w, pdf_h = metrics["lab_reports"]["phase3_motorflow"]["pdf_size_mm"]
    assert abs(pdf_w - 210.0) < 1.0 and abs(pdf_h - 297.0) < 1.0

