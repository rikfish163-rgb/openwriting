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
