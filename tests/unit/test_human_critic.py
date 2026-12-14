"""Unit tests for HumanVsAICritic, EvalHumanDetector, 7 physical forensics, and causal neat counterfactuals."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from openwriting.contracts import HAS_TORCH

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_casual_human_like_strip(seed: int = 7) -> np.ndarray:
    """Create a synthetic casual human strip with varied char heights, spacing, AR(1) wander, and crisp strokes."""
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    img = Image.new("L", (512, 96), 0)
    draw = ImageDraw.Draw(img)
    x = 14.0
    y_walk = 28.0
    for idx in range(12):
        # Alternate small simple chars & tall complex chars (high height_cv & stroke diversity)
        bh = 20.0 if idx % 3 == 0 else (44.0 if idx % 3 == 1 else 34.0)
        bw = bh * float(rng.uniform(0.75, 1.15))
        if x + bw > 504:
            break
        y_walk = float(np.clip(0.75 * y_walk + 0.25 * 26.0 + rng.normal(0.0, 5.0), 8.0, 90.0 - bh))
        n_st = 2 if idx % 3 == 0 else 5
        for _ in range(n_st):
            x0 = x + float(rng.uniform(0.05, 0.95)) * bw
            y0 = y_walk + float(rng.uniform(0.05, 0.95)) * bh
            x1 = x + float(rng.uniform(0.05, 0.95)) * bw
            y1 = y_walk + float(rng.uniform(0.05, 0.95)) * bh
            w_px = int(rng.integers(2, 5))
            draw.line([(x0, y0), (x1, y1)], fill=int(rng.integers(190, 255)), width=w_px)
        x += bw + float(rng.uniform(2.0, 18.0))
    return (np.asarray(img, dtype=np.float32) / 255.0).clip(0.0, 1.0)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for HumanVsAICritic tests")
def test_human_critic_and_eval_detector_architectures_budgets_and_checkpoints(tmp_path: Path) -> None:
    import torch

    from openwriting.verification.human_critic import (
        FORENSIC_FEATURE_NAMES,
        LINE_STRIP_H,
        LINE_STRIP_W,
        EvalHumanDetector,
        HumanVsAICritic,
        extract_human_forensics,
        extract_human_forensics_dict,
        load_eval_human_detector,
        load_human_critic,
    )

    assert LINE_STRIP_H == 96 and LINE_STRIP_W == 512
    assert len(FORENSIC_FEATURE_NAMES) == 7

    # 1. Full parameter budget: HumanVsAICritic ~8-12M, distinct EvalHumanDetector
    critic_full = HumanVsAICritic(preset="full")
    n_critic = critic_full.count_parameters()
    assert 8_000_000 <= n_critic <= 12_000_000, f"HumanVsAICritic full params {n_critic:,} outside [8M, 12M]"

    det_full = EvalHumanDetector(preset="full")
    assert det_full.count_parameters() >= 2_000_000

    # 2. Forward outputs, differentiable forensics, and high-weight authenticity_loss backward
    critic = HumanVsAICritic(preset="smoke").eval()
    det = EvalHumanDetector(preset="smoke").eval()

    real_np = _make_casual_human_like_strip(seed=42)
    fdict = extract_human_forensics_dict(real_np)
    assert set(fdict.keys()) == set(FORENSIC_FEATURE_NAMES)
    assert all(np.isfinite(v) for v in fdict.values())

    x_pred = torch.from_numpy(np.stack([real_np, _make_casual_human_like_strip(seed=43)], axis=0)).unsqueeze(1)
    x_pred = x_pred.clone().detach().requires_grad_(True)
    x_real = torch.from_numpy(np.stack([_make_casual_human_like_strip(seed=44)], axis=0)).unsqueeze(1)

    with torch.no_grad():
        real_out = critic(x_real)
        det_out = det(x_pred)
    assert det_out["logit"].shape == (2,)
    assert det_out["prob_human"].shape == (2,)
    assert det_out["forensics"].shape == (2, 7)

    loss, metrics = critic.authenticity_loss(x_pred, target_real_features=real_out["features"])
    assert torch.isfinite(loss) and float(loss) > 0.0
    assert "p_human" in metrics and "l_human_adv" in metrics and "l_human_fm" in metrics
    (0.80 * loss).backward()
    assert x_pred.grad is not None
    assert bool(torch.isfinite(x_pred.grad).all().item())
    assert 0.0 < float(x_pred.grad.norm().item()) < 50.0

    # 3. Checkpoint save & reload exact parity (plus frozen requires_grad=False on EvalHumanDetector)
    c_path = critic.save_checkpoint(tmp_path / "human_critic_best.pt", extra={"tag": "unit"})
    d_path = det.save_checkpoint(tmp_path / "eval_human_detector_best.pt", extra={"tag": "unit"})

    c_reloaded = load_human_critic(c_path, device="cpu")
    d_reloaded = load_eval_human_detector(d_path, device="cpu")
    assert all(not p.requires_grad for p in d_reloaded.parameters())

    with torch.no_grad():
        assert torch.allclose(critic(x_real)["logit"], c_reloaded(x_real)["logit"], atol=1e-5)
        assert torch.allclose(det(x_real)["logit"], d_reloaded(x_real)["logit"], atol=1e-5)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for causal counterfactual forensics check")
def test_causal_neat_counterfactual_reduces_human_casualness_signatures() -> None:
    from openwriting.verification.human_critic import (
        extract_human_forensics_dict,
        make_causal_neat_counterfactual,
    )

    rng = np.random.default_rng(123)
    real_h_cvs, neat_h_cvs = [], []
    real_wanders, neat_wanders = [], []
    real_edges, neat_edges = [], []

    for s in range(6):
        real_s = _make_casual_human_like_strip(seed=100 + s)
        neat_s = make_causal_neat_counterfactual(real_s, rng=rng)
        assert neat_s.shape == (96, 512)
        assert float(neat_s.min()) >= 0.0 and float(neat_s.max()) <= 1.0
        assert float(neat_s.mean()) > 0.005

        fr = extract_human_forensics_dict(real_s)
        fn = extract_human_forensics_dict(neat_s)
        real_h_cvs.append(fr["char_height_cv"])
        neat_h_cvs.append(fn["char_height_cv"])
        real_wanders.append(fr["baseline_ar1_wander"])
        neat_wanders.append(fn["baseline_ar1_wander"])
        real_edges.append(fr["edge_sharpness_kurtosis"])
        neat_edges.append(fn["edge_sharpness_kurtosis"])

    # Causal neat counterfactual equalizes heights & flattens baseline measurably!
    assert float(np.mean(neat_h_cvs)) < float(np.mean(real_h_cvs))
    assert float(np.mean(neat_wanders)) < float(np.mean(real_wanders))


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for smoke training & 4-route detector integration")
def test_train_human_critic_smoke_and_eval_three_routes_p_human_integration(tmp_path: Path) -> None:
    train_mod = _load_script_module("train_human_critic_smoke_mod", "scripts/train_human_critic_colab.py")
    eval_mod = _load_script_module("eval_three_routes_phuman_mod", "scripts/eval_three_routes_colab.py")

    critic_out = tmp_path / "critic_smoke"
    t_args = train_mod.parse_args(
        [
            "--smoke",
            "--smoke-steps",
            "16",
            "--output-dir",
            str(critic_out),
            "--device",
            "cpu",
        ]
    )
    scorecard = train_mod.train_and_evaluate_human_critics(t_args)
    assert (critic_out / "human_critic_best.pt").is_file()
    assert (critic_out / "eval_human_detector_best.pt").is_file()
    assert (critic_out / "human_critic_scorecard.json").is_file()
    assert (critic_out / "human_critic_scorecard.md").is_file()
    assert scorecard["human_critic"]["heldout_test"]["overall_auroc"] >= 0.5
    assert scorecard["eval_human_detector"]["heldout_test"]["overall_auroc"] >= 0.5

    # Create a tiny held-out eval AI .npz to verify Beat-AI margin calculation in eval_three_routes_colab.py
    ai_dir = tmp_path / "eval_ai"
    ai_dir.mkdir()
    rng = np.random.default_rng(9)
    ai_strips = np.stack([train_mod.render_sterile_strokebank_strip(None, rng) for _ in range(4)], axis=0)
    np.savez_compressed(ai_dir / "eval_ai_strips.npz", strips=ai_strips)

    race_out = tmp_path / "race_with_detector"
    e_args = eval_mod.parse_args(
        [
            "--smoke",
            "--routes",
            "motorfield",
            "motorhybrid",
            "--eval-human-detector-ckpt",
            str(critic_out / "eval_human_detector_best.pt"),
            "--eval-ai-dir",
            str(ai_dir),
            "--output-dir",
            str(race_out),
            "--device",
            "cpu",
            "--ocr-backend",
            "none",
        ]
    )
    race_res = eval_mod.run_three_route_race(e_args)
    assert race_res["overall_passed"] is True
    assert race_res["human_authenticity_eval"]["detector_loaded"] is True
    assert race_res["human_authenticity_eval"]["eval_ai_p_human"] is not None

    for rname in ("MotorField", "MotorHybrid"):
        rm = race_res["routes"][rname]
        assert rm["p_human_eval_detector"] is not None
        assert 0.0 <= rm["p_human_eval_detector"] <= 1.0
        assert rm["beat_ai_p_human_margin"] is not None
        assert len(rm["human_forensics"]) == 7

    md_text = (race_out / "benchmark_report.md").read_text(encoding="utf-8")
    assert "P_human (EvalHumanDetector)" in md_text
    assert "Beat-AI Margin" in md_text
