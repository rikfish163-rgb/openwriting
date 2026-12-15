"""Unit & integration tests for Phase 4 Aesthetic Curation, DualAxisPreferenceRM, and A/B Studio."""

from __future__ import annotations

import importlib.util
import json
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from openwriting.contracts import HAS_TORCH

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_sample_line_img(path: Path, *, neat: bool = True, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (600, 140), (246, 245, 240))
    draw = ImageDraw.Draw(img)
    ink = (22, 26, 36)
    for c in range(9):
        cx = 55 + c * 58 + (0 if neat else int(rng.integers(-12, 13)))
        cy = 70 + (int(rng.integers(-2, 3)) if neat else int(rng.integers(-18, 19)))
        h = 26 if neat else int(rng.integers(14, 42))
        draw.line([(cx - 14, cy - h // 2), (cx + 14, cy - h // 2 + 1)], fill=ink, width=3)
        draw.line([(cx, cy - h // 2 - 4), (cx + 2, cy + h // 2 + 4)], fill=ink, width=3)
        draw.line([(cx - 12, cy + 4), (cx + 12, cy + 5)], fill=ink, width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


def test_curate_aesthetic_tier_scoring_and_smoke(tmp_path: Path) -> None:
    cur_mod = _load_script_module("curate_aesthetic_tier_unit", "scripts/datasets/curate_aesthetic_tier.py")

    # 1. Verify smooth graceful strokes beat jagged/tremor scrawl on 3-signal PQI
    t = np.linspace(0.0, 1.0, 14, dtype=np.float64)
    smooth_chars = [
        [
            np.stack([c * 12.0 + 1.0 + 8.0 * t, 2.0 - 0.5 * np.sin(np.pi * t)], axis=-1),
            np.stack([c * 12.0 + 5.0 - 0.6 * t * t, 1.0 + 8.5 * t], axis=-1),
            np.stack([c * 12.0 + 1.5 + 7.5 * t, 6.0 - 0.3 * np.sin(np.pi * t)], axis=-1),
        ]
        for c in range(8)
    ]
    alt = np.where(np.arange(len(t)) % 2 == 0, 1.0, -1.0)
    messy_chars = [
        [
            np.stack([c * 12.0 + 1.0 + 8.0 * t + alt * 2.1, 2.0 + (c % 3) * 3.5 + alt * 2.2], axis=-1)
            for _ in range(7)
        ]
        for c in range(8)
    ]
    sm_good, bal_good = cur_mod.score_online_char_strokes_quality(smooth_chars)
    sm_bad, bal_bad = cur_mod.score_online_char_strokes_quality(messy_chars)
    assert sm_good > sm_bad + 0.25
    assert bal_good > bal_bad + 0.10
    assert cur_mod.combine_pqi(sm_good, bal_good, 0.90) > cur_mod.combine_pqi(sm_bad, bal_bad, 0.35)

    # 2. Verify genuine 90-degree calligraphic corner (横折) stays high smoothness
    corner_stroke = np.concatenate(
        [
            np.stack([np.linspace(0.0, 8.0, 7), np.zeros(7)], axis=-1),
            np.stack([np.full(7, 8.0), np.linspace(1.0, 9.0, 7)], axis=-1),
        ],
        axis=0,
    )
    sm_corner, corner_ratio = cur_mod._stroke_polyline_smoothness(corner_stroke)
    assert sm_corner > 0.70 and corner_ratio < 0.20

    # 3. Verify --smoke curation writes exact 30/40/30 Tier-S/A/B manifest
    out_json = tmp_path / "aesthetic_tiers_manifest.json"
    args = cur_mod.parse_args(["--smoke", "--smoke-writers", "15", "--output", str(out_json)])
    manifest = cur_mod.run_curation(args)

    assert out_json.is_file()
    assert manifest["schema_version"] == "openwriting.aesthetic_tiers.v1"
    assert manifest["summary"]["num_writers"] == 15
    tc = manifest["summary"]["tier_counts"]
    assert tc["Tier-S"] + tc["Tier-A"] + tc["Tier-B"] == 15
    assert tc["Tier-S"] >= 4 and tc["Tier-A"] >= 5 and tc["Tier-B"] >= 4
    means = manifest["summary"]["tier_pqi_means"]
    assert means["Tier-S"] > means["Tier-A"] > means["Tier-B"]

    loaded_weights = cur_mod.load_aesthetic_writer_weights(out_json)
    assert len(loaded_weights) == 15
    assert set(loaded_weights.values()) == {3.0, 1.0, 0.15}


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for DualAxisPreferenceRM tests")
def test_dual_axis_preference_rm_budget_weights_grads_and_checkpoint(tmp_path: Path) -> None:
    import torch

    from openwriting.verification import (
        DEFAULT_W_HUMAN,
        DEFAULT_W_STYLE,
        DualAxisPreferenceRM,
        PreferenceRMConfig,
        bradley_terry_dual_axis_loss,
        load_preference_rm,
    )

    assert DEFAULT_W_HUMAN == pytest.approx(0.65)
    assert DEFAULT_W_STYLE == pytest.approx(0.35)

    # 1. Verify full (~12-15M) and smoke (~0.8M) parameter budgets
    full_rm = DualAxisPreferenceRM("full")
    full_params = full_rm.count_parameters()
    assert 12_000_000 <= full_params <= 15_000_000

    smoke_rm = DualAxisPreferenceRM("smoke")
    smoke_params = smoke_rm.count_parameters()
    assert 400_000 <= smoke_params <= 1_300_000

    # 2. Verify locked 0.65 / 0.35 fusion + ref_writer_emb dim flexibility (256, 512, None) + live grads
    g = torch.Generator().manual_seed(11)
    strip = torch.rand((2, 1, 96, 512), generator=g, requires_grad=True)
    ref_256 = torch.randn((2, 256), generator=g)
    out = smoke_rm(strip, ref_256)
    expected_total = 0.65 * out["r_human_aesthetic"] + 0.35 * out["r_writer_style"]
    assert torch.allclose(out["r_total"], expected_total, atol=1e-5)
    assert out["r_total"].shape == (2,)
    assert out["forensics"].shape == (2, 7)
    assert out["aesthetic_cues"].shape == (2, 4)

    # Differentiable backprop into both input strip and model parameters
    out["r_total"].sum().backward()
    assert strip.grad is not None and torch.isfinite(strip.grad).all()
    assert float(strip.grad.abs().sum().item()) > 0.0

    # Supports 512-d WriterVerifier embedding & None ref seamlessly
    with torch.no_grad():
        out_512 = smoke_rm(strip.detach(), torch.randn((2, 512), generator=g))
        out_none = smoke_rm(strip.detach(), None)
    assert out_512["r_total"].shape == (2,)
    assert torch.allclose(out_none["r_writer_style"], torch.zeros(2))

    # 3. Verify Bradley-Terry dual-axis loss including both_ugly (-2), both_ai (-3), tie (0), and upweighting
    smoke_rm.zero_grad(set_to_none=True)
    sa = torch.rand((4, 1, 96, 512), generator=g)
    sb = torch.rand((4, 1, 96, 512), generator=g)
    ref_b = torch.randn((4, 256), generator=g)
    oa = smoke_rm(sa, ref_b)
    ob = smoke_rm(sb, ref_b)
    loss, lmet = bradley_terry_dual_axis_loss(
        oa,
        ob,
        human_label=torch.tensor([1, -1, -2, -3]),
        style_label=torch.tensor([1, 0, -1, -99]),
        sample_weight=torch.tensor([4.0, 1.0, 4.0, 4.0]),
    )
    assert torch.isfinite(loss) and float(loss.item()) > 0.0
    assert lmet["loss_human_aesthetic"] > 0.0 and lmet["loss_writer_style"] > 0.0
    loss.backward()

    # 4. Verify atomic checkpoint save & frozen reload bit-exactness
    ckpt_p = tmp_path / "preference_rm_best.pt"
    smoke_rm.eval()
    smoke_rm.save_checkpoint(ckpt_p, extra={"unit_test": True})
    reloaded = load_preference_rm(ckpt_p, device="cpu", freeze=True)
    assert all(not p.requires_grad for p in reloaded.parameters())
    with torch.no_grad():
        r1 = smoke_rm(sa[:1], ref_b[:1])["r_total"]
        r2 = reloaded(sa[:1], ref_b[:1])["r_total"]
    assert torch.allclose(r1, r2, atol=1e-6)


def test_label_preferences_ui_build_pairs_and_live_http_roundtrip(tmp_path: Path) -> None:
    ui_mod = _load_script_module("label_preferences_ui_unit", "scripts/label_preferences_ui.py")

    ref_img = _make_sample_line_img(tmp_path / "ref.png", neat=True, seed=1)
    sft_dir = tmp_path / "sft"
    real_dir = tmp_path / "real"
    ai_dir = tmp_path / "ai"
    _make_sample_line_img(sft_dir / "sft_1.png", neat=True, seed=2)
    _make_sample_line_img(sft_dir / "sft_2.png", neat=False, seed=3)
    _make_sample_line_img(real_dir / "real_1.png", neat=True, seed=4)
    _make_sample_line_img(ai_dir / "ai_1.png", neat=True, seed=5)

    manifest_path = tmp_path / "pairs_manifest.json"
    jsonl_path = tmp_path / "human_preferences.jsonl"

    manifest = ui_mod.build_pairs_manifest(
        reference_photo=ref_img,
        sft_dir=sft_dir,
        real_dir=real_dir,
        ai_dir=ai_dir,
        out_path=manifest_path,
        num_pairs=6,
        writer_id="test_user",
        seed=42,
    )
    assert manifest["num_pairs"] >= 4
    assert manifest["axes"]["human_aesthetic_choice"]["weight"] == 0.65
    assert manifest["axes"]["writer_style_choice"]["weight"] == 0.35

    store = ui_mod.PreferenceLabelStore(manifest_path, jsonl_path)
    server = ui_mod.create_preference_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()

    try:
        # 1. GET / serves HTML5 UI with keyboard shortcuts & both axes
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "Pairwise A/B Preference Studio" in html_body
            assert "both_ugly" in html_body and "both_ai" in html_body

        # 2. GET /api/state returns first unlabeled pair
        with urllib.request.urlopen(f"{base_url}/api/state", timeout=5) as resp:
            st0 = json.loads(resp.read().decode("utf-8"))
        assert st0["labeled_count"] == 0
        first_pair = st0["next_pair"]
        assert first_pair is not None

        # 3. GET /api/image serves allowlisted image and rejects traversal/unlisted paths
        img_q = urllib.parse.quote(first_pair["image_a"])
        with urllib.request.urlopen(f"{base_url}/api/image?path={img_q}", timeout=5) as resp:
            assert resp.status == 200
            assert len(resp.read()) > 100

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base_url}/api/image?path=/etc/passwd", timeout=5)
        assert exc_info.value.code == 403

        # 4. POST /api/label persists atomically to human_preferences.jsonl
        req_body = json.dumps(
            {
                "pair_id": first_pair["pair_id"],
                "human_aesthetic_choice": "A",
                "writer_style_choice": "B",
                "elapsed_ms": 1420.0,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/label",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            res1 = json.loads(resp.read().decode("utf-8"))
        assert res1["state"]["labeled_count"] == 1
        assert res1["saved"]["human_aesthetic_choice"] == "A"
        assert res1["saved"]["writer_style_choice"] == "B"
        assert res1["saved"]["w_human"] == 0.65 and res1["saved"]["w_style"] == 0.35

        # Label second pair as both_ai
        second_pair = res1["state"]["next_pair"]
        req2 = urllib.request.Request(
            f"{base_url}/api/label",
            data=json.dumps(
                {
                    "pair_id": second_pair["pair_id"],
                    "human_aesthetic_choice": "both_ai",
                    "writer_style_choice": "tie",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=5) as resp:
            res2 = json.loads(resp.read().decode("utf-8"))
        assert res2["state"]["labeled_count"] == 2

        # 5. Undo removes last entry atomically
        req_undo = urllib.request.Request(f"{base_url}/api/undo", data=b"", method="POST")
        with urllib.request.urlopen(req_undo, timeout=5) as resp:
            res_u = json.loads(resp.read().decode("utf-8"))
        assert res_u["state"]["labeled_count"] == 1

        # 6. Verify resume from disk after server restart
        resumed = ui_mod.PreferenceLabelStore(manifest_path, jsonl_path)
        st_res = resumed.get_state()
        assert st_res["labeled_count"] == 1
        assert st_res["next_pair"]["pair_id"] == second_pair["pair_id"]
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch required for train_preference_rm_colab smoke")
def test_train_preference_rm_colab_smoke_with_human_prefs(tmp_path: Path) -> None:
    tr_mod = _load_script_module("train_preference_rm_unit", "scripts/train_preference_rm_colab.py")

    # Create a tiny real human_preferences.jsonl file to verify upweighted click ingestion
    ref_img = _make_sample_line_img(tmp_path / "ref.png", neat=True, seed=10)
    img_a = _make_sample_line_img(tmp_path / "a.png", neat=True, seed=11)
    img_b = _make_sample_line_img(tmp_path / "b.png", neat=False, seed=12)
    prefs_jsonl = tmp_path / "human_preferences.jsonl"
    prefs_jsonl.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "pair_id": "pair_0001",
                        "writer_id": "user_b",
                        "reference_image": str(ref_img),
                        "image_a": str(img_a),
                        "image_b": str(img_b),
                        "human_aesthetic_choice": "A",
                        "writer_style_choice": "A",
                    }
                ),
                json.dumps(
                    {
                        "pair_id": "pair_0002",
                        "writer_id": "user_b",
                        "reference_image": str(ref_img),
                        "image_a": str(img_b),
                        "image_b": str(img_b),
                        "human_aesthetic_choice": "both_ugly",
                        "writer_style_choice": "tie",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "pref_rm_smoke_out"
    args = tr_mod.parse_args(
        [
            "--smoke",
            "--steps",
            "16",
            "--batch-size",
            "8",
            "--human-prefs",
            str(prefs_jsonl),
            "--output-dir",
            str(out_dir),
            "--device",
            "cpu",
        ]
    )
    sc = tr_mod.train_preference_rm(args)

    assert sc["w_human"] == pytest.approx(0.65)
    assert sc["w_style"] == pytest.approx(0.35)
    assert sc["human_clicks_loaded"] == 2
    assert Path(sc["best_checkpoint"]).is_file()
    assert (out_dir / "preference_rm_scorecard.json").is_file()
    assert (out_dir / "preference_rm_scorecard.md").is_file()
    assert np.isfinite(sc["initial_loss"]) and np.isfinite(sc["final_loss"])
    assert sc["final_loss"] < sc["initial_loss"]
    ev = sc["heldout_eval"]
    assert 0.0 <= ev["overall_weighted_pairwise_acc"] <= 1.0
    assert 0.0 <= ev["human_vs_ai_auroc"] <= 1.0
