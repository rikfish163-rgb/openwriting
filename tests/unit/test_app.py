"""Headless end-to-end unit tests for OpenWriting Studio engine, web server, and CLI."""

from __future__ import annotations

import base64
import io
import json
import threading
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from openwriting.app import (
    CheckpointRegistry,
    GenerationRequest,
    OpenWritingEngine,
    OpenWritingService,
    build_sample_reference_photo,
    build_studio_html,
    create_http_server,
    parse_hex_or_rgb_to_linear,
    parse_plot_points_text,
    parse_table_csv,
    render_sufficiency_card_html,
)
from openwriting.contracts import HAS_TORCH
from scripts import demo_web


def test_app_parsers_colors_csv_and_plot_points() -> None:
    lin_black = parse_hex_or_rgb_to_linear("#141928")
    lin_red = parse_hex_or_rgb_to_linear("#c81e28")
    assert all(0.0 <= v <= 1.0 for v in lin_black)
    assert lin_red[0] > lin_red[1] and lin_red[0] > lin_red[2]
    assert parse_hex_or_rgb_to_linear("20, 25, 40") == pytest.approx(lin_black, abs=1e-6)
    assert parse_hex_or_rgb_to_linear("navy")[2] > parse_hex_or_rgb_to_linear("navy")[0]

    tbl = parse_table_csv("t (s), x (m), v (m/s)\n0.50, 1.25, 2.50\n1.00, 5.00, 5.00\n")
    assert tbl is not None
    assert tbl.headers == ["t (s)", "x (m)", "v (m/s)"]
    assert len(tbl.rows) == 2

    plt = parse_plot_points_text("0.0, 0.0, 0.0\n0.5, 1.25, 0.05\n1.0, 5.0, 0.08\n")
    assert plt is not None
    assert len(plt.data_points) == 3
    assert plt.y_errors == [0.0, 0.05, 0.08]


def test_checkpoint_registry_fallback_and_reload(tmp_path: Path) -> None:
    empty_reg = CheckpointRegistry(tmp_path / "nonexistent")
    assert empty_reg.find_checkpoint("motorfield") is None
    assert empty_reg.find_stroke_bank() is None

    if not HAS_TORCH:
        pytest.skip("PyTorch not installed; skipping real .pt checkpoint load test")

    import torch
    from openwriting.enrollment import EnrollmentPipeline
    from openwriting.models.hybrid import MotorHybridConfig, MotorHybridModel
    from openwriting.models.motorcode import MotorCodeConfig, MotorCodeModel
    from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
    from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel
    from openwriting.models.shared.stroke_bank import StrokeBank
    from openwriting.verification import VerifierConfig, WriterVerifier

    # Mirror exact Colab `/content/openwriting/runs` + `../processed/stroke_bank_real.npz` layout
    runs_dir = tmp_path / "runs"
    proc_dir = tmp_path / "processed"
    for sub in ("enrollment", "motorfield", "hybrid", "motorflow", "motorcode", "verifier"):
        (runs_dir / sub).mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    # Save checkpoints using the exact keys each Colab training script writes
    enroll = EnrollmentPipeline(preset="tiny")
    torch.save({"preset": "tiny", "pipeline": enroll.state_dict()}, runs_dir / "enrollment" / "best.pt")

    mf = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    torch.save({"preset": "tiny", "model_state_dict": mf.state_dict()}, runs_dir / "motorfield" / "best.pt")

    mhyb = MotorHybridModel(MotorHybridConfig.from_preset("tiny"))
    hybrid_best_path = runs_dir / "hybrid" / "hybrid_best.pt"
    torch.save(
        {
            "preset": "tiny",
            "model_state_dict": mhyb.state_dict(),
            "residual_flow_state_dict": mhyb.residual_flow.state_dict(),
        },
        hybrid_best_path,
    )

    mflow = MotorFlowModel(MotorFlowConfig.from_preset("tiny"))
    torch.save(
        {"preset": "tiny", "model_state_dict": mflow.state_dict()},
        runs_dir / "motorflow" / "motorflow_best.pt",
    )

    mcode = MotorCodeModel(MotorCodeConfig.from_preset("tiny"))
    torch.save(
        {"preset": "tiny", "model_state_dict": mcode.state_dict()},
        runs_dir / "motorcode" / "motorcode_best.pt",
    )

    vcfg = VerifierConfig.from_preset("tiny") if hasattr(VerifierConfig, "from_preset") else VerifierConfig(preset="tiny")
    ver = WriterVerifier(vcfg)
    torch.save(
        {"preset": "tiny", "model_state_dict": ver.state_dict()},
        runs_dir / "verifier" / "verifier_best.pt",
    )

    sb = StrokeBank(num_variants=4)
    sb_path = proc_dir / "stroke_bank_real.npz"
    sb.save_cache(sb_path)

    svc = OpenWritingEngine(checkpoint_dir=runs_dir, preset="tiny", device="cpu")
    assert svc.registry.find_stroke_bank() == sb_path
    assert svc.registry.find_checkpoint("motorhybrid") == hybrid_best_path
    svc._get_enrollment()
    svc._get_generator("motorfield")
    svc._get_generator("motorhybrid")
    svc._get_generator("motorflow")
    svc._get_generator("motorcode")
    svc.get_verifier()

    status = svc.checkpoint_status()
    for comp in ("enrollment", "motorfield", "motorhybrid", "motorflow", "motorcode", "verifier", "stroke_bank"):
        assert status[comp]["loaded"] is True, f"Component {comp} failed to load: {status[comp]}"
        if comp != "stroke_bank":
            assert status[comp]["missing_keys"] == 0
            assert status[comp]["unexpected_keys"] == 0

    # Also test explicit residual-only --hybrid-ckpt paired with motorfield/best.pt
    res_only_path = tmp_path / "custom_residual_only.pt"
    torch.save(
        {"preset": "tiny", "residual_flow_state_dict": mhyb.residual_flow.state_dict()},
        res_only_path,
    )
    svc2 = OpenWritingEngine(
        checkpoint_dir=runs_dir,
        hybrid_ckpt_path=res_only_path,
        preset="tiny",
        device="cpu",
    )
    svc2._get_generator("motorhybrid")
    hyb_st2 = svc2.checkpoint_status()["motorhybrid"]
    assert hyb_st2["loaded"] is True
    assert hyb_st2["mode"] == "residual_plus_backbone"
    assert hyb_st2["missing_keys"] == 0


def test_service_full_lab_report_and_all_routes_and_imperfections() -> None:
    svc = OpenWritingService(preset="tiny", device="cpu")

    # 1. Full university physics lab report with MotorField, gel pen, print mode, cross-out imperfections
    req_full = GenerationRequest(
        template_kind="full_lab_report",
        route="motorfield",
        pen_type="gel",
        ink_color="#141928",
        baseline_wobble=0.35,
        cell_squeeze=0.25,
        cross_out_prob=0.25,
        output_mode="print",
        dpi=72,
        seed=42,
    )
    res_full = svc.generate(req_full)
    assert res_full.validation["passed"] is True, res_full.validation
    assert res_full.png_bytes.startswith(b"\x89PNG")
    assert res_full.pdf_bytes is not None and res_full.pdf_bytes.startswith(b"%PDF-")
    assert res_full.metadata["num_nodes"] > 250
    assert res_full.validation["metrics"]["correction_node_count"] >= 1

    # Verify output PNG is decodable
    with Image.open(io.BytesIO(res_full.png_bytes)) as im:
        assert im.width > 100 and im.height > 100

    # 2. MotorFlow (fountain pen, blue-black ink, photo mode) & MotorCode (pencil, print mode)
    for route, pen, color, mode in (
        ("motorflow", "fountain", "#122458", "photo"),
        ("motorcode", "pencil", "#3d3f44", "print"),
        ("motorfield", "ballpoint", "#b81d24", "photo"),
    ):
        res = svc.generate(
            GenerationRequest(
                template_kind="vertical_slice",
                route=route,
                pen_type=pen,
                ink_color=color,
                output_mode=mode,
                dpi=72,
                seed=7,
            )
        )
        assert res.validation["passed"] is True, f"{route}/{pen}/{mode}: {res.validation}"
        assert res.png_bytes.startswith(b"\x89PNG")
        if mode == "print":
            assert res.pdf_bytes is not None and res.pdf_bytes.startswith(b"%PDF-")
        else:
            assert res.pdf_bytes is None


def test_service_custom_template_upload_and_latent_adapt() -> None:
    svc = OpenWritingService(preset="tiny", device="cpu")

    # Build a synthetic blank PNG template + custom casual reference photo
    tmpl_arr = np.full((420, 300, 3), 252, dtype=np.uint8)
    tmpl_arr[20:36, 20:210, :] = 30
    tmpl_arr[85:88, 20:280, :] = 40
    tmpl_buf = io.BytesIO()
    Image.fromarray(tmpl_arr).save(tmpl_buf, format="PNG")

    ref_buf = io.BytesIO()
    Image.fromarray(build_sample_reference_photo(seed=99)).save(ref_buf, format="PNG")

    req = GenerationRequest(
        template_kind="custom",
        template_bytes=tmpl_buf.getvalue(),
        template_filename="user_blank_lab.png",
        reference_image_bytes=ref_buf.getvalue(),
        prose_text="自定义空白模板自动检测填充测试。\n第二行实验结论手写合成。",
        formulas_text=r"v = \frac{\Delta x}{\Delta t}",
        table_csv="t, x\n0.50, 1.25\n1.00, 5.00\n",
        plot_points_text="0.0, 0.0\n0.5, 1.25\n1.0, 5.0\n",
        route="motorfield",
        pen_type="gel",
        ink_color="#102040",
        enable_adapt=True,
        adapt_budget_seconds=0.4,
        output_mode="print",
        dpi=72,
        seed=99,
    )
    res = svc.generate(req)
    assert res.validation["passed"] is True, res.validation
    assert res.metadata["detected_template_regions"] >= 2
    if HAS_TORCH:
        assert res.metadata["adapted"] is True


def test_http_server_headless_endpoints_and_clean_shutdown() -> None:
    assert "OpenWriting Studio" in build_studio_html()

    svc = OpenWritingService(preset="tiny", device="cpu")
    server = create_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"

        # GET /
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "OpenWriting Studio" in html

        # GET /api/health
        with urllib.request.urlopen(f"{base_url}/api/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        # GET /api/presets
        with urllib.request.urlopen(f"{base_url}/api/presets", timeout=5) as resp:
            assert resp.status == 200
            presets = json.loads(resp.read().decode("utf-8"))
            assert "motorfield" in presets["routes"]

        # GET /api/sample-reference
        with urllib.request.urlopen(f"{base_url}/api/sample-reference", timeout=5) as resp:
            assert resp.status == 200
            assert resp.read().startswith(b"\x89PNG")

        # POST /api/generate
        payload = json.dumps(
            {
                "template_kind": "vertical_slice",
                "route": "motorfield",
                "pen_type": "gel",
                "ink_color": "#141928",
                "output_mode": "print",
                "dpi": 72,
                "seed": 42,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["validation"]["passed"] is True
            assert base64.b64decode(data["png_base64"]).startswith(b"\x89PNG")
            assert base64.b64decode(data["pdf_base64"]).startswith(b"%PDF-")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_demo_web_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    rc = demo_web.main(
        [
            "--cli",
            "--template",
            "vertical_slice",
            "--route",
            "motorfield",
            "--pen",
            "fountain",
            "--ink-color",
            "#152855",
            "--mode",
            "print",
            "--dpi",
            "72",
            "--cross-out-prob",
            "0.2",
            "--output-dir",
            str(out_dir),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    assert (out_dir / "motorfield_fountain_print.png").is_file()
    assert (out_dir / "motorfield_fountain_print.pdf").is_file()
    report = json.loads((out_dir / "motorfield_fountain_print_validation.json").read_text(encoding="utf-8"))
    assert report["validation_passed"] is True


def test_motorhybrid_end_to_end_web_ui_and_cli(tmp_path: Path) -> None:
    html = build_studio_html()
    assert 'value="motorhybrid"' in html

    svc = OpenWritingEngine(preset="tiny", device="cpu")

    # 1. End-to-end MotorHybrid on vertical_slice (photo) + full_lab_report (print)
    res_vs = svc.generate(
        GenerationRequest(
            template_kind="vertical_slice",
            route="motorhybrid",
            pen_type="gel",
            ink_color="#141928",
            ode_steps=4,
            residual_scale=1.0,
            cfg_scale=1.5,
            output_mode="photo",
            dpi=72,
            seed=42,
        )
    )
    assert res_vs.validation["passed"] is True, res_vs.validation
    assert res_vs.png_bytes.startswith(b"\x89PNG")
    assert res_vs.pdf_bytes is None
    if HAS_TORCH:
        assert res_vs.motor_ir.metadata["route"] == "motorhybrid"
        assert res_vs.motor_ir.metadata["residual_max_ratio"] <= 0.060 + 1e-6
        assert res_vs.motor_ir.metadata["residual_max_c0_gap_mm"] <= 1e-5

    res_full = svc.generate(
        GenerationRequest(
            template_kind="full_lab_report",
            route="motorhybrid",
            pen_type="gel",
            ink_color="#141928",
            ode_steps=4,
            residual_scale=1.0,
            cfg_scale=1.5,
            output_mode="print",
            dpi=72,
            seed=42,
        )
    )
    assert res_full.validation["passed"] is True, res_full.validation
    assert res_full.png_bytes.startswith(b"\x89PNG")
    assert res_full.pdf_bytes is not None and res_full.pdf_bytes.startswith(b"%PDF-")
    assert res_full.metadata["num_nodes"] >= 500

    # 2. Live HTTP POST /api/generate with route="motorhybrid" + presets check
    server = create_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/api/presets", timeout=5) as resp:
            presets = json.loads(resp.read().decode("utf-8"))
            assert "motorhybrid" in presets["routes"]

        payload = json.dumps(
            {
                "template_kind": "vertical_slice",
                "route": "motorhybrid",
                "pen_type": "gel",
                "ink_color": "#141928",
                "ode_steps": 4,
                "residual_scale": 1.0,
                "cfg_scale": 1.5,
                "output_mode": "print",
                "dpi": 72,
                "seed": 42,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["validation"]["passed"] is True
            assert data["metadata"]["route"] == "motorhybrid"
            assert base64.b64decode(data["png_base64"]).startswith(b"\x89PNG")
            assert base64.b64decode(data["pdf_base64"]).startswith(b"%PDF-")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # 3. CLI --route motorhybrid --hybrid-ckpt end-to-end
    hybrid_ckpt_arg: list[str] = []
    if HAS_TORCH:
        import torch
        from openwriting.models.hybrid import MotorHybridConfig, MotorHybridModel

        ckpt_file = tmp_path / "hybrid_best.pt"
        m = MotorHybridModel(MotorHybridConfig.from_preset("tiny"))
        torch.save({"preset": "tiny", "model_state_dict": m.state_dict()}, ckpt_file)
        hybrid_ckpt_arg = ["--hybrid-ckpt", str(ckpt_file)]

    out_dir = tmp_path / "cli_hybrid"
    rc = demo_web.main(
        [
            "--cli",
            "--template",
            "vertical_slice",
            "--route",
            "motorhybrid",
            "--ode-steps",
            "4",
            "--residual-scale",
            "1.0",
            "--cfg-scale",
            "1.5",
            "--pen",
            "gel",
            "--ink-color",
            "#141928",
            "--mode",
            "print",
            "--dpi",
            "72",
            "--output-dir",
            str(out_dir),
            "--seed",
            "42",
            *hybrid_ckpt_arg,
        ]
    )
    assert rc == 0
    assert (out_dir / "motorhybrid_gel_print.png").is_file()
    assert (out_dir / "motorhybrid_gel_print.pdf").is_file()
    rep_cli = json.loads((out_dir / "motorhybrid_gel_print_validation.json").read_text(encoding="utf-8"))
    assert rep_cli["validation_passed"] is True
    if HAS_TORCH:
        assert rep_cli["metadata"]["checkpoint_status"]["motorhybrid"]["loaded"] is True


def test_casualness_dial_engine_ui_api_and_cli(tmp_path: Path) -> None:
    html = build_studio_html()
    assert 'id="casualness"' in html
    assert 'type="range"' in html
    assert 'min="0" max="1.8"' in html

    with pytest.raises(ValueError, match="casualness"):
        GenerationRequest(casualness=-0.2).validate_fields()
    with pytest.raises(ValueError, match="casualness"):
        GenerationRequest(casualness=2.5).validate_fields()

    svc = OpenWritingEngine(preset="tiny", device="cpu")
    for route in ("motorfield", "motorhybrid"):
        res_neat = svc.generate(
            GenerationRequest(
                template_kind="vertical_slice",
                route=route,
                casualness=0.0,
                output_mode="photo",
                dpi=72,
                seed=42,
            )
        )
        res_cas = svc.generate(
            GenerationRequest(
                template_kind="vertical_slice",
                route=route,
                casualness=1.5,
                output_mode="photo",
                dpi=72,
                seed=42,
            )
        )
        assert res_neat.validation["passed"] is True, f"{route} casualness=0.0: {res_neat.validation}"
        assert res_cas.validation["passed"] is True, f"{route} casualness=1.5: {res_cas.validation}"
        assert res_neat.metadata["casualness"] == pytest.approx(0.0)
        assert res_cas.metadata["casualness"] == pytest.approx(1.5)
        if HAS_TORCH:
            assert res_neat.motor_ir.metadata.get("casualness") == pytest.approx(0.0)
            assert res_cas.motor_ir.metadata.get("casualness") == pytest.approx(1.5)
            # Geometry must differ measurably between neat (0.0) and expressive (1.5)
            min_s = min(res_neat.motor_ir.bezier_mm.shape[0], res_cas.motor_ir.bezier_mm.shape[0])
            diff = float(
                np.abs(res_neat.motor_ir.bezier_mm[:min_s] - res_cas.motor_ir.bezier_mm[:min_s]).max()
            )
            assert diff > 1e-3, f"{route} casualness=0.0 vs 1.5 had negligible geometry diff={diff}"

    # Verify HTTP /api/presets default + POST /api/generate casualness forwarding
    server = create_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/api/presets", timeout=5) as resp:
            presets = json.loads(resp.read().decode("utf-8"))
            assert presets["defaults"]["casualness"] == pytest.approx(1.0)

        for route, cas_val in (("motorfield", 1.35), ("motorhybrid", 1.45)):
            payload = json.dumps(
                {
                    "template_kind": "vertical_slice",
                    "route": route,
                    "casualness": cas_val,
                    "output_mode": "photo",
                    "dpi": 72,
                    "seed": 42,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                f"{base_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
                assert data["validation"]["passed"] is True
                assert data["metadata"]["casualness"] == pytest.approx(cas_val)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # Verify CLI --casualness flag on both motorfield and motorhybrid
    for route, cas_str in (("motorfield", "0.8"), ("motorhybrid", "1.4")):
        out_dir = tmp_path / f"cli_cas_{route}"
        rc = demo_web.main(
            [
                "--cli",
                "--template",
                "vertical_slice",
                "--route",
                route,
                "--casualness",
                cas_str,
                "--mode",
                "photo",
                "--dpi",
                "72",
                "--output-dir",
                str(out_dir),
                "--seed",
                "42",
            ]
        )
        assert rc == 0
        rep = json.loads((out_dir / f"{route}_gel_photo_validation.json").read_text(encoding="utf-8"))
        assert rep["validation_passed"] is True
        assert rep["metadata"]["casualness"] == pytest.approx(float(cas_str))


def test_phase4_upload_sufficiency_engine_api_ui_templates_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    expected_cats = {
        "横竖基础",
        "撇捺舒展",
        "折钩转角",
        "复杂左右偏旁",
        "上下包围结构",
        "数字标点与连笔",
    }

    # 1. Verify Studio HTML5 UI markup (sufficiency card + /api/assess + built-in/custom templates)
    html = build_studio_html()
    assert "字迹充分度与预期相似度" in html
    assert 'id="sufficiencyCard"' in html
    assert "/api/assess" in html
    assert "assessUploads()" in html
    for tmpl_opt in ("full_lab_report", "vertical_slice", "lined_essay", "grid_notebook", "custom"):
        assert f'value="{tmpl_opt}"' in html

    real_photo = Path(
        "/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/"
        ".user_uploaded/media_1797225641189_5732341a.jpg"
    )
    using_real_photo = real_photo.is_file()
    if using_real_photo:
        photo_path = real_photo
        photo_bytes = real_photo.read_bytes()
    else:
        photo_path = tmp_path / "sample_ref.png"
        Image.fromarray(build_sample_reference_photo(seed=42)).save(photo_path, format="PNG")
        photo_bytes = photo_path.read_bytes()

    sample_buf = io.BytesIO()
    Image.fromarray(build_sample_reference_photo(seed=7)).save(sample_buf, format="PNG")
    sample_bytes = sample_buf.getvalue()

    svc = OpenWritingEngine(preset="tiny", device="cpu")

    # 2. Direct engine assess_reference_photos (single real photo + multi-photo)
    report = svc.assess_reference_photos(photo_path, seed=42)
    assert set(report["category_coverage"].keys()) == expected_cats
    assert 0.0 <= report["expected_similarity_low_pct"] < report["expected_similarity_high_pct"] <= 100.0
    assert report["confidence_grade"] in {"A", "B+", "B", "C", "D"}
    assert len(report["recommendations_zh"]) >= 1
    if HAS_TORCH:
        from openwriting.enrollment import UploadSufficiencyReport

        rt = UploadSufficiencyReport.from_dict(report)
        assert rt.n_valid_chars == report["n_valid_chars"]
        if using_real_photo:
            assert report["n_valid_chars"] == 32
            assert report["n_lines"] == 2

    # Multi-photo upload assessment
    report_multi = svc.assess_reference_photos([photo_bytes, sample_bytes], seed=42)
    assert set(report_multi["category_coverage"].keys()) == expected_cats
    if HAS_TORCH:
        assert report_multi["n_valid_chars"] >= report["n_valid_chars"]

    # Gradio HTML card renderer verification
    card_html = render_sufficiency_card_html(report)
    assert "字迹充分度与预期相似度" in card_html
    assert f"评级 {report['confidence_grade']}" in card_html
    for cat in expected_cats:
        assert cat in card_html

    # 3. Built-in lined_essay & grid_notebook presets + automatic upload_sufficiency in metadata
    for tmpl_kind in ("lined_essay", "grid_notebook"):
        res = svc.generate(
            GenerationRequest(
                template_kind=tmpl_kind,
                reference_image_bytes=photo_bytes,
                route="motorfield",
                pen_type="gel",
                ink_color="#141928",
                output_mode="photo",
                dpi=72,
                seed=42,
            )
        )
        assert res.validation["passed"] is True, f"{tmpl_kind}: {res.validation}"
        assert res.png_bytes.startswith(b"\x89PNG")
        assert res.metadata["reference_source"] == "user_upload"
        assert res.metadata["reference_photo_count"] == 1
        suff = res.metadata["upload_sufficiency"]
        assert isinstance(suff, dict)
        assert set(suff["category_coverage"].keys()) == expected_cats
        if HAS_TORCH and using_real_photo:
            assert suff["n_valid_chars"] == 32

    # 4. Live HTTP POST /api/assess + POST /api/generate with uploaded photo + /api/presets
    server = create_http_server(svc, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/api/presets", timeout=5) as resp:
            presets = json.loads(resp.read().decode("utf-8"))
            for tmpl_opt in ("full_lab_report", "vertical_slice", "lined_essay", "grid_notebook", "custom"):
                assert tmpl_opt in presets["template_kinds"]

        b64_photo = base64.b64encode(photo_bytes).decode("ascii")
        for body_obj in ({"images_base64": [b64_photo], "seed": 42}, {"reference_base64": b64_photo}):
            req_assess = urllib.request.Request(
                f"{base_url}/api/assess",
                data=json.dumps(body_obj).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_assess, timeout=30) as resp:
                assert resp.status == 200
                assessed = json.loads(resp.read().decode("utf-8"))
                assert set(assessed["category_coverage"].keys()) == expected_cats
                assert assessed["confidence_grade"] in {"A", "B+", "B", "C", "D"}
                if HAS_TORCH and using_real_photo:
                    assert assessed["n_valid_chars"] == 32

        req_gen = urllib.request.Request(
            f"{base_url}/api/generate",
            data=json.dumps(
                {
                    "template_kind": "lined_essay",
                    "reference_base64": b64_photo,
                    "route": "motorfield",
                    "output_mode": "photo",
                    "dpi": 72,
                    "seed": 42,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_gen, timeout=30) as resp:
            assert resp.status == 200
            gen_data = json.loads(resp.read().decode("utf-8"))
            assert gen_data["validation"]["passed"] is True
            assert gen_data["metadata"]["upload_sufficiency"]["confidence_grade"] in {"A", "B+", "B", "C", "D"}
            if HAS_TORCH and using_real_photo:
                assert gen_data["metadata"]["upload_sufficiency"]["n_valid_chars"] == 32
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    # 5. CLI --assess-only on the real user photo
    capsys.readouterr()  # flush prior stdout
    rc = demo_web.main(["--assess-only", "--reference", str(photo_path)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "字迹充分度与预期相似度评估摘要" in stdout
    assert "预期相似度：" in stdout
    assert "六大运笔类别：" in stdout
    json_part = stdout.split("\n\n=== ")[0]
    cli_report = json.loads(json_part)
    assert set(cli_report["category_coverage"].keys()) == expected_cats
    if HAS_TORCH and using_real_photo:
        assert cli_report["n_valid_chars"] == 32
        assert cli_report["n_lines"] == 2


def test_checkpoint_registry_prefers_phase4_grpo(tmp_path: Path) -> None:
    ckpt_dir = tmp_path / "checkpoints"
    (ckpt_dir / "motorflow").mkdir(parents=True)
    (ckpt_dir / "hybrid").mkdir(parents=True)
    mf_old = ckpt_dir / "motorflow" / "motorflow_best.pt"
    hyb_old = ckpt_dir / "hybrid" / "hybrid_best.pt"
    mf_old.write_bytes(b"old-mf")
    hyb_old.write_bytes(b"old-hyb")

    reg = CheckpointRegistry(ckpt_dir)
    assert reg.find_checkpoint("motorflow") == mf_old
    assert reg.find_checkpoint("motorhybrid") == hyb_old

    (ckpt_dir / "motorflow_p4_grpo").mkdir(parents=True)
    (ckpt_dir / "hybrid_p4_grpo").mkdir(parents=True)
    mf_grpo = ckpt_dir / "motorflow_p4_grpo" / "grpo_best.pt"
    hyb_grpo = ckpt_dir / "hybrid_p4_grpo" / "grpo_best.pt"
    mf_grpo.write_bytes(b"p4-mf")
    hyb_grpo.write_bytes(b"p4-hyb")

    assert reg.find_checkpoint("motorflow") == mf_grpo
    assert reg.find_checkpoint("motorhybrid") == hyb_grpo


def test_studio_html_bilingual_zh_en_toggle() -> None:
    html = build_studio_html()
    assert 'id="langToggle"' in html
    assert "setLang('zh')" in html
    assert "setLang('en')" in html
    assert "开启笔迹临时微调（Latent TTA）" in html
    assert "Enable Latent TTA" in html
    assert "1. 笔迹录入（建议 20–50 字）" in html
    assert "1. Writer Enrollment (20–50 chars)" in html
    assert "生成手写文档" in html
    assert "Synthesize Handwritten Document" in html
