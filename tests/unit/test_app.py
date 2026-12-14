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
    OpenWritingService,
    build_sample_reference_photo,
    build_studio_html,
    create_http_server,
    parse_hex_or_rgb_to_linear,
    parse_plot_points_text,
    parse_table_csv,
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
    from openwriting.models.motorcode import MotorCodeConfig, MotorCodeModel
    from openwriting.models.motorfield import MotorFieldConfig, MotorFieldModel
    from openwriting.models.motorflow import MotorFlowConfig, MotorFlowModel
    from openwriting.models.shared.stroke_bank import StrokeBank
    from openwriting.verification import VerifierConfig, WriterVerifier

    # Mirror exact Colab `/content/openwriting/runs` + `../processed/stroke_bank_real.npz` layout
    runs_dir = tmp_path / "runs"
    proc_dir = tmp_path / "processed"
    for sub in ("enrollment", "motorfield", "motorflow", "motorcode", "verifier"):
        (runs_dir / sub).mkdir(parents=True)
    proc_dir.mkdir(parents=True)

    # Save checkpoints using the exact keys each Colab training script writes
    enroll = EnrollmentPipeline(preset="tiny")
    torch.save({"preset": "tiny", "pipeline": enroll.state_dict()}, runs_dir / "enrollment" / "best.pt")

    mf = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    torch.save({"preset": "tiny", "model_state_dict": mf.state_dict()}, runs_dir / "motorfield" / "best.pt")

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

    svc = OpenWritingService(checkpoint_dir=runs_dir, preset="tiny", device="cpu")
    assert svc.registry.find_stroke_bank() == sb_path
    svc._get_enrollment()
    svc._get_generator("motorfield")
    svc._get_generator("motorflow")
    svc._get_generator("motorcode")
    svc.get_verifier()

    status = svc.checkpoint_status()
    for comp in ("enrollment", "motorfield", "motorflow", "motorcode", "verifier", "stroke_bank"):
        assert status[comp]["loaded"] is True, f"Component {comp} failed to load: {status[comp]}"
        if comp != "stroke_bank":
            assert status[comp]["missing_keys"] == 0
            assert status[comp]["unexpected_keys"] == 0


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
