"""Unit tests for OpenWriting data ingestion, E01 Bézier+time-warp fitter,
manifests, gated adapters, mixed-document sampler, and Colab/dataset scripts.

All fixtures are tiny synthetic in-memory / tmp_path payloads (<1 MB total) to
respect the constrained local disk environment.
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import numpy as np
import pytest

from openwriting.contracts.motor_ir import ChannelIndex, MotorIR, Observation, Operation
from openwriting.contracts.validation import validate, validate_motor_ir
from openwriting.data.bezier_fit import (
    BezierFitConfig,
    RawStroke,
    audit_observation_provenance,
    eval_cubic_bezier,
    eval_time_warp,
    eval_time_warp_deriv,
    evaluate_e01_corpus,
    evaluate_e01_fit,
    fit_monotonic_time_warp,
    fit_raw_trajectory_to_motor_ir,
    fit_strokes_to_motor_ir,
)
from openwriting.data.casia_loader import (
    DgrlDocument,
    DgrlLine,
    DiffInkLineSample,
    GntSample,
    PotSample,
    parse_diffink_point_seq,
    pot_sample_to_manifest,
    read_dgrl_file,
    read_gnt_file,
    read_pot_file,
    write_dgrl_file,
    write_gnt_file,
    write_pot_file,
)
from openwriting.data.gated_adapters import (
    CasiaOnDoAdapter,
    Dcoh120kAdapter,
    GatedArchiveUnavailableError,
    ScutEptAdapter,
    inspect_all_gated_archives,
)
from openwriting.data.makemeahanzi_loader import (
    load_dictionary_jsonl,
    load_graphics_jsonl,
    makemeahanzi_to_manifest,
)
from openwriting.data.manifests import (
    ManifestSample,
    append_manifest,
    compute_sha256,
    compute_text_hash,
    read_manifest,
    summarize_manifest,
    verify_split_disjointness,
    write_manifest,
)
from openwriting.data.mathwriting_loader import (
    iter_mathwriting_tgz,
    mathwriting_sample_to_manifest,
    parse_inkml_file,
    parse_inkml_string,
)
from openwriting.data.mixed_document_gen import (
    DEFAULT_MIXTURE_RATIOS,
    SYNTHETIC_PROVENANCE,
    MixedDocumentSampler,
    assert_synthetic_provenance,
)
from scripts.colab.run_colab_job import (
    assert_session_safe,
    build_remote_job_wrapper_script,
    parse_colab_sessions_output,
    parse_colab_usage_output,
    sync_checkpoints_once,
)
from scripts.datasets.download_open_datasets import (
    check_disk_safety,
    download_file_resumable,
    plan_dataset_downloads,
)
from scripts.datasets.run_e01_representation import (
    make_synthetic_e01_corpus,
    run_e01_benchmark,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. E01 Cubic Bézier + Monotonic Time-Warp Fitter Tests
# ---------------------------------------------------------------------------


def test_bezier_fit_timing_independence_and_monotonic_warp() -> None:
    """Geometry B(s) must be independent of timing, while t(s) stays strictly monotonic."""
    u = np.linspace(0.0, 1.0, 64)
    xy = np.stack([2.0 + 10.0 * u, 5.0 + 3.0 * np.sin(1.8 * np.pi * u)], axis=1)

    t_linear = 300.0 * u
    # Strongly warped timestamps (slow start, fast end)
    t_warped = 300.0 * (0.2 * u + 0.8 * (u ** 3))

    s_lin = RawStroke(xy=xy, t_ms=t_linear, stroke_id=0, timing_obs=int(Observation.MEASURED))
    s_wrp = RawStroke(xy=xy, t_ms=t_warped, stroke_id=0, timing_obs=int(Observation.MEASURED))

    cfg = BezierFitConfig(max_error_mm=0.04, emit_air_moves=False)
    ir_lin = fit_strokes_to_motor_ir([s_lin], config=cfg)
    ir_wrp = fit_strokes_to_motor_ir([s_wrp], config=cfg)

    # Identical spatial Bézier control points despite radically different timing!
    assert ir_lin.bezier_mm.shape == ir_wrp.bezier_mm.shape
    np.testing.assert_allclose(ir_lin.bezier_mm, ir_wrp.bezier_mm, atol=1e-6)

    # Distinct time warps, both strictly monotonic on [0, 1]
    assert not np.allclose(ir_lin.time_warp, ir_wrp.time_warp, atol=1e-2)
    s_grid = np.linspace(0.0, 1.0, 50)
    for ir in (ir_lin, ir_wrp):
        assert validate_motor_ir(ir).passed
        for k in range(ir.num_segments):
            tw = ir.time_warp[k]
            assert tw[0] == pytest.approx(0.0, abs=1e-6)
            assert tw[3] == pytest.approx(1.0, abs=1e-6)
            assert tw[0] < tw[1] <= tw[2] < tw[3]
            assert np.all(eval_time_warp_deriv(tw, s_grid) > 0.0)


def test_bezier_fit_corner_detection_and_e01_under_one_percent() -> None:
    """E01 fitter must achieve <1% median geometric error on smooth + sharp corner corpus."""
    corpus = make_synthetic_e01_corpus(num_samples=20, seed=123, glyph_height_mm=10.0)
    report = run_e01_benchmark(corpus, fit_config=BezierFitConfig(max_error_mm=0.05))

    assert report["e01_all_gates_pass"] is True
    assert report["median_geom_err_norm"] < 0.01  # Hard E01 <1% median error gate!
    assert report["p95_geom_err_norm"] < 0.02
    assert report["median_timing_err_norm"] is not None
    assert report["median_timing_err_norm"] < 0.03
    assert report["fabricated_measured_count"] == 0
    assert report["contract_validation_failures"] == 0
    assert report["total_raw_payload_bytes"] > 0
    assert report["total_motor_ir_all_channels_bytes"] > 0
    assert report["compression_ratio_all_channels"] > 1.0
    assert report["compression_ratio_npz_sharded"] > 1.5
    assert report["compression_ratio_npz_per_sample"] > 0.0


def test_observation_provenance_never_fabricates_measured() -> None:
    """Missing channels MUST NEVER be labeled MEASURED."""
    xy = np.array([[0.0, 0.0], [3.0, 1.0], [6.0, 0.5], [9.0, 2.0]])

    # Attempting to tag missing channels as MEASURED must raise immediately
    with pytest.raises(ValueError, match="timing as MEASURED"):
        RawStroke(xy=xy, t_ms=None, timing_obs=int(Observation.MEASURED))
    with pytest.raises(ValueError, match="pressure as MEASURED"):
        RawStroke(xy=xy, pressure=None, pressure_obs=int(Observation.MEASURED))
    with pytest.raises(ValueError, match="tilt as MEASURED"):
        RawStroke(xy=xy, tilt_xy=None, tilt_obs=int(Observation.MEASURED))

    # Untimed stroke with infer_missing_kinematics=False -> UNAVAILABLE
    st_unavail = RawStroke(xy=xy, t_ms=None, pressure=None)
    ir_unavail = fit_strokes_to_motor_ir([st_unavail], BezierFitConfig(infer_missing_kinematics=False))
    assert np.all(ir_unavail.observation[:, ChannelIndex.GEOMETRY] == Observation.MEASURED)
    assert np.all(ir_unavail.observation[:, ChannelIndex.DURATION] == Observation.UNAVAILABLE)
    assert np.all(ir_unavail.observation[:, ChannelIndex.TIME_WARP] == Observation.UNAVAILABLE)
    assert np.all(ir_unavail.observation[:, ChannelIndex.PRESSURE] == Observation.UNAVAILABLE)
    assert np.all(ir_unavail.observation[:, ChannelIndex.TILT_X] == Observation.UNAVAILABLE)
    assert np.all(ir_unavail.observation[:, ChannelIndex.NIB_ANGLE] == Observation.UNAVAILABLE)
    assert audit_observation_provenance([st_unavail], ir_unavail) == 0

    # Untimed stroke with infer_missing_kinematics=True -> INFERRED (never MEASURED)
    ir_inf = fit_strokes_to_motor_ir([st_unavail], BezierFitConfig(infer_missing_kinematics=True))
    assert np.all(ir_inf.observation[:, ChannelIndex.DURATION] == Observation.INFERRED)
    assert np.all(ir_inf.observation[:, ChannelIndex.TIME_WARP] == Observation.INFERRED)
    assert np.all(ir_inf.observation[:, ChannelIndex.PRESSURE] == Observation.UNAVAILABLE)
    assert audit_observation_provenance([st_unavail], ir_inf) == 0


def test_raw_trajectory_stream_with_pen_up_and_dot(tmp_path: Path) -> None:
    """Stream splitter handles pen-down strokes, pen-up AIR_MOVE (0 ink), DOTs, and .npz round-trip."""
    t1 = np.linspace(0.0, 100.0, 20)
    xy1 = np.stack([np.linspace(1.0, 9.0, 20), np.full(20, 2.0)], axis=1)
    # Single dot stroke
    xy_dot = np.array([[5.0, 6.0], [5.02, 6.02]])
    t_dot = np.array([150.0, 165.0])
    # Pen-up spacer
    xy_up = np.array([[7.0, 4.0]])
    t_up = np.array([125.0])

    xy = np.concatenate([xy1, xy_up, xy_dot], axis=0)
    t_ms = np.concatenate([t1, t_up, t_dot], axis=0)
    pen = np.concatenate([np.ones(20), np.zeros(1), np.ones(2)], axis=0)

    ir = fit_raw_trajectory_to_motor_ir(xy, pen, t_ms=t_ms, config=BezierFitConfig(emit_air_moves=True))
    rep = validate_motor_ir(ir)
    assert rep.passed, rep.summary()
    assert int(Operation.AIR_MOVE) in ir.operation
    assert int(Operation.DOT) in ir.operation
    air_mask = ir.operation == int(Operation.AIR_MOVE)
    assert np.all(ir.pressure[air_mask] == 0.0)

    # Contract v1.0 .npz round-trip
    out_npz = tmp_path / "sample.npz"
    ir.save_npz(out_npz)
    loaded = MotorIR.load_npz(out_npz)
    assert ir.equals(loaded)


# ---------------------------------------------------------------------------
# 2. Manifest System & Split Leakage Guards
# ---------------------------------------------------------------------------


def test_manifest_roundtrip_provenance_and_leakage_guards(tmp_path: Path) -> None:
    s1 = ManifestSample(
        sample_id="casia:w01:0",
        dataset="casia_olhwdb",
        license_tier="open_downloadable",
        source_provenance="real_single_writer",
        split="train",
        writer_id="casia_olhwdb:w01",
        document_id="doc_train_1",
        text_hash=compute_text_hash("实验"),
        language_or_domain="zh_char",
        modality="online_motor",
        measured_channels=["geometry"],
        shard_path="shards/casia_000.npz",
    )
    s2 = ManifestSample(
        sample_id="casia:w02:0",
        dataset="casia_olhwdb",
        license_tier="open_downloadable",
        source_provenance="real_single_writer",
        split="test_unseen_writer",
        writer_id="casia_olhwdb:w02",
        document_id="doc_test_1",
        text_hash=compute_text_hash("加速度"),
        language_or_domain="zh_char",
        modality="online_motor",
        measured_channels=["geometry"],
        shard_path="shards/casia_001.npz",
    )

    mpath = tmp_path / "manifest.jsonl"
    assert write_manifest(mpath, [s1]) == 1
    assert append_manifest(mpath, [s2]) == 1
    loaded = read_manifest(mpath)
    assert len(loaded) == 2
    assert verify_split_disjointness(loaded).passed is True

    summary = summarize_manifest(loaded)
    assert summary["total_samples"] == 2
    assert summary["unique_writers"] == 2

    # Leakage detection: writer leak into test_unseen_writer
    s_leak = ManifestSample(
        sample_id="casia:w01:leak",
        dataset="casia_olhwdb",
        license_tier="open_downloadable",
        source_provenance="real_single_writer",
        split="test_unseen_writer",
        writer_id="casia_olhwdb:w01",
        document_id="doc_test_2",
        text_hash=compute_text_hash("速度"),
        language_or_domain="zh_char",
        modality="online_motor",
        measured_channels=["geometry"],
        shard_path="shards/casia_002.npz",
    )
    audit = verify_split_disjointness([s1, s_leak])
    assert audit.passed is False
    assert "casia_olhwdb:w01" in audit.writer_leaks

    # Provenance & path guards
    with pytest.raises(ValueError, match="writer_id"):
        ManifestSample(
            sample_id="bad_syn",
            dataset="synthetic_mixed",
            license_tier="synthetic_composed",
            source_provenance="synthetic_composed",
            split="train",
            writer_id="casia_olhwdb:w01",
            document_id="d1",
            text_hash="abc",
            language_or_domain="mixed",
            modality="online_motor",
            measured_channels=[],
            shard_path="shards/syn.npz",
        )
    with pytest.raises(ValueError, match="local home path"):
        ManifestSample(
            sample_id="bad_path",
            dataset="mathwriting",
            license_tier="open_downloadable",
            source_provenance="real_anonymous",
            split="train",
            writer_id=None,
            document_id="d1",
            text_hash="abc",
            language_or_domain="math",
            modality="online_motor",
            measured_channels=["geometry"],
            shard_path="/home/dianrobot/huge_cache.npz",
        )


# ---------------------------------------------------------------------------
# 3. CASIA Binary Parsers (.pot, .gnt, .dgrl)
# ---------------------------------------------------------------------------


def test_casia_pot_gnt_dgrl_roundtrip_and_motor_ir(tmp_path: Path) -> None:
    # .pot round-trip + MotorIR + E01 error check
    u = np.linspace(0.0, 1.0, 40)
    stroke1 = np.stack([100 + 400 * u, 120 + 20 * np.sin(np.pi * u)], axis=1)
    stroke2 = np.stack([300 - 150 * (u ** 1.2), 100 + 420 * u], axis=1)
    pot_samples = [
        PotSample(tag="永", strokes=[stroke1, stroke2], writer_id="casia_olhwdb:1001"),
        PotSample(tag="实", strokes=[stroke1], writer_id="casia_olhwdb:1001"),
    ]
    pot_path = write_pot_file(tmp_path / "1001-c.pot", pot_samples)
    parsed_pot = read_pot_file(pot_path)
    assert [s.tag for s in parsed_pot] == ["永", "实"]
    assert len(parsed_pot[0].strokes) == 2
    np.testing.assert_allclose(parsed_pot[0].strokes[0], np.round(stroke1), atol=1.0)

    ir = parsed_pot[0].to_motor_ir(target_height_mm=10.0)
    assert validate_motor_ir(ir).passed
    # CASIA .pot has measured geometry, UNAVAILABLE timing/pressure/tilt!
    draw_mask = ir.operation == int(Operation.DRAW)
    assert np.all(ir.observation[draw_mask, ChannelIndex.GEOMETRY] == Observation.MEASURED)
    assert np.all(ir.observation[draw_mask, ChannelIndex.DURATION] == Observation.UNAVAILABLE)
    assert np.all(ir.observation[draw_mask, ChannelIndex.TIME_WARP] == Observation.UNAVAILABLE)
    assert np.all(ir.observation[draw_mask, ChannelIndex.PRESSURE] == Observation.UNAVAILABLE)

    e01 = evaluate_e01_fit(parsed_pot[0].to_raw_strokes(target_height_mm=10.0), ir, glyph_height_mm=10.0)
    assert e01.median_geom_err_norm < 0.01
    assert e01.fabricated_measured_count == 0
    manifest_rec = pot_sample_to_manifest(parsed_pot[0], split="train", shard_path="shards/p0.npz", num_segments=ir.num_segments)
    assert manifest_rec.measured_channels == ["geometry"]

    # .gnt round-trip
    img1 = np.full((16, 14), 255, dtype=np.uint8)
    img1[4:12, 6:8] = 20
    gnt_path = write_gnt_file(
        tmp_path / "1001-c.gnt",
        [GntSample(tag="验", width=14, height=16, image=img1)],
    )
    parsed_gnt = read_gnt_file(gnt_path)
    assert len(parsed_gnt) == 1
    assert parsed_gnt[0].tag == "验"
    assert parsed_gnt[0].image.shape == (16, 14)
    np.testing.assert_array_equal(parsed_gnt[0].image, img1)

    # .dgrl round-trip (both 8-bit and 1-bit)
    for bpp in (8, 1):
        line_img = np.full((12, 20), 255, dtype=np.uint8)
        line_img[3:9, 2:18] = 0
        doc = DgrlDocument(
            format_code="DGRL",
            illustration="CASIA-HWDB2 synthetic fixture",
            code_type="GBK",
            code_length=2,
            bits_per_pixel=bpp,
            image_height=100,
            image_width=200,
            lines=[
                DgrlLine(text="匀加速运动", top=10, left=15, height=12, width=20, image=line_img),
            ],
        )
        dgrl_path = write_dgrl_file(tmp_path / f"001_p1_{bpp}bit.dgrl", doc)
        parsed_doc = read_dgrl_file(dgrl_path)
        assert parsed_doc.format_code == "DGRL"
        assert len(parsed_doc.lines) == 1
        assert parsed_doc.lines[0].text == "匀加速运动"
        np.testing.assert_array_equal(parsed_doc.lines[0].image, line_img)

    # DiffInk 5D point_seq (+Y up -> +Y down) + aligned char slicing
    seq = np.array(
        [
            [0.0, 2.0, 1.0, 0.0, 0.0],
            [0.5, 1.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0, 1.0],
            [2.0, 2.0, 1.0, 0.0, 0.0],
            [3.0, 2.0, 0.0, 1.0, 0.0],
            [2.5, 2.0, 1.0, 0.0, 0.0],
            [2.5, 0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    line_sample = DiffInkLineSample(
        line_key="line_0",
        text="人十",
        writer_id="casia_olhwdb2:writer_001",
        point_seq=seq,
        char_points_idx=np.array([3, 7], dtype=np.int32),
    )
    line_strokes = line_sample.to_raw_strokes(target_line_height_mm=10.0)
    assert len(line_strokes) == 3
    # Verify +Y up -> +Y down flip (top y=2.0 -> 0.0 mm, bottom y=0.0 -> 10.0 mm)
    assert line_strokes[0].xy[0, 1] == pytest.approx(0.0, abs=1e-5)
    assert line_strokes[0].xy[-1, 1] == pytest.approx(10.0, abs=1e-5)
    assert [s.node_id for s in line_strokes] == [0, 1, 1]
    assert validate_motor_ir(line_sample.to_motor_ir()).passed
    chars = line_sample.to_char_strokes(target_height_mm=10.0)
    assert [c for c, _ in chars] == ["人", "十"]
    assert len(chars[1][1]) == 2


# ---------------------------------------------------------------------------
# 4. MathWriting InkML Loader (Measured Timing + Streaming .tgz)
# ---------------------------------------------------------------------------


def test_mathwriting_inkml_and_tgz_streaming(tmp_path: Path) -> None:
    u = np.linspace(0.0, 1.0, 35)
    t_sec = 0.25 * (0.5 - 0.5 * np.cos(np.pi * u))
    pts1 = ", ".join(f"{10.0 + 90.0 * ui:.2f} {20.0 + 30.0 * np.sin(np.pi * ui):.2f} {ti:.4f}" for ui, ti in zip(u, t_sec))
    pts2 = ", ".join(f"{10.0 + 90.0 * ui:.2f} {80.0:.2f} {0.32 + ti:.4f}" for ui, ti in zip(u, t_sec))

    inkml = f"""<?xml version="1.0" encoding="UTF-8"?>
<ink xmlns="http://www.w3.org/2003/InkML">
  <traceFormat>
    <channel name="X" type="decimal"/>
    <channel name="Y" type="decimal"/>
    <channel name="T" type="decimal" units="s"/>
  </traceFormat>
  <annotation type="label">\\frac{{\\Delta x}}{{\\Delta t}}</annotation>
  <annotation type="normalizedLabel">\\frac{{\\Delta x}}{{\\Delta t}}</annotation>
  <annotation type="sampleId">mw_0001</annotation>
  <annotation type="splitTagOriginal">train</annotation>
  <trace id="0">{pts1}</trace>
  <trace id="1">{pts2}</trace>
</ink>
"""
    inkml_file = tmp_path / "mw_0001.inkml"
    inkml_file.write_text(inkml, encoding="utf-8")

    sample = parse_inkml_file(inkml_file)
    assert sample.sample_id == "mw_0001"
    assert sample.label == r"\frac{\Delta x}{\Delta t}"
    assert len(sample.traces) == 2
    assert sample.traces[0].t_ms is not None
    assert sample.traces[0].t_ms[-1] == pytest.approx(250.0, rel=1e-2)

    ir = sample.to_motor_ir(target_height_mm=12.0)
    assert validate_motor_ir(ir).passed
    draw_mask = ir.operation == int(Operation.DRAW)
    assert np.all(ir.observation[draw_mask, ChannelIndex.GEOMETRY] == Observation.MEASURED)
    assert np.all(ir.observation[draw_mask, ChannelIndex.DURATION] == Observation.MEASURED)
    assert np.all(ir.observation[draw_mask, ChannelIndex.TIME_WARP] == Observation.MEASURED)
    assert np.all(ir.observation[draw_mask, ChannelIndex.PRESSURE] == Observation.UNAVAILABLE)
    assert np.all(ir.observation[draw_mask, ChannelIndex.TILT_X] == Observation.UNAVAILABLE)

    e01 = evaluate_e01_fit(sample.to_raw_strokes(target_height_mm=12.0), ir, glyph_height_mm=12.0)
    assert e01.median_geom_err_norm < 0.01
    assert e01.median_timing_err_norm is not None and e01.median_timing_err_norm < 0.03
    assert e01.fabricated_measured_count == 0

    mrec = mathwriting_sample_to_manifest(sample, split="train", shard_path="shards/mw_0.npz")
    assert set(mrec.measured_channels) == {"geometry", "duration", "time_warp"}

    # Streaming directly from .tgz without extraction
    tgz_path = tmp_path / "mathwriting_tiny.tgz"
    with tarfile.open(tgz_path, "w:gz") as tf:
        tf.add(inkml_file, arcname="mathwriting-2024/train/mw_0001.inkml")
    streamed = list(iter_mathwriting_tgz(tgz_path, split_prefix="train/"))
    assert len(streamed) == 1
    assert streamed[0].sample_id == "mw_0001"


# ---------------------------------------------------------------------------
# 5. MakeMeAHanzi JSONL Loader (Y-flip + Canonical Provenance)
# ---------------------------------------------------------------------------


def test_makemeahanzi_jsonl_y_flip_and_provenance(tmp_path: Path) -> None:
    graphics_path = tmp_path / "graphics.txt"
    dict_path = tmp_path / "dictionary.txt"

    # SVG space: y=850 is near TOP, y=100 is near BOTTOM
    graphics_path.write_text(
        json.dumps(
            {
                "character": "水",
                "strokes": ["M 500 850 L 500 100 Z"],
                "medians": [
                    [[500, 850], [505, 500], [500, 100]],
                    [[200, 500], [350, 520], [180, 200]],
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    dict_path.write_text(
        json.dumps(
            {
                "character": "水",
                "definition": "water",
                "pinyin": ["shui3"],
                "decomposition": "水",
                "radical": "水",
                "matches": [None, None],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    graphics = load_graphics_jsonl(graphics_path)
    dictionary = load_dictionary_jsonl(dict_path)
    assert "水" in graphics and "水" in dictionary

    raw_strokes = graphics["水"].to_raw_strokes(em_size_mm=10.24)
    # In +Y down mm: y=850 -> (900-850)*0.01 = 0.5 mm; y=100 -> (900-100)*0.01 = 8.0 mm
    assert raw_strokes[0].xy[0, 1] == pytest.approx(0.5, abs=1e-4)
    assert raw_strokes[0].xy[-1, 1] == pytest.approx(8.0, abs=1e-4)

    ir = graphics["水"].to_motor_ir(em_size_mm=10.24)
    assert validate_motor_ir(ir).passed
    assert ir.metadata["source_provenance"] == "canonical_template"
    draw_mask = ir.operation == int(Operation.DRAW)
    assert np.all(ir.observation[draw_mask, ChannelIndex.GEOMETRY] == Observation.INFERRED)
    assert np.all(ir.observation[draw_mask, ChannelIndex.DURATION] == Observation.UNAVAILABLE)
    mrec = makemeahanzi_to_manifest(graphics["水"], shard_path="shards/mmh.npz", dict_entry=dictionary["水"])
    assert mrec.measured_channels == []
    assert mrec.source_provenance == "canonical_template"


# ---------------------------------------------------------------------------
# 6. Gated Dataset Adapters (DCOH-120K, CASIA-onDo, SCUT-EPT)
# ---------------------------------------------------------------------------


def test_gated_adapters_missing_and_populated(tmp_path: Path) -> None:
    archives = tmp_path / "approved_archives"

    # Empty archives dir -> clean unavailable status & explicit exception
    statuses = inspect_all_gated_archives(archives)
    assert set(statuses.keys()) == {"dcoh_120k", "casia_ondo", "scut_ept"}
    assert all(not st.available for st in statuses.values())
    with pytest.raises(GatedArchiveUnavailableError):
        list(Dcoh120kAdapter(archives).iter_samples())

    # Populate tiny mock archives for all 3 gated datasets
    dcoh_dir = archives / "dcoh_120k"
    dcoh_dir.mkdir(parents=True)
    (dcoh_dir / "batch0.jsonl").write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "writer_id": "w007",
                "text": "实验报告",
                "strokes": [[[0, 0, 0], [50, 10, 40], [100, 5, 90]]],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    ondo_dir = archives / "casia_ondo"
    ondo_dir.mkdir(parents=True)
    (ondo_dir / "w012_page1.json").write_text(
        json.dumps(
            {
                "writer_id": "w012",
                "document_id": "page_001",
                "regions": [
                    {"text": "标题", "strokes": [[[0, 0], [40, 2], [80, 0]]]},
                    {"text": "公式", "strokes": [[[0, 60], [50, 65], [100, 60]]]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    scut_dir = archives / "scut_ept"
    scut_dir.mkdir(parents=True)
    (scut_dir / "labels.txt").write_text("page01/line_001.png\t加速度计算公式\tw099\n", encoding="utf-8")

    dcoh_samples = list(Dcoh120kAdapter(archives).iter_samples())
    assert len(dcoh_samples) == 1
    dcoh_ir = dcoh_samples[0].to_motor_ir()
    assert validate_motor_ir(dcoh_ir).passed
    assert dcoh_samples[0].to_manifest(split="train", shard_path="shards/dcoh.npz").license_tier == "gated_approved"

    ondo_samples = list(CasiaOnDoAdapter(archives).iter_samples())
    assert len(ondo_samples) == 1
    assert validate_motor_ir(ondo_samples[0].to_motor_ir()).passed
    assert ondo_samples[0].writer_id == "casia_ondo:w012"

    scut_samples = list(ScutEptAdapter(archives).iter_samples())
    assert len(scut_samples) == 1
    assert scut_samples[0].text == "加速度计算公式"
    assert scut_samples[0].to_manifest(split="train", shard_path="shards/scut.npz").writer_id == "scut_ept:w099"


# ---------------------------------------------------------------------------
# 7. Procedural Mixed-Document Generator (40/20/20/10/10 + Provenance Invariant)
# ---------------------------------------------------------------------------


def test_mixed_document_generator_all_categories_and_invariants() -> None:
    sampler = MixedDocumentSampler(seed=7, constituent_sources=["casia_olhwdb", "mathwriting"])

    for cat in DEFAULT_MIXTURE_RATIOS:
        doc = sampler.sample_category(cat)
        assert doc.category == cat
        assert doc.motor_ir.metadata["source_provenance"] == SYNTHETIC_PROVENANCE
        assert doc.manifest_entry.source_provenance == SYNTHETIC_PROVENANCE
        assert doc.manifest_entry.writer_id is None
        assert_synthetic_provenance(doc)

        # Every composed category must pass ALL 9 Frozen Contract v1.0 invariants!
        rep = validate(doc.document_graph, doc.motor_ir)
        assert rep.passed, f"Category {cat} failed validation: {rep.summary()} -> {[i.violations for i in rep.failed_invariants()]}"

    # Verify tampering provenance triggers hard failure
    tampered = sampler.sample_category("math")
    tampered.motor_ir.metadata["source_provenance"] = "real_single_writer"
    with pytest.raises(ValueError, match="synthetic_composed"):
        assert_synthetic_provenance(tampered)

    # Verify mixture sampling distribution matches 40/20/20/10/10 over 500 draws
    rng_sampler = MixedDocumentSampler(seed=2026)
    counts = {k: 0 for k in DEFAULT_MIXTURE_RATIOS}
    n_draws = 500
    for _ in range(n_draws):
        cat = str(rng_sampler.rng.choice(rng_sampler.categories, p=rng_sampler.probs))
        counts[cat] += 1
    for cat, expected in DEFAULT_MIXTURE_RATIOS.items():
        empirical = counts[cat] / n_draws
        assert abs(empirical - expected) < 0.06, f"{cat}: {empirical:.3f} vs {expected:.3f}"


# ---------------------------------------------------------------------------
# 8. Downloader, E01 Script, and Colab Orchestration Guards
# ---------------------------------------------------------------------------


def test_downloader_disk_guard_and_resumable_sha256(tmp_path: Path) -> None:
    # Disk guard refuses /home/... by default
    ok, _, msg = check_disk_safety(Path("/home/dianrobot/openwriting/raw_test"))
    assert ok is False
    assert "Refusing" in msg

    # Planning covers all 5 open datasets
    plan = plan_dataset_downloads(
        ["mathwriting", "makemeahanzi", "casia_hwdb2_line", "diffink_assets", "casia_olhwdb"],
        Path("/content/openwriting/raw"),
    )
    assert len(plan) >= 8

    # Serve a tiny file locally supporting HTTP Range resume
    serve_dir = tmp_path / "serve"
    serve_dir.mkdir()
    payload = b"OpenWriting-resumable-test-payload-" * 64
    (serve_dir / "tiny.bin").write_bytes(payload)
    good_sha = compute_sha256(serve_dir / "tiny.bin")

    class RangeHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            fpath = serve_dir / self.path.lstrip("/")
            data = fpath.read_bytes()
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                start = int(rng_hdr.split("=", 1)[1].split("-", 1)[0])
                chunk = data[start:]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/tiny.bin"
        dest = tmp_path / "dl" / "tiny.bin"
        dest.parent.mkdir(parents=True)
        # Pre-seed partial file to test HTTP 206 resume!
        (dest.with_suffix(".bin.part")).write_bytes(payload[:128])

        res = download_file_resumable(url, dest, expected_sha256=good_sha)
        assert res.status == "resumed"
        assert res.sha256 == good_sha
        assert dest.read_bytes() == payload

        # Cached second call skips re-download
        res2 = download_file_resumable(url, dest, expected_sha256=good_sha)
        assert res2.status == "cached_verified"

        # Bad checksum rejected cleanly
        dest_bad = tmp_path / "dl" / "bad.bin"
        res_bad = download_file_resumable(url, dest_bad, expected_sha256="0" * 64)
        assert res_bad.status == "failed"
        assert "SHA256 mismatch" in res_bad.error
    finally:
        server.shutdown()
        server.server_close()


def test_colab_orchestration_guards_parsing_and_checkpoint_sync(tmp_path: Path) -> None:
    sample_sessions = (
        "[nat-a100-a100-1213-215258] gpu-a100-s-usc1f0-26swkeuhfvyme | Hardware: A100 | Shape: Standard | Variant: GPU\n"
        "[nat-l4] gpu-l4-s-ass1a1-343y0uij8ndw7 | Hardware: L4 | Shape: Standard | Variant: GPU\n"
    )
    parsed = parse_colab_sessions_output(sample_sessions)
    assert len(parsed) == 2
    assert parsed[0].name == "nat-a100-a100-1213-215258" and parsed[0].hardware == "A100" and parsed[0].protected is True
    assert parsed[1].name == "nat-l4" and parsed[1].hardware == "L4" and parsed[1].protected is True

    bal, rate, active = parse_colab_usage_output(
        "Current balance: 2295.02 compute units\nUsage rate: 12.32/hr\nActive assignments: 2\n"
    )
    assert bal == pytest.approx(2295.02)
    assert rate == pytest.approx(12.32)
    assert active == 2

    # Protected sessions MUST be blocked by default
    with pytest.raises(PermissionError):
        assert_session_safe("nat-a100-a100-1213-215258")
    with pytest.raises(PermissionError):
        assert_session_safe("nat-l4")
    # Dedicated session allowed
    assert_session_safe("openwriting-a100")

    # Shell scripts enforce same protected-session guard and support --dry-run
    sync_sh = REPO_ROOT / "scripts" / "colab" / "sync_code.sh"
    setup_sh = REPO_ROOT / "scripts" / "colab" / "setup_colab_env.sh"

    p_block = subprocess.run(["bash", str(sync_sh), "-s", "nat-l4", "--dry-run"], capture_output=True, text=True)
    assert p_block.returncode == 3

    p_sync_dry = subprocess.run(["bash", str(sync_sh), "-s", "openwriting-a100", "--dry-run"], capture_output=True, text=True)
    assert p_sync_dry.returncode == 0
    assert "[DRY-RUN]" in p_sync_dry.stdout

    p_setup_dry = subprocess.run(["bash", str(setup_sh), "-s", "openwriting-a100", "--dry-run"], capture_output=True, text=True)
    assert p_setup_dry.returncode == 0
    assert "drivemount" in p_setup_dry.stdout

    # 15-minute atomic checkpoint sync verification
    src_ckpt = tmp_path / "nvme_ckpts"
    dst_ckpt = tmp_path / "drive_ckpts"
    src_ckpt.mkdir()
    (src_ckpt / "step_00010.pt").write_bytes(b"weights-v1")

    r1 = sync_checkpoints_once(src_ckpt, dst_ckpt, job_id="e01_run")
    assert r1.synced_files == ["step_00010.pt"]
    assert (dst_ckpt / "checkpoint_checksums.json").exists()

    # Unchanged file skipped on second sync
    r2 = sync_checkpoints_once(src_ckpt, dst_ckpt, job_id="e01_run")
    assert r2.synced_files == []
    assert r2.skipped_unchanged == ["step_00010.pt"]

    # Updated file re-synced atomically with updated SHA256
    (src_ckpt / "step_00010.pt").write_bytes(b"weights-v2-updated")
    r3 = sync_checkpoints_once(src_ckpt, dst_ckpt, job_id="e01_run")
    assert r3.synced_files == ["step_00010.pt"]
    assert (dst_ckpt / "step_00010.pt").read_bytes() == b"weights-v2-updated"

    # Wrapper script includes 900s sync loop & trap cleanup
    wrapper = build_remote_job_wrapper_script(job_id="train_mc", command="python3 train.py")
    assert "sleep 900" in wrapper
    assert "trap cleanup EXIT" in wrapper


def test_cli_scripts_smoke() -> None:
    """Verify CLI entrypoints for E01 benchmark, downloader dry-run, and colab verify-sync."""
    p_e01 = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/datasets/run_e01_representation.py"), "--synthetic", "--num-samples", "10"],
        capture_output=True,
        text=True,
        check=True,
    )
    e01_data = json.loads(p_e01.stdout)
    assert e01_data["e01_all_gates_pass"] is True
    assert e01_data["median_geom_err_norm"] < 0.01

    p_dl = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/datasets/download_open_datasets.py"), "--dataset", "all", "--dry-run", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    dl_data = json.loads(p_dl.stdout)
    assert len(dl_data) >= 8
    assert all(item["status"] == "dry_run" for item in dl_data)

    p_vs = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/colab/run_colab_job.py"), "verify-sync", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    vs_data = json.loads(p_vs.stdout)
    assert vs_data["passed"] is True


def test_human_vs_ai_data_builder_and_leakage_guard(tmp_path: Path) -> None:
    """Verify font tofu check, blank/lined/grid AI page -> (96, 512) slicing, and zero-overlap manifest."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_human_vs_ai_data",
        REPO_ROOT / "scripts/datasets/build_human_vs_ai_data.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Invalid font rejected cleanly
    bad_font = tmp_path / "fake.ttf"
    bad_font.write_bytes(b"not a real ttf font")
    assert mod.verify_cjk_font(bad_font) is False

    # 2. Blank, lined, and grid pages slice into clean (96, 512) [0, 1] strips
    for style, seed in (("blank", 11), ("lined", 12), ("grid", 13)):
        page = tmp_path / f"page_{style}.png"
        mod._make_synthetic_ai_page(page, paper_style=style, seed=seed)
        from PIL import Image

        with Image.open(page) as im:
            strips = mod.slice_page_to_line_strips(im, max_windows_per_line=4)
        assert len(strips) >= 6, f"Expected >=6 strips on {style} page, got {len(strips)}"
        for st in strips:
            assert st.shape == (96, 512)
            assert st.dtype == np.float32
            assert float(st.min()) >= 0.0 and float(st.max()) <= 1.0
            assert float(st.mean()) > 0.008

    # 3. Leakage guard catches model or page overlap between train_ai and eval_ai
    tr_rec = [{"page_sha256": "aaa", "source_model": "nano2"}]
    ev_rec_ok = [{"page_sha256": "bbb", "source_model": "nano3"}]
    audit = mod.audit_ai_split_disjointness(tr_rec, ev_rec_ok)
    assert audit["passed"] is True

    with pytest.raises(ValueError, match="Leakage detected"):
        mod.audit_ai_split_disjointness(tr_rec, [{"page_sha256": "aaa", "source_model": "nano3"}])
    with pytest.raises(ValueError, match="Leakage detected"):
        mod.audit_ai_split_disjointness(tr_rec, [{"page_sha256": "ccc", "source_model": "nano2"}])

    # 4. CLI --smoke end-to-end check
    raw_dir = tmp_path / "smoke_raw"
    out_dir = tmp_path / "smoke_out"
    p_smoke = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts/datasets/build_human_vs_ai_data.py"),
            "--smoke",
            "--raw-dir",
            str(raw_dir),
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    smoke_summary = json.loads(p_smoke.stdout)
    assert smoke_summary["smoke"] is True
    assert smoke_summary["disjoint_passed"] is True
    assert smoke_summary["train_ai_strips"] >= 12
    assert smoke_summary["eval_ai_strips"] >= 6
    assert (out_dir / "train_ai_strips.npz").exists()
    assert (out_dir / "eval_ai_strips.npz").exists()
    assert (out_dir / "human_vs_ai_manifest.json").exists()
