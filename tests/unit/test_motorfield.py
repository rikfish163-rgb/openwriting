"""Unit tests for OpenWriting shared backbone and Route C — MotorField."""

from __future__ import annotations

import ast
import copy
import inspect
import json
import math
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from openwriting.compiler import compile_full_physics_lab_report, compile_physics_lab_report
from openwriting.contracts import (
    ChannelIndex,
    ConstraintFlag,
    DocumentGraphBuilder,
    EdgeType,
    MotorIR,
    NodeType,
    Observation,
    Operation,
    WriterPosterior,
    make_sample_document_graph,
    make_sample_motor_ir,
    make_sample_writer_posterior,
    validate,
)
from openwriting.models.motorfield import (
    MotorFieldConfig,
    MotorFieldModel,
    MotorFieldTrainer,
    TrainConfig,
    find_eligible_prose_boundaries,
    make_synthetic_training_batch,
)
from openwriting.models.shared import (
    GraphEncoderConfig,
    MaskedMotorLoss,
    StrokeBank,
    Typed2DGraphEncoder,
    WriterConditioning,
    WriterConditioningConfig,
    WritingStateAndPolicy,
    WritingStateConfig,
)
import openwriting.models.shared.writer_conditioning as wc_mod


def _make_repeated_char_graph(char: str = "匀", count: int = 6) -> object:
    b = DocumentGraphBuilder(metadata={"title": "repeated_char_test"})
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 297.0], parent_id=-1)
    line = b.add_node(NodeType.LINE, [20.0, 40.0, 140.0, 52.0], parent_id=page)
    prev = None
    for i in range(count):
        x0 = 22.0 + i * 10.0
        nid = b.add_node(
            NodeType.GLYPH,
            [x0, 41.0, x0 + 8.0, 50.0],
            parent_id=line,
            content=char,
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
        )
        if prev is not None:
            b.add_edge(prev, nid, EdgeType.NEXT)
        prev = nid
    return b.build()


def _normalized_glyph_strokes(graph, motor_ir: MotorIR, nid: int) -> np.ndarray:
    segs = np.flatnonzero((motor_ir.node_id == nid) & motor_ir.is_contact_mask())
    assert len(segs) > 0, f"No contact segments for node {nid}"
    box = graph.box_xyxy_mm[nid]
    w = max(float(box[2] - box[0]), 1e-3)
    h = max(float(box[3] - box[1]), 1e-3)
    bez = motor_ir.bezier_mm[segs].copy()
    bez[..., 0] = (bez[..., 0] - box[0]) / w
    bez[..., 1] = (bez[..., 1] - box[1]) / h
    return bez


def test_parameter_counts_budget() -> None:
    """Verify full MotorField budget (~50M), GraphEncoder (~8M), and compact tiny preset."""
    full_model = MotorFieldModel(MotorFieldConfig.from_preset("full"))
    bd = full_model.parameter_breakdown()
    assert 45_000_000 <= bd["total"] <= 55_000_000, f"Expected ~50M full budget, got {bd['total']:,}"
    assert 6_000_000 <= bd["graph_encoder"] <= 10_500_000, f"Expected ~8M graph encoder, got {bd['graph_encoder']:,}"

    tiny_model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    tiny_total = tiny_model.parameter_breakdown()["total"]
    assert 1_000_000 <= tiny_total <= 5_000_000, f"Unexpected tiny preset size: {tiny_total:,}"


def test_writer_conditioning_isolation_and_uncertainty() -> None:
    """WriterConditioning never imports enrollment and handles zero evidence cleanly."""
    tree = ast.parse(inspect.getsource(wc_mod))
    imported_modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    assert not any("enrollment" in mod for mod in imported_modules), (
        f"WriterConditioning must never depend on enrollment internals, found {imported_modules}"
    )

    wc = WriterConditioning(WriterConditioningConfig.from_preset("tiny"))
    wc.eval()

    w_high = make_sample_writer_posterior(batch_size=1, seed=7)
    w_zero = WriterPosterior(
        global_mean=np.zeros_like(w_high.to_numpy().global_mean),
        global_logvar=np.full_like(w_high.to_numpy().global_logvar, 1.5),
        gesture_mean=np.zeros_like(w_high.to_numpy().gesture_mean),
        gesture_logvar=np.full_like(w_high.to_numpy().gesture_logvar, 1.5),
        gesture_evidence=np.zeros_like(w_high.to_numpy().gesture_evidence),
        rhythm=np.zeros_like(w_high.to_numpy().rhythm),
        constraint_style=np.zeros_like(w_high.to_numpy().constraint_style),
        quality=np.full_like(w_high.to_numpy().quality, 0.2),
    )

    with torch.no_grad():
        c_high = wc(w_high)
        c_zero = wc(w_zero)

    assert torch.all(torch.isfinite(c_zero.global_cond))
    assert torch.all(torch.isfinite(c_zero.gesture_tokens))
    assert float(c_zero.gesture_gate.abs().max().item()) == 0.0
    assert float(c_high.gesture_gate.mean().item()) > 0.1
    assert float(c_zero.epistemic_uncertainty.item()) > float(c_high.epistemic_uncertainty.item())


def test_writing_state_constraint_policy_and_autocorrelation() -> None:
    """Breakthrough II: cell squeezing, join suppression, and coherent positive lag-1 autocorrelation."""
    g_enc_mod = Typed2DGraphEncoder(GraphEncoderConfig.from_preset("tiny")).eval()
    w_cond_mod = WriterConditioning(WriterConditioningConfig.from_preset("tiny")).eval()
    ws_mod = WritingStateAndPolicy(WritingStateConfig.from_preset("tiny")).eval()

    # Build graph comparing an open prose line vs narrow table cell & superscript
    b = DocumentGraphBuilder()
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 297.0], parent_id=-1)
    line = b.add_node(NodeType.LINE, [20.0, 20.0, 180.0, 32.0], parent_id=page)
    prose_ids = []
    for i in range(12):
        gid = b.add_node(
            NodeType.GLYPH,
            [22.0 + i * 9.0, 21.0, 29.0 + i * 9.0, 30.0],
            parent_id=line,
            content="匀",
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
        )
        if prose_ids:
            b.add_edge(prose_ids[-1], gid, EdgeType.NEXT)
        prose_ids.append(gid)

    table = b.add_node(NodeType.TABLE, [20.0, 50.0, 80.0, 70.0], parent_id=page)
    cell = b.add_node(NodeType.CELL, [20.0, 50.0, 26.0, 62.0], parent_id=table, constraints=ConstraintFlag.LOCK_BOX)
    cell_glyph = b.add_node(
        NodeType.GLYPH,
        [20.5, 52.0, 23.5, 60.0],  # narrow 3mm wide x 8mm tall inside table cell
        parent_id=cell,
        content="5",
        constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN | ConstraintFlag.LOCK_BOX,
    )
    graph = b.build()
    writer = make_sample_writer_posterior(batch_size=1, seed=11)

    gen = torch.Generator(device="cpu").manual_seed(42)
    with torch.no_grad():
        ge = g_enc_mod(graph)
        wc = w_cond_mod(writer)
        out = ws_mod(ge, wc, generator=gen, imperfections={"cell_squeeze": 0.6})

    # Narrow table cell glyph should squeeze horizontally and suppress cursive join tendency
    prose_idx = prose_ids[0]
    assert float(out.policy.aspect_squeeze[0, cell_glyph]) < float(out.policy.aspect_squeeze[0, prose_idx])
    assert float(out.policy.join_tendency[0, cell_glyph]) < float(out.policy.join_tendency[0, prose_idx])

    # Multi-timescale writing state must evolve smoothly (positive lag-1 cosine similarity)
    h_prose = out.state_seq[0, prose_ids, :]  # [12, D]
    cos_lag1 = torch.nn.functional.cosine_similarity(h_prose[:-1], h_prose[1:], dim=-1).mean().item()
    assert cos_lag1 > 0.4, f"Expected coherent writing state (lag-1 cos > 0.4), got {cos_lag1:.3f}"
    # Yet distinct across positions (not constant!)
    diff_norm = float((h_prose[0] - h_prose[-1]).norm().item())
    assert diff_norm > 1e-2


def test_stroke_bank_variants_and_makemeahanzi_loader(tmp_path: Path) -> None:
    """Verify multi-variant StrokeBank, MakeMeAHanzi JSONL ingestion, and procedural strokes."""
    bank = StrokeBank(num_variants=4)
    for ch in ("实", "验", "匀", "Δ", "5", "v", "龘"):  # includes unseen CJK fallback '龘'
        variants = bank.get_variants(ch)
        assert len(variants) == 4
        # Variants 0 and 1 must be structurally distinct
        assert not np.allclose(variants[0].bezier, variants[1].bezier)
        for v in variants:
            assert v.bezier.ndim == 3 and v.bezier.shape[1:] == (4, 2)
            assert np.all((v.gesture_family >= 0) & (v.gesture_family < 96))

    # Test MakeMeAHanzi JSONL loading
    mmh_file = tmp_path / "graphics.txt"
    sample_rec = {
        "character": "测",
        "strokes": [],
        "medians": [
            [[150, 750], [260, 620]],
            [[400, 800], [400, 120]],
            [[400, 800], [820, 800], [800, 150]],
        ],
    }
    mmh_file.write_text(json.dumps(sample_rec, ensure_ascii=False) + "\n", encoding="utf-8")
    loaded = bank.load_makemeahanzi(mmh_file)
    assert loaded == 1
    v_loaded = bank.get_variants("测")
    assert len(v_loaded) == 4
    assert int(v_loaded[0].stroke_id.max()) + 1 == 3


def test_masked_motor_loss_strict_measured_only() -> None:
    """Strict invariant: ONLY Observation.MEASURED channels may contribute supervised loss."""
    criterion = MaskedMotorLoss()
    n_seg = 12
    pred = {
        "bezier_mm": torch.randn(n_seg, 4, 2, requires_grad=True),
        "duration_ms": torch.full((n_seg,), 80.0, requires_grad=True),
        "time_warp": torch.tensor([[0.0, 0.3, 0.7, 1.0]] * n_seg, requires_grad=True),
        "pressure": torch.full((n_seg, 4), 0.6, requires_grad=True),
        "tilt_xy": torch.full((n_seg, 4, 2), 0.1, requires_grad=True),
        "nib_angle": torch.full((n_seg, 4), 0.2, requires_grad=True),
        "operation": torch.full((n_seg,), int(Operation.DRAW), dtype=torch.long),
    }

    obs = torch.full((n_seg, 7), int(Observation.UNAVAILABLE), dtype=torch.long)
    obs[:, int(ChannelIndex.GEOMETRY)] = int(Observation.MEASURED)
    obs[:4, int(ChannelIndex.PRESSURE)] = int(Observation.INFERRED)
    obs[4:8, int(ChannelIndex.PRESSURE)] = int(Observation.GENERATED)
    # No segment has MEASURED pressure or tilt!

    tgt_clean = {
        "bezier_mm": pred["bezier_mm"].detach() + 0.2,
        "duration_ms": torch.full((n_seg,), 90.0),
        "time_warp": torch.tensor([[0.0, 0.33, 0.67, 1.0]] * n_seg),
        "pressure": torch.full((n_seg, 4), 0.5),
        "tilt_xy": torch.full((n_seg, 4, 2), 0.0),
        "nib_angle": torch.full((n_seg, 4), 0.0),
        "observation": obs,
        "operation": pred["operation"],
    }
    tgt_corrupted = copy.deepcopy(tgt_clean)
    tgt_corrupted["pressure"] = torch.full((n_seg, 4), 999.0)
    tgt_corrupted["tilt_xy"] = torch.full((n_seg, 4, 2), -888.0)
    tgt_corrupted["nib_angle"] = torch.full((n_seg, 4), 123.0)
    tgt_corrupted["duration_ms"] = torch.full((n_seg,), 99999.0)

    out_a = criterion(pred, tgt_clean)
    out_b = criterion(pred, tgt_corrupted)

    assert float(out_a["l_pressure"]) == 0.0
    assert float(out_a["l_tilt"]) == 0.0
    assert float(out_a["l_time"]) == 0.0
    assert torch.allclose(out_a["loss"], out_b["loss"], atol=1e-7)

    # Now mark pressure MEASURED on half the segments and verify pressure loss activates
    obs_meas = obs.clone()
    obs_meas[:6, int(ChannelIndex.PRESSURE)] = int(Observation.MEASURED)
    tgt_meas = dict(tgt_clean)
    tgt_meas["observation"] = obs_meas
    out_c = criterion(pred, tgt_meas)
    assert float(out_c["l_pressure"]) > 0.0
    assert float(out_c["measured_frac_pressure"]) == pytest.approx(0.5)


def test_vertical_slice_generation_passes_all_9_invariants(tmp_path: Path) -> None:
    """Vertical slice (sample fixture + full compiled physics lab report) passes all 9 invariants."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    writer = make_sample_writer_posterior(batch_size=1, seed=42)

    graphs = [
        ("fixture_no_corr", make_sample_document_graph(seed=42, include_correction=False)),
        ("fixture_with_corr", make_sample_document_graph(seed=42, include_correction=True)),
        ("compiled_physics_report", compile_physics_lab_report()),
    ]
    for label, graph in graphs:
        motor_ir = model.generate(graph, writer, seed=42)
        report = validate(graph, motor_ir)
        assert report.passed, f"{label} failed validation: {report.summary()} -> {report.failed_invariants()}"
        assert report.metrics["realization_rate"] == 1.0
        assert report.metrics["table_cell_assignment_rate"] == 1.0
        assert report.metrics["max_plot_anchor_error_ticks"] <= 0.05
        assert report.metrics["nan_count"] == 0
        assert report.metrics["negative_duration_count"] == 0
        assert report.metrics["pen_up_nonzero_pressure_count"] == 0
        assert np.all(motor_ir.observation == int(Observation.GENERATED))

        # Check round-trip .npz serialization preserves exact equality
        npz_path = tmp_path / f"{label}.npz"
        motor_ir.save_npz(npz_path)
        reloaded = MotorIR.load_npz(npz_path)
        assert motor_ir.equals(reloaded)


def test_fixed_seed_determinism_and_seed_variation() -> None:
    """Fixed seed must produce bitwise-identical MotorIR; different seeds must vary naturally."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    graph = make_sample_document_graph(seed=42)
    writer = make_sample_writer_posterior(batch_size=1, seed=42)

    ir_a = model.generate(graph, writer, seed=2026)
    ir_b = model.generate(graph, writer, seed=2026)
    ir_c = model.generate(graph, writer, seed=9999)

    assert ir_a.equals(ir_b), "Same seed must produce identical MotorIR"
    assert validate(graph, ir_c).passed
    # Different seeds produce distinct outputs (either different variant count or distinct bezier/timing)
    same_shape = ir_a.bezier_mm.shape == ir_c.bezier_mm.shape
    if same_shape:
        assert not np.allclose(ir_a.bezier_mm, ir_c.bezier_mm)
    else:
        assert ir_a.num_segments != ir_c.num_segments


def test_repeated_character_variation_and_e04_ablation() -> None:
    """Repeated occurrences of the same character show realistic non-zero variation (and E04 works)."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    graph = _make_repeated_char_graph("匀", count=6)
    writer_a = make_sample_writer_posterior(batch_size=1, seed=1)
    writer_b = make_sample_writer_posterior(batch_size=1, seed=77)
    glyph_ids = graph.nodes_of_type(NodeType.GLYPH).tolist()

    # Check both full contextual variant selection AND E04 canonical-only ablation
    for force_canonical in (False, True):
        ir = model.generate(
            graph,
            writer_a,
            seed=42,
            imperfections={"force_canonical": force_canonical},
        )
        assert validate(graph, ir).passed
        occ_strokes = [_normalized_glyph_strokes(graph, ir, nid) for nid in glyph_ids]
        pairwise_diffs = []
        for i in range(len(occ_strokes)):
            for j in range(i + 1, len(occ_strokes)):
                if occ_strokes[i].shape == occ_strokes[j].shape:
                    pairwise_diffs.append(float(np.mean(np.abs(occ_strokes[i] - occ_strokes[j]))))
                else:
                    # Different structural variant selected -> non-zero structural diversity
                    pairwise_diffs.append(0.05)
        mean_diff = float(np.mean(pairwise_diffs))
        assert 5e-4 < mean_diff < 0.25, (
            f"force_canonical={force_canonical}: expected realistic bounded repeated-char "
            f"variation in (5e-4, 0.25), got {mean_diff:.5f}"
        )

    # Distinct writers produce distinct geometry & kinematics under fixed canonical skeleton
    ir_w1 = model.generate(graph, writer_a, seed=42, imperfections={"force_canonical": True})
    ir_w2 = model.generate(graph, writer_b, seed=42, imperfections={"force_canonical": True})
    assert float(np.mean(np.abs(ir_w1.bezier_mm - ir_w2.bezier_mm))) > 1e-3
    assert float(np.mean(np.abs(ir_w1.duration_ms - ir_w2.duration_ms))) > 1e-2


def test_controllable_human_imperfections() -> None:
    """Baseline wobble, cell squeezing, and CROSS_OUT corrections work cleanly and pass all invariants."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    graph = make_sample_document_graph(seed=42, include_correction=True)
    writer = make_sample_writer_posterior(batch_size=1, seed=42)

    ir_neat = model.generate(
        graph,
        writer,
        seed=42,
        imperfections={
            "baseline_wobble": 0.0,
            "cell_squeeze": 0.0,
            "cross_out_style": "double_strike",
            "force_canonical": True,
        },
    )
    ir_imp = model.generate(
        graph,
        writer,
        seed=42,
        imperfections={
            "baseline_wobble": 1.0,
            "cell_squeeze": 1.0,
            "cross_out_style": "wave",
            "force_canonical": True,
        },
    )

    rep_neat = validate(graph, ir_neat)
    rep_imp = validate(graph, ir_imp)
    assert rep_neat.passed, rep_neat.summary()
    assert rep_imp.passed, rep_imp.summary()

    # Explicit CROSS_OUT segments must be present and valid
    assert int(np.sum(ir_neat.operation == int(Operation.CROSS_OUT))) >= 2
    assert int(np.sum(ir_imp.operation == int(Operation.CROSS_OUT))) >= 1
    assert ir_neat.num_segments != ir_imp.num_segments or not np.allclose(
        ir_neat.bezier_mm, ir_imp.bezier_mm
    )


def test_training_smoke_step_fp32_and_bf16() -> None:
    """1-step forward/backward smoke test in FP32 and BF16 verifying gradients across all submodules."""
    data = make_synthetic_training_batch(num_samples=2, seed=42)
    graph, writer, target_ir = data[0]

    for use_bf16 in (False, True):
        model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
        device_str = "cuda" if (use_bf16 and torch.cuda.is_available()) else "cpu"
        cfg = TrainConfig(
            preset="tiny",
            lr=3e-4,
            max_steps=10,
            warmup_steps=2,
            use_bf16=use_bf16,
            device=device_str,
            seed=42,
        )
        trainer = MotorFieldTrainer(model, cfg)

        # Snapshot a parameter before step to verify update
        before = model.deformation_field.delta_local_head[-1].weight.detach().clone()
        metrics = trainer.train_step(graph, writer, target_ir)

        assert np.isfinite(metrics["loss"]) and metrics["loss"] > 0.0
        assert np.isfinite(metrics["grad_norm"]) and metrics["grad_norm"] > 0.0
        assert metrics["step"] == 1.0
        after = model.deformation_field.delta_local_head[-1].weight.detach()
        assert not torch.allclose(before, after)
        if device_str == "cuda":
            assert metrics["peak_vram_mb"] > 0.0

        # Confirm gradients flowed into every core submodule during backward
        if not use_bf16:
            model.zero_grad(set_to_none=True)
            loss_dict = model.compute_loss(graph, writer, target_ir, seed=42)
            loss_dict["loss"].backward()
            for sub_name in (
                "graph_encoder",
                "writer_conditioning",
                "writing_state",
                "variant_selector",
                "deformation_field",
                "boundary_ligature",
                "dynamics_head",
            ):
                sub_mod = getattr(model, sub_name)
                has_grad = any(
                    p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
                    for p in sub_mod.parameters()
                )
                assert has_grad, f"Submodule {sub_name} received zero gradients!"


def test_checkpoint_interrupt_and_resume_equivalence(tmp_path: Path) -> None:
    """Interrupt after step 2, restore model+optimizer+scheduler+RNG, and match uninterrupted run."""
    data = make_synthetic_training_batch(num_samples=4, seed=101)
    base_model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    init_state = copy.deepcopy(base_model.state_dict())

    # Uninterrupted run: 4 steps
    model_full = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    model_full.load_state_dict(init_state)
    cfg_full = TrainConfig(
        preset="tiny",
        lr=3e-4,
        max_steps=20,
        warmup_steps=4,
        use_bf16=False,
        device="cpu",
        seed=77,
        checkpoint_dir=str(tmp_path / "full"),
    )
    trainer_full = MotorFieldTrainer(model_full, cfg_full)
    hist_full = trainer_full.fit(data, num_steps=4)

    # Interrupted run: 2 steps -> save checkpoint -> fresh trainer -> load -> 2 more steps
    model_part = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    model_part.load_state_dict(init_state)
    cfg_part = TrainConfig(
        preset="tiny",
        lr=3e-4,
        max_steps=20,
        warmup_steps=4,
        use_bf16=False,
        device="cpu",
        seed=77,
        checkpoint_dir=str(tmp_path / "resumed"),
        checkpoint_interval_sec=0.01,  # verify periodic timer trigger
    )
    trainer_part = MotorFieldTrainer(model_part, cfg_part)
    hist_1 = trainer_part.fit(data, num_steps=2)
    ckpt_path = trainer_part.save_checkpoint(tmp_path / "resumed" / "interrupt.pt")
    assert ckpt_path.exists()

    # Simulate periodic 15-min timer firing
    time.sleep(0.02)
    periodic_path = trainer_part.maybe_periodic_checkpoint()
    assert periodic_path is not None and periodic_path.exists()

    # Fresh trainer resumes from checkpoint
    model_res = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    trainer_res = MotorFieldTrainer(model_res, cfg_part)
    trainer_res.load_checkpoint(ckpt_path)
    assert trainer_res.step == 2
    hist_2 = trainer_res.fit(data, num_steps=2)

    assert trainer_res.step == trainer_full.step == 4
    hist_combined = hist_1 + hist_2
    for step_idx in range(4):
        assert hist_combined[step_idx]["loss"] == pytest.approx(
            hist_full[step_idx]["loss"], rel=1e-5, abs=1e-6
        )
        assert hist_combined[step_idx]["lr"] == pytest.approx(
            hist_full[step_idx]["lr"], rel=1e-7, abs=1e-9
        )

    for (k1, v1), (k2, v2) in zip(
        model_full.state_dict().items(), model_res.state_dict().items()
    ):
        assert k1 == k2
        assert torch.allclose(v1, v2, atol=1e-6), f"Weight mismatch after resume on {k1}"


def test_stroke_bank_real_casia_mathwriting_clustering_and_cache(tmp_path: Path) -> None:
    """Verify real MakeMeAHanzi, CASIA .pot K-medoid clustering, MathWriting symbols, and .npz cache."""
    from openwriting.data import PotSample, write_pot_file

    # 1. Real-format MakeMeAHanzi graphics.txt
    mmh_dir = tmp_path / "makemeahanzi"
    mmh_dir.mkdir()
    mmh_rec = {
        "character": "实",
        "strokes": [],
        "medians": [[[480, 800], [540, 680]], [[220, 660], [820, 660]], [[180, 260], [840, 280]]],
    }
    (mmh_dir / "graphics.txt").write_text(json.dumps(mmh_rec, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. Real-format CASIA-OLHWDB .pot files (3 train writers + 1 held-out val writer)
    casia_dir = tmp_path / "casia"
    casia_dir.mkdir()
    for wid_idx, n_strokes in [(0, 2), (1, 3), (2, 4), (99, 5)]:
        strokes = [
            np.array([[10 + k * 5, 10 + k * 15], [50, 15 + k * 15], [90 - k * 3, 20 + k * 15]], dtype=np.float64)
            for k in range(n_strokes)
        ]
        write_pot_file(
            casia_dir / f"w{wid_idx:03d}.pot",
            [PotSample(tag="匀", strokes=strokes, writer_id=f"casia_olhwdb:w{wid_idx:03d}")],
        )

    # 3. Real-format MathWriting InkML symbols (Δ, π, μ, Ω, 5)
    mw_dir = tmp_path / "mathwriting"
    mw_dir.mkdir()
    for sid, lbl, pts in [
        ("delta_a", r"\Delta", "50 10 0.0, 15 85 0.05, 85 85 0.10, 50 10 0.15"),
        ("delta_b", r"\Delta", "52 14 0.0, 18 82 0.06, 80 86 0.12, 52 14 0.18"),
        ("pi_a", r"\pi", "18 35 0.0, 82 35 0.07"),
        ("mu_a", r"\mu", "24 30 0.0, 22 90 0.08, 68 65 0.16"),
        ("omega_a", r"\Omega", "15 85 0.0, 35 85 0.04, 50 15 0.12, 65 85 0.20, 85 85 0.25"),
        ("digit5", "5", "75 15 0.0, 25 15 0.04, 24 48 0.09, 68 60 0.15, 25 85 0.22"),
    ]:
        (mw_dir / f"{sid}.inkml").write_text(
            f'<ink xmlns="http://www.w3.org/2003/InkML">'
            f'<traceFormat><channel name="X"/><channel name="Y"/><channel name="T" units="s"/></traceFormat>'
            f'<annotation type="sampleId">{sid}</annotation>'
            f'<annotation type="normalizedLabel">{lbl}</annotation>'
            f'<trace id="0">{pts}</trace></ink>',
            encoding="utf-8",
        )

    cache_path = tmp_path / "bank_cache.npz"
    train_writers = {"casia_olhwdb:w000", "casia_olhwdb:w001", "casia_olhwdb:w002"}
    bank = StrokeBank.from_real_datasets(
        num_variants=4,
        makemeahanzi_path=mmh_dir,
        casia_path=casia_dir,
        mathwriting_path=mw_dir,
        cache_path=cache_path,
        writer_filter=train_writers,
    )
    stats = bank.stats()
    assert stats["makemeahanzi_chars"] == 1
    assert stats["casia_clustered_chars"] == 1
    assert stats["mathwriting_clustered_symbols"] == 5
    assert bank.has_real_variants("匀")
    for sym in ("Δ", "π", "μ", "Ω", "5"):
        assert bank.has_real_variants(sym), f"Expected real MathWriting variant for {sym}"
    # Held-out writer w099 (5 strokes) must NOT have leaked into '匀' clusters!
    yun_variants = bank.get_variants("匀")
    for v in yun_variants[:3]:
        assert int(v.stroke_id.max()) + 1 <= 4
    assert (
        yun_variants[0].bezier.shape != yun_variants[1].bezier.shape
        or not np.allclose(yun_variants[0].bezier, yun_variants[1].bezier)
    )

    # Verify exact .npz cache round-trip
    assert cache_path.exists()
    reloaded = StrokeBank.from_real_datasets(num_variants=4, cache_path=cache_path)
    assert reloaded.stats() == stats
    assert np.allclose(reloaded.get_variants("匀")[0].bezier, yun_variants[0].bezier)
    assert np.allclose(reloaded.get_variants("Ω")[0].bezier, bank.get_variants("Ω")[0].bezier)


def test_compute_variant_loss_and_e04_canonical_ablation() -> None:
    """Verify StrokeBank-backed variant loss and E04 canonical-only ablation mode."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    data = make_synthetic_training_batch(num_samples=1, seed=42)
    graph, writer, target_ir = data[0]

    out_full = model.compute_variant_loss(graph, writer, target_ir, seed=42, ablation_canonical_only=False)
    assert torch.isfinite(out_full["loss"]) and float(out_full["loss"]) > 0.0
    assert torch.isfinite(out_full["l_chamfer"]) and float(out_full["l_chamfer"]) > 0.0
    assert torch.isfinite(out_full["l_variant"]) and float(out_full["l_variant"]) > 0.0
    out_full["loss"].backward()
    has_vs_grad = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.variant_selector.parameters()
    )
    assert has_vs_grad, "VariantSelector must receive non-zero gradients in full multi-variant mode"

    model.zero_grad(set_to_none=True)
    out_canon = model.compute_variant_loss(graph, writer, target_ir, seed=42, ablation_canonical_only=True)
    assert torch.isfinite(out_canon["loss"]) and float(out_canon["loss"]) > 0.0
    assert float(out_canon["l_variant"]) == 0.0


def test_u2_boundary_ligature_module_and_full_physics_report() -> None:
    """U2: Verify BoundInk-inspired prose ligatures/kerning, zero false ligatures, and 9/9 full-report pass."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"))
    writer = make_sample_writer_posterior(batch_size=1, seed=42)
    full_graph = compile_full_physics_lab_report()

    # 1. Generate full university physics lab report with active ligatures
    ir_lig = model.generate(
        full_graph,
        writer,
        seed=42,
        imperfections={"ligature_strength": 1.2},
    )
    rep_lig = validate(full_graph, ir_lig)
    assert rep_lig.passed, f"Full report with U2 failed: {rep_lig.summary()} -> {rep_lig.failed_invariants()}"
    assert rep_lig.metrics["realization_rate"] == 1.0
    assert rep_lig.metrics["table_cell_assignment_rate"] == 1.0
    assert rep_lig.metrics["max_plot_anchor_error_ticks"] <= 0.05
    assert rep_lig.metrics["pen_up_nonzero_pressure_count"] == 0

    bstats = ir_lig.metadata.get("boundary_ligature", {})
    assert bstats.get("eligible_boundaries", 0) > 100, f"Expected >100 prose boundaries, got {bstats}"
    assert bstats.get("visible_ligatures", 0) > 0, f"Expected visible prose ligatures, got {bstats}"

    # 2. Strict zero-false-ligature check: NO boundary may touch table/math/plot/locked/cross-line nodes
    forbidden_types = {
        int(NodeType.TABLE),
        int(NodeType.CELL),
        int(NodeType.PLOT),
        int(NodeType.AXIS),
        int(NodeType.TICK),
        int(NodeType.CURVE),
        int(NodeType.MARKER),
        int(NodeType.FORMULA),
        int(NodeType.FRACTION),
        int(NodeType.ROOT),
        int(NodeType.SUPERSCRIPT),
        int(NodeType.SUBSCRIPT),
        int(NodeType.MATRIX),
        int(NodeType.CORRECTION),
    }
    pairs = find_eligible_prose_boundaries(full_graph, ir_lig.node_id, ir_lig.operation)
    assert len(pairs) > 100
    for bp in pairs:
        assert int(full_graph.node_type[bp.prev_node_id]) == int(NodeType.GLYPH)
        assert int(full_graph.node_type[bp.next_node_id]) == int(NodeType.GLYPH)
        assert int(full_graph.parent_id[bp.prev_node_id]) == int(full_graph.parent_id[bp.next_node_id])
        assert int(full_graph.node_type[bp.parent_line_id]) == int(NodeType.LINE)
        for nid in (bp.prev_node_id, bp.next_node_id):
            assert not full_graph.has_flag(nid, ConstraintFlag.TEMPLATE_LOCKED)
            assert not full_graph.has_flag(nid, ConstraintFlag.LOCK_BOX)
            assert not full_graph.has_flag(nid, ConstraintFlag.PRESERVE_NUMERIC)
            cur = nid
            while 0 <= cur < full_graph.num_nodes:
                assert int(full_graph.node_type[cur]) not in forbidden_types
                cur = int(full_graph.parent_id[cur])

    # 3. Turning ligature_strength=0.0 disables visible *牵丝* bridges cleanly while staying 9/9 valid
    ir_nolig = model.generate(
        full_graph,
        writer,
        seed=42,
        imperfections={"ligature_strength": 0.0},
    )
    assert validate(full_graph, ir_nolig).passed
    assert ir_nolig.metadata["boundary_ligature"]["visible_ligatures"] == 0

    # 4. Fixed-seed determinism & E04 force_canonical=True compatibility on full report
    ir_lig_b = model.generate(
        full_graph,
        writer,
        seed=42,
        imperfections={"ligature_strength": 1.2},
    )
    assert ir_lig.equals(ir_lig_b)
    ir_e04 = model.generate(
        full_graph,
        writer,
        seed=42,
        imperfections={"force_canonical": True},
    )
    assert validate(full_graph, ir_e04).passed


def test_stroke_bank_punctuation_aspect_and_real_data_sanitization(tmp_path: Path) -> None:
    """Verify `.` never stretches into `/`, narrow chars preserve aspect, and noisy CASIA/DiffInk/MW are filtered."""
    from openwriting.data import PotSample, write_pot_file
    from openwriting.models.shared.stroke_bank import (
        _extract_diffink_char_strokes,
        _normalize_raw_strokes_to_prototype,
    )

    # 1. Direct normalization of a tiny 2x3 diagonal pen tap for `.` must stay tiny near (0.48, 0.86)
    tiny_dot = [np.array([[100.0, 203.0], [102.0, 200.0]], dtype=np.float32)]
    dot_proto = _normalize_raw_strokes_to_prototype(tiny_dot, char=".")
    assert dot_proto is not None
    dot_pts = dot_proto.bezier.reshape(-1, 2)
    dot_span = dot_pts.max(axis=0) - dot_pts.min(axis=0)
    dot_center = dot_pts.mean(axis=0)
    assert float(dot_span.max()) <= 0.12, f"Decimal point stretched too large: span={dot_span}"
    assert 0.40 <= float(dot_center[0]) <= 0.56
    assert 0.78 <= float(dot_center[1]) <= 0.92

    # 2. Narrow char `1` must preserve narrow aspect ratio (never stretched horizontally to fill [0, 1])
    narrow_one = [np.array([[50.0, 10.0], [52.0, 90.0]], dtype=np.float32)]
    one_proto = _normalize_raw_strokes_to_prototype(narrow_one, char="1")
    assert one_proto is not None
    one_pts = one_proto.bezier.reshape(-1, 2)
    one_span = one_pts.max(axis=0) - one_pts.min(axis=0)
    assert float(one_span[0]) < 0.15 and float(one_span[1]) > 0.70

    # 3. DiffInk 5D pen-state & teleport-jump audit must split pen-up jumps & flip +Y up -> +Y down
    diffink_seq = np.array(
        [
            [0.0, 100.0, 1.0, 0.0, 0.0],
            [10.0, 100.0, 1.0, 0.0, 0.0],
            [20.0, 100.0, 1.0, 0.0, 0.0],
            [30.0, 100.0, 1.0, 0.0, 0.0],
            # Simulated missed pen-up teleport jump from (30, 100) to (10, 10)
            [10.0, 10.0, 1.0, 0.0, 0.0],
            [20.0, 10.0, 1.0, 0.0, 0.0],
            [30.0, 10.0, 1.0, 0.0, 0.0],
            [40.0, 10.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    extracted = _extract_diffink_char_strokes(diffink_seq)
    assert len(extracted) == 2, f"Expected teleport jump split into 2 strokes, got {len(extracted)}"
    # Top y=100 (+Y up) becomes smaller y (-100) than bottom y=10 (-10) in +Y down
    assert float(extracted[0][:, 1].mean()) < float(extracted[1][:, 1].mean())

    # 4. Poisoned MathWriting punctuation + degenerate 1-stroke CASIA blob for `测` must NEVER corrupt get_variants()
    mw_dir = tmp_path / "mw_poison"
    mw_dir.mkdir()
    (mw_dir / "dot_slash.inkml").write_text(
        '<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">.</annotation>'
        '<trace id="0">10 90 0.0, 90 10 0.05</trace></ink>',
        encoding="utf-8",
    )
    (mw_dir / "bad_pi.inkml").write_text(
        '<ink xmlns="http://www.w3.org/2003/InkML"><annotation type="normalizedLabel">\\pi</annotation>'
        '<trace id="0">10 50 0.0, 90 50 0.05</trace></ink>',
        encoding="utf-8",
    )
    casia_dir = tmp_path / "casia_poison"
    casia_dir.mkdir()
    write_pot_file(
        casia_dir / "w001.pot",
        [
            PotSample(tag="测", strokes=[np.array([[10, 10], [90, 90]], dtype=np.float64)], writer_id="casia:w001"),
            PotSample(tag="。", strokes=[np.array([[10, 10], [10, 90], [90, 90]], dtype=np.float64)], writer_id="casia:w001"),
        ],
    )
    bank = StrokeBank.from_real_datasets(num_variants=4, casia_path=casia_dir, mathwriting_path=mw_dir)

    # All 4 variants of `.` must remain crisp tiny dots near (0.48, 0.86), NEVER `/`
    for v in bank.get_variants("."):
        pts = v.bezier.reshape(-1, 2)
        span = pts.max(axis=0) - pts.min(axis=0)
        assert float(span.max()) <= 0.14, f"Corrupted `.` variant detected: span={span}"
        assert float(pts[:, 1].mean()) >= 0.78

    # All 4 variants of `。` must remain small bottom-left circles, NEVER full-box `J`
    for v in bank.get_variants("。"):
        pts = v.bezier.reshape(-1, 2)
        span = pts.max(axis=0) - pts.min(axis=0)
        assert float(span.max()) <= 0.36, f"Corrupted `。` variant detected: span={span}"
        assert float(pts[:, 1].mean()) >= 0.68

    # Degenerate 1-stroke `测` must be rejected (canonical `测` has 9 strokes)
    assert not bank.has_real_variants("测")
    for v in bank.get_variants("测"):
        assert int(v.stroke_id.max()) + 1 >= 6

    # Curated `π` variant 0 must have 3 clean strokes (not 1-bar MathWriting stub)
    assert int(bank.get_variants("π")[0].stroke_id.max()) + 1 == 3


def test_topology_preserving_deformation_bounds_continuity_and_ckpt_compat() -> None:
    """Verify stroke C0 continuity, strict delta_local <= 0.04*glyph_size under saturation, & strict ckpt compat."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    # Saturate deformation heads 50x to stress-test worst-case trained weights
    state = copy.deepcopy(model.state_dict())
    reloaded = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    reloaded.load_state_dict(state, strict=True)  # Exact strict checkpoint compatibility!

    with torch.no_grad():
        for head in (
            reloaded.deformation_field.t_stroke_head[-1],
            reloaded.deformation_field.t_comp_head[-1],
            reloaded.deformation_field.t_glyph_head[-1],
            reloaded.deformation_field.delta_local_head[-1],
        ):
            head.weight.mul_(50.0)

    graph = compile_physics_lab_report()
    writer = make_sample_writer_posterior(batch_size=1, seed=42)

    with torch.no_grad():
        out = reloaded.forward_graph(graph, writer, seed=42, include_air_moves=False, project_constraints=True)
        delta_local = out["delta_local"]  # [S, 4, 2]
        nid = out["node_id"]
        sid = out["stroke_id"]
        bez = out["bezier_mm"]

        # 1. Every glyph segment's per-control-point local displacement must stay strictly <= 0.04 * glyph_size
        boxes = torch.from_numpy(graph.box_xyxy_mm).to(device=bez.device, dtype=bez.dtype)
        for s_i in range(bez.shape[0]):
            node_idx = int(nid[s_i].item())
            if int(graph.node_type[node_idx]) == int(NodeType.GLYPH):
                bx = boxes[node_idx]
                glyph_size = float(min(bx[2] - bx[0], bx[3] - bx[1]).clamp_min(0.6).item())
                max_disp = float(delta_local[s_i].abs().max().item())
                assert max_disp <= 0.04 * glyph_size + 1e-5, (
                    f"Segment {s_i} exceeded 0.04*glyph_size local bound: {max_disp:.4f} > {0.04 * glyph_size:.4f}"
                )

        # 2. Verify C0 continuity across consecutive segments sharing the same glyph stroke_id
        checked_joins = 0
        for s_i in range(bez.shape[0] - 1):
            if int(sid[s_i].item()) == int(sid[s_i + 1].item()) and int(nid[s_i].item()) == int(nid[s_i + 1].item()):
                if int(graph.node_type[int(nid[s_i].item())]) == int(NodeType.GLYPH):
                    gap = float(torch.norm(bez[s_i, 3] - bez[s_i + 1, 0]).item())
                    assert gap < 0.02, f"Torn stroke detected between segments {s_i} and {s_i + 1}: gap={gap:.4f}mm"
                    checked_joins += 1
        assert checked_joins > 10, "Expected multi-segment glyph strokes to verify C0 continuity"

    # 3. Saturated model still passes all 9 Contract v1.0 invariants cleanly
    ir_sat = reloaded.generate(graph, writer, seed=42)
    rep_sat = validate(graph, ir_sat)
    assert rep_sat.passed, f"Saturated MotorField failed invariants: {rep_sat.summary()} {rep_sat.failed_invariants()}"


def test_biometric_style_bridge_decoding_and_warmstart_compat() -> None:
    """Phase 2: Verify BiometricStyleBridge guides slant/aspect/baseline/neatness, preserves bounds, & strict=False warm-start."""
    import openwriting.models.motorfield.deformation_field as df_mod
    import openwriting.models.motorfield.model as mf_mod

    # 1. Strict isolation: motorfield modules must NEVER import openwriting.enrollment
    for mod in (df_mod, mf_mod):
        tree = ast.parse(inspect.getsource(mod))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any("enrollment" in name for name in imported), (
            f"{mod.__name__} must never import enrollment internals, found {imported}"
        )

    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    graph = _make_repeated_char_graph("测", count=6)
    glyph_ids = graph.nodes_of_type(NodeType.GLYPH).tolist()

    base_wp = make_sample_writer_posterior(batch_size=1, seed=42)

    def _with_bio(bio: dict) -> WriterPosterior:
        return WriterPosterior(
            global_mean=base_wp.global_mean,
            global_logvar=base_wp.global_logvar,
            gesture_mean=base_wp.gesture_mean,
            gesture_logvar=base_wp.gesture_logvar,
            gesture_evidence=base_wp.gesture_evidence,
            rhythm=base_wp.rhythm,
            constraint_style=base_wp.constraint_style,
            quality=base_wp.quality,
            metadata={"biometrics": bio},
        )

    wp_left_narrow = _with_bio(
        {
            "slant_deg": -10.0,
            "aspect_ratio": 0.80,
            "spacing_ratio": 0.15,
            "baseline_slope_deg": -2.5,
            "neatness_index": 0.95,
            "evidence_gate": 1.0,
        }
    )
    wp_right_wide = _with_bio(
        {
            "slant_deg": 10.0,
            "aspect_ratio": 1.25,
            "spacing_ratio": 0.55,
            "baseline_slope_deg": 2.5,
            "neatness_index": 0.05,
            "evidence_gate": 1.0,
        }
    )

    ir_a = model.generate(graph, wp_left_narrow, seed=42, imperfections={"force_canonical": True})
    ir_b = model.generate(graph, wp_right_wide, seed=42, imperfections={"force_canonical": True})
    assert validate(graph, ir_a).passed
    assert validate(graph, ir_b).passed

    def _measure_line_stats(ir: MotorIR) -> tuple[float, float, float]:
        # Measure signed right-leaning slant (-cov(x, y) / var(y) in +Y-down coordinates),
        # width/height aspect ratio, and downward-right baseline slope (dy/dx).
        slants, aspects, cy_vals, cx_vals = [], [], [], []
        for nid in glyph_ids:
            segs = np.flatnonzero((ir.node_id == nid) & ir.is_contact_mask())
            pts = ir.bezier_mm[segs].reshape(-1, 2)
            c = pts - pts.mean(axis=0, keepdims=True)
            vx = float(np.mean(c[:, 0] ** 2)) + 1e-6
            vy = float(np.mean(c[:, 1] ** 2)) + 1e-6
            cov_xy = float(np.mean(c[:, 0] * c[:, 1]))
            slants.append(-cov_xy / vy)  # + = right-leaning '/' (top shifted +x, bottom shifted -x)
            aspects.append(math.sqrt(vx / vy))
            cx_vals.append(float(pts[:, 0].mean()))
            cy_vals.append(float(pts[:, 1].mean()))
        slope = float(np.polyfit(cx_vals, cy_vals, 1)[0])
        return float(np.mean(slants)), float(np.mean(aspects)), slope

    slant_a, ar_a, slope_a = _measure_line_stats(ir_a)
    slant_b, ar_b, slope_b = _measure_line_stats(ir_b)
    assert slant_b > slant_a + 0.05, f"Expected right-leaning slant > left-leaning: {slant_a:.4f} vs {slant_b:.4f}"
    assert ar_b > ar_a + 0.05, f"Expected wide aspect > narrow aspect: {ar_a:.4f} vs {ar_b:.4f}"
    assert slope_b > slope_a + 0.005, f"Expected downward-right baseline slope > upward: {slope_a:.5f} vs {slope_b:.5f}"

    # 2. Verify stripped-metadata calibrated tensor slots rhythm[:, 24:32] + constraint_style[:, 24:32]
    # decode identically to metadata biometrics AND neatness steers variant canonical preference!
    def _with_tensor_slots(
        slant_deg: float, aspect_ratio: float, spacing_ratio: float, slope_deg: float, neatness: float
    ) -> WriterPosterior:
        bio_vec = np.array(
            [
                slant_deg / 15.0,
                math.log(aspect_ratio),
                (spacing_ratio - 0.30) / 0.30,
                slope_deg / 10.0,
                0.05 / 0.15,
                0.0,
                2.0 * neatness - 1.0,
                0.10 / 0.25,
            ],
            dtype=np.float32,
        )
        r = np.zeros_like(base_wp.to_numpy().rhythm)
        c = np.zeros_like(base_wp.to_numpy().constraint_style)
        r[:, 24:32] = bio_vec[None, :]
        c[:, 24:32] = bio_vec[[2, 1, 6, 3, 4, 7, 0, 5]][None, :]
        return WriterPosterior(
            global_mean=base_wp.global_mean,
            global_logvar=base_wp.global_logvar,
            gesture_mean=base_wp.gesture_mean,
            gesture_logvar=base_wp.gesture_logvar,
            gesture_evidence=base_wp.gesture_evidence,
            rhythm=torch.from_numpy(r),
            constraint_style=torch.from_numpy(c),
            quality=base_wp.quality,
            metadata={},  # Strictly stripped metadata!
        )

    wp_slot_left_neat = _with_tensor_slots(-10.0, 0.80, 0.15, -2.5, 0.95)
    wp_slot_right_loose = _with_tensor_slots(10.0, 1.25, 0.55, 2.5, 0.05)
    ir_sa = model.generate(graph, wp_slot_left_neat, seed=42, imperfections={"force_canonical": True})
    ir_sb = model.generate(graph, wp_slot_right_loose, seed=42, imperfections={"force_canonical": True})
    s_sa, ar_sa, sl_sa = _measure_line_stats(ir_sa)
    s_sb, ar_sb, sl_sb = _measure_line_stats(ir_sb)
    assert s_sb > s_sa + 0.05, f"Tensor-slot slant decode failed: {s_sa:.4f} vs {s_sb:.4f}"
    assert ar_sb > ar_sa + 0.05, f"Tensor-slot aspect decode failed: {ar_sa:.4f} vs {ar_sb:.4f}"
    assert sl_sb > sl_sa + 0.005, f"Tensor-slot baseline slope decode failed: {sl_sa:.5f} vs {sl_sb:.5f}"

    # Verify neatness biases variant selection toward canonical k=0 across multi-glyph line
    long_graph = _make_repeated_char_graph("测", count=24)
    ir_var_neat = model.generate(long_graph, wp_slot_left_neat, seed=123)
    ir_var_loose = model.generate(long_graph, wp_slot_right_loose, seed=123)
    canon_neat = sum(1 for k in ir_var_neat.metadata["selected_variants"] if k == 0)
    canon_loose = sum(1 for k in ir_var_loose.metadata["selected_variants"] if k == 0)
    assert canon_neat > canon_loose, f"Expected higher canonical count for neat writer: {canon_neat} vs {canon_loose}"

    # 3. Verify neatness reduces local jitter while delta_local stays strictly <= 0.04*glyph_size
    with torch.no_grad():
        out_neat = model.forward_graph(graph, wp_left_narrow, seed=42, include_air_moves=False)
        out_messy = model.forward_graph(graph, wp_right_wide, seed=42, include_air_moves=False)
    assert float(out_neat["delta_local"].abs().mean()) < float(out_messy["delta_local"].abs().mean())

    # 3. Verify Phase-1 warm-start (strict=False without biometric_bridge / complexity_scale_head keys) works cleanly
    phase1_state = {
        k: v
        for k, v in model.state_dict().items()
        if "biometric_bridge" not in k and "complexity_scale_head" not in k
    }
    warm_model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    incompat = warm_model.load_state_dict(phase1_state, strict=False)
    assert len(incompat.unexpected_keys) == 0
    assert all(("biometric_bridge" in k or "complexity_scale_head" in k) for k in incompat.missing_keys)
    ir_warm = warm_model.generate(graph, base_wp, seed=42)
    assert validate(graph, ir_warm).passed

    # 4. Verify BOTH layers of BiometricStyleBridge receive gradients in 1 backward pass
    model.train()
    model.zero_grad(set_to_none=True)
    data = make_synthetic_training_batch(num_samples=1, seed=42)
    g_tr, w_tr, ir_tr = data[0]
    loss_dict = model.compute_variant_loss(g_tr, w_tr, ir_tr, seed=42)
    assert torch.isfinite(loss_dict["l_style"]) and float(loss_dict["l_style"]) >= 0.0
    loss_dict["loss"].backward()
    for name, p in model.deformation_field.biometric_bridge.named_parameters():
        assert p.grad is not None and float(p.grad.abs().sum().item()) > 0.0, (
            f"BiometricStyleBridge parameter {name} received zero gradient!"
        )


def test_phase2_enrollment_conditioned_joint_forward_and_backward() -> None:
    """Phase 2: Verify R0/R1 ReferenceBatch -> EnrollmentPipeline.encode() -> MotorField joint grad flow."""
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from openwriting.enrollment.pipeline import EnrollmentPipeline
    from train_motorfield_colab import ReferenceTileCache, build_reference_batch_from_motor_irs

    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).train()
    pipe = EnrollmentPipeline(preset="tiny", device="cpu")
    for p in pipe.preprocessor.parameters():
        p.requires_grad = False
    for p in pipe.material_estimator.parameters():
        p.requires_grad = False
    pipe.reference_encoder.train()

    data = make_synthetic_training_batch(num_samples=2, seed=42)
    _, _, ref_ir = data[0]
    target_graph, _, target_ir = data[1]

    cache = ReferenceTileCache(max_entries=32)
    rb_r0 = build_reference_batch_from_motor_irs([ref_ir], cache=cache, mode="r0", max_patches=8)
    rb_r1 = build_reference_batch_from_motor_irs([ref_ir], cache=cache, mode="r1", max_patches=4)
    assert rb_r0 is not None and rb_r1 is not None
    assert rb_r0.handwriting.shape[-2:] == (96, 96)
    assert rb_r1.handwriting.shape[-2:] == (96, 96)
    assert bool(rb_r0.valid.any().item()) and bool(rb_r0.line_valid.any().item())

    # Joint differentiable forward + backward through EnrollmentPipeline.encode() -> MotorField
    model.zero_grad(set_to_none=True)
    pipe.zero_grad(set_to_none=True)
    wp, _ = pipe.encode(rb_r0, seed=None)
    loss_dict = model.compute_variant_loss(target_graph, wp, target_ir, seed=42)
    kl = pipe.motor_dictionary.kl_to_prior(wp).mean()
    total = loss_dict["loss"] + 1e-3 * kl
    assert torch.isfinite(total)
    total.backward()

    mf_has_grad = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.deformation_field.biometric_bridge.parameters()
    )
    enr_rhythm_grad = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in pipe.reference_encoder.rhythm_head.parameters()
    )
    enr_backbone_grad = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in pipe.reference_encoder.backbone.parameters()
    )
    assert mf_has_grad, "MotorField BiometricStyleBridge must receive gradients in joint training"
    assert enr_rhythm_grad, "Unfrozen EnrollmentPipeline.reference_encoder.rhythm_head must receive gradients"
    assert enr_backbone_grad, "Unfrozen EnrollmentPipeline.reference_encoder.backbone must receive gradients"


def test_human_casualness_sizing_ar1_wander_dial_and_d_repeat_loss() -> None:
    """Phase 2 casualness: stroke-count sizing, AR(1) wander, kangjian tilt, casualness dial, & D_repeat loss."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    writer = make_sample_writer_posterior(batch_size=1, seed=42)

    # 1. Stroke-count-aware natural sizing: low-stroke chars (一/二/人/十) vs dense Hanzi (测/量/验/实)
    b = DocumentGraphBuilder(metadata={"title": "complexity_sizing_test"})
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 297.0], parent_id=-1)
    line = b.add_node(NodeType.LINE, [16.0, 30.0, 190.0, 42.0], parent_id=page)
    seq_chars = ["一", "测", "二", "量", "人", "验", "十", "实", "一", "测", "二", "量"]
    glyph_ids = []
    prev = None
    for i, ch in enumerate(seq_chars):
        x0 = 18.0 + i * 11.0
        nid = b.add_node(
            NodeType.GLYPH,
            [x0, 31.0, x0 + 8.0, 40.0],
            parent_id=line,
            content=ch,
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
        )
        if prev is not None:
            b.add_edge(prev, nid, EdgeType.NEXT)
        prev = nid
        glyph_ids.append(nid)
    graph = b.build()

    ir_tidy = model.generate(graph, writer, seed=42, casualness=0.0, imperfections={"force_canonical": True})
    ir_nat = model.generate(graph, writer, seed=42, casualness=1.0, imperfections={"force_canonical": True})
    ir_loose = model.generate(graph, writer, seed=42, casualness=1.5, imperfections={"force_canonical": True})
    assert validate(graph, ir_tidy).passed
    assert validate(graph, ir_nat).passed
    assert validate(graph, ir_loose).passed

    # Fixed-seed bitwise determinism with casualness dial
    ir_nat_b = model.generate(graph, writer, seed=42, casualness=1.0, imperfections={"force_canonical": True})
    assert ir_nat.equals(ir_nat_b)

    def _span_and_base(ir: MotorIR) -> tuple[list[float], list[float], list[float]]:
        hs, ws, cys = [], [], []
        for nid in glyph_ids:
            segs = np.flatnonzero((ir.node_id == nid) & ir.is_contact_mask())
            pts = ir.bezier_mm[segs].reshape(-1, 2)
            ws.append(float(pts[:, 0].max() - pts[:, 0].min()))
            hs.append(float(pts[:, 1].max() - pts[:, 1].min()))
            cys.append(float(pts[:, 1].mean()))
        return hs, ws, cys

    hs_tidy, ws_tidy, cy_tidy = _span_and_base(ir_tidy)
    hs_nat, ws_nat, cy_nat = _span_and_base(ir_nat)
    hs_loose, ws_loose, cy_loose = _span_and_base(ir_loose)

    # Low-stroke chars (even indices: 一/二/人/十) shrink relative to dense chars (odd indices: 测/量/验/实)
    # when casualness=1.0 vs tidy casualness=0.0!
    ratio_tidy = float(np.mean([ws_tidy[i] for i in range(0, 12, 2)])) / float(
        np.mean([ws_tidy[i] for i in range(1, 12, 2)])
    )
    ratio_nat = float(np.mean([ws_nat[i] for i in range(0, 12, 2)])) / float(
        np.mean([ws_nat[i] for i in range(1, 12, 2)])
    )
    assert ratio_nat < ratio_tidy - 0.04, (
        f"Expected stroke-count sizing to shrink simple vs dense chars: tidy={ratio_tidy:.4f}, nat={ratio_nat:.4f}"
    )

    # Natural Chinese `扛肩` tilt on horizontal `一` (nid=glyph_ids[0]): right endpoint higher than left (p3_y < p0_y)
    yi_segs_nat = np.flatnonzero((ir_nat.node_id == glyph_ids[0]) & ir_nat.is_contact_mask())
    yi_bez_nat = ir_nat.bezier_mm[yi_segs_nat[0]]
    assert float(yi_bez_nat[3, 1] - yi_bez_nat[0, 1]) < -0.05, (
        f"Expected upward-right kangjian tilt on '一', got dy={float(yi_bez_nat[3, 1] - yi_bez_nat[0, 1]):.4f}"
    )

    # AR(1) correlated baseline wander on a uniform 12-char line (no per-char canonical centroid confound)
    uni_graph = _make_repeated_char_graph("测", count=12)
    uni_ids = uni_graph.nodes_of_type(NodeType.GLYPH).tolist()

    def _uni_base_y(c_val: float) -> np.ndarray:
        ir_u = model.generate(uni_graph, writer, seed=42, casualness=c_val, imperfections={"force_canonical": True})
        assert validate(uni_graph, ir_u).passed
        return np.array(
            [
                float(ir_u.bezier_mm[np.flatnonzero((ir_u.node_id == nid) & ir_u.is_contact_mask())][..., 1].mean())
                for nid in uni_ids
            ],
            dtype=np.float32,
        )

    u_tidy = _uni_base_y(0.0)
    u_nat = _uni_base_y(1.0)
    u_loose = _uni_base_y(1.5)
    std_tidy = float(np.std(u_tidy))
    std_nat = float(np.std(u_nat))
    std_loose = float(np.std(u_loose))
    assert std_loose > std_nat > std_tidy, (
        f"Expected monotonic AR(1) baseline wander vs casualness: {std_tidy:.4f} < {std_nat:.4f} < {std_loose:.4f}"
    )

    # 2. Full 586-node physics lab report at high casualness=1.5 still passes 9/9 invariants & C0/delta_local bounds
    full_graph = compile_full_physics_lab_report()
    ir_full = model.generate(full_graph, writer, seed=42, casualness=1.5)
    rep_full = validate(full_graph, ir_full)
    assert rep_full.passed, f"Full report at casualness=1.5 failed: {rep_full.summary()} {rep_full.failed_invariants()}"
    with torch.no_grad():
        out_hi = model.forward_graph(graph, writer, seed=42, casualness=1.8, include_air_moves=False)
        for s_i in range(out_hi["bezier_mm"].shape[0]):
            nid = int(out_hi["node_id"][s_i].item())
            bx = graph.box_xyxy_mm[nid]
            gsize = max(min(float(bx[2] - bx[0]), float(bx[3] - bx[1])), 0.6)
            assert float(out_hi["delta_local"][s_i].abs().max().item()) <= 0.04 * gsize + 1e-5

    # 3. Anti-repetition D_repeat diversity loss (`l_casualness`) + complexity_scale_head gradient check
    model.train()
    model.zero_grad(set_to_none=True)
    data = make_synthetic_training_batch(num_samples=1, seed=42)
    g_tr, w_tr, ir_tr = data[0]
    loss_dict = model.compute_variant_loss(g_tr, w_tr, ir_tr, seed=42, lambda_casualness=0.35)
    assert torch.isfinite(loss_dict["l_casualness"]) and float(loss_dict["l_casualness"]) >= 0.0
    assert torch.isfinite(loss_dict["d_repeat"]) and float(loss_dict["d_repeat"]) > 0.0
    loss_dict["loss"].backward()
    has_comp_grad = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for p in model.deformation_field.complexity_scale_head.parameters()
    )
    assert has_comp_grad, "complexity_scale_head must receive non-zero gradients during training"


def test_human_critic_r0_strip_differentiable_backward(tmp_path: Path) -> None:
    """Phase 2: Verify zero verification imports in motorfield + differentiable R0 strip -> HumanVsAICritic backward."""
    import sys
    import openwriting.models.motorfield.deformation_field as df_mod
    import openwriting.models.motorfield.model as mf_mod

    # 1. Strict isolation: openwriting/models/motorfield/ must NEVER import openwriting.verification
    for mod in (df_mod, mf_mod):
        tree = ast.parse(inspect.getsource(mod))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any("verification" in name for name in imported), (
            f"{mod.__name__} must never import verification internals, found {imported}"
        )

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from openwriting.verification.human_critic import HumanVsAICritic, LINE_STRIP_H, LINE_STRIP_W
    from train_motorfield_colab import _load_optional_human_critic, render_pred_line_strip_r0

    ckpt_path = tmp_path / "human_critic_smoke.pt"
    HumanVsAICritic(preset="smoke").save_checkpoint(ckpt_path)
    critic = _load_optional_human_critic(str(ckpt_path), device=torch.device("cpu"))
    assert critic is not None

    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).train()
    data = make_synthetic_training_batch(num_samples=1, seed=42)
    g_tr, w_tr, ir_tr = data[0]

    model.zero_grad(set_to_none=True)
    loss_dict = model.compute_variant_loss(
        g_tr, w_tr, ir_tr, seed=42, lambda_casualness=0.35, return_pred_geometry=True
    )
    pg = loss_dict["_pred_geometry"]
    assert pg is not None
    strip = render_pred_line_strip_r0(pg["bezier_mm"], pg["pressure"], pg["operation"])
    assert strip is not None and tuple(strip.shape) == (1, 1, LINE_STRIP_H, LINE_STRIP_W)
    assert strip.requires_grad

    l_human, h_metrics = critic.authenticity_loss(strip)
    p_hum = float(h_metrics.get("p_human", h_metrics.get("prob_human", -1.0)))
    assert torch.isfinite(l_human) and 0.0 <= p_hum <= 1.0
    (0.80 * l_human).backward()

    # Gradients must flow from HumanVsAICritic through Tier-R0 into MotorField, while critic stays frozen!
    mf_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.deformation_field.parameters()
        if p.grad is not None
    )
    assert mf_grad > 0.0, "HumanVsAICritic -> Tier-R0 must deliver non-zero gradients into MotorField!"
    assert all(p.grad is None for p in critic.parameters()), "HumanVsAICritic must remain frozen during generator step"


def test_phase3_stroke_bank_cursiveness_and_neatness_variant_matching(tmp_path: Path) -> None:
    """Phase 3: Geometric cursiveness_score, .npz cache compat, anti-cursive-trap, & neatness variant matching."""
    from openwriting.models.shared.stroke_bank import (
        StrokePrototype,
        compute_prototype_cursiveness,
    )

    # 1. Build a StrokeBank with a real MakeMeAHanzi canonical `测` (6 neat strokes)
    mmh_dir = tmp_path / "mmh"
    mmh_dir.mkdir()
    mmh_entry = {
        "character": "测",
        "strokes": [],
        "medians": [
            [[140, 800], [220, 720]],
            [[120, 500], [220, 420]],
            [[130, 120], [240, 320]],
            [[340, 760], [340, 220]],
            [[340, 760], [600, 760], [600, 220]],
            [[840, 820], [840, 60]],
        ],
    }
    (mmh_dir / "graphics.txt").write_text(json.dumps(mmh_entry, ensure_ascii=False) + "\n", encoding="utf-8")

    bank = StrokeBank(num_variants=4)
    assert bank.load_makemeahanzi(mmh_dir / "graphics.txt") == 1
    canon = bank.get_variants("测")[0]
    assert compute_prototype_cursiveness(canon, canon) == 0.0

    # Construct a slightly lively (clean) variant vs a heavily merged/looped cursive variant
    clean_bez = canon.bezier.copy()
    clean_bez[:, 1, 0] = np.clip(clean_bez[:, 1, 0] + 0.055, 0.02, 0.98)
    clean_bez[:, 2, 1] = np.clip(clean_bez[:, 2, 1] - 0.045, 0.02, 0.98)
    clean_proto = StrokePrototype(
        bezier=clean_bez.astype(np.float32),
        operation=canon.operation.copy(),
        stroke_id=canon.stroke_id.copy(),
        component_id=canon.component_id.copy(),
        gesture_family=canon.gesture_family.copy(),
        variant_id=0,
    )

    # Messy cursive CASIA-like cluster: merges 6 strokes into 4 chained/looped strokes that stay
    # within the character's overall footprint (so it passes basic sanitation just like real CASIA!)
    # while exhibiting high stroke merging, multi-segment chaining, tortuosity, and bbox overlap.
    c_bez = canon.bezier.copy()
    s0 = c_bez[0].copy()  # water radical top
    s1 = c_bez[1].copy()  # water radical mid
    s2 = c_bez[2].copy()  # water radical bottom
    # Chain water radical's 3 dots into 1 continuous hooked/looped cursive stroke (stroke 0)
    w_chain_a = np.array([s0[0], [0.28, 0.25], [0.06, 0.44], s1[3]], dtype=np.float32)
    w_chain_b = np.array([s1[3], [0.28, 0.56], [0.08, 0.72], s2[3]], dtype=np.float32)
    w_chain_c = np.array([s2[3], [0.35, 0.60], [0.16, 0.30], [0.33, 0.22]], dtype=np.float32)
    # Chain middle vertical + box top-right into 1 cursive sweeping loop (stroke 1)
    m_chain_a = np.array([c_bez[3][0], [0.58, 0.32], [0.24, 0.62], c_bez[3][3]], dtype=np.float32)
    m_chain_b = np.array([c_bez[3][3], [0.26, 0.35], [0.70, 0.18], c_bez[4][3]], dtype=np.float32)
    # Curved inner stroke (stroke 2) + bowed right vertical with trailing hook (stroke 3)
    r_chain_a = np.array([c_bez[5][0], [0.42, 0.45], [0.74, 0.55], c_bez[5][3]], dtype=np.float32)
    r_chain_b = np.array([c_bez[5][3], [0.68, 0.25], [0.92, 0.68], [0.74, 0.86]], dtype=np.float32)
    r_chain_c = np.array([c_bez[-1][0], [0.64, 0.40], [0.92, 0.58], c_bez[-1][3]], dtype=np.float32)
    loop_segs = np.stack(
        [w_chain_a, w_chain_b, w_chain_c, m_chain_a, m_chain_b, r_chain_a, r_chain_b, r_chain_c],
        axis=0,
    ).astype(np.float32)
    cursive_proto = StrokePrototype(
        bezier=loop_segs,
        operation=np.full((8,), int(Operation.DRAW), dtype=np.uint8),
        stroke_id=np.array([0, 0, 0, 1, 1, 2, 2, 3], dtype=np.int32),
        component_id=np.zeros((8,), dtype=np.int32),
        gesture_family=np.zeros((8,), dtype=np.int32),
        variant_id=1,
    )

    c_clean = compute_prototype_cursiveness(clean_proto, canon)
    c_cursive = compute_prototype_cursiveness(cursive_proto, canon)
    assert 0.0 < c_clean < 0.25, f"Clean variant cursiveness should be low, got {c_clean:.4f}"
    assert c_cursive >= 0.50, f"Messy merged/looped variant cursiveness should be high, got {c_cursive:.4f}"
    assert c_cursive > c_clean + 0.35

    # Register cursive first, then clean; get_variants must sort neat -> cursive!
    bank.register_real_cluster("测", [cursive_proto, clean_proto])
    v_list = bank.get_variants("测")
    scores = bank.get_cursiveness_vector("测")
    assert len(scores) == len(v_list)
    assert all(scores[i] <= scores[i + 1] + 1e-6 for i in range(len(scores) - 1)), f"Unsorted scores: {scores}"
    assert scores[-1] >= 0.50, f"Expected messy cursive cluster retained at high end, got {scores}"
    assert bank.get_variant_cursiveness("测", 0) == pytest.approx(scores[0], abs=1e-6)

    # Verify existing .npz cache round-trip computes identical cursiveness_score without changing .npz schema!
    npz_path = tmp_path / "stroke_bank_compat.npz"
    bank.save_cache(npz_path)
    bank_reloaded = StrokeBank(num_variants=4)
    stats_reloaded = bank_reloaded.load_cache(npz_path)
    assert stats_reloaded["real_cluster_chars"] >= 1
    assert bank_reloaded.get_cursiveness_vector("测") == pytest.approx(scores, abs=1e-5)

    # Anti-cursive-trap: if ALL CASIA clusters for a MakeMeAHanzi char are messy (> 0.20),
    # canonical k=0 (cursiveness=0.0) MUST remain preserved as the neatest option!
    bank_trap = StrokeBank(num_variants=4)
    bank_trap.load_makemeahanzi(mmh_dir / "graphics.txt")
    bank_trap.register_real_cluster("测", [cursive_proto, cursive_proto, cursive_proto, cursive_proto])
    trap_scores = bank_trap.get_cursiveness_vector("测")
    assert trap_scores[0] == 0.0, f"Expected canonical k=0 rescued against all-cursive trap, got {trap_scores}"
    assert trap_scores[-1] >= 0.50

    # 2. Verify MotorField VariantSelector neatness matching & hard-masking against cursive variants
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny"), stroke_bank=bank_trap).eval()
    long_graph = _make_repeated_char_graph("测", count=20)
    base_wp = make_sample_writer_posterior(batch_size=1, seed=42)

    def _wp_neat(neat_val: float) -> WriterPosterior:
        return WriterPosterior(
            global_mean=base_wp.global_mean,
            global_logvar=base_wp.global_logvar,
            gesture_mean=base_wp.gesture_mean,
            gesture_logvar=base_wp.gesture_logvar,
            gesture_evidence=base_wp.gesture_evidence,
            rhythm=base_wp.rhythm,
            constraint_style=base_wp.constraint_style,
            quality=base_wp.quality,
            metadata={"biometrics": {"neatness_index": neat_val, "evidence_gate": 1.0}},
        )

    ir_neat = model.generate(long_graph, _wp_neat(0.75), seed=42)
    ir_curs = model.generate(long_graph, _wp_neat(0.08), seed=42)
    assert validate(long_graph, ir_neat).passed
    assert validate(long_graph, ir_curs).passed

    sel_neat = ir_neat.metadata["selected_variants"]
    sel_curs = ir_curs.metadata["selected_variants"]
    mean_curs_neat = float(np.mean([trap_scores[k] for k in sel_neat]))
    mean_curs_curs = float(np.mean([trap_scores[k] for k in sel_curs]))
    # High neatness (0.75 -> target=0.1375, hard mask > 0.4875) MUST completely exclude the messy cursive cluster!
    assert max(trap_scores[k] for k in sel_neat) <= 0.49, (
        f"Neat writer (0.75) leaked into messy cursive variant: selected={sel_neat}, scores={trap_scores}"
    )
    assert mean_curs_curs > mean_curs_neat + 0.35, (
        f"Cursive writer should pick higher cursiveness than neat writer: {mean_curs_curs:.3f} vs {mean_curs_neat:.3f}"
    )


def test_phase3_airy_user_spacing_transfer_and_margin_safety() -> None:
    """Phase 3: Direct user spacing_ratio transfer widens airy prose lines while strictly obeying <= 196mm & table locks."""
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    base_wp = make_sample_writer_posterior(batch_size=1, seed=42)

    # 1. Build a 12-char poem line ("床前明月光，疑是地上霜。") with plenty of right-side slack
    poem = "床前明月光，疑是地上霜。"
    b = DocumentGraphBuilder(metadata={"title": "jingyesi_spacing_test"})
    page = b.add_node(NodeType.PAGE, [0.0, 0.0, 210.0, 297.0], parent_id=-1)
    line = b.add_node(NodeType.LINE, [18.0, 30.0, 192.0, 42.0], parent_id=page, content=poem)
    glyph_ids: list[int] = []
    prev = None
    for i, ch in enumerate(poem):
        x0 = 20.0 + i * 9.5
        nid = b.add_node(
            NodeType.GLYPH,
            [x0, 31.0, x0 + 7.5, 40.0],
            parent_id=line,
            content=ch,
            constraints=ConstraintFlag.MANDATORY | ConstraintFlag.HANDWRITTEN,
        )
        if prev is not None:
            b.add_edge(prev, nid, EdgeType.NEXT)
        prev = nid
        glyph_ids.append(nid)
    poem_graph = b.build()

    def _wp_spacing(sp_ratio: float) -> WriterPosterior:
        return WriterPosterior(
            global_mean=base_wp.global_mean,
            global_logvar=base_wp.global_logvar,
            gesture_mean=base_wp.gesture_mean,
            gesture_logvar=base_wp.gesture_logvar,
            gesture_evidence=base_wp.gesture_evidence,
            rhythm=base_wp.rhythm,
            constraint_style=base_wp.constraint_style,
            quality=base_wp.quality,
            metadata={"biometrics": {"spacing_ratio": sp_ratio, "neatness_index": 0.72, "evidence_gate": 1.0}},
        )

    ir_tight = model.generate(poem_graph, _wp_spacing(0.12), seed=42, imperfections={"force_canonical": True})
    ir_airy = model.generate(poem_graph, _wp_spacing(0.60), seed=42, imperfections={"force_canonical": True})
    assert validate(poem_graph, ir_tight).passed
    assert validate(poem_graph, ir_airy).passed

    def _mean_pitch_and_max_x(ir: MotorIR) -> tuple[float, float]:
        cxs = []
        for nid in glyph_ids:
            segs = np.flatnonzero((ir.node_id == nid) & ir.is_contact_mask())
            pts = ir.bezier_mm[segs].reshape(-1, 2)
            cxs.append(float(pts[:, 0].mean()))
        max_x = float(ir.bezier_mm[ir.is_contact_mask()][..., 0].max())
        return float(np.mean(np.diff(cxs))), max_x

    pitch_tight, max_x_tight = _mean_pitch_and_max_x(ir_tight)
    pitch_airy, max_x_airy = _mean_pitch_and_max_x(ir_airy)
    assert pitch_airy > pitch_tight + 0.8, (
        f"Airy spacing_ratio=0.60 must expand prose pitch vs tight=0.12: {pitch_airy:.3f} vs {pitch_tight:.3f}"
    )
    assert max_x_airy <= 196.0 + 1e-4, f"Airy spacing overflowed 196.0mm right margin: {max_x_airy:.3f}mm"
    assert max_x_tight <= 196.0 + 1e-4

    # 2. Full 586-node physics lab report at extreme airy spacing_ratio=0.65 must still pass 9/9 invariants,
    # stay <= 196mm, AND NEVER push inline prose `实测环境参数：` into adjacent inline math `μ=0.002`!
    full_graph = compile_full_physics_lab_report()
    ir_full = model.generate(full_graph, _wp_spacing(0.65), seed=42)
    rep_full = validate(full_graph, ir_full)
    assert rep_full.passed, f"Full 586-node report failed with airy spacing_ratio=0.65: {rep_full.failed_invariants()}"
    assert float(rep_full.metrics.get("table_cell_assignment_rate", 0.0)) == 1.0
    full_max_x = float(ir_full.bezier_mm[ir_full.is_contact_mask()][..., 0].max())
    assert full_max_x <= 196.0 + 1e-4, f"Full report overflowed 196mm right margin: {full_max_x:.3f}mm"

    # Verify section II inline prose `实测环境参数：` never overlaps adjacent inline math `μ`!
    colon_id = None
    mu_id = None
    for nid in range(full_graph.num_nodes):
        if int(full_graph.node_type[nid]) != int(NodeType.GLYPH):
            continue
        ch = full_graph.content_of(nid)
        if ch in ("：", ":") and colon_id is None:
            # Find the colon belonging to `实测环境参数：` (inline_measurement_prose)
            pid = int(full_graph.parent_id[nid])
            if 0 <= pid < full_graph.num_nodes and "实测环境参数" in full_graph.content_of(pid):
                colon_id = nid
        if ch in ("μ", r"\mu") and mu_id is None:
            mu_id = nid
    assert colon_id is not None and mu_id is not None, "Expected `实测环境参数：` and `μ` nodes in full lab report"
    colon_pts = ir_full.bezier_mm[(ir_full.node_id == colon_id) & ir_full.is_contact_mask()].reshape(-1, 2)
    mu_pts = ir_full.bezier_mm[(ir_full.node_id == mu_id) & ir_full.is_contact_mask()].reshape(-1, 2)
    colon_right = float(colon_pts[:, 0].max())
    mu_left = float(mu_pts[:, 0].min())
    assert colon_right + 0.5 <= mu_left, (
        f"Airy prose spacing caused `实测环境参数：` to crowd/overlap `μ`: colon_x1={colon_right:.3f}mm vs mu_x0={mu_left:.3f}mm"
    )

    # 3. Visual polish: Chinese period `。` must be a smooth 8-segment curved cubic Bézier circle/oval
    # at bottom-left (~0.28–0.32 box size), NEVER a 4-chord diamond `◇`!
    bank = StrokeBank(num_variants=4)
    for v_idx, proto in enumerate(bank.get_variants("。")):
        assert proto.bezier.shape[0] == 8, f"Expected 8 smooth Bezier segments for `。` v{v_idx}, got {proto.bezier.shape[0]}"
        pts_p = proto.bezier.reshape(-1, 2)
        span_p = pts_p.max(axis=0) - pts_p.min(axis=0)
        assert 0.25 <= float(span_p[0]) <= 0.34 and 0.25 <= float(span_p[1]) <= 0.34, (
            f"Unexpected `。` v{v_idx} footprint span={span_p}"
        )
        assert float(pts_p[:, 1].mean()) >= 0.72 and float(pts_p[:, 0].mean()) <= 0.40
        # Verify smooth C1 tangent continuity across consecutive segments (no 90-deg diamond corners!)
        for s_i in range(len(proto.bezier) - 1):
            t_out = proto.bezier[s_i, 3] - proto.bezier[s_i, 2]
            t_in = proto.bezier[s_i + 1, 1] - proto.bezier[s_i + 1, 0]
            cos_ang = float(np.dot(t_out, t_in) / (np.linalg.norm(t_out) * np.linalg.norm(t_in) + 1e-8))
            assert cos_ang > 0.98, f"Sharp corner detected in `。` v{v_idx} seg {s_i}: cos={cos_ang:.4f}"


def test_phase3_frozen_enrollment_zero_e02_drift_and_cycle_style_grad() -> None:
    """Phase 3: Strictly frozen EnrollmentPipeline has 0.0 E02/weight drift while delivering cycle-style grads to MotorField."""
    import sys
    import openwriting.models.motorfield.deformation_field as df_mod
    import openwriting.models.motorfield.model as mf_mod
    import openwriting.models.motorfield.variant_selector as vs_mod
    import openwriting.models.shared.stroke_bank as sb_mod

    # 1. Strict isolation: motorfield & shared stroke_bank must NEVER import enrollment or verification
    for mod in (sb_mod, vs_mod, df_mod, mf_mod):
        tree = ast.parse(inspect.getsource(mod))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        assert not any(("enrollment" in name or "verification" in name) for name in imported), (
            f"{mod.__name__} must never import enrollment/verification, found {imported}"
        )

    scripts_dir = str(Path(__file__).resolve().parents[2] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from openwriting.enrollment.pipeline import EnrollmentPipeline
    from train_motorfield_colab import (
        ReferenceTileCache,
        _build_adamw,
        _set_enrollment_frozen,
        build_differentiable_pred_reference_batch,
        build_reference_batch_from_motor_irs,
        compute_cycle_style_loss,
    )

    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).train()
    pipe = EnrollmentPipeline(preset="tiny", device="cpu")
    _set_enrollment_frozen(pipe, frozen=True)
    # Phase 3 default optimizer contains ONLY MotorField params (zero enrollment params!)
    optimizer = _build_adamw([model], lr=3e-4, weight_decay=0.01)

    data = make_synthetic_training_batch(num_samples=2, seed=42)
    _, _, ref_ir = data[0]
    target_graph, _, target_ir = data[1]
    ref_rb = build_reference_batch_from_motor_irs(
        [ref_ir], cache=ReferenceTileCache(max_entries=16), mode="r0", max_patches=6
    )
    assert ref_rb is not None

    # Snapshot ALL enrollment weights + E02 posterior logvar before MotorField step
    enr_sd_before = {k: v.detach().clone() for k, v in pipe.state_dict().items()}
    with torch.no_grad():
        wp_ref, _ = pipe.encode(ref_rb, seed=None)
    g_logvar_before = wp_ref.global_logvar.detach().clone()
    gest_logvar_before = wp_ref.gesture_logvar.detach().clone()

    # Forward + cycle-style loss + backward + optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss_dict = model.compute_variant_loss(
        target_graph, wp_ref, target_ir, seed=42, return_pred_geometry=True
    )
    pg = loss_dict["_pred_geometry"]
    assert pg is not None
    pred_rb = build_differentiable_pred_reference_batch(
        pg["bezier_mm"],
        pg["pressure"],
        pg["operation"],
        pg["node_id"],
        graph=target_graph,
        max_patches=4,
    )
    assert pred_rb is not None
    assert pred_rb.handwriting.requires_grad and pred_rb.box_xyxy.requires_grad

    l_cycle, cyc_cos = compute_cycle_style_loss(pipe, pred_rb, wp_ref)
    assert torch.isfinite(l_cycle) and -1.0 <= cyc_cos <= 1.0
    (0.40 * l_cycle).backward()

    # Non-zero finite gradients MUST reach MotorField from frozen EnrollmentPipeline!
    mf_bridge_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.deformation_field.biometric_bridge.parameters()
        if p.grad is not None
    )
    mf_glyph_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.deformation_field.t_glyph_head.parameters()
        if p.grad is not None
    )
    assert mf_bridge_grad > 0.0, "Cycle-style loss must deliver non-zero gradients to BiometricStyleBridge!"
    assert mf_glyph_grad > 0.0, "Cycle-style loss must deliver non-zero gradients to MotorField t_glyph_head!"

    # Every EnrollmentPipeline parameter MUST have grad is None!
    assert all(p.grad is None for p in pipe.parameters()), (
        "Strictly frozen EnrollmentPipeline must accumulate zero gradients during cycle-style backward!"
    )

    optimizer.step()

    # Exact 0.0 drift on every EnrollmentPipeline parameter AND on E02 global/gesture logvar!
    for k, v_before in enr_sd_before.items():
        assert torch.equal(v_before, pipe.state_dict()[k]), f"EnrollmentPipeline weight {k} drifted!"
    with torch.no_grad():
        wp_after, _ = pipe.encode(ref_rb, seed=None)
    assert torch.equal(g_logvar_before, wp_after.global_logvar), "E02 global_logvar drifted!"
    assert torch.equal(gest_logvar_before, wp_after.gesture_logvar), "E02 gesture_logvar drifted!"


def test_phase4_bspline_refitter_smooth_digits_and_aesthetic_quality(tmp_path: Path) -> None:
    """Phase 4: Corner-preserving cubic B-spline refitter, smooth digits/Greek, calligraphic k=0, & aesthetic_quality."""
    from openwriting.models.shared.stroke_bank import (
        StrokePrototype,
        compute_prototype_aesthetic_quality,
        refit_prototype_smooth_calligraphic,
    )

    bank = StrokeBank(num_variants=4)

    # 1. Curated curved digits `0, 2, 3, 5, 6, 8, 9` and Greek/Latin `a, d, e, g, s, μ, π, Ω`
    # must have high aesthetic quality (>= 0.85) and smooth C1 curves on closed loops (`0`, `8`, `6`, `Ω`)!
    for ch in ("0", "2", "3", "5", "6", "8", "9", "a", "d", "e", "g", "s", "μ", "π", "Ω"):
        vs = bank.get_variants(ch)
        aes = bank.get_aesthetic_vector(ch)
        assert len(vs) == 4 and len(aes) == 4
        assert min(aes) >= 0.85, f"Smooth curated `{ch}` aesthetic too low: {aes}"
    # Verify `0` and `8` are smooth single-stroke curves (no diamond/4-chord corners or 2-piece breaks!)
    for dch in ("0", "6", "8"):
        for v in bank.get_variants(dch):
            assert int(v.stroke_id.max()) + 1 == 1, f"Digit `{dch}` must remain a single fluent stroke"
    v0_zero = bank.get_variants("0")[0]
    assert v0_zero.bezier.shape[0] >= 6
    for i in range(len(v0_zero.bezier)):
        t_out = v0_zero.bezier[i, 3] - v0_zero.bezier[i, 2]
        t_in = v0_zero.bezier[(i + 1) % len(v0_zero.bezier), 1] - v0_zero.bezier[(i + 1) % len(v0_zero.bezier), 0]
        cos_a = float(np.dot(t_out, t_in) / (np.linalg.norm(t_out) * np.linalg.norm(t_in) + 1e-8))
        assert cos_a > 0.96, f"Polygonal kink detected in `0` seg {i}: cos={cos_a:.4f}"

    # 2. Corner-preserving refitter: preserves genuine >48° calligraphic corner (横折 `┐`) crisply
    # while smoothing polygonal closed-loop `0` & jagged digitizer tremor!
    hz_segs = np.array(
        [
            [[0.20, 0.25], [0.40, 0.25], [0.60, 0.25], [0.80, 0.25]],  # 横
            [[0.80, 0.25], [0.80, 0.45], [0.80, 0.65], [0.80, 0.85]],  # 折 -> 竖 (90° corner!)
        ],
        dtype=np.float32,
    )
    hz_proto = StrokePrototype(
        bezier=hz_segs,
        operation=np.full((2,), int(Operation.DRAW), dtype=np.uint8),
        stroke_id=np.zeros((2,), dtype=np.int32),
        component_id=np.zeros((2,), dtype=np.int32),
        gesture_family=np.zeros((2,), dtype=np.int32),
    )
    hz_refit = refit_prototype_smooth_calligraphic(hz_proto, char="口")
    # Corner at (0.80, 0.25) must stay preserved within 0.025 (never rounded away into a blob!)
    pts_hz = hz_refit.bezier.reshape(-1, 2)
    corner_err = float(np.linalg.norm(pts_hz - np.array([0.80, 0.25]), axis=-1).min())
    assert corner_err < 0.025, f"Genuine 90° 横折 corner was lost: min dist={corner_err:.4f}"

    # Coarse 4-chord diamond `0` from MathWriting -> refitted into smooth >= 6-seg oval!
    diamond_0 = np.array(
        [
            [[0.50, 0.14], [0.40, 0.26], [0.30, 0.38], [0.22, 0.50]],
            [[0.22, 0.50], [0.30, 0.62], [0.40, 0.74], [0.50, 0.86]],
            [[0.50, 0.86], [0.60, 0.74], [0.70, 0.62], [0.78, 0.50]],
            [[0.78, 0.50], [0.70, 0.38], [0.60, 0.26], [0.50, 0.14]],
        ],
        dtype=np.float32,
    )
    d0_proto = StrokePrototype(
        bezier=diamond_0,
        operation=np.full((4,), int(Operation.DRAW), dtype=np.uint8),
        stroke_id=np.zeros((4,), dtype=np.int32),
        component_id=np.zeros((4,), dtype=np.int32),
        gesture_family=np.zeros((4,), dtype=np.int32),
    )
    d0_refit = refit_prototype_smooth_calligraphic(d0_proto, char="0")
    assert d0_refit.bezier.shape[0] >= 6
    assert compute_prototype_aesthetic_quality(d0_refit, v0_zero, char="0") > compute_prototype_aesthetic_quality(
        d0_proto, v0_zero, char="0"
    )

    # 3. Canonical Chinese `k=0` gets subtle natural `扛肩` upward-right tilt on horizontals
    mmh_dir = tmp_path / "mmh_p4"
    mmh_dir.mkdir()
    (mmh_dir / "graphics.txt").write_text(
        json.dumps(
            {
                "character": "三",
                "strokes": [],
                "medians": [[[200, 720], [800, 720]], [[240, 460], [760, 460]], [[140, 180], [860, 180]]],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    bank_cjk = StrokeBank(num_variants=4)
    bank_cjk.load_makemeahanzi(mmh_dir / "graphics.txt")
    san_k0 = bank_cjk.get_variants("三")[0]
    assert san_k0.cursiveness_score == 0.0
    # Right endpoint of horizontal strokes lifted slightly upward (-Y) by natural ~3.2° 扛肩
    for s_i in range(len(san_k0.bezier)):
        assert float(san_k0.bezier[s_i, 3, 1]) < float(san_k0.bezier[s_i, 0, 1]) - 0.015

    # 4. Aesthetic quality bonus in VariantSelector suppresses ugly/jagged variant vs smooth variant
    # at equal cursiveness!
    model = MotorFieldModel(MotorFieldConfig.from_preset("tiny")).eval()
    graph = _make_repeated_char_graph("测", count=20)
    writer = make_sample_writer_posterior(batch_size=1, seed=42)
    graph_enc = model.graph_encoder(graph)
    w_cond = model.writer_conditioning(writer)
    ws_out = model.writing_state(graph_enc, w_cond)
    glyph_ids = graph.nodes_of_type(NodeType.GLYPH).tolist()
    idx_t = torch.tensor(glyph_ids, dtype=torch.long)
    proto_ok = bank.get_variants("测")[0]
    cands = [[proto_ok, proto_ok] for _ in glyph_ids]
    # Identical cursiveness (0.2 vs 0.2), sharply contrasting aesthetic quality (0.95 vs 0.25)
    sel_k, _ = model.variant_selector.select(
        graph_enc.node_embeddings[:, idx_t, :],
        ws_out.state_seq[:, idx_t, :],
        w_cond,
        cands,
        generator=torch.Generator().manual_seed(42),
        temperature=0.75,
        neatness=0.65,
        cursiveness_scores=[[0.20, 0.20]] * len(glyph_ids),
        aesthetic_scores=[[0.95, 0.25]] * len(glyph_ids),
    )
    assert sum(1 for k in sel_k if k == 0) >= 18, f"Expected aesthetic bonus to strongly prefer smooth v0: {sel_k}"







