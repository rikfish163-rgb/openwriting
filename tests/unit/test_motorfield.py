"""Unit tests for OpenWriting shared backbone and Route C — MotorField."""

from __future__ import annotations

import ast
import copy
import inspect
import json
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


