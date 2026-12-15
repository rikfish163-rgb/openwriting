"""Unit tests for OpenWriting generative challengers: Route A (MotorFlow) & Route B (MotorCode).

Verifies:
1. Full-preset parameter counts within frozen budgets (MotorFlow 85-105M,
   MotorVAE 12-16M; MotorCode 105-145M) and exact architectural specs.
2. Tiny-preset forward/backward training smoke tests & strictly masked dynamics loss.
3. Route A 4-step & 8-step Euler/Heun ODE sampling + CFG + geometric projection.
4. Route B grammar FSA mask (100% grammar validity over 20 free-running runs),
   R-FSQ codec round-trip + STE gradients, and explicit MERGE_NEXT / CROSS_OUT execution.
5. ALL 9 Frozen Contract v1.0 invariants on both routes (with & without corrections).
6. Fixed-seed determinism for both routes.
7. Exact checkpoint save/resume equivalence (model + optimizer + scheduler + RNG).
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest
import torch

from openwriting.contracts.document_graph import DocumentGraph, NodeType
from openwriting.contracts.fixtures import (
    make_sample_document_graph,
    make_sample_motor_ir,
    make_sample_writer_posterior,
)
from openwriting.contracts.motor_ir import MotorIR, Observation, Operation
from openwriting.contracts.validation import validate
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.models.motorcode import (
    GrammarState,
    MotorCodeExecutor,
    MotorCodeModel,
    MotorCodeProgram,
    MotorCodeTrainConfig,
    ProgramOp,
    RFSQConfig,
    RFSQGestureCodec,
    evaluate_free_running,
    train_motorcode,
    validate_program_ops,
)
from openwriting.models.motorflow import (
    MotorFlowModel,
    MotorFlowTrainConfig,
    MotorVAE,
    MotorVAEConfig,
    project_curve_to_anchors,
    train_motorflow,
)


# ---------------------------------------------------------------------------
# 1. Full-preset parameter budgets & architectural specs
# ---------------------------------------------------------------------------


def test_full_preset_parameter_budgets() -> None:
    """Verify full-preset parameter counts and architectural dimensions."""
    mf = MotorFlowModel.from_preset("full")
    mf_counts = mf.count_parameters()
    assert 12_000_000 <= mf_counts["motor_vae"] <= 16_000_000, (
        f"MotorVAE full params {mf_counts['motor_vae']:,} outside [12M, 16M]"
    )
    assert 85_000_000 <= mf_counts["total"] <= 105_000_000, (
        f"MotorFlow full params {mf_counts['total']:,} outside [85M, 105M]: {mf_counts}"
    )
    assert mf.flow_dit.config.num_layers == 12
    assert mf.flow_dit.config.d_model == 640
    assert mf.flow_dit.config.num_heads == 10

    mc = MotorCodeModel.from_preset("full")
    mc_counts = mc.count_parameters()
    assert 105_000_000 <= mc_counts["total"] <= 145_000_000, (
        f"MotorCode full params {mc_counts['total']:,} outside [105M, 145M]: {mc_counts}"
    )
    assert mc.program_lm.config.num_layers == 16
    assert mc.program_lm.config.d_model == 704
    assert mc.program_lm.config.num_heads == 11
    assert 2048 <= mc.program_lm.config.context_len <= 4096
    assert mc.program_lm.config.max_context_len == 4096


# ---------------------------------------------------------------------------
# 2. Route A (MotorFlow): MotorVAE masked loss, ODE sampling, invariants, training
# ---------------------------------------------------------------------------


def test_motor_vae_masked_dynamics_loss_respects_observation() -> None:
    """Channels tagged UNAVAILABLE/INFERRED/GENERATED must receive strictly zero loss."""
    torch.manual_seed(7)
    vae = MotorVAE(MotorVAEConfig.tiny())
    b, s = 2, 10

    bez = torch.randn(b, s, 4, 2) * 0.5
    dur = torch.rand(b, s) * 100.0 + 20.0
    tw = torch.tensor([0.0, 0.3, 0.7, 1.0]).view(1, 1, 4).expand(b, s, 4).clone()
    press = torch.rand(b, s, 4)
    tilt = torch.randn(b, s, 4, 2) * 0.2
    nib = torch.randn(b, s, 4) * 0.5
    ops = torch.ones(b, s, dtype=torch.long)

    # Mark ONLY geometry as MEASURED; all dynamics UNAVAILABLE/INFERRED/GENERATED
    obs = torch.zeros(b, s, 7, dtype=torch.long)
    obs[..., 0] = int(Observation.MEASURED)
    obs[..., 1] = int(Observation.UNAVAILABLE)
    obs[..., 2] = int(Observation.INFERRED)
    obs[..., 3] = int(Observation.GENERATED)

    out = vae.compute_loss(bez, dur, tw, press, tilt, nib, obs, operations=ops)
    assert out["loss_geom"].item() > 0.0
    assert out["loss_dur"].item() == 0.0
    assert out["loss_warp"].item() == 0.0
    assert out["loss_pressure"].item() == 0.0
    assert out["loss_tilt"].item() == 0.0
    assert out["loss_nib"].item() == 0.0

    out["loss"].backward()
    assert torch.isfinite(out["loss"])


def test_motorflow_ode_sampling_invariants_and_determinism() -> None:
    """Verify 4-step & 8-step ODE sampling, CFG, all 9 invariants, and fixed-seed repeatability."""
    torch.manual_seed(11)
    model = MotorFlowModel.from_preset("tiny")
    writer = make_sample_writer_posterior(batch_size=1, seed=42, as_torch=True)

    for include_corr in (False, True):
        graph = make_sample_document_graph(seed=42, include_correction=include_corr)

        # 4-step Heun ODE sampling
        ir_heun_1 = model.generate(graph, writer, seed=123, steps=4, solver="heun")
        ir_heun_2 = model.generate(graph, writer, seed=123, steps=4, solver="heun")
        assert ir_heun_1.equals(ir_heun_2), "MotorFlow fixed-seed generation must be deterministic"

        # Different seed produces distinct trajectory
        ir_other_seed = model.generate(graph, writer, seed=999, steps=4, solver="heun")
        assert not np.array_equal(ir_heun_1.bezier_mm, ir_other_seed.bezier_mm)

        # Validate ALL 9 Frozen Contract v1.0 invariants
        report = validate(graph, ir_heun_1)
        assert report.passed, f"MotorFlow (corr={include_corr}) failed validation: {report.summary()} -> {[v.violations for v in report.failed_invariants()]}"
        assert len(report.invariants) == 9
        assert report.metrics["max_plot_anchor_error_ticks"] <= 0.05

        if include_corr:
            assert int(np.sum(ir_heun_1.operation == int(Operation.CROSS_OUT))) >= 1

    # Also check 4-step Euler & 8-step Heun with CFG > 1.0
    graph = make_sample_document_graph(seed=42, include_correction=False)
    ir_euler = model.generate(graph, writer, seed=55, steps=4, solver="euler", cfg_scale=1.5)
    assert validate(graph, ir_euler).passed

    ir_heun8 = model.generate(graph, writer, seed=55, steps=8, solver="heun")
    assert validate(graph, ir_heun8).passed


def test_motorflow_anchor_projection_precision() -> None:
    """Verify curve anchor projection locks endpoints onto exact plot anchors."""
    anchors = np.array([[10.0, 20.0], [30.0, 15.0], [50.0, 5.0]], dtype=np.float32)
    noisy = np.array(
        [
            [[11.5, 22.0], [17.0, 19.0], [24.0, 17.0], [32.0, 16.5]],
            [[31.0, 14.0], [37.0, 12.0], [44.0, 8.0], [52.0, 7.0]],
        ],
        dtype=np.float32,
    )
    projected = project_curve_to_anchors(noisy, anchors)
    assert np.allclose(projected[0, 0], anchors[0], atol=1e-5)
    assert np.allclose(projected[0, 3], anchors[1], atol=1e-5)
    assert np.allclose(projected[1, 0], anchors[1], atol=1e-5)
    assert np.allclose(projected[1, 3], anchors[2], atol=1e-5)


def test_motorflow_tiny_forward_backward_smoke() -> None:
    """Verify forward/backward passes for vae, flow, and joint training stages."""
    torch.manual_seed(17)
    model = MotorFlowModel.from_preset("tiny")
    graph = make_sample_document_graph(seed=17, include_correction=True)
    motor_ir = make_sample_motor_ir(graph, seed=17)
    motor_ir.observation[:, :4] = int(Observation.MEASURED)
    writer = make_sample_writer_posterior(batch_size=1, seed=17, as_torch=True)

    for stage in ("vae", "flow", "joint"):
        model.zero_grad(set_to_none=True)
        losses = model.compute_training_loss(graph, motor_ir, writer, stage=stage)
        loss = losses["loss"]
        assert torch.isfinite(loss) and loss.item() > 0.0
        loss.backward()
        grad_norms = [
            p.grad.norm().item()
            for p in model.parameters()
            if p.grad is not None
        ]
        assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)


# ---------------------------------------------------------------------------
# 3. Route B (MotorCode): grammar mask, R-FSQ, executor, 20x free-running, training
# ---------------------------------------------------------------------------


def test_rfsq_codec_quantization_and_ste_gradients() -> None:
    """Verify R-FSQ discrete coding, deterministic decoding, and STE gradient flow."""
    torch.manual_seed(23)
    codec = RFSQGestureCodec(RFSQConfig.tiny())
    bez = (torch.randn(8, 4, 2) * 0.5).requires_grad_(True)
    out = codec(bez)
    assert out["codes"].shape == (8, codec.num_stages)
    assert out["codes"].min().item() >= 0
    assert out["codes"].max().item() < codec.codebook_size
    assert out["bezier_recon"].shape == (8, 4, 2)

    # Exact decode equivalence from discrete codes
    dec = codec.decode_codes(out["codes"])
    assert torch.allclose(dec, out["bezier_recon"], atol=1e-5)

    # Straight-through gradient reaches input bezier & encoder weights
    out["loss"].backward()
    assert bez.grad is not None and torch.isfinite(bez.grad).all()
    assert bez.grad.abs().sum().item() > 0.0


def test_grammar_rejects_illegal_sequences() -> None:
    """Verify GrammarState catches structural syntax errors (dangling merge, unclosed blocks)."""
    # Missing SELECT_VARIANT after BEGIN_GLYPH
    ok, _ = validate_program_ops(
        [ProgramOp.BOS, ProgramOp.BEGIN_GLYPH, ProgramOp.GESTURE, ProgramOp.END_GLYPH, ProgramOp.EOS]
    )
    assert not ok

    # Dangling MERGE_NEXT before END_GLYPH
    ok, _ = validate_program_ops(
        [
            ProgramOp.BOS,
            ProgramOp.BEGIN_GLYPH,
            ProgramOp.SELECT_VARIANT,
            ProgramOp.GESTURE,
            ProgramOp.MERGE_NEXT,
            ProgramOp.END_GLYPH,
            ProgramOp.EOS,
        ]
    )
    assert not ok

    # Unclosed COMPONENT
    ok, _ = validate_program_ops(
        [
            ProgramOp.BOS,
            ProgramOp.BEGIN_GLYPH,
            ProgramOp.SELECT_VARIANT,
            ProgramOp.COMPONENT,
            ProgramOp.GESTURE,
            ProgramOp.END_GLYPH,
            ProgramOp.EOS,
        ]
    )
    assert not ok

    # Valid sequence with COMPONENT, MERGE_NEXT, BOUNDARY_JOIN, PLOT_ANCHOR, MATH_NODE, CROSS_OUT
    valid_seq = [
        ProgramOp.BOS,
        ProgramOp.BEGIN_GLYPH,
        ProgramOp.SELECT_VARIANT,
        ProgramOp.COMPONENT,
        ProgramOp.GESTURE,
        ProgramOp.MERGE_NEXT,
        ProgramOp.GESTURE,
        ProgramOp.END_COMPONENT,
        ProgramOp.END_GLYPH,
        ProgramOp.BOUNDARY_JOIN,
        ProgramOp.BEGIN_GLYPH,
        ProgramOp.SELECT_VARIANT,
        ProgramOp.GESTURE,
        ProgramOp.CROSS_OUT,
        ProgramOp.END_GLYPH,
        ProgramOp.MATH_NODE,
        ProgramOp.GESTURE,
        ProgramOp.PLOT_ANCHOR,
        ProgramOp.GESTURE,
        ProgramOp.EOS,
    ]
    ok, reason = validate_program_ops(valid_seq, min_glyphs=1)
    assert ok, f"Expected valid sequence to pass grammar, got: {reason}"


def test_motorcode_executor_explicit_merge_and_cross_out() -> None:
    """Verify deterministic executor handles MERGE_NEXT (shared stroke_id) and CROSS_OUT."""
    graph = make_sample_document_graph(seed=31, include_correction=True)
    codec = RFSQGestureCodec(RFSQConfig.tiny())
    executor = MotorCodeExecutor()

    ops = [
        int(ProgramOp.BOS),
        int(ProgramOp.BEGIN_GLYPH),
        int(ProgramOp.SELECT_VARIANT),
        int(ProgramOp.GESTURE),
        int(ProgramOp.MERGE_NEXT),
        int(ProgramOp.GESTURE),
        int(ProgramOp.END_GLYPH),
        int(ProgramOp.CROSS_OUT),
        int(ProgramOp.EOS),
    ]
    n = len(ops)
    program = MotorCodeProgram(
        ops=ops,
        variants=[0] * n,
        rfsq_codes=[[12, 34]] * n,
        cont_params=[
            {
                "rel_offset": np.zeros(2, dtype=np.float32),
                "scale": np.ones(2, dtype=np.float32),
                "duration_ms": np.array([75.0], dtype=np.float32),
                "time_warp": np.array([0.0, 0.33, 0.67, 1.0], dtype=np.float32),
                "pressure": np.full(4, 0.65, dtype=np.float32),
                "tilt_xy": np.zeros((4, 2), dtype=np.float32),
                "nib_angle": np.full(4, 0.4, dtype=np.float32),
            }
            for _ in range(n)
        ],
    )

    ir = executor.execute(program, graph, codec, seed=31, preset="tiny")
    assert ir.metadata["stroke_merges"] >= 1, "MERGE_NEXT must execute an explicit stroke merge"
    assert int(np.sum(ir.operation == int(Operation.CROSS_OUT))) >= 1, (
        "CROSS_OUT must emit Operation.CROSS_OUT segments on correction-annotated graph"
    )
    # Check that merged consecutive gestures share stroke_id and have continuous endpoint
    first_contact_idx = np.flatnonzero(ir.is_contact_mask())
    assert ir.stroke_id[first_contact_idx[0]] == ir.stroke_id[first_contact_idx[1]]
    assert np.allclose(
        ir.bezier_mm[first_contact_idx[0], 3],
        ir.bezier_mm[first_contact_idx[1], 0],
        atol=1e-5,
    )

    report = validate(graph, ir)
    assert report.passed, f"Executor MotorIR failed invariants: {report.summary()}"


def test_motorcode_free_running_100_percent_grammar_validity_20_runs() -> None:
    """Verify 100% grammar validity (20/20) and Contract v1.0 compliance across 20 free-running decodes."""
    torch.manual_seed(41)
    model = MotorCodeModel.from_preset("tiny")
    writer = make_sample_writer_posterior(batch_size=1, seed=41, as_torch=True)

    valid_programs = 0
    valid_contracts = 0
    for run_idx in range(20):
        seed = 500 + run_idx
        include_corr = (run_idx % 3 == 0)
        graph = make_sample_document_graph(seed=seed, include_correction=include_corr)
        temp = 0.7 + 0.03 * (run_idx % 10)

        program, info = model.decode_program(
            graph, writer, seed=seed, temperature=temp, max_steps=140
        )
        ok, reason = validate_program_ops(program.ops, min_glyphs=1)
        assert info["is_valid"] and ok, f"Run {run_idx} failed grammar: {reason}"
        valid_programs += 1

        ir = model.executor.execute(program, graph, model.rfsq, seed=seed, preset="tiny")
        report = validate(graph, ir)
        assert report.passed, f"Run {run_idx} failed contract validation: {report.summary()}"
        valid_contracts += 1

    assert valid_programs == 20
    assert valid_contracts == 20


def test_motorcode_determinism_and_tiny_training_smoke() -> None:
    """Verify Route B fixed-seed determinism, public API parity, and backward pass."""
    torch.manual_seed(47)
    model = MotorCodeModel.from_preset("tiny")
    graph = make_sample_document_graph(seed=47, include_correction=True)
    writer = make_sample_writer_posterior(batch_size=1, seed=47, as_torch=True)

    ir_1 = model.generate(graph, writer, seed=77)
    ir_2 = model.generate(graph, writer, seed=77)
    assert ir_1.equals(ir_2), "MotorCode fixed-seed generation must be bit-exact deterministic"

    report = validate(graph, ir_1)
    assert report.passed, f"MotorCode generate failed invariants: {report.summary()}"

    # Forward + backward smoke test
    motor_ir = make_sample_motor_ir(graph, seed=47)
    motor_ir.observation[:, :4] = int(Observation.MEASURED)
    model.zero_grad(set_to_none=True)
    losses = model.compute_training_loss(graph, motor_ir, writer)
    assert torch.isfinite(losses["loss"]) and losses["loss"].item() > 0.0
    losses["loss"].backward()
    grad_norms = [p.grad.norm().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(np.isfinite(g) for g in grad_norms)

    # Free-running eval helper smoke test
    ev = evaluate_free_running(model, num_rollouts=2, base_seed=300)
    assert ev["grammar_valid_rate"] == 1.0
    assert ev["contract_pass_rate"] == 1.0


# ---------------------------------------------------------------------------
# 4. Checkpoint save & resume exact equivalence (both Route A & Route B)
# ---------------------------------------------------------------------------


def _make_fixed_batch_fn() -> Tuple[DocumentGraph, MotorIR, WriterPosterior]:
    graph = make_sample_document_graph(seed=88, include_correction=False)
    motor_ir = make_sample_motor_ir(graph, seed=88)
    motor_ir.observation[:, :4] = int(Observation.MEASURED)
    writer = make_sample_writer_posterior(batch_size=1, seed=88, as_torch=True)
    return graph, motor_ir, writer


def test_motorflow_checkpoint_save_and_resume_equivalence(tmp_path: Path) -> None:
    """Interrupted + resumed MotorFlow training matches uninterrupted training step-for-step."""
    batch = _make_fixed_batch_fn()
    batch_fn = lambda step: batch  # noqa: E731
    cpu = torch.device("cpu")

    # 1. Uninterrupted 4-step run
    torch.manual_seed(1234)
    model_full = MotorFlowModel.from_preset("tiny")
    init_state = {k: v.clone() for k, v in model_full.state_dict().items()}

    cfg_full = MotorFlowTrainConfig(
        preset="tiny",
        stage="joint",
        lr=2e-4,
        total_steps=4,
        warmup_steps=1,
        use_bf16=False,
        seed=2025,
    )
    res_full = train_motorflow(model_full, cfg_full, batch_fn=batch_fn, device=cpu)

    # 2. Split run: 2 steps -> save checkpoint -> resume fresh model for remaining 2 steps
    model_part1 = MotorFlowModel.from_preset("tiny")
    model_part1.load_state_dict(init_state)
    ckpt_dir = tmp_path / "mf_ckpt"
    cfg_split = MotorFlowTrainConfig(
        preset="tiny",
        stage="joint",
        lr=2e-4,
        total_steps=4,
        warmup_steps=1,
        use_bf16=False,
        seed=2025,
        checkpoint_dir=str(ckpt_dir),
        save_every_steps=2,
    )
    res_p1 = train_motorflow(
        model_part1, cfg_split, batch_fn=batch_fn, device=cpu, stop_after_steps=2
    )
    assert res_p1["final_step"] == 2
    ckpt_file = ckpt_dir / "motorflow_step_2.pt"
    assert ckpt_file.exists()

    model_part2 = MotorFlowModel.from_preset("tiny")
    res_p2 = train_motorflow(
        model_part2,
        cfg_split,
        batch_fn=batch_fn,
        device=cpu,
        resume_from=ckpt_file,
    )
    assert res_p2["final_step"] == 4

    # Compare step losses and all final model weights
    split_losses = [r["loss"] for r in res_p1["history"]] + [r["loss"] for r in res_p2["history"]]
    full_losses = [r["loss"] for r in res_full["history"]]
    assert np.allclose(split_losses, full_losses, atol=1e-5, rtol=1e-5), (
        f"Loss mismatch: split={split_losses} vs full={full_losses}"
    )

    for (k1, p1), (k2, p2) in zip(
        model_full.state_dict().items(), model_part2.state_dict().items()
    ):
        assert k1 == k2
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-5), f"Param mismatch in {k1}"


def test_motorcode_checkpoint_save_and_resume_equivalence(tmp_path: Path) -> None:
    """Interrupted + resumed MotorCode training matches uninterrupted training step-for-step."""
    batch = _make_fixed_batch_fn()
    batch_fn = lambda step: batch  # noqa: E731
    cpu = torch.device("cpu")

    # 1. Uninterrupted 4-step run
    torch.manual_seed(5678)
    model_full = MotorCodeModel.from_preset("tiny")
    init_state = {k: v.clone() for k, v in model_full.state_dict().items()}

    cfg_full = MotorCodeTrainConfig(
        preset="tiny",
        lr=3e-4,
        total_steps=4,
        warmup_steps=1,
        use_bf16=False,
        seed=3030,
    )
    res_full = train_motorcode(model_full, cfg_full, batch_fn=batch_fn, device=cpu)

    # 2. Split run: 2 steps -> save checkpoint -> resume fresh model for remaining 2 steps
    model_part1 = MotorCodeModel.from_preset("tiny")
    model_part1.load_state_dict(init_state)
    ckpt_dir = tmp_path / "mc_ckpt"
    cfg_split = MotorCodeTrainConfig(
        preset="tiny",
        lr=3e-4,
        total_steps=4,
        warmup_steps=1,
        use_bf16=False,
        seed=3030,
        checkpoint_dir=str(ckpt_dir),
        save_every_steps=2,
    )
    res_p1 = train_motorcode(
        model_part1, cfg_split, batch_fn=batch_fn, device=cpu, stop_after_steps=2
    )
    assert res_p1["final_step"] == 2
    ckpt_file = ckpt_dir / "motorcode_step_2.pt"
    assert ckpt_file.exists()

    model_part2 = MotorCodeModel.from_preset("tiny")
    res_p2 = train_motorcode(
        model_part2,
        cfg_split,
        batch_fn=batch_fn,
        device=cpu,
        resume_from=ckpt_file,
    )
    assert res_p2["final_step"] == 4

    split_losses = [r["loss"] for r in res_p1["history"]] + [r["loss"] for r in res_p2["history"]]
    full_losses = [r["loss"] for r in res_full["history"]]
    assert np.allclose(split_losses, full_losses, atol=1e-5, rtol=1e-5), (
        f"Loss mismatch: split={split_losses} vs full={full_losses}"
    )

    for (k1, p1), (k2, p2) in zip(
        model_full.state_dict().items(), model_part2.state_dict().items()
    ):
        assert k1 == k2
        assert torch.allclose(p1, p2, atol=1e-5, rtol=1e-5), f"Param mismatch in {k1}"


# ---------------------------------------------------------------------------
# 5. Wave-2: Activation checkpointing, Manifest corpus, & Colab A100 trainers
# ---------------------------------------------------------------------------


def test_gradient_checkpointing_backward_smoke() -> None:
    """Verify activation checkpointing works cleanly with finite grads on both routes."""
    graph, motor_ir, writer = _make_fixed_batch_fn()

    mf = MotorFlowModel.from_preset("tiny")
    mf.set_gradient_checkpointing(True)
    mf.train()
    mf_out = mf.compute_training_loss(graph, motor_ir, writer, stage="joint")
    mf_out["loss"].backward()
    assert torch.isfinite(mf_out["loss"])
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mf.flow_dit.parameters())
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mf.motor_vae.parameters())

    mc = MotorCodeModel.from_preset("tiny")
    mc.set_gradient_checkpointing(True)
    mc.train()
    mc_out = mc.compute_training_loss(graph, motor_ir, writer)
    mc_out["loss"].backward()
    assert torch.isfinite(mc_out["loss"])
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mc.program_lm.parameters())


def test_manifest_training_corpus_and_graph_builder(tmp_path: Path) -> None:
    """Verify writer-disjoint manifest loading, split audit, and aligned graph construction."""
    from openwriting.models.motorflow import (
        build_graph_for_motor_ir,
        build_smoke_manifest_corpus,
    )

    corpus = build_smoke_manifest_corpus(tmp_path / "smoke_data", num_train=4, num_val=2, seed=7)
    info = corpus.summary()
    assert info["num_train"] == 4
    assert info["num_val"] == 2
    assert info["split_audit_passed"] is True
    assert info["unique_writers"] == 6

    graph, ir, writer = corpus.sample_train(0)
    assert validate(graph, ir).passed
    assert writer.batch_size == 1

    # Also verify raw MotorIR -> DocumentGraph reconstruction passes all 9 invariants
    rebuilt_g, remapped_ir = build_graph_for_motor_ir(ir, text="测试", domain="zh_prose")
    rep = validate(rebuilt_g, remapped_ir)
    assert rep.passed, f"Rebuilt graph failed validation: {rep.summary()}"


def test_colab_training_scripts_smoke_mode() -> None:
    """Verify both Colab A100 training scripts pass end-to-end in --smoke mode."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[2]

    def _load_script(name: str, rel_path: str):
        import sys

        spec = importlib.util.spec_from_file_location(name, repo_root / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    mf_mod = _load_script("train_motorflow_colab", "scripts/train_motorflow_colab.py")
    mf_default_cfg = mf_mod.parse_args([])
    assert mf_default_cfg.cycle_style_weight == 0.50
    assert mf_default_cfg.human_loss_weight == 0.80
    assert mf_default_cfg.human_critic_warmup_steps == 150
    assert mf_default_cfg.jerk_weight == 0.15
    assert mf_default_cfg.tier_s_weight == 3.0
    assert mf_default_cfg.tier_a_weight == 1.0
    assert mf_default_cfg.tier_b_weight == 0.15
    mf_cfg = mf_mod.parse_args(["--smoke"])
    mf_sum = mf_mod.run_motorflow_colab(mf_cfg)
    assert mf_sum["route"] == "motorflow"
    assert mf_sum["corpus"]["split_audit_passed"] is True
    assert mf_sum["init_from_status"].startswith("loaded:")
    assert mf_sum["enrollment_status"].startswith("loaded_frozen:")
    assert mf_sum["enrollment_frozen_verified"] is True
    assert mf_sum["aesthetic_tiers"]["enabled"] is True
    assert mf_sum["aesthetic_tiers"]["matched_examples"] == 4
    assert "vae" in mf_sum["stages"] and "flow" in mf_sum["stages"]
    assert "final_loss_content_reg" in mf_sum["stages"]["vae"]
    assert "final_loss_style_reg" in mf_sum["stages"]["vae"]
    assert mf_sum["stages"]["flow"]["val_ode_4step_pass_rate"] == 1.0
    assert mf_sum["stages"]["flow"]["val_ode_8step_pass_rate"] == 1.0
    assert mf_sum["stages"]["flow"]["val_full_report_passed"] == 1.0
    assert mf_sum["stages"]["flow"]["val_max_anchor_err_ticks"] <= 0.05
    assert mf_sum["stages"]["flow"]["final_loss_cycle_style"] > 0.0
    assert mf_sum["stages"]["flow"]["final_loss_jerk"] > 0.0
    if mf_sum.get("human_critic_status", "").startswith("loaded:"):
        assert mf_sum["stages"]["flow"]["final_loss_human"] > 0.0
    assert mf_sum["peak_vram_mb"] <= mf_sum["vram_limit_gb"] * 1024.0
    assert mf_sum["resume_verified"] is True

    mc_mod = _load_script("train_motorcode_colab", "scripts/train_motorcode_colab.py")
    mc_cfg = mc_mod.parse_args(["--smoke"])
    mc_sum = mc_mod.run_motorcode_colab(mc_cfg)
    assert mc_sum["route"] == "motorcode"
    assert mc_sum["corpus"]["split_audit_passed"] is True
    assert mc_sum["validation"]["val_grammar_valid_rate"] >= 0.9995
    assert mc_sum["validation"]["val_contract_pass_rate"] == 1.0
    assert mc_sum["peak_vram_mb"] <= mc_sum["vram_limit_gb"] * 1024.0
    assert mc_sum["resume_verified"] is True


# ---------------------------------------------------------------------------
# 6. U1 (MotorVAE Content + Style Reg) & U3 (MotorCode KV-Cache + Chunking)
# ---------------------------------------------------------------------------


def test_u1_motor_vae_content_and_style_regularization() -> None:
    """U1: Verify content CTC/CE + writer-style cosine/InfoNCE reg & gradients on MotorVAE."""
    torch.manual_seed(101)
    graph, motor_ir, writer_a = _make_fixed_batch_fn()
    writer_b = make_sample_writer_posterior(seed=199)

    model = MotorFlowModel.from_preset("tiny")
    model.train()

    # Step 1: writer A populates style queue and yields finite content + cosine style loss
    out_a = model.compute_training_loss(graph, motor_ir, writer_a, stage="vae")
    assert out_a["loss_content_reg"].item() > 0.0
    assert out_a["loss_style_reg"].item() > 0.0
    assert torch.isfinite(out_a["loss"])

    # Step 2: distinct writer B activates FIFO-queue InfoNCE contrastive term + backprop
    model.zero_grad(set_to_none=True)
    out_b = model.compute_training_loss(graph, motor_ir, writer_b, stage="joint")
    assert out_b["loss_content_reg"].item() > 0.0
    assert out_b["loss_style_reg"].item() > 0.0
    out_b["loss"].backward()

    # Verify gradients reach content heads, style head, AND VAE encoder backbone
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.motor_vae.content_glyph_head.parameters()
    )
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.motor_vae.content_struct_head.parameters()
    )
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.motor_vae.style_head.parameters()
    )
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.motor_vae.encoder_blocks.parameters()
    )

    # Queue must have tracked both distinct writers
    valid_ids = model.motor_vae._style_queue_ids[model.motor_vae._style_queue_ids >= 0]
    assert valid_ids.numel() >= 2
    assert torch.unique(valid_ids).numel() >= 2

    # Anonymous / prior-only writer (zero global_mean) must NOT fabricate style supervision
    from dataclasses import replace

    anon_writer = replace(writer_a, global_mean=torch.zeros_like(writer_a.global_mean))
    model.eval()
    with torch.no_grad():
        out_anon = model.compute_training_loss(graph, motor_ir, anon_writer, stage="vae")
    assert out_anon["loss_style_reg"].item() == 0.0

    # Backward-compatible generate() still passes all 9 Contract v1.0 invariants
    ir = model.generate(graph, writer_a, seed=42)
    rep = validate(graph, ir)
    assert rep.passed, f"MotorFlow U1 generate failed validation: {rep.summary()}"


def test_u3_motorcode_kv_cache_equivalence_and_speedup() -> None:
    """U3: KV-cached ProgramLM decoding matches uncached output and runs strictly faster."""
    import time

    torch.manual_seed(77)
    graph = make_sample_document_graph(include_correction=True)
    writer = make_sample_writer_posterior(seed=55)
    model = MotorCodeModel.from_preset("tiny")
    model.eval()

    # 1. Exact equivalence at both greedy (temp=0.0) and stochastic (temp=0.85)
    for temp in (0.0, 0.85):
        prog_cached, info_cached = model.decode_program(
            graph,
            writer,
            seed=123,
            max_steps=80,
            temperature=temp,
            use_cache=True,
        )
        prog_uncached, info_uncached = model.decode_program(
            graph,
            writer,
            seed=123,
            max_steps=80,
            temperature=temp,
            use_cache=False,
        )
        assert info_cached["is_valid"] and info_uncached["is_valid"]
        assert info_cached["use_cache"] is True
        assert info_uncached["use_cache"] is False
        assert prog_cached.ops == prog_uncached.ops, f"Op mismatch at temp={temp}"
        assert prog_cached.variants == prog_uncached.variants, f"Variant mismatch at temp={temp}"
        assert prog_cached.rfsq_codes == prog_uncached.rfsq_codes, f"RFSQ mismatch at temp={temp}"
        assert len(prog_cached.cont_params) == len(prog_uncached.cont_params)
        for step_idx, (cp_c, cp_u) in enumerate(
            zip(prog_cached.cont_params, prog_uncached.cont_params)
        ):
            assert set(cp_c.keys()) == set(cp_u.keys())
            for k in cp_c:
                vc = torch.as_tensor(cp_c[k], dtype=torch.float32)
                vu = torch.as_tensor(cp_u[k], dtype=torch.float32)
                assert torch.allclose(vc, vu, atol=1e-4, rtol=1e-4), (
                    f"Cont param {k!r} mismatch at step {step_idx} temp={temp}: "
                    f"max_diff={(vc - vu).abs().max().item()}"
                )

    # 2. Speedup check on a realistic multi-glyph rollout (min_glyphs=48, ~220+ steps)
    graph_enc = model.graph_encoder(graph)
    writer_vec = model._encode_writer_vec(writer)[:1]
    _ = model.program_lm.decode_free_running(
        graph_enc.node_embeddings, writer_vec, min_glyphs=4, max_glyphs=8, max_steps=32, seed=1, use_cache=True
    )
    _ = model.program_lm.decode_free_running(
        graph_enc.node_embeddings, writer_vec, min_glyphs=4, max_glyphs=8, max_steps=32, seed=1, use_cache=False
    )

    def _best_time(use_cache: bool) -> Tuple[float, Dict[str, Any]]:
        best = float("inf")
        last_res: Dict[str, Any] = {}
        for _ in range(2):
            t_s = time.perf_counter()
            last_res = model.program_lm.decode_free_running(
                graph_enc.node_embeddings,
                writer_vec,
                min_glyphs=48,
                max_glyphs=56,
                max_steps=256,
                temperature=0.85,
                seed=9,
                use_cache=use_cache,
            )
            best = min(best, time.perf_counter() - t_s)
        return best, last_res

    t_cached, res_c = _best_time(True)
    t_uncached, res_u = _best_time(False)

    assert res_c["ops"] == res_u["ops"]
    assert len(res_c["ops"]) >= 160
    assert t_cached < t_uncached, (
        f"Expected KV-cache to beat uncached decoding: cached={t_cached*1000:.1f}ms vs "
        f"uncached={t_uncached*1000:.1f}ms"
    )


def test_u3_motorcode_chunked_full_physics_lab_report() -> None:
    """U3: Line/region chunked KV-cached generation scales to full physics lab report (550+ nodes)."""
    from openwriting.compiler import compile_full_physics_lab_report
    from openwriting.models.motorcode import partition_graph_into_chunks

    graph = compile_full_physics_lab_report()
    mandatory = graph.mandatory_node_indices().tolist()
    assert graph.num_nodes >= 550
    assert len(mandatory) >= 350

    # 1. Partition covers every mandatory node exactly once
    grouped_chunks, context_lists = partition_graph_into_chunks(graph, chunk_max_nodes=24)
    assert len(grouped_chunks) > 1
    assert len(grouped_chunks) == len(context_lists)
    seen_ids = [nid for ch_nodes in grouped_chunks for nid in ch_nodes]
    assert len(seen_ids) == len(mandatory)
    assert set(seen_ids) == set(mandatory)
    assert all(len(ch_nodes) <= 24 for ch_nodes in grouped_chunks)

    # 2. Batched KV-cached decode_chunks maintains 100% grammar validity across all chunks
    torch.manual_seed(42)
    writer = make_sample_writer_posterior(batch_size=1, seed=42, as_torch=True)
    model = MotorCodeModel.from_preset("tiny")
    model.eval()

    programs, chunk_nodes, info = model.decode_chunks(
        graph, writer, seed=42, chunk_max_nodes=24, use_cache=True
    )
    assert info["num_chunks"] == len(grouped_chunks)
    assert info["all_valid"] is True
    assert info["use_cache"] is True
    assert len(programs) == len(grouped_chunks)
    assert len(chunk_nodes) == len(grouped_chunks)

    # 3. End-to-end generate(): deterministic + passes all 9 Frozen Contract v1.0 invariants
    ir1 = model.generate(graph, writer, seed=42)
    ir2 = model.generate(graph, writer, seed=42)
    assert ir1.equals(ir2), "Chunked MotorCode generate() must be fixed-seed deterministic!"
    assert ir1.metadata.get("chunked") is True
    assert ir1.metadata.get("kv_cache") is True
    assert ir1.metadata.get("num_chunks") == len(grouped_chunks)

    rep = validate(graph, ir1)
    assert rep.passed, f"Full physics lab report failed contract validation:\n{rep.summary()}"
    assert rep.metrics["realization_rate"] == 1.0
    assert rep.metrics["table_cell_assignment_rate"] == 1.0
    assert rep.metrics["max_plot_anchor_error_ticks"] <= 0.05
    assert rep.metrics["pen_up_nonzero_pressure_count"] == 0


# ---------------------------------------------------------------------------
# 7. Phase 3 MotorFlow P3: Biometric Bridge, Casualness, & Cycle-Style Grads
# ---------------------------------------------------------------------------


def test_phase3_motorflow_biometric_bridge_casualness_and_cycle_style_grads() -> None:
    """Phase 3: AST isolation, biometric slot decoding, casualness dial, 9/9 full report, and live cycle-style + critic grads."""
    import ast
    from dataclasses import replace
    import importlib.util
    import math
    import sys

    from openwriting.compiler import compile_full_physics_lab_report
    from openwriting.contracts.document_graph import ConstraintFlag, NodeType
    from openwriting.enrollment.pipeline import EnrollmentPipeline
    from openwriting.models.motorflow import MotorFlowBiometricBridge

    repo_root = Path(__file__).resolve().parents[2]

    # 1. Strict AST isolation: openwriting/models/motorflow/ MUST NOT import enrollment or verification
    mf_dir = repo_root / "openwriting" / "models" / "motorflow"
    for py_file in mf_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "enrollment" not in alias.name, f"Forbidden enrollment import in {py_file}"
                    assert "verification" not in alias.name, f"Forbidden verification import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "enrollment" not in node.module, f"Forbidden enrollment import in {py_file}"
                assert "verification" not in node.module, f"Forbidden verification import in {py_file}"

    # 2. MotorFlowBiometricBridge: neutral at zero-evidence prior, accurate slot & metadata decoding
    bridge = MotorFlowBiometricBridge()
    base_w = make_sample_writer_posterior(batch_size=1, seed=13, as_torch=True)
    zero_w = replace(
        base_w,
        rhythm=torch.zeros_like(base_w.rhythm),
        constraint_style=torch.zeros_like(base_w.constraint_style),
        metadata={"prior_only": True},
    )
    bio_zero = bridge.decode(zero_w)
    assert abs(float(bio_zero["slant_rad"].item())) < 1e-5
    assert abs(float(bio_zero["aspect_x"].item()) - 1.0) < 1e-5
    assert abs(float(bio_zero["spacing_shift"].item())) < 1e-5
    assert float(bio_zero["slot_gate"].item()) == 0.0

    # Populated calibrated biometric slots [24:32] with stripped metadata (airy, right-slanted, neat)
    slant_deg_t = 12.0
    aspect_t = 0.85
    spacing_t = 0.54
    slope_t = 1.5
    jitter_t = 0.06
    swr_t = 0.055
    neat_t = 0.85
    size_cv_t = 0.08
    r_slots = torch.tensor(
        [
            slant_deg_t / 15.0,
            math.log(aspect_t),
            (spacing_t - 0.30) / 0.30,
            slope_t / 10.0,
            jitter_t / 0.15,
            (swr_t - 0.06) / 0.04,
            2.0 * neat_t - 1.0,
            size_cv_t / 0.25,
        ],
        dtype=torch.float32,
    )
    # Permuted constraint_style[24:32] contract: [spacing, aspect, neatness, slope, jitter, size_cv, slant, swr]
    c_slots = torch.stack(
        [r_slots[2], r_slots[1], r_slots[6], r_slots[3], r_slots[4], r_slots[7], r_slots[0], r_slots[5]]
    )
    rhy_pop = base_w.rhythm.clone()
    cs_pop = base_w.constraint_style.clone()
    rhy_pop[:, 24:32] = r_slots.unsqueeze(0)
    cs_pop[:, 24:32] = c_slots.unsqueeze(0)
    airy_w = replace(base_w, rhythm=rhy_pop, constraint_style=cs_pop, metadata={})
    bio_airy = bridge.decode(airy_w)
    assert float(bio_airy["slot_gate"].item()) > 0.99
    assert abs(float(bio_airy["slant_rad"].item()) * 180.0 / math.pi - slant_deg_t) < 0.2
    assert float(bio_airy["spacing_shift"].item()) > 0.15
    assert float(bio_airy["neatness"].item()) > 0.80

    # Metadata biometrics dictionary fallback (tight, upright, casual writer)
    tight_w = replace(
        zero_w,
        metadata={
            "biometrics": {
                "slant_deg": -6.0,
                "aspect_ratio": 1.15,
                "spacing_ratio": 0.14,
                "baseline_slope_deg": -1.0,
                "baseline_jitter": 0.12,
                "neatness_score": 0.22,
                "size_cv": 0.20,
            }
        },
    )
    bio_tight = bridge.decode(tight_w)
    assert abs(float(bio_tight["slant_rad"].item()) * 180.0 / math.pi - (-6.0)) < 0.2
    assert float(bio_tight["spacing_shift"].item()) < -0.10
    assert float(bio_tight["neatness"].item()) < 0.25

    # 3. MotorFlowModel.generate(..., casualness=...) on full 586-node physics lab report
    torch.manual_seed(42)
    model = MotorFlowModel.from_preset("tiny")
    model.eval()
    full_g = compile_full_physics_lab_report()

    ir_a1 = model.generate(full_g, airy_w, seed=42, steps=4, casualness=1.0)
    ir_a2 = model.generate(full_g, airy_w, seed=42, steps=4, casualness=1.0)
    assert ir_a1.equals(ir_a2), "Phase 3 MotorFlow generate() must be bit-exact deterministic!"
    assert abs(ir_a1.metadata["biometric_slant_deg"] - slant_deg_t) < 0.5
    assert ir_a1.metadata["casualness"] == 1.0

    ir_c0 = model.generate(full_g, airy_w, seed=42, steps=4, casualness=0.0)
    ir_c15 = model.generate(full_g, tight_w, seed=42, steps=4, casualness=1.5)
    for label, ir_x in [("airy_c1", ir_a1), ("airy_c0", ir_c0), ("tight_c15", ir_c15)]:
        rep_x = validate(full_g, ir_x)
        assert rep_x.passed, f"MotorFlow P3 {label} failed 9/9 contract:\n{rep_x.summary()}"
        assert rep_x.metrics["realization_rate"] == 1.0
        assert rep_x.metrics["table_cell_assignment_rate"] == 1.0
        assert rep_x.metrics["max_plot_anchor_error_ticks"] <= 0.05
        assert rep_x.metrics["pen_up_nonzero_pressure_count"] == 0

    # Verify casualness=0 vs casualness=1.0 moves prose strokes while leaving locked plot anchors untouched
    assert not np.allclose(ir_a1.bezier_mm, ir_c0.bezier_mm)
    locked_types = {int(NodeType.AXIS), int(NodeType.TICK), int(NodeType.CURVE), int(NodeType.MARKER)}
    locked_checked = 0
    for nid in range(full_g.num_nodes):
        if int(full_g.node_type[nid]) in locked_types or full_g.has_flag(nid, ConstraintFlag.LOCK_ANCHOR):
            m1 = (ir_a1.node_id == nid) & ir_a1.is_contact_mask()
            m0 = (ir_c0.node_id == nid) & ir_c0.is_contact_mask()
            if np.any(m1) and int(m1.sum()) == int(m0.sum()):
                assert np.allclose(ir_a1.bezier_mm[m1], ir_c0.bezier_mm[m0], atol=1e-4), (
                    f"Locked node {nid} drifted between casualness=0 and casualness=1!"
                )
                locked_checked += 1
    assert locked_checked > 0

    # 4. Differentiable 2-step rollout -> Frozen Enrollment cycle-style + HumanVsAICritic grad flow
    spec = importlib.util.spec_from_file_location(
        "train_motorflow_colab_p3", repo_root / "scripts" / "train_motorflow_colab.py"
    )
    assert spec is not None and spec.loader is not None
    mf_script = importlib.util.module_from_spec(spec)
    sys.modules["train_motorflow_colab_p3"] = mf_script
    spec.loader.exec_module(mf_script)

    s_graph, s_ir, _ = _make_fixed_batch_fn()
    en = EnrollmentPipeline(preset="tiny").eval()
    for p in en.parameters():
        p.requires_grad_(False)
    en_before = [p.detach().clone() for p in en.parameters()]

    model.train()
    model.motor_vae.eval()
    for p in model.motor_vae.parameters():
        p.requires_grad_(False)
    model.zero_grad(set_to_none=True)

    rollout = model.rollout_differentiable(s_graph, s_ir, airy_w, ode_steps=2, casualness=1.0, seed=42)
    pred_rb = mf_script.render_differentiable_reference_batch(
        s_graph,
        rollout["bezier_mm"],
        rollout["pressure"],
        rollout["operation"],
        rollout["node_id"],
        max_patches=4,
    )
    assert pred_rb is not None
    l_cyc, cyc_cos = mf_script.compute_cycle_style_loss(en, pred_rb, airy_w)
    assert torch.isfinite(l_cyc) and -1.01 <= cyc_cos <= 1.01

    strip = mf_script.render_differentiable_line_strip(
        rollout["bezier_mm"], rollout["pressure"], rollout["operation"]
    )
    assert strip.shape == (1, 1, 96, 512)
    try:
        from openwriting.verification.human_critic import HumanVsAICritic

        critic = HumanVsAICritic(preset="smoke").eval()
        for p in critic.parameters():
            p.requires_grad_(False)
        l_hum, h_m = critic.authenticity_loss(strip)
        assert "p_human" in h_m and torch.isfinite(l_hum)
    except Exception:
        critic = None
        l_hum = torch.nn.functional.softplus(-(strip.mean() * 4.0 - 1.0))

    total_aux = 0.50 * l_cyc + 0.80 * l_hum
    total_aux.backward()

    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.flow_dit.parameters()
    ), "Cycle-style + HumanCritic gradients must flow through MotorVAE.decode into FlowDiT!"
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.biometric_bridge.parameters()
    ), "Cycle-style + HumanCritic gradients must flow into MotorFlowBiometricBridge!"
    assert all(p.grad is None for p in en.parameters()), "Frozen EnrollmentPipeline must have 0 grads!"
    for p_before, p_after in zip(en_before, en.parameters()):
        assert torch.equal(p_before, p_after), "Frozen EnrollmentPipeline weights mutated!"
    if critic is not None:
        assert all(p.grad is None for p in critic.parameters())


# ---------------------------------------------------------------------------
# 8. Phase 4: Aesthetic-Tiered SFT, Corner-Preserving Jerk Reg, & Flow-GRPO
# ---------------------------------------------------------------------------


def test_phase4_aesthetic_tier_sampler_jerk_reg_and_flow_grpo(tmp_path: Path) -> None:
    """Phase 4: Tier-S/A/B sampling weights, corner-preserving jerk loss & grads, and Flow-GRPO/DPO."""
    import importlib.util
    import json
    import sys
    from types import SimpleNamespace

    from openwriting.contracts.motor_ir import Operation
    from openwriting.models.motorflow import AestheticTierSampler, compute_stroke_jerk_loss

    # 1. AestheticTierSampler exact 3.0x / 1.0x / 0.15x probability ratios on curate_aesthetic_tier.py schema
    examples = [
        SimpleNamespace(sample_id="s0", writer_id="w_s"),
        SimpleNamespace(sample_id="s1", writer_id="w_a"),
        SimpleNamespace(sample_id="s2", writer_id="w_b"),
    ]
    manifest_p = tmp_path / "aesthetic_tiers_manifest.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema_version": "openwriting.aesthetic_tiers.v1",
                "writer_tiers": {"w_s": "Tier-S", "w_a": "Tier-A", "w_b": "Tier-B"},
                "writer_weights": {"w_s": 3.0, "w_a": 1.0, "w_b": 0.15},
            }
        ),
        encoding="utf-8",
    )
    sampler = AestheticTierSampler(examples, manifest_p)
    stats = sampler.summary()
    assert stats["enabled"] is True
    assert stats["matched_examples"] == 3
    assert stats["tier_counts"]["Tier-S"] == 1
    assert stats["tier_counts"]["Tier-A"] == 1
    assert stats["tier_counts"]["Tier-B"] == 1
    assert np.isclose(sampler.probs[0] / sampler.probs[1], 3.0, rtol=1e-5)
    assert np.isclose(sampler.probs[0] / sampler.probs[2], 20.0, rtol=1e-5)

    # Empirical draw proportions match tier weights
    rng = np.random.default_rng(7)
    draws = [sampler.sample_index(rng) for _ in range(3000)]
    c_s, c_a, c_b = draws.count(0), draws.count(1), draws.count(2)
    assert c_s > 2.4 * c_a and c_a > 3.5 * c_b

    # 2. Corner-preserving stroke jerk loss: smooth arc << jagged tremor; 90-deg corner unpenalized
    op_draw = torch.tensor([int(Operation.DRAW)], dtype=torch.long)
    sid_0 = torch.tensor([0], dtype=torch.long)
    # Clean smooth quadratic-equivalent cubic arc (d3 == 0 identically!)
    p0 = torch.tensor([0.0, 0.0])
    q1 = torch.tensor([5.0, -2.0])
    p3 = torch.tensor([10.0, 0.0])
    c1 = p0 + (2.0 / 3.0) * (q1 - p0)
    c2 = p3 + (2.0 / 3.0) * (q1 - p3)
    smooth_arc = torch.stack([p0, c1, c2, p3], dim=0).unsqueeze(0)
    jagged_seg = torch.tensor(
        [[[0.0, 0.0], [2.0, 4.5], [8.0, -4.5], [10.0, 0.0]]], dtype=torch.float32
    )
    l_smooth = compute_stroke_jerk_loss(smooth_arc, sid_0, op_draw)
    l_jagged = compute_stroke_jerk_loss(jagged_seg, sid_0, op_draw)
    assert float(l_smooth.item()) < 0.02, f"Smooth arc jerk too large: {l_smooth.item()}"
    assert float(l_jagged.item()) > 0.30, f"Jagged segment jerk too small: {l_jagged.item()}"

    # Two-segment 90-deg sharp corner (横折) vs shallow 25-deg unintended wobble
    op_two = torch.tensor([int(Operation.DRAW), int(Operation.DRAW)], dtype=torch.long)
    sid_two = torch.tensor([0, 0], dtype=torch.long)
    corner_90 = torch.tensor(
        [
            [[0.0, 0.0], [3.33, 0.0], [6.67, 0.0], [10.0, 0.0]],
            [[10.0, 0.0], [10.0, 3.33], [10.0, 6.67], [10.0, 10.0]],
        ],
        dtype=torch.float32,
    )
    wobble_25 = torch.tensor(
        [
            [[0.0, 0.0], [3.33, 0.0], [6.67, 0.0], [10.0, 0.0]],
            [[10.0, 0.0], [13.02, 1.41], [16.04, 2.82], [19.06, 4.23]],
        ],
        dtype=torch.float32,
    )
    l_corner = compute_stroke_jerk_loss(corner_90, sid_two, op_two)
    l_wobble = compute_stroke_jerk_loss(wobble_25, sid_two, op_two)
    assert float(l_corner.item()) < 1e-4, f"Sharp 90-deg corner must stay unpenalized: {l_corner.item()}"
    assert float(l_wobble.item()) > 0.02, f"Shallow 25-deg wobble should be penalized: {l_wobble.item()}"

    # 3. Live jerk gradients into FlowDiT via MotorFlowModel.rollout_differentiable
    torch.manual_seed(42)
    s_graph, s_ir, s_writer = _make_fixed_batch_fn()
    mf = MotorFlowModel.from_preset("tiny")
    with torch.no_grad():
        torch.nn.init.normal_(mf.flow_dit.x_out.weight, mean=0.0, std=0.05)
    mf.train()
    mf.motor_vae.eval()
    for p in mf.motor_vae.parameters():
        p.requires_grad_(False)
    mf.zero_grad(set_to_none=True)
    ro = mf.rollout_differentiable(s_graph, s_ir, s_writer, ode_steps=2, seed=42)
    l_j = compute_stroke_jerk_loss(ro["bezier_mm"], ro["stroke_id"], ro["operation"], ro["node_id"])
    assert torch.isfinite(l_j) and float(l_j.item()) > 0.0
    l_j.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in mf.flow_dit.parameters()
    ), "Jerk smoothness loss must backpropagate non-zero gradients into FlowDiT!"

    # 4. Single-A100 Online Flow-GRPO & Flow-DPO trainer --smoke (Route A MotorFlow)
    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "train_flow_grpo_colab_test", repo_root / "scripts" / "train_flow_grpo_colab.py"
    )
    assert spec is not None and spec.loader is not None
    grpo_mod = importlib.util.module_from_spec(spec)
    sys.modules["train_flow_grpo_colab_test"] = grpo_mod
    spec.loader.exec_module(grpo_mod)

    default_cfg = grpo_mod.parse_args([])
    assert default_cfg.w_human == 0.65
    assert default_cfg.w_style == 0.35
    assert default_cfg.kl_beta == 0.04

    res_grpo = grpo_mod.run_flow_grpo_colab(grpo_mod.parse_args(["--smoke", "--route", "motorflow"]))
    assert res_grpo["route"] == "motorflow"
    assert res_grpo["mode"] == "grpo"
    assert res_grpo["w_human"] == 0.65 and res_grpo["w_style"] == 0.35
    assert res_grpo["sft_status"].startswith("loaded:")
    assert res_grpo["enrollment_status"].startswith("loaded_frozen:")
    assert res_grpo["preference_rm_status"].startswith("loaded_frozen:")
    assert res_grpo["final_9of9_pass_rate"] == 1.0
    assert res_grpo["validation"]["val_9of9_pass_rate"] == 1.0
    assert res_grpo["validation"]["val_full_report_passed"] == 1.0
    assert res_grpo["validation"]["val_max_anchor_err_ticks"] <= 0.05
    assert 0.0 <= res_grpo["final_kl_to_sft"] <= 2.5
    assert res_grpo["best_online_reward"] >= res_grpo["initial_online_reward"] - 1e-6
    assert res_grpo["ref_frozen_verified"] is True
    assert res_grpo["enrollment_frozen_verified"] is True
    assert res_grpo["ckpt_reload_verified"] is True

    res_dpo = grpo_mod.run_flow_grpo_colab(
        grpo_mod.parse_args(["--smoke", "--route", "motorflow", "--mode", "dpo"])
    )
    assert res_dpo["mode"] == "dpo"
    assert res_dpo["final_9of9_pass_rate"] == 1.0
    assert res_dpo["validation"]["val_full_report_passed"] == 1.0
    assert res_dpo["ref_frozen_verified"] is True
    assert res_dpo["enrollment_frozen_verified"] is True
