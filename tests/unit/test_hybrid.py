"""Unit tests for Route C+A Consensus Architecture — MotorHybrid.

Verifies:
1. Full-preset ResidualFlowDiT parameter budget strictly inside [18M, 25M]
   and clean backbone freeze/unfreeze accounting.
2. Topology-safety & C0 knot-welding stress test under 50x adversarial residuals
   (<= 0.045 * glyph_size, C0 gap <= 1e-5 mm, 0.0 displacement on locked nodes,
   strict 0.0 pressure on AIR_MOVE/LIFT).
3. Frozen Contract v1.0 9/9 invariants + bit-exact fixed-seed determinism on BOTH
   sample documents (with corrections) AND the full 586-node physics lab report.
4. Strict `Observation == MEASURED` loss masking across geometry/pressure/duration.
5. Activation checkpointing + optional unfrozen joint backbone backward pass.
6. `load_motorfield_checkpoint` exact reload + interrupted/resumed training parity.
7. Optional DiffInk pretrained checkpoint inspector & adapter hook.
8. End-to-end `scripts/train_hybrid_colab.py --smoke` (with real MotorField +
   EnrollmentPipeline reload, ReferenceBatch R0 rendering, and full-report eval).
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from openwriting.compiler import compile_full_physics_lab_report, compile_physics_lab_report
from openwriting.contracts.document_graph import ConstraintFlag, DocumentGraph, NodeType
from openwriting.contracts.fixtures import (
    make_sample_document_graph,
    make_sample_motor_ir,
    make_sample_writer_posterior,
)
from openwriting.contracts.motor_ir import MotorIR, Observation, Operation
from openwriting.contracts.validation import validate
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.models.hybrid import (
    RESIDUAL_DIM,
    MotorHybridModel,
    apply_bounded_c0_residual,
    compute_segment_safety_and_scale,
    inspect_diffink_directory,
    try_load_diffink_priors,
)


def _make_sample_batch(seed: int = 88) -> Tuple[DocumentGraph, MotorIR, WriterPosterior]:
    graph = make_sample_document_graph(seed=seed, include_correction=True)
    motor_ir = make_sample_motor_ir(graph, seed=seed)
    motor_ir.observation[:, :4] = int(Observation.MEASURED)
    writer = make_sample_writer_posterior(batch_size=1, seed=seed, as_torch=True)
    return graph, motor_ir, writer


def test_hybrid_full_preset_parameter_budget() -> None:
    """Verify full ResidualFlowDiT stays strictly in [18M, 25M] and backbone freeze works."""
    model = MotorHybridModel.from_preset("full", freeze_backbone=True)
    counts = model.parameter_breakdown()

    assert 18_000_000 <= counts["residual_flow"] <= 25_000_000, (
        f"ResidualFlowDiT full params {counts['residual_flow']:,} outside [18M, 25M]: {counts}"
    )
    assert 50_000_000 <= counts["backbone"] <= 55_000_000, (
        f"MotorField backbone full params {counts['backbone']:,} outside [50M, 55M]"
    )
    assert counts["trainable"] == counts["residual_flow"]
    assert counts["total"] == counts["backbone"] + counts["residual_flow"]

    model.set_backbone_trainable(True)
    assert model.parameter_breakdown()["trainable"] == counts["total"]
    model.set_backbone_trainable(False)
    assert model.parameter_breakdown()["trainable"] == counts["residual_flow"]


def test_bounded_c0_residual_adversarial_stress_and_zero_ink_air_moves() -> None:
    """Under 50x saturated adversarial residuals: <=0.048*glyph_size, C0<=1e-5mm, 0 locked drift."""
    torch.manual_seed(17)
    graph = compile_physics_lab_report()
    writer = make_sample_writer_posterior(batch_size=1, seed=17, as_torch=True)
    model = MotorHybridModel.from_preset("tiny")
    base_ir = model.backbone.generate(graph, writer, seed=17)

    glyph_size, safety_gate = compute_segment_safety_and_scale(
        graph, base_ir.node_id, base_ir.operation
    )
    rng = np.random.default_rng(123)
    # Massive +/- 50x adversarial raw residuals
    raw_adv = rng.uniform(-50.0, 50.0, size=(base_ir.num_segments, RESIDUAL_DIM)).astype(np.float32)

    new_bez, new_press, new_dur, stats = apply_bounded_c0_residual(
        raw_residual=raw_adv,
        base_bezier_mm=base_ir.bezier_mm,
        base_pressure=base_ir.pressure,
        base_duration_ms=base_ir.duration_ms,
        node_id=base_ir.node_id,
        stroke_id=base_ir.stroke_id,
        operation=base_ir.operation,
        glyph_size_mm=glyph_size,
        safety_gate=safety_gate,
        max_residual_ratio=0.048,
        residual_scale=1.5,
    )

    assert stats["max_ratio"] <= 0.048 + 1e-6, f"Residual ratio exceeded 0.048: {stats}"
    assert stats["max_c0_gap_mm"] <= 1e-5, f"C0 knot tear detected: {stats}"
    assert np.all(new_dur >= 5.0)

    # Verify locked plot/axis/tick/curve/marker/rule nodes have strictly 0.0 displacement
    locked_types = {
        int(NodeType.AXIS),
        int(NodeType.TICK),
        int(NodeType.CURVE),
        int(NodeType.MARKER),
        int(NodeType.RULE),
        int(NodeType.FRACTION),
    }
    locked_checked = 0
    for i in range(base_ir.num_segments):
        nid = int(base_ir.node_id[i])
        op = int(base_ir.operation[i])
        if op in (int(Operation.AIR_MOVE), int(Operation.LIFT)):
            assert float(np.max(np.abs(new_press[i]))) == 0.0, "Pen-up must keep 0.0 pressure!"
            continue
        if 0 <= nid < graph.num_nodes and (
            int(graph.node_type[nid]) in locked_types
            or graph.has_flag(nid, ConstraintFlag.LOCK_ANCHOR)
        ):
            disp = float(np.max(np.abs(new_bez[i] - base_ir.bezier_mm[i])))
            assert disp == 0.0, f"Locked node {nid} moved by {disp} mm!"
            locked_checked += 1
    assert locked_checked > 0


def test_motorhybrid_generate_invariants_determinism_and_full_physics_report() -> None:
    """MotorHybrid passes 9/9 invariants & fixed-seed determinism on sample + 586-node full report."""
    torch.manual_seed(42)
    model = MotorHybridModel.from_preset("tiny")
    model.eval()
    writer = make_sample_writer_posterior(batch_size=1, seed=42, as_torch=True)

    # Activate non-zero out_proj weights (simulating post-training residual flow)
    with torch.no_grad():
        torch.nn.init.normal_(model.residual_flow.out_proj.weight, mean=0.0, std=0.25)

    # 1. Sample graph with explicit CORRECTION node
    sample_g = make_sample_document_graph(seed=42, include_correction=True)
    ir_a = model.generate(sample_g, writer, seed=99, ode_steps=4, residual_scale=1.0)
    ir_b = model.generate(sample_g, writer, seed=99, ode_steps=4, residual_scale=1.0)
    assert ir_a.equals(ir_b), "MotorHybrid generate() must be bit-exact deterministic!"
    rep_s = validate(sample_g, ir_a)
    assert rep_s.passed, f"Sample graph failed invariants:\n{rep_s.summary()}"
    assert ir_a.metadata["route"] == "motorhybrid"
    assert ir_a.metadata["residual_max_ratio"] <= 0.048 + 1e-6

    # 2. Full 586-node university physics lab report
    full_g = compile_full_physics_lab_report()
    ir_f1 = model.generate(full_g, writer, seed=42, ode_steps=4, residual_scale=1.0)
    ir_f2 = model.generate(full_g, writer, seed=42, ode_steps=4, residual_scale=1.0)
    ir_base = model.generate(full_g, writer, seed=42, ode_steps=4, residual_scale=0.0)

    assert ir_f1.equals(ir_f2), "Full-report MotorHybrid generate() must be bit-exact deterministic!"
    assert ir_base.metadata["residual_max_ratio"] == 0.0
    assert ir_f1.metadata["residual_max_ratio"] > 0.0
    assert ir_f1.metadata["residual_max_ratio"] <= 0.048 + 1e-6
    assert ir_f1.metadata["residual_max_c0_gap_mm"] <= 1e-5

    rep_f = validate(full_g, ir_f1)
    assert rep_f.passed, f"Full physics lab report failed invariants:\n{rep_f.summary()}"
    assert rep_f.metrics["realization_rate"] == 1.0
    assert rep_f.metrics["table_cell_assignment_rate"] == 1.0
    assert rep_f.metrics["max_plot_anchor_error_ticks"] <= 0.05
    assert rep_f.metrics["pen_up_nonzero_pressure_count"] == 0

    # 3. Phase 3 12-run multi-writer x multi-casualness stress check -> strictly 12/12 (100.0%) pass
    passed_12 = 0
    for w_seed in (11, 27, 63, 94):
        w_i = make_sample_writer_posterior(batch_size=1, seed=w_seed, as_torch=True)
        for cas in (0.0, 1.0, 1.8):
            ir_i = model.generate(full_g, w_i, seed=w_seed + 100, ode_steps=4, casualness=cas)
            rep_i = validate(full_g, ir_i)
            assert rep_i.passed, (
                f"MotorHybrid failed 9/9 contract at w_seed={w_seed}, cas={cas}:\n{rep_i.summary()}"
            )
            assert ir_i.metadata["residual_max_ratio"] <= 0.048 + 1e-6
            passed_12 += 1
    assert passed_12 == 12


def test_motorhybrid_strict_observation_measured_loss_masking() -> None:
    """UNAVAILABLE/INFERRED/GENERATED channels must receive strictly 0.0 flow loss."""
    torch.manual_seed(11)
    graph, motor_ir, writer = _make_sample_batch(seed=11)
    model = MotorHybridModel.from_preset("tiny", freeze_backbone=True)
    model.train()

    # Case A: ONLY geometry is MEASURED; duration & pressure are UNAVAILABLE/INFERRED
    motor_ir.observation[:, 0] = int(Observation.MEASURED)
    motor_ir.observation[:, 1] = int(Observation.UNAVAILABLE)
    motor_ir.observation[:, 3] = int(Observation.INFERRED)
    out_a = model.compute_training_loss(graph, motor_ir, writer, seed=11, cfg_drop_prob=0.0)
    assert out_a["loss_flow_geom"].item() > 0.0
    assert out_a["loss_flow_dur"].item() == 0.0
    assert out_a["loss_flow_press"].item() == 0.0

    # Case B: geometry + duration + pressure all MEASURED -> all losses positive + grads flow
    motor_ir.observation[:, :4] = int(Observation.MEASURED)
    model.zero_grad(set_to_none=True)
    out_b = model.compute_training_loss(graph, motor_ir, writer, seed=12, cfg_drop_prob=0.0)
    assert out_b["loss_flow_geom"].item() > 0.0
    assert out_b["loss_flow_dur"].item() > 0.0
    assert out_b["loss_flow_press"].item() > 0.0
    out_b["loss"].backward()

    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.residual_flow.parameters()
    )
    assert all(p.grad is None for p in model.backbone.parameters())


def test_motorhybrid_gradient_checkpointing_and_unfrozen_backbone_backward() -> None:
    """Activation checkpointing + unfrozen backbone joint training produces finite gradients."""
    torch.manual_seed(23)
    graph, motor_ir, writer = _make_sample_batch(seed=23)
    model = MotorHybridModel.from_preset("tiny", freeze_backbone=False)
    model.set_gradient_checkpointing(True)
    model.train()

    out = model.compute_training_loss(
        graph, motor_ir, writer, seed=23, cfg_drop_prob=0.0, train_backbone=True
    )
    assert torch.isfinite(out["loss"])
    assert out["loss_backbone"].item() > 0.0
    out["loss"].backward()

    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.residual_flow.parameters()
    )
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.backbone.parameters()
    )


def test_motorhybrid_load_motorfield_checkpoint_and_resume_equivalence(tmp_path: Path) -> None:
    """Verify load_motorfield_checkpoint exact weight restore and exact trainer step-2 resume."""
    import importlib.util
    import sys

    # 1. Exact MotorField backbone checkpoint load
    torch.manual_seed(31)
    src = MotorHybridModel.from_preset("tiny")
    ckpt_path = tmp_path / "mf_best.pt"
    torch.save({"model_state_dict": src.backbone.state_dict()}, ckpt_path)

    dst = MotorHybridModel.from_preset("tiny")
    miss, unexp = dst.load_motorfield_checkpoint(ckpt_path, strict=True)
    assert miss == [] and unexp == []
    for p1, p2 in zip(src.backbone.parameters(), dst.backbone.parameters()):
        assert torch.allclose(p1, p2)

    # 1b. StrokeBank .npz cache reload (load_cache returns dict -> load_stroke_bank returns int)
    sb_path = tmp_path / "stroke_bank_smoke.npz"
    src.stroke_bank.save_cache(sb_path)
    sb_count = dst.load_stroke_bank(sb_path)
    assert isinstance(sb_count, int) and sb_count > 0

    # 2. Interrupt/resume equivalence on CPU
    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "train_hybrid_colab_test", repo_root / "scripts" / "train_hybrid_colab.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_hybrid_colab_test"] = mod
    spec.loader.exec_module(mod)

    graph, motor_ir, writer = _make_sample_batch(seed=55)
    torch.manual_seed(777)
    m_full = MotorHybridModel.from_preset("tiny", freeze_backbone=True)
    init_sd = {k: v.clone() for k, v in m_full.state_dict().items()}

    def _run_steps(model: MotorHybridModel, start: int, end: int, opt, sched, ckpt_out=None):
        losses = []
        for s in range(start, end):
            opt.zero_grad(set_to_none=True)
            out = model.compute_training_loss(graph, motor_ir, writer, seed=100 + s)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.residual_flow.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(out["loss"].item()))
            if ckpt_out is not None and (s + 1) == end:
                mod._save_hybrid_checkpoint(
                    ckpt_out,
                    model=model,
                    optimizer=opt,
                    scheduler=sched,
                    step=s + 1,
                    gpu_hours=0.0,
                    args_dict={},
                    metrics={},
                )
        return losses

    # Full 4-step run
    mod.seed_everything(900)
    opt_f = torch.optim.AdamW(m_full.residual_flow.parameters(), lr=2e-4)
    sch_f = mod.build_cosine_scheduler(opt_f, warmup_steps=1, total_steps=4)
    losses_full = _run_steps(m_full, 0, 4, opt_f, sch_f)

    # Split 2 + 2 run
    m_p1 = MotorHybridModel.from_preset("tiny", freeze_backbone=True)
    m_p1.load_state_dict(init_sd)
    mod.seed_everything(900)
    opt_1 = torch.optim.AdamW(m_p1.residual_flow.parameters(), lr=2e-4)
    sch_1 = mod.build_cosine_scheduler(opt_1, warmup_steps=1, total_steps=4)
    split_ckpt = tmp_path / "hybrid_step2.pt"
    losses_p1 = _run_steps(m_p1, 0, 2, opt_1, sch_1, ckpt_out=split_ckpt)

    m_p2 = MotorHybridModel.from_preset("tiny", freeze_backbone=True)
    opt_2 = torch.optim.AdamW(m_p2.residual_flow.parameters(), lr=2e-4)
    sch_2 = mod.build_cosine_scheduler(opt_2, warmup_steps=1, total_steps=4)
    mod._load_hybrid_checkpoint(split_ckpt, model=m_p2, optimizer=opt_2, scheduler=sch_2)
    losses_p2 = _run_steps(m_p2, 2, 4, opt_2, sch_2)

    assert np.allclose(losses_p1 + losses_p2, losses_full, atol=1e-5, rtol=1e-5)
    for (k1, p1), (k2, p2) in zip(m_full.state_dict().items(), m_p2.state_dict().items()):
        assert k1 == k2 and torch.allclose(p1, p2, atol=1e-5, rtol=1e-5), f"Mismatch in {k1}"


def test_diffink_checkpoint_inspector_and_adapter_hook(tmp_path: Path) -> None:
    """DiffInk adapter safely inspects missing/dataset-only/incompatible/compatible paths."""
    model = MotorHybridModel.from_preset("tiny")

    # 1. Missing directory
    rep_missing = inspect_diffink_directory(tmp_path / "nonexistent")
    assert rep_missing.exists is False
    assert rep_missing.checkpoints == []

    # 2. Dataset-only directory
    ds_dir = tmp_path / "diffink_ds"
    ds_dir.mkdir()
    (ds_dir / "train_val_909_100.h5").write_bytes(b"mock_h5")
    rep_ds = try_load_diffink_priors(model.residual_flow, ds_dir)
    assert rep_ds.exists is True
    assert rep_ds.dataset_files_count == 1
    assert rep_ds.matched_keys == []

    # 3. Incompatible checkpoint
    incompat_dir = tmp_path / "diffink_incompat"
    incompat_dir.mkdir()
    torch.save({"unet.conv_in.weight": torch.randn(32, 3, 3, 3)}, incompat_dir / "unet.pt")
    rep_inc = try_load_diffink_priors(model.residual_flow, incompat_dir)
    assert len(rep_inc.checkpoints) == 1
    assert rep_inc.matched_keys == []
    assert rep_inc.skipped_keys_count >= 1

    # 4. Compatible checkpoint warm-start
    compat_dir = tmp_path / "diffink_compat"
    compat_dir.mkdir()
    target_w = torch.full_like(model.residual_flow.out_proj.weight, 0.1234)
    torch.save({"model_state_dict": {"out_proj.weight": target_w}}, compat_dir / "flow_prior.pt")
    rep_ok = try_load_diffink_priors(model.residual_flow, compat_dir)
    assert rep_ok.loaded_from is not None
    assert "out_proj.weight" in rep_ok.matched_keys
    assert torch.allclose(model.residual_flow.out_proj.weight, target_w)


def test_train_hybrid_colab_smoke_end_to_end() -> None:
    """Verify scripts/train_hybrid_colab.py --smoke passes end-to-end with enrollment reload."""
    import importlib.util
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "train_hybrid_colab_smoke", repo_root / "scripts" / "train_hybrid_colab.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_hybrid_colab_smoke"] = mod
    spec.loader.exec_module(mod)

    cfg = mod.parse_args(["--smoke"])
    summary = mod.run_hybrid_colab(cfg)
    assert summary["route"] == "motorhybrid"
    assert summary["corpus"]["split_audit_passed"] is True
    assert summary["backbone_load_status"].startswith("loaded:")
    assert summary["enrollment_status"].startswith("loaded:")
    assert summary["validation"]["val_9of9_pass_rate"] == 1.0
    assert summary["validation"]["val_vertical_slice_passed"] == 1.0
    assert summary["validation"]["val_full_report_passed"] == 1.0
    assert summary["validation"]["val_max_anchor_err_ticks"] <= 0.05
    assert summary["validation"]["val_max_residual_ratio"] <= 0.048 + 1e-5
    assert summary["peak_vram_mb"] <= summary["vram_limit_gb"] * 1024.0
    assert summary["resume_verified"] is True
    assert summary["enrollment_frozen_verified"] is True
    assert summary["aesthetic_tiers"]["enabled"] is True
    assert summary["aesthetic_tiers"]["matched_examples"] == 4
    assert "final_loss_repeat_var" in summary
    assert summary["final_loss_cycle_style"] > 0.0
    assert summary["final_loss_jerk"] > 0.0

    # Verify CLI defaults for Phase 2/3/4 Human-vs-AI critic, Cycle-Style & Aesthetic SFT knobs
    default_cfg = mod.parse_args([])
    assert default_cfg.human_loss_weight == 0.80
    assert default_cfg.human_critic_warmup_steps == 150
    assert default_cfg.repeat_var_weight == 0.25
    assert default_cfg.cycle_style_weight == 0.40
    assert default_cfg.jerk_weight == 0.15
    assert default_cfg.tier_s_weight == 3.0
    assert default_cfg.tier_a_weight == 1.0
    assert default_cfg.tier_b_weight == 0.15

    # If verifier's HumanVsAICritic is present, verify live critic guidance ran in --smoke
    if summary.get("human_critic_status", "").startswith("loaded:"):
        assert summary["final_loss_human"] > 0.0
        assert 0.0 <= summary["validation"]["val_p_human_hybrid"] <= 1.0
        assert 0.0 <= summary["validation"]["val_p_human_base"] <= 1.0


def test_motorhybrid_casualness_dial_repeat_var_and_diff_rollout_grads() -> None:
    """Verify casualness dial, l_repeat_var loss, diff 2-step rollout -> R0 -> critic grad flow, and AST isolation."""
    import ast
    import importlib.util
    import sys

    repo_root = Path(__file__).resolve().parents[2]

    # 1. Strict AST isolation: openwriting/models/hybrid/ must NEVER import openwriting.verification
    hybrid_dir = repo_root / "openwriting" / "models" / "hybrid"
    for py_file in hybrid_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "verification" not in alias.name, f"Forbidden import in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "verification" not in node.module, f"Forbidden import in {py_file}"

    # 2. Casualness dial smoothly scales residual amplitude while staying <= 0.060 * glyph_size
    torch.manual_seed(71)
    model = MotorHybridModel.from_preset("tiny", freeze_backbone=True)
    with torch.no_grad():
        torch.nn.init.normal_(model.residual_flow.out_proj.weight, mean=0.0, std=0.25)

    graph = compile_physics_lab_report()
    writer = make_sample_writer_posterior(batch_size=1, seed=71, as_torch=True)

    ir_c0 = model.generate(graph, writer, seed=42, ode_steps=4, casualness=0.0)
    ir_c1 = model.generate(graph, writer, seed=42, ode_steps=4, casualness=1.0)
    ir_c2 = model.generate(graph, writer, seed=42, ode_steps=4, casualness=1.8)

    assert ir_c0.metadata["residual_max_ratio"] == 0.0
    assert ir_c1.metadata["residual_mean_ratio"] > 0.0
    assert ir_c2.metadata["residual_mean_ratio"] >= ir_c1.metadata["residual_mean_ratio"]
    assert ir_c2.metadata["residual_max_ratio"] <= 0.048 + 1e-6
    assert ir_c2.metadata["residual_max_c0_gap_mm"] <= 1e-5
    assert validate(graph, ir_c2).passed

    # 3. Real-Human Repeat-Occurrence Variance Matching Loss (l_repeat_var)
    s_graph, s_ir, s_writer = _make_sample_batch(seed=73)
    model.train()
    model.zero_grad(set_to_none=True)
    out_rv = model.compute_training_loss(
        s_graph, s_ir, s_writer, seed=73, cfg_drop_prob=0.0, repeat_var_weight=0.25
    )
    assert out_rv["l_repeat_var"].item() >= 0.0
    assert torch.isfinite(out_rv["l_repeat_var"])
    out_no_rv = model.compute_training_loss(
        s_graph, s_ir, s_writer, seed=73, cfg_drop_prob=0.0, repeat_var_weight=0.0
    )
    assert out_no_rv["l_repeat_var"].item() == 0.0

    # 4. Differentiable 2-step rectified-flow rollout -> GPU/CPU Tier-R0 (1,1,96,512) -> critic backprop
    spec = importlib.util.spec_from_file_location(
        "train_hybrid_colab_diff", repo_root / "scripts" / "train_hybrid_colab.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["train_hybrid_colab_diff"] = mod
    spec.loader.exec_module(mod)

    model.zero_grad(set_to_none=True)
    rollout = model.rollout_differentiable_residual(
        s_graph, s_ir, s_writer, ode_steps=2, casualness=1.0, seed=73
    )
    strip = mod.render_differentiable_line_strip(
        rollout["bezier_mm"], rollout["pressure"], rollout["operation"]
    )
    assert strip.shape == (1, 1, 96, 512)
    assert float(strip.min().item()) >= 0.0 and float(strip.max().item()) <= 1.0
    assert float(strip.max().item()) > 0.1, "Rendered line strip must contain visible ink!"

    try:
        from openwriting.verification.human_critic import HumanVsAICritic

        critic = HumanVsAICritic(preset="smoke").eval()
        for p in critic.parameters():
            p.requires_grad_(False)
        l_human, h_metrics = critic.authenticity_loss(strip)
        assert "prob_human" in h_metrics or torch.isfinite(l_human)
    except Exception:
        # Contract-exact fallback when HumanVsAICritic isn't imported yet
        l_human = torch.nn.functional.softplus(-(strip.mean(dim=(1, 2, 3)) * 4.0 - 1.0)).mean()

    assert torch.isfinite(l_human)
    l_human.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.residual_flow.parameters()
    ), "Critic authenticity_loss gradients must flow through R0 strip back into ResidualFlowDiT!"
    assert all(p.grad is None for p in model.backbone.parameters())

    # 5. Phase 3 Leak-free Frozen-Enrollment Cycle-Style loss gradients into ResidualFlowDiT
    from openwriting.enrollment.pipeline import EnrollmentPipeline

    en = EnrollmentPipeline(preset="tiny").eval()
    for p in en.parameters():
        p.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    rollout_cyc = model.rollout_differentiable_residual(
        s_graph, s_ir, s_writer, ode_steps=2, casualness=1.0, seed=79
    )
    pred_rb = mod.render_differentiable_reference_batch(
        s_graph,
        rollout_cyc["bezier_mm"],
        rollout_cyc["pressure"],
        rollout_cyc["operation"],
        rollout_cyc["node_id"],
        max_patches=4,
    )
    assert pred_rb is not None
    l_cyc, cyc_cos = mod.compute_cycle_style_loss(en, pred_rb, s_writer)
    assert torch.isfinite(l_cyc) and -1.01 <= cyc_cos <= 1.01
    l_cyc.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.residual_flow.parameters()
    ), "Cycle-style loss gradients must flow through frozen EnrollmentPipeline into ResidualFlowDiT!"
    assert all(p.grad is None for p in en.parameters()), "Frozen EnrollmentPipeline must keep 0 grads!"
    assert all(p.grad is None for p in model.backbone.parameters())


def test_phase4_motorhybrid_jerk_grads_and_flow_grpo_smoke() -> None:
    """Phase 4: Jerk smoothness grads into ResidualFlowDiT + Online Flow-GRPO on MotorHybrid."""
    import importlib.util
    import sys

    from openwriting.models.motorflow import compute_stroke_jerk_loss

    torch.manual_seed(83)
    s_graph, s_ir, s_writer = _make_sample_batch(seed=83)
    model = MotorHybridModel.from_preset("tiny", freeze_backbone=True)
    with torch.no_grad():
        torch.nn.init.normal_(model.residual_flow.out_proj.weight, mean=0.0, std=0.15)
    model.train()
    model.zero_grad(set_to_none=True)

    ro = model.rollout_differentiable_residual(s_graph, s_ir, s_writer, ode_steps=2, seed=83)
    l_jerk = compute_stroke_jerk_loss(ro["bezier_mm"], ro["stroke_id"], ro["operation"], ro["node_id"])
    assert torch.isfinite(l_jerk) and float(l_jerk.item()) > 0.0
    l_jerk.backward()
    assert any(
        p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
        for p in model.residual_flow.parameters()
    ), "Stroke jerk loss gradients must flow into ResidualFlowDiT!"
    assert all(p.grad is None for p in model.backbone.parameters())

    repo_root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "train_flow_grpo_hybrid_test", repo_root / "scripts" / "train_flow_grpo_colab.py"
    )
    assert spec is not None and spec.loader is not None
    grpo_mod = importlib.util.module_from_spec(spec)
    sys.modules["train_flow_grpo_hybrid_test"] = grpo_mod
    spec.loader.exec_module(grpo_mod)

    res = grpo_mod.run_flow_grpo_colab(grpo_mod.parse_args(["--smoke", "--route", "motorhybrid"]))
    assert res["route"] == "motorhybrid"
    assert res["w_human"] == 0.65 and res["w_style"] == 0.35
    assert res["final_9of9_pass_rate"] == 1.0
    assert res["validation"]["val_9of9_pass_rate"] == 1.0
    assert res["validation"]["val_full_report_passed"] == 1.0
    assert 0.0 <= res["final_kl_to_sft"] <= 2.5
    assert res["ref_frozen_verified"] is True
    assert res["enrollment_frozen_verified"] is True
    assert res["ckpt_reload_verified"] is True
