"""Unit tests for Stage 3 Elastic Dual-Axis Cross-Attention + 1D RoPE Continuous Text-Line Model."""

from __future__ import annotations

import numpy as np
import torch

from openwriting.models.inkflow.flow_matching import RDFMConfig
from openwriting.models.inkflow.line_generator import (
    CanonicalSequenceCollator,
    ElasticInkFlowLineModel,
    ElasticLineConfig,
    compute_line_pairwise_flow_loss,
    compute_line_single_flow_loss,
    sample_elastic_line_ode,
)


def test_elastic_line_model_forward_losses_and_dual_cfg_sampling() -> None:
    torch.manual_seed(0)
    model = ElasticInkFlowLineModel(ElasticLineConfig.tiny())
    counts = model.count_parameters()
    assert counts["total"] > 100_000

    collator = CanonicalSequenceCollator()
    texts = ["实体经济是一国经济的立身之本。", "飞流直下三千尺，疑是银河落九天。"]
    pack_a = collator.build_pack(texts, [320.0, 340.0])
    pack_b = collator.build_pack(texts, [300.0, 350.0])

    bsz, w_canvas = 2, 384
    target_a = torch.rand(bsz, 1, 64, w_canvas) * 0.5
    target_b = torch.rand(bsz, 1, 64, w_canvas) * 0.5
    ref_a = torch.rand(bsz, 4, 1, 64, 64)
    ref_ac = torch.rand(bsz, 4, 1, 64, 64)
    ref_b = torch.rand(bsz, 4, 1, 64, 64)
    ref_bc = torch.rand(bsz, 4, 1, 64, 64)
    ink_wa = torch.tensor([320.0, 340.0])
    ink_wb = torch.tensor([300.0, 350.0])

    # 1. Single-writer Flow Matching + Pacing loss
    cfg = RDFMConfig(mode="ms_rdfm", origin_prob=0.5, lambda_origin=1.5)
    out_s = compute_line_single_flow_loss(
        model, target_a, pack_a, ref_a, ref_ac, cfg, true_ink_widths=ink_wa
    )
    assert torch.isfinite(out_s.total)
    out_s.total.backward()
    grad_ok = sum(1 for p in model.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
    assert grad_ok > 20
    model.zero_grad(set_to_none=True)

    # 2. Pairwise Light-Origin MS-RDFM loss (zero Bayes bias!)
    out_p = compute_line_pairwise_flow_loss(
        model,
        target_a,
        target_b,
        pack_a,
        pack_b,
        ref_a,
        ref_ac,
        ref_b,
        ref_bc,
        cfg,
        true_ink_widths_a=ink_wa,
        true_ink_widths_b=ink_wb,
    )
    assert torch.isfinite(out_p.total) and out_p.metrics["loss_diff"] > 0.0
    out_p.total.backward()
    model.zero_grad(set_to_none=True)

    # 3. Zero-GT-leakage pacing prediction + Dual-CFG ODE sampling
    model.eval()
    st, sg = model.encode_style(ref_a, ref_ac)
    beta = model.predict_pacing(sg)
    assert beta.shape == (bsz,) and bool(((beta >= 0.55) & (beta <= 1.55)).all())

    pred_widths = [float(collator.measure_natural_width(t) * float(beta[i].item())) for i, t in enumerate(texts)]
    pack_inf = collator.build_pack(texts, pred_widths)
    sampled = sample_elastic_line_ode(
        model,
        pack_inf,
        st,
        sg,
        steps=3,
        cfg_scale=2.2,
        content_cfg_scale=1.8,
        seed=42,
    )
    assert sampled.shape[0] == bsz and sampled.shape[1] == 1 and sampled.shape[2] == 64
    assert sampled.shape[3] % 16 == 0
    assert torch.isfinite(sampled).all()
    assert float(sampled.min()) >= 0.0 and float(sampled.max()) <= 1.0


def test_elastic_length_invariance_short_and_long_lines() -> None:
    """Ensure identical code runs cleanly from 2-char short lines up to 35-char full HWDB 2.x lines."""
    model = ElasticInkFlowLineModel(ElasticLineConfig.tiny()).eval()
    collator = CanonicalSequenceCollator()
    st, sg = model.encode_style(torch.rand(1, 3, 1, 64, 64), None)

    for txt, w in [("新闻。", 192), ("实体经济是一国经济的立身之本，制造业是实体经济的基础，加快建设现代化。", 1024)]:
        pack = collator.build_pack([txt], [float(w - 32)])
        out = sample_elastic_line_ode(model, pack, st, sg, canvas_width=w, steps=2, cfg_scale=1.0, content_cfg_scale=1.0, seed=7)
        assert out.shape == (1, 1, 64, w)
        assert torch.isfinite(out).all()


def test_stage3_elastic_studio_registry_and_end_to_end_pipeline(tmp_path) -> None:
    """Verify CheckpointRegistry prefers Stage 3b over Stage 2, and OpenWritingService renders full docs."""
    from openwriting.app import CheckpointRegistry, GenerationRequest, OpenWritingService

    s2_dir = tmp_path / "inkflow_v2_stage2"
    s3_dir = tmp_path / "inkflow_v2_stage3"
    s2_dir.mkdir(parents=True)
    s3_dir.mkdir(parents=True)

    # Dummy Stage 2 file + real tiny Stage 3b Elastic checkpoint
    (s2_dir / "stage2a_ms_rdfm_ema.pt").write_bytes(b"placeholder")
    m = ElasticInkFlowLineModel(ElasticLineConfig.tiny()).eval()
    ckpt_3b = s3_dir / "stage3b_elastic_ms_rdfm_ema.pt"
    torch.save(
        {
            "arch": "elastic_line_4x4",
            "mode": "ms_rdfm",
            "stage": "stage3_elastic_lines",
            "preset": "tiny",
            "resolution": 64,
            "state_dict": m.state_dict(),
        },
        ckpt_3b,
    )

    reg = CheckpointRegistry(tmp_path)
    assert reg.find_checkpoint("inkflow_v2") == ckpt_3b

    svc = OpenWritingService(checkpoint_dir=tmp_path, preset="tiny", device="cpu")
    res = svc.generate(
        GenerationRequest(
            template_kind="lined_essay",
            prose_text="本次物理实验测定当地重力加速度。\n实验数据与理论值基本吻合。",
            route="inkflow_v2",
            pen_type="gel",
            ink_color="#141928",
            ode_steps=4,
            output_mode="print",
            dpi=72,
            seed=42,
        )
    )
    assert res.validation["passed"] is True, res.validation
    assert res.png_bytes.startswith(b"\x89PNG")
    assert res.pdf_bytes is not None and res.pdf_bytes.startswith(b"%PDF-")
    assert res.metadata["inkflow_v2"]["inkflow_is_elastic_line"] is True
    assert res.metadata["inkflow_v2"]["inkflow_cfg_used"] == [1.8, 3.8]
    assert res.metadata["inkflow_v2"]["continuous_lines_rendered"] >= 2
    assert res.metadata["checkpoint_status"]["inkflow_v2"]["is_elastic_line"] is True
