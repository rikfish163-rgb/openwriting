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
    assert res.metadata["inkflow_v2"]["inkflow_cfg_used"] == [2.4, 3.2]
    assert res.metadata["inkflow_v2"]["continuous_lines_rendered"] >= 2
    assert res.metadata["checkpoint_status"]["inkflow_v2"]["is_elastic_line"] is True


def test_stage3c_monotonic_boundary_head_identity_and_supcon(tmp_path) -> None:
    """Verify Stage 3c MonotonicElasticBoundaryHead is exact identity at init, strictly monotonic,
    loads cleanly from Stage 3b weights, and trains with active-span MS-RDFM + Style SupCon."""
    torch.manual_seed(11)
    m3b = ElasticInkFlowLineModel(ElasticLineConfig.tiny(use_monotonic_boundary=False))
    m3c = ElasticInkFlowLineModel(ElasticLineConfig.tiny(use_monotonic_boundary=True))
    incomp = m3c.load_state_dict(m3b.state_dict(), strict=False)
    assert incomp.unexpected_keys == []
    assert all(k.startswith("boundary_head.") for k in incomp.missing_keys)

    coll = CanonicalSequenceCollator()
    texts = ["一二三四五六七八九十。", "本次物理实验通过单摆测定重力加速度。"]
    pack_a = coll.build_pack(texts, [300.0, 360.0])
    pack_b = coll.build_pack(texts, [280.0, 340.0])

    ref_a = torch.rand(2, 6, 1, 64, 64)
    ref_b = torch.rand(2, 6, 1, 64, 64)
    st_a, sg_a = m3c.encode_style(ref_a, None)
    _, csum = m3c.encode_content_with_summary(pack_a)
    pred_c, pred_w = m3c.predict_boundaries(csum, sg_a, pack_a)
    # Exact identity at Step 0 (zero-init output layer)
    assert torch.allclose(pred_c, pack_a.char_centers_u, atol=1e-5)
    assert torch.allclose(pred_w, pack_a.char_widths_u, atol=1e-5)
    # Strictly monotonic valid centers and unit width sum
    for bi in range(2):
        nv = int(pack_a.char_valid[bi].sum().item())
        cs = pred_c[bi, :nv]
        ws = pred_w[bi, :nv]
        assert bool((cs[1:] > cs[:-1]).all())
        assert abs(float(ws.sum().item()) - 1.0) < 1e-5

    cfg = RDFMConfig(mode="ms_rdfm", origin_prob=0.5, lambda_origin=2.8)
    out = compute_line_pairwise_flow_loss(
        m3c,
        torch.rand(2, 1, 64, 384) * 0.5,
        torch.rand(2, 1, 64, 384) * 0.5,
        pack_a,
        pack_b,
        ref_a,
        None,
        ref_b,
        None,
        cfg,
        gt_char_widths_a=pack_a.char_widths_u,
        gt_char_widths_b=pack_b.char_widths_u,
        boundary_loss_weight=0.1,
        style_supcon_weight=0.03,
    )
    assert torch.isfinite(out.total)
    assert out.metrics["loss_supcon"] > 0.0
    out.total.backward()
    assert m3c.boundary_head is not None
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m3c.boundary_head.parameters())

    # Verify InkFlowSynthesizer auto-detects and strictly loads Stage 3c checkpoint
    from openwriting.models.inkflow import InkFlowSynthesizer

    ckpt_3c = tmp_path / "stage3c_elastic_ms_rdfm_ema.pt"
    torch.save(
        {"arch": "elastic_line_4x4_mono", "mode": "ms_rdfm", "preset": "tiny", "state_dict": m3c.state_dict()},
        ckpt_3c,
    )
    synth = InkFlowSynthesizer.from_checkpoint(ckpt_3c, device="cpu")
    assert synth.is_elastic_line is True
    assert isinstance(synth.model, ElasticInkFlowLineModel) and synth.model.boundary_head is not None


def test_clean_photo_ruled_erasure_and_lora_tta_profile_roundtrip(tmp_path) -> None:
    """Verify ruled-line erasure leaves pure 0.0 background, LoRA-TTA adapts without mutating
    frozen base weights, and `.owprofile` v2 cleanly round-trips pure-data fp16 LoRA tensors."""
    import numpy as np
    from openwriting.enrollment.clean_photo import CleanExtractedLine, clean_ruled_paper_to_ink
    from openwriting.enrollment.profile_v2 import load_profile_v2, save_profile_v2
    from openwriting.models.inkflow import (
        EnrolledInkFlowStyle,
        InkFlowConfig,
        InkFlowModel,
        InkFlowSynthesizer,
        LoRATTAConfig,
        run_inkflow_lora_tta,
        temporary_lora_adapter,
    )

    # 1. Ruled-paper cleaner must completely erase horizontal ruled lines while keeping dark strokes
    h, w = 220, 640
    img = np.full((h, w, 3), 240, dtype=np.uint8)
    for ry in (60, 130, 195):
        img[ry : ry + 2, 10 : w - 10] = 155  # horizontal ruled lines
    # Draw bold vertical stroke crossing the middle ruled line
    img[40:160, 200:206] = 28
    ink, _ = clean_ruled_paper_to_ink(img, target_min_height=220)
    assert float((ink == 0.0).mean()) > 0.85
    # Ruled line region far from the vertical stroke must be 0.0
    assert float(ink[128:133, 360:460].max()) == 0.0
    # Vertical stroke crossing must stay intact
    assert float(ink[50:150, 198:208].max()) > 0.65

    # 2. Style-Pathway + AdaGN LoRA-TTA on ElasticInkFlowLineModel + exact base weight invariance
    m3 = ElasticInkFlowLineModel(ElasticLineConfig.tiny(use_monotonic_boundary=True)).eval()
    snap3 = {k: v.detach().clone() for k, v in m3.unet.state_dict().items()}
    synth3 = InkFlowSynthesizer(m3, device="cpu", is_elastic_line=True, supports_lines=True)
    st, sg = m3.encode_style(torch.rand(1, 4, 1, 64, 64) * 0.4, None)
    fake_strip = np.zeros((64, 180), dtype=np.float32)
    fake_strip[14:50, 16:164] = 0.6
    fake_line = CleanExtractedLine(
        strip_64=fake_strip, text="物理实验", active_width_px=148.0, natural_width_px=176.0, pacing=0.84, ocr_score=0.95
    )
    fake_chars = [(np.ones((64, 64), dtype=np.float32) * 0.25, ch) for ch in ("物", "理", "实", "验")]
    res3 = run_inkflow_lora_tta(
        m3,
        st,
        sg,
        clean_lines=[fake_line],
        tta_chars=fake_chars,
        config=LoRATTAConfig(rank=4, alpha=8.0, max_steps=3, batch_size=2, budget_seconds=10.0),
    )
    assert res3.steps_run == 3
    assert len(res3.lora_state) >= 10
    # Zero base weight mutation after training!
    for k, v in m3.unet.state_dict().items():
        assert torch.allclose(v, snap3[k], atol=1e-6), f"Base weight mutated: {k}"

    # Verify temporary_lora_adapter modifies output inside context and restores exact weights on exit
    style_obj = EnrolledInkFlowStyle(
        style_tokens=res3.adapted_style_tokens,
        style_global=res3.adapted_style_global,
        num_patches=4,
        num_ocr_matched=4,
        ocr_chars="物理实验",
        quality_score=0.9,
        profile_id="test_lora",
        lora_state=res3.lora_state,
        lora_rank=4,
        lora_alpha=8.0,
        adapted=True,
    )
    out_strip = synth3.synthesize_lines_batch(["物理实验"], style_obj, ode_steps=2, seed=7)
    assert len(out_strip) == 1 and out_strip[0].shape[0] == 64
    for k, v in m3.unet.state_dict().items():
        assert torch.allclose(v, snap3[k], atol=1e-6), f"Base weight drifted after inference: {k}"

    # 3. Verify Stage 2A InkFlowModel also matches StyleCrossAttention + AdaGN LoRA targets & `.owprofile` v2 persistence
    m2 = InkFlowModel(InkFlowConfig.tiny()).eval()
    st2, sg2 = m2.encode_style(torch.rand(1, 4, 1, 64, 64) * 0.4, None)
    res2 = run_inkflow_lora_tta(
        m2,
        st2,
        sg2,
        tta_chars=fake_chars,
        config=LoRATTAConfig(rank=4, alpha=8.0, max_steps=2, batch_size=2, budget_seconds=10.0),
    )
    assert len(res2.lora_state) >= 10  # matches cross_q/kv_proj/cross_out + style_global_proj + cond_proj.1!

    from openwriting.enrollment.profile_v2 import WriterProfileV2

    prof = WriterProfileV2(profile_id="lora_rt", display_name="LoRA Roundtrip", encoder_version=synth3.encoder_version)
    prof.merge_script_observation("chinese", st[0], sg[0], num_samples=4, num_unique_chars=4, quality_score=0.9)
    prof.lora_adapter = dict(res3.lora_state)
    prof.extra_metadata["lora_tta"] = {"rank": 4, "alpha": 8.0, "steps_run": 3}
    saved = save_profile_v2(tmp_path / "lora_rt.owprofile", prof)
    reloaded = load_profile_v2(saved, device="cpu")
    assert set(reloaded.lora_adapter.keys()) == set(res3.lora_state.keys())
    loaded_style = synth3.style_from_profile(reloaded)
    assert loaded_style.adapted is True and loaded_style.lora_rank == 4


def test_stage3d_neatness_conditioning_identity_warmstart_and_grad(tmp_path) -> None:
    """Verify Stage 3d neatness_mlp is exact mathematical identity at Stage 3c warm-start,
    receives clean gradients, and auto-detects cleanly in InkFlowSynthesizer.from_checkpoint."""
    torch.manual_seed(23)
    m3c = ElasticInkFlowLineModel(ElasticLineConfig.tiny(use_monotonic_boundary=True, use_neatness_cond=False)).eval()
    m3d = ElasticInkFlowLineModel(ElasticLineConfig.tiny(use_monotonic_boundary=True, use_neatness_cond=True)).eval()
    incomp = m3d.load_state_dict(m3c.state_dict(), strict=False)
    assert all(k.startswith("unet.neatness_mlp.") for k in incomp.missing_keys)
    assert incomp.unexpected_keys == []

    col = CanonicalSequenceCollator(canvas_height=64, font_size=44)
    pack = col.build_pack(["物理实验报告", "匀加速运动"], [220.0, 200.0])
    ref = torch.rand(2, 4, 1, 64, 64) * 0.4
    st, sg = m3d.encode_style(ref, None)
    x_t = torch.randn(2, 1, 64, 256)
    t = torch.tensor([0.3, 0.7])
    with torch.no_grad():
        v_3c = m3c.predict_velocity(x_t, t, pack, st, sg)
        v_3d_low = m3d.predict_velocity(x_t, t, pack, st, sg, neatness=torch.tensor([0.2, 0.2]))
        v_3d_hi = m3d.predict_velocity(x_t, t, pack, st, sg, neatness=torch.tensor([0.95, 0.95]))
    # Exact zero-init mathematical identity at Step 0!
    assert torch.allclose(v_3c, v_3d_low, atol=1e-5)
    assert torch.allclose(v_3c, v_3d_hi, atol=1e-5)

    # Gradients flow cleanly into neatness_mlp during training
    m3d.train()
    cfg = RDFMConfig(mode="ms_rdfm", origin_prob=0.5, lambda_origin=2.0)
    out = compute_line_pairwise_flow_loss(
        m3d,
        torch.rand(2, 1, 64, 256) * 0.4,
        torch.rand(2, 1, 64, 256) * 0.4,
        pack,
        pack,
        ref,
        None,
        ref,
        None,
        cfg,
        neatness_a=torch.tensor([0.3, 0.9]),
        neatness_b=torch.tensor([0.9, 0.3]),
    )
    out.total.backward()
    assert m3d.unet.neatness_mlp is not None
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in m3d.unet.neatness_mlp.parameters())

    # Auto-detection from checkpoint
    from openwriting.models.inkflow import InkFlowSynthesizer

    ckpt_3d = tmp_path / "stage3d_elastic_ms_rdfm_ema.pt"
    torch.save(
        {"arch": "elastic_line_4x4_mono_neat", "mode": "ms_rdfm", "preset": "tiny", "state_dict": m3d.state_dict()},
        ckpt_3d,
    )
    synth = InkFlowSynthesizer.from_checkpoint(ckpt_3d, device="cpu")
    assert isinstance(synth.model, ElasticInkFlowLineModel) and synth.model.unet.neatness_mlp is not None


