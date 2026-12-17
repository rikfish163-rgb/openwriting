#!/usr/bin/env python3
"""Same-machine benchmark & real-photo visual showdown for Stage 3c vs Stage 3d (Scheme B) + LoRA-TTA (Scheme A).

Evaluates strictly on `gen_dev_lines_1280` (58 unseen writers, `final_test` NEVER touched!) and
the user's real handwriting photos, verifying:
1. Continuous neatness knob controllability (`neatness = 0.55 / 0.78 / 0.94`) on `gen_dev` AR/CR/Gate2/Gate3/FID.
2. Visual comparison of User Real vs Stage 3c vs Stage 3d (neatness sweep) vs Stage 3d + Scheme A LoRA-TTA
   on brand-new unseen university physics lab report sentences and a complete A4 Physics Lab Report.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

from openwriting.app import GenerationRequest, OpenWritingService
from openwriting.benchmark import IndependentStyleJudge, JudgeConfig
from openwriting.data.hwdb_lines import HWDBLineStore
from openwriting.enrollment.profile_v2 import load_profile_v2, save_profile_v2
from openwriting.models.inkflow import (
    CanonicalSequenceCollator,
    ElasticInkFlowLineModel,
    InkFlowSynthesizer,
    sample_elastic_line_ode,
)
from scripts.run_inkflow_stage2 import _build_line_ocr_fn, _embed_line_with_judge, _frechet_distance, _levenshtein
from scripts.run_stage3_elastic_lines import _pad_strip, compute_olhctr_ar_cr


@torch.no_grad()
def eval_model_on_dev(
    synth: InkFlowSynthesizer,
    line_dev: HWDBLineStore,
    judge: IndependentStyleJudge,
    judge_aff: IndependentStyleJudge,
    device: torch.device,
    *,
    cfg_scale: float = 2.4,
    content_cfg_scale: float = 3.2,
    neatness: float | None = None,
    num_short: int = 32,
    num_long: int = 32,
) -> Dict[str, Any]:
    model = synth.model
    assert isinstance(model, ElasticInkFlowLineModel)
    collator = synth.seq_collator or CanonicalSequenceCollator(canvas_height=64, font_size=44, x_margin_px=12.0)
    ocr_fn = _build_line_ocr_fn()
    rng = np.random.default_rng(777)

    short_ids = [i for i in range(line_dev.num_lines) if 3 <= len(line_dev.texts[i].strip()) <= 12]
    long_ids = [i for i in range(line_dev.num_lines) if 13 <= len(line_dev.texts[i].strip()) <= 28]
    picked_short = rng.choice(short_ids, size=min(num_short, len(short_ids)), replace=False).tolist()
    picked_long = rng.choice(long_ids, size=min(num_long, len(long_ids)), replace=False).tolist()

    def _run(indices: List[int]) -> Dict[str, Any]:
        gt_txts, real_hyps, gen_hyps = [], [], []
        g2_wins, g3_wins = [], []
        real_embs, gen_embs = [], []
        gn = torch.Generator(device=device)
        gn.manual_seed(999)

        for la in indices:
            wa = int(line_dev.writer_idx[la])
            other_ws = [w for w in range(line_dev.num_writers) if w != wa and line_dev.by_writer.get(w)]
            wb = int(rng.choice(other_ws))
            lb = int(rng.choice(line_dev.by_writer[wb]))
            txt = line_dev.texts[la].strip()

            real_a = line_dev.get_line_float(la)
            real_b = line_dev.get_line_float(lb)
            ra_i, ra_c, ra_hc = line_dev.sample_cross_page_refs(wa, int(line_dev.page_idx[la]), 20, rng, exclude_text=txt)
            rb_i, rb_c, rb_hc = line_dev.sample_cross_page_refs(wb, int(line_dev.page_idx[lb]), 20, rng, exclude_text=txt)

            sta, sga = model.encode_style(
                torch.from_numpy(ra_i[None]).to(device),
                torch.from_numpy(ra_c[None]).to(device),
                has_canon=torch.from_numpy(ra_hc[None]).to(device),
            )
            stb, sgb = model.encode_style(
                torch.from_numpy(rb_i[None]).to(device),
                torch.from_numpy(rb_c[None]).to(device),
                has_canon=torch.from_numpy(rb_hc[None]).to(device),
            )

            nat_w = collator.measure_natural_width(txt)
            wa_pred = float(np.clip(nat_w * float(model.predict_pacing(sga).item()), 48.0, 1248.0))
            wb_pred = float(np.clip(nat_w * float(model.predict_pacing(sgb).item()), 48.0, 1248.0))
            cw = max(128, min(1280, ((int(max(wa_pred, wb_pred)) + 40 + 15) // 16) * 16))
            pack_a = collator.build_pack([txt], [wa_pred])
            pack_b = collator.build_pack([txt], [wb_pred])
            noise = torch.randn((1, 1, 64, cw), device=device, generator=gn)

            ya = sample_elastic_line_ode(
                model, pack_a, sta, sga, canvas_width=cw, steps=16,
                cfg_scale=cfg_scale, content_cfg_scale=content_cfg_scale, noise=noise, neatness=neatness,
            )[0, 0].cpu().numpy()
            yb = sample_elastic_line_ode(
                model, pack_b, stb, sgb, canvas_width=cw, steps=16,
                cfg_scale=cfg_scale, content_cfg_scale=content_cfg_scale, noise=noise, neatness=neatness,
            )[0, 0].cpu().numpy()

            if ocr_fn is not None:
                gt_txts.append(txt)
                real_hyps.append(ocr_fn(real_a))
                gen_hyps.append(ocr_fn(ya))

            era = _embed_line_with_judge(judge, real_a, device, post_affine=False)
            erb = _embed_line_with_judge(judge, real_b, device, post_affine=False)
            ega = _embed_line_with_judge(judge, ya, device, post_affine=False)
            egb = _embed_line_with_judge(judge, yb, device, post_affine=False)
            if era is not None:
                real_embs.append(era)
            if ega is not None:
                gen_embs.append(ega)
            if ega is not None and egb is not None:
                if era is not None:
                    g2_wins.append(1.0 if float(np.dot(era, ega)) > float(np.dot(era, egb)) else 0.0)
                if erb is not None:
                    g2_wins.append(1.0 if float(np.dot(erb, egb)) > float(np.dot(erb, ega)) else 0.0)

            era_f = _embed_line_with_judge(judge_aff, real_a, device, post_affine=True)
            erb_f = _embed_line_with_judge(judge_aff, real_b, device, post_affine=True)
            ega_f = _embed_line_with_judge(judge_aff, ya, device, post_affine=True)
            egb_f = _embed_line_with_judge(judge_aff, yb, device, post_affine=True)
            if ega_f is not None and egb_f is not None:
                if era_f is not None:
                    g3_wins.append(1.0 if float(np.dot(era_f, ega_f)) > float(np.dot(era_f, egb_f)) else 0.0)
                if erb_f is not None:
                    g3_wins.append(1.0 if float(np.dot(erb_f, egb_f)) > float(np.dot(erb_f, ega_f)) else 0.0)

        gen_ol = compute_olhctr_ar_cr(gt_txts, gen_hyps) if gt_txts else {}
        real_ol = compute_olhctr_ar_cr(gt_txts, real_hyps) if gt_txts else {}
        gen_cer = sum(_levenshtein(h, r) for h, r in zip(gen_hyps, gt_txts)) / max(sum(len(r) for r in gt_txts), 1) if gt_txts else 1.0
        return {
            "real_ar": round(float(real_ol.get("AR", 0.0)), 4),
            "gen_ar": round(float(gen_ol.get("AR", 0.0)), 4),
            "gen_cr": round(float(gen_ol.get("CR", 0.0)), 4),
            "gen_cer": round(gen_cer, 4),
            "gate2": round(float(np.mean(g2_wins)) if g2_wins else 0.0, 4),
            "gate3": round(float(np.mean(g3_wins)) if g3_wins else 0.0, 4),
            "fid": round(_frechet_distance(np.stack(real_embs), np.stack(gen_embs)), 4) if len(real_embs) >= 4 else None,
        }

    return {"short": _run(picked_short), "long": _run(picked_long)}


def _save_strip_sheet(rows: List[Tuple[str, np.ndarray]], out_path: Path, width: int = 1260) -> None:
    row_h = 84
    canvas = Image.new("RGB", (width, len(rows) * row_h + 10), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for i, (lbl, strip) in enumerate(rows):
        y0 = i * row_h + 4
        dr.rectangle([0, y0, width, y0 + 18], fill=(240, 242, 246))
        dr.text((10, y0 + 3), lbl, fill=(25, 30, 45))
        u8 = np.clip((1.0 - np.clip(strip, 0.0, 1.0)) * 255.0, 0, 255).astype(np.uint8)
        im = Image.fromarray(u8, mode="L").convert("RGB")
        if im.width > width - 20:
            im = im.resize((width - 20, max(24, int(round(im.height * (width - 20) / im.width)))), Image.Resampling.BICUBIC)
        canvas.paste(im, (10, y0 + 19))
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage3c-ckpt", type=Path, default=Path("checkpoints/inkflow_v2_stage3/stage3c_elastic_ms_rdfm_ema.pt"))
    ap.add_argument("--stage3d-ckpt", type=Path, default=Path("checkpoints/inkflow_v2_stage3/stage3d_elastic_ms_rdfm_ema.pt"))
    ap.add_argument("--line-dev-shard", type=Path, default=Path("processed/hwdb2_lines_1280/gen_dev_lines_64.npz"))
    ap.add_argument("--judge-ckpt", type=Path, default=Path("checkpoints/inkflow_v2_stage2/judge_3755_raw.pt"))
    ap.add_argument("--judge-affine-ckpt", type=Path, default=Path("checkpoints/inkflow_v2_stage2/judge_3755_affine.pt"))
    ap.add_argument(
        "--user-photo",
        type=Path,
        default=Path("/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/.user_uploaded/media_1797492668518_d18b2698.jpg"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/home/dianrobot/.gemini/antigravity/brain/f5dfdac0-cbda-4617-acf2-e619d0d48ec4/stage3_figures/stage3d_ab_final"),
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    line_dev = HWDBLineStore(args.line_dev_shard)
    j_ck = torch.load(args.judge_ckpt, map_location="cpu", weights_only=False)
    judge = IndependentStyleJudge(JudgeConfig(**j_ck["config"])).to(device)
    judge.load_state_dict(j_ck["state_dict"], strict=True)
    judge.eval()
    ja_ck = torch.load(args.judge_affine_ckpt, map_location="cpu", weights_only=False)
    judge_aff = IndependentStyleJudge(JudgeConfig(**ja_ck["config"])).to(device)
    judge_aff.load_state_dict(ja_ck["state_dict"], strict=True)
    judge_aff.eval()

    s3c = InkFlowSynthesizer.from_checkpoint(args.stage3c_ckpt, device=device)
    s3d = InkFlowSynthesizer.from_checkpoint(args.stage3d_ckpt, device=device)

    results: Dict[str, Any] = {}
    print("[1/4] Evaluating Stage 3c (2.4, 3.2) on gen_dev_lines_1280...", flush=True)
    results["stage3c_2.4_3.2"] = eval_model_on_dev(s3c, line_dev, judge, judge_aff, device, cfg_scale=2.4, content_cfg_scale=3.2)
    for neat in (0.55, 0.78, 0.94):
        print(f"[2/4] Evaluating Stage 3d neatness={neat:.2f} (2.4, 3.2) on gen_dev_lines_1280...", flush=True)
        results[f"stage3d_neat_{neat:.2f}_2.4_3.2"] = eval_model_on_dev(
            s3d, line_dev, judge, judge_aff, device, cfg_scale=2.4, content_cfg_scale=3.2, neatness=neat
        )
    print("[2b/4] Evaluating Stage 3d neatness=0.94 (1.8, 3.8) high-AR point on gen_dev_lines_1280...", flush=True)
    results["stage3d_neat_0.94_1.8_3.8"] = eval_model_on_dev(
        s3d, line_dev, judge, judge_aff, device, cfg_scale=1.8, content_cfg_scale=3.8, neatness=0.94
    )

    # 3. Visual comparison on User's Real Ruled-Paper Photo: Stage 3c vs Stage 3d neatness sweep vs Scheme A+B Combined!
    print("[3/4] Running Real-Photo Visual Showdown (Scheme A + Scheme B Combined)...", flush=True)
    ref_rgb = np.asarray(Image.open(args.user_photo).convert("RGB"))
    unseen_lines = [
        "本次物理实验通过单摆测定重力加速度，结果与理论值吻合。",
        "掌握气垫导轨与光电门测量物体运动规律的实验方法。",
    ]

    st3c, _ = s3c.enroll_images([ref_rgb])
    l_3c = s3c.synthesize_lines_batch(unseen_lines, st3c, seed=42)

    st3d, prof3d = s3d.enroll_images([ref_rgb], display_name="User_Stage3d_AB")
    l_3d_low = s3d.synthesize_lines_batch(unseen_lines, st3d, neatness=0.55, seed=42)
    l_3d_mid = s3d.synthesize_lines_batch(unseen_lines, st3d, neatness=0.78, seed=42)
    l_3d_hi = s3d.synthesize_lines_batch(unseen_lines, st3d, neatness=0.95, seed=42)

    st3d_ab = s3d.adapt_style_lora(st3d, budget_seconds=18.0, max_steps=60, rank=4, alpha=8.0, seed=42, profile=prof3d)
    prof_path = save_profile_v2(args.out_dir / "user_stage3d_ab.owprofile", prof3d)
    st3d_ab_re = s3d.style_from_profile(load_profile_v2(prof_path, device=device))
    l_3d_ab = s3d.synthesize_lines_batch(unseen_lines, st3d_ab_re, neatness=0.95, seed=42)

    # Measure OCR AR directly on the unseen physics lines!
    ocr_fn = _build_line_ocr_fn()
    if ocr_fn is not None:
        results["user_unseen_lines_ocr"] = {
            "stage3c_zs": compute_olhctr_ar_cr(unseen_lines, [ocr_fn(x) for x in l_3c]),
            "stage3d_neat0.55": compute_olhctr_ar_cr(unseen_lines, [ocr_fn(x) for x in l_3d_low]),
            "stage3d_neat0.78": compute_olhctr_ar_cr(unseen_lines, [ocr_fn(x) for x in l_3d_mid]),
            "stage3d_neat0.95": compute_olhctr_ar_cr(unseen_lines, [ocr_fn(x) for x in l_3d_hi]),
            "stage3d_ab_combined": compute_olhctr_ar_cr(unseen_lines, [ocr_fn(x) for x in l_3d_ab]),
        }
    results["stage3d_ab_lora_tta"] = st3d_ab.tta_metrics
    results["stage3d_ab_profile_kb"] = round(prof_path.stat().st_size / 1024.0, 2)

    rows = [
        ("0. USER REAL PHOTO (Ruled-Cleaned Line 1)", st3d.clean_lines[0].strip_64),
        ("0b. USER REAL PHOTO (Ruled-Cleaned Line 2)", st3d.clean_lines[1].strip_64),
        ("1. Stage 3c Zero-Shot (Unseen 1)", l_3c[0]),
        ("2a. Stage 3d Neat=0.55 Casual (Unseen 1)", l_3d_low[0]),
        ("2b. Stage 3d Neat=0.78 Balanced (Unseen 1)", l_3d_mid[0]),
        ("2c. Stage 3d Neat=0.95 Upright (Unseen 1)", l_3d_hi[0]),
        ("3. Stage 3d (B) + Style-LoRA (A) COMBINED (Unseen 1)", l_3d_ab[0]),
        ("4a. Stage 3c Zero-Shot (Unseen 2)", l_3c[1]),
        ("4b. Stage 3d Neat=0.95 Upright (Unseen 2)", l_3d_hi[1]),
        ("4c. Stage 3d (B) + Style-LoRA (A) COMBINED (Unseen 2)", l_3d_ab[1]),
    ]
    _save_strip_sheet(rows, args.out_dir / "stage3d_ab_user_showdown.png")

    # 4. Full A4 Physics Lab Report (print + photo) using Scheme A+B Combined via OpenWritingService!
    print("[4/4] Rendering Full A4 Physics Lab Reports (Print + Photo) with Scheme A+B Combined...", flush=True)
    svc = OpenWritingService(checkpoint_dir="checkpoints", device=str(device))
    for out_mode in ("print", "photo"):
        res = svc.generate(
            GenerationRequest(
                template_kind="full_lab_report",
                profile_bytes=prof_path.read_bytes(),
                route="inkflow_v2",
                inkflow_mode="elastic",
                pen_type="gel",
                ink_color="#141928",
                output_mode=out_mode,
                dpi=150,
                seed=42,
            )
        )
        (args.out_dir / f"stage3d_ab_full_lab_{out_mode}.png").write_bytes(res.png_bytes)
        results[f"full_lab_{out_mode}"] = {
            "validation_passed": res.validation["passed"],
            "elapsed_ms": res.metadata["elapsed_ms"],
            "inkflow_v2": res.metadata["inkflow_v2"],
        }

    (args.out_dir / "stage3d_ab_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
