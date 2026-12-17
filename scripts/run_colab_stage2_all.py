"""End-to-end Stage 2A (Full 3,755-char HWDB 1.1) + Stage 2B (Continuous HWDB 2.0/2.1 Lines) Driver.

Designed to run detached on Colab A100 / H100 (`start_new_session=True`), producing:
  1. Strictly isolated 3,755-char IndependentStyleJudge (raw + post-affine) & HCCR_3755.
  2. Exact init/FLOP/data-matched Stage 2A ablation on ALL 3,755 chars:
       `fm` (B3) vs `rdfm` (M1-pixel) vs `ms_rdfm` (M1-MS primary method).
  3. Real-world verified negative-pair evaluation on `(NEW_ruled, OLD_poem)` phone photos.
  4. Stage 2B continuous Chinese text-line training (`64x768`, 18,112 real lines + 2,096 shared
     pairs + 3,755-char replay) warm-started from Stage 2A (`fm` vs `ms_rdfm`), evaluated on
     58 strictly unseen `gen_dev` writers (CER, Line Writer-Swap, Post-Affine Swap, Style-FID)
     plus multi-line user-photo paragraph collages.
  5. Compact EMA-only deliverable checkpoints + JSON reports + PNG figures in `out_dir/deliverables/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw
import torch


def _run_cmd(cmd: list[str], cwd: Path) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(cwd))
    if res.returncode != 0:
        raise RuntimeError(f"Command exited with code {res.returncode}: {' '.join(cmd)}")
    print(f"<<< DONE in {(time.time() - t0) / 60.0:.1f} min", flush=True)


def _strip_ema_only(src_ckpt: Path, dst_ckpt: Path) -> None:
    """Save compact inference-ready EMA-only checkpoint (~50 MB instead of 100 MB)."""
    ck = torch.load(src_ckpt, map_location="cpu", weights_only=False)
    slim = {k: v for k, v in ck.items() if k != "raw_state_dict"}
    dst_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, dst_ckpt)


@torch.no_grad()
def eval_user_negative_pair_stage2(
    ckpt_map: dict[str, Path],
    judge_ckpt: Path,
    new_photo: Path,
    old_photo: Path,
    out_dir: Path,
    *,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate verified cross-writer negative pair (NEW_ruled != OLD_poem) quantitatively & visually."""
    from openwriting.benchmark import IndependentStyleJudge, JudgeConfig
    from openwriting.data.hwdb_lines import extract_char_patches_from_line_ink
    from openwriting.models.inkflow import InkFlowSynthesizer

    j_ck = torch.load(judge_ckpt, map_location="cpu", weights_only=False)
    judge = IndependentStyleJudge(JudgeConfig(**j_ck["config"])).to(device)
    judge.load_state_dict(j_ck["state_dict"], strict=True)
    judge.eval()

    img_new = np.asarray(Image.open(new_photo).convert("RGB"), dtype=np.uint8)
    img_old = np.asarray(Image.open(old_photo).convert("RGB"), dtype=np.uint8)

    # Extract real reference embeddings from both photos using the SAME clean v2 preprocessor
    from scripts.eval_user_photos_poc import extract_clean_ink_patches_from_photo

    real_new_patches = extract_clean_ink_patches_from_photo(new_photo, max_patches=24, canvas_size=64)
    real_old_patches = extract_clean_ink_patches_from_photo(old_photo, max_patches=24, canvas_size=64)
    emb_real_new = torch.nn.functional.normalize(
        judge(torch.from_numpy(real_new_patches).to(device)).mean(dim=0), dim=-1
    )
    emb_real_old = torch.nn.functional.normalize(
        judge(torch.from_numpy(real_old_patches).to(device)).mean(dim=0), dim=-1
    )
    real_cross_cos = float(torch.dot(emb_real_new, emb_real_old).item())

    eval_lines = [
        "实体经济是一国经济的立身之本，制造业是实体经济的基础。",
        "日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。",
        "实验目的：测定重力加速度并分析单摆周期与摆长的定量关系。",
    ]
    eval_chars = list("胡世豪废物牛逼实体经济日照香炉生紫烟物理实验误差分析")

    metrics: dict[str, object] = {
        "real_new_vs_old_judge_cos": round(real_cross_cos, 4),
        "real_new_patches": int(len(real_new_patches)),
        "real_old_patches": int(len(real_old_patches)),
        "models": {},
    }

    for name, ck_path in ckpt_map.items():
        synth = InkFlowSynthesizer.from_checkpoint(ck_path, device=device)
        st_new, _ = synth.enroll_images([img_new], use_ocr=True, display_name="NEW_ruled")
        st_old, _ = synth.enroll_images([img_old], use_ocr=True, display_name="OLD_poem")

        # 1. Single-char synthesis & Judge negative-pair separation
        g_new_chars = synth.synthesize_chars_batch(eval_chars, st_new, ode_steps=16, cfg_scale=2.8, content_cfg_scale=1.6, seed=42)
        g_old_chars = synth.synthesize_chars_batch(eval_chars, st_old, ode_steps=16, cfg_scale=2.8, content_cfg_scale=1.6, seed=42)

        en_c = torch.nn.functional.normalize(
            judge(torch.from_numpy(np.stack(g_new_chars)[:, None, :, :]).to(device)).mean(dim=0), dim=-1
        )
        eo_c = torch.nn.functional.normalize(
            judge(torch.from_numpy(np.stack(g_old_chars)[:, None, :, :]).to(device)).mean(dim=0), dim=-1
        )
        # Per-char swap accuracy against real_new vs real_old prototypes
        embs_gn = judge(torch.from_numpy(np.stack(g_new_chars)[:, None, :, :]).to(device))
        embs_go = judge(torch.from_numpy(np.stack(g_old_chars)[:, None, :, :]).to(device))
        swap_hits_n = float(((embs_gn @ emb_real_new) > (embs_gn @ emb_real_old)).float().mean().item())
        swap_hits_o = float(((embs_go @ emb_real_old) > (embs_go @ emb_real_new)).float().mean().item())

        m_entry: dict[str, object] = {
            "supports_lines": synth.supports_lines,
            "new_ocr_matched": st_new.num_ocr_matched,
            "old_ocr_matched": st_old.num_ocr_matched,
            "char_cos_genNew_realNew": round(float(torch.dot(en_c, emb_real_new).item()), 4),
            "char_cos_genNew_realOld": round(float(torch.dot(en_c, emb_real_old).item()), 4),
            "char_cos_genOld_realOld": round(float(torch.dot(eo_c, emb_real_old).item()), 4),
            "char_cos_genOld_realNew": round(float(torch.dot(eo_c, emb_real_new).item()), 4),
            "char_genNew_vs_genOld_cos": round(float(torch.dot(en_c, eo_c).item()), 4),
            "char_swap_acc_new": round(swap_hits_n, 4),
            "char_swap_acc_old": round(swap_hits_o, 4),
            "char_swap_acc_mean": round(0.5 * (swap_hits_n + swap_hits_o), 4),
        }

        # Save char comparison grid
        cell = 88
        pad = 5
        lw = 140
        rows_c = [
            ("Canonical", [synth.glyph_renderer.render(ch) for ch in eval_chars[:12]]),
            (f"{name}|NEW", g_new_chars[:12]),
            (f"{name}|OLD", g_old_chars[:12]),
        ]
        canv = Image.new("RGB", (lw + 12 * (cell + pad) + pad, 3 * (cell + pad) + pad), (248, 248, 248))
        dr = ImageDraw.Draw(canv)
        for ri, (lbl, ims) in enumerate(rows_c):
            y = pad + ri * (cell + pad)
            dr.text((8, y + cell // 2 - 8), lbl[:20], fill=(20, 24, 34))
            for ci, im in enumerate(ims):
                x = lw + pad + ci * (cell + pad)
                vis = np.clip((1.0 - im) * 255.0, 0, 255).astype(np.uint8)
                canv.paste(Image.fromarray(vis, mode="L").convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC), (x, y))
        canv.save(out_dir / f"user_negpair_chars_{name}.png")

        # 2. If continuous line model: synthesize full multi-line paragraphs for BOTH users!
        if synth.supports_lines:
            l_new = synth.synthesize_lines_batch(eval_lines, st_new, ode_steps=16, cfg_scale=2.2, content_cfg_scale=2.2, seed=42)
            l_old = synth.synthesize_lines_batch(eval_lines, st_old, ode_steps=16, cfg_scale=2.2, content_cfg_scale=2.2, seed=42)
            # Judge line-level separation
            p_new = [p for stp in l_new for p in extract_char_patches_from_line_ink(stp, patch_size=64, max_patches=10)]
            p_old = [p for stp in l_old for p in extract_char_patches_from_line_ink(stp, patch_size=64, max_patches=10)]
            if p_new and p_old:
                en_l = torch.nn.functional.normalize(
                    judge(torch.from_numpy(np.stack(p_new)[:, None, :, :]).to(device)).mean(dim=0), dim=-1
                )
                eo_l = torch.nn.functional.normalize(
                    judge(torch.from_numpy(np.stack(p_old)[:, None, :, :]).to(device)).mean(dim=0), dim=-1
                )
                m_entry["line_cos_genNew_realNew"] = round(float(torch.dot(en_l, emb_real_new).item()), 4)
                m_entry["line_cos_genNew_realOld"] = round(float(torch.dot(en_l, emb_real_old).item()), 4)
                m_entry["line_cos_genOld_realOld"] = round(float(torch.dot(eo_l, emb_real_old).item()), 4)
                m_entry["line_cos_genOld_realNew"] = round(float(torch.dot(eo_l, emb_real_new).item()), 4)
                m_entry["line_genNew_vs_genOld_cos"] = round(float(torch.dot(en_l, eo_l).item()), 4)

            # Save crisp multi-line side-by-side paragraph visual
            disp_h = 84
            rows_l = []
            for li, txt in enumerate(eval_lines):
                rows_l.append((f"L{li+1} Canon", synth.line_renderer.render(txt, canvas_width=768)))
                rows_l.append((f"L{li+1} NEW_ruled", l_new[li]))
                rows_l.append((f"L{li+1} OLD_poem", l_old[li]))
            max_w = max(int(round(im.shape[1] * (disp_h / max(im.shape[0], 1)))) for _, im in rows_l)
            l_canv = Image.new("RGB", (170 + max_w + 16, len(rows_l) * (disp_h + 8) + 8), (248, 248, 248))
            ldr = ImageDraw.Draw(l_canv)
            for ri, (lbl, im) in enumerate(rows_l):
                y = 8 + ri * (disp_h + 8)
                ldr.text((8, y + disp_h // 2 - 8), lbl[:22], fill=(20, 24, 34))
                vis = np.clip((1.0 - im) * 255.0, 0, 255).astype(np.uint8)
                wn = max(16, int(round(im.shape[1] * (disp_h / max(im.shape[0], 1)))))
                l_canv.paste(Image.fromarray(vis, mode="L").convert("RGB").resize((wn, disp_h), Image.Resampling.BICUBIC), (178, y))
            l_canv.save(out_dir / f"user_negpair_lines_{name}.png")

        metrics["models"][name] = m_entry  # type: ignore[index]

    (out_dir / "user_negpair_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[user negative pair eval]\n{json.dumps(metrics, ensure_ascii=False, indent=2)}", flush=True)
    return metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=Path, default=Path("/content/ow_repo"))
    ap.add_argument("--data-dir", type=Path, default=Path("/content/ow_stage2_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/ow_stage2_out"))
    ap.add_argument("--preset", choices=("poc", "full"), default="poc")
    ap.add_argument("--stage2a-steps", type=int, default=12000)
    ap.add_argument("--stage2b-steps", type=int, default=12000)
    ap.add_argument("--judge-steps", type=int, default=2500)
    ap.add_argument("--hccr-steps", type=int, default=4000)
    ap.add_argument("--modes-2a", nargs="+", default=["fm", "ms_rdfm"])
    ap.add_argument("--origin-prob", type=float, default=0.125)
    ap.add_argument("--lambda-origin", type=float, default=1.5)
    ap.add_argument("--reuse-judges-dir", type=Path, default=None)
    ap.add_argument("--skip-stage2a", action="store_true")
    ap.add_argument("--skip-stage2b", action="store_true")
    args = ap.parse_args()

    py = sys.executable
    s2a_dir = args.out_dir / "stage2a_3755c"
    s2b_dir = args.out_dir / "stage2b_lines"
    deliv_dir = args.out_dir / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage 2A: Full 3,755-char HWDB 1.1 (Clean 50px Canonical Glyphs! FM vs Light-Origin MS-RDFM)
    if not args.skip_stage2a:
        cmd_2a = [
            py,
            "scripts/run_inkflow_poc.py",
            "--train-shard", str(args.data_dir / "gen_train_3755c_64.npz"),
            "--dev-shard", str(args.data_dir / "gen_dev_3755c_64.npz"),
            "--judge-train-shard", str(args.data_dir / "judge_train_3755c_64.npz"),
            "--judge-calib-shard", str(args.data_dir / "judge_calib_3755c_64.npz"),
            "--out-dir", str(s2a_dir),
            "--preset", args.preset,
            "--modes", *args.modes_2a,
            "--steps", str(args.stage2a_steps),
            "--judge-steps", str(args.judge_steps),
            "--hccr-steps", str(args.hccr_steps),
            "--batch-size", "32",
            "--num-refs", "20",
            "--num-eval-pairs", "128",
            "--ode-steps", "16",
            "--lr", "3e-4",
            "--origin-prob", str(args.origin_prob),
            "--lambda-origin", str(args.lambda_origin),
            "--time-shift", "2.5",
            "--resolution", "64",
            "--cfg-scale", "2.8",
            "--content-cfg-scale", "1.8",
            "--eval-dual-cfg",
            "--num-workers", "4",
            "--seed", "42",
        ]
        if args.reuse_judges_dir is not None:
            jr = args.reuse_judges_dir / "judge_3755_raw.pt"
            ja = args.reuse_judges_dir / "judge_3755_affine.pt"
            if jr.exists():
                cmd_2a.extend(["--judge-ckpt", str(jr)])
            if ja.exists():
                cmd_2a.extend(["--judge-affine-ckpt", str(ja)])
        _run_cmd(cmd_2a, cwd=args.repo_dir)
        for m in args.modes_2a:
            _strip_ema_only(s2a_dir / f"{m}_ckpt.pt", deliv_dir / f"stage2a_{m}_ema.pt")
        if args.reuse_judges_dir is not None and (args.reuse_judges_dir / "judge_3755_raw.pt").exists():
            shutil.copy2(args.reuse_judges_dir / "judge_3755_raw.pt", deliv_dir / "judge_3755_raw.pt")
            shutil.copy2(args.reuse_judges_dir / "judge_3755_affine.pt", deliv_dir / "judge_3755_affine.pt")
        else:
            shutil.copy2(s2a_dir / "independent_judge.pt", deliv_dir / "judge_3755_raw.pt")
            shutil.copy2(s2a_dir / "independent_judge_affine.pt", deliv_dir / "judge_3755_affine.pt")
        shutil.copy2(s2a_dir / "poc_summary.json", deliv_dir / "stage2a_summary.json")
        for png in s2a_dir.glob("*.png"):
            shutil.copy2(png, deliv_dir / f"stage2a_{png.name}")

    # 2. Stage 2B: Continuous Chinese Text Lines (HWDB 2.0 + 2.1, FM vs MS-RDFM warm-started from Stage 2A)
    if not args.skip_stage2b:
        # Train Stage 2B MS-RDFM (primary) warm-started from Stage 2A MS-RDFM
        _run_cmd(
            [
                py,
                "scripts/run_inkflow_stage2.py",
                "--line-train-shard", str(args.data_dir / "gen_train_lines_64.npz"),
                "--line-dev-shard", str(args.data_dir / "gen_dev_lines_64.npz"),
                "--char-train-shard", str(args.data_dir / "gen_train_3755c_64.npz"),
                "--char-dev-shard", str(args.data_dir / "gen_dev_3755c_64.npz"),
                "--judge-ckpt", str(deliv_dir / "judge_3755_raw.pt"),
                "--judge-affine-ckpt", str(deliv_dir / "judge_3755_affine.pt"),
                "--init-ckpt", str(deliv_dir / "stage2a_ms_rdfm_ema.pt"),
                "--modes", "ms_rdfm",
                "--preset", args.preset,
                "--steps", str(args.stage2b_steps),
                "--line-batch-size", "12",
                "--pair-line-batch-size", "6",
                "--char-batch-size", "24",
                "--canvas-width", "768",
                "--num-refs", "20",
                "--lr", "2e-4",
                "--origin-prob", str(args.origin_prob),
                "--lambda-origin", str(args.lambda_origin),
                "--cfg-scale", "2.2",
                "--content-cfg-scale", "2.2",
                "--ode-steps", "16",
                "--num-eval-pairs", "48",
                "--num-workers", "4",
                "--out-dir", str(s2b_dir / "ms_rdfm"),
                "--seed", "42",
            ],
            cwd=args.repo_dir,
        )
        # Train Stage 2B FM control warm-started from Stage 2A FM (fair apples-to-apples ablation!)
        _run_cmd(
            [
                py,
                "scripts/run_inkflow_stage2.py",
                "--line-train-shard", str(args.data_dir / "gen_train_lines_64.npz"),
                "--line-dev-shard", str(args.data_dir / "gen_dev_lines_64.npz"),
                "--char-train-shard", str(args.data_dir / "gen_train_3755c_64.npz"),
                "--char-dev-shard", str(args.data_dir / "gen_dev_3755c_64.npz"),
                "--judge-ckpt", str(deliv_dir / "judge_3755_raw.pt"),
                "--judge-affine-ckpt", str(deliv_dir / "judge_3755_affine.pt"),
                "--init-ckpt", str(deliv_dir / "stage2a_fm_ema.pt"),
                "--modes", "fm",
                "--preset", args.preset,
                "--steps", str(args.stage2b_steps),
                "--line-batch-size", "12",
                "--pair-line-batch-size", "6",
                "--char-batch-size", "24",
                "--canvas-width", "768",
                "--num-refs", "20",
                "--lr", "2e-4",
                "--lambda-origin", "0.0",
                "--cfg-scale", "2.2",
                "--content-cfg-scale", "2.2",
                "--ode-steps", "16",
                "--num-eval-pairs", "48",
                "--num-workers", "4",
                "--out-dir", str(s2b_dir / "fm"),
                "--seed", "42",
            ],
            cwd=args.repo_dir,
        )
        shutil.copy2(s2b_dir / "ms_rdfm" / "stage2b_ms_rdfm_ema.pt", deliv_dir / "stage2b_ms_rdfm_ema.pt")
        shutil.copy2(s2b_dir / "fm" / "stage2b_fm_ema.pt", deliv_dir / "stage2b_fm_ema.pt")
        shutil.copy2(s2b_dir / "ms_rdfm" / "stage2b_summary.json", deliv_dir / "stage2b_ms_rdfm_summary.json")
        shutil.copy2(s2b_dir / "fm" / "stage2b_summary.json", deliv_dir / "stage2b_fm_summary.json")
        shutil.copy2(s2b_dir / "ms_rdfm" / "stage2b_lines_visual.png", deliv_dir / "stage2b_ms_rdfm_lines_visual.png")
        shutil.copy2(s2b_dir / "fm" / "stage2b_lines_visual.png", deliv_dir / "stage2b_fm_lines_visual.png")

    # 3. Verified negative-pair real user photos evaluation (NEW_ruled != OLD_poem)
    new_p = args.data_dir / "user_new_ruled.jpg"
    old_p = args.data_dir / "user_old_poem.jpg"
    if new_p.exists() and old_p.exists():
        ck_map = {}
        for k, fname in (
            ("s2a_fm", "stage2a_fm_ema.pt"),
            ("s2a_ms_rdfm", "stage2a_ms_rdfm_ema.pt"),
            ("s2b_fm", "stage2b_fm_ema.pt"),
            ("s2b_ms_rdfm", "stage2b_ms_rdfm_ema.pt"),
        ):
            p = deliv_dir / fname
            if p.exists():
                ck_map[k] = p
        if ck_map:
            eval_user_negative_pair_stage2(
                ck_map,
                deliv_dir / "judge_3755_raw.pt",
                new_p,
                old_p,
                deliv_dir,
                device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
            )

    print("\n=== ALL STAGE 2A + STAGE 2B EXPERIMENTS COMPLETE! ===", flush=True)


if __name__ == "__main__":
    main()
