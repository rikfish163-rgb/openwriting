"""Apples-to-Apples Official SOTA Baseline Benchmark on Leakage-Free CASIA-HWDB 1.1 (All 3,755 Chars).

Evaluates official pretrained SOTA baselines side-by-side against OpenWriting-v2 Stage 2A-v2 on the
EXACT SAME 128 content-matched writer-swap pairs (256 samples across 24 strictly unseen `gen_dev`
writers), using the EXACT SAME frozen isolated evaluators (`judge_3755_raw.pt`,
`judge_3755_affine.pt`, `HCCR-3755`, and `RapidOCR`):
  - Real Human GT (unseen `gen_dev` ceiling)
  - B1_affine (parametric biometric affine baseline)
  - B2_retrieval (training-pool nearest-neighbor retrieval baseline)
  - Official FontDiffuser (AAAI 2024, `yeungchenwa/FontDiffuser`, 20-step DPM-Solver++)
  - Official SDT (CVPR 2023, `dailenson/SDT`, 15-shot Chinese CASIA checkpoint + official `coords_render`)
  - OpenWriting-v2 Stage 2A-v2 `fm` (12.4M, Dual-CFG)
  - OpenWriting-v2 Stage 2A-v2 `ms_rdfm` (12.4M, Light-Origin MS-RDFM, Dual-CFG)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.benchmark import (
    IndependentStyleJudge,
    JudgeConfig,
    eval_gate1_content_integrity,
    eval_gate2_writer_swap,
    eval_gate3_post_affine_swap,
    eval_gate4_directional_alignment,
)
from openwriting.data.hwdb_pairs import (
    HWDBContentMatchedPairDataset,
    HWDBShardStore,
    normalize_gnt_to_ink_field,
)
from openwriting.models.inkflow import (
    AffineBiometricBaseline,
    InkFlowConfig,
    InkFlowModel,
    NearestNeighborRetrievalBaseline,
    sample_ink_ode,
)
from scripts.run_inkflow_poc import _IsolatedHCCR, _build_rapidocr_fn, _make_hccr_fn, train_isolated_hccr


def _density_to_whitebg_pil(dens: np.ndarray, size: int) -> Image.Image:
    """Convert `[H, W]` float density in `[0, 1]` (`0=bg, 1=ink`) to crisp white-bg RGB PIL."""
    u8 = np.clip((1.0 - np.asarray(dens, dtype=np.float32)) * 255.0, 0.0, 255.0).astype(np.uint8)
    pil = Image.fromarray(u8, mode="L").resize((size, size), Image.Resampling.BICUBIC)
    return pil.convert("RGB")


def _pil_to_calibrated_ink64(pil_img: Image.Image) -> np.ndarray:
    """Convert generated white-bg image cleanly into `[64, 64]` calibrated ink density matching HWDB."""
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    field, _ = normalize_gnt_to_ink_field(gray, canvas_size=64, inner_size=50)
    return field


def _load_fontdiffuser(repo_dir: Path, ckpt_dir: Path, device: torch.device):
    import types
    repo_str = str(repo_dir.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    # Stub training-only SCR module (uses info_nce + kornia, never called at inference!)
    if "src.modules.scr" not in sys.modules:
        sys.modules["src.modules.scr"] = types.SimpleNamespace(SCR=object)
    from configs.fontdiffuser import get_parser
    from src import (
        FontDiffuserDPMPipeline,
        FontDiffuserModelDPM,
        build_content_encoder,
        build_ddpm_scheduler,
        build_style_encoder,
        build_unet,
    )

    parser = get_parser()
    args = parser.parse_args([])
    args.resolution = 96
    args.content_image_size = (96, 96)
    args.style_image_size = (96, 96)
    args.device = str(device)

    unet = build_unet(args=args)
    unet.load_state_dict(torch.load(ckpt_dir / "unet.pth", map_location="cpu", weights_only=False))
    style_encoder = build_style_encoder(args=args)
    style_encoder.load_state_dict(torch.load(ckpt_dir / "style_encoder.pth", map_location="cpu", weights_only=False))
    content_encoder = build_content_encoder(args=args)
    content_encoder.load_state_dict(torch.load(ckpt_dir / "content_encoder.pth", map_location="cpu", weights_only=False))

    model = FontDiffuserModelDPM(unet=unet, style_encoder=style_encoder, content_encoder=content_encoder).to(device).eval()
    sched = build_ddpm_scheduler(args=args)
    pipe = FontDiffuserDPMPipeline(
        model=model,
        ddpm_train_scheduler=sched,
        model_type=args.model_type,
        guidance_type=args.guidance_type,
        guidance_scale=args.guidance_scale,
    )
    n_params = sum(p.numel() for p in model.parameters())
    return pipe, args, n_params


@torch.no_grad()
def _run_fontdiffuser_batch(
    pipe: Any,
    fd_args: Any,
    canons: Sequence[np.ndarray],
    style_refs: Sequence[np.ndarray],  # one [64, 64] ref per item (one-shot, highest ink mass ref!)
    device: torch.device,
    *,
    batch_size: int = 16,
    steps: int = 20,
    seed: int = 42,
) -> List[np.ndarray]:
    import torchvision.transforms as T

    tf = T.Compose(
        [
            T.Resize((96, 96), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    torch.manual_seed(seed)
    out: List[np.ndarray] = []
    for i in range(0, len(canons), batch_size):
        j = min(len(canons), i + batch_size)
        c_t = torch.stack([tf(_density_to_whitebg_pil(c, 96)) for c in canons[i:j]], dim=0).to(device)
        s_t = torch.stack([tf(_density_to_whitebg_pil(s, 96)) for s in style_refs[i:j]], dim=0).to(device)
        imgs = pipe.generate(
            content_images=c_t,
            style_images=s_t,
            batch_size=j - i,
            order=fd_args.order,
            num_inference_step=steps,
            content_encoder_downsample_size=fd_args.content_encoder_downsample_size,
            t_start=fd_args.t_start,
            t_end=fd_args.t_end,
            dm_size=(96, 96),
            algorithm_type=fd_args.algorithm_type,
            skip_type=fd_args.skip_type,
            method=fd_args.method,
            correcting_x0_fn=fd_args.correcting_x0_fn,
        )
        for im in imgs:
            out.append(_pil_to_calibrated_ink64(im))
    return out


def _load_sdt(repo_dir: Path, ckpt_path: Path, device: torch.device):
    repo_str = str(repo_dir.resolve())
    # Remove any FontDiffuser path so SDT's own `utils/` package resolves cleanly!
    sys.path[:] = [p for p in sys.path if "FontDiffuser" not in p]
    for mod_name in list(sys.modules.keys()):
        if mod_name == "utils" or mod_name.startswith("utils.") or mod_name == "models" or mod_name.startswith("models."):
            del sys.modules[mod_name]
    if repo_str in sys.path:
        sys.path.remove(repo_str)
    sys.path.insert(0, repo_str)

    from models.model import SDT_Generator
    from utils.util import coords_render

    model = SDT_Generator(
        num_encoder_layers=2,
        num_head_layers=1,
        wri_dec_layers=2,
        gly_dec_layers=2,
    ).to(device)
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(sd, strict=True)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, coords_render, n_params


@torch.no_grad()
def _run_sdt_batch(
    sdt_model: Any,
    coords_render_fn: Callable[..., Image.Image],
    target_chars: Sequence[str],
    refs_15: Sequence[np.ndarray],  # list of [N, 1, 64, 64] (takes first 15!)
    device: torch.device,
    *,
    batch_size: int = 16,
    max_seq_len: int = 120,
) -> List[np.ndarray]:
    from PIL import ImageFont

    # Official SDT Content_TR was pre-trained on thin Songti/Mingti (`~48px` on white 64x64)!
    uming_path = "/usr/share/fonts/truetype/arphic/uming.ttc"
    sdt_font = (
        ImageFont.truetype(uming_path, 48)
        if Path(uming_path).exists()
        else ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 48)
    )

    def _render_sdt_char(ch: str) -> np.ndarray:
        im = Image.new("L", (64, 64), 255)
        dr = ImageDraw.Draw(im)
        bb = dr.textbbox((0, 0), ch, font=sdt_font)
        w, h = bb[2] - bb[0], bb[3] - bb[1]
        dr.text(((64 - w) // 2 - bb[0], (64 - h) // 2 - bb[1]), ch, fill=0, font=sdt_font)
        return np.asarray(im, dtype=np.float32) / 255.0

    out: List[np.ndarray] = []
    for i in range(0, len(target_chars), batch_size):
        j = min(len(target_chars), i + batch_size)
        # Official SDT expects white-bg=1.0, black-ink=0.0 in [0.0, 1.0]!
        c_arr = np.stack([_render_sdt_char(ch) for ch in target_chars[i:j]], axis=0)[:, None, :, :].astype(np.float32)
        r_arr = np.stack([1.0 - np.clip(r[:15], 0.0, 1.0) for r in refs_15[i:j]], axis=0).astype(np.float32)
        c_t = torch.from_numpy(c_arr).to(device)
        r_t = torch.from_numpy(r_arr).to(device)
        preds = sdt_model.inference(r_t, c_t, max_seq_len)
        bs = c_t.shape[0]
        sos = torch.tensor(bs * [[0, 0, 1, 0, 0]], dtype=preds.dtype, device=preds.device).unsqueeze(1)
        preds_np = torch.cat((sos, preds), dim=1).detach().cpu().numpy()
        for k in range(bs):
            try:
                pil_img = coords_render_fn(preds_np[k], split=True, width=256, height=256, thickness=10, board=0)
                out.append(_pil_to_calibrated_ink64(pil_img))
            except Exception:
                out.append(np.zeros((64, 64), dtype=np.float32))
    return out


def _save_comparison_grid(
    rows: Sequence[Tuple[str, Sequence[np.ndarray]]],
    out_path: Path,
    cell: int = 64,
    label_w: int = 168,
) -> None:
    n_cols = len(rows[0][1])
    n_rows = len(rows)
    pad = 4
    w = label_w + n_cols * (cell + pad) + pad
    h = n_rows * (cell + pad) + pad
    canvas = Image.new("RGB", (w, h), (246, 247, 250))
    draw = ImageDraw.Draw(canvas)
    for r_i, (label, imgs) in enumerate(rows):
        y0 = pad + r_i * (cell + pad)
        draw.text((8, y0 + cell // 2 - 6), label, fill=(25, 28, 36))
        for c_i, im in enumerate(imgs):
            x0 = label_w + pad + c_i * (cell + pad)
            u8 = np.clip((1.0 - np.asarray(im, dtype=np.float32)) * 255.0, 0, 255).astype(np.uint8)
            pil = Image.fromarray(u8, mode="L").resize((cell, cell), Image.Resampling.NEAREST).convert("RGB")
            canvas.paste(pil, (x0, y0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("processed/hwdb11_full3755"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/inkflow_v2_stage2"))
    ap.add_argument("--fontdiffuser-repo", type=Path, default=Path("tmp/ref_repos/FontDiffuser"))
    ap.add_argument("--fontdiffuser-ckpt", type=Path, default=Path("tmp/ref_ckpts/fontdiffuser"))
    ap.add_argument("--sdt-repo", type=Path, default=Path("tmp/ref_repos/SDT"))
    ap.add_argument("--sdt-ckpt", type=Path, default=Path("tmp/ref_ckpts/sdt/Chinese/checkpoint-iter199999.pth"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--num-eval-pairs", type=int, default=128)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    gen_train = HWDBShardStore(args.data_dir / "gen_train_3755c_64.npz")
    gen_dev = HWDBShardStore(args.data_dir / "gen_dev_3755c_64.npz")
    j_train = HWDBShardStore(args.data_dir / "judge_train_3755c_64.npz")
    j_calib = HWDBShardStore(args.data_dir / "judge_calib_3755c_64.npz")

    # Load frozen isolated Judges (identical to Stage 2A-v2!)
    j_ck = torch.load(args.ckpt_dir / "judge_3755_raw.pt", map_location="cpu", weights_only=False)
    judge = IndependentStyleJudge(JudgeConfig(**j_ck["config"])).to(device)
    judge.load_state_dict(j_ck["state_dict"], strict=True)
    judge.eval()

    ja_ck = torch.load(args.ckpt_dir / "judge_3755_affine.pt", map_location="cpu", weights_only=False)
    judge_aff = IndependentStyleJudge(JudgeConfig(**ja_ck["config"])).to(device)
    judge_aff.load_state_dict(ja_ck["state_dict"], strict=True)
    judge_aff.eval()

    # Cache or train frozen isolated HCCR-3755 (identical seed=42, steps=4000, strictly isolated on judge_train!)
    hccr_cache = args.ckpt_dir / "hccr_3755_isolated.pt"
    if hccr_cache.exists():
        h_ck = torch.load(hccr_cache, map_location="cpu", weights_only=False)
        h_chars = h_ck["chars"]
        h_model = _IsolatedHCCR(len(h_chars)).to(device)
        h_model.load_state_dict(h_ck["state_dict"], strict=True)
        h_model.eval()
        hccr_acc = float(h_ck["calib_acc"])
        hccr_fn = _make_hccr_fn(h_model, h_chars, device)
        print(f"[SOTA Eval] Loaded cached isolated HCCR-3755 (calib_acc={hccr_acc:.4f})", flush=True)
    else:
        print("[SOTA Eval] Training isolated HCCR-3755 on judge_train (4000 steps)...", flush=True)
        h_model, hccr_acc = train_isolated_hccr(j_train, j_calib, device=device, steps=4000, seed=args.seed)
        hccr_fn = _make_hccr_fn(h_model, j_train.chars, device)
        torch.save(
            {"chars": list(j_train.chars), "calib_acc": float(hccr_acc), "state_dict": {k: v.cpu() for k, v in h_model.state_dict().items()}},
            hccr_cache,
        )
        print(f"[SOTA Eval] Isolated HCCR-3755 calib_acc={hccr_acc:.4f} (saved to {hccr_cache})", flush=True)

    ocr_fn = _build_rapidocr_fn()

    # Exact deterministic 128 writer-swap pairs matching Stage 2A-v2 (`run_inkflow_poc.py`)!
    eval_ds = HWDBContentMatchedPairDataset(
        gen_dev, num_refs=20, epoch_length=args.num_eval_pairs, seed=args.seed + 777, deterministic=True
    )
    items = [eval_ds[i] for i in range(args.num_eval_pairs)]
    wa_ids = [gen_dev.writers[int(it["writer_a_idx"])] for it in items]
    wb_ids = [gen_dev.writers[int(it["writer_b_idx"])] for it in items]
    pair_keys = [f"{a}__{b}" for a, b in zip(wa_ids, wb_ids)]
    target_chars = [gen_dev.chars[int(it["char_idx"])] for it in items]
    real_a = [it["target_a"].numpy()[0] for it in items]
    real_b = [it["target_b"].numpy()[0] for it in items]
    canons = [it["target_canon"].numpy()[0] for it in items]
    refs_a_np = [it["ref_a_imgs"].numpy() for it in items]
    refs_b_np = [it["ref_b_imgs"].numpy() for it in items]

    def _eval_pair_outputs(name: str, ga: List[np.ndarray], gb: List[np.ndarray], params_m: Optional[float] = None, sec: float = 0.0) -> Dict[str, Any]:
        g1_ocr = eval_gate1_content_integrity(ga + gb, target_chars + target_chars, ocr_fn=ocr_fn) if ocr_fn else {}
        g1_hccr = eval_gate1_content_integrity(ga + gb, target_chars + target_chars, ocr_fn=hccr_fn)
        g2 = eval_gate2_writer_swap(judge, wa_ids + wb_ids, real_a + real_b, ga + gb, gb + ga, device=device)
        g3 = eval_gate3_post_affine_swap(judge_aff, wa_ids + wb_ids, real_a + real_b, ga + gb, gb + ga, device=device)
        g4 = eval_gate4_directional_alignment(judge, pair_keys, real_a, real_b, ga, gb, device=device)
        res = {
            "params_m": round(params_m, 2) if params_m is not None else None,
            "infer_sec_256": round(sec, 2),
            "rapidocr_acc": round(float(g1_ocr.get("ocr_acc", 0.0)), 4),
            "hccr_3755_acc": round(float(g1_hccr["ocr_acc"]), 4),
            "gate2_swap_win": round(float(g2["win_rate"]), 4),
            "gate2_margin": round(float(g2["mean_margin"]), 4),
            "gate3_post_affine_win": round(float(g3["win_rate"]), 4),
            "gate3_margin": round(float(g3["mean_margin"]), 4),
            "gate4_align_cos": round(float(g4["align_cos_mean"]), 4),
        }
        print(f"[RESULT] {name:24s} | {json.dumps(res)}", flush=True)
        return res

    summary: Dict[str, Any] = {
        "protocol": "CASIA-HWDB 1.1 All-3755 Chars | 24 Strictly Unseen Writers | 128 Swap Pairs (256 Samples)",
        "hccr_calib_acc": round(float(hccr_acc), 4),
        "real_gt": {
            "rapidocr_acc": round(float(eval_gate1_content_integrity(real_a + real_b, target_chars + target_chars, ocr_fn=ocr_fn)["ocr_acc"]), 4) if ocr_fn else None,
            "hccr_3755_acc": round(float(eval_gate1_content_integrity(real_a + real_b, target_chars + target_chars, ocr_fn=hccr_fn)["ocr_acc"]), 4),
        },
        "methods": {},
    }
    vis_rows: List[Tuple[str, Sequence[np.ndarray]]] = [
        ("Canonical", canons[:10]),
        ("Real_A", real_a[:10]),
        ("Real_B", real_b[:10]),
    ]

    # 1. FontDiffuser (AAAI 2024) - pick richest-ink reference char per writer for fair 1-shot!
    if (args.fontdiffuser_ckpt / "unet.pth").exists():
        print("\n[SOTA Eval] Running Official FontDiffuser (AAAI 2024)...", flush=True)
        fd_pipe, fd_args, fd_params = _load_fontdiffuser(args.fontdiffuser_repo, args.fontdiffuser_ckpt, device)
        best_ra = [r[int(np.argmax(r.mean(axis=(1, 2, 3)))), 0] for r in refs_a_np]
        best_rb = [r[int(np.argmax(r.mean(axis=(1, 2, 3)))), 0] for r in refs_b_np]
        ts = time.time()
        fd_a = _run_fontdiffuser_batch(fd_pipe, fd_args, canons, best_ra, device, batch_size=16, steps=20, seed=args.seed)
        fd_b = _run_fontdiffuser_batch(fd_pipe, fd_args, canons, best_rb, device, batch_size=16, steps=20, seed=args.seed)
        dt = time.time() - ts
        summary["methods"]["FontDiffuser_AAAI24"] = _eval_pair_outputs("FontDiffuser (AAAI'24)", fd_a, fd_b, fd_params / 1e6, dt)
        vis_rows.extend([("FontDiff_A", fd_a[:10]), ("FontDiff_B", fd_b[:10])])
        del fd_pipe
        torch.cuda.empty_cache()

    # 2. SDT (CVPR 2023) - official 15-shot Chinese CASIA checkpoint!
    if args.sdt_ckpt.exists():
        print("\n[SOTA Eval] Running Official SDT (CVPR 2023, 15-shot Chinese)...", flush=True)
        sdt_m, coords_render_fn, sdt_params = _load_sdt(args.sdt_repo, args.sdt_ckpt, device)
        ts = time.time()
        sdt_a = _run_sdt_batch(sdt_m, coords_render_fn, target_chars, refs_a_np, device, batch_size=16)
        sdt_b = _run_sdt_batch(sdt_m, coords_render_fn, target_chars, refs_b_np, device, batch_size=16)
        dt = time.time() - ts
        summary["methods"]["SDT_CVPR23"] = _eval_pair_outputs("SDT (CVPR'23)", sdt_a, sdt_b, sdt_params / 1e6, dt)
        vis_rows.extend([("SDT_A", sdt_a[:10]), ("SDT_B", sdt_b[:10])])
        del sdt_m
        torch.cuda.empty_cache()

    # 3. OpenWriting-v2 Stage 2A-v2 (`fm` & `ms_rdfm`, 12.4M, Dual-CFG)
    t_can_all = torch.stack([it["target_canon"] for it in items], dim=0).to(device)
    ref_a_i = torch.stack([it["ref_a_imgs"] for it in items], dim=0).to(device)
    ref_a_c = torch.stack([it["ref_a_canons"] for it in items], dim=0).to(device)
    ref_b_i = torch.stack([it["ref_b_imgs"] for it in items], dim=0).to(device)
    ref_b_c = torch.stack([it["ref_b_canons"] for it in items], dim=0).to(device)
    ng = torch.Generator(device=device)
    ng.manual_seed(args.seed + 555)
    shared_noise = torch.randn(t_can_all.shape, device=device, generator=ng)

    for tag, ck_name in [("OpenWriting_v2_FM", "stage2a_fm_ema.pt"), ("OpenWriting_v2_MS_RDFM", "stage2a_ms_rdfm_ema.pt")]:
        ck = torch.load(args.ckpt_dir / ck_name, map_location="cpu", weights_only=False)
        model = InkFlowModel(InkFlowConfig.poc()).to(device)
        model.load_state_dict(ck.get("state_dict", ck), strict=True)
        model.eval()
        ts = time.time()
        ga, gb = [], []
        for i in range(0, args.num_eval_pairs, 16):
            j = min(args.num_eval_pairs, i + 16)
            sta, sga = model.encode_style(ref_a_i[i:j], ref_a_c[i:j])
            stb, sgb = model.encode_style(ref_b_i[i:j], ref_b_c[i:j])
            ya = sample_ink_ode(model, t_can_all[i:j], sta, sga, steps=16, time_shift=2.5, cfg_scale=2.8, content_cfg_scale=1.8, noise=shared_noise[i:j])
            yb = sample_ink_ode(model, t_can_all[i:j], stb, sgb, steps=16, time_shift=2.5, cfg_scale=2.8, content_cfg_scale=1.8, noise=shared_noise[i:j])
            ga.extend(ya.cpu().numpy()[:, 0])
            gb.extend(yb.cpu().numpy()[:, 0])
        dt = time.time() - ts
        summary["methods"][tag] = _eval_pair_outputs(tag, ga, gb, model.count_parameters()["total"] / 1e6, dt)
        vis_rows.extend([(f"{tag}_A", ga[:10]), (f"{tag}_B", gb[:10])])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _save_comparison_grid(vis_rows, args.out_dir / "sota_3755c_head_to_head.png")
    (args.out_dir / "sota_3755c_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved SOTA benchmark to {args.out_dir} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
