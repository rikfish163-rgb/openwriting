"""Stage 2B Multi-Granularity Continuous Chinese Text-Line + MS-RDFM Trainer & Evaluator.

Trains a single unified spatial-agnostic `InkFlowModel` (initialized from Stage 2A 3,755-char
MS-RDFM weights) jointly across three zero-leakage real human handwriting streams:
  1. Continuous real CASIA-HWDB 2.0 + 2.1 text lines (`64 x 768`, 55% steps) with cross-page
     reference patches (mixing paired HWDB1.1 refs + transcript-free `.dgrl` crops).
  2. Exact content-matched continuous line pairs (`64 x 768`, 20% steps) supervised with
     exact zero-bias `MS-RDFM` (or `fm` control).
  3. Full 3,755-char CASIA-HWDB 1.1 isolated character pairs (`64 x 64`, 25% steps) supervised
     with exact zero-bias `MS-RDFM` (preserves crisp single-glyph fidelity for tables/grids).

Evaluates strictly on unseen `gen_dev` writers with ZERO target-width leakage:
  - Line-level RapidOCR CER (Character Error Rate) & exact-char accuracy vs real GT lines.
  - Line-level Writer-Swap Accuracy (Gate 2) & Post-Affine Swap (Gate 3) via strictly isolated
    `IndependentStyleJudge` mean-pooled across extracted character patches in each line.
  - Style-FID (Frechet distance in isolated Judge embedding space) vs real unseen `gen_dev` lines.
  - Side-by-side visual collages on unseen `gen_dev` lines AND user's verified negative-pair
    real phone photos (`NEW_ruled` vs `OLD_poem`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from openwriting.benchmark import (
    IndependentStyleJudge,
    JudgeConfig,
    canonicalize_affine_for_gate3,
)
from openwriting.data.hwdb_lines import (
    CanonicalLineRenderer,
    HWDBLineDataset,
    HWDBLineStore,
    extract_char_patches_from_line_ink,
)
from openwriting.data.hwdb_pairs import (
    HWDBContentMatchedPairDataset,
    HWDBShardStore,
)
from openwriting.models.inkflow import (
    InkFlowConfig,
    InkFlowModel,
    RDFMConfig,
    compute_pairwise_flow_loss,
    compute_single_flow_loss,
    sample_ink_ode,
)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def _build_line_ocr_fn():
    """Return full-line RapidOCR recognizer callable (returns recognized string)."""
    try:
        from rapidocr_onnxruntime import RapidOCR

        ocr = RapidOCR()
    except Exception:
        return None

    rec_fn = getattr(ocr, "text_rec", None) or getattr(ocr, "text_recognizer", None)

    def _ocr_line(ink_strip: np.ndarray) -> str:
        arr = np.asarray(ink_strip, dtype=np.float32).squeeze()
        # Trim trailing empty paper margin for clean recognizer aspect ratio
        col_max = arr.max(axis=0)
        xs = np.where(col_max > 0.08)[0]
        if xs.size == 0:
            return ""
        x0 = max(0, int(xs[0]) - 8)
        x1 = min(arr.shape[1], int(xs[-1]) + 9)
        crop = arr[:, x0:x1]
        u8 = np.clip((1.0 - np.clip(crop * 1.25, 0.0, 1.0)) * 255.0, 0, 255).astype(np.uint8)
        h, w = u8.shape
        # Pad lightly and resize height to 48px (PaddleOCR rec native height)
        pad = np.full((h + 12, w + 16), 255, dtype=np.uint8)
        pad[6 : 6 + h, 8 : 8 + w] = u8
        new_w = max(48, int(round(pad.shape[1] * (48.0 / float(pad.shape[0])))))
        pil48 = Image.fromarray(pad, mode="L").resize((new_w, 48), Image.Resampling.BICUBIC)
        rgb48 = np.stack([np.asarray(pil48)] * 3, axis=-1)
        if rec_fn is not None:
            res, _ = rec_fn([rgb48])
        else:
            res, _ = ocr(rgb48, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return ""
        return str(res[0][0]).strip()

    return _ocr_line


@torch.no_grad()
def _embed_line_with_judge(
    judge: IndependentStyleJudge,
    line_strip: np.ndarray,
    device: torch.device,
    *,
    post_affine: bool = False,
) -> Optional[np.ndarray]:
    patches = extract_char_patches_from_line_ink(line_strip, patch_size=64, max_patches=12)
    if not patches:
        return None
    if post_affine:
        patches = [canonicalize_affine_for_gate3(p, target_box=44) for p in patches]
    x = torch.from_numpy(np.stack(patches, axis=0)[:, None, :, :]).to(device=device, dtype=torch.float32)
    emb = judge(x).mean(dim=0)
    emb = torch.nn.functional.normalize(emb, dim=-1)
    return emb.cpu().numpy()


def _frechet_distance(embs_real: np.ndarray, embs_gen: np.ndarray) -> float:
    if len(embs_real) < 4 or len(embs_gen) < 4:
        return float("nan")
    mu1 = embs_real.mean(axis=0)
    mu2 = embs_gen.mean(axis=0)
    s1 = np.cov(embs_real, rowvar=False) + np.eye(embs_real.shape[1]) * 1e-5
    s2 = np.cov(embs_gen, rowvar=False) + np.eye(embs_gen.shape[1]) * 1e-5
    diff = mu1 - mu2
    # Symmetric matrix square root via eigendecomposition (zero scipy dependency)
    vals1, vecs1 = np.linalg.eigh(s1)
    s1_half = (vecs1 * np.sqrt(np.clip(vals1, 1e-10, None))) @ vecs1.T
    prod = s1_half @ s2 @ s1_half
    vals_p, _ = np.linalg.eigh(0.5 * (prod + prod.T))
    tr_covmean = float(np.sqrt(np.clip(vals_p, 0.0, None)).sum())
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_covmean)


def _save_line_visual_collage(
    rows: Sequence[Tuple[str, np.ndarray]],
    out_path: Path,
    *,
    display_height: int = 80,
) -> Path:
    if not rows:
        return out_path
    label_w = 210
    pad = 8
    max_w = max(int(round(im.shape[1] * (display_height / max(im.shape[0], 1)))) for _, im in rows)
    canvas = Image.new("RGB", (label_w + max_w + 2 * pad, len(rows) * (display_height + pad) + pad), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    for r_i, (lbl, im) in enumerate(rows):
        y = pad + r_i * (display_height + pad)
        draw.text((8, y + display_height // 2 - 8), lbl[:28], fill=(20, 24, 34))
        arr = np.asarray(im, dtype=np.float32).squeeze()
        vis = np.clip((1.0 - arr) * 255.0, 0, 255).astype(np.uint8)
        w_new = max(16, int(round(arr.shape[1] * (display_height / max(arr.shape[0], 1)))))
        pil = Image.fromarray(vis, mode="L").convert("RGB").resize((w_new, display_height), Image.Resampling.BICUBIC)
        canvas.paste(pil, (label_w + pad, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def train_stage2b_model(
    mode: str,
    line_store: HWDBLineStore,
    char_store: Optional[HWDBShardStore],
    *,
    preset: str = "poc",
    init_ckpt: Optional[Path] = None,
    steps: int = 8000,
    line_batch_size: int = 12,
    pair_line_batch_size: int = 6,
    char_batch_size: int = 24,
    canvas_width: int = 768,
    num_refs: int = 20,
    lr: float = 2e-4,
    origin_prob: float = 0.25,
    lambda_origin: float = 2.0,
    time_shift: float = 2.5,
    use_bf16: bool = True,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
    num_workers: int = 4,
    out_dir: Path = Path("runs/inkflow_stage2b"),
) -> Tuple[InkFlowModel, Dict[str, object]]:
    """Train continuous Chinese text-line InkFlow v2 jointly across line + MS-RDFM streams."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    cfg = (
        InkFlowConfig.tiny()
        if preset == "tiny"
        else InkFlowConfig.full()
        if preset == "full"
        else InkFlowConfig.poc()
    )
    model = InkFlowModel(cfg).to(device)
    loaded_from = None
    if init_ckpt is not None and init_ckpt.exists():
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        model.load_state_dict(sd, strict=True)
        loaded_from = str(init_ckpt)
        print(f"[{mode}] Warm-started from {init_ckpt}", flush=True)

    loss_cfg = RDFMConfig(
        mode=mode,  # type: ignore[arg-type]
        origin_prob=origin_prob,
        lambda_origin=lambda_origin,
        style_cfg_drop_prob=0.10,
        content_cfg_drop_prob=0.10,
        time_shift=time_shift,
    )

    # Stream 1: All real continuous text lines
    ds_single = HWDBLineDataset(
        line_store,
        canvas_width=canvas_width,
        num_refs=num_refs,
        epoch_length=max(steps * line_batch_size, 512),
        paired_mode=False,
        width_jitter=0.06,
        seed=seed,
    )
    loader_single = DataLoader(
        ds_single,
        batch_size=line_batch_size,
        shuffle=False,
        num_workers=num_workers if device.type == "cuda" else 0,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    it_single = iter(loader_single)

    # Stream 2: Paired exact-text continuous lines (when available in store)
    it_pair_line = None
    loader_pair_line = None
    if len(line_store.pairable_texts) >= 2:
        ds_pair_line = HWDBLineDataset(
            line_store,
            canvas_width=canvas_width,
            num_refs=num_refs,
            epoch_length=max(steps * pair_line_batch_size, 256),
            paired_mode=True,
            seed=seed + 17,
        )
        loader_pair_line = DataLoader(
            ds_pair_line,
            batch_size=pair_line_batch_size,
            shuffle=False,
            num_workers=max(0, num_workers // 2) if device.type == "cuda" else 0,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        it_pair_line = iter(loader_pair_line)

    # Stream 3: Full 3,755-char HWDB 1.1 MS-RDFM replay
    it_char = None
    loader_char = None
    if char_store is not None:
        ds_char = HWDBContentMatchedPairDataset(
            char_store,
            num_refs=num_refs,
            epoch_length=max(steps * char_batch_size, 512),
            matched_support_chars=True,
            seed=seed + 31,
        )
        loader_char = DataLoader(
            ds_char,
            batch_size=char_batch_size,
            shuffle=False,
            num_workers=max(0, num_workers // 2) if device.type == "cuda" else 0,
            pin_memory=(device.type == "cuda"),
            drop_last=True,
        )
        it_char = iter(loader_char)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup_steps = min(200, max(10, steps // 15))

    def _lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(warmup_steps, 1))
        prog = float(s - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(max(prog, 0.0), 1.0))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)
    ema_max_decay = 0.996 if steps >= 3000 else 0.99
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 101)

    t0 = time.time()
    history: List[Dict[str, float]] = []
    model.train()

    for step in range(1, steps + 1):
        # Deterministic 20-step schedule:
        #   - 14/20 (70%): full continuous real text lines (HWDB 2.0 + 2.1, exact width-aligned)
        #   -  3/20 (15%): width-compatible paired continuous lines (MS-RDFM / FM)
        #   -  3/20 (15%): full 3,755-char isolated pairs (clean 50px MS-RDFM / FM replay)
        slot = (step - 1) % 20
        if slot in (5, 12, 18) and it_pair_line is not None and loader_pair_line is not None:
            stream = "pair_line"
            try:
                batch = next(it_pair_line)
            except StopIteration:
                it_pair_line = iter(loader_pair_line)
                batch = next(it_pair_line)
        elif slot in (6, 13, 19) and it_char is not None and loader_char is not None:
            stream = "pair_char"
            try:
                batch = next(it_char)
            except StopIteration:
                it_char = iter(loader_char)
                batch = next(it_char)
        else:
            stream = "single_line"
            try:
                batch = next(it_single)
            except StopIteration:
                it_single = iter(loader_single)
                batch = next(it_single)

        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            if stream == "single_line":
                out = compute_single_flow_loss(model, batch_dev, loss_cfg, generator=gen)
            else:
                out = compute_pairwise_flow_loss(model, batch_dev, loss_cfg, generator=gen)

        if scaler.is_enabled():
            scaler.scale(out.total).backward()
            scaler.unscale_(opt)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item())
            scaler.step(opt)
            scaler.update()
        else:
            out.total.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5).item())
            opt.step()
        sched.step()

        decay = min(ema_max_decay, (1.0 + float(step)) / (10.0 + float(step)))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
                else:
                    ema_sd[k].copy_(v)

        if step == 1 or step % max(1, steps // 16) == 0 or step == steps:
            elapsed = time.time() - t0
            rec = dict(out.metrics)
            rec["step"] = float(step)
            rec["grad_norm"] = grad_norm
            rec["sec_per_step"] = elapsed / float(step)
            history.append(rec)
            print(
                f"[stage2b:{mode}|{stream}] step {step}/{steps} | loss={rec['loss_total']:.4f} "
                f"fm={rec['loss_fm']:.4f} diff={rec['loss_diff']:.4f} "
                f"s3={rec.get('diff_cos_s3', 0.0):.3f} ({rec['sec_per_step']:.3f}s/step)",
                flush=True,
            )

    elapsed_total = time.time() - t0
    model.load_state_dict({k: v.to(device=device) for k, v in ema_sd.items()}, strict=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"stage2b_{mode}_ema.pt"
    torch.save(
        {
            "mode": mode,
            "stage": "stage2b_lines",
            "preset": preset,
            "resolution": 64,
            "canvas_width": canvas_width,
            "steps": steps,
            "seed": seed,
            "init_ckpt": loaded_from,
            "params": model.count_parameters(),
            "state_dict": {k: v.cpu() for k, v in ema_sd.items()},
            "loss_cfg": asdict(loss_cfg),
            "elapsed_sec": elapsed_total,
            "history": history,
        },
        ckpt_path,
    )
    return model, {
        "mode": mode,
        "ckpt_path": str(ckpt_path),
        "params": model.count_parameters(),
        "elapsed_sec": elapsed_total,
        "sec_per_step": elapsed_total / float(max(steps, 1)),
    }


@torch.no_grad()
def evaluate_lines_on_dev(
    models: Dict[str, InkFlowModel],
    dev_line_store: HWDBLineStore,
    judge: IndependentStyleJudge,
    *,
    judge_affine: Optional[IndependentStyleJudge] = None,
    num_eval_pairs: int = 48,
    canvas_width: int = 768,
    num_refs: int = 20,
    ode_steps: int = 16,
    time_shift: float = 2.5,
    cfg_scale: float = 3.0,
    content_cfg_scale: float = 1.8,
    device: torch.device = torch.device("cuda"),
    out_dir: Path = Path("runs/inkflow_stage2b"),
    seed: int = 777,
) -> Dict[str, object]:
    """Evaluate continuous text-line synthesis on strictly unseen `gen_dev` writers (ZERO GT width leakage)."""
    rng = np.random.default_rng(seed)
    ocr_fn = _build_line_ocr_fn()
    gate3_judge = judge_affine if judge_affine is not None else judge

    # Build deterministic unseen evaluation pairs (writer A, writer B, text from A's line, real A, real B ref)
    # Note: if dev_line_store has pairable_texts (shared lines), prioritize those first, then fill with
    # unseen writer pairs sharing target text from writer A while holding out real lines of A & B!
    eval_cases: List[Dict[str, object]] = []
    writers_all = list(range(dev_line_store.num_writers))
    if len(writers_all) < 2:
        raise ValueError("Need >= 2 unseen writers in dev_line_store")

    for i in range(num_eval_pairs):
        if i < len(dev_line_store.pairable_texts):
            txt = dev_line_store.pairable_texts[i]
            entries = dev_line_store.by_text[txt]
            by_w: Dict[int, List[int]] = {}
            for w_i, l_i in entries:
                by_w.setdefault(w_i, []).append(l_i)
            ws = sorted(by_w.keys())
            wa, wb = ws[0], ws[1]
            la, lb = by_w[wa][0], by_w[wb][0]
            real_a = dev_line_store.get_line_float(la, pad_to_width=canvas_width)
            real_b = dev_line_store.get_line_float(lb, pad_to_width=canvas_width)
        else:
            wa, wb = rng.choice(writers_all, size=2, replace=False).tolist()
            la = int(rng.choice(dev_line_store.by_writer[wa]))
            lb = int(rng.choice(dev_line_store.by_writer[wb]))
            txt = dev_line_store.texts[la]
            real_a = dev_line_store.get_line_float(la, pad_to_width=canvas_width)
            real_b = dev_line_store.get_line_float(lb, pad_to_width=canvas_width)

        # ZERO GT width leakage: render canonical line strictly from `txt` using neutral default pacing!
        canon = dev_line_store.line_renderer.render(txt, canvas_width=canvas_width, target_ink_width=None)
        ra_i, ra_c, ra_hc = dev_line_store.sample_cross_page_refs(
            wa, int(dev_line_store.page_idx[la]), num_refs, rng, exclude_text=txt, use_hwdb11_prob=0.5
        )
        rb_i, rb_c, rb_hc = dev_line_store.sample_cross_page_refs(
            wb, int(dev_line_store.page_idx[lb]), num_refs, rng, exclude_text=txt, use_hwdb11_prob=0.5
        )
        eval_cases.append(
            {
                "text": txt,
                "wa": dev_line_store.writers[wa],
                "wb": dev_line_store.writers[wb],
                "real_a": real_a,
                "real_b": real_b,
                "canon": canon,
                "ra_i": ra_i,
                "ra_c": ra_c,
                "ra_hc": ra_hc,
                "rb_i": rb_i,
                "rb_c": rb_c,
                "rb_hc": rb_hc,
            }
        )

    # Precompute real GT OCR CER + real writer embeddings (for swap & Style-FID)
    real_cer_num = 0
    real_cer_den = 0
    real_embs_a: List[Optional[np.ndarray]] = []
    real_embs_b: List[Optional[np.ndarray]] = []
    real_embs_a_aff: List[Optional[np.ndarray]] = []
    real_embs_b_aff: List[Optional[np.ndarray]] = []
    for c in eval_cases:
        txt = str(c["text"])
        ra = c["real_a"]
        rb = c["real_b"]
        if ocr_fn is not None:
            pred = ocr_fn(ra)  # type: ignore[arg-type]
            real_cer_num += _levenshtein(pred, txt)
            real_cer_den += max(len(txt), 1)
        real_embs_a.append(_embed_line_with_judge(judge, ra, device, post_affine=False))  # type: ignore[arg-type]
        real_embs_b.append(_embed_line_with_judge(judge, rb, device, post_affine=False))  # type: ignore[arg-type]
        real_embs_a_aff.append(_embed_line_with_judge(gate3_judge, ra, device, post_affine=True))  # type: ignore[arg-type]
        real_embs_b_aff.append(_embed_line_with_judge(gate3_judge, rb, device, post_affine=True))  # type: ignore[arg-type]

    real_emb_mat = np.stack([e for e in (real_embs_a + real_embs_b) if e is not None], axis=0)
    results: Dict[str, object] = {
        "num_eval_pairs": len(eval_cases),
        "real_gt_line_cer": float(real_cer_num) / float(max(real_cer_den, 1)) if ocr_fn is not None else None,
    }

    t_can = torch.from_numpy(np.stack([c["canon"] for c in eval_cases], axis=0)[:, None, :, :]).to(device)
    gen_n = torch.Generator(device=device)
    gen_n.manual_seed(seed + 555)
    shared_noise = torch.randn(t_can.shape, device=device, dtype=t_can.dtype, generator=gen_n)

    vis_rows: List[Tuple[str, np.ndarray]] = []
    for k in range(min(4, len(eval_cases))):
        vis_rows.append((f"Line{k}_Canon", eval_cases[k]["canon"]))  # type: ignore[arg-type]
        vis_rows.append((f"Line{k}_RealA({eval_cases[k]['wa']})", eval_cases[k]["real_a"]))  # type: ignore[arg-type]
        vis_rows.append((f"Line{k}_RealB({eval_cases[k]['wb']})", eval_cases[k]["real_b"]))  # type: ignore[arg-type]

    for m_name, mdl in models.items():
        mdl.eval()
        ga_list: List[np.ndarray] = []
        gb_list: List[np.ndarray] = []
        bs = 8
        for i in range(0, len(eval_cases), bs):
            j = min(len(eval_cases), i + bs)
            ra_i = torch.from_numpy(np.stack([c["ra_i"] for c in eval_cases[i:j]], axis=0)).to(device)
            ra_c = torch.from_numpy(np.stack([c["ra_c"] for c in eval_cases[i:j]], axis=0)).to(device)
            ra_hc = torch.from_numpy(np.stack([c["ra_hc"] for c in eval_cases[i:j]], axis=0)).to(device)
            rb_i = torch.from_numpy(np.stack([c["rb_i"] for c in eval_cases[i:j]], axis=0)).to(device)
            rb_c = torch.from_numpy(np.stack([c["rb_c"] for c in eval_cases[i:j]], axis=0)).to(device)
            rb_hc = torch.from_numpy(np.stack([c["rb_hc"] for c in eval_cases[i:j]], axis=0)).to(device)

            sta, sga = mdl.encode_style(ra_i, ra_c, has_canon=ra_hc)
            stb, sgb = mdl.encode_style(rb_i, rb_c, has_canon=rb_hc)
            ya = sample_ink_ode(
                mdl,
                t_can[i:j],
                sta,
                sga,
                steps=ode_steps,
                time_shift=time_shift,
                cfg_scale=cfg_scale,
                content_cfg_scale=content_cfg_scale,
                noise=shared_noise[i:j],
            )
            yb = sample_ink_ode(
                mdl,
                t_can[i:j],
                stb,
                sgb,
                steps=ode_steps,
                time_shift=time_shift,
                cfg_scale=cfg_scale,
                content_cfg_scale=content_cfg_scale,
                noise=shared_noise[i:j],
            )
            ga_list.extend(ya.cpu().numpy()[:, 0])
            gb_list.extend(yb.cpu().numpy()[:, 0])

        cer_num = 0
        cer_den = 0
        g2_wins: List[float] = []
        g2_margins: List[float] = []
        g3_wins: List[float] = []
        g3_margins: List[float] = []
        gen_embs_all: List[np.ndarray] = []

        for idx, c in enumerate(eval_cases):
            txt = str(c["text"])
            if ocr_fn is not None:
                for g_im in (ga_list[idx], gb_list[idx]):
                    pred = ocr_fn(g_im)
                    cer_num += _levenshtein(pred, txt)
                    cer_den += max(len(txt), 1)

            ea = _embed_line_with_judge(judge, ga_list[idx], device, post_affine=False)
            eb = _embed_line_with_judge(judge, gb_list[idx], device, post_affine=False)
            if ea is not None:
                gen_embs_all.append(ea)
            if eb is not None:
                gen_embs_all.append(eb)
            if ea is not None and eb is not None:
                ra_e = real_embs_a[idx]
                rb_e = real_embs_b[idx]
                if ra_e is not None:
                    m_a = float(np.dot(ra_e, ea) - np.dot(ra_e, eb))
                    g2_wins.append(1.0 if m_a > 0.0 else 0.0)
                    g2_margins.append(m_a)
                if rb_e is not None:
                    m_b = float(np.dot(rb_e, eb) - np.dot(rb_e, ea))
                    g2_wins.append(1.0 if m_b > 0.0 else 0.0)
                    g2_margins.append(m_b)

            ea_f = _embed_line_with_judge(gate3_judge, ga_list[idx], device, post_affine=True)
            eb_f = _embed_line_with_judge(gate3_judge, gb_list[idx], device, post_affine=True)
            if ea_f is not None and eb_f is not None:
                ra_f = real_embs_a_aff[idx]
                rb_f = real_embs_b_aff[idx]
                if ra_f is not None:
                    m_af = float(np.dot(ra_f, ea_f) - np.dot(ra_f, eb_f))
                    g3_wins.append(1.0 if m_af > 0.0 else 0.0)
                    g3_margins.append(m_af)
                if rb_f is not None:
                    m_bf = float(np.dot(rb_f, eb_f) - np.dot(rb_f, ea_f))
                    g3_wins.append(1.0 if m_bf > 0.0 else 0.0)
                    g3_margins.append(m_bf)

        gen_emb_mat = np.stack(gen_embs_all, axis=0) if gen_embs_all else np.zeros((0, real_emb_mat.shape[1]))
        results[m_name] = {
            "line_cer": float(cer_num) / float(max(cer_den, 1)) if ocr_fn is not None else None,
            "line_char_acc": 1.0 - float(cer_num) / float(max(cer_den, 1)) if ocr_fn is not None else None,
            "line_gate2_swap_win_rate": float(np.mean(g2_wins)) if g2_wins else 0.0,
            "line_gate2_margin": float(np.mean(g2_margins)) if g2_margins else 0.0,
            "line_gate3_post_affine_win_rate": float(np.mean(g3_wins)) if g3_wins else 0.0,
            "line_gate3_margin": float(np.mean(g3_margins)) if g3_margins else 0.0,
            "line_style_fid": _frechet_distance(real_emb_mat, gen_emb_mat),
            "n_swap_evals": len(g2_wins),
        }

        for k in range(min(4, len(eval_cases))):
            vis_rows.append((f"Line{k}_{m_name}_A", ga_list[k]))
            vis_rows.append((f"Line{k}_{m_name}_B", gb_list[k]))

    collage_path = _save_line_visual_collage(vis_rows, out_dir / "stage2b_lines_visual.png")
    results["visual_collage"] = str(collage_path)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line-train-shard", type=Path, required=True)
    ap.add_argument("--line-dev-shard", type=Path, required=True)
    ap.add_argument("--char-train-shard", type=Path, default=None)
    ap.add_argument("--char-dev-shard", type=Path, default=None)
    ap.add_argument("--judge-ckpt", type=Path, required=True)
    ap.add_argument("--judge-affine-ckpt", type=Path, default=None)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--modes", nargs="+", default=["ms_rdfm"])
    ap.add_argument("--preset", choices=("tiny", "poc", "full"), default="poc")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--line-batch-size", type=int, default=12)
    ap.add_argument("--pair-line-batch-size", type=int, default=6)
    ap.add_argument("--char-batch-size", type=int, default=24)
    ap.add_argument("--canvas-width", type=int, default=768)
    ap.add_argument("--num-refs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--origin-prob", type=float, default=0.125)
    ap.add_argument("--lambda-origin", type=float, default=1.5)
    ap.add_argument("--time-shift", type=float, default=2.5)
    ap.add_argument("--cfg-scale", type=float, default=2.8)
    ap.add_argument("--content-cfg-scale", type=float, default=1.6)
    ap.add_argument("--ode-steps", type=int, default=16)
    ap.add_argument("--num-eval-pairs", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/inkflow_stage2b"))
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    char_train = HWDBShardStore(args.char_train_shard) if args.char_train_shard is not None else None
    char_dev = HWDBShardStore(args.char_dev_shard) if args.char_dev_shard is not None else None
    line_train = HWDBLineStore(args.line_train_shard, hwdb11_store=char_train)
    line_dev = HWDBLineStore(args.line_dev_shard, hwdb11_store=char_dev)

    # Hard zero-leakage assertion between train and dev writers!
    overlap = set(line_train.writers) & set(line_dev.writers)
    if overlap:
        raise ValueError(f"Writer leakage between line_train and line_dev: {sorted(overlap)[:5]}")

    j_ck = torch.load(args.judge_ckpt, map_location="cpu", weights_only=False)
    judge = IndependentStyleJudge(JudgeConfig(**j_ck["config"])).to(device)
    judge.load_state_dict(j_ck["state_dict"], strict=True)
    judge.eval()

    judge_aff = None
    if args.judge_affine_ckpt is not None and args.judge_affine_ckpt.exists():
        ja_ck = torch.load(args.judge_affine_ckpt, map_location="cpu", weights_only=False)
        judge_aff = IndependentStyleJudge(JudgeConfig(**ja_ck["config"])).to(device)
        judge_aff.load_state_dict(ja_ck["state_dict"], strict=True)
        judge_aff.eval()

    models: Dict[str, InkFlowModel] = {}
    train_summaries: Dict[str, object] = {}
    for mode in args.modes:
        mdl, summ = train_stage2b_model(
            mode,
            line_train,
            char_train,
            preset=args.preset,
            init_ckpt=args.init_ckpt,
            steps=args.steps,
            line_batch_size=args.line_batch_size,
            pair_line_batch_size=args.pair_line_batch_size,
            char_batch_size=args.char_batch_size,
            canvas_width=args.canvas_width,
            num_refs=args.num_refs,
            lr=args.lr,
            origin_prob=args.origin_prob,
            lambda_origin=args.lambda_origin,
            time_shift=args.time_shift,
            seed=args.seed,
            device=device,
            num_workers=args.num_workers,
            out_dir=args.out_dir,
        )
        models[mode] = mdl
        train_summaries[mode] = summ

    eval_res = evaluate_lines_on_dev(
        models,
        line_dev,
        judge,
        judge_affine=judge_aff,
        num_eval_pairs=args.num_eval_pairs,
        canvas_width=args.canvas_width,
        num_refs=args.num_refs,
        ode_steps=args.ode_steps,
        time_shift=args.time_shift,
        cfg_scale=args.cfg_scale,
        content_cfg_scale=args.content_cfg_scale,
        device=device,
        out_dir=args.out_dir,
        seed=args.seed + 777,
    )

    summary = {
        "train_summaries": train_summaries,
        "eval_lines_dev": eval_res,
    }
    out_json = args.out_dir / "stage2b_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Stage 2B summary saved to {out_json}", flush=True)
    print(json.dumps(eval_res, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
