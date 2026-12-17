"""Stage 2B-50px: Scale-Matched Continuous Chinese Phrase/Short-Line Trainer (64x512, ~48px/char).

Fixes the two physical root causes identified in full-line 64x768 experiments:
  1. Preserves FULL ~46-50px character height/width (EXACT 1:1 scale with our 83.6% HCCR Stage 2A
     `ms_rdfm` checkpoint — zero 4x pixel shrinkage!).
  2. Eliminates 40-80px long-line cumulative drift by operating on 4-11 character continuous
     phrases (`64 x 512`) combining:
       - Stream A (45%): Real `CASIA-HWDB 2.0/2.1` short continuous lines (`2 <= len <= 12`,
         1,237 real handwritten lines including real punctuation, digits, Latin, and cursive
         ligatures!), aspect-preserved cleanly at `~48px/char` inside `64 x 512`.
       - Stream B (35%): Real `CASIA-HWDB 1.1` content-matched 4-8 character writer-coherent
         continuous strips (paired `(writer_a, writer_b)` writing the EXACT SAME 4-8 char phrase
         with real writer aspect ratio, tight inter-char proximity, and gentle baseline wave,
         supervised with unbiased Light-Origin `MS-RDFM`!).
       - Stream C (20%): Single-char `64x64` `CASIA-HWDB 1.1` 3,755-char `MS-RDFM` replay.

At inference time, arbitrary long lines (e.g. 24 chars on A4 paper) split cleanly into <= 10-char
phrase chunks synthesized at full 50px crispness with zero drift!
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
from torch.utils.data import DataLoader, Dataset

from openwriting.benchmark import IndependentStyleJudge, JudgeConfig
from openwriting.data.hwdb_lines import (
    CanonicalLineRenderer,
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
from scripts.run_inkflow_stage2 import (
    _build_line_ocr_fn,
    _embed_line_with_judge,
    _frechet_distance,
    _levenshtein,
    _save_line_visual_collage,
)


def _rescale_short_line_to_50px(strip: np.ndarray, *, canvas_w: int = 512, x_margin: int = 12) -> Tuple[np.ndarray, int]:
    """Place a short real HWDB 2.x strip (`64 x w`) into `64 x canvas_w` preserving ~46-50px scale."""
    ys, xs = np.where(strip > 0.05)
    if ys.size == 0 or xs.size == 0:
        return np.zeros((64, canvas_w), dtype=np.float32), 32
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = strip[y0:y1, x0:x1]
    ch, cw = crop.shape
    avail_w = canvas_w - 2 * x_margin
    # Target crisp 48px vertical span (clamped only if wider than 488px)
    scale = min(48.0 / max(float(ch), 22.0), float(avail_w) / float(max(cw, 1)))
    nh = max(12, min(60, int(round(ch * scale))))
    nw = max(12, min(avail_w, int(round(cw * scale))))
    pil = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8), mode="L")
    res = np.asarray(pil.resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    res[res < 0.02] = 0.0
    out = np.zeros((64, canvas_w), dtype=np.float32)
    oy = (64 - nh) // 2
    out[oy : oy + nh, x_margin : x_margin + nw] = res
    return out, nw


class RealShortLineDataset(Dataset):
    """Real CASIA-HWDB 2.0/2.1 short lines (`2 <= len <= max_chars`) at crisp ~48px/char in `64x512`."""

    def __init__(
        self,
        store: HWDBLineStore,
        *,
        canvas_width: int = 512,
        max_chars: int = 12,
        num_refs: int = 20,
        epoch_length: int = 16000,
        seed: int = 42,
    ) -> None:
        self.store = store
        self.canvas_width = int(canvas_width)
        self.num_refs = int(num_refs)
        self.epoch_length = int(epoch_length)
        self.seed = int(seed)
        self._cnt = 0
        self.renderer = CanonicalLineRenderer(canvas_height=64, font_size=44, default_pacing=0.92)
        self.valid_indices = [
            i for i, t in enumerate(store.texts) if 2 <= len(t.strip()) <= max_chars
        ]
        if not self.valid_indices:
            raise ValueError(f"No lines with len <= {max_chars} in {store.path}")

    def __len__(self) -> int:
        return self.epoch_length

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        self._cnt += 1
        rng = np.random.default_rng(self.seed + index * 1009 + self._cnt * 104729)
        l_idx = int(self.valid_indices[int(rng.integers(0, len(self.valid_indices)))])
        w_idx = int(self.store.writer_idx[l_idx])
        p_idx = int(self.store.page_idx[l_idx])
        txt = self.store.texts[l_idx].strip()

        raw_strip = self.store.get_line_float(l_idx)
        img, ink_w = _rescale_short_line_to_50px(raw_strip, canvas_w=self.canvas_width)
        jit_w = max(20, int(round(ink_w * float(rng.uniform(0.95, 1.05)))))
        canon = self.renderer.render(txt, canvas_width=self.canvas_width, target_ink_width=jit_w)
        r_i, r_c, r_hc = self.store.sample_cross_page_refs(w_idx, p_idx, self.num_refs, rng, exclude_text=txt)
        return {
            "target": torch.from_numpy(img[None, :, :]),
            "target_canon": torch.from_numpy(canon[None, :, :]),
            "ref_imgs": torch.from_numpy(r_i),
            "ref_canons": torch.from_numpy(r_c),
            "ref_has_canon": torch.from_numpy(r_hc),
        }


class WriterMatchedPhrasePairDataset(Dataset):
    """Exact content-matched 4-8 char continuous phrase pairs (`64x512`) from real HWDB 1.1 writers."""

    def __init__(
        self,
        store: HWDBShardStore,
        *,
        canvas_width: int = 512,
        min_len: int = 4,
        max_len: int = 8,
        num_refs: int = 20,
        epoch_length: int = 16000,
        seed: int = 101,
    ) -> None:
        self.store = store
        self.canvas_width = int(canvas_width)
        self.min_len = int(min_len)
        self.max_len = int(max_len)
        self.num_refs = int(num_refs)
        self.epoch_length = int(epoch_length)
        self.seed = int(seed)
        self._cnt = 0
        # Build fast per-writer char sets
        self.writer_chars = [set(int(store.char_idx[i]) for i in store.by_writer[w]) for w in range(store.num_writers)]

    def __len__(self) -> int:
        return self.epoch_length

    def _compose_strip(
        self,
        glyphs: Sequence[np.ndarray],
        canons: Sequence[np.ndarray],
        rng: np.random.Generator,
        *,
        pitch_px: int,
        wave_amp: float,
        wave_phase: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        img_out = np.zeros((64, self.canvas_width), dtype=np.float32)
        can_out = np.zeros((64, self.canvas_width), dtype=np.float32)
        x_cur = 12
        for k, (g, c) in enumerate(zip(glyphs, canons)):
            if x_cur + 56 > self.canvas_width - 8:
                break
            # Tight crop glyph horizontally? Keep full 56px centered slot with natural vertical wave
            dy = int(round(wave_amp * np.sin(wave_phase + k * 0.75) + rng.uniform(-1.2, 1.2)))
            # Place into 64x56 centered window (preserving 100% of 50px char scale!)
            g_crop = g[:, 4:60]
            c_crop = c[:, 4:60]
            for dst, src in ((img_out, g_crop), (can_out, c_crop)):
                y_src0 = max(0, -dy)
                y_dst0 = max(0, dy)
                h_cp = 64 - abs(dy)
                dst[y_dst0 : y_dst0 + h_cp, x_cur : x_cur + 56] = np.maximum(
                    dst[y_dst0 : y_dst0 + h_cp, x_cur : x_cur + 56],
                    src[y_src0 : y_src0 + h_cp, :],
                )
            x_cur += pitch_px + int(rng.integers(-2, 3))
        return img_out, can_out

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        self._cnt += 1
        rng = np.random.default_rng(self.seed + index * 1009 + self._cnt * 104729)
        wa, wb = rng.choice(self.store.num_writers, size=2, replace=False).tolist()
        shared = list(self.writer_chars[wa] & self.writer_chars[wb])
        n_ch = int(rng.integers(self.min_len, self.max_len + 1))
        chosen_cs = rng.choice(shared, size=min(n_ch, len(shared)), replace=False).tolist()

        ga = [self.store.get_image_float(self.store.by_wc[(wa, c)]) for c in chosen_cs]
        gb = [self.store.get_image_float(self.store.by_wc[(wb, c)]) for c in chosen_cs]
        cans = [self.store.canonical_glyphs[c] for c in chosen_cs]

        pitch = int(rng.integers(50, 58))
        # Compose shared canonical strip ONCE (exact symmetric target_canon for A and B!)
        can_strip = np.zeros((64, self.canvas_width), dtype=np.float32)
        img_a = np.zeros((64, self.canvas_width), dtype=np.float32)
        img_b = np.zeros((64, self.canvas_width), dtype=np.float32)
        x_cur = 12
        phase_a, phase_b = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        for k, (a_g, b_g, c_g) in enumerate(zip(ga, gb, cans)):
            if x_cur + 56 > self.canvas_width - 8:
                break
            can_strip[:, x_cur : x_cur + 56] = np.maximum(can_strip[:, x_cur : x_cur + 56], c_g[:, 4:60])
            for dst, src, ph in ((img_a, a_g[:, 4:60], phase_a), (img_b, b_g[:, 4:60], phase_b)):
                dy = int(round(2.0 * np.sin(ph + k * 0.8)))
                ys0, yd0, h_cp = max(0, -dy), max(0, dy), 64 - abs(dy)
                dst[yd0 : yd0 + h_cp, x_cur : x_cur + 56] = np.maximum(
                    dst[yd0 : yd0 + h_cp, x_cur : x_cur + 56], src[ys0 : ys0 + h_cp, :]
                )
            x_cur += pitch

        # Disjoint support sets excluding ALL phrase chars
        excl = set(chosen_cs)
        pool_a = [i for i in self.store.by_writer[wa] if int(self.store.char_idx[i]) not in excl]
        pool_b = [i for i in self.store.by_writer[wb] if int(self.store.char_idx[i]) not in excl]
        ca = rng.choice(pool_a, size=self.num_refs, replace=(len(pool_a) < self.num_refs))
        cb = rng.choice(pool_b, size=self.num_refs, replace=(len(pool_b) < self.num_refs))
        ra_i = np.stack([self.store.get_image_float(int(i)) for i in ca], axis=0)[:, None, :, :]
        ra_c = np.stack([self.store.canonical_glyphs[int(self.store.char_idx[int(i)])] for i in ca], axis=0)[:, None, :, :]
        rb_i = np.stack([self.store.get_image_float(int(i)) for i in cb], axis=0)[:, None, :, :]
        rb_c = np.stack([self.store.canonical_glyphs[int(self.store.char_idx[int(i)])] for i in cb], axis=0)[:, None, :, :]

        return {
            "target_a": torch.from_numpy(img_a[None, :, :]),
            "target_b": torch.from_numpy(img_b[None, :, :]),
            "target_canon": torch.from_numpy(can_strip[None, :, :]),
            "ref_a_imgs": torch.from_numpy(ra_i),
            "ref_a_canons": torch.from_numpy(ra_c),
            "ref_b_imgs": torch.from_numpy(rb_i),
            "ref_b_canons": torch.from_numpy(rb_c),
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line-train-shard", type=Path, required=True)
    ap.add_argument("--line-dev-shard", type=Path, required=True)
    ap.add_argument("--char-train-shard", type=Path, required=True)
    ap.add_argument("--char-dev-shard", type=Path, required=True)
    ap.add_argument("--judge-ckpt", type=Path, required=True)
    ap.add_argument("--judge-affine-ckpt", type=Path, required=True)
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--user-new-photo", type=Path, default=None)
    ap.add_argument("--user-old-photo", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    char_train = HWDBShardStore(args.char_train_shard)
    char_dev = HWDBShardStore(args.char_dev_shard)
    line_train = HWDBLineStore(args.line_train_shard, hwdb11_store=char_train)
    line_dev = HWDBLineStore(args.line_dev_shard, hwdb11_store=char_dev)

    ck = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model = InkFlowModel(InkFlowConfig.poc()).to(device)
    model.load_state_dict(ck.get("state_dict", ck), strict=True)
    print(f"[50px phrases] Warm-started from {args.init_ckpt}", flush=True)

    loss_cfg = RDFMConfig(mode="ms_rdfm", origin_prob=0.125, lambda_origin=1.5, time_shift=2.5)
    ds_short = RealShortLineDataset(line_train, canvas_width=512, max_chars=12, epoch_length=args.steps * 12, seed=args.seed)
    ds_phrase = WriterMatchedPhrasePairDataset(char_train, canvas_width=512, min_len=4, max_len=8, epoch_length=args.steps * 8, seed=args.seed + 19)
    ds_char = HWDBContentMatchedPairDataset(char_train, num_refs=20, epoch_length=args.steps * 24, seed=args.seed + 37)

    ld_short = DataLoader(ds_short, batch_size=12, num_workers=4, pin_memory=True, drop_last=True)
    ld_phrase = DataLoader(ds_phrase, batch_size=8, num_workers=2, pin_memory=True, drop_last=True)
    ld_char = DataLoader(ds_char, batch_size=24, num_workers=2, pin_memory=True, drop_last=True)
    it_s, it_p, it_c = iter(ld_short), iter(ld_phrase), iter(ld_char)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    warmup = min(150, max(10, args.steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: float(s + 1) / warmup if s < warmup else 0.08 + 0.92 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, (s - warmup) / max(1, args.steps - warmup))))),
    )
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 101)

    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        slot = (step - 1) % 20
        if slot in (0, 2, 4, 6, 8, 10, 12, 14, 16):  # 45% real HWDB 2.x short lines (punct/digits/cursive!)
            stream = "hwdb2_short"
            try:
                batch = next(it_s)
            except StopIteration:
                it_s = iter(ld_short); batch = next(it_s)
        elif slot in (1, 3, 5, 9, 11, 15, 17):  # 35% paired 4-8 char real HWDB1.1 phrase MS-RDFM
            stream = "pair_phrase"
            try:
                batch = next(it_p)
            except StopIteration:
                it_p = iter(ld_phrase); batch = next(it_p)
        else:  # 20% single-char 3,755c MS-RDFM replay
            stream = "pair_char"
            try:
                batch = next(it_c)
            except StopIteration:
                it_c = iter(ld_char); batch = next(it_c)

        bdev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if stream == "hwdb2_short":
                out = compute_single_flow_loss(model, bdev, loss_cfg, generator=gen)
            else:
                out = compute_pairwise_flow_loss(model, bdev, loss_cfg, generator=gen)
        out.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        decay = min(0.996, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
                else:
                    ema_sd[k].copy_(v)

        if step == 1 or step % max(1, args.steps // 16) == 0 or step == args.steps:
            dt = (time.time() - t0) / step
            print(f"[50px|{stream}] step {step}/{args.steps} | loss={out.metrics['loss_total']:.4f} fm={out.metrics['loss_fm']:.4f} ({dt:.3f}s/step)", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in ema_sd.items()}, strict=True)
    model.eval()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_out = args.out_dir / "stage2b_50px_ms_rdfm_ema.pt"
    torch.save(
        {
            "mode": "ms_rdfm",
            "stage": "stage2b_50px_lines",
            "preset": "poc",
            "resolution": 64,
            "canvas_width": 512,
            "max_line_chars": 11,
            "line_font_size": 44,
            "line_default_pacing": 0.92,
            "steps": args.steps,
            "seed": args.seed,
            "params": model.count_parameters(),
            "state_dict": {k: v.cpu() for k, v in ema_sd.items()},
            "loss_cfg": asdict(loss_cfg),
            "elapsed_sec": time.time() - t0,
        },
        ckpt_out,
    )

    # Evaluate on strictly unseen `gen_dev_lines_64.npz` short lines (`3 <= len <= 11`, ZERO GT width leakage!)
    j_ck = torch.load(args.judge_ckpt, map_location="cpu", weights_only=False)
    judge = IndependentStyleJudge(JudgeConfig(**j_ck["config"])).to(device)
    judge.load_state_dict(j_ck["state_dict"], strict=True); judge.eval()

    ja_ck = torch.load(args.judge_affine_ckpt, map_location="cpu", weights_only=False)
    judge_aff = IndependentStyleJudge(JudgeConfig(**ja_ck["config"])).to(device)
    judge_aff.load_state_dict(ja_ck["state_dict"], strict=True); judge_aff.eval()

    ocr_fn = _build_line_ocr_fn()
    renderer_eval = CanonicalLineRenderer(canvas_height=64, font_size=44, default_pacing=0.92)
    dev_short_ids = [i for i, t in enumerate(line_dev.texts) if 3 <= len(t.strip()) <= 11]
    rng_e = np.random.default_rng(777)
    n_eval = min(48, len(dev_short_ids))
    picked = rng_e.choice(dev_short_ids, size=n_eval, replace=False).tolist()

    real_cer_n = real_cer_d = gen_cer_n = gen_cer_d = 0
    g2_wins, g3_wins = [], []
    real_embs, gen_embs = [], []
    vis_rows: List[Tuple[str, np.ndarray]] = []
    gen_n = torch.Generator(device=device); gen_n.manual_seed(999)

    for idx_e, la in enumerate(picked):
        wa = int(line_dev.writer_idx[la])
        other_ws = [w for w in range(line_dev.num_writers) if w != wa and line_dev.by_writer.get(w)]
        wb = int(rng_e.choice(other_ws))
        lb = int(rng_e.choice(line_dev.by_writer[wb]))
        txt = line_dev.texts[la].strip()

        real_a, _ = _rescale_short_line_to_50px(line_dev.get_line_float(la), canvas_w=512)
        real_b, _ = _rescale_short_line_to_50px(line_dev.get_line_float(lb), canvas_w=512)
        canon = renderer_eval.render(txt, canvas_width=512, target_ink_width=None)

        ra_i, ra_c, ra_hc = line_dev.sample_cross_page_refs(wa, int(line_dev.page_idx[la]), 20, rng_e, exclude_text=txt)
        rb_i, rb_c, rb_hc = line_dev.sample_cross_page_refs(wb, int(line_dev.page_idx[lb]), 20, rng_e, exclude_text=txt)

        t_c = torch.from_numpy(canon[None, None, :, :]).to(device)
        noise = torch.randn(t_c.shape, device=device, generator=gen_n)
        sta, sga = model.encode_style(torch.from_numpy(ra_i[None]).to(device), torch.from_numpy(ra_c[None]).to(device), has_canon=torch.from_numpy(ra_hc[None]).to(device))
        stb, sgb = model.encode_style(torch.from_numpy(rb_i[None]).to(device), torch.from_numpy(rb_c[None]).to(device), has_canon=torch.from_numpy(rb_hc[None]).to(device))
        ya = sample_ink_ode(model, t_c, sta, sga, steps=16, time_shift=2.5, cfg_scale=2.2, content_cfg_scale=2.0, noise=noise)[0, 0].cpu().numpy()
        yb = sample_ink_ode(model, t_c, stb, sgb, steps=16, time_shift=2.5, cfg_scale=2.2, content_cfg_scale=2.0, noise=noise)[0, 0].cpu().numpy()

        if ocr_fn is not None:
            real_cer_n += _levenshtein(ocr_fn(real_a), txt); real_cer_d += len(txt)
            gen_cer_n += _levenshtein(ocr_fn(ya), txt) + _levenshtein(ocr_fn(yb), txt); gen_cer_d += 2 * len(txt)

        era = _embed_line_with_judge(judge, real_a, device, post_affine=False)
        erb = _embed_line_with_judge(judge, real_b, device, post_affine=False)
        ega = _embed_line_with_judge(judge, ya, device, post_affine=False)
        egb = _embed_line_with_judge(judge, yb, device, post_affine=False)
        if era is not None: real_embs.append(era)
        if ega is not None: gen_embs.append(ega)
        if ega is not None and egb is not None:
            if era is not None: g2_wins.append(1.0 if float(np.dot(era, ega)) > float(np.dot(era, egb)) else 0.0)
            if erb is not None: g2_wins.append(1.0 if float(np.dot(erb, egb)) > float(np.dot(erb, ega)) else 0.0)

        era_f = _embed_line_with_judge(judge_aff, real_a, device, post_affine=True)
        erb_f = _embed_line_with_judge(judge_aff, real_b, device, post_affine=True)
        ega_f = _embed_line_with_judge(judge_aff, ya, device, post_affine=True)
        egb_f = _embed_line_with_judge(judge_aff, yb, device, post_affine=True)
        if ega_f is not None and egb_f is not None:
            if era_f is not None: g3_wins.append(1.0 if float(np.dot(era_f, ega_f)) > float(np.dot(era_f, egb_f)) else 0.0)
            if erb_f is not None: g3_wins.append(1.0 if float(np.dot(erb_f, egb_f)) > float(np.dot(erb_f, ega_f)) else 0.0)

        if idx_e < 6:
            vis_rows.append((f"P{idx_e}_Canon", canon))
            vis_rows.append((f"P{idx_e}_RealA({line_dev.writers[wa]})", real_a))
            vis_rows.append((f"P{idx_e}_GenA", ya))
            vis_rows.append((f"P{idx_e}_GenB", yb))

    _save_line_visual_collage(vis_rows, args.out_dir / "stage2b_50px_visual.png")

    user_phrase_cer = None
    if args.user_new_photo and args.user_old_photo and args.user_new_photo.exists() and args.user_old_photo.exists():
        from openwriting.models.inkflow.inference import InkFlowSynthesizer

        synth = InkFlowSynthesizer(
            model,
            device=device,
            resolution=64,
            time_shift=2.5,
            supports_lines=True,
            line_font_size=44,
            line_default_pacing=0.92,
            max_line_chars=11,
        )
        img_new = np.asarray(Image.open(args.user_new_photo).convert("RGB"))
        img_old = np.asarray(Image.open(args.user_old_photo).convert("RGB"))
        st_new, _ = synth.enroll_images([img_new], max_patches=24, use_ocr=True, display_name="NEW_ruled")
        st_old, _ = synth.enroll_images([img_old], max_patches=24, use_ocr=True, display_name="OLD_poem")
        test_phrases = [
            "实体经济是一国经济",
            "飞流直下三千尺，",
            "物理实验报告数据：",
            "胡世豪牛逼，制造业",
        ]
        u_rows: List[Tuple[str, np.ndarray]] = []
        u_cer_n = u_cer_d = 0
        for p_idx, p_txt in enumerate(test_phrases):
            can_p = renderer_eval.render(p_txt, canvas_width=512, target_ink_width=None)
            gen_new = synth.synthesize_lines_batch([p_txt], st_new, ode_steps=16, cfg_scale=2.2, content_cfg_scale=2.0, seed=100 + p_idx)[0]
            gen_old = synth.synthesize_lines_batch([p_txt], st_old, ode_steps=16, cfg_scale=2.2, content_cfg_scale=2.0, seed=100 + p_idx)[0]
            # Pad to 512 for visual collage
            def _pad512(a: np.ndarray) -> np.ndarray:
                out = np.zeros((64, 512), dtype=np.float32)
                w = min(512, a.shape[1])
                out[:, :w] = a[:, :w]
                return out
            u_rows.append((f"U{p_idx}_Canon", can_p))
            u_rows.append((f"U{p_idx}_NEW_ruled", _pad512(gen_new)))
            u_rows.append((f"U{p_idx}_OLD_poem", _pad512(gen_old)))
            if ocr_fn is not None:
                u_cer_n += _levenshtein(ocr_fn(gen_new), p_txt) + _levenshtein(ocr_fn(gen_old), p_txt)
                u_cer_d += 2 * len(p_txt)
        _save_line_visual_collage(u_rows, args.out_dir / "stage2b_50px_user_phrases.png")
        if u_cer_d > 0:
            user_phrase_cer = round(u_cer_n / u_cer_d, 4)

    summary = {
        "ckpt_path": str(ckpt_out),
        "n_eval_lines": n_eval,
        "real_gt_short_line_cer": round(real_cer_n / max(real_cer_d, 1), 4),
        "gen_short_line_cer": round(gen_cer_n / max(gen_cer_d, 1), 4),
        "gen_short_line_char_acc": round(1.0 - gen_cer_n / max(gen_cer_d, 1), 4),
        "user_real_photo_phrase_cer": user_phrase_cer,
        "line_gate2_swap_win_rate": round(float(np.mean(g2_wins)) if g2_wins else 0.0, 4),
        "line_gate3_post_affine_win_rate": round(float(np.mean(g3_wins)) if g3_wins else 0.0, 4),
        "line_style_fid": round(_frechet_distance(np.stack(real_embs), np.stack(gen_embs)), 4) if len(real_embs) >= 4 and len(gen_embs) >= 4 else None,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / "stage2b_50px_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== STAGE 2B-50px SUMMARY ===\n{json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
