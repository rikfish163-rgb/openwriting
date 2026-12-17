"""Stage 3 Trainer & Evaluator: Elastic 4x4 Sub-Glyph Cross-Attention + 1D RoPE Continuous Text Lines.

Trains `ElasticInkFlowLineModel` (~15.0M params, full backbone warm-started from our 83.6% HCCR
`stage2a_ms_rdfm_ema.pt`!) on ALL 18,112 uncrushed `CASIA-HWDB 2.0/2.1` continuous lines
(`H=64, max_width=1280`, dynamic width buckets `512/768/1024/1280`) + real `HWDB 1.1` 3,755-char
writer-matched phrase pairs (`MS-RDFM`) + single-char replay.

Zero GT width leakage at evaluation: uses `StylePacingHead(style_global)` to predict each writer's
personal horizontal pacing ratio on strictly unseen `gen_dev_lines_1280` writers (58 writers)
and real user photos (`NEW_ruled` & `OLD_poem`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch

from openwriting.benchmark import IndependentStyleJudge, JudgeConfig
from openwriting.data.hwdb_lines import HWDBLineStore
from openwriting.data.hwdb_pairs import HWDBShardStore
from openwriting.models.inkflow import (
    CanonicalSequenceCollator,
    ElasticInkFlowLineModel,
    ElasticLineConfig,
    RDFMConfig,
    compute_line_pairwise_flow_loss,
    compute_line_single_flow_loss,
    sample_elastic_line_ode,
)
import unicodedata
import re

def compute_olhctr_ar_cr(refs: Sequence[str], hyps: Sequence[str]) -> Dict[str, float]:
    """Exact ICDAR / CASIA / DiffInk OLHCTR Accurate Rate (AR) & Correct Rate (CR)."""
    tot_n = tot_s = tot_d = tot_i = 0
    for r_raw, h_raw in zip(refs, hyps):
        r = list(re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(r_raw or ""))))
        h = list(re.sub(r"\s+", "", unicodedata.normalize("NFKC", str(h_raw or ""))))
        n, m = len(r), len(h)
        if n == 0:
            continue
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        bt = [[0] * (m + 1) for _ in range(n + 1)]
        for i in range(1, n + 1):
            dp[i][0] = i; bt[i][0] = 1
        for j in range(1, m + 1):
            dp[0][j] = j; bt[0][j] = 2
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                c = 0 if r[i - 1] == h[j - 1] else 1
                sv, dv, iv = dp[i - 1][j - 1] + c, dp[i - 1][j] + 1, dp[i][j - 1] + 1
                if sv <= dv and sv <= iv:
                    dp[i][j] = sv; bt[i][j] = 0
                elif dv <= iv:
                    dp[i][j] = dv; bt[i][j] = 1
                else:
                    dp[i][j] = iv; bt[i][j] = 2
        i, j = n, m
        s = d = ins = 0
        while i > 0 or j > 0:
            mv = bt[i][j]
            if mv == 0 and i > 0 and j > 0:
                if r[i - 1] != h[j - 1]: s += 1
                i -= 1; j -= 1
            elif mv == 1 and i > 0:
                d += 1; i -= 1
            else:
                ins += 1; j -= 1
        tot_n += n; tot_s += s; tot_d += d; tot_i += ins
    if tot_n == 0:
        return {"AR": 0.0, "CR": 0.0}
    return {"AR": (tot_n - tot_s - tot_d - tot_i) / tot_n, "CR": (tot_n - tot_s - tot_d) / tot_n}
from scripts.run_inkflow_stage2 import (
    _build_line_ocr_fn,
    _embed_line_with_judge,
    _frechet_distance,
    _levenshtein,
    _save_line_visual_collage,
)


def _pad_strip(strip: np.ndarray, target_w: int) -> np.ndarray:
    out = np.zeros((64, target_w), dtype=np.float32)
    w = min(target_w, strip.shape[1])
    out[:, :w] = strip[:, :w]
    return out


class BucketedHWDB2Sampler:
    """Samples width-bucketed batches from ALL 18,112 uncrushed `1280px` real HWDB 2.x lines
    with optional Stage 3d aesthetic legibility filtering & neat-line upweighting."""

    BUCKETS = (512, 768, 1024, 1280)

    def __init__(
        self,
        store: HWDBLineStore,
        num_refs: int = 20,
        seed: int = 42,
        *,
        line_neatness: Optional[np.ndarray] = None,
        min_neatness: float = 0.0,
        neat_upweight: float = 1.0,
    ) -> None:
        self.store = store
        self.num_refs = int(num_refs)
        self.rng = np.random.default_rng(seed)
        self.line_neatness = (
            np.asarray(line_neatness, dtype=np.float32)
            if line_neatness is not None
            else np.full((store.num_lines,), 0.65, dtype=np.float32)
        )
        self.min_neatness = float(min_neatness)
        self.neat_upweight = max(1.0, float(neat_upweight))

        self.by_bucket: Dict[int, List[int]] = {w: [] for w in self.BUCKETS}
        filtered_out = 0
        for i in range(store.num_lines):
            txt = store.texts[i].strip()
            if len(txt) < 2 or len(txt) > 42:
                continue
            if float(self.line_neatness[i]) < self.min_neatness:
                filtered_out += 1
                continue
            w_stored = int(store.widths[i])
            for bw in self.BUCKETS:
                if w_stored <= bw:
                    self.by_bucket[bw].append(i)
                    break
            else:
                self.by_bucket[self.BUCKETS[-1]].append(i)

        self.active_buckets = [bw for bw in self.BUCKETS if len(self.by_bucket[bw]) >= 4]
        # Per-bucket sampling probabilities upweighting neat upright writers (`line_neatness >= 0.78`)
        self.bucket_item_probs: Dict[int, np.ndarray] = {}
        for bw in self.active_buckets:
            ids = self.by_bucket[bw]
            ns = self.line_neatness[ids]
            w_arr = np.where(ns >= 0.78, self.neat_upweight, 1.0).astype(np.float64)
            self.bucket_item_probs[bw] = w_arr / w_arr.sum()

        # Focus gradient budget on short/medium buckets (lower horizontal drift) while retaining 1024/1280 coverage
        prior_w = {512: 0.36, 768: 0.38, 1024: 0.19, 1280: 0.07}
        probs = np.array([prior_w.get(bw, 0.1) for bw in self.active_buckets], dtype=np.float64)
        self.bucket_probs = probs / probs.sum()
        print(
            "[BucketedHWDB2Sampler] bucket counts:",
            {bw: len(self.by_bucket[bw]) for bw in self.active_buckets},
            f"| filtered_out={filtered_out} (min_neatness={self.min_neatness:.2f}, upweight={self.neat_upweight:.1f}x)",
            flush=True,
        )

        # Also collect exact shared-text cross-writer real HWDB 2.x line pairs (post-filtering)!
        by_text: Dict[str, Dict[int, List[int]]] = {}
        for i in range(store.num_lines):
            t = store.texts[i].strip()
            if 2 <= len(t) <= 36 and float(self.line_neatness[i]) >= self.min_neatness:
                by_text.setdefault(t, {}).setdefault(int(store.writer_idx[i]), []).append(i)
        self.shared_texts: List[Tuple[str, List[int], Dict[int, List[int]]]] = []
        for t, wmap in by_text.items():
            if len(wmap) >= 2:
                self.shared_texts.append((t, list(wmap.keys()), wmap))
        print(f"[BucketedHWDB2Sampler] exact shared-text real line groups: {len(self.shared_texts)}", flush=True)

    def sample_unpaired_batch(
        self, batch_size: int, collator: CanonicalSequenceCollator
    ) -> Tuple[torch.Tensor, object, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bw = int(self.rng.choice(self.active_buckets, p=self.bucket_probs))
        pool = self.by_bucket[bw]
        p_pool = self.bucket_item_probs[bw]
        # Scale batch size gently for widest 1280px bucket to keep constant VRAM & latency
        eff_bs = max(4, batch_size // 2) if bw >= 1024 else batch_size
        chosen = self.rng.choice(pool, size=eff_bs, replace=(len(pool) < eff_bs), p=p_pool).tolist()

        imgs, txts, active_ws, true_iws, neats = [], [], [], [], []
        r_imgs, r_cans, r_hcs = [], [], []
        for idx in chosen:
            strip = self.store.get_line_float(idx)
            imgs.append(_pad_strip(strip, bw))
            txt = self.store.texts[idx].strip()
            txts.append(txt)
            iw = float(self.store.ink_widths[idx])
            true_iws.append(iw)
            neats.append(float(self.line_neatness[idx]))
            # Mild +-5% width jitter so model never overfits oracle ink_width
            active_ws.append(max(24.0, min(float(bw - 24), iw * float(self.rng.uniform(0.95, 1.05)))))
            ri, rc, rhc = self.store.sample_cross_page_refs(
                int(self.store.writer_idx[idx]), int(self.store.page_idx[idx]), self.num_refs, self.rng, exclude_text=txt
            )
            r_imgs.append(ri)
            r_cans.append(rc)
            r_hcs.append(rhc)

        pack = collator.build_pack(txts, active_ws)
        return (
            torch.from_numpy(np.stack(imgs)[:, None, :, :]),
            pack,
            torch.from_numpy(np.stack(r_imgs)),
            torch.from_numpy(np.stack(r_cans)),
            torch.from_numpy(np.stack(r_hcs)),
            torch.tensor(true_iws, dtype=torch.float32),
            torch.tensor(neats, dtype=torch.float32),
        )

    def sample_shared_pair_batch(
        self, batch_size: int, collator: CanonicalSequenceCollator
    ):
        imgs_a, imgs_b, txts, aws_a, aws_b, iws_a, iws_b = [], [], [], [], [], [], []
        neats_a, neats_b = [], []
        ra_i, ra_c, ra_hc, rb_i, rb_c, rb_hc = [], [], [], [], [], []
        max_w_seen = 512
        for _ in range(batch_size):
            t, ws_avail, wmap = self.shared_texts[int(self.rng.integers(0, len(self.shared_texts)))]
            wa, wb = self.rng.choice(ws_avail, size=2, replace=False).tolist()
            la = int(self.rng.choice(wmap[wa]))
            lb = int(self.rng.choice(wmap[wb]))
            sa = self.store.get_line_float(la)
            sb = self.store.get_line_float(lb)
            max_w_seen = max(max_w_seen, sa.shape[1], sb.shape[1])
            imgs_a.append(sa)
            imgs_b.append(sb)
            txts.append(t)
            iwa, iwb = float(self.store.ink_widths[la]), float(self.store.ink_widths[lb])
            iws_a.append(iwa)
            iws_b.append(iwb)
            neats_a.append(float(self.line_neatness[la]))
            neats_b.append(float(self.line_neatness[lb]))
            aws_a.append(max(24.0, iwa * float(self.rng.uniform(0.96, 1.04))))
            aws_b.append(max(24.0, iwb * float(self.rng.uniform(0.96, 1.04))))
            r1 = self.store.sample_cross_page_refs(wa, int(self.store.page_idx[la]), self.num_refs, self.rng, exclude_text=t)
            r2 = self.store.sample_cross_page_refs(wb, int(self.store.page_idx[lb]), self.num_refs, self.rng, exclude_text=t)
            ra_i.append(r1[0]); ra_c.append(r1[1]); ra_hc.append(r1[2])
            rb_i.append(r2[0]); rb_c.append(r2[1]); rb_hc.append(r2[2])

        bw = min(1280, ((max_w_seen + 15) // 16) * 16)
        ta = torch.from_numpy(np.stack([_pad_strip(s, bw) for s in imgs_a])[:, None, :, :])
        tb = torch.from_numpy(np.stack([_pad_strip(s, bw) for s in imgs_b])[:, None, :, :])
        pack_a = collator.build_pack(txts, [min(float(bw - 24), w) for w in aws_a])
        pack_b = collator.build_pack(txts, [min(float(bw - 24), w) for w in aws_b])
        return (
            ta, tb, pack_a, pack_b,
            torch.from_numpy(np.stack(ra_i)), torch.from_numpy(np.stack(ra_c)), torch.from_numpy(np.stack(ra_hc)),
            torch.from_numpy(np.stack(rb_i)), torch.from_numpy(np.stack(rb_c)), torch.from_numpy(np.stack(rb_hc)),
            torch.tensor(iws_a, dtype=torch.float32), torch.tensor(iws_b, dtype=torch.float32),
            torch.tensor(neats_a, dtype=torch.float32), torch.tensor(neats_b, dtype=torch.float32),
        )


class HWDB11PhrasePairSampler:
    """Samples exact content-matched 4-12 char writer-coherent phrases across ALL 3,755 HWDB 1.1 chars!"""

    def __init__(self, store: HWDBShardStore, num_refs: int = 20, seed: int = 101) -> None:
        self.store = store
        self.num_refs = int(num_refs)
        self.rng = np.random.default_rng(seed)
        self.writer_chars = [set(int(store.char_idx[i]) for i in store.by_writer[w]) for w in range(store.num_writers)]

    def _compose_writer_strip(
        self, glyphs: Sequence[np.ndarray], canvas_w: int, *, pitch: Optional[float] = None
    ) -> Tuple[np.ndarray, float, int, List[float]]:
        """Compose a writer-consistent cursive phrase across full pacing range `[27, 48] px/char`
        with natural non-uniform per-character widths & exact ground-truth relative width ratios."""
        out = np.zeros((64, canvas_w), dtype=np.float32)
        if pitch is None:
            pitch = float(self.rng.uniform(27.0, 48.0))
        wave_amp = float(self.rng.uniform(0.5, 2.2))
        wave_ph = float(self.rng.uniform(0.0, 6.28))
        x_cur = 12.0
        max_x = 12.0
        n_placed = 0
        slot_ws: List[float] = []
        for k, g in enumerate(glyphs):
            xs = np.where(g.max(axis=0) > 0.05)[0]
            if xs.size > 0:
                gx0, gx1 = max(0, int(xs[0]) - 2), min(64, int(xs[-1]) + 3)
            else:
                gx0, gx1 = 8, 56
            sub = g[:, gx0:gx1]
            sw = sub.shape[1]
            if pitch < 36.0 and sw > int(pitch * 1.15):
                target_sw = max(14, int(round(pitch * float(self.rng.uniform(0.95, 1.12)))))
                pil = Image.fromarray(np.clip(sub * 255.0, 0, 255).astype(np.uint8), mode="L")
                sub = np.asarray(pil.resize((target_sw, 64), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                sw = target_sw
            # Preserve real ink-width variation across chars (narrow '一'/'人' vs wide '繁')!
            rel_ink = float(np.clip(sw / max(pitch, 20.0), 0.72, 1.25))
            slot_w = pitch * (0.55 + 0.45 * rel_ink) * float(self.rng.uniform(0.94, 1.06))
            ix = int(round(x_cur + 0.5 * (slot_w - sw)))
            ix = max(4, ix)
            if ix + sw >= canvas_w - 8:
                break
            dy = int(round(wave_amp * np.sin(wave_ph + k * 0.75) + self.rng.uniform(-1.0, 1.0)))
            ys0, yd0, h_cp = max(0, -dy), max(0, dy), 64 - abs(dy)
            out[yd0 : yd0 + h_cp, ix : ix + sw] = np.maximum(
                out[yd0 : yd0 + h_cp, ix : ix + sw], sub[ys0 : ys0 + h_cp, :]
            )
            max_x = max(max_x, float(ix + sw))
            x_cur += slot_w
            slot_ws.append(slot_w)
            n_placed += 1
        tot = max(sum(slot_ws), 1.0)
        rel_ws = [w / tot for w in slot_ws] if slot_ws else [1.0]
        return out, max(24.0, max_x - 12.0), max(1, n_placed), rel_ws

    def sample_pair_batch(
        self, batch_size: int, collator: CanonicalSequenceCollator, *, single_char: bool = False, long_phrase: bool = False
    ):
        if single_char:
            n_min, n_max, bw = (1, 1, 64)
        elif long_phrase:
            # Stage 3d long neat upright phrases (10..20 chars, up to 896px) teach clean long-line alignment!
            n_min, n_max, bw = (10, 20, 896)
        else:
            n_min, n_max, bw = (3, 12, 576)
        ta_list, tb_list, txts, aws_a, aws_b, iws_a, iws_b = [], [], [], [], [], [], []
        rel_wa_list, rel_wb_list = [], []
        ra_i, ra_c, rb_i, rb_c = [], [], [], []
        for _ in range(batch_size):
            wa, wb = self.rng.choice(self.store.num_writers, size=2, replace=False).tolist()
            shared = list(self.writer_chars[wa] & self.writer_chars[wb])
            n_ch = int(self.rng.integers(n_min, n_max + 1))
            chosen = self.rng.choice(shared, size=min(n_ch, len(shared)), replace=False).tolist()
            if single_char:
                txt = "".join(self.store.chars[c] for c in chosen)
                txts.append(txt)
                ga = self.store.get_image_float(self.store.by_wc[(wa, chosen[0])])
                gb = self.store.get_image_float(self.store.by_wc[(wb, chosen[0])])
                ta_list.append(ga); tb_list.append(gb)
                iws_a.append(48.0); iws_b.append(48.0)
                aws_a.append(48.0); aws_b.append(48.0)
                rel_wa_list.append([1.0]); rel_wb_list.append([1.0])
            else:
                ga = [self.store.get_image_float(self.store.by_wc[(wa, c)]) for c in chosen]
                gb = [self.store.get_image_float(self.store.by_wc[(wb, c)]) for c in chosen]
                pitch_a = float(self.rng.uniform(27.0, 48.0))
                pitch_b = float(self.rng.uniform(27.0, 48.0))
                max_fit = max(3, int((bw - 32) // max(pitch_a, pitch_b, 28.0)))
                if len(chosen) > max_fit:
                    chosen = chosen[:max_fit]
                    ga, gb = ga[:max_fit], gb[:max_fit]
                sa, iwa, na, rwa = self._compose_writer_strip(ga, bw, pitch=pitch_a)
                sb, iwb, nb, rwb = self._compose_writer_strip(gb, bw, pitch=pitch_b)
                n_use = min(na, nb)
                if n_use < len(chosen):
                    chosen = chosen[:n_use]
                    sa, iwa, _, rwa = self._compose_writer_strip(ga[:n_use], bw, pitch=pitch_a)
                    sb, iwb, _, rwb = self._compose_writer_strip(gb[:n_use], bw, pitch=pitch_b)
                txt = "".join(self.store.chars[c] for c in chosen)
                txts.append(txt)
                ta_list.append(sa); tb_list.append(sb)
                iws_a.append(iwa); iws_b.append(iwb)
                aws_a.append(max(24.0, min(float(bw - 24), iwa * float(self.rng.uniform(0.96, 1.04)))))
                aws_b.append(max(24.0, min(float(bw - 24), iwb * float(self.rng.uniform(0.96, 1.04)))))
                rel_wa_list.append(rwa); rel_wb_list.append(rwb)

            excl = set(chosen)
            pa = [i for i in self.store.by_writer[wa] if int(self.store.char_idx[i]) not in excl]
            pb = [i for i in self.store.by_writer[wb] if int(self.store.char_idx[i]) not in excl]
            ca = self.rng.choice(pa, size=self.num_refs, replace=(len(pa) < self.num_refs))
            cb = self.rng.choice(pb, size=self.num_refs, replace=(len(pb) < self.num_refs))
            ra_i.append(np.stack([self.store.get_image_float(int(i)) for i in ca])[:, None, :, :])
            ra_c.append(np.stack([self.store.canonical_glyphs[int(self.store.char_idx[int(i)])] for i in ca])[:, None, :, :])
            rb_i.append(np.stack([self.store.get_image_float(int(i)) for i in cb])[:, None, :, :])
            rb_c.append(np.stack([self.store.canonical_glyphs[int(self.store.char_idx[int(i)])] for i in cb])[:, None, :, :])

        x_m = 8.0 if single_char else 12.0
        orig_m = collator.x_margin_px
        collator.x_margin_px = x_m
        pack_a = collator.build_pack(txts, aws_a)
        pack_b = collator.build_pack(txts, aws_b)
        collator.x_margin_px = orig_m
        lmax = pack_a.char_indices.shape[1]
        gt_wa = np.full((len(txts), lmax), 0.05, dtype=np.float32)
        gt_wb = np.full((len(txts), lmax), 0.05, dtype=np.float32)
        for bi, (rwa, rwb) in enumerate(zip(rel_wa_list, rel_wb_list)):
            gt_wa[bi, : len(rwa)] = rwa
            gt_wb[bi, : len(rwb)] = rwb
        return (
            torch.from_numpy(np.stack(ta_list)[:, None, :, :]),
            torch.from_numpy(np.stack(tb_list)[:, None, :, :]),
            pack_a, pack_b,
            torch.from_numpy(np.stack(ra_i)), torch.from_numpy(np.stack(ra_c)),
            torch.from_numpy(np.stack(rb_i)), torch.from_numpy(np.stack(rb_c)),
            torch.tensor(iws_a, dtype=torch.float32), torch.tensor(iws_b, dtype=torch.float32),
            torch.from_numpy(gt_wa), torch.from_numpy(gt_wb),
        )


@torch.no_grad()
def evaluate_stage3_lines(
    model: ElasticInkFlowLineModel,
    collator: CanonicalSequenceCollator,
    line_dev: HWDBLineStore,
    judge: IndependentStyleJudge,
    judge_aff: IndependentStyleJudge,
    out_dir: Path,
    device: torch.device,
    *,
    num_eval_short: int = 32,
    num_eval_long: int = 32,
    user_new_photo: Optional[Path] = None,
    user_old_photo: Optional[Path] = None,
) -> Dict[str, object]:
    model.eval()
    ocr_fn = _build_line_ocr_fn()
    rng = np.random.default_rng(777)

    short_ids = [i for i in range(line_dev.num_lines) if 3 <= len(line_dev.texts[i].strip()) <= 12]
    long_ids = [i for i in range(line_dev.num_lines) if 13 <= len(line_dev.texts[i].strip()) <= 28]
    picked_short = rng.choice(short_ids, size=min(num_eval_short, len(short_ids)), replace=False).tolist()
    picked_long = rng.choice(long_ids, size=min(num_eval_long, len(long_ids)), replace=False).tolist()

    def _eval_bucket(bucket_name: str, indices: List[int], vis_limit: int) -> Tuple[Dict[str, object], List[Tuple[str, np.ndarray]]]:
        gt_txts, real_hyps, gen_hyps = [], [], []
        g2_wins, g3_wins = [], []
        real_embs, gen_embs = [], []
        vis_rows: List[Tuple[str, np.ndarray]] = []
        gn = torch.Generator(device=device)
        gn.manual_seed(999)

        for k_i, la in enumerate(indices):
            wa = int(line_dev.writer_idx[la])
            other_ws = [w for w in range(line_dev.num_writers) if w != wa and line_dev.by_writer.get(w)]
            wb = int(rng.choice(other_ws))
            lb = int(rng.choice(line_dev.by_writer[wb]))
            txt = line_dev.texts[la].strip()

            real_a = line_dev.get_line_float(la)
            real_b = line_dev.get_line_float(lb)
            ra_i, ra_c, ra_hc = line_dev.sample_cross_page_refs(wa, int(line_dev.page_idx[la]), 20, rng, exclude_text=txt)
            rb_i, rb_c, rb_hc = line_dev.sample_cross_page_refs(wb, int(line_dev.page_idx[lb]), 20, rng, exclude_text=txt)

            sta, sga = model.encode_style(torch.from_numpy(ra_i[None]).to(device), torch.from_numpy(ra_c[None]).to(device), has_canon=torch.from_numpy(ra_hc[None]).to(device))
            stb, sgb = model.encode_style(torch.from_numpy(rb_i[None]).to(device), torch.from_numpy(rb_c[None]).to(device), has_canon=torch.from_numpy(rb_hc[None]).to(device))

            # ZERO GT WIDTH LEAKAGE: width strictly from StylePacingHead(style_global)!
            nat_w = collator.measure_natural_width(txt)
            wa_pred = float(np.clip(nat_w * float(model.predict_pacing(sga).item()), 48.0, 1248.0))
            wb_pred = float(np.clip(nat_w * float(model.predict_pacing(sgb).item()), 48.0, 1248.0))
            cw = max(128, min(1280, ((int(max(wa_pred, wb_pred)) + 40 + 15) // 16) * 16))

            pack_a = collator.build_pack([txt], [wa_pred])
            pack_b = collator.build_pack([txt], [wb_pred])
            noise = torch.randn((1, 1, 64, cw), device=device, generator=gn)
            ya = sample_elastic_line_ode(model, pack_a, sta, sga, canvas_width=cw, steps=16, cfg_scale=1.8, content_cfg_scale=3.8, noise=noise)[0, 0].cpu().numpy()
            yb = sample_elastic_line_ode(model, pack_b, stb, sgb, canvas_width=cw, steps=16, cfg_scale=1.8, content_cfg_scale=3.8, noise=noise)[0, 0].cpu().numpy()

            if ocr_fn is not None:
                gt_txts.append(txt)
                real_hyps.append(ocr_fn(real_a))
                gen_hyps.append(ocr_fn(ya))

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

            if k_i < vis_limit:
                vis_w = 1024 if bucket_name == "long" else 576
                vis_rows.append((f"{bucket_name[:1].upper()}{k_i}_RealA", _pad_strip(real_a, vis_w)))
                vis_rows.append((f"{bucket_name[:1].upper()}{k_i}_GenA", _pad_strip(ya, vis_w)))
                vis_rows.append((f"{bucket_name[:1].upper()}{k_i}_GenB", _pad_strip(yb, vis_w)))

        real_ol = compute_olhctr_ar_cr(gt_txts, real_hyps) if gt_txts else {}
        gen_ol = compute_olhctr_ar_cr(gt_txts, gen_hyps) if gt_txts else {}
        real_cer = sum(_levenshtein(h, r) for h, r in zip(real_hyps, gt_txts)) / max(sum(len(r) for r in gt_txts), 1) if gt_txts else 1.0
        gen_cer = sum(_levenshtein(h, r) for h, r in zip(gen_hyps, gt_txts)) / max(sum(len(r) for r in gt_txts), 1) if gt_txts else 1.0
        return {
            "n_lines": len(indices),
            "real_gt_cer": round(real_cer, 4),
            "gen_cer": round(gen_cer, 4),
            "gen_char_acc": round(1.0 - gen_cer, 4),
            "real_olhctr_ar": round(float(real_ol.get("AR", 0.0)), 4),
            "gen_olhctr_ar": round(float(gen_ol.get("AR", 0.0)), 4),
            "gen_olhctr_cr": round(float(gen_ol.get("CR", 0.0)), 4),
            "line_gate2_swap_win": round(float(np.mean(g2_wins)) if g2_wins else 0.0, 4),
            "line_gate3_post_affine_win": round(float(np.mean(g3_wins)) if g3_wins else 0.0, 4),
            "line_style_fid": round(_frechet_distance(np.stack(real_embs), np.stack(gen_embs)), 4) if len(real_embs) >= 4 and len(gen_embs) >= 4 else None,
        }, vis_rows

    short_res, vis_s = _eval_bucket("short", picked_short, vis_limit=4)
    long_res, vis_l = _eval_bucket("long", picked_long, vis_limit=4)
    _save_line_visual_collage(vis_s, out_dir / "stage3_elastic_dev_short.png")
    _save_line_visual_collage(vis_l, out_dir / "stage3_elastic_dev_long.png")

    user_res: Dict[str, object] = {}
    if user_new_photo and user_old_photo and user_new_photo.exists() and user_old_photo.exists():
        from openwriting.data.hwdb_pairs import normalize_gnt_to_ink_field
        from openwriting.enrollment.preprocess import ReferencePreprocessor

        def _extract_refs(photo_p: Path) -> torch.Tensor:
            pre = ReferencePreprocessor(segmentation_mode="classical", rectify=False, max_patches=24)
            img = np.asarray(Image.open(photo_p).convert("RGB"))
            batch = pre(img)
            nv = int(batch.valid.sum().item())
            hw = batch.handwriting[0, :nv, 0].detach().cpu().numpy()
            out_p = []
            for patch in hw:
                peak = max(float(np.percentile(patch, 99.0)), 0.22)
                p_norm = np.clip((patch - 0.04) / max(peak - 0.04, 0.15), 0.0, 1.0)
                gray_u8 = np.clip((1.0 - p_norm) * 255.0, 0, 255).astype(np.uint8)
                field, meta = normalize_gnt_to_ink_field(gray_u8, canvas_size=64, inner_size=52)
                if meta["ink_mass"] >= 0.015:
                    out_p.append(field)
            return torch.from_numpy(np.stack(out_p[:20])[:, None, :, :]).unsqueeze(0).to(device)

        r_new = _extract_refs(user_new_photo)
        r_old = _extract_refs(user_old_photo)
        st_n, sg_n = model.encode_style(r_new, None)
        st_o, sg_o = model.encode_style(r_old, None)
        test_lines = [
            "实体经济是一国经济的立身之本，制造业是实体经济的基础。",
            "日照香炉生紫烟，遥看瀑布挂前川。",
            "飞流直下三千尺，疑是银河落九天。",
            "本次物理实验通过单摆周期测定当地重力加速度。",
        ]
        u_rows, u_refs, u_hyps = [], [], []
        for idx_u, txt in enumerate(test_lines):
            nat_w = collator.measure_natural_width(txt)
            wn = float(np.clip(nat_w * float(model.predict_pacing(sg_n).item()), 64.0, 1180.0))
            wo = float(np.clip(nat_w * float(model.predict_pacing(sg_o).item()), 64.0, 1180.0))
            cw = max(256, min(1280, ((int(max(wn, wo)) + 40 + 15) // 16) * 16))
            yn = sample_elastic_line_ode(model, collator.build_pack([txt], [wn]), st_n, sg_n, canvas_width=cw, steps=16, cfg_scale=1.8, content_cfg_scale=3.8, seed=42 + idx_u)[0, 0].cpu().numpy()
            yo = sample_elastic_line_ode(model, collator.build_pack([txt], [wo]), st_o, sg_o, canvas_width=cw, steps=16, cfg_scale=1.8, content_cfg_scale=3.8, seed=42 + idx_u)[0, 0].cpu().numpy()
            u_rows.append((f"U{idx_u}_NEW_ruled", _pad_strip(yn, 1024)))
            u_rows.append((f"U{idx_u}_OLD_poem", _pad_strip(yo, 1024)))
            if ocr_fn is not None:
                u_refs.extend([txt, txt])
                u_hyps.extend([ocr_fn(yn), ocr_fn(yo)])
        _save_line_visual_collage(u_rows, out_dir / "stage3_elastic_user_lines.png")
        if u_refs:
            u_cer = sum(_levenshtein(h, r) for h, r in zip(u_hyps, u_refs)) / max(sum(len(r) for r in u_refs), 1)
            user_res = {
                "user_line_cer": round(u_cer, 4),
                "user_line_char_acc": round(1.0 - u_cer, 4),
                "user_olhctr": {k: round(float(v), 4) for k, v in compute_olhctr_ar_cr(u_refs, u_hyps).items()},
                "pacing_new": round(float(model.predict_pacing(sg_n).item()), 4),
                "pacing_old": round(float(model.predict_pacing(sg_o).item()), 4),
            }

    return {"short_lines_3_to_12": short_res, "long_lines_13_to_28": long_res, "user_real_photos": user_res}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--line-train-shard", type=Path, required=True)
    ap.add_argument("--line-dev-shard", type=Path, required=True)
    ap.add_argument("--char-train-shard", type=Path, required=True)
    ap.add_argument("--judge-ckpt", type=Path, required=True)
    ap.add_argument("--judge-affine-ckpt", type=Path, required=True)
    ap.add_argument("--stage2a-init-ckpt", type=Path, required=True)
    ap.add_argument("--resume-ckpt", type=Path, default=None, help="Optional Stage 3 checkpoint for continuation.")
    ap.add_argument("--tag", type=str, default="stage3", help="Output filename prefix (e.g. stage3, stage3b, stage3c).")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", type=str, default="ms_rdfm", choices=["fm", "ms_rdfm"])
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-monotonic-boundary", action="store_true", help="Enable Stage 3c MonotonicElasticBoundaryHead.")
    ap.add_argument("--use-neatness-cond", action="store_true", help="Enable Stage 3d continuous neatness_mlp AdaGN conditioning.")
    ap.add_argument("--neatness-npz", type=Path, default=None, help="Precomputed gen_train_neatness.npz for aesthetic filtering & neatness labels.")
    ap.add_argument("--min-neatness", type=float, default=0.0, help="Drop HWDB 2.x training lines below this neatness threshold (e.g. 0.35).")
    ap.add_argument("--neat-upweight", type=float, default=1.0, help="Sampling upweight for neat HWDB 2.x lines (>= 0.78), e.g. 2.0.")
    ap.add_argument("--hwdb11-neatness", type=float, default=0.94, help="Assigned neatness conditioning value for crisp HWDB 1.1 phrases.")
    ap.add_argument("--lambda-origin", type=float, default=1.5)
    ap.add_argument("--origin-prob", type=float, default=0.125)
    ap.add_argument("--style-supcon-weight", type=float, default=0.0)
    ap.add_argument("--stage3c-mix", action="store_true", help="75% cross-writer pairwise MS-RDFM mix (30% hwdb2_pair + 35% hwdb11_phrase + 10% char + 25% hwdb2_real).")
    ap.add_argument("--user-new-photo", type=Path, default=None)
    ap.add_argument("--user-old-photo", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    char_train = HWDBShardStore(args.char_train_shard)
    line_train = HWDBLineStore(args.line_train_shard, hwdb11_store=char_train)
    line_dev = HWDBLineStore(args.line_dev_shard)

    line_neat_arr: Optional[np.ndarray] = None
    if args.neatness_npz is not None and args.neatness_npz.exists():
        nz = np.load(args.neatness_npz, allow_pickle=True)
        line_neat_arr = np.asarray(nz["line_neatness"], dtype=np.float32)
        assert len(line_neat_arr) == line_train.num_lines, (
            f"neatness len {len(line_neat_arr)} != train lines {line_train.num_lines}"
        )
        print(f"[Stage3d] Loaded neatness scores from {args.neatness_npz}: mean={line_neat_arr.mean():.3f}", flush=True)

    model = ElasticInkFlowLineModel(
        ElasticLineConfig.base(
            use_monotonic_boundary=bool(args.use_monotonic_boundary),
            use_neatness_cond=bool(args.use_neatness_cond),
        )
    ).to(device)
    if args.resume_ckpt is not None and args.resume_ckpt.exists():
        rck = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        rsd = rck.get("state_dict", rck)
        needs_partial = (
            (args.use_monotonic_boundary and not any(k.startswith("boundary_head.") for k in rsd.keys()))
            or (args.use_neatness_cond and not any(k.startswith("unet.neatness_mlp.") for k in rsd.keys()))
        )
        if needs_partial:
            incomp = model.load_state_dict(rsd, strict=False)
            allowed = ("boundary_head.", "unet.neatness_mlp.")
            assert all(k.startswith(allowed) for k in incomp.missing_keys), f"Unexpected missing keys: {incomp.missing_keys}"
            assert not incomp.unexpected_keys, f"Unexpected keys: {incomp.unexpected_keys}"
            ws_info = {"resumed_from": str(args.resume_ckpt), "new_zero_init_keys": len(incomp.missing_keys)}
        else:
            model.load_state_dict(rsd, strict=True)
            ws_info = {"resumed_from": str(args.resume_ckpt), "prev_steps": rck.get("steps", None)}
    else:
        ws_info = model.load_backbone_from_stage2a(args.stage2a_init_ckpt)
    print(f"[{args.tag} Elastic] Params={model.count_parameters()} | Init={ws_info}", flush=True)

    collator = CanonicalSequenceCollator(canvas_height=64, font_size=44, x_margin_px=12.0)
    s_hwdb2 = BucketedHWDB2Sampler(
        line_train,
        num_refs=20,
        seed=args.seed,
        line_neatness=line_neat_arr,
        min_neatness=float(args.min_neatness),
        neat_upweight=float(args.neat_upweight),
    )
    s_hwdb11 = HWDB11PhrasePairSampler(char_train, num_refs=20, seed=args.seed + 37)

    loss_cfg = RDFMConfig(
        mode=args.mode,
        origin_prob=float(args.origin_prob),
        lambda_origin=float(args.lambda_origin),
        time_shift=2.5,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    warmup = min(400, max(20, args.steps // 25))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: float(s + 1) / warmup if s < warmup else 0.08 + 0.92 * 0.5 * (1.0 + float(np.cos(np.pi * min(1.0, (s - warmup) / max(1, args.steps - warmup))))),
    )
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 101)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model.train()

    real_slots = (0, 4, 8, 12, 16) if args.stage3c_mix else (0, 2, 4, 8, 10, 12, 16, 18)
    pair_slots = (1, 5, 9, 11, 15, 19) if args.stage3c_mix else (1, 5, 11, 15)
    phrase_slots = (2, 3, 6, 7, 13, 14, 17) if args.stage3c_mix else (3, 6, 7, 13, 14, 17)
    supcon_w = float(args.style_supcon_weight)

    use_neat = bool(args.use_neatness_cond)
    hw11_neat = float(args.hwdb11_neatness)
    arch_name = (
        "elastic_line_4x4_mono_neat"
        if (args.use_monotonic_boundary and use_neat)
        else "elastic_line_4x4_mono"
        if args.use_monotonic_boundary
        else "elastic_line_4x4"
    )

    for step in range(1, args.steps + 1):
        slot = (step - 1) % 20
        opt.zero_grad(set_to_none=True)
        if slot in real_slots:  # Real uncrushed HWDB 2.x lines
            stream = "hwdb2_real"
            tgt, pack, ri, rc, rhc, iws, neats = s_hwdb2.sample_unpaired_batch(args.batch_size, collator)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = compute_line_single_flow_loss(
                    model, tgt.to(device, non_blocking=True), pack.to(device, non_blocking=True),
                    ri.to(device, non_blocking=True), rc.to(device, non_blocking=True), loss_cfg,
                    ref_has_canon=rhc.to(device, non_blocking=True), true_ink_widths=iws.to(device, non_blocking=True),
                    neatness=neats.to(device, non_blocking=True) if use_neat else None,
                    generator=gen,
                )
        elif slot in pair_slots:  # Exact shared-text cross-writer real HWDB 2.x line pairs (MS-RDFM + Style SupCon!)
            stream = "hwdb2_pair"
            ta, tb, pa, pb, rai, rac, rahc, rbi, rbc, rbhc, iwa, iwb, na, nb = s_hwdb2.sample_shared_pair_batch(max(4, args.batch_size // 3), collator)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = compute_line_pairwise_flow_loss(
                    model, ta.to(device, non_blocking=True), tb.to(device, non_blocking=True),
                    pa.to(device, non_blocking=True), pb.to(device, non_blocking=True),
                    rai.to(device, non_blocking=True), rac.to(device, non_blocking=True),
                    rbi.to(device, non_blocking=True), rbc.to(device, non_blocking=True), loss_cfg,
                    ref_a_has_canon=rahc.to(device, non_blocking=True), ref_b_has_canon=rbhc.to(device, non_blocking=True),
                    true_ink_widths_a=iwa.to(device, non_blocking=True), true_ink_widths_b=iwb.to(device, non_blocking=True),
                    neatness_a=na.to(device, non_blocking=True) if use_neat else None,
                    neatness_b=nb.to(device, non_blocking=True) if use_neat else None,
                    style_supcon_weight=supcon_w, generator=gen,
                )
        elif slot in phrase_slots:  # HWDB 1.1 3,755-char full-pacing neat writer-matched phrases (MS-RDFM + Boundary + SupCon!)
            is_long_p = bool(use_neat and slot in (6, 13, 17))
            stream = "hwdb11_long" if is_long_p else "hwdb11_phrase"
            bs_p = max(4, args.batch_size // 3) if is_long_p else max(4, args.batch_size // 2)
            ta, tb, pa, pb, rai, rac, rbi, rbc, iwa, iwb, gwa, gwb = s_hwdb11.sample_pair_batch(
                bs_p, collator, single_char=False, long_phrase=is_long_p
            )
            n_hw11 = torch.full((ta.shape[0],), hw11_neat, device=device, dtype=torch.float32) if use_neat else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = compute_line_pairwise_flow_loss(
                    model, ta.to(device, non_blocking=True), tb.to(device, non_blocking=True),
                    pa.to(device, non_blocking=True), pb.to(device, non_blocking=True),
                    rai.to(device, non_blocking=True), rac.to(device, non_blocking=True),
                    rbi.to(device, non_blocking=True), rbc.to(device, non_blocking=True), loss_cfg,
                    true_ink_widths_a=iwa.to(device, non_blocking=True), true_ink_widths_b=iwb.to(device, non_blocking=True),
                    gt_char_widths_a=gwa.to(device, non_blocking=True), gt_char_widths_b=gwb.to(device, non_blocking=True),
                    neatness_a=n_hw11, neatness_b=n_hw11,
                    pacing_loss_weight=0.0, boundary_loss_weight=0.10, style_supcon_weight=supcon_w, generator=gen,
                )
        else:  # 10% single-char 3,755-char replay (MS-RDFM + SupCon!)
            stream = "hwdb11_char"
            ta, tb, pa, pb, rai, rac, rbi, rbc, iwa, iwb, _, _ = s_hwdb11.sample_pair_batch(args.batch_size, collator, single_char=True)
            n_ch = torch.full((ta.shape[0],), min(0.96, hw11_neat + 0.02), device=device, dtype=torch.float32) if use_neat else None
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = compute_line_pairwise_flow_loss(
                    model, ta.to(device, non_blocking=True), tb.to(device, non_blocking=True),
                    pa.to(device, non_blocking=True), pb.to(device, non_blocking=True),
                    rai.to(device, non_blocking=True), rac.to(device, non_blocking=True),
                    rbi.to(device, non_blocking=True), rbc.to(device, non_blocking=True), loss_cfg,
                    neatness_a=n_ch, neatness_b=n_ch,
                    pacing_loss_weight=0.0, boundary_loss_weight=0.0, style_supcon_weight=supcon_w, generator=gen,
                )

        out.total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        opt.step()
        sched.step()

        decay = min(0.997, (1.0 + step) / (10.0 + step))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
                else:
                    ema_sd[k].copy_(v)

        if step == 1 or step % 500 == 0 or step == args.steps:
            dt = (time.time() - t0) / step
            print(
                f"[{args.tag}|{args.mode}|{stream}] step {step}/{args.steps} | "
                f"tot={out.metrics['loss_total']:.4f} fm={out.metrics['loss_fm']:.4f} "
                f"diff={out.metrics['loss_diff']:.4f} pace={out.metrics['loss_pacing']:.4f} "
                f"bnd={out.metrics.get('loss_boundary', 0.0):.4f} sup={out.metrics.get('loss_supcon', 0.0):.4f} ({dt:.3f}s/step)",
                flush=True,
            )

        if step % 4000 == 0 and step < args.steps:
            torch.save(
                {
                    "step": step,
                    "mode": args.mode,
                    "arch": arch_name,
                    "state_dict": {k: v.cpu() for k, v in ema_sd.items()},
                },
                args.out_dir / f"{args.tag}_elastic_{args.mode}_step{step}.pt",
            )

    model.load_state_dict({k: v.to(device) for k, v in ema_sd.items()}, strict=True)
    model.eval()
    ckpt_out = args.out_dir / f"{args.tag}_elastic_{args.mode}_ema.pt"
    torch.save(
        {
            "arch": arch_name,
            "mode": args.mode,
            "stage": "stage3d_elastic_neatness" if use_neat else ("stage3c_elastic_monotonic" if args.use_monotonic_boundary else "stage3_elastic_lines"),
            "preset": "base",
            "resolution": 64,
            "max_width": 1280,
            "steps": args.steps,
            "seed": args.seed,
            "params": model.count_parameters(),
            "state_dict": {k: v.cpu() for k, v in ema_sd.items()},
            "loss_cfg": asdict(loss_cfg),
            "elapsed_sec": time.time() - t0,
        },
        ckpt_out,
    )

    j_ck = torch.load(args.judge_ckpt, map_location="cpu", weights_only=False)
    judge = IndependentStyleJudge(JudgeConfig(**j_ck["config"])).to(device)
    judge.load_state_dict(j_ck["state_dict"], strict=True); judge.eval()

    ja_ck = torch.load(args.judge_affine_ckpt, map_location="cpu", weights_only=False)
    judge_aff = IndependentStyleJudge(JudgeConfig(**ja_ck["config"])).to(device)
    judge_aff.load_state_dict(ja_ck["state_dict"], strict=True); judge_aff.eval()

    eval_res = evaluate_stage3_lines(
        model, collator, line_dev, judge, judge_aff, args.out_dir, device,
        user_new_photo=args.user_new_photo, user_old_photo=args.user_old_photo,
    )
    summary = {
        "ckpt_path": str(ckpt_out),
        "mode": args.mode,
        "steps": args.steps,
        "params": model.count_parameters(),
        "train_elapsed_sec": round(time.time() - t0, 1),
        "eval": eval_res,
    }
    (args.out_dir / f"{args.tag}_elastic_{args.mode}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n=== {args.tag.upper()} ELASTIC ({args.mode}) SUMMARY ===\n{json.dumps(summary, ensure_ascii=False, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
