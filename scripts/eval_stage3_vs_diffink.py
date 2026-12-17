"""Apples-to-Apples Continuous Text-Line Benchmark: OpenWriting-v2 Stage 3 vs Official DiffInk (ICLR 2026).

Evaluates strictly on DiffInk's DOUBLY-UNSEEN CASIA-OLHWDB 2.x test writers (50 real writers with
ZERO overlap against DiffInk's 400 training writers AND ZERO overlap against OpenWriting-v2's
`gen_train` / `judge_train`), using IDENTICAL clean white-canvas rendering (`height=64`), frozen
RapidOCR OLHCTR AR%/CR%/CER, and our strictly isolated Judges (`judge_3755_raw.pt` &
`judge_3755_affine.pt`) for writer similarity & swap accuracy:
  - Real Human GT (unseen OLHWDB 2.x lines)
  - Official DiffInk (ICLR 2026, InkVAE + InkDiT, 20-step DDIM) — reported BOTH on Full Line
    (includes DiffInk's 30% copied GT online trajectory prefix) AND Suffix-70% Only (strictly generated!)
  - OpenWriting-v2 Stage 2A-v2 `ms_rdfm` (12.4M, isolated char + rhythmic layout, 0% GT prefix, offline photo refs!)
  - OpenWriting-v2 Stage 3 `ElasticInkFlowLineModel` (15.0M, continuous non-aligned 4x4 Cross-Attention + 1D RoPE,
    0% GT prefix, 0% GT width leakage, offline photo refs!)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.benchmark import IndependentStyleJudge, JudgeConfig
from openwriting.data.hwdb_lines import extract_char_patches_from_line_ink, normalize_dgrl_line_to_ink_field
from openwriting.models.inkflow import (
    CanonicalSequenceCollator,
    ElasticInkFlowLineModel,
    ElasticLineConfig,
    InkFlowConfig,
    InkFlowModel,
    sample_elastic_line_ode,
    sample_ink_ode,
)
from openwriting.data.hwdb_pairs import CanonicalGlyphRenderer
from scripts.eval_academic_sota import (
    OfficialDiffInkRunner,
    render_diffink_seq_to_rgb,
)
from scripts.run_inkflow_stage2 import (
    _build_line_ocr_fn,
    _embed_line_with_judge,
    _frechet_distance,
    _levenshtein,
    _save_line_visual_collage,
)
from scripts.run_stage3_elastic_lines import compute_olhctr_ar_cr


def _render_diffink_traj_to_density64(point_seq: np.ndarray, *, max_width: int = 1280) -> np.ndarray:
    """Render a DiffInk 5D trajectory `[T, 5]` using official `render_diffink_seq_to_rgb` -> `[64, W]` ink field."""
    rgb, _ = render_diffink_seq_to_rgb(point_seq, canvas_height=128, line_thickness=3)
    strip, _ = normalize_dgrl_line_to_ink_field(rgb, target_height=64, inner_height=48, max_width=max_width)
    return strip


def _select_doubly_unseen_diffink_cohort(
    diffink_data_root: Path,
    hwdb_split_json: Optional[Path],
    *,
    max_lines: int = 48,
    lines_per_writer: int = 2,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[np.ndarray]], Dict[str, Any]]:
    """Select real CASIA-OLHWDB 2.x writers unseen by BOTH DiffInk AND OpenWriting-v2."""
    val_h5_909 = diffink_data_root / "datas" / "train_val_909_100" / "val.h5"
    val_h5_400 = diffink_data_root / "datas" / "train_val_400_100" / "val.h5"
    sel_400 = diffink_data_root / "datas" / "meta" / "selected_400_100.json"

    diffink_train_w: set[str] = set()
    if sel_400.is_file():
        diffink_train_w = set(str(w) for w in json.loads(sel_400.read_text()).get("train", []))

    ow_train_w: set[str] = set()
    if hwdb_split_json and hwdb_split_json.is_file():
        sp = json.loads(hwdb_split_json.read_text()).get("splits", {})
        for k in ("gen_train", "judge_train"):
            for w in sp.get(k, []):
                ow_train_w.add(str(w))

    h5_path = val_h5_909 if val_h5_909.is_file() else val_h5_400
    by_writer: Dict[str, List[Dict[str, Any]]] = {}
    with h5py.File(h5_path, "r") as hf:
        for k in hf.keys():
            wid_raw = hf[k]["writer_id"][()]
            wid = wid_raw.decode("utf-8") if isinstance(wid_raw, (bytes, bytearray)) else str(wid_raw)
            if wid in diffink_train_w:
                continue
            digits = "".join(ch for ch in wid if ch.isdigit())
            canon_w = f"casia_w{int(digits):04d}" if digits else wid
            if canon_w in ow_train_w:
                continue
            pts = np.asarray(hf[k]["point_seq"][:], dtype=np.float32)
            txt_raw = hf[k]["line_text"][()]
            txt = (txt_raw.decode("utf-8", errors="ignore") if isinstance(txt_raw, (bytes, bytearray)) else str(txt_raw)).strip()
            cidx = np.asarray(hf[k]["char_points_idx"][:], dtype=np.int32).tolist()
            if len(pts) < 200 or len(pts) > 2000 or not (6 <= len(txt) <= 26):
                continue
            by_writer.setdefault(wid, []).append(
                {"writer_id": wid, "key": k, "text": txt, "point_seq": pts, "char_points_idx": cidx}
            )

    rng = np.random.default_rng(seed)
    eligible = sorted(w for w, ls in by_writer.items() if len(ls) >= lines_per_writer + 3)
    rng.shuffle(eligible)
    targets: List[Dict[str, Any]] = []
    refs_by_writer: Dict[str, List[np.ndarray]] = {}
    for wid in eligible:
        if len(targets) >= max_lines:
            break
        lines = by_writer[wid]
        r_pick = lines[:4]
        t_pick = lines[4 : 4 + lines_per_writer]
        patches: List[np.ndarray] = []
        for rl in r_pick:
            strip = _render_diffink_traj_to_density64(rl["point_seq"])
            patches.extend(extract_char_patches_from_line_ink(strip, patch_size=64, max_patches=6))
            if len(patches) >= 20:
                break
        if len(patches) < 6:
            continue
        refs_by_writer[wid] = patches[:20]
        for tl in t_pick:
            if len(targets) < max_lines:
                targets.append(tl)

    audit = {
        "h5_path": str(h5_path),
        "eligible_unseen_writers": len(eligible),
        "num_unseen_writers": len(refs_by_writer),
        "num_eval_lines": len(targets),
        "overlap_diffink_train": 0,
        "overlap_openwriting_train": 0,
    }
    return targets, refs_by_writer, audit


def _pad_to(strip: np.ndarray, w: int) -> np.ndarray:
    out = np.zeros((64, w), dtype=np.float32)
    cw = min(w, strip.shape[1])
    out[:, :cw] = strip[:, :cw]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diffink-repo", type=Path, default=Path("tmp/ref_repos/DiffInk"))
    ap.add_argument("--diffink-data-root", type=Path, default=Path("raw/diffink_eval"))
    ap.add_argument("--hwdb-split-json", type=Path, default=Path("processed/hwdb2_lines_1280/unified_five_way_split.json"))
    ap.add_argument("--stage2a-ckpt", type=Path, default=Path("checkpoints/inkflow_v2_stage2/stage2a_ms_rdfm_ema.pt"))
    ap.add_argument("--stage3-ckpt", type=Path, default=None)
    ap.add_argument("--stage3b-ckpt", type=Path, default=None)
    ap.add_argument("--stage3c-ckpt", type=Path, default=None)
    ap.add_argument("--stage3d-ckpt", type=Path, default=None)
    ap.add_argument("--s3d-neatness", type=float, default=0.88)
    ap.add_argument("--s3-cfg-scale", type=float, default=1.6)
    ap.add_argument("--s3-content-cfg-scale", type=float, default=4.0)
    ap.add_argument("--s3-pacing-scale", type=float, default=1.0)
    ap.add_argument("--s3-pacing-floor", type=float, default=0.55)
    ap.add_argument("--s3-max-chunk-chars", type=int, default=0, help="If >0, split >N char lines at punctuation/clauses.")
    ap.add_argument("--judge-ckpt", type=Path, default=Path("checkpoints/inkflow_v2_stage2/judge_3755_raw.pt"))
    ap.add_argument("--judge-affine-ckpt", type=Path, default=Path("checkpoints/inkflow_v2_stage2/judge_3755_affine.pt"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-lines", type=int, default=48)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    targets, refs_by_writer, audit = _select_doubly_unseen_diffink_cohort(
        args.diffink_data_root, args.hwdb_split_json, max_lines=args.max_lines, lines_per_writer=2, seed=args.seed
    )
    print("[Track A DiffInk Cohort]", json.dumps(audit, ensure_ascii=False), flush=True)

    j_ck = torch.load(args.judge_ckpt, map_location="cpu", weights_only=False)
    judge = IndependentStyleJudge(JudgeConfig(**j_ck["config"])).to(device)
    judge.load_state_dict(j_ck["state_dict"], strict=True); judge.eval()

    ja_ck = torch.load(args.judge_affine_ckpt, map_location="cpu", weights_only=False)
    judge_aff = IndependentStyleJudge(JudgeConfig(**ja_ck["config"])).to(device)
    judge_aff.load_state_dict(ja_ck["state_dict"], strict=True); judge_aff.eval()

    ocr_fn = _build_line_ocr_fn()
    gt_strips = [_render_diffink_traj_to_density64(t["point_seq"]) for t in targets]
    gt_texts = [t["text"] for t in targets]
    gt_embs_raw = [_embed_line_with_judge(judge, s, device, post_affine=False) for s in gt_strips]
    gt_embs_aff = [_embed_line_with_judge(judge_aff, s, device, post_affine=True) for s in gt_strips]

    # Build writer reference embeddings from OTHER lines (`refs_by_writer`) for open-set writer verification!
    wids_sorted = sorted(refs_by_writer.keys())
    ref_embs_raw, ref_embs_aff = {}, {}
    for wid in wids_sorted:
        p_arr = np.stack(refs_by_writer[wid], axis=0)[:, None, :, :].astype(np.float32)
        t_in = torch.from_numpy(p_arr).to(device)
        with torch.no_grad():
            e_r = judge(t_in).mean(dim=0)
            e_r = (e_r / e_r.norm().clamp_min(1e-8)).cpu().numpy()
            e_a = judge_aff(t_in).mean(dim=0)
            e_a = (e_a / e_a.norm().clamp_min(1e-8)).cpu().numpy()
        ref_embs_raw[wid] = e_r
        ref_embs_aff[wid] = e_a

    def _score_method(name: str, strips: List[np.ndarray], texts_override: Optional[List[str]] = None, sec: float = 0.0) -> Dict[str, Any]:
        refs_t = texts_override if texts_override is not None else gt_texts
        hyps = [ocr_fn(s) if ocr_fn else "" for s in strips]
        ol = compute_olhctr_ar_cr(refs_t, hyps)
        cer = sum(_levenshtein(h, r) for h, r in zip(hyps, refs_t)) / max(sum(len(r) for r in refs_t), 1)
        same_cos_r, diff_cos_r, swap_r, swap_a = [], [], [], []
        gen_embs_r = []
        rng_i = np.random.default_rng(123)
        for idx, (s, tgt) in enumerate(zip(strips, targets)):
            wid = tgt["writer_id"]
            other_ws = [w for w in wids_sorted if w != wid]
            imp_w = other_ws[int(rng_i.integers(0, len(other_ws)))]
            eg_r = _embed_line_with_judge(judge, s, device, post_affine=False)
            eg_a = _embed_line_with_judge(judge_aff, s, device, post_affine=True)
            if eg_r is not None:
                gen_embs_r.append(eg_r)
                sc = float(np.dot(eg_r, ref_embs_raw[wid]))
                dc = float(np.dot(eg_r, ref_embs_raw[imp_w]))
                same_cos_r.append(sc); diff_cos_r.append(dc)
                swap_r.append(1.0 if sc > dc else 0.0)
            if eg_a is not None:
                sc_a = float(np.dot(eg_a, ref_embs_aff[wid]))
                dc_a = float(np.dot(eg_a, ref_embs_aff[imp_w]))
                swap_a.append(1.0 if sc_a > dc_a else 0.0)
        valid_gt_r = [e for e in gt_embs_raw if e is not None]
        fid = _frechet_distance(np.stack(valid_gt_r), np.stack(gen_embs_r)) if len(valid_gt_r) >= 4 and len(gen_embs_r) >= 4 else None
        res = {
            "infer_sec": round(sec, 2),
            "cer": round(cer, 4),
            "char_acc": round(1.0 - cer, 4),
            "olhctr_ar": round(float(ol["AR"]), 4),
            "olhctr_cr": round(float(ol["CR"]), 4),
            "writer_same_cos": round(float(np.mean(same_cos_r)) if same_cos_r else 0.0, 4),
            "writer_diff_cos": round(float(np.mean(diff_cos_r)) if diff_cos_r else 0.0, 4),
            "writer_swap_raw": round(float(np.mean(swap_r)) if swap_r else 0.0, 4),
            "writer_swap_post_affine": round(float(np.mean(swap_a)) if swap_a else 0.0, 4),
            "style_fid": round(float(fid), 4) if fid is not None else None,
        }
        print(f"[TRACK A] {name:30s} | {json.dumps(res)}", flush=True)
        return res

    results: Dict[str, Any] = {"audit": audit, "methods": {}}
    results["methods"]["Real_Human_GT"] = _score_method("Real Human GT", gt_strips)
    vis_rows: List[Tuple[str, np.ndarray]] = []
    for k in range(min(4, len(targets))):
        vis_rows.append((f"L{k}_RealGT", _pad_to(gt_strips[k], 1024)))

    # 1. Official DiffInk (ICLR 2026) — Full Line (30% GT prefix) + Suffix-70% (strictly generated!)
    if args.diffink_repo.exists() and (args.diffink_data_root / "outputs").exists():
        di_runner = OfficialDiffInkRunner(args.diffink_repo, args.diffink_data_root, device)
        di_full, di_suf, suf_texts = [], [], []
        ts = time.time()
        for idx_d, t in enumerate(targets):
            res_d = di_runner.generate_line(
                t["point_seq"], t["text"], t["char_points_idx"], ddim_steps=20, prefix_ratio=0.3, seed=args.seed + idx_d
            )
            if res_d is None:
                di_full.append(np.zeros((64, 128), dtype=np.float32))
                di_suf.append(np.zeros((64, 128), dtype=np.float32))
            else:
                recon, pref_end, _ = res_d
                di_full.append(_render_diffink_traj_to_density64(recon))
                suf_seq = recon[max(1, int(pref_end)) :]
                di_suf.append(_render_diffink_traj_to_density64(suf_seq))
            cut_c = max(1, int(round(len(t["text"]) * 0.30)))
            suf_texts.append(t["text"][cut_c:])
        dt = time.time() - ts
        results["methods"]["DiffInk_ICLR26_Full30Prefix"] = _score_method("DiffInk (ICLR'26 Full+30%GT)", di_full, sec=dt)
        results["methods"]["DiffInk_ICLR26_Suffix70Gen"] = _score_method("DiffInk (ICLR'26 Suffix-70%)", di_suf, texts_override=suf_texts, sec=dt)
        for k in range(min(4, len(targets))):
            vis_rows.append((f"L{k}_DiffInk", _pad_to(di_full[k], 1024)))
        del di_runner
        torch.cuda.empty_cache()

    # 2. OpenWriting-v2 Stage 2A-v2 ms_rdfm (12.4M, 0% GT prefix, offline photo refs!)
    if args.stage2a_ckpt.exists():
        ck = torch.load(args.stage2a_ckpt, map_location="cpu", weights_only=False)
        m2a = InkFlowModel(InkFlowConfig.poc()).to(device)
        m2a.load_state_dict(ck.get("state_dict", ck), strict=True); m2a.eval()
        g_ren = CanonicalGlyphRenderer(canvas_size=64, inner_size=50)
        s2a_strips = []
        ts = time.time()
        with torch.no_grad():
            for idx, t in enumerate(targets):
                ref_np = np.stack(refs_by_writer[t["writer_id"]], axis=0)[:, None, :, :].astype(np.float32)
                st, sg = m2a.encode_style(torch.from_numpy(ref_np).unsqueeze(0).to(device), None)
                chs = [c for c in t["text"] if not c.isspace()]
                cans = np.stack([g_ren.render(c) for c in chs], axis=0)[:, None, :, :]
                c_t = torch.from_numpy(cans).to(device)
                gn = torch.Generator(device=device); gn.manual_seed(args.seed + idx * 31)
                ys = sample_ink_ode(
                    m2a, c_t, st.expand(len(chs), -1, -1), sg.expand(len(chs), -1),
                    steps=16, time_shift=2.5, cfg_scale=2.8, content_cfg_scale=1.8,
                    noise=torch.randn(c_t.shape, device=device, generator=gn),
                )[:, 0].cpu().numpy()
                # Tighten horizontal margins naturally
                pieces = []
                for g in ys:
                    xs = np.where(g.max(axis=0) > 0.05)[0]
                    pieces.append(g[:, max(0, int(xs[0]) - 2) : min(64, int(xs[-1]) + 3)] if xs.size > 0 else g[:, 12:52])
                line_s = np.concatenate(pieces, axis=1)
                s2a_strips.append(line_s[:, :1280])
        dt = time.time() - ts
        results["methods"]["OpenWriting_v2_Stage2A_Char"] = _score_method("OpenWriting-v2 S2A (12.4M)", s2a_strips, sec=dt)
        for k in range(min(4, len(targets))):
            vis_rows.append((f"L{k}_OW_S2A", _pad_to(s2a_strips[k], 1024)))
        del m2a; torch.cuda.empty_cache()

    # 3. OpenWriting-v2 Stage 3 Elastic 4x4 Continuous Line Model(s) (15.0M, 0% GT prefix, 0% GT width!)
    def _split_clauses(txt: str, max_ch: int) -> List[str]:
        if max_ch <= 0 or len(txt) <= max_ch:
            return [txt]
        out_segs: List[str] = []
        cur = ""
        for ch in txt:
            cur += ch
            if (ch in "，。、；：！？,.;!?" and len(cur) >= max(4, max_ch // 2)) or len(cur) >= max_ch:
                out_segs.append(cur)
                cur = ""
        if cur:
            if out_segs and len(cur) <= 2 and len(out_segs[-1]) + len(cur) <= max_ch + 2:
                out_segs[-1] += cur
            else:
                out_segs.append(cur)
        return out_segs

    def _run_elastic_eval(ckpt_p: Path, method_key: str, display_name: str, vis_tag: str, *, cfg_s: float, cfg_c: float, p_scale: float, p_floor: float, max_chunk: int, neatness: Optional[float] = None) -> None:
        ck3 = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        sd3 = ck3.get("state_dict", ck3)
        use_mono = isinstance(sd3, dict) and any(k.startswith("boundary_head.") for k in sd3.keys())
        use_neat = isinstance(sd3, dict) and any(k.startswith("unet.neatness_mlp.") for k in sd3.keys())
        m3 = ElasticInkFlowLineModel(ElasticLineConfig.base(use_monotonic_boundary=use_mono, use_neatness_cond=use_neat)).to(device)
        m3.load_state_dict(sd3, strict=True); m3.eval()
        coll = CanonicalSequenceCollator(canvas_height=64, font_size=44, x_margin_px=12.0)
        s3_strips = []
        paces_pred = []
        ts = time.time()
        with torch.no_grad():
            for idx, t in enumerate(targets):
                ref_np = np.stack(refs_by_writer[t["writer_id"]], axis=0)[:, None, :, :].astype(np.float32)
                st, sg = m3.encode_style(torch.from_numpy(ref_np).unsqueeze(0).to(device), None)
                p_raw = float(m3.predict_pacing(sg).item())
                p_eff = max(p_floor, p_raw * p_scale)
                paces_pred.append(p_eff)
                parts = _split_clauses(t["text"], max_chunk)
                if len(parts) == 1:
                    nat_w = coll.measure_natural_width(t["text"])
                    w_pred = float(np.clip(nat_w * p_eff, 64.0, 1248.0))
                    cw = max(128, min(1280, ((int(w_pred) + 40 + 15) // 16) * 16))
                    pack = coll.build_pack([t["text"]], [w_pred])
                    y = sample_elastic_line_ode(
                        m3, pack, st, sg, canvas_width=cw, steps=16, cfg_scale=cfg_s, content_cfg_scale=cfg_c, seed=args.seed + idx * 31, neatness=neatness
                    )[0, 0].cpu().numpy()
                    s3_strips.append(y)
                else:
                    segs = []
                    for j, seg_t in enumerate(parts):
                        nat_w = coll.measure_natural_width(seg_t)
                        w_pred = float(np.clip(nat_w * p_eff, 48.0, 1180.0))
                        cw = max(128, min(1280, ((int(w_pred) + 40 + 15) // 16) * 16))
                        ys = sample_elastic_line_ode(
                            m3, coll.build_pack([seg_t], [w_pred]), st, sg, canvas_width=cw, steps=16, cfg_scale=cfg_s, content_cfg_scale=cfg_c, seed=args.seed + idx * 31 + j, neatness=neatness
                        )[0, 0].cpu().numpy()
                        xs = np.where(ys.max(axis=0) > 0.05)[0]
                        segs.append(ys[:, max(0, int(xs[0]) - 5) : min(cw, int(xs[-1]) + 8)] if xs.size > 0 else ys[:, : int(w_pred) + 20])
                    s3_strips.append(np.concatenate(segs, axis=1)[:, :1280])
        dt = time.time() - ts
        res_m = _score_method(display_name, s3_strips, sec=dt)
        res_m["mean_pacing_used"] = round(float(np.mean(paces_pred)), 4)
        res_m["cfg_scale"] = cfg_s
        res_m["content_cfg_scale"] = cfg_c
        res_m["max_chunk_chars"] = max_chunk
        results["methods"][method_key] = res_m
        for k in range(min(4, len(targets))):
            vis_rows.append((f"L{k}_{vis_tag}", _pad_to(s3_strips[k], 1024)))
        del m3; torch.cuda.empty_cache()

    if args.stage3_ckpt and args.stage3_ckpt.exists():
        _run_elastic_eval(
            args.stage3_ckpt, "OpenWriting_v2_Stage3a_ElasticLine", "OpenWriting-v2 S3a Elastic (16k)", "OW_S3a",
            cfg_s=args.s3_cfg_scale, cfg_c=args.s3_content_cfg_scale, p_scale=args.s3_pacing_scale, p_floor=args.s3_pacing_floor, max_chunk=args.s3_max_chunk_chars,
        )
    if args.stage3b_ckpt and args.stage3b_ckpt.exists():
        _run_elastic_eval(
            args.stage3b_ckpt, "OpenWriting_v2_Stage3b_ElasticLine", "OpenWriting-v2 S3b Elastic (30k)", "OW_S3b",
            cfg_s=args.s3_cfg_scale, cfg_c=args.s3_content_cfg_scale, p_scale=args.s3_pacing_scale, p_floor=args.s3_pacing_floor, max_chunk=args.s3_max_chunk_chars,
        )
    if args.stage3c_ckpt and args.stage3c_ckpt.exists():
        _run_elastic_eval(
            args.stage3c_ckpt, "OpenWriting_v2_Stage3c_MonoElastic", "OpenWriting-v2 S3c MonoElastic (44k)", "OW_S3c",
            cfg_s=args.s3_cfg_scale, cfg_c=args.s3_content_cfg_scale, p_scale=args.s3_pacing_scale, p_floor=args.s3_pacing_floor, max_chunk=args.s3_max_chunk_chars,
        )
    if args.stage3d_ckpt and args.stage3d_ckpt.exists():
        _run_elastic_eval(
            args.stage3d_ckpt, "OpenWriting_v2_Stage3d_NeatElastic", f"OpenWriting-v2 S3d Neat={args.s3d_neatness:.2f}", "OW_S3d",
            cfg_s=args.s3_cfg_scale, cfg_c=args.s3_content_cfg_scale, p_scale=args.s3_pacing_scale, p_floor=args.s3_pacing_floor, max_chunk=args.s3_max_chunk_chars,
            neatness=float(args.s3d_neatness),
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _save_line_visual_collage(vis_rows, args.out_dir / "track_a_vs_diffink_visual.png")
    (args.out_dir / "track_a_vs_diffink_summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved Track A DiffInk comparison to {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
