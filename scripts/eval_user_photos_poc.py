"""Evaluate trained InkFlow v2 PoC checkpoints directly on real casual user handwriting photos.

Uses the cleaned v2 `ReferencePreprocessor` (zero ruled-line bars!) to extract real character
ink fields from user photos (`NEW` ruled 行楷 photo, `OLD` blank-paper poem photo), supports
both transcript-free mode (`ref_canons=None`) and OCR-assisted content-normalized mode, and
produces side-by-side visual comparison grids for held-out characters + regression phrases
(`胡世豪废物胡世豪牛逼`, `实体经济发展高制造业智能`).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch

from openwriting.data.hwdb_pairs import CanonicalGlyphRenderer, normalize_gnt_to_ink_field
from openwriting.enrollment.preprocess import ReferencePreprocessor
from openwriting.models.inkflow import (
    AffineBiometricBaseline,
    InkFlowConfig,
    InkFlowModel,
    sample_ink_ode,
)


def extract_clean_ink_patches_from_photo(
    photo_path: str | Path,
    *,
    max_patches: int = 32,
    canvas_size: int = 128,
) -> np.ndarray:
    """Extract clean `128x128` ink-density patches `[N, 1, H, W]` from a casual phone photo."""
    pre = ReferencePreprocessor(segmentation_mode="classical", rectify=False, max_patches=max_patches)
    batch = pre(str(photo_path))
    n_valid = int(batch.valid.sum().item())
    if n_valid == 0:
        raise ValueError(f"Zero valid handwriting patches extracted from {photo_path}")

    hw = batch.handwriting[0, :n_valid, 0].detach().cpu().numpy()  # [N, 96, 96] in [0, 1]
    out: List[np.ndarray] = []
    for patch in hw:
        # Peak-normalize phone-photo ink density to match CASIA [0, 1] dark-ink contrast!
        peak = max(float(np.percentile(patch, 99.0)), 0.22)
        p_norm = np.clip((patch - 0.04) / max(peak - 0.04, 0.15), 0.0, 1.0)
        gray_u8 = np.clip((1.0 - p_norm) * 255.0, 0, 255).astype(np.uint8)
        field, meta = normalize_gnt_to_ink_field(gray_u8, canvas_size=canvas_size, inner_size=int(canvas_size * 0.81))
        if meta["ink_mass"] >= 0.015:
            out.append(field)
    if not out:
        raise ValueError(f"All extracted patches were empty for {photo_path}")
    return np.stack(out, axis=0)[:, None, :, :].astype(np.float32)


def _try_ocr_patches(patches_density: np.ndarray) -> Tuple[Optional[np.ndarray], List[str]]:
    """Transcribe isolated patches via RapidOCR (using sharp 128px->48px contrast boost)
    for content-normalized encoding."""
    try:
        from rapidocr_onnxruntime import RapidOCR

        ocr = RapidOCR()
    except Exception:
        return None, [""] * len(patches_density)

    rec_fn = getattr(ocr, "text_rec", None) or getattr(ocr, "text_recognizer", None)
    canvas_res = patches_density.shape[-1]
    renderer = CanonicalGlyphRenderer(canvas_size=canvas_res, inner_size=int(round(canvas_res * 0.78)))
    canons: List[np.ndarray] = []
    has_mask: List[bool] = []
    texts: List[str] = []
    for p in patches_density[:, 0]:
        # Adaptive peak normalization so light pen ink in phone photos reads crisply in PaddleOCR
        peak = max(float(np.percentile(p, 99.0)), 0.25)
        p_norm = np.clip(p / peak, 0.0, 1.0)
        img_u8 = np.clip((1.0 - p_norm) * 255.0, 0, 255).astype(np.uint8)
        h, w = img_u8.shape
        margin = max(8, h // 6)
        pad = np.full((h + 2 * margin, w + 2 * margin), 255, dtype=np.uint8)
        pad[margin : margin + h, margin : margin + w] = img_u8
        pil48 = Image.fromarray(pad, mode="L").resize((48, 48), Image.Resampling.BICUBIC)
        rgb48 = np.stack([np.asarray(pil48)] * 3, axis=-1)
        if rec_fn is not None:
            res, _ = rec_fn([rgb48])
        else:
            res, _ = ocr(rgb48, use_det=False, use_cls=False, use_rec=True)
        ch = ""
        if res:
            txt = str(res[0][0]).strip()
            score = float(res[0][1]) if len(res[0]) > 1 else 0.0
            if len(txt) == 1 and "\u4e00" <= txt <= "\u9fff" and score >= 0.20:
                ch = txt
        texts.append(ch)
        if ch:
            canons.append(renderer.render(ch))
            has_mask.append(True)
        else:
            canons.append(np.zeros_like(p))
            has_mask.append(False)

    if not any(has_mask):
        return None, texts
    return np.stack(canons, axis=0)[:, None, :, :].astype(np.float32), texts


def load_inkflow_checkpoint(ckpt_path: Path, device: torch.device) -> Tuple[InkFlowModel, float, int]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    preset = str(ck.get("preset", "poc"))
    cfg = (
        InkFlowConfig.tiny()
        if preset == "tiny"
        else InkFlowConfig.full()
        if preset == "full"
        else InkFlowConfig.poc()
    )
    model = InkFlowModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    time_shift = float(ck.get("loss_cfg", {}).get("time_shift", 2.5))
    resolution = int(ck.get("resolution", 64))
    return model, time_shift, resolution


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True, help="Pairs name=path.pt")
    ap.add_argument("--photos", nargs="+", required=True, help="Pairs tag=image_path")
    ap.add_argument("--text", type=str, default="胡世豪废物牛逼实体经济")
    ap.add_argument("--out-png", type=Path, default=Path("runs/inkflow_poc/user_photos_compare.png"))
    ap.add_argument("--ode-steps", type=int, default=16)
    ap.add_argument("--cfg-scale", type=float, default=3.0)
    ap.add_argument("--content-cfg-scale", type=float, default=1.8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    chars = [ch for ch in args.text if not ch.isspace()]

    models: Dict[str, Tuple[InkFlowModel, float, int]] = {}
    for spec in args.ckpts:
        name, path_str = spec.split("=", 1)
        models[name] = load_inkflow_checkpoint(Path(path_str), device)

    canvas_res = next(iter(models.values()))[2]
    renderer = CanonicalGlyphRenderer(canvas_size=canvas_res, inner_size=int(round(canvas_res * 0.78)))
    target_canons_np = np.stack([renderer.render(ch) for ch in chars], axis=0)[:, None, :, :]
    target_canons = torch.from_numpy(target_canons_np).to(device)

    # Fixed identical Gaussian noise per char across ALL photos & models!
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    shared_noise = torch.randn(target_canons.shape, device=device, generator=gen)

    rows: List[Tuple[str, List[np.ndarray]]] = [("Canonical", [c[0] for c in target_canons_np])]
    b1 = AffineBiometricBaseline()

    for p_spec in args.photos:
        tag, p_str = p_spec.split("=", 1)
        patches = extract_clean_ink_patches_from_photo(p_str, max_patches=24, canvas_size=canvas_res)
        canons_ocr, txts = _try_ocr_patches(patches)
        n_ocr = sum(1 for t in txts if t)
        print(f"[photo {tag}] extracted {len(patches)} clean patches, OCR matched {n_ocr}: {''.join(t for t in txts if t)}", flush=True)

        ref_i = torch.from_numpy(patches[:20]).unsqueeze(0).to(device)
        if canons_ocr is not None:
            ref_c = torch.from_numpy(canons_ocr[:20]).unsqueeze(0).to(device)
            has_c = torch.tensor([[bool(t) for t in txts[:20]]], device=device, dtype=torch.bool)
            # B1 affine baseline on matched OCR pairs
            matched_idx = [i for i, t in enumerate(txts[:20]) if t]
            if matched_idx:
                b1_imgs = [
                    b1.generate(tc, patches[matched_idx], canons_ocr[matched_idx])
                    for tc in target_canons_np
                ]
                rows.append((f"{tag}|B1_affine", b1_imgs))
        else:
            ref_c, has_c = None, None

        for m_name, (mdl, t_shift, _res) in models.items():
            # Evaluate BOTH transcript-free AND OCR-normalized if OCR matched >= 4 chars
            st_nf, sg_nf = mdl.encode_style(ref_i, None)
            st_nf_b = st_nf.expand(len(chars), -1, -1)
            sg_nf_b = sg_nf.expand(len(chars), -1)
            out_nf = sample_ink_ode(
                mdl,
                target_canons,
                st_nf_b,
                sg_nf_b,
                steps=args.ode_steps,
                time_shift=t_shift,
                cfg_scale=args.cfg_scale,
                content_cfg_scale=args.content_cfg_scale,
                noise=shared_noise,
            )
            rows.append((f"{tag}|{m_name}(noOCR)", [x[0] for x in out_nf.cpu().numpy()]))

            if ref_c is not None and has_c is not None and int(has_c.sum().item()) >= 4:
                st_oc, sg_oc = mdl.encode_style(ref_i, ref_c, has_canon=has_c)
                st_oc_b = st_oc.expand(len(chars), -1, -1)
                sg_oc_b = sg_oc.expand(len(chars), -1)
                out_oc = sample_ink_ode(
                    mdl,
                    target_canons,
                    st_oc_b,
                    sg_oc_b,
                    steps=args.ode_steps,
                    time_shift=t_shift,
                    cfg_scale=args.cfg_scale,
                    content_cfg_scale=args.content_cfg_scale,
                    noise=shared_noise,
                )
                rows.append((f"{tag}|{m_name}(OCR)", [x[0] for x in out_oc.cpu().numpy()]))

    # Render crisp collage
    cell = 112
    pad = 6
    label_w = 210
    w = label_w + len(chars) * (cell + pad) + pad
    h = len(rows) * (cell + pad) + pad
    canvas = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    for r_i, (lbl, imgs) in enumerate(rows):
        y = pad + r_i * (cell + pad)
        draw.text((8, y + cell // 2 - 8), lbl[:28], fill=(20, 24, 34))
        for c_i, im in enumerate(imgs):
            x = label_w + pad + c_i * (cell + pad)
            vis = np.clip((1.0 - np.asarray(im, dtype=np.float32)) * 255.0, 0, 255).astype(np.uint8)
            pil = Image.fromarray(vis, mode="L").convert("RGB").resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(pil, (x, y))

    args.out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out_png)
    print(f"[saved] {args.out_png}", flush=True)


if __name__ == "__main__":
    main()
