"""OpenWriting-v2 48-hour / 30-CU PoC Trainer & 6-Gate Evaluator (RDFM vs B3-Origin / M2 / B1 / B2).

Supports:
1. Local RTX 3070 micro-overfit check (`--micro-overfit`, 8 writers, zero Colab CU!) proving
   reference conditioning, non-zero swap sensitivity, and time-propagation before full PoC.
2. Exact FLOP/data/init-matched Colab A100 PoC comparing:
   - `B1` (Affine stats)
   - `B2` (Gen-Train nearest-neighbor retrieval)
   - `B3-Origin` (Standard FM with identical t=0 oversampling & pairs, lambda_origin = 0)
   - `M1` (`RDFM`: unbiased shared-origin t=0 differential FM)
   - `M2` (`wdfm_biased`: biased t>0 shared-noise diagnostic)
   - `M3` (`ind_diff`: unbiased independent-noise t>0 extension)
3. Strict 5-way leakage-free evaluation using an `IndependentStyleJudge` trained ONLY on
   `judge_train` and calibrated ONLY on `judge_calib`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader

from openwriting.benchmark import (
    IndependentStyleJudge,
    JudgeConfig,
    canonicalize_affine_for_gate3,
    eval_gate1_content_integrity,
    eval_gate2_writer_swap,
    eval_gate3_post_affine_swap,
    eval_gate4_directional_alignment,
    eval_gate5_content_leakage_and_diversity,
    train_independent_judge,
)
from openwriting.data.hwdb_pairs import (
    HWDBContentMatchedPairDataset,
    HWDBShardStore,
)
from openwriting.models.inkflow import (
    AffineBiometricBaseline,
    InkFlowConfig,
    InkFlowModel,
    NearestNeighborRetrievalBaseline,
    RDFMConfig,
    compute_pairwise_flow_loss,
    measure_time_sensitivity,
    sample_ink_ode,
)


def _build_rapidocr_fn():
    """Return single-char OCR callable using RapidOCR text_recognizer if installed, else None."""
    try:
        from rapidocr_onnxruntime import RapidOCR

        ocr = RapidOCR()
    except Exception:
        return None

    rec_fn = getattr(ocr, "text_rec", None) or getattr(ocr, "text_recognizer", None)

    def _ocr(ink: np.ndarray) -> str:
        arr = np.asarray(ink, dtype=np.float32).squeeze()
        # Slightly boost stroke contrast for printed-trained PaddleOCR recognizer
        u8 = np.clip((1.0 - np.clip(arr * 1.25, 0.0, 1.0)) * 255.0, 0, 255).astype(np.uint8)
        h, w = u8.shape
        pad = np.full((h + 20, w + 20), 255, dtype=np.uint8)
        pad[10 : 10 + h, 10 : 10 + w] = u8
        pil48 = Image.fromarray(pad, mode="L").resize((48, 48), Image.Resampling.BICUBIC)
        rgb48 = np.stack([np.asarray(pil48)] * 3, axis=-1)
        if rec_fn is not None:
            res, _ = rec_fn([rgb48])
        else:
            res, _ = ocr(rgb48, use_det=False, use_cls=False, use_rec=True)
        if not res:
            return ""
        return str(res[0][0]).strip()

    return _ocr


def _build_affine_store_copy(store: HWDBShardStore) -> HWDBShardStore:
    """Return an in-memory copy of `store` with pre-frozen Gate-3 affine canonicalization applied."""
    sub = object.__new__(HWDBShardStore)
    sub.path = store.path
    norm_imgs = np.stack(
        [
            np.clip(np.round(canonicalize_affine_for_gate3(im.astype(np.float32) / 255.0) * 255.0), 0, 255).astype(np.uint8)
            for im in store.images
        ],
        axis=0,
    )
    sub.images = norm_imgs
    sub.writer_idx = store.writer_idx
    sub.char_idx = store.char_idx
    sub.meta = store.meta
    sub.writers = list(store.writers)
    sub.chars = list(store.chars)
    sub.split_name = f"{store.split_name}_affine"
    sub.canvas_size = store.canvas_size
    sub.renderer = store.renderer
    sub.canonical_glyphs = store.canonical_glyphs
    sub.by_writer = store.by_writer
    sub.by_char = store.by_char
    sub.by_wc = store.by_wc
    sub.pairable_chars = store.pairable_chars
    return sub


class _IsolatedHCCR(torch.nn.Module):
    """Lightweight isolated Chinese character classifier trained STRICTLY on `judge_train`."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, stride=2, padding=1, bias=False),  # 32x32
            torch.nn.BatchNorm2d(32),
            torch.nn.SiLU(),
            torch.nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),  # 16x16
            torch.nn.BatchNorm2d(64),
            torch.nn.SiLU(),
            torch.nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),  # 8x8
            torch.nn.BatchNorm2d(128),
            torch.nn.SiLU(),
            torch.nn.Conv2d(128, 128, 3, stride=2, padding=1, bias=False),  # 4x4
            torch.nn.BatchNorm2d(128),
            torch.nn.SiLU(),
            torch.nn.AdaptiveAvgPool2d((4, 4)),  # preserves 4x4 radical spatial topology!
            torch.nn.Flatten(),
            torch.nn.Dropout(0.20),
            torch.nn.Linear(128 * 16, 384),
            torch.nn.SiLU(),
            torch.nn.Dropout(0.15),
            torch.nn.Linear(384, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x * 2.0 - 1.0)


def train_isolated_hccr(
    j_train: HWDBShardStore,
    j_calib: HWDBShardStore,
    *,
    steps: int = 1200,
    batch_size: int = 128,
    device: torch.device = torch.device("cuda"),
    seed: int = 2029,
) -> tuple[_IsolatedHCCR, float]:
    """Train a strictly isolated HCCR character recognizer ONLY on `judge_train` writers."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = _IsolatedHCCR(j_train.num_chars).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=5e-5)
    n_tot = len(j_train.images)
    model.train()
    for _ in range(steps):
        idx = rng.integers(0, n_tot, size=batch_size)
        x = torch.from_numpy(j_train.images[idx].astype(np.float32) / 255.0).unsqueeze(1).to(device)
        y = torch.from_numpy(j_train.char_idx[idx]).long().to(device)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    # Calibrate on strictly unseen judge_calib writers, mapping j_calib.chars -> j_train.chars
    # explicitly so differing per-shard vocabulary orders NEVER corrupt top-1 accuracy!
    train_c2i = {ch: idx for idx, ch in enumerate(j_train.chars)}
    calib_to_train = np.asarray([train_c2i.get(ch, -1) for ch in j_calib.chars], dtype=np.int64)
    hits = 0
    total = 0
    with torch.no_grad():
        for i in range(0, len(j_calib.images), 256):
            raw_y = j_calib.char_idx[i : i + 256]
            mapped_y = calib_to_train[raw_y]
            valid = mapped_y >= 0
            if not np.any(valid):
                continue
            x = torch.from_numpy(j_calib.images[i : i + 256][valid].astype(np.float32) / 255.0).unsqueeze(1).to(device)
            pred = model(x).argmax(dim=-1).cpu().numpy()
            hits += int((pred == mapped_y[valid]).sum())
            total += int(valid.sum())
    return model, float(hits) / float(max(total, 1))


def _make_hccr_fn(hccr: _IsolatedHCCR, chars: Sequence[str], device: torch.device):
    char_list = list(chars)

    @torch.no_grad()
    def _fn(ink: np.ndarray) -> str:
        arr = np.asarray(ink, dtype=np.float32).squeeze()
        t = torch.from_numpy(arr[None, None, :, :]).to(device=device, dtype=torch.float32)
        idx = int(hccr(t).argmax(dim=-1).item())
        return char_list[idx] if 0 <= idx < len(char_list) else ""

    return _fn


def _resize_store_resolution(store: HWDBShardStore, target_size: int) -> HWDBShardStore:
    """Downsample an in-memory HWDBShardStore cleanly to `target_size x target_size`."""
    if target_size <= 0 or target_size == store.canvas_size:
        return store
    imgs_t = torch.from_numpy(store.images).float().unsqueeze(1) / 255.0
    imgs_r = torch.nn.functional.interpolate(
        imgs_t, size=(target_size, target_size), mode="area"
    ).squeeze(1)
    can_t = torch.from_numpy(store.canonical_glyphs).float().unsqueeze(1)
    can_r = torch.nn.functional.interpolate(
        can_t, size=(target_size, target_size), mode="area"
    ).squeeze(1)
    store.images = np.clip(np.round(imgs_r.numpy() * 255.0), 0, 255).astype(np.uint8)
    store.canonical_glyphs = can_r.numpy().astype(np.float32)
    store.canvas_size = int(target_size)
    return store


def _subset_store_writers(store: HWDBShardStore, max_writers: int) -> HWDBShardStore:
    """Create an in-memory writer-restricted view of HWDBShardStore for fast micro-overfit checks."""
    if max_writers <= 0 or max_writers >= len(store.writers):
        return store
    keep_w = list(range(max_writers))
    keep_mask = np.isin(store.writer_idx, keep_w)
    sub = object.__new__(HWDBShardStore)
    sub.path = store.path
    sub.images = store.images[keep_mask]
    sub.writer_idx = store.writer_idx[keep_mask]
    sub.char_idx = store.char_idx[keep_mask]
    sub.meta = store.meta[keep_mask]
    sub.writers = list(store.writers[:max_writers])
    sub.chars = list(store.chars)
    sub.split_name = f"{store.split_name}_sub{max_writers}"
    sub.canvas_size = store.canvas_size
    sub.renderer = store.renderer
    sub.canonical_glyphs = store.canonical_glyphs
    sub.by_writer = {}
    sub.by_char = {}
    sub.by_wc = {}
    for idx in range(len(sub.writer_idx)):
        w_i = int(sub.writer_idx[idx])
        c_i = int(sub.char_idx[idx])
        sub.by_writer.setdefault(w_i, []).append(idx)
        sub.by_char.setdefault(c_i, []).append((w_i, idx))
        sub.by_wc[(w_i, c_i)] = idx
    sub.pairable_chars = sorted(c for c, items in sub.by_char.items() if len(items) >= 2)
    return sub


def _save_visual_grid(
    rows: Sequence[tuple[str, Sequence[np.ndarray]]],
    out_path: Path,
    cell: int = 128,
) -> Path:
    n_rows = len(rows)
    n_cols = max(len(imgs) for _, imgs in rows) if rows else 0
    label_w = 180
    pad = 6
    w = label_w + n_cols * (cell + pad) + pad
    h = n_rows * (cell + pad) + pad
    canvas = Image.new("RGB", (w, h), (248, 248, 248))
    draw = ImageDraw.Draw(canvas)
    for r_idx, (lbl, imgs) in enumerate(rows):
        y = pad + r_idx * (cell + pad)
        draw.text((8, y + cell // 2 - 8), lbl[:24], fill=(20, 24, 34))
        for c_idx, im in enumerate(imgs):
            x = label_w + pad + c_idx * (cell + pad)
            arr = np.asarray(im, dtype=np.float32).squeeze()
            # Convert density [0=bg, 1=ink] -> visual grayscale [255=white paper, 0=black ink]
            vis = np.clip((1.0 - arr) * 255.0, 0, 255).astype(np.uint8)
            pil = Image.fromarray(vis, mode="L").convert("RGB")
            if pil.size != (cell, cell):
                pil = pil.resize((cell, cell), Image.Resampling.BICUBIC)
            canvas.paste(pil, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def train_one_model(
    mode: str,
    train_store: HWDBShardStore,
    *,
    preset: str = "poc",
    steps: int = 2000,
    batch_size: int = 16,
    num_refs: int = 20,
    lr: float = 3e-4,
    origin_prob: float = 0.25,
    lambda_origin: float = 2.0,
    lambda_pos_diff: float = 1.0,
    time_shift: float = 2.5,
    use_bf16: bool = True,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
    num_workers: int = 0,
    out_dir: Path = Path("runs/inkflow_poc"),
    init_state_dict: Optional[Dict[str, torch.Tensor]] = None,
) -> tuple[InkFlowModel, Dict[str, object]]:
    """Train one InkFlow model under an exact controlled LossMode."""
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
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict, strict=True)

    loss_cfg = RDFMConfig(
        mode=mode,  # type: ignore[arg-type]
        origin_prob=origin_prob,
        lambda_origin=lambda_origin,
        lambda_pos_diff=lambda_pos_diff,
        style_cfg_drop_prob=0.10,
        content_cfg_drop_prob=0.10,
        time_shift=time_shift,
    )

    ds = HWDBContentMatchedPairDataset(
        train_store,
        num_refs=num_refs,
        epoch_length=max(steps * batch_size + batch_size, 256),
        matched_support_chars=True,
        seed=seed,
    )
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    warmup_steps = min(100, max(10, steps // 10))

    def _lr_lambda(s: int) -> float:
        if s < warmup_steps:
            return float(s + 1) / float(max(warmup_steps, 1))
        prog = float(s - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * min(max(prog, 0.0), 1.0))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    # Dynamic warm-ramped EMA weights for clean, speckle-free ODE sampling
    ema_max_decay = 0.995 if steps >= 2000 else 0.99
    ema_sd = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    amp_enabled = bool(use_bf16 and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 101)

    t0 = time.time()
    history: List[Dict[str, float]] = []
    model.train()
    it = iter(loader)
    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)

        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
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

        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            elapsed = time.time() - t0
            rec = dict(out.metrics)
            rec["step"] = float(step)
            rec["grad_norm"] = grad_norm
            rec["sec_per_step"] = elapsed / float(step)
            history.append(rec)
            print(
                f"[{mode}] step {step}/{steps} | loss={rec['loss_total']:.4f} "
                f"fm={rec['loss_fm']:.4f} diff={rec['loss_diff']:.4f} "
                f"diff_cos={rec['diff_cos']:.3f} s3={rec.get('diff_cos_s3', 0.0):.3f} "
                f"s6={rec.get('diff_cos_s6', 0.0):.3f} rho_t={rec['rho_target']:.1f} "
                f"({rec['sec_per_step']:.3f}s/step)",
                flush=True,
            )

    elapsed_total = time.time() - t0
    raw_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Load EMA weights into returned model for evaluation & default inference
    model.load_state_dict({k: v.to(device=device) for k, v in ema_sd.items()}, strict=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{mode}_ckpt.pt"
    torch.save(
        {
            "mode": mode,
            "preset": preset,
            "resolution": int(train_store.canvas_size),
            "steps": steps,
            "seed": seed,
            "params": model.count_parameters(),
            "state_dict": {k: v.cpu() for k, v in ema_sd.items()},
            "raw_state_dict": raw_sd,
            "loss_cfg": asdict(loss_cfg),
            "elapsed_sec": elapsed_total,
            "sec_per_step": elapsed_total / float(max(steps, 1)),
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
        "final_metrics": history[-1] if history else {},
    }


@torch.no_grad()
def evaluate_poc_on_dev(
    models: Dict[str, InkFlowModel],
    gen_train_store: HWDBShardStore,
    eval_store: HWDBShardStore,
    judge: IndependentStyleJudge,
    *,
    judge_affine: Optional[IndependentStyleJudge] = None,
    hccr_fn=None,
    num_eval_pairs: int = 64,
    num_refs: int = 20,
    ode_steps: int = 16,
    time_shift: float = 2.5,
    cfg_scale: float = 1.0,
    content_cfg_scale: float = 1.0,
    device: torch.device = torch.device("cuda"),
    out_dir: Path = Path("runs/inkflow_poc"),
    grid_name: str = "poc_visual_compare.png",
    seed: int = 777,
) -> Dict[str, object]:
    """Run all automated PoC gates (Gate 1-5 + time-sensitivity) identically across B1/B2/models."""
    ds_eval = HWDBContentMatchedPairDataset(
        eval_store,
        num_refs=num_refs,
        epoch_length=num_eval_pairs,
        matched_support_chars=True,
        seed=seed,
        deterministic=True,
    )

    b1 = AffineBiometricBaseline()
    b2 = NearestNeighborRetrievalBaseline(gen_train_store)

    # Pre-collect deterministic evaluation items & fixed starting noises
    items = [ds_eval[i] for i in range(num_eval_pairs)]
    writer_ids_a = [eval_store.writers[int(it["writer_a_idx"])] for it in items]
    writer_ids_b = [eval_store.writers[int(it["writer_b_idx"])] for it in items]
    pair_keys = [f"{wa}__{wb}" for wa, wb in zip(writer_ids_a, writer_ids_b)]
    target_chars = [eval_store.chars[int(it["char_idx"])] for it in items]
    real_a = [it["target_a"].numpy()[0] for it in items]
    real_b = [it["target_b"].numpy()[0] for it in items]
    canons = [it["target_canon"].numpy()[0] for it in items]

    results: Dict[str, object] = {}
    ocr_fn = _build_rapidocr_fn()
    gate3_judge = judge_affine if judge_affine is not None else judge
    if ocr_fn is not None:
        results["real_gt_gate1_rapidocr"] = eval_gate1_content_integrity(
            real_a + real_b, target_chars + target_chars, ocr_fn=ocr_fn
        )
    if hccr_fn is not None:
        results["real_gt_gate1_hccr"] = eval_gate1_content_integrity(
            real_a + real_b, target_chars + target_chars, ocr_fn=hccr_fn
        )

    # --- Evaluate B1 (Affine Stats) & B2 (Gen-Train Retrieval) ---
    b1_a, b1_b, b2_a, b2_b = [], [], [], []
    for it, ch in zip(items, target_chars):
        tc = it["target_canon"].numpy()
        ra_i, ra_c = it["ref_a_imgs"].numpy(), it["ref_a_canons"].numpy()
        rb_i, rb_c = it["ref_b_imgs"].numpy(), it["ref_b_canons"].numpy()
        b1_a.append(b1.generate(tc, ra_i, ra_c))
        b1_b.append(b1.generate(tc, rb_i, rb_c))
        ret_a, _ = b2.retrieve(ch, ra_i, ra_c)
        ret_b, _ = b2.retrieve(ch, rb_i, rb_c)
        b2_a.append(ret_a if ret_a is not None else tc[0])
        b2_b.append(ret_b if ret_b is not None else tc[0])

    for name, ga, gb in (("B1_affine", b1_a, b1_b), ("B2_retrieval", b2_a, b2_b)):
        g2 = eval_gate2_writer_swap(
            judge, writer_ids_a + writer_ids_b, real_a + real_b, ga + gb, gb + ga, device=device
        )
        g3 = eval_gate3_post_affine_swap(
            gate3_judge, writer_ids_a + writer_ids_b, real_a + real_b, ga + gb, gb + ga, device=device
        )
        g4 = eval_gate4_directional_alignment(
            judge, pair_keys, real_a, real_b, ga, gb, device=device
        )
        results[name] = {"gate2_swap": g2, "gate3_post_affine": g3, "gate4_alignment": g4}

    # --- Evaluate neural InkFlow models on IDENTICAL starting noise per pair! ---
    t_can_all = torch.stack([it["target_canon"] for it in items], dim=0).to(device)
    ref_a_i = torch.stack([it["ref_a_imgs"] for it in items], dim=0).to(device)
    ref_a_c = torch.stack([it["ref_a_canons"] for it in items], dim=0).to(device)
    ref_b_i = torch.stack([it["ref_b_imgs"] for it in items], dim=0).to(device)
    ref_b_c = torch.stack([it["ref_b_canons"] for it in items], dim=0).to(device)
    t_ra_all = torch.stack([it["target_a"] for it in items], dim=0).to(device)
    t_rb_all = torch.stack([it["target_b"] for it in items], dim=0).to(device)

    noise_gen = torch.Generator(device=device)
    noise_gen.manual_seed(seed + 555)
    shared_noise = torch.randn(t_can_all.shape, device=device, dtype=t_can_all.dtype, generator=noise_gen)

    # Also construct disjoint-text second support set for writer A for Gate 5 LeakRatio
    rng_g5 = np.random.default_rng(seed + 888)
    ref_a2_i_list, ref_a2_c_list = [], []
    for it in items:
        wa = int(it["writer_a_idx"])
        c_id = int(it["char_idx"])
        r2_i, r2_c, _ = eval_store.sample_support_for_writer(wa, c_id, num_refs, rng_g5)
        ref_a2_i_list.append(torch.from_numpy(r2_i))
        ref_a2_c_list.append(torch.from_numpy(r2_c))
    ref_a2_i = torch.stack(ref_a2_i_list, dim=0).to(device)
    ref_a2_c = torch.stack(ref_a2_c_list, dim=0).to(device)

    vis_rows: List[tuple[str, Sequence[np.ndarray]]] = [
        ("Canonical", canons[:8]),
        ("Real_A", real_a[:8]),
        ("Real_B", real_b[:8]),
        ("B1_Affine_A", b1_a[:8]),
        ("B1_Affine_B", b1_b[:8]),
    ]

    for m_name, model in models.items():
        model.eval()
        ga_list: List[np.ndarray] = []
        gb_list: List[np.ndarray] = []
        bs = 16
        for i in range(0, num_eval_pairs, bs):
            j = min(num_eval_pairs, i + bs)
            sta, sga = model.encode_style(ref_a_i[i:j], ref_a_c[i:j])
            stb, sgb = model.encode_style(ref_b_i[i:j], ref_b_c[i:j])
            ya = sample_ink_ode(
                model,
                t_can_all[i:j],
                sta,
                sga,
                steps=ode_steps,
                time_shift=time_shift,
                cfg_scale=cfg_scale,
                content_cfg_scale=content_cfg_scale,
                noise=shared_noise[i:j],
            )
            yb = sample_ink_ode(
                model,
                t_can_all[i:j],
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

        g1 = eval_gate1_content_integrity(ga_list + gb_list, target_chars + target_chars, ocr_fn=ocr_fn)
        g1_hccr = (
            eval_gate1_content_integrity(ga_list + gb_list, target_chars + target_chars, ocr_fn=hccr_fn)
            if hccr_fn is not None
            else None
        )
        g2 = eval_gate2_writer_swap(
            judge, writer_ids_a + writer_ids_b, real_a + real_b, ga_list + gb_list, gb_list + ga_list, device=device
        )
        g3 = eval_gate3_post_affine_swap(
            gate3_judge, writer_ids_a + writer_ids_b, real_a + real_b, ga_list + gb_list, gb_list + ga_list, device=device
        )
        g4 = eval_gate4_directional_alignment(
            judge, pair_keys, real_a, real_b, ga_list, gb_list, device=device
        )
        k_g5 = min(16, num_eval_pairs)
        # ODE step stability sweep (8 / 16 / 32 steps) on shared starting noise
        ode_sweep: Dict[str, Dict[str, float]] = {}
        sta0, sga0 = model.encode_style(ref_a_i[:k_g5], ref_a_c[:k_g5])
        stb0, sgb0 = model.encode_style(ref_b_i[:k_g5], ref_b_c[:k_g5])
        for n_ode in (8, 16, 32):
            ya_s = sample_ink_ode(
                model,
                t_can_all[:k_g5],
                sta0,
                sga0,
                steps=n_ode,
                time_shift=time_shift,
                cfg_scale=cfg_scale,
                content_cfg_scale=content_cfg_scale,
                noise=shared_noise[:k_g5],
            )
            yb_s = sample_ink_ode(
                model,
                t_can_all[:k_g5],
                stb0,
                sgb0,
                steps=n_ode,
                time_shift=time_shift,
                cfg_scale=cfg_scale,
                content_cfg_scale=content_cfg_scale,
                noise=shared_noise[:k_g5],
            )
            g2_s = eval_gate2_writer_swap(
                judge,
                writer_ids_a[:k_g5] + writer_ids_b[:k_g5],
                real_a[:k_g5] + real_b[:k_g5],
                list(ya_s.cpu().numpy()[:, 0]) + list(yb_s.cpu().numpy()[:, 0]),
                list(yb_s.cpu().numpy()[:, 0]) + list(ya_s.cpu().numpy()[:, 0]),
                device=device,
            )
            ode_sweep[str(n_ode)] = {
                "swap_win_rate": g2_s["win_rate"],
                "mean_margin": g2_s["mean_margin"],
                "l1_diff_ab": float((ya_s - yb_s).abs().mean().item()),
            }
        g5 = eval_gate5_content_leakage_and_diversity(
            model,
            judge,
            t_can_all[:k_g5],
            ref_a_i[:k_g5],
            ref_a_c[:k_g5],
            ref_a2_i[:k_g5],
            ref_a2_c[:k_g5],
            ref_b_i[:k_g5],
            ref_b_c[:k_g5],
            steps=ode_steps,
            seed=seed,
        )
        t_sens = measure_time_sensitivity(
            model,
            t_can_all[:k_g5],
            sta0,
            sga0,
            stb0,
            sgb0,
            target_a=t_ra_all[:k_g5],
            target_b=t_rb_all[:k_g5],
        )
        results[m_name] = {
            "gate1_content": g1,
            "gate1_hccr": g1_hccr,
            "gate2_swap": g2,
            "gate3_post_affine": g3,
            "gate4_alignment": g4,
            "ode_step_sweep": ode_sweep,
            "gate5_leakage": g5,
            "time_sensitivity": t_sens,
        }
        vis_rows.append((f"{m_name}_A", ga_list[:8]))
        vis_rows.append((f"{m_name}_B", gb_list[:8]))

    grid_path = _save_visual_grid(vis_rows, out_dir / grid_name)
    results["visual_grid"] = str(grid_path)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-shard", type=Path, required=True)
    ap.add_argument("--dev-shard", type=Path, required=True)
    ap.add_argument("--judge-train-shard", type=Path, required=True)
    ap.add_argument("--judge-calib-shard", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("runs/inkflow_poc"))
    ap.add_argument("--preset", choices=("tiny", "poc", "full"), default="poc")
    ap.add_argument("--modes", nargs="+", default=["b3_origin", "rdfm"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--judge-steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-refs", type=int, default=20)
    ap.add_argument("--num-eval-pairs", type=int, default=64)
    ap.add_argument("--ode-steps", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--origin-prob", type=float, default=0.25)
    ap.add_argument("--lambda-origin", type=float, default=2.0)
    ap.add_argument("--time-shift", type=float, default=2.5)
    ap.add_argument("--resolution", type=int, default=64)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--content-cfg-scale", type=float, default=1.0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-train-writers", type=int, default=0, help="If >0, subset train writers (e.g. 8 for micro-overfit).")
    ap.add_argument("--eval-on-train", action="store_true", help="Evaluate on train subset (for micro-overfit sanity check only!).")
    ap.add_argument("--judge-ckpt", type=Path, default=None, help="Reuse already trained IndependentStyleJudge checkpoint.")
    ap.add_argument("--judge-affine-ckpt", type=Path, default=None, help="Reuse already trained Post-Affine Gate-3 Judge checkpoint.")
    ap.add_argument("--hccr-steps", type=int, default=0, help="Override isolated HCCR training steps (0 = auto).")
    ap.add_argument("--eval-dual-cfg", action="store_true", help="Evaluate BOTH unguided (1.0,1.0) and Dual-CFG (content_cfg, cfg).")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    train_store = _resize_store_resolution(HWDBShardStore(args.train_shard), args.resolution)
    dev_store = _resize_store_resolution(HWDBShardStore(args.dev_shard), args.resolution)
    j_train = _resize_store_resolution(HWDBShardStore(args.judge_train_shard), args.resolution)
    j_calib = _resize_store_resolution(HWDBShardStore(args.judge_calib_shard), args.resolution)

    # Hard anti-leakage assertion across all 4 active splits
    for n1, s1, n2, s2 in (
        ("gen_train", train_store, "gen_dev", dev_store),
        ("gen_train", train_store, "judge_train", j_train),
        ("gen_dev", dev_store, "judge_train", j_train),
        ("judge_train", j_train, "judge_calib", j_calib),
    ):
        overlap = set(s1.writers) & set(s2.writers)
        if overlap:
            raise ValueError(f"Writer leakage between {n1} and {n2}: {sorted(overlap)[:5]}")

    if args.max_train_writers > 0:
        train_store = _subset_store_writers(train_store, args.max_train_writers)
        print(f"[micro-overfit] restricted train_store to {len(train_store.writers)} writers", flush=True)

    if args.judge_ckpt is not None and args.judge_ckpt.exists():
        print(f"[1/3] Loading existing IndependentStyleJudge from {args.judge_ckpt}...", flush=True)
        j_ck = torch.load(args.judge_ckpt, map_location="cpu", weights_only=False)
        j_cfg = JudgeConfig(**j_ck["config"])
        judge = IndependentStyleJudge(j_cfg).to(device)
        judge.load_state_dict(j_ck["state_dict"], strict=True)
        judge.eval()
        calib_dict = j_ck.get("calibration", {})
    else:
        print("[1/3] Training strictly isolated IndependentStyleJudge on judge_train...", flush=True)
        j_cfg = JudgeConfig.tiny() if args.preset == "tiny" else JudgeConfig.full()
        judge, calib = train_independent_judge(
            j_train,
            j_calib,
            config=j_cfg,
            steps=args.judge_steps,
            device=device,
            seed=args.seed + 7,
            save_path=args.out_dir / "independent_judge.pt",
        )
        calib_dict = calib.to_dict()
    print(f"[judge calibrated on judge_calib] {json.dumps(calib_dict, indent=2)}", flush=True)

    # Train or load dedicated zero-domain-shift Gate-3 affine judge + isolated HCCR strictly on judge_train!
    if args.judge_affine_ckpt is not None and args.judge_affine_ckpt.exists():
        print(f"[1b/3] Loading existing Post-Affine Judge from {args.judge_affine_ckpt}...", flush=True)
        ja_ck = torch.load(args.judge_affine_ckpt, map_location="cpu", weights_only=False)
        judge_aff = IndependentStyleJudge(JudgeConfig(**ja_ck["config"])).to(device)
        judge_aff.load_state_dict(ja_ck["state_dict"], strict=True)
        judge_aff.eval()
        calib_aff_dict = ja_ck.get("calibration", {})
    else:
        j_train_aff = _build_affine_store_copy(j_train)
        j_calib_aff = _build_affine_store_copy(j_calib)
        print("[1b/3] Training dedicated Post-Affine Gate-3 Judge strictly on affine(judge_train)...", flush=True)
        judge_aff, calib_aff = train_independent_judge(
            j_train_aff,
            j_calib_aff,
            config=JudgeConfig.tiny() if args.preset == "tiny" else JudgeConfig.full(),
            steps=args.judge_steps,
            device=device,
            seed=args.seed + 19,
            save_path=args.out_dir / "independent_judge_affine.pt",
        )
        calib_aff_dict = calib_aff.to_dict()
    print(f"[judge_affine calibrated on affine(judge_calib)] {json.dumps(calib_aff_dict, indent=2)}", flush=True)

    print(f"[1c/3] Training isolated HCCR_{j_train.num_chars} character recognizer strictly on judge_train...", flush=True)
    if args.hccr_steps > 0:
        hccr_steps = int(args.hccr_steps)
    elif args.preset == "tiny":
        hccr_steps = 60
    else:
        hccr_steps = 4000 if j_train.num_chars > 1000 else 1200
    hccr_model, hccr_calib_acc = train_isolated_hccr(
        j_train, j_calib, steps=hccr_steps, device=device, seed=args.seed + 31
    )
    hccr_fn = _make_hccr_fn(hccr_model, j_train.chars, device)
    print(f"[HCCR_{j_train.num_chars} calibrated on judge_calib] top1={hccr_calib_acc:.4f}", flush=True)

    # Shared exact initial weights so B3-Origin vs M1 (RDFM) vs M2 start from BITWISE identical init!
    base_cfg = (
        InkFlowConfig.tiny()
        if args.preset == "tiny"
        else InkFlowConfig.full()
        if args.preset == "full"
        else InkFlowConfig.poc()
    )
    torch.manual_seed(args.seed)
    init_sd = {k: v.detach().cpu().clone() for k, v in InkFlowModel(base_cfg).state_dict().items()}

    n_workers = args.num_workers if device.type == "cuda" else 0
    print(f"[2/3] Training matched models {args.modes} from identical initialization (workers={n_workers})...", flush=True)
    trained_models: Dict[str, InkFlowModel] = {}
    train_summaries: Dict[str, object] = {}
    for mode in args.modes:
        mdl, summ = train_one_model(
            mode,
            train_store,
            preset=args.preset,
            steps=args.steps,
            batch_size=args.batch_size,
            num_refs=args.num_refs,
            lr=args.lr,
            origin_prob=args.origin_prob,
            lambda_origin=args.lambda_origin,
            time_shift=args.time_shift,
            seed=args.seed,
            device=device,
            num_workers=n_workers,
            out_dir=args.out_dir,
            init_state_dict=init_sd,
        )
        trained_models[mode] = mdl
        train_summaries[mode] = summ

    eval_target_store = train_store if args.eval_on_train else dev_store
    split_tag = "train_subset (OVERFIT SANITY)" if args.eval_on_train else "unseen gen_dev"
    print(f"[3/3] Evaluating all 6-Gate PoC metrics on {split_tag}...", flush=True)
    eval_res = evaluate_poc_on_dev(
        trained_models,
        train_store,
        eval_target_store,
        judge,
        judge_affine=judge_aff,
        hccr_fn=hccr_fn,
        num_eval_pairs=args.num_eval_pairs,
        num_refs=args.num_refs,
        ode_steps=args.ode_steps,
        time_shift=args.time_shift,
        cfg_scale=1.0 if args.eval_dual_cfg else args.cfg_scale,
        content_cfg_scale=1.0 if args.eval_dual_cfg else args.content_cfg_scale,
        device=device,
        out_dir=args.out_dir,
        grid_name="poc_visual_unguided.png" if args.eval_dual_cfg else "poc_visual_compare.png",
        seed=args.seed + 777,
    )

    eval_res_cfg = None
    if args.eval_dual_cfg:
        print(
            f"[3b/3] Evaluating Dual-CFG (content={args.content_cfg_scale}, style={args.cfg_scale}) on {split_tag}...",
            flush=True,
        )
        eval_res_cfg = evaluate_poc_on_dev(
            trained_models,
            train_store,
            eval_target_store,
            judge,
            judge_affine=judge_aff,
            hccr_fn=hccr_fn,
            num_eval_pairs=args.num_eval_pairs,
            num_refs=args.num_refs,
            ode_steps=args.ode_steps,
            time_shift=args.time_shift,
            cfg_scale=args.cfg_scale,
            content_cfg_scale=args.content_cfg_scale,
            device=device,
            out_dir=args.out_dir,
            grid_name="poc_visual_dual_cfg.png",
            seed=args.seed + 777,
        )

    summary = {
        "eval_split": split_tag,
        "judge_calibration": calib_dict,
        "judge_affine_calibration": calib_aff_dict,
        "hccr_calib_acc": hccr_calib_acc,
        "train_summaries": train_summaries,
        "eval_results": eval_res,
        "eval_results_dual_cfg": eval_res_cfg,
    }
    out_json = args.out_dir / "poc_summary.json"
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved full PoC summary to {out_json}", flush=True)


if __name__ == "__main__":
    main()
