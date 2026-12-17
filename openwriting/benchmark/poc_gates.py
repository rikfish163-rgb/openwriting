"""Pre-registered 6-Gate PoC Evaluation Harness for OpenWriting-v2 (consensus Round 2).

Implements every gate & falsification check agreed by Gemini + 3 Codex reviewers:
- Writer-clustered Bootstrap 95% CI (never treats 1000 chars of 1 writer as 1000 independent trials!).
- Pre-frozen target-independent Affine Canonicalizer for Gate 3 (`canonicalize_affine_for_gate3`):
  normalizes bbox size, 1:1 aspect ratio, 0-deg slant shear, and mean active ink density
  identically on BOTH real and generated images.
- Gate 1: Content Integrity (OCR accuracy vs B3-Origin + real GT baseline, empty/fail in denominator).
- Gate 2: Writer-Swap Win-Rate `P[s(G(c, R_w), Y_{w,c}) > s(G(c, R_v), Y_{w,c})]` >= 70%.
- Gate 3: Post-Affine-Normalization Writer-Swap Win-Rate >= 60% & beats B1 by >= 5 pp.
- Gate 4: Directional Difference Alignment `cos(phi(G_b) - phi(G_a), phi(Y_b) - phi(Y_a))`.
- Gate 5: Reference Content Leakage (`LeakRatio < 0.5`) & Repeat Diversity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from openwriting.models.inkflow.baselines import apply_affine_and_weight, measure_glyph_affine_stats
from openwriting.models.inkflow.generator import InkFlowModel
from openwriting.models.inkflow.sampler import sample_ink_ode


def canonicalize_affine_for_gate3(ink: np.ndarray, *, target_box: Optional[int] = None) -> np.ndarray:
    """Pre-frozen, target-independent affine + ink-density canonicalizer for Gate 3.

    Strips:
      1. Global slant shear -> 0 deg
      2. Global aspect ratio -> 1:1 square
      3. Global scale & translation -> centered `target_box x target_box`
      4. Mean active ink density -> fixed `0.65`

    Whatever writer signal survives this transform MUST come from genuine structural writing
    habits (radical proportions, stroke intersections, turn corners, hook shapes, ligatures)!
    """
    arr = np.asarray(ink, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    h, w = arr.shape
    min_dim = min(h, w)
    box = int(round(min_dim * 0.6875)) if target_box is None else min(int(target_box), max(4, min_dim - 4))
    stats = measure_glyph_affine_stats(arr)
    if stats["ink_mass"] < 1e-4:
        return np.zeros((h, w), dtype=np.float32)

    # 1. Remove global slant shear only first
    deskewed = apply_affine_and_weight(
        arr,
        delta_log_aspect=0.0,
        delta_shear=-stats["slant_shear"],
        scale_ratio=1.0,
        gamma=1.0,
    )

    # 2. Crop active ink bbox and stretch uniformly to fixed square `box x box`
    ys, xs = np.where(deskewed > 0.05)
    if ys.size < 8 or xs.size < 8:
        return np.zeros((h, w), dtype=np.float32)
    crop = deskewed[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    pil_sq = Image.fromarray(np.clip(crop * 255.0, 0.0, 255.0).astype(np.uint8), mode="L").resize(
        (box, box), Image.Resampling.BICUBIC
    )
    sq = np.asarray(pil_sq, dtype=np.float32) / 255.0
    sq[sq < 0.03] = 0.0

    # 3. Normalize mean active ink density to fixed 0.65 (removes stroke darkness/pen weight shortcut)
    active = sq > 0.05
    if int(active.sum()) > 0:
        cur_mean = float(sq[active].mean())
        if cur_mean > 1e-4:
            sq = np.clip(sq * (0.65 / cur_mean), 0.0, 1.0)

    out = np.zeros((h, w), dtype=np.float32)
    oy = (h - box) // 2
    ox = (w - box) // 2
    out[oy : oy + box, ox : ox + box] = sq
    return out


def writer_clustered_bootstrap_ci(
    per_writer_scores: Dict[str, List[float]],
    *,
    num_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute writer-macro mean and writer-clustered Bootstrap `(1-alpha)` CI."""
    writer_means = [
        float(np.mean(vals)) for vals in per_writer_scores.values() if len(vals) > 0
    ]
    if not writer_means:
        return {"macro_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "num_writers": 0}
    arr = np.asarray(writer_means, dtype=np.float64)
    n = len(arr)
    if n == 1:
        v = float(arr[0])
        return {"macro_mean": v, "ci_low": v, "ci_high": v, "num_writers": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_boot, n))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.quantile(boot_means, alpha * 0.5))
    hi = float(np.quantile(boot_means, 1.0 - alpha * 0.5))
    return {
        "macro_mean": float(arr.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "num_writers": n,
    }


@torch.no_grad()
def _embed_batch(
    judge: torch.nn.Module,
    imgs_np: Sequence[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    if not imgs_np:
        return np.zeros((0, 1), dtype=np.float32)
    arr = np.stack([np.asarray(im, dtype=np.float32).squeeze() for im in imgs_np], axis=0)
    embs = []
    for i in range(0, len(arr), batch_size):
        t = torch.from_numpy(arr[i : i + batch_size, None, :, :]).to(device=device, dtype=torch.float32)
        embs.append(judge(t).cpu().numpy())
    return np.concatenate(embs, axis=0)


def eval_gate1_content_integrity(
    generated_imgs: Sequence[np.ndarray],
    target_chars: Sequence[str],
    ocr_fn: Optional[Callable[[np.ndarray], str]] = None,
) -> Dict[str, float]:
    """Gate 1: Content recognition accuracy counting blank/failed outputs strictly in denominator."""
    n = len(generated_imgs)
    if n == 0:
        return {"n_samples": 0, "non_empty_rate": 0.0, "ocr_acc": 0.0}
    non_empty = 0
    hits = 0
    for im, ch in zip(generated_imgs, target_chars):
        arr = np.asarray(im, dtype=np.float32).squeeze()
        is_valid = bool(np.isfinite(arr).all() and (arr > 0.08).mean() > 0.005)
        if is_valid:
            non_empty += 1
        if ocr_fn is not None and is_valid:
            try:
                pred = str(ocr_fn(arr)).strip()
                if pred and (ch in pred or pred[0] == ch):
                    hits += 1
            except Exception:
                pass
    return {
        "n_samples": float(n),
        "non_empty_rate": float(non_empty) / float(n),
        "ocr_acc": (float(hits) / float(n)) if ocr_fn is not None else float("nan"),
    }


def eval_gate2_writer_swap(
    judge: torch.nn.Module,
    writer_ids: Sequence[str],
    real_y: Sequence[np.ndarray],
    gen_correct: Sequence[np.ndarray],
    gen_wrong: Sequence[np.ndarray],
    *,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, float]:
    """Gate 2: Writer-swap win-rate `P[s(G(c, R_w), Y_w) > s(G(c, R_v), Y_w)]` (ties = loss)."""
    ey = _embed_batch(judge, real_y, device)
    ec = _embed_batch(judge, gen_correct, device)
    ew = _embed_batch(judge, gen_wrong, device)

    sim_c = np.sum(ey * ec, axis=-1)
    sim_w = np.sum(ey * ew, axis=-1)
    wins = (sim_c > sim_w).astype(np.float64)

    by_w: Dict[str, List[float]] = {}
    by_w_margin: Dict[str, List[float]] = {}
    for wid, w_val, m_val in zip(writer_ids, wins.tolist(), (sim_c - sim_w).tolist()):
        by_w.setdefault(str(wid), []).append(float(w_val))
        by_w_margin.setdefault(str(wid), []).append(float(m_val))

    ci = writer_clustered_bootstrap_ci(by_w, seed=seed)
    m_ci = writer_clustered_bootstrap_ci(by_w_margin, seed=seed + 1)
    return {
        "win_rate": ci["macro_mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "mean_margin": m_ci["macro_mean"],
        "mean_sim_correct": float(sim_c.mean()),
        "mean_sim_wrong": float(sim_w.mean()),
        "num_writers": float(ci["num_writers"]),
        "num_pairs": float(len(wins)),
    }


def eval_gate3_post_affine_swap(
    judge: torch.nn.Module,
    writer_ids: Sequence[str],
    real_y: Sequence[np.ndarray],
    gen_correct: Sequence[np.ndarray],
    gen_wrong: Sequence[np.ndarray],
    *,
    device: torch.device,
    seed: int = 42,
) -> Dict[str, float]:
    """Gate 3: Re-run Gate 2 AFTER applying pre-frozen target-independent affine normalization."""
    real_norm = [canonicalize_affine_for_gate3(im) for im in real_y]
    corr_norm = [canonicalize_affine_for_gate3(im) for im in gen_correct]
    wrng_norm = [canonicalize_affine_for_gate3(im) for im in gen_wrong]
    return eval_gate2_writer_swap(
        judge, writer_ids, real_norm, corr_norm, wrng_norm, device=device, seed=seed
    )


def eval_gate4_directional_alignment(
    judge: torch.nn.Module,
    pair_keys: Sequence[str],
    real_a: Sequence[np.ndarray],
    real_b: Sequence[np.ndarray],
    gen_a: Sequence[np.ndarray],
    gen_b: Sequence[np.ndarray],
    *,
    device: torch.device,
    min_norm: float = 1e-4,
    seed: int = 42,
) -> Dict[str, float]:
    """Gate 4: Directional alignment `cos(phi(G_b) - phi(G_a), phi(Y_b) - phi(Y_a))`.

    Reports near-zero fraction transparently (never drops small differences silently!).
    """
    era = _embed_batch(judge, real_a, device)
    erb = _embed_batch(judge, real_b, device)
    ega = _embed_batch(judge, gen_a, device)
    egb = _embed_batch(judge, gen_b, device)

    d_real = erb - era
    d_gen = egb - ega
    nr = np.linalg.norm(d_real, axis=-1)
    ng = np.linalg.norm(d_gen, axis=-1)
    near_zero = (nr < min_norm) | (ng < min_norm)
    cos_vals = np.where(
        near_zero,
        0.0,
        np.sum(d_real * d_gen, axis=-1) / np.maximum(nr * ng, 1e-8),
    )

    by_pair: Dict[str, List[float]] = {}
    for pk, cv in zip(pair_keys, cos_vals.tolist()):
        by_pair.setdefault(str(pk), []).append(float(cv))
    ci = writer_clustered_bootstrap_ci(by_pair, seed=seed)

    # Random permutation null baseline (shuffle gen diffs across pairs)
    rng = np.random.default_rng(seed + 17)
    perm = rng.permutation(len(d_gen))
    d_gen_shuf = d_gen[perm]
    ng_s = np.linalg.norm(d_gen_shuf, axis=-1)
    null_cos = np.where(
        (nr < min_norm) | (ng_s < min_norm),
        0.0,
        np.sum(d_real * d_gen_shuf, axis=-1) / np.maximum(nr * ng_s, 1e-8),
    )

    return {
        "align_cos_mean": ci["macro_mean"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "null_perm_cos": float(null_cos.mean()),
        "near_zero_frac": float(near_zero.mean()),
        "mean_real_diff_norm": float(nr.mean()),
        "mean_gen_diff_norm": float(ng.mean()),
    }


@torch.no_grad()
def eval_gate5_content_leakage_and_diversity(
    model: InkFlowModel,
    judge: torch.nn.Module,
    target_canons: torch.Tensor,
    ref_w_text1_imgs: torch.Tensor,
    ref_w_text1_canons: torch.Tensor,
    ref_w_text2_imgs: torch.Tensor,
    ref_w_text2_canons: torch.Tensor,
    ref_other_imgs: torch.Tensor,
    ref_other_canons: torch.Tensor,
    *,
    steps: int = 16,
    seed: int = 42,
) -> Dict[str, float]:
    """Gate 5: Counterfactual `LeakRatio` + multi-seed natural within-writer variation.

    Fixes target char `c` and exact noise `eps`:
      Y1 = G(c, R_w^text1, eps)
      Y2 = G(c, R_w^text2, eps)   (same writer, disjoint reference text!)
      Y3 = G(c, R_v^text1, eps)   (different writer!)
      LeakRatio = E[ ||phi(Y1) - phi(Y2)|| ] / E[ ||phi(Y1) - phi(Y3)|| ]  (target < 0.50)
    """
    device = target_canons.device
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    eps = torch.randn(target_canons.shape, device=device, dtype=target_canons.dtype, generator=gen)

    st1, sg1 = model.encode_style(ref_w_text1_imgs, ref_w_text1_canons)
    st2, sg2 = model.encode_style(ref_w_text2_imgs, ref_w_text2_canons)
    st3, sg3 = model.encode_style(ref_other_imgs, ref_other_canons)

    y1 = sample_ink_ode(model, target_canons, st1, sg1, steps=steps, noise=eps)
    y2 = sample_ink_ode(model, target_canons, st2, sg2, steps=steps, noise=eps)
    y3 = sample_ink_ode(model, target_canons, st3, sg3, steps=steps, noise=eps)

    # Also test different noise seed for same writer (within-writer natural variation)
    gen2 = torch.Generator(device=device)
    gen2.manual_seed(int(seed) + 999)
    eps2 = torch.randn(target_canons.shape, device=device, dtype=target_canons.dtype, generator=gen2)
    y1_seed2 = sample_ink_ode(model, target_canons, st1, sg1, steps=steps, noise=eps2)

    e1 = judge(y1)
    e2 = judge(y2)
    e3 = judge(y3)
    e1s2 = judge(y1_seed2)

    d_same_w_diff_text = (e1 - e2).norm(dim=-1).mean().item()
    d_diff_w = (e1 - e3).norm(dim=-1).mean().item()
    d_same_w_diff_seed = (e1 - e1s2).norm(dim=-1).mean().item()
    px_diff_seed = (y1 - y1_seed2).abs().mean().item()
    px_diff_writer = (y1 - y3).abs().mean().item()

    leak_ratio = float(d_same_w_diff_text) / max(float(d_diff_w), 1e-6)
    return {
        "leak_ratio": leak_ratio,
        "d_same_writer_diff_text": float(d_same_w_diff_text),
        "d_diff_writer": float(d_diff_w),
        "d_same_writer_diff_seed": float(d_same_w_diff_seed),
        "seed_pixel_l1": float(px_diff_seed),
        "writer_pixel_l1": float(px_diff_writer),
        "passed_leak_gate": float(leak_ratio < 0.50 and d_diff_w > 0.05),
    }


@dataclass
class SixGateReport:
    method_name: str
    gate1_content: Dict[str, float]
    gate2_swap: Dict[str, float]
    gate3_post_affine: Dict[str, float]
    gate4_alignment: Dict[str, float]
    gate5_leakage: Dict[str, float]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
