"""Zero-training scientific control baselines `B1` (Affine Stats) and `B2` (Gen-Train Retrieval).

Required by the OpenWriting-v2 48h PoC consensus protocol:
- `B1` (`AffineBiometricBaseline`): Measures each writer's relative aspect ratio, horizontal/global
  slant angle, and ink weight from their 20 cross-text reference characters relative to canonical
  glyphs, then applies ONLY that global affine + gamma transform to the canonical target character.
  Eliminates "cheap affine cheating" (Gate 2 / Gate 3 must beat `B1` cleanly!).
- `B2` (`NearestNeighborRetrievalBaseline`): Searches ONLY `Gen-Train` (strictly zero access to
  `Gen-Dev` or `Final-Test` target writers!) for the writer whose reference characters best match
  the query writer's visual statistics, then returns that retrieved writer's real sample of `c`.
  Eliminates "generation worse than nearest-neighbor retrieval"!
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from openwriting.data.hwdb_pairs import HWDBShardStore


def measure_glyph_affine_stats(ink: np.ndarray) -> Dict[str, float]:
    """Extract interpretable 2D geometric moments from a calibrated ink-density map `[H, W]`."""
    arr = np.asarray(ink, dtype=np.float32)
    h, w = arr.shape
    mask = arr > 0.08
    if int(mask.sum()) < 8:
        return {
            "log_aspect": 0.0,
            "slant_shear": 0.0,
            "scale": 0.75,
            "ink_mass": 0.0,
            "mean_density": 0.0,
        }

    ys, xs = np.where(mask)
    weights = arr[ys, xs]
    w_sum = float(weights.sum()) + 1e-6

    bw = max(float(xs.max() - xs.min() + 1), 2.0)
    bh = max(float(ys.max() - ys.min() + 1), 2.0)
    log_aspect = math.log(max(0.35, min(2.8, bw / bh)))
    scale = float(max(bw, bh)) / float(max(h, w))

    mx = float((xs * weights).sum() / w_sum)
    my = float((ys * weights).sum() / w_sum)
    dx = xs.astype(np.float32) - mx
    dy = ys.astype(np.float32) - my
    var_y = float(((dy * dy) * weights).sum() / w_sum) + 1e-4
    cov_xy = float(((dx * dy) * weights).sum() / w_sum)
    # In +Y down coords, right-leaning strokes have negative cov(dx, dy).
    slant_shear = float(np.clip(-cov_xy / var_y, -0.45, 0.45))

    return {
        "log_aspect": float(log_aspect),
        "slant_shear": float(slant_shear),
        "scale": float(scale),
        "ink_mass": float(arr.mean()),
        "mean_density": float(weights.mean()),
    }


def apply_affine_and_weight(
    canon_ink: np.ndarray,
    *,
    delta_log_aspect: float,
    delta_shear: float,
    scale_ratio: float,
    gamma: float,
) -> np.ndarray:
    """Apply bounded 2D affine shear/scale + ink-weight gamma to a canonical glyph `[H, W]`."""
    arr = np.asarray(canon_ink, dtype=np.float32)
    h, w = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy = 0.5 * (h - 1)
    cx = 0.5 * (w - 1)

    la = float(np.clip(delta_log_aspect, -0.45, 0.45))
    sc = float(np.clip(scale_ratio, 0.72, 1.32))
    sx = sc * math.exp(0.5 * la)
    sy = sc * math.exp(-0.5 * la)
    sh = float(np.clip(delta_shear, -0.40, 0.40))
    gam = float(np.clip(gamma, 0.55, 1.85))

    dx = xx - cx
    dy = yy - cy
    # Forward mapping x' = sx * x - sh * y, y' = sy * y  => inverse:
    # y = dy / sy, x = (dx + sh * y) / sx
    src_y = cy + dy / max(sy, 0.2)
    src_x = cx + (dx + sh * (dy / max(sy, 0.2))) / max(sx, 0.2)

    # Bilinear interpolation
    x0 = np.floor(src_x).astype(np.int32)
    y0 = np.floor(src_y).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    wx = src_x - x0
    wy = src_y - y0

    valid = (x0 >= 0) & (x1 < w) & (y0 >= 0) & (y1 < h)
    x0c = np.clip(x0, 0, w - 1)
    x1c = np.clip(x1, 0, w - 1)
    y0c = np.clip(y0, 0, h - 1)
    y1c = np.clip(y1, 0, h - 1)

    v00 = arr[y0c, x0c]
    v01 = arr[y0c, x1c]
    v10 = arr[y1c, x0c]
    v11 = arr[y1c, x1c]
    interp = (
        v00 * (1.0 - wx) * (1.0 - wy)
        + v01 * wx * (1.0 - wy)
        + v10 * (1.0 - wx) * wy
        + v11 * wx * wy
    )
    interp = np.where(valid, interp, 0.0)
    out = np.power(np.clip(interp, 0.0, 1.0), gam).astype(np.float32)
    out[out < 0.02] = 0.0
    return out


class AffineBiometricBaseline:
    """`B1`: Zero-training relative affine + stroke-weight baseline."""

    def estimate_writer_delta(
        self,
        ref_imgs: np.ndarray,
        ref_canons: np.ndarray,
    ) -> Dict[str, float]:
        """Estimate personal offset `(delta_log_aspect, delta_shear, scale_ratio, gamma)`
        relative to paired canonical glyphs across `N` reference chars `[N, H, W]`.
        """
        r_imgs = np.asarray(ref_imgs, dtype=np.float32)
        r_cans = np.asarray(ref_canons, dtype=np.float32)
        if r_imgs.ndim == 4:
            r_imgs = r_imgs[:, 0]
        if r_cans.ndim == 4:
            r_cans = r_cans[:, 0]

        dla, dsh, scr, mrat = [], [], [], []
        for im, ca in zip(r_imgs, r_cans):
            si = measure_glyph_affine_stats(im)
            sc = measure_glyph_affine_stats(ca)
            if si["ink_mass"] < 1e-4 or sc["ink_mass"] < 1e-4:
                continue
            dla.append(si["log_aspect"] - sc["log_aspect"])
            dsh.append(si["slant_shear"] - sc["slant_shear"])
            scr.append(si["scale"] / max(sc["scale"], 0.1))
            mrat.append(si["ink_mass"] / max(sc["ink_mass"], 1e-4))

        if not dla:
            return {"delta_log_aspect": 0.0, "delta_shear": 0.0, "scale_ratio": 1.0, "gamma": 1.0}

        mean_mass_ratio = float(np.median(mrat))
        # Higher ink mass -> lower gamma (< 1 thickens strokes); lower ink mass -> higher gamma.
        gamma = float(np.clip(1.0 / max(mean_mass_ratio, 0.35), 0.60, 1.75))
        return {
            "delta_log_aspect": float(np.median(dla)),
            "delta_shear": float(np.median(dsh)),
            "scale_ratio": float(np.median(scr)),
            "gamma": gamma,
        }

    def generate(
        self,
        target_canon: np.ndarray,
        ref_imgs: np.ndarray,
        ref_canons: np.ndarray,
    ) -> np.ndarray:
        delta = self.estimate_writer_delta(ref_imgs, ref_canons)
        c_arr = np.asarray(target_canon, dtype=np.float32)
        if c_arr.ndim == 3:
            c_arr = c_arr[0]
        return apply_affine_and_weight(c_arr, **delta)


class NearestNeighborRetrievalBaseline:
    """`B2`: Strict `Gen-Train`-only real-handwriting retrieval baseline.

    Represents each `Gen-Train` writer by their mean relative geometric & low-res spatial
    deviation signature computed strictly inside `Gen-Train`. At query time, retrieves the
    nearest `Gen-Train` writer who wrote target character `c` and returns that writer's real
    glyph. Never accesses `Gen-Dev` or `Final-Test` writers!
    """

    def __init__(self, gen_train_store: HWDBShardStore) -> None:
        self.store = gen_train_store
        self._writer_sigs: np.ndarray = self._build_writer_signatures()

    @staticmethod
    def _glyph_signature(ink: np.ndarray, canon: np.ndarray) -> np.ndarray:
        si = measure_glyph_affine_stats(ink)
        sc = measure_glyph_affine_stats(canon)
        # 4 relative geometric scalars + 4x4 coarse density deviation map (20 dims total)
        h, w = ink.shape
        diff = ink - canon
        bh, bw = max(h // 4, 1), max(w // 4, 1)
        grid = diff[: bh * 4, : bw * 4].reshape(4, bh, 4, bw).mean(axis=(1, 3)).reshape(-1)
        geom = np.array(
            [
                si["log_aspect"] - sc["log_aspect"],
                si["slant_shear"] - sc["slant_shear"],
                si["scale"] - sc["scale"],
                (si["ink_mass"] - sc["ink_mass"]) * 5.0,
            ],
            dtype=np.float32,
        )
        return np.concatenate([geom, grid.astype(np.float32)], axis=0)

    def _build_writer_signatures(self) -> np.ndarray:
        sigs = np.zeros((self.store.num_writers, 20), dtype=np.float32)
        for w_idx in range(self.store.num_writers):
            s_ids = self.store.by_writer.get(w_idx, [])
            if not s_ids:
                continue
            # Use up to 64 evenly spaced chars per train writer for fast, stable signature.
            step = max(1, len(s_ids) // 64)
            vecs = [
                self._glyph_signature(
                    self.store.get_image_float(s),
                    self.store.canonical_glyphs[int(self.store.char_idx[s])],
                )
                for s in s_ids[::step][:64]
            ]
            sigs[w_idx] = np.mean(np.stack(vecs, axis=0), axis=0)
        return sigs

    def query_signature(self, ref_imgs: np.ndarray, ref_canons: np.ndarray) -> np.ndarray:
        r_imgs = np.asarray(ref_imgs, dtype=np.float32)
        r_cans = np.asarray(ref_canons, dtype=np.float32)
        if r_imgs.ndim == 4:
            r_imgs = r_imgs[:, 0]
        if r_cans.ndim == 4:
            r_cans = r_cans[:, 0]
        vecs = [self._glyph_signature(im, ca) for im, ca in zip(r_imgs, r_cans)]
        return np.mean(np.stack(vecs, axis=0), axis=0) if vecs else np.zeros((20,), dtype=np.float32)

    def retrieve(
        self,
        char: str,
        ref_imgs: np.ndarray,
        ref_canons: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        if char not in self.store.chars:
            return None, None
        c_idx = self.store.chars.index(char)
        cands = self.store.by_char.get(c_idx, [])
        if not cands:
            return None, None
        q_sig = self.query_signature(ref_imgs, ref_canons)
        best_dist = float("inf")
        best_sample = -1
        best_writer = -1
        for w_idx, s_idx in cands:
            d = float(np.linalg.norm(self._writer_sigs[w_idx] - q_sig))
            if d < best_dist:
                best_dist = d
                best_sample = s_idx
                best_writer = w_idx
        return self.store.get_image_float(best_sample), self.store.writers[best_writer]
