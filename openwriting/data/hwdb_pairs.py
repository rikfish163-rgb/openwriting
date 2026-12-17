"""Leakage-free CASIA-HWDB 1.x/2.x canonical writer split & content-matched pair dataset.

Implements the exact consensus protocol from OpenWriting-v2:
1. Canonical physical writer mapping across `.gnt` (HWDB 1.x), `.dgrl` (HWDB 2.x),
   and `.pot` (OLHWDB) so the same human writer NEVER leaks across train/dev/judge/test.
2. Strict 5-way disjoint physical writer split:
   - `gen_train`   (default 144 of 240 official HWDB1.1 train writers)
   - `gen_dev`     (default  24 of 240 official HWDB1.1 train writers; PoC & 6-Gate Go/No-Go)
   - `judge_train` (default  48 of 240 official HWDB1.1 train writers; independent verifier/OCR)
   - `judge_calib` (default  24 of 240 official HWDB1.1 train writers; threshold/affine calib)
   - `final_test`  (all 60 official HWDB1.1 test writers; strictly sealed until frozen eval)
3. Aspect-preserving calibrated `128x128` grayscale ink-density normalization (`0=bg, 1=ink`)
   preserving true character aspect ratio and background zero.
4. Exact unbiased content-matched pair sampling `(X_{a,c}, X_{b,c})` with disjoint cross-text
   support sets `R_a, R_b` (`c not in chars(R_a) union chars(R_b)`) and canonical printed glyphs
   `C_i = Glyph(c_i)` for content-normalized local style encoding.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset

from openwriting.compiler.layout import load_cjk_font
from openwriting.data.casia_loader import GntSample, iter_gnt_file

SPLIT_NAMES: Tuple[str, ...] = (
    "gen_train",
    "gen_dev",
    "judge_train",
    "judge_calib",
    "final_test",
)

_COMP_WRITER_RE = re.compile(r"(?:^|[^a-zA-Z0-9])[Cc](\d{3,4})(?:[^0-9]|$)")
_WRITER_NUM_RE = re.compile(r"(\d{3,4})")


def canonical_casia_writer_id(source: str | Path) -> str:
    """Normalize any CASIA filename or legacy writer string to a single physical ID.

    Examples:
        `1001-c.gnt`          -> `casia_w1001`
        `casia_hwdb:1001-c`   -> `casia_w1001`
        `casia_hwdb2:1001-p1` -> `casia_w1001`
        `001-P16.dgrl`        -> `casia_w0001`
        `C001-f.pot`          -> `casia_c0001` (ICDAR 2013 competition writers are distinct from 001..420!)
    """
    raw = Path(source).stem if isinstance(source, Path) else str(source)
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    if "/" in raw or "\\" in raw:
        raw = Path(raw).stem
    mc = _COMP_WRITER_RE.search(raw)
    if mc is not None:
        return f"casia_c{int(mc.group(1)):04d}"
    m = _WRITER_NUM_RE.search(raw)
    if m is None:
        cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", raw).strip("_").lower()
        return f"casia_w_{cleaned or 'unknown'}"
    num = int(m.group(1))
    return f"casia_w{num:04d}"


def normalize_gnt_to_ink_field(
    bitmap: np.ndarray,
    *,
    canvas_size: int = 128,
    inner_size: int = 104,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Convert raw CASIA `.gnt` grayscale `(H, W)` (`255=bg, 0=ink`) into a calibrated
    aspect-preserving ink density field `float32 [canvas_size, canvas_size]` in `[0, 1]`.

    Guarantees:
    - True aspect ratio is preserved (never squashes wide/narrow chars to 1:1).
    - Background is strictly zero (`0.0`), ink is monotone positive in `(0, 1]`.
    - Returns original geometry stats (`orig_w`, `orig_h`, `aspect_ratio`, `ink_mass`).
    """
    arr = np.asarray(bitmap, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.mean(axis=-1)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if h == 0 or w == 0:
        return np.zeros((canvas_size, canvas_size), dtype=np.float32), {
            "orig_w": 0.0,
            "orig_h": 0.0,
            "aspect_ratio": 1.0,
            "ink_mass": 0.0,
        }

    # Estimate paper background from bright quantile (robust against scan tint; CASIA bg is 255).
    bg_val = float(np.percentile(arr, 92.0))
    bg_val = max(bg_val, 180.0)
    # Monotone density in [0, 1] with exact zero background floor.
    density = np.clip((bg_val - arr) / max(bg_val, 1.0), 0.0, 1.0)
    density[density < 0.03] = 0.0

    # Tighten to active ink bbox if padding exists, while recording raw bitmap proportions.
    ys, xs = np.where(density > 0.05)
    if ys.size > 0 and xs.size > 0:
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        crop = density[y0:y1, x0:x1]
    else:
        crop = density

    ch, cw = int(crop.shape[0]), int(crop.shape[1])
    scale = float(inner_size) / float(max(ch, cw, 1))
    new_w = max(1, min(canvas_size, int(round(cw * scale))))
    new_h = max(1, min(canvas_size, int(round(ch * scale))))

    pil_crop = Image.fromarray(np.clip(crop * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    pil_resized = pil_crop.resize((new_w, new_h), Image.Resampling.BICUBIC)
    resized = np.asarray(pil_resized, dtype=np.float32) / 255.0
    resized[resized < 0.02] = 0.0

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    off_y = (canvas_size - new_h) // 2
    off_x = (canvas_size - new_w) // 2
    canvas[off_y : off_y + new_h, off_x : off_x + new_w] = resized

    meta = {
        "orig_w": float(cw),
        "orig_h": float(ch),
        "aspect_ratio": float(cw) / float(max(ch, 1)),
        "ink_mass": float(canvas.mean()),
    }
    return canvas, meta


class CanonicalGlyphRenderer:
    """Deterministic aspect-calibrated canonical printed glyph density renderer (`0=bg, 1=ink`)."""

    def __init__(self, canvas_size: int = 128, inner_size: Optional[int] = None) -> None:
        self.canvas_size = int(canvas_size)
        self.inner_size = (
            int(inner_size)
            if inner_size is not None
            else max(8, int(round(self.canvas_size * 0.78)))
        )
        self._font = load_cjk_font(int(round(self.inner_size * 0.96)))
        self._cache: Dict[str, np.ndarray] = {}

    def render(self, ch: str) -> np.ndarray:
        key = str(ch)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        pad = max(16, self.canvas_size // 4)
        tmp_sz = self.canvas_size + 2 * pad
        img = Image.new("L", (tmp_sz, tmp_sz), 255)
        draw = ImageDraw.Draw(img)
        draw.text((pad, pad), key, fill=0, font=self._font)
        raw = np.asarray(img, dtype=np.float32)
        density, _ = normalize_gnt_to_ink_field(
            raw, canvas_size=self.canvas_size, inner_size=self.inner_size
        )
        self._cache[key] = density
        return density


@dataclass
class FiveWaySplitManifest:
    """Frozen, zero-overlap 5-way physical writer split manifest."""

    dataset_name: str
    seed: int
    splits: Dict[str, List[str]]
    writer_sources: Dict[str, List[str]]
    archive_sha256: Dict[str, str]

    def validate_disjoint(self) -> None:
        seen: Dict[str, str] = {}
        for split_name in SPLIT_NAMES:
            if split_name not in self.splits:
                raise ValueError(f"Missing required split {split_name!r}")
            for wid in self.splits[split_name]:
                if wid in seen:
                    raise ValueError(
                        f"Writer leakage detected: {wid!r} appears in both "
                        f"{seen[wid]!r} and {split_name!r}"
                    )
                seen[wid] = split_name

    def writer_to_split(self) -> Dict[str, str]:
        self.validate_disjoint()
        out: Dict[str, str] = {}
        for split_name, wids in self.splits.items():
            for wid in wids:
                out[wid] = split_name
        return out

    def save_json(self, path: str | Path) -> Path:
        self.validate_disjoint()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "FiveWaySplitManifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        manifest = cls(
            dataset_name=str(data["dataset_name"]),
            seed=int(data["seed"]),
            splits={k: list(v) for k, v in data["splits"].items()},
            writer_sources={k: list(v) for k, v in data.get("writer_sources", {}).items()},
            archive_sha256={k: str(v) for k, v in data.get("archive_sha256", {}).items()},
        )
        manifest.validate_disjoint()
        return manifest


def _deterministic_writer_order(writers: Sequence[str], seed: int) -> List[str]:
    return sorted(
        writers,
        key=lambda w: hashlib.sha256(f"{seed}:{w}".encode("utf-8")).hexdigest(),
    )


def build_hwdb11_five_way_split(
    trn_dir: str | Path,
    tst_dir: str | Path,
    *,
    seed: int = 20270122,
    ratios: Tuple[float, float, float, float] = (0.60, 0.10, 0.20, 0.10),
    archive_sha256: Optional[Mapping[str, str]] = None,
) -> FiveWaySplitManifest:
    """Build strict 5-way disjoint physical writer split from official HWDB1.1 `trn` and `tst`.

    All official `tst` writers are unconditionally sealed into `final_test`.
    Official `trn` writers (excluding any accidental overlap with `tst`) are split
    deterministically by `(gen_train, gen_dev, judge_train, judge_calib)`.
    """
    trn_files = sorted(Path(trn_dir).rglob("*.gnt"))
    tst_files = sorted(Path(tst_dir).rglob("*.gnt"))
    if not trn_files:
        raise FileNotFoundError(f"No .gnt files found under trn_dir={trn_dir}")
    if not tst_files:
        raise FileNotFoundError(f"No .gnt files found under tst_dir={tst_dir}")

    writer_sources: Dict[str, List[str]] = {}
    tst_writers_set: set[str] = set()
    for p in tst_files:
        wid = canonical_casia_writer_id(p)
        tst_writers_set.add(wid)
        writer_sources.setdefault(wid, []).append(str(p))

    trn_writers_set: set[str] = set()
    for p in trn_files:
        wid = canonical_casia_writer_id(p)
        writer_sources.setdefault(wid, []).append(str(p))
        if wid not in tst_writers_set:
            trn_writers_set.add(wid)

    ordered_trn = _deterministic_writer_order(sorted(trn_writers_set), seed=seed)
    n_trn = len(ordered_trn)
    r_gt, r_gd, r_jt, r_jc = ratios
    if abs((r_gt + r_gd + r_jt + r_jc) - 1.0) > 1e-6:
        raise ValueError(f"Train split ratios must sum to 1.0, got {ratios}")

    n_gt = int(round(n_trn * r_gt))
    n_gd = int(round(n_trn * r_gd))
    n_jt = int(round(n_trn * r_jt))
    n_jc = n_trn - n_gt - n_gd - n_jt
    if min(n_gt, n_gd, n_jt, n_jc) < 1 and n_trn >= 4:
        raise ValueError(f"Split counts degenerated for n_trn={n_trn}: {(n_gt, n_gd, n_jt, n_jc)}")

    c1 = n_gt
    c2 = c1 + n_gd
    c3 = c2 + n_jt
    manifest = FiveWaySplitManifest(
        dataset_name="CASIA-HWDB1.1",
        seed=seed,
        splits={
            "gen_train": sorted(ordered_trn[:c1]),
            "gen_dev": sorted(ordered_trn[c1:c2]),
            "judge_train": sorted(ordered_trn[c2:c3]),
            "judge_calib": sorted(ordered_trn[c3:]),
            "final_test": sorted(tst_writers_set),
        },
        writer_sources={k: sorted(v) for k, v in sorted(writer_sources.items())},
        archive_sha256=dict(archive_sha256 or {}),
    )
    manifest.validate_disjoint()
    return manifest


def pack_hwdb_split_shard(
    manifest: FiveWaySplitManifest,
    split_name: str,
    output_path: str | Path,
    *,
    allowed_chars: Optional[Sequence[str]] = None,
    max_writers: Optional[int] = None,
    max_chars_vocab: Optional[int] = 300,
    canvas_size: int = 128,
    inner_size: int = 104,
) -> Path:
    """Pre-pack a split into a fast uint8 `.npz` tensor shard for zero-bottleneck GPU training.

    Stored arrays:
      - `images`: uint8 `[M, canvas_size, canvas_size]` (`0=bg, 255=full ink`)
      - `writer_idx`: int32 `[M]` indexing `writers`
      - `char_idx`: int32 `[M]` indexing `chars`
      - `meta`: float32 `[M, 4]` (`orig_w, orig_h, aspect_ratio, ink_mass`)
      - `writers`: str `[W]` canonical physical writer IDs
      - `chars`: str `[C]` sorted character vocabulary
      - `split_name`: str
    """
    manifest.validate_disjoint()
    if split_name not in manifest.splits:
        raise ValueError(f"Unknown split {split_name!r}")

    writers = list(manifest.splits[split_name])
    if max_writers is not None:
        writers = writers[: int(max_writers)]

    # First pass if allowed_chars is None: select top common single-CJK characters covered by most writers.
    allowed_set: Optional[set[str]] = set(allowed_chars) if allowed_chars is not None else None
    if allowed_set is None and max_chars_vocab is not None:
        char_writer_counts: Dict[str, int] = {}
        for wid in writers:
            seen_ch: set[str] = set()
            for gnt_path in manifest.writer_sources.get(wid, []):
                if not gnt_path.endswith(".gnt"):
                    continue
                for sample in iter_gnt_file(gnt_path, writer_id=wid):
                    ch = sample.tag.strip()
                    if len(ch) == 1 and "\u4e00" <= ch <= "\u9fff" and ch not in seen_ch:
                        seen_ch.add(ch)
                        char_writer_counts[ch] = char_writer_counts.get(ch, 0) + 1
        ranked = sorted(char_writer_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        allowed_set = {ch for ch, _cnt in ranked[: int(max_chars_vocab)]}

    writer_to_idx = {w: i for i, w in enumerate(writers)}
    char_to_idx: Dict[str, int] = {}
    chars_list: List[str] = []

    images_list: List[np.ndarray] = []
    w_idx_list: List[int] = []
    c_idx_list: List[int] = []
    meta_list: List[List[float]] = []

    for wid in writers:
        w_id = writer_to_idx[wid]
        seen_pair: set[str] = set()
        for gnt_path in manifest.writer_sources.get(wid, []):
            if not gnt_path.endswith(".gnt"):
                continue
            for sample in iter_gnt_file(gnt_path, writer_id=wid):
                ch = sample.tag.strip()
                if len(ch) != 1:
                    continue
                if allowed_set is not None and ch not in allowed_set:
                    continue
                if ch in seen_pair:
                    continue
                seen_pair.add(ch)
                if ch not in char_to_idx:
                    char_to_idx[ch] = len(chars_list)
                    chars_list.append(ch)
                field, meta = normalize_gnt_to_ink_field(
                    sample.image, canvas_size=canvas_size, inner_size=inner_size
                )
                images_list.append(np.clip(np.round(field * 255.0), 0, 255).astype(np.uint8))
                w_idx_list.append(w_id)
                c_idx_list.append(char_to_idx[ch])
                meta_list.append(
                    [meta["orig_w"], meta["orig_h"], meta["aspect_ratio"], meta["ink_mass"]]
                )

    if not images_list:
        raise RuntimeError(f"No samples extracted for split={split_name!r}")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=np.stack(images_list, axis=0),
        writer_idx=np.asarray(w_idx_list, dtype=np.int32),
        char_idx=np.asarray(c_idx_list, dtype=np.int32),
        meta=np.asarray(meta_list, dtype=np.float32),
        writers=np.asarray(writers, dtype=object),
        chars=np.asarray(chars_list, dtype=object),
        split_name=np.asarray(split_name),
        canvas_size=np.asarray(canvas_size, dtype=np.int32),
    )
    return out


class HWDBShardStore:
    """In-memory indexed store of a pre-packed HWDB `.npz` shard."""

    def __init__(self, shard_path: str | Path, *, canonical_renderer: Optional[CanonicalGlyphRenderer] = None) -> None:
        self.path = Path(shard_path)
        data = np.load(self.path, allow_pickle=True)
        self.images: np.ndarray = data["images"]  # uint8 [M, H, W]
        self.writer_idx: np.ndarray = data["writer_idx"].astype(np.int32)
        self.char_idx: np.ndarray = data["char_idx"].astype(np.int32)
        self.meta: np.ndarray = data["meta"].astype(np.float32)
        self.writers: List[str] = [str(x) for x in data["writers"].tolist()]
        self.chars: List[str] = [str(x) for x in data["chars"].tolist()]
        self.split_name: str = str(data["split_name"].item())
        self.canvas_size: int = int(data["canvas_size"].item())

        self.renderer = canonical_renderer or CanonicalGlyphRenderer(canvas_size=self.canvas_size)
        self.canonical_glyphs: np.ndarray = np.stack(
            [self.renderer.render(ch) for ch in self.chars], axis=0
        ).astype(np.float32)  # [C, H, W]

        # Exact lookup indices:
        #   by_writer[w] -> list of sample indices for writer w
        #   by_char[c]   -> list of (writer_idx, sample_idx) for char c
        #   by_wc[(w,c)] -> sample_idx
        self.by_writer: Dict[int, List[int]] = {}
        self.by_char: Dict[int, List[Tuple[int, int]]] = {}
        self.by_wc: Dict[Tuple[int, int], int] = {}
        for idx in range(len(self.writer_idx)):
            w = int(self.writer_idx[idx])
            c = int(self.char_idx[idx])
            self.by_writer.setdefault(w, []).append(idx)
            self.by_char.setdefault(c, []).append((w, idx))
            self.by_wc[(w, c)] = idx

        self.pairable_chars: List[int] = sorted(
            c for c, items in self.by_char.items() if len(items) >= 2
        )
        if not self.pairable_chars:
            raise ValueError(f"Shard {self.path} has zero characters written by >= 2 writers")

    @property
    def num_samples(self) -> int:
        return int(len(self.writer_idx))

    @property
    def num_writers(self) -> int:
        return len(self.writers)

    @property
    def num_chars(self) -> int:
        return len(self.chars)

    def get_image_float(self, sample_idx: int) -> np.ndarray:
        return self.images[sample_idx].astype(np.float32) / 255.0

    def sample_support_for_writer(
        self,
        writer_idx: int,
        exclude_char_idx: int,
        num_refs: int,
        rng: np.random.Generator,
        *,
        preferred_char_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample `num_refs` cross-text support characters strictly excluding `exclude_char_idx`.

        Returns:
            ref_imgs: float32 `[N, 1, H, W]`
            ref_canons: float32 `[N, 1, H, W]`
            ref_char_ids: int64 `[N]`
        """
        chosen_samples: List[int] = []
        if preferred_char_indices is not None:
            for c_id in preferred_char_indices:
                if int(c_id) == int(exclude_char_idx):
                    continue
                s_idx = self.by_wc.get((int(writer_idx), int(c_id)))
                if s_idx is not None:
                    chosen_samples.append(s_idx)
                    if len(chosen_samples) >= num_refs:
                        break

        if len(chosen_samples) < num_refs:
            used = set(chosen_samples)
            pool = [
                s_idx
                for s_idx in self.by_writer.get(int(writer_idx), [])
                if int(self.char_idx[s_idx]) != int(exclude_char_idx) and s_idx not in used
            ]
            if not pool:
                raise ValueError(
                    f"Writer {self.writers[writer_idx]} has zero non-target chars excluding {self.chars[exclude_char_idx]}"
                )
            need = num_refs - len(chosen_samples)
            replace = len(pool) < need
            extra = rng.choice(pool, size=need, replace=replace).tolist()
            chosen_samples.extend(int(i) for i in extra)

        ref_imgs = np.stack(
            [self.get_image_float(s) for s in chosen_samples], axis=0
        )[:, None, :, :]
        ref_cids = np.asarray([int(self.char_idx[s]) for s in chosen_samples], dtype=np.int64)
        ref_canons = self.canonical_glyphs[ref_cids][:, None, :, :]
        return ref_imgs, ref_canons, ref_cids


class HWDBContentMatchedPairDataset(Dataset):
    """Unbiased content-matched writer-pair dataset for RDFM / B3-Origin / M2 / M3.

    Each item returns a strict content-matched pair `(a, b)` for target char `c`:
      - `target_a`: `[1, H, W]` real ink density of writer `a` writing `c`
      - `target_b`: `[1, H, W]` real ink density of writer `b` writing `c`
      - `target_canon`: `[1, H, W]` canonical printed glyph `Glyph(c)`
      - `ref_a_imgs`, `ref_a_canons`: `[N, 1, H, W]` writer `a` references (`c` excluded!)
      - `ref_b_imgs`, `ref_b_canons`: `[N, 1, H, W]` writer `b` references (`c` excluded!)
      - `writer_a_idx`, `writer_b_idx`, `char_idx`: int64 metadata for strict auditability

    Sampling guarantees unbiased Bayes consistency:
      - Writers `(a, b)` are drawn uniformly without contrast cherry-picking.
      - Support sets `R_a, R_b` strictly exclude target `c`.
    """

    def __init__(
        self,
        store: HWDBShardStore,
        *,
        num_refs: int = 20,
        epoch_length: int = 16384,
        matched_support_chars: bool = True,
        seed: int = 42,
        deterministic: bool = False,
    ) -> None:
        self.store = store
        self.num_refs = int(num_refs)
        self.epoch_length = int(epoch_length)
        self.matched_support_chars = bool(matched_support_chars)
        self.seed = int(seed)
        self.deterministic = bool(deterministic)
        self._call_counter = 0

    def __len__(self) -> int:
        return self.epoch_length

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        if self.deterministic:
            rng = np.random.default_rng(self.seed + int(index) * 1009)
        else:
            self._call_counter += 1
            rng = np.random.default_rng(
                (self.seed * 1315423911 + int(index) * 2654435761 + self._call_counter * 97)
                & 0xFFFFFFFF
            )

        c_idx = int(self.store.pairable_chars[int(rng.integers(0, len(self.store.pairable_chars)))])
        candidates = self.store.by_char[c_idx]
        pair_pos = rng.choice(len(candidates), size=2, replace=False)
        wa, sa = candidates[int(pair_pos[0])]
        wb, sb = candidates[int(pair_pos[1])]

        preferred_chars: Optional[List[int]] = None
        if self.matched_support_chars:
            # Find common non-target characters written by BOTH wa and wb so support text is balanced.
            chars_a = {int(self.store.char_idx[s]) for s in self.store.by_writer[wa]}
            chars_b = {int(self.store.char_idx[s]) for s in self.store.by_writer[wb]}
            common = list((chars_a & chars_b) - {c_idx})
            if len(common) >= self.num_refs:
                preferred_chars = rng.choice(common, size=self.num_refs, replace=False).tolist()

        ref_a_imgs, ref_a_canons, ref_a_cids = self.store.sample_support_for_writer(
            wa, c_idx, self.num_refs, rng, preferred_char_indices=preferred_chars
        )
        ref_b_imgs, ref_b_canons, ref_b_cids = self.store.sample_support_for_writer(
            wb, c_idx, self.num_refs, rng, preferred_char_indices=preferred_chars
        )

        # Hard zero-leakage assertion inside dataset boundary.
        if c_idx in set(ref_a_cids.tolist()) or c_idx in set(ref_b_cids.tolist()):
            raise RuntimeError("Target character leaked into support set!")

        target_a = self.store.get_image_float(sa)[None, :, :]
        target_b = self.store.get_image_float(sb)[None, :, :]
        target_canon = self.store.canonical_glyphs[c_idx][None, :, :]

        return {
            "target_a": torch.from_numpy(target_a),
            "target_b": torch.from_numpy(target_b),
            "target_canon": torch.from_numpy(target_canon),
            "ref_a_imgs": torch.from_numpy(ref_a_imgs),
            "ref_a_canons": torch.from_numpy(ref_a_canons),
            "ref_b_imgs": torch.from_numpy(ref_b_imgs),
            "ref_b_canons": torch.from_numpy(ref_b_canons),
            "writer_a_idx": torch.tensor(wa, dtype=torch.long),
            "writer_b_idx": torch.tensor(wb, dtype=torch.long),
            "char_idx": torch.tensor(c_idx, dtype=torch.long),
        }


def build_synthetic_hwdb_shard_for_tests(
    output_path: str | Path,
    *,
    num_writers: int = 12,
    num_chars: int = 36,
    canvas_size: int = 128,
    seed: int = 123,
) -> Path:
    """Create a fast synthetic multi-writer shard with distinct slant/width/stroke-bend styles
    for unit tests and CI smoke checks (never used for real benchmarks).
    """
    rng = np.random.default_rng(seed)
    sample_chars = list(
        "实体经济发展高制造业智能技术胡世豪废物牛逼永和大中小人口手木水火土金日月山川天地风云雷电"
    )[:num_chars]
    renderer = CanonicalGlyphRenderer(canvas_size=canvas_size, inner_size=int(canvas_size * 0.72))
    writers = [f"casia_w{9000 + i:04d}" for i in range(num_writers)]

    images_list: List[np.ndarray] = []
    w_idx_list: List[int] = []
    c_idx_list: List[int] = []
    meta_list: List[List[float]] = []

    yy, xx = np.mgrid[0:canvas_size, 0:canvas_size].astype(np.float32)
    cy = 0.5 * (canvas_size - 1)
    cx = 0.5 * (canvas_size - 1)

    for w_i in range(num_writers):
        sx = float(rng.uniform(0.76, 1.24))
        sy = float(rng.uniform(0.80, 1.18))
        shear = float(rng.uniform(-0.26, 0.26))
        bow_amp = float(rng.uniform(-5.0, 5.0))
        gamma = float(rng.uniform(0.75, 1.35))
        for c_i, ch in enumerate(sample_chars):
            base = renderer.render(ch)
            # Apply writer-specific affine + non-linear local bow warp + stroke weight gamma.
            dx = xx - cx
            dy = yy - cy
            src_x = cx + dx / sx + shear * dy + bow_amp * np.sin(dy / 22.0)
            src_y = cy + dy / sy + 0.5 * bow_amp * np.cos(dx / 26.0)
            ix = np.clip(np.round(src_x).astype(np.int32), 0, canvas_size - 1)
            iy = np.clip(np.round(src_y).astype(np.int32), 0, canvas_size - 1)
            warped = np.power(np.clip(base[iy, ix], 0.0, 1.0), gamma)
            warped[warped < 0.03] = 0.0
            images_list.append(np.clip(np.round(warped * 255.0), 0, 255).astype(np.uint8))
            w_idx_list.append(w_i)
            c_idx_list.append(c_i)
            meta_list.append([float(canvas_size * sx), float(canvas_size * sy), sx / sy, float(warped.mean())])

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        images=np.stack(images_list, axis=0),
        writer_idx=np.asarray(w_idx_list, dtype=np.int32),
        char_idx=np.asarray(c_idx_list, dtype=np.int32),
        meta=np.asarray(meta_list, dtype=np.float32),
        writers=np.asarray(writers, dtype=object),
        chars=np.asarray(sample_chars, dtype=object),
        split_name=np.asarray("synthetic_test"),
        canvas_size=np.asarray(canvas_size, dtype=np.int32),
    )
    return out
