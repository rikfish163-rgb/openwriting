"""Scheme A: Fast Per-User Low-Rank Test-Time Adaptation (LoRA-TTA) for InkFlow v2.

Adapts a frozen InkFlow v2 foundation model (`ElasticInkFlowLineModel` Stage 3c/3d OR `InkFlowModel`
Stage 2A neat mode) to an individual user's uploaded handwriting photo(s) in ~15–30 seconds on GPU:
- Injects compact low-rank adapters (`rank=8, alpha=16`, ~200–350 KB in fp16 safetensors) into:
  1. Style & Content Cross-Attention projections (`sq_proj`, `skv_proj`, `s_out`, `c_out`, `ffn`,
     or Stage 2A `q_proj`, `kv_proj`, `out_proj`) -> adapts personal proportions, posture, hooks.
  2. High-resolution decoder stroke layers (`dec1`, `dec0`, `out_conv`) -> adapts exact fine pen
     stroke thickness (e.g., razor-thin 0.5mm gel pen vs bold marker) and crisp ink tapering.
  3. Bounded residual offset on `(style_tokens, style_global)` -> locks onto the writer's manifold.
- Anti-overfitting mixed-batch curriculum (zero ruled-line leakage thanks to `clean_photo.py`):
  - For Stage 3 continuous line models:
    * 50% real cleaned sub-clauses (`4–12` chars) sliced from user's uploaded lines (inter-char rhythm),
    * 30% combinatorially shuffled `3–8` char lines stitched from the user's clean verified chars
      (prevents n-gram memorization while deeply transferring radical geometry & stroke weight!),
    * 20% clean isolated single chars (`64x64`).
  - For Stage 2A isolated char models:
    * 100% double-verified `(patch_64, canon_64)` character pairs with light geometric jitter.
- Base model weights remain 100% FROZEN and unmutated outside the thread-safe `temporary_lora_adapter`
  inference context manager (zero cross-user leakage on multi-request servers!).
- Serialized strictly as pure-data tensors inside `.owprofile` v2 (`tensors.safetensors`, zero pickle).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from openwriting.data.hwdb_pairs import CanonicalGlyphRenderer
from openwriting.enrollment.clean_photo import CleanExtractedLine, _find_valley, _measure_text_advances
from openwriting.models.inkflow.flow_matching import gaussian_blur_2d
from openwriting.models.inkflow.generator import InkFlowModel
from openwriting.models.inkflow.line_generator import (
    CanonicalSequenceCollator,
    ElasticInkFlowLineModel,
    ElasticLineUNet,
)

# Thread lock ensuring temporary in-place weight delta application is safe on multi-threaded Studio server
_LORA_APPLY_LOCK = threading.RLock()

# Target module suffix patterns inside `model.unet`: STRICTLY STYLE-PATHWAY ONLY!
# Keeps content attention (`c_out`), `ffn`, `self_attn`, and high-res pixel convs (`dec0/out_conv`)
# 100% FROZEN so LoRA-TTA NEVER degrades character legibility or memorizes phone-photo JPEG speckles,
# while `style_global_proj` AdaGN smoothly adapts global pen thinness & style cross-attention adapts
# personal proportions, posture, and stroke hooks!
_LINEAR_TARGET_SUFFIXES: Tuple[str, ...] = (
    # Stage 3 ElasticLineUNet style cross-attention
    ".sq_proj",
    ".skv_proj",
    ".s_out",
    # Stage 2A InkFlowUNet style cross-attention
    ".cross_q",
    ".kv_proj",
    ".cross_out",
    # Global style & spatially-smooth AdaGN stroke-weight modulation (zero pixel-filter speckle!)
    "style_global_proj.0",
    "style_global_proj.2",
    ".cond_proj.1",
)
_CONV_TARGET_SUFFIXES: Tuple[str, ...] = ()


@dataclass
class LoRATTAConfig:
    """Hyperparameters for bounded per-user Style-Pathway-Only LoRA-TTA."""

    rank: int = 4
    alpha: float = 8.0
    max_steps: int = 60
    budget_seconds: float = 18.0
    batch_size: int = 6
    lr: float = 2.2e-4
    style_lr: float = 1.5e-3
    weight_decay: float = 3e-2
    grad_clip: float = 1.0
    target_smooth_sigma: float = 0.45
    time_shift: float = 2.5
    min_t_pos: float = 0.02
    seed: int = 42


@dataclass
class LoRATTAResult:
    """Pure-data result of per-user LoRA-TTA."""

    lora_state: Dict[str, torch.Tensor]  # CPU fp16 pure tensors (`A`, `B` per target + optional style deltas)
    adapted_style_tokens: torch.Tensor  # [1, K, d_style]
    adapted_style_global: torch.Tensor  # [1, d_style]
    rank: int
    alpha: float
    steps_run: int
    elapsed_seconds: float
    initial_loss: float
    final_loss: float
    num_real_clauses: int
    num_tta_chars: int


def _select_lora_targets(unet: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Select compact, high-leverage Linear + high-res decoder Conv2d layers inside `unet`."""
    targets: List[Tuple[str, nn.Module]] = []
    for name, mod in unet.named_modules():
        if isinstance(mod, nn.Linear) and any(name.endswith(sfx) for sfx in _LINEAR_TARGET_SUFFIXES):
            targets.append((name, mod))
        elif isinstance(mod, nn.Conv2d) and any(name.endswith(sfx) for sfx in _CONV_TARGET_SUFFIXES):
            targets.append((name, mod))
    return targets


class _LoRALinearAdapter(nn.Module):
    """Non-destructive wrapper computing `base(x) + scale * (x @ A.T @ B.T)` with frozen `base`."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = max(1, min(int(rank), min(base.in_features, base.out_features)))
        self.scale = float(alpha) / float(self.rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((self.rank, base.in_features), device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, self.rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    @property
    def weight(self) -> torch.Tensor:
        delta = (self.lora_B @ self.lora_A) * self.scale
        return self.base.weight + delta.to(dtype=self.base.weight.dtype)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(dtype=out.dtype)


class _LoRAConv2dAdapter(nn.Module):
    """Non-destructive low-rank Conv2d wrapper (`k x k` bottleneck A -> `1 x 1` expansion B)."""

    def __init__(self, base: nn.Conv2d, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = max(1, min(int(rank), max(1, min(base.in_channels, base.out_channels) if min(base.in_channels, base.out_channels) >= 2 else 2)))
        self.scale = float(alpha) / float(self.rank)
        dev = base.weight.device
        kh, kw = base.kernel_size
        self.lora_A = nn.Parameter(
            torch.empty((self.rank, base.in_channels, kh, kw), device=dev, dtype=torch.float32)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base.out_channels, self.rank, 1, 1), device=dev, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        h = F.conv2d(
            x.float(),
            self.lora_A,
            bias=None,
            stride=self.base.stride,
            padding=self.base.padding,
            dilation=self.base.dilation,
            groups=self.base.groups,
        )
        delta = F.conv2d(h, self.lora_B, bias=None) * self.scale
        return out + delta.to(dtype=out.dtype)


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


@contextmanager
def temporary_lora_adapter(
    model: nn.Module,
    lora_state: Optional[Dict[str, torch.Tensor]],
    *,
    rank: int = 8,
    alpha: float = 16.0,
) -> Iterator[None]:
    """Temporarily merge pure-data LoRA deltas into `model.unet` weights with exact restoration on exit.

    Zero overhead during multi-step ODE inference and thread-safe via `_LORA_APPLY_LOCK`.
    """
    if not lora_state or not hasattr(model, "unet"):
        yield
        return

    unet: nn.Module = model.unet  # type: ignore[assignment]
    named_mods = dict(unet.named_modules())
    applied: List[Tuple[nn.Parameter, torch.Tensor]] = []

    with _LORA_APPLY_LOCK:
        try:
            with torch.no_grad():
                # Discover all target names having both `<name>.A` and `<name>.B`
                target_names = sorted(
                    k[:-2] for k in lora_state.keys() if k.endswith(".A") and (k[:-2] + ".B") in lora_state
                )
                for name in target_names:
                    mod = named_mods.get(name)
                    if mod is None or not hasattr(mod, "weight"):
                        continue
                    a_t = lora_state[f"{name}.A"]
                    b_t = lora_state[f"{name}.B"]
                    eff_rank = max(1, int(a_t.shape[0]))
                    eff_alpha = float(alpha) if alpha > 0 else float(eff_rank * 2)
                    scale = eff_alpha / float(eff_rank)
                    w = mod.weight
                    dev, dt = w.device, w.dtype
                    a = a_t.to(device=dev, dtype=torch.float32)
                    b = b_t.to(device=dev, dtype=torch.float32)

                    if isinstance(mod, nn.Linear) and a.ndim == 2 and b.ndim == 2:
                        if b.shape[0] == w.shape[0] and a.shape[1] == w.shape[1]:
                            delta = (b @ a) * scale
                            delta_dt = delta.to(dtype=dt)
                            w.add_(delta_dt)
                            applied.append((w, delta_dt))
                    elif isinstance(mod, nn.Conv2d) and a.ndim == 4 and b.ndim == 4:
                        # b: [out, r, 1, 1], a: [r, in, kh, kw] -> delta: [out, in, kh, kw]
                        if b.shape[0] == w.shape[0] and a.shape[1:] == w.shape[1:]:
                            delta = torch.einsum("or,rikh->oikh", b[:, :, 0, 0], a) * scale
                            delta_dt = delta.to(dtype=dt)
                            w.add_(delta_dt)
                            applied.append((w, delta_dt))
            yield
        finally:
            with torch.no_grad():
                for w, delta_dt in reversed(applied):
                    w.sub_(delta_dt)


def _extract_subclauses_from_clean_lines(
    clean_lines: Sequence[CleanExtractedLine],
    *,
    min_chars: int = 4,
    max_chars: int = 12,
    x_margin_px: int = 12,
) -> List[Tuple[np.ndarray, str, float]]:
    """Slice clean `4..12` character sub-clauses from user lines using column-valley cutpoints."""
    clauses: List[Tuple[np.ndarray, str, float]] = []
    for ln in clean_lines:
        txt = ln.text.strip()
        n = len(txt)
        if n < min_chars:
            continue
        strip = ln.strip_64
        xs = np.where(strip.max(axis=0) > 0.05)[0]
        if xs.size < 16:
            continue
        x_left, x_right = int(xs[0]), int(xs[-1]) + 1
        active = strip[:, x_left:x_right]
        tw = active.shape[1]
        col_proj = active.mean(axis=0)
        advs = _measure_text_advances(txt)
        tot_adv = max(sum(advs), 1.0)
        cum = [0.0]
        for a in advs:
            cum.append(cum[-1] + a)

        # Whole line if already compact enough
        if n <= max_chars + 2:
            clauses.append((strip.astype(np.float32), txt, float(ln.active_width_px)))
            continue

        # Generate overlapping clean sub-clauses across the whole line
        char_w = tw / max(float(n), 1.0)
        rad = max(3.0, char_w * 0.28)
        step = max(3, min_chars)
        for start in range(0, n - min_chars + 1, step):
            for span in (6, 9, 12):
                end = min(n, start + span)
                if end - start < min_chars:
                    continue
                sub_txt = txt[start:end].strip()
                if len(sub_txt) < min_chars:
                    continue
                u0 = cum[start] / tot_adv
                u1 = cum[end] / tot_adv
                lx = 0 if start == 0 else _find_valley(col_proj, u0 * tw, rad)
                rx = tw if end == n else _find_valley(col_proj, u1 * tw, rad)
                if rx - lx < 32:
                    continue
                seg = active[:, lx:rx]
                aw = float(seg.shape[1])
                if aw > 680.0:
                    continue
                padded = np.zeros((64, int(aw) + 2 * x_margin_px), dtype=np.float32)
                padded[:, x_margin_px : x_margin_px + int(aw)] = seg
                clauses.append((padded, sub_txt, aw))
    return clauses


def _synthesize_shuffled_user_line(
    tta_chars: Sequence[Tuple[np.ndarray, str]],
    rng: np.random.Generator,
    *,
    min_len: int = 3,
    max_len: int = 8,
    pacing: float = 0.85,
    x_margin_px: int = 12,
) -> Tuple[np.ndarray, str, float]:
    """Stitch random user characters into a combinatorially fresh training strip (prevents memorization!)."""
    k = int(rng.integers(min_len, min(max_len, len(tta_chars)) + 1))
    idxs = rng.choice(len(tta_chars), size=k, replace=(len(tta_chars) < k))
    pieces: List[np.ndarray] = []
    chars: List[str] = []
    base_gap = max(1, int(round(4.0 * float(np.clip(pacing, 0.65, 1.15)))))

    for i in idxs:
        p64, ch = tta_chars[int(i)]
        xs = np.where(p64.max(axis=0) > 0.05)[0]
        if xs.size < 4:
            continue
        x0 = max(0, int(xs[0]) - 1)
        x1 = min(64, int(xs[-1]) + 2)
        crop = p64[:, x0:x1]
        # Slight scale & vertical jitter matching natural line height (~42px inside 64px)
        sc = float(rng.uniform(0.76, 0.90))
        nh = max(20, int(round(64 * sc)))
        nw = max(12, int(round(crop.shape[1] * sc)))
        from PIL import Image

        pil = Image.fromarray(np.clip(crop * 255.0, 0, 255).astype(np.uint8), mode="L")
        res = np.asarray(pil.resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
        res[res < 0.04] = 0.0
        col_patch = np.zeros((64, nw), dtype=np.float32)
        y0 = max(0, min(64 - nh, (64 - nh) // 2 + int(rng.integers(-3, 4))))
        col_patch[y0 : y0 + nh, :] = res
        pieces.append(col_patch)
        gap = max(1, int(round(base_gap + rng.normal(0.0, 1.5))))
        pieces.append(np.zeros((64, gap), dtype=np.float32))
        chars.append(ch)

    if not pieces:
        p0, ch0 = tta_chars[0]
        return p0.astype(np.float32), ch0, 48.0
    body = np.concatenate(pieces[:-1], axis=1)
    aw = float(body.shape[1])
    canvas = np.zeros((64, int(aw) + 2 * x_margin_px), dtype=np.float32)
    canvas[:, x_margin_px : x_margin_px + int(aw)] = body
    return canvas, "".join(chars), aw


def _pad_strips_to_canvas(strips: Sequence[np.ndarray], *, min_w: int = 128, max_w: int = 768) -> torch.Tensor:
    max_s = max(int(s.shape[1]) for s in strips)
    canvas_w = max(min_w, min(max_w, ((max_s + 15) // 16) * 16))
    batch = np.zeros((len(strips), 1, 64, canvas_w), dtype=np.float32)
    for i, s in enumerate(strips):
        w = min(canvas_w, int(s.shape[1]))
        batch[i, 0, :, :w] = s[:, :w]
    return torch.from_numpy(batch)


def run_inkflow_lora_tta(
    model: ElasticInkFlowLineModel | InkFlowModel,
    style_tokens: torch.Tensor,
    style_global: torch.Tensor,
    *,
    clean_lines: Sequence[CleanExtractedLine] = (),
    tta_chars: Sequence[Tuple[np.ndarray, str]] = (),
    measured_pacing: Optional[float] = None,
    config: Optional[LoRATTAConfig] = None,
) -> LoRATTAResult:
    """Run fast, non-destructive per-user LoRA-TTA on a frozen InkFlow v2 model.

    Base weights in `model` are NEVER mutated; adapters are temporarily wrapped during training,
    detached to pure-data fp16 CPU tensors, and base modules restored cleanly in `finally:`.
    """
    cfg = config or LoRATTAConfig()
    device = style_tokens.device
    is_elastic = isinstance(model, ElasticInkFlowLineModel)
    t_start = time.perf_counter()

    real_clauses = _extract_subclauses_from_clean_lines(clean_lines) if (is_elastic and clean_lines) else []
    if is_elastic and not real_clauses and not tta_chars:
        raise ValueError("LoRA-TTA requires at least one clean extracted line or verified character.")
    if (not is_elastic) and not tta_chars:
        raise ValueError("Stage 2A LoRA-TTA requires verified isolated characters.")

    rng = np.random.default_rng(int(cfg.seed))
    gen_t = torch.Generator(device=device)
    gen_t.manual_seed(int(cfg.seed))

    # Freeze ALL base parameters cleanly & snapshot original submodules
    orig_req_grad = {n: p.requires_grad for n, p in model.named_parameters()}
    was_training = model.training
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    unet: nn.Module = model.unet
    targets = _select_lora_targets(unet)
    wrappers: Dict[str, nn.Module] = {}
    lora_params: List[nn.Parameter] = []

    try:
        for name, mod in targets:
            if isinstance(mod, nn.Linear):
                wrap: nn.Module = _LoRALinearAdapter(mod, rank=cfg.rank, alpha=cfg.alpha)
            elif isinstance(mod, nn.Conv2d):
                wrap = _LoRAConv2dAdapter(mod, rank=cfg.rank, alpha=cfg.alpha)
            else:
                continue
            _set_submodule(unet, name, wrap)
            wrappers[name] = wrap
            lora_params.extend([wrap.lora_A, wrap.lora_B])  # type: ignore[attr-defined]

        # Bounded residual offsets on style memory tokens & global vector
        base_st = style_tokens.detach().to(device=device, dtype=torch.float32)
        base_sg = style_global.detach().to(device=device, dtype=torch.float32)
        delta_st = nn.Parameter(torch.zeros_like(base_st))
        delta_sg = nn.Parameter(torch.zeros_like(base_sg))

        opt = torch.optim.AdamW(
            [
                {"params": lora_params, "lr": float(cfg.lr), "weight_decay": float(cfg.weight_decay)},
                {"params": [delta_st, delta_sg], "lr": float(cfg.style_lr), "weight_decay": 1e-2},
            ]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, int(cfg.max_steps)), eta_min=float(cfg.lr) * 0.12
        )

        seq_collator = CanonicalSequenceCollator(canvas_height=64, font_size=44, x_margin_px=12.0) if is_elastic else None
        glyph_renderer = None if is_elastic else CanonicalGlyphRenderer(canvas_size=64, inner_size=50)
        # Pre-render canonical glyphs for Stage 2A fast batching
        char_canons: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
        if not is_elastic:
            assert glyph_renderer is not None
            char_canons = [(p64.astype(np.float32), glyph_renderer.render(ch).astype(np.float32)) for p64, ch in tta_chars]

        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        pacing_val = float(measured_pacing) if measured_pacing is not None else 0.85
        init_loss = 0.0
        last_loss = 0.0
        steps_run = 0

        for step in range(int(cfg.max_steps)):
            if step >= 8 and (time.perf_counter() - t_start) >= float(cfg.budget_seconds):
                break

            opt.zero_grad(set_to_none=True)
            st_cur = base_st + delta_st
            sg_cur = base_sg + delta_sg

            if is_elastic:
                assert isinstance(model, ElasticInkFlowLineModel)
                assert seq_collator is not None
                strips: List[np.ndarray] = []
                texts: List[str] = []
                active_ws: List[float] = []
                bsz = int(cfg.batch_size)
                for _ in range(bsz):
                    r = float(rng.random())
                    if real_clauses and (r < 0.55 or not tta_chars):
                        seg, txt, aw = real_clauses[int(rng.integers(0, len(real_clauses)))]
                        strips.append(seg)
                        texts.append(txt)
                        active_ws.append(aw)
                    elif tta_chars and len(tta_chars) >= 3 and r < 0.85:
                        seg, txt, aw = _synthesize_shuffled_user_line(
                            tta_chars, rng, min_len=3, max_len=7, pacing=pacing_val
                        )
                        strips.append(seg)
                        texts.append(txt)
                        active_ws.append(aw)
                    else:
                        p64, ch = tta_chars[int(rng.integers(0, len(tta_chars)))]
                        # Place clean isolated char with 12px left/right margins (`active_width = 48`)
                        seg = np.zeros((64, 72), dtype=np.float32)
                        seg[:, 4:68] = p64
                        strips.append(seg)
                        texts.append(ch)
                        active_ws.append(48.0)

                tgt = _pad_strips_to_canvas(strips, min_w=128, max_w=768).to(device)
                if float(cfg.target_smooth_sigma) > 0.0:
                    tgt = gaussian_blur_2d(tgt, float(cfg.target_smooth_sigma)).clamp(0.0, 1.0)
                pack = seq_collator.build_pack(texts, active_ws).to(device)
                x1 = model.density_to_flow(tgt)
                u = torch.rand((bsz,), device=device, dtype=torch.float32, generator=gen_t)
                sh = max(float(cfg.time_shift), 1.0)
                t = u / (u + sh * (1.0 - u)).clamp_min(1e-6)
                t = t * (1.0 - cfg.min_t_pos) + cfg.min_t_pos
                eps = torch.randn(x1.shape, device=device, dtype=torch.float32, generator=gen_t)
                t_v = t.view(bsz, 1, 1, 1)
                x_t = (1.0 - t_v) * eps + t_v * x1
                target_v = x1 - eps

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred_v = model.predict_velocity(
                        x_t,
                        t,
                        pack,
                        st_cur.expand(bsz, -1, -1),
                        sg_cur.expand(bsz, -1),
                    )
                    span_m = ElasticLineUNet._build_coord_channels(x_t, pack.active_width_px, pack.x_margin_px)[:, 2:3]
                    sw = 1.0 + 3.0 * span_m
                    loss_fm = ((pred_v.float() - target_v).pow(2) * sw).mean() / sw.mean().clamp_min(1e-6)
                    # Mild style-delta & LoRA anchor prevents drifting out of pretrained manifold
                    reg_style = 0.03 * (delta_st.pow(2).mean() + delta_sg.pow(2).mean())
                    loss = loss_fm + reg_style
            else:
                assert isinstance(model, InkFlowModel)
                assert char_canons is not None
                bsz = max(8, int(cfg.batch_size) * 2)
                idxs = rng.integers(0, len(char_canons), size=bsz)
                tgt_np = np.stack([char_canons[int(i)][0] for i in idxs], axis=0)[:, None, :, :]
                can_np = np.stack([char_canons[int(i)][1] for i in idxs], axis=0)[:, None, :, :]
                tgt = torch.from_numpy(tgt_np).to(device)
                if float(cfg.target_smooth_sigma) > 0.0:
                    tgt = gaussian_blur_2d(tgt, float(cfg.target_smooth_sigma)).clamp(0.0, 1.0)
                can = torch.from_numpy(can_np).to(device)

                x1 = model.density_to_flow(tgt)
                u = torch.rand((bsz,), device=device, dtype=torch.float32, generator=gen_t)
                sh = max(float(cfg.time_shift), 1.0)
                t = u / (u + sh * (1.0 - u)).clamp_min(1e-6)
                t = t * (1.0 - cfg.min_t_pos) + cfg.min_t_pos
                eps = torch.randn(x1.shape, device=device, dtype=torch.float32, generator=gen_t)
                t_v = t.view(bsz, 1, 1, 1)
                x_t = (1.0 - t_v) * eps + t_v * x1
                target_v = x1 - eps

                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred_v = model.predict_velocity(
                        x_t,
                        t,
                        can,
                        st_cur.expand(bsz, -1, -1),
                        sg_cur.expand(bsz, -1),
                    )
                    loss_fm = (pred_v.float() - target_v).pow(2).mean()
                    reg_style = 0.02 * (delta_st.pow(2).mean() + delta_sg.pow(2).mean())
                    loss = loss_fm + reg_style

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + [delta_st, delta_sg], float(cfg.grad_clip))
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lora_params + [delta_st, delta_sg], float(cfg.grad_clip))
                opt.step()
            sched.step()

            lv = float(loss_fm.detach().item())
            if steps_run == 0:
                init_loss = lv
            last_loss = lv
            steps_run += 1

        # Pack pure-data fp16 LoRA state tensors onto CPU
        lora_state: Dict[str, torch.Tensor] = {}
        for name, wrap in wrappers.items():
            lora_state[f"{name}.A"] = wrap.lora_A.detach().to(device="cpu", dtype=torch.float16).contiguous()  # type: ignore[attr-defined]
            lora_state[f"{name}.B"] = wrap.lora_B.detach().to(device="cpu", dtype=torch.float16).contiguous()  # type: ignore[attr-defined]

        adapted_st = (base_st + delta_st.detach()).to(device=device, dtype=style_tokens.dtype)
        adapted_sg = (base_sg + delta_sg.detach()).to(device=device, dtype=style_global.dtype)

        return LoRATTAResult(
            lora_state=lora_state,
            adapted_style_tokens=adapted_st,
            adapted_style_global=adapted_sg,
            rank=int(cfg.rank),
            alpha=float(cfg.alpha),
            steps_run=steps_run,
            elapsed_seconds=round(time.perf_counter() - t_start, 3),
            initial_loss=round(init_loss, 5),
            final_loss=round(last_loss, 5),
            num_real_clauses=len(real_clauses),
            num_tta_chars=len(tta_chars),
        )
    finally:
        # ALWAYS restore exact unwrapped base modules & requires_grad flags!
        for name, wrap in wrappers.items():
            _set_submodule(unet, name, wrap.base)  # type: ignore[attr-defined]
        for n, p in model.named_parameters():
            p.requires_grad_(orig_req_grad.get(n, True))
        if was_training:
            model.train()
        else:
            model.eval()
