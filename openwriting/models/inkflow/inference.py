"""End-to-end InkFlow v2 inference, safe `.owprofile` v2 enrollment, and R2 Kubelka-Munk page compositing.

Unifies BOTH Stage 2A (3,755-char `64x64`) and Stage 2B (continuous `64xW` Chinese text lines +
3,755-char replay) checkpoints cleanly behind one deep module for Studio Web UI & CLI:
1. Casual photo enrollment via v2 `ReferencePreprocessor` (zero ruled-line leakage) + optional
   RapidOCR content-normalized encoding -> validated pure-data `WriterProfileV2` (`.owprofile`).
2. Continuous line synthesis (`64 x W` native single-pass ODE for Stage 2B line checkpoints, or
   batched per-glyph rhythmic layout for char-only checkpoints) plus isolated `64x64` glyph
   synthesis for grid cells, table cells, and formulas.
3. Physical Tier R2 Kubelka-Munk optical mixing (gel / ballpoint / fountain / pencil + arbitrary
   hex ink color + paper relief + specular sheen + optional camera photo mode) onto any built-in
   or custom uploaded PDF/PNG template.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import uuid

import numpy as np
from PIL import Image, ImageDraw
import torch

from openwriting.contracts import (
    ConstraintFlag,
    DocumentGraph,
    NodeType,
    PenType,
    make_sample_material_posterior,
)
from openwriting.data.hwdb_lines import CanonicalLineRenderer
from openwriting.data.hwdb_pairs import CanonicalGlyphRenderer
from openwriting.enrollment.clean_photo import CleanExtractedLine, extract_clean_enrollment_data
from openwriting.enrollment.profile_v2 import WriterProfileV2
from openwriting.models.inkflow.generator import InkFlowConfig, InkFlowModel
from openwriting.models.inkflow.line_generator import (
    CanonicalSequenceCollator,
    ElasticInkFlowLineModel,
    ElasticLineConfig,
    sample_elastic_line_ode,
)
from openwriting.models.inkflow.lora_tta import (
    LoRATTAConfig,
    run_inkflow_lora_tta,
    temporary_lora_adapter,
)
from openwriting.models.inkflow.sampler import sample_ink_ode
from openwriting.models.shared.stroke_bank import OP_AIR_MOVE, OP_LIFT, StrokeBank
from openwriting.renderer.camera import CameraConfig, apply_camera_pipeline, linear_to_srgb
from openwriting.renderer.compositor import LoadedTemplate, load_template
from openwriting.renderer.graphite import paper_heightmap_mm
from openwriting.renderer.pdf_export import export_print_pdf
from openwriting.renderer.r1_deposition import R1TileOutput, decode_material
from openwriting.renderer.r2_kubelka_munk import apply_r2_tile


def _parse_hex_to_linear_rgb(color: str) -> tuple[float, float, float]:
    s = str(color or "#141928").strip()
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) == 6:
            vals = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
            return tuple(
                c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in vals
            )  # type: ignore[return-value]
    return (0.007, 0.010, 0.021)


@dataclass
class EnrolledInkFlowStyle:
    """In-memory enrolled style memory plus writing-geometry & optional LoRA-TTA provenance."""

    style_tokens: torch.Tensor  # [1, K, d_style]
    style_global: torch.Tensor  # [1, d_style]
    num_patches: int
    num_ocr_matched: int
    ocr_chars: str
    quality_score: float
    profile_id: str = ""
    encoder_version: str = "inkflow_v2"
    measured_pacing: Optional[float] = None
    estimated_neatness: float = 0.72
    stroke_width_ratio: float = 0.14
    clean_lines: List[CleanExtractedLine] = field(default_factory=list)
    tta_chars: List[Tuple[np.ndarray, str]] = field(default_factory=list)
    lora_state: Optional[Dict[str, torch.Tensor]] = None
    lora_rank: int = 0
    lora_alpha: float = 0.0
    adapted: bool = False
    tta_metrics: Optional[Dict[str, Any]] = None


class InkFlowSynthesizer:
    """High-level InkFlow v2 inference engine supporting both continuous lines and isolated chars."""

    def __init__(
        self,
        model: InkFlowModel | ElasticInkFlowLineModel,
        *,
        device: str | torch.device = "cpu",
        resolution: int = 64,
        time_shift: float = 2.5,
        supports_lines: bool = False,
        is_elastic_line: bool = False,
        line_font_size: Optional[int] = None,
        line_default_pacing: float = 0.74,
        max_line_chars: int = 24,
        checkpoint_path: Optional[Path] = None,
        encoder_version: str = "inkflow_v2_poc",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.resolution = int(resolution)
        self.time_shift = float(time_shift)
        self.is_elastic_line = bool(is_elastic_line) or isinstance(model, ElasticInkFlowLineModel)
        self.supports_lines = bool(supports_lines) or self.is_elastic_line
        self.max_line_chars = max(4, int(max_line_chars))
        self.checkpoint_path = checkpoint_path
        self.encoder_version = str(encoder_version)
        # Verified Pareto sweet-spot for Stage 3c/3d: strong writer likeness (Gate 3 = 81.25%) + crisp legibility!
        self.default_cfg_scale: float = 2.4 if self.is_elastic_line else 2.6
        self.default_content_cfg_scale: float = 3.2 if self.is_elastic_line else 1.6

        self.glyph_renderer = CanonicalGlyphRenderer(
            canvas_size=self.resolution, inner_size=int(round(self.resolution * 0.78))
        )
        self.line_renderer = CanonicalLineRenderer(
            canvas_height=self.resolution,
            font_size=int(line_font_size) if line_font_size is not None else int(round(self.resolution * 0.53)),
            default_pacing=float(line_default_pacing),
        )
        self.seq_collator: Optional[CanonicalSequenceCollator] = (
            CanonicalSequenceCollator(canvas_height=self.resolution, font_size=44, x_margin_px=12.0)
            if self.is_elastic_line
            else None
        )
        self.char_seq_collator: Optional[CanonicalSequenceCollator] = (
            CanonicalSequenceCollator(canvas_height=self.resolution, font_size=44, x_margin_px=8.0)
            if self.is_elastic_line
            else None
        )
        self._ocr_engine: Any = None
        self._ocr_checked: bool = False

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: str | torch.device = "cpu",
    ) -> "InkFlowSynthesizer":
        p = Path(ckpt_path)
        ck = torch.load(p, map_location="cpu", weights_only=False)
        sd = ck.get("state_dict", ck)
        arch = str(ck.get("arch", ""))
        stage = str(ck.get("stage", ""))
        mode = str(ck.get("mode", "rdfm"))
        preset = str(ck.get("preset", "poc"))
        resolution = int(ck.get("resolution", 64))
        time_shift = float(ck.get("loss_cfg", {}).get("time_shift", 2.5))

        is_elastic = arch.startswith("elastic_line") or (
            isinstance(sd, dict) and any(k.startswith("seq_encoder.") for k in sd.keys())
        )
        if is_elastic:
            use_mono = isinstance(sd, dict) and any(k.startswith("boundary_head.") for k in sd.keys())
            use_neat = isinstance(sd, dict) and any(k.startswith("unet.neatness_mlp.") for k in sd.keys())
            ecfg = (
                ElasticLineConfig.tiny(use_monotonic_boundary=use_mono, use_neatness_cond=use_neat)
                if preset == "tiny"
                else ElasticLineConfig.base(use_monotonic_boundary=use_mono, use_neatness_cond=use_neat)
            )
            model: InkFlowModel | ElasticInkFlowLineModel = ElasticInkFlowLineModel(ecfg)
            model.load_state_dict(sd, strict=True)
            enc_ver = f"inkflow_v2_{arch or 'elastic_line'}_{mode}_{preset}"
            return cls(
                model,
                device=device,
                resolution=resolution,
                time_shift=time_shift,
                supports_lines=True,
                is_elastic_line=True,
                max_line_chars=min(int(ck.get("max_line_chars", 22)), 22),
                checkpoint_path=p,
                encoder_version=enc_ver,
            )

        cfg = (
            InkFlowConfig.tiny()
            if preset == "tiny"
            else InkFlowConfig.full()
            if preset == "full"
            else InkFlowConfig.poc()
        )
        model = InkFlowModel(cfg)
        model.load_state_dict(sd, strict=True)

        supports_lines = ("line" in stage.lower()) or ("canvas_width" in ck)
        enc_ver = f"inkflow_v2_{stage or mode}_{preset}"
        return cls(
            model,
            device=device,
            resolution=resolution,
            time_shift=time_shift,
            supports_lines=supports_lines,
            is_elastic_line=False,
            line_font_size=int(ck["line_font_size"]) if "line_font_size" in ck else None,
            line_default_pacing=float(ck.get("line_default_pacing", 0.74)),
            max_line_chars=int(ck.get("max_line_chars", 24)),
            checkpoint_path=p,
            encoder_version=enc_ver,
        )

    def _get_ocr_rec(self):
        if self._ocr_checked:
            return self._ocr_engine
        self._ocr_checked = True
        try:
            from rapidocr_onnxruntime import RapidOCR

            ocr = RapidOCR()
            rec = getattr(ocr, "text_rec", None) or getattr(ocr, "text_recognizer", None)
            self._ocr_engine = (ocr, rec)
        except Exception:
            self._ocr_engine = None
        return self._ocr_engine

    def _transcribe_patches(
        self, patches_density: np.ndarray
    ) -> Tuple[Optional[np.ndarray], np.ndarray, List[str]]:
        eng = self._get_ocr_rec()
        n = len(patches_density)
        if eng is None or n == 0:
            return None, np.zeros((n,), dtype=bool), [""] * n
        ocr, rec_fn = eng
        canons: List[np.ndarray] = []
        has_mask: List[bool] = []
        texts: List[str] = []
        for p in patches_density[:, 0]:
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
                if len(txt) == 1 and "\u4e00" <= txt <= "\u9fff" and score >= 0.72:
                    ch = txt
            texts.append(ch)
            if ch:
                canons.append(self.glyph_renderer.render(ch))
                has_mask.append(True)
            else:
                canons.append(np.zeros_like(p))
                has_mask.append(False)

        mask_arr = np.asarray(has_mask, dtype=bool)
        if not bool(mask_arr.any()):
            return None, mask_arr, texts
        return np.stack(canons, axis=0)[:, None, :, :].astype(np.float32), mask_arr, texts

    @torch.no_grad()
    def enroll_images(
        self,
        images_rgb: Sequence[np.ndarray],
        *,
        max_patches: int = 24,
        use_ocr: bool = True,
        profile_id: Optional[str] = None,
        display_name: str = "My Handwriting",
    ) -> Tuple[EnrolledInkFlowStyle, WriterProfileV2]:
        """Extract ruled-line-free patches & lines from casual photos and encode into `.owprofile` v2."""
        ocr_eng = self._get_ocr_rec() if use_ocr else None
        bundle = extract_clean_enrollment_data(
            images_rgb,
            ocr_engine=ocr_eng,
            glyph_renderer=self.glyph_renderer,
            max_patches=max_patches,
            resolution=self.resolution,
            use_ocr=use_ocr,
        )
        patches_np = bundle.patches_64
        ref_i = torch.from_numpy(patches_np).unsqueeze(0).to(self.device)

        canons_np = bundle.canons_64
        has_mask = bundle.has_canon
        texts = bundle.ocr_chars
        if canons_np is None and use_ocr and ocr_eng is not None:
            canons_np, has_mask, texts = self._transcribe_patches(patches_np)

        n_ocr = int(has_mask.sum())
        if canons_np is not None and n_ocr >= 2:
            ref_c = torch.from_numpy(canons_np).unsqueeze(0).to(self.device)
            has_c = torch.from_numpy(has_mask).unsqueeze(0).to(self.device)
            st, sg = self.model.encode_style(ref_i, ref_c, has_canon=has_c)
        else:
            st, sg = self.model.encode_style(ref_i, None)

        # Compute clean quality proxy from ink density richness, OCR match ratio, and patch count
        n_patches = int(len(patches_np))
        mean_mass = float(patches_np.mean())
        ocr_bonus = 0.10 * (float(n_ocr) / max(float(n_patches), 1.0))
        qual = float(
            np.clip(
                0.35 + 0.35 * min(n_patches / 20.0, 1.0) + 0.20 * min(mean_mass / 0.12, 1.0) + ocr_bonus,
                0.20,
                0.99,
            )
        )
        pid = profile_id or f"ow_{uuid.uuid4().hex[:10]}"
        unique_chars = len({t for t in texts if t}) if n_ocr > 0 else n_patches

        line_rhythm: Dict[str, float] = {
            "estimated_neatness": float(bundle.estimated_neatness),
            "stroke_width_ratio": float(bundle.stroke_width_ratio),
        }
        if bundle.measured_pacing is not None:
            line_rhythm["measured_pacing"] = float(bundle.measured_pacing)

        prof = WriterProfileV2(
            profile_id=pid,
            display_name=display_name or pid,
            encoder_version=self.encoder_version,
            preprocess_version="preprocess_v3_clean_ruled",
            line_rhythm=line_rhythm,
        )
        prof.merge_script_observation(
            "chinese",
            st[0],
            sg[0],
            num_samples=n_patches,
            num_unique_chars=max(1, unique_chars),
            quality_score=qual,
            has_transcripts=(n_ocr >= 2),
        )
        enrolled = EnrolledInkFlowStyle(
            style_tokens=st,
            style_global=sg,
            num_patches=n_patches,
            num_ocr_matched=n_ocr,
            ocr_chars="".join(t for t in texts if t),
            quality_score=qual,
            profile_id=pid,
            encoder_version=self.encoder_version,
            measured_pacing=bundle.measured_pacing,
            estimated_neatness=float(bundle.estimated_neatness),
            stroke_width_ratio=float(bundle.stroke_width_ratio),
            clean_lines=bundle.clean_lines,
            tta_chars=bundle.all_tta_chars,
        )
        return enrolled, prof

    def style_from_profile(self, profile: WriterProfileV2, script: str = "chinese") -> EnrolledInkFlowStyle:
        """Load enrolled style tensors & writing rhythm directly from a saved pure-data `WriterProfileV2`."""
        profile.validate()
        bucket = profile.script_memories.get(script) or next(iter(profile.script_memories.values()))
        tok = bucket["tokens"].to(device=self.device, dtype=torch.float32)
        glb = bucket["global"].to(device=self.device, dtype=torch.float32)
        if tok.ndim == 2:
            tok = tok.unsqueeze(0)
        if glb.ndim == 1:
            glb = glb.unsqueeze(0)
        expected_dim = self.model.config.style.d_style
        if tok.shape[-1] != expected_dim or glb.shape[-1] != expected_dim:
            raise ValueError(
                f"Profile style dim {tok.shape[-1]} does not match active InkFlow model dim {expected_dim}."
            )
        st_info = profile.script_stats.get(script)
        lr = profile.line_rhythm or {}
        measured_pace = float(lr["measured_pacing"]) if "measured_pacing" in lr else None
        est_neat = float(lr.get("estimated_neatness", 0.72))
        sw_ratio = float(lr.get("stroke_width_ratio", 0.14))
        lora_state = getattr(profile, "lora_adapter", None) or None
        lora_meta = profile.extra_metadata.get("lora_tta") if isinstance(profile.extra_metadata, dict) else None
        lora_rank = int(lora_meta.get("rank", 0)) if isinstance(lora_meta, dict) else 0
        lora_alpha = float(lora_meta.get("alpha", 0.0)) if isinstance(lora_meta, dict) else 0.0
        return EnrolledInkFlowStyle(
            style_tokens=tok,
            style_global=glb,
            num_patches=int(st_info.num_samples) if st_info else 20,
            num_ocr_matched=int(st_info.num_unique_chars) if st_info else 0,
            ocr_chars="",
            quality_score=float(st_info.quality_score) if st_info else 0.85,
            profile_id=profile.profile_id,
            encoder_version=profile.encoder_version,
            measured_pacing=measured_pace,
            estimated_neatness=est_neat,
            stroke_width_ratio=sw_ratio,
            lora_state=lora_state,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            adapted=bool(lora_state),
            tta_metrics=dict(lora_meta) if isinstance(lora_meta, dict) else None,
        )

    def adapt_style_lora(
        self,
        style: EnrolledInkFlowStyle,
        *,
        budget_seconds: float = 18.0,
        max_steps: int = 60,
        rank: int = 4,
        alpha: float = 8.0,
        seed: int = 42,
        profile: Optional[WriterProfileV2] = None,
    ) -> EnrolledInkFlowStyle:
        """Run fast per-user LoRA-TTA on `style.clean_lines` + `style.tta_chars` without mutating base weights."""
        if not style.clean_lines and not style.tta_chars:
            return style
        if (not self.is_elastic_line) and not style.tta_chars:
            return style

        cfg = LoRATTAConfig(
            rank=int(rank),
            alpha=float(alpha),
            max_steps=int(max_steps),
            budget_seconds=max(1.5, float(budget_seconds)),
            time_shift=self.time_shift,
            seed=int(seed),
        )
        res = run_inkflow_lora_tta(
            self.model,
            style.style_tokens,
            style.style_global,
            clean_lines=style.clean_lines,
            tta_chars=style.tta_chars,
            measured_pacing=style.measured_pacing,
            config=cfg,
        )
        tta_info = {
            "rank": res.rank,
            "alpha": res.alpha,
            "steps_run": res.steps_run,
            "elapsed_seconds": res.elapsed_seconds,
            "initial_loss": res.initial_loss,
            "final_loss": res.final_loss,
            "num_real_clauses": res.num_real_clauses,
            "num_tta_chars": res.num_tta_chars,
            "num_adapter_tensors": len(res.lora_state),
        }
        if profile is not None:
            profile.lora_adapter = dict(res.lora_state)
            profile.extra_metadata["lora_tta"] = dict(tta_info)
            # Also store refined style tokens/global into profile's chinese bucket
            if "chinese" in profile.script_memories:
                profile.script_memories["chinese"]["tokens"] = res.adapted_style_tokens[0].detach().cpu().float()
                profile.script_memories["chinese"]["global"] = res.adapted_style_global[0].detach().cpu().float()

        return EnrolledInkFlowStyle(
            style_tokens=res.adapted_style_tokens,
            style_global=res.adapted_style_global,
            num_patches=style.num_patches,
            num_ocr_matched=style.num_ocr_matched,
            ocr_chars=style.ocr_chars,
            quality_score=style.quality_score,
            profile_id=style.profile_id,
            encoder_version=style.encoder_version,
            measured_pacing=style.measured_pacing,
            estimated_neatness=style.estimated_neatness,
            stroke_width_ratio=style.stroke_width_ratio,
            clean_lines=style.clean_lines,
            tta_chars=style.tta_chars,
            lora_state=res.lora_state,
            lora_rank=res.rank,
            lora_alpha=res.alpha,
            adapted=True,
            tta_metrics=tta_info,
        )

    @torch.no_grad()
    def synthesize_chars_batch(
        self,
        chars: Sequence[str],
        style: EnrolledInkFlowStyle,
        *,
        ode_steps: int = 16,
        cfg_scale: Optional[float] = None,
        content_cfg_scale: Optional[float] = None,
        neatness: Optional[float] = None,
        seed: int = 42,
        batch_size: int = 32,
    ) -> List[np.ndarray]:
        """Synthesize a batch of isolated `[64, 64]` character ink densities."""
        if not chars:
            return []
        cfg_s = self.default_cfg_scale if cfg_scale is None else float(cfg_scale)
        cfg_c = self.default_content_cfg_scale if content_cfg_scale is None else float(content_cfg_scale)
        if style.lora_state and cfg_scale is None:
            cfg_s = min(cfg_s, 1.9 if self.is_elastic_line else 2.0)
        eff_neat = float(style.estimated_neatness) if neatness is None else float(neatness)
        out_list: List[np.ndarray] = []
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        with temporary_lora_adapter(
            self.model,
            style.lora_state,
            rank=style.lora_rank or 8,
            alpha=style.lora_alpha or 16.0,
        ):
            if self.is_elastic_line:
                assert isinstance(self.model, ElasticInkFlowLineModel)
                assert self.char_seq_collator is not None
                for i in range(0, len(chars), batch_size):
                    chunk = [str(ch) if str(ch).strip() else "一" for ch in chars[i : i + batch_size]]
                    b = len(chunk)
                    pack = self.char_seq_collator.build_pack(chunk, [48.0] * b)
                    st = style.style_tokens.expand(b, -1, -1)
                    sg = style.style_global.expand(b, -1)
                    noise = torch.randn((b, 1, self.resolution, 64), device=self.device, dtype=st.dtype, generator=gen)
                    dens = sample_elastic_line_ode(
                        self.model,
                        pack,
                        st,
                        sg,
                        canvas_width=64,
                        steps=ode_steps,
                        time_shift=self.time_shift,
                        cfg_scale=cfg_s,
                        content_cfg_scale=cfg_c,
                        noise=noise,
                        neatness=eff_neat,
                    )
                    out_list.extend(dens.cpu().numpy()[:, 0])
                return out_list

            assert isinstance(self.model, InkFlowModel)
            for i in range(0, len(chars), batch_size):
                chunk = chars[i : i + batch_size]
                can_np = np.stack([self.glyph_renderer.render(ch) for ch in chunk], axis=0)[:, None, :, :]
                can_t = torch.from_numpy(can_np).to(self.device)
                b = can_t.shape[0]
                st = style.style_tokens.expand(b, -1, -1)
                sg = style.style_global.expand(b, -1)
                noise = torch.randn(can_t.shape, device=self.device, dtype=can_t.dtype, generator=gen)
                dens = sample_ink_ode(
                    self.model,
                    can_t,
                    st,
                    sg,
                    steps=ode_steps,
                    time_shift=self.time_shift,
                    cfg_scale=cfg_s,
                    content_cfg_scale=cfg_c,
                    noise=noise,
                )
                out_list.extend(dens.cpu().numpy()[:, 0])
        return out_list

    @torch.no_grad()
    def synthesize_lines_batch(
        self,
        texts: Sequence[str],
        style: EnrolledInkFlowStyle,
        *,
        target_ink_widths: Optional[Sequence[Optional[int]]] = None,
        ode_steps: int = 16,
        cfg_scale: Optional[float] = None,
        content_cfg_scale: Optional[float] = None,
        neatness: Optional[float] = None,
        seed: int = 42,
        batch_size: int = 8,
    ) -> List[np.ndarray]:
        """Synthesize continuous Chinese text lines `[64, W_i]` in ONE batched ODE pass per width bucket."""
        if not texts:
            return []
        cfg_s = self.default_cfg_scale if cfg_scale is None else float(cfg_scale)
        cfg_c = self.default_content_cfg_scale if content_cfg_scale is None else float(content_cfg_scale)
        if style.lora_state and cfg_scale is None:
            cfg_s = min(cfg_s, 1.9 if self.is_elastic_line else 2.0)
        eff_neat = float(style.estimated_neatness) if neatness is None else float(neatness)
        if not self.supports_lines:
            # Organic neat-line composition for Stage 2A char-only checkpoints:
            # Synthesize CJK chars in batched ODE + render organic punctuation/ASCII + natural kerning!
            results: List[np.ndarray] = []
            sb: Optional[StrokeBank] = None
            sw = float(np.clip(2.0 + style.stroke_width_ratio * 9.0, 2.2, 3.6))
            pace = float(np.clip(style.measured_pacing if style.measured_pacing is not None else 0.86, 0.68, 1.12))
            base_gap = max(2, int(round(5.0 * pace)))

            # Batch all CJK glyphs across all lines in ONE fast GPU pass!
            all_cjk: List[str] = []
            line_tokens: List[List[Tuple[str, str, int]]] = []
            for txt in texts:
                toks: List[Tuple[str, str, int]] = []
                for ch in txt:
                    if ch.isspace():
                        toks.append(("space", ch, -1))
                    elif ch in "，。、；：！？,.!?;:·":
                        toks.append(("punct", ch, -1))
                    elif _is_cjk_char(ch):
                        toks.append(("cjk", ch, len(all_cjk)))
                        all_cjk.append(ch)
                    else:
                        toks.append(("bank", ch, -1))
                line_tokens.append(toks)

            cjk_fields = (
                self.synthesize_chars_batch(
                    all_cjk,
                    style,
                    ode_steps=ode_steps,
                    cfg_scale=cfg_s,
                    content_cfg_scale=cfg_c,
                    seed=seed,
                )
                if all_cjk
                else []
            )
            for idx, toks in enumerate(line_tokens):
                rng_l = np.random.default_rng(int(seed) + idx * 193)
                pieces: List[np.ndarray] = []
                for kind, ch, cjk_i in toks:
                    if kind == "space":
                        pieces.append(np.zeros((self.resolution, max(10, int(round(16 * pace)))), dtype=np.float32))
                        continue
                    if kind == "cjk":
                        patch = cjk_fields[cjk_i]
                    elif kind == "punct":
                        patch = _render_handwritten_punctuation(ch, sw, rng_l)
                        if patch is None:
                            continue
                    else:
                        if sb is None:
                            sb = StrokeBank()
                        patch = _render_stroke_bank_glyph(ch, sw * 0.90, rng_l, sb)
                        if patch is None:
                            patch = self.glyph_renderer.render(ch)

                    xs = np.where(patch.max(axis=0) > 0.05)[0]
                    if xs.size == 0:
                        continue
                    pad_l = 1 if kind == "punct" else 2
                    pad_r = 2 if kind == "punct" else 2
                    x0 = max(0, int(xs[0]) - pad_l)
                    x1 = min(patch.shape[1], int(xs[-1]) + 1 + pad_r)
                    crop = patch[:, x0:x1]
                    # Subtle organic human vertical rhythm (±1.5px) & kerning jitter
                    dy = int(round(rng_l.normal(0.0, 1.1))) if kind == "cjk" else 0
                    if dy != 0:
                        shifted = np.zeros_like(crop)
                        if dy > 0:
                            shifted[dy:, :] = crop[:-dy, :]
                        else:
                            shifted[:dy, :] = crop[-dy:, :]
                        crop = shifted
                    gap = max(1, int(round((2 if kind == "punct" else base_gap) + rng_l.normal(0.0, 1.2))))
                    pieces.append(crop)
                    pieces.append(np.zeros((self.resolution, gap), dtype=np.float32))

                if pieces:
                    margin = np.zeros((self.resolution, 8), dtype=np.float32)
                    results.append(np.concatenate([margin] + pieces + [margin], axis=1))
                else:
                    results.append(np.zeros((self.resolution, 64), dtype=np.float32))
            return results

        # Split lines exceeding `self.max_line_chars` into balanced clause chunks (avoid tiny 2-4 char tail jumps!)
        if any(len(t) > self.max_line_chars for t in texts):
            out_long: List[np.ndarray] = []
            for idx, txt in enumerate(texts):
                if len(txt) <= self.max_line_chars:
                    chunks = [txt]
                else:
                    n_parts = int(np.ceil(len(txt) / float(self.max_line_chars)))
                    target_len = int(np.ceil(len(txt) / float(n_parts)))
                    chunks = []
                    pos = 0
                    while pos < len(txt):
                        rem = len(txt) - pos
                        if rem <= self.max_line_chars:
                            chunks.append(txt[pos:])
                            break
                        lo = max(pos + 4, pos + target_len - 4)
                        hi = min(len(txt) - 4, pos + min(self.max_line_chars, target_len + 4))
                        split_at = min(len(txt), pos + target_len)
                        for p_i in range(hi, lo - 1, -1):
                            if txt[p_i - 1] in "，。、；：！？,.;:!? ":
                                split_at = p_i
                                break
                        chunks.append(txt[pos:split_at])
                        pos = split_at
                sub_strips = self.synthesize_lines_batch(
                    chunks,
                    style,
                    target_ink_widths=None,
                    ode_steps=ode_steps,
                    cfg_scale=cfg_s,
                    content_cfg_scale=cfg_c,
                    neatness=eff_neat,
                    seed=seed + idx * 131,
                    batch_size=batch_size,
                )
                # Normalize vertical active ink height across chunks so stitched lines never jump in font size!
                trimmed: List[np.ndarray] = []
                ref_h: Optional[float] = None
                ref_cy: Optional[float] = None
                for s in sub_strips:
                    xs = np.where(s.max(axis=0) > 0.04)[0]
                    ys = np.where(s.max(axis=1) > 0.04)[0]
                    s_crop = s[:, max(0, int(xs[0]) - 3) : min(s.shape[1], int(xs[-1]) + 4)] if xs.size > 0 else s[:, :24]
                    if ys.size >= 4:
                        cur_h = float(ys[-1] - ys[0] + 1)
                        cur_cy = 0.5 * float(ys[0] + ys[-1])
                        if ref_h is None:
                            ref_h, ref_cy = cur_h, cur_cy
                        elif abs(cur_h - ref_h) / max(ref_h, 1.0) > 0.10:
                            scale = float(np.clip(ref_h / max(cur_h, 4.0), 0.65, 1.35))
                            nh = max(8, int(round(s_crop.shape[0] * scale)))
                            nw = max(8, int(round(s_crop.shape[1] * scale)))
                            pil_s = Image.fromarray(np.clip(s_crop * 255.0, 0, 255).astype(np.uint8), mode="L")
                            res_s = np.asarray(pil_s.resize((nw, nh), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
                            canvas = np.zeros((self.resolution, nw), dtype=np.float32)
                            assert ref_cy is not None
                            dy = int(round(ref_cy - cur_cy * scale))
                            y0_dst = max(0, dy)
                            y0_src = max(0, -dy)
                            h_cp = min(self.resolution - y0_dst, nh - y0_src)
                            if h_cp > 0:
                                canvas[y0_dst : y0_dst + h_cp, :] = res_s[y0_src : y0_src + h_cp, :]
                            s_crop = canvas
                    trimmed.append(s_crop)
                out_long.append(np.concatenate(trimmed, axis=1) if trimmed else np.zeros((self.resolution, 64), dtype=np.float32))
            return out_long

        if self.is_elastic_line:
            assert isinstance(self.model, ElasticInkFlowLineModel)
            assert self.seq_collator is not None
            widths_req = list(target_ink_widths) if target_ink_widths is not None else [None] * len(texts)
            pred_pace = float(self.model.predict_pacing(style.style_global).item())
            if style.measured_pacing is not None:
                eff_pace = float(np.clip(0.72 * float(style.measured_pacing) + 0.28 * pred_pace, 0.68, 1.14))
            else:
                eff_pace = float(np.clip(pred_pace, 0.68, 1.14))
            active_ws: List[float] = []
            for txt, tw in zip(texts, widths_req):
                if tw is not None and int(tw) > 0:
                    active_ws.append(float(np.clip(int(tw), 48, 1248)))
                else:
                    nat_w = self.seq_collator.measure_natural_width(txt)
                    active_ws.append(float(np.clip(nat_w * eff_pace, 48.0, 1248.0)))

            out_strips: List[np.ndarray] = []
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
            with temporary_lora_adapter(
                self.model,
                style.lora_state,
                rank=style.lora_rank or 8,
                alpha=style.lora_alpha or 16.0,
            ):
                for i in range(0, len(texts), batch_size):
                    sub_txts = texts[i : i + batch_size]
                    sub_ws = active_ws[i : i + batch_size]
                    raw_max = int(round(max(sub_ws) + 2.0 * self.seq_collator.x_margin_px + 16.0))
                    canvas_w = max(128, min(1280, ((raw_max + 15) // 16) * 16))
                    pack = self.seq_collator.build_pack(sub_txts, sub_ws)
                    b = len(sub_txts)
                    st = style.style_tokens.expand(b, -1, -1)
                    sg = style.style_global.expand(b, -1)
                    noise = torch.randn((b, 1, self.resolution, canvas_w), device=self.device, dtype=st.dtype, generator=gen)
                    dens = sample_elastic_line_ode(
                        self.model,
                        pack,
                        st,
                        sg,
                        canvas_width=canvas_w,
                        steps=ode_steps,
                        time_shift=self.time_shift,
                        cfg_scale=cfg_s,
                        content_cfg_scale=cfg_c,
                        noise=noise,
                        neatness=eff_neat,
                    )
                    arr = dens.cpu().numpy()[:, 0]
                    for k, aw in enumerate(sub_ws):
                        crop_w = min(canvas_w, max(48, int(round(aw + self.seq_collator.x_margin_px + 4.0))))
                        out_strips.append(arr[k, :, :crop_w])
            return out_strips

        assert isinstance(self.model, InkFlowModel)
        # Compute per-line target span and pad to common multiple-of-16 width per batch
        widths_req = list(target_ink_widths) if target_ink_widths is not None else [None] * len(texts)
        spans: List[int] = []
        for txt, tw in zip(texts, widths_req):
            if tw is not None and int(tw) > 0:
                spans.append(min(744, max(32, int(tw))))
            else:
                nat = self.line_renderer.measure_natural_width(txt)
                spans.append(min(744, max(32, int(round(nat * self.line_renderer.default_pacing)))))

        out_strips = []
        gen = torch.Generator(device=self.device)
        gen.manual_seed(int(seed))
        for i in range(0, len(texts), batch_size):
            sub_txts = texts[i : i + batch_size]
            sub_spans = spans[i : i + batch_size]
            raw_max = max(sub_spans) + 2 * self.line_renderer.x_margin
            canvas_w = max(128, min(768, ((raw_max + 15) // 16) * 16))
            can_np = np.stack(
                [
                    self.line_renderer.render(t, canvas_width=canvas_w, target_ink_width=sp)
                    for t, sp in zip(sub_txts, sub_spans)
                ],
                axis=0,
            )[:, None, :, :]
            can_t = torch.from_numpy(can_np).to(self.device)
            b = can_t.shape[0]
            st = style.style_tokens.expand(b, -1, -1)
            sg = style.style_global.expand(b, -1)
            noise = torch.randn(can_t.shape, device=self.device, dtype=can_t.dtype, generator=gen)
            dens = sample_ink_ode(
                self.model,
                can_t,
                st,
                sg,
                steps=ode_steps,
                time_shift=self.time_shift,
                cfg_scale=cfg_s,
                content_cfg_scale=cfg_c,
                noise=noise,
            )
            arr = dens.cpu().numpy()[:, 0]
            for k, sp in enumerate(sub_spans):
                crop_w = min(canvas_w, sp + 2 * self.line_renderer.x_margin)
                out_strips.append(arr[k, :, :crop_w])
        return out_strips


def _paste_density_field(
    page_density: np.ndarray,
    patch: np.ndarray,
    x0: int,
    y0: int,
    w: int,
    h: int,
    *,
    ink_gain: float = 1.04,
) -> None:
    """Alpha/max-composite a resized ink density patch onto the full-page optical density map."""
    H_p, W_p = page_density.shape
    if w <= 1 or h <= 1:
        return
    pil = Image.fromarray(np.clip(patch * 255.0, 0.0, 255.0).astype(np.uint8), mode="L")
    res = np.asarray(pil.resize((w, h), Image.Resampling.BICUBIC), dtype=np.float32) / 255.0
    # Crisp thin-stroke transfer: suppress anti-aliased gray halo while keeping fine pen tapering intact
    res[res < 0.05] = 0.0
    res = np.power(np.clip(res, 0.0, 1.0), 1.24) * float(ink_gain)

    px0 = max(0, x0)
    py0 = max(0, y0)
    px1 = min(W_p, x0 + w)
    py1 = min(H_p, y0 + h)
    if px1 <= px0 or py1 <= py0:
        return
    sub = res[py0 - y0 : py1 - y0, px0 - x0 : px1 - x0]
    page_density[py0:py1, px0:px1] = np.maximum(page_density[py0:py1, px0:px1], sub)


def _draw_handwritten_stroke_line(
    page_density: np.ndarray,
    pts_px: Sequence[Tuple[float, float]],
    *,
    width_px: float,
    density: float,
    rng: np.random.Generator,
    jitter_px: float = 0.45,
) -> None:
    """Draw a subtly jittered handwritten ink polyline directly onto the optical density map."""
    if len(pts_px) < 2:
        return
    H_p, W_p = page_density.shape
    xs = [p[0] for p in pts_px]
    ys = [p[1] for p in pts_px]
    pad = max(4, int(round(width_px * 2.5 + 3)))
    x0 = max(0, int(np.floor(min(xs))) - pad)
    y0 = max(0, int(np.floor(min(ys))) - pad)
    x1 = min(W_p, int(np.ceil(max(xs))) + pad)
    y1 = min(H_p, int(np.ceil(max(ys))) + pad)
    if x1 <= x0 + 1 or y1 <= y0 + 1:
        return
    # Supersample 2x for crisp anti-aliased strokes
    ss = 2
    loc = Image.new("L", ((x1 - x0) * ss, (y1 - y0) * ss), 0)
    draw = ImageDraw.Draw(loc)
    dense_pts: List[Tuple[float, float]] = []
    for k in range(len(pts_px) - 1):
        ax, ay = pts_px[k]
        bx, by = pts_px[k + 1]
        dist = float(np.hypot(bx - ax, by - ay))
        n_sub = max(1, int(dist / 6.0))
        for s in range(n_sub):
            t = s / float(n_sub)
            jx = float(rng.normal(0.0, jitter_px)) if 0 < s < n_sub else 0.0
            jy = float(rng.normal(0.0, jitter_px)) if 0 < s < n_sub else 0.0
            dense_pts.append(((ax + (bx - ax) * t + jx - x0) * ss, (ay + (by - ay) * t + jy - y0) * ss))
    dense_pts.append(((pts_px[-1][0] - x0) * ss, (pts_px[-1][1] - y0) * ss))
    w_ss = max(2, int(round(width_px * ss)))
    draw.line(dense_pts, fill=255, width=w_ss, joint="curve")
    arr = np.asarray(loc.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    page_density[y0:y1, x0:x1] = np.maximum(page_density[y0:y1, x0:x1], arr * float(density))


def _is_cjk_char(ch: str) -> bool:
    return len(ch) == 1 and ("\u4e00" <= ch <= "\u9fff")


def _render_stroke_bank_glyph(
    ch: str,
    stroke_w: float,
    rng: np.random.Generator,
    stroke_bank: StrokeBank,
) -> Optional[np.ndarray]:
    """Rasterize an organic handwritten cubic-Bezier prototype from `StrokeBank` into a `[64, 64]`
    ink density patch whose stroke thickness and subtle natural slant match the writer's Chinese ink."""
    variants = stroke_bank.get_variants(ch)
    if not variants:
        return None
    proto = variants[int(rng.integers(0, len(variants)))]
    bez = proto.bezier  # [S, 4, 2] in [0, 1]^2
    ops = proto.operation
    if bez.shape[0] == 0:
        return None

    ss = 2
    sz = 64 * ss
    pad = 8.0 * ss
    span = float(sz - 2.0 * pad)
    im = Image.new("L", (sz, sz), 0)
    dr = ImageDraw.Draw(im)
    w_ss = max(3, int(round(stroke_w * ss * 0.92)))
    slant = float(rng.uniform(-0.07, 0.04))
    sx_j = float(rng.uniform(0.92, 1.06))
    sy_j = float(rng.uniform(0.92, 1.06))
    ox_j = float(rng.uniform(-0.04, 0.04))
    oy_j = float(rng.uniform(-0.03, 0.03))
    ts = np.linspace(0.0, 1.0, 11, dtype=np.float32)[:, None]
    omt = 1.0 - ts

    drew = False
    for s_i in range(bez.shape[0]):
        if int(ops[s_i]) in (OP_AIR_MOVE, OP_LIFT):
            continue
        p0, p1, p2, p3 = bez[s_i, 0], bez[s_i, 1], bez[s_i, 2], bez[s_i, 3]
        pts = (omt ** 3) * p0 + 3.0 * (omt ** 2) * ts * p1 + 3.0 * omt * (ts ** 2) * p2 + (ts ** 3) * p3
        # Apply subtle personal slant + micro-variation around glyph center (0.5, 0.5)
        x_n = (pts[:, 0] - 0.5) * sx_j + slant * (pts[:, 1] - 0.5) + 0.5 + ox_j
        y_n = (pts[:, 1] - 0.5) * sy_j + 0.5 + oy_j
        coords = [(float(pad + x * span), float(pad + y * span)) for x, y in zip(x_n, y_n)]
        if len(coords) >= 2:
            if float(np.hypot(coords[-1][0] - coords[0][0], coords[-1][1] - coords[0][1])) < 2.5:
                r = max(2.5, w_ss * 0.65)
                cx, cy = coords[0]
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=245)
            else:
                dr.line(coords, fill=245, width=w_ss, joint="curve")
            drew = True
    if not drew:
        return None
    return np.asarray(im.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def _render_handwritten_punctuation(ch: str, stroke_w: float, rng: np.random.Generator) -> Optional[np.ndarray]:
    """Synthesize clean organic handwritten CJK/ASCII punctuation when using a CJK-only char model."""
    if ch not in "，。、；：！？,.!?;:·":
        return None
    ss = 2
    sz = 64 * ss
    im = Image.new("L", (sz, sz), 0)
    dr = ImageDraw.Draw(im)
    w = max(4, int(round(stroke_w * ss)))
    jx = float(rng.uniform(-3.0, 3.0))
    jy = float(rng.uniform(-3.0, 3.0))
    if ch in ("。",):
        cx, cy = 44 + jx, 96 + jy
        rx, ry = 14 + rng.uniform(-1.5, 1.5), 13 + rng.uniform(-1.5, 1.5)
        dr.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=245, width=max(4, w - 2))
    elif ch in ("，", ","):
        cx, cy = 46 + jx, 92 + jy
        dr.line([(cx, cy - 4), (cx + 2, cy + 4), (cx - 6, cy + 16)], fill=245, width=w, joint="curve")
    elif ch in ("、",):
        cx, cy = 46 + jx, 92 + jy
        dr.line([(cx - 5, cy - 5), (cx + 7, cy + 7)], fill=245, width=w)
    elif ch in (".", "·"):
        cx, cy = (58 if ch == "·" else 44) + jx, (64 if ch == "·" else 98) + jy
        r = max(3.5, w * 0.65)
        dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=245)
    elif ch in ("：", ":"):
        cx = 54 + jx
        r = max(3.5, w * 0.65)
        dr.ellipse([cx - r, 52 + jy - r, cx + r, 52 + jy + r], fill=245)
        dr.ellipse([cx - r + 1, 86 + jy - r, cx + r + 1, 86 + jy + r], fill=245)
    elif ch in ("；", ";"):
        cx = 54 + jx
        r = max(3.5, w * 0.65)
        dr.ellipse([cx - r, 52 + jy - r, cx + r, 52 + jy + r], fill=245)
        dr.line([(cx + 1, 84 + jy), (cx - 5, 102 + jy)], fill=245, width=w)
    elif ch in ("！", "!"):
        cx = 58 + jx
        dr.line([(cx + 1, 26 + jy), (cx - 1, 78 + jy)], fill=245, width=w)
        r = max(3.5, w * 0.65)
        dr.ellipse([cx - r, 94 + jy - r, cx + r, 94 + jy + r], fill=245)
    elif ch in ("？", "?"):
        cx = 56 + jx
        dr.arc([cx - 14, 24 + jy, cx + 14, 54 + jy], start=200, end=45, fill=245, width=w)
        dr.line([(cx + 10, 48 + jy), (cx, 62 + jy), (cx, 78 + jy)], fill=245, width=w)
        r = max(3.5, w * 0.65)
        dr.ellipse([cx - r, 94 + jy - r, cx + r, 94 + jy + r], fill=245)
    else:
        return None
    return np.asarray(im.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def render_document_graph_with_inkflow(
    graph: DocumentGraph,
    synthesizer: InkFlowSynthesizer,
    style: EnrolledInkFlowStyle,
    template_bg: Any,
    *,
    pen_type: str = "gel",
    ink_color: str = "#141928",
    output_mode: str = "print",
    dpi: int = 150,
    ode_steps: int = 16,
    cfg_scale: Optional[float] = None,
    content_cfg_scale: Optional[float] = None,
    neatness: Optional[float] = None,
    baseline_wobble: float = 0.25,
    seed: int = 42,
) -> Tuple[bytes, Optional[bytes], Dict[str, Any]]:
    """Render an entire `DocumentGraph` using InkFlow v2 + physical Tier R2 Kubelka-Munk optics."""
    cfg_s = synthesizer.default_cfg_scale if cfg_scale is None else float(cfg_scale)
    cfg_c = synthesizer.default_content_cfg_scale if content_cfg_scale is None else float(content_cfg_scale)
    if style.lora_state and cfg_scale is None:
        cfg_s = min(cfg_s, 1.9 if synthesizer.is_elastic_line else 2.0)
    eff_neat = float(style.estimated_neatness) if neatness is None else float(neatness)
    page_w_mm = float(graph.metadata.get("page_width_mm", 210.0))
    page_h_mm = float(graph.metadata.get("page_height_mm", 297.0))
    loaded: LoadedTemplate = load_template(
        template_bg, page_size_mm=(page_w_mm, page_h_mm), dpi=int(dpi), device="cpu"
    )
    H_px, W_px = int(loaded.background_linear.shape[1]), int(loaded.background_linear.shape[2])
    sx = float(W_px) / max(page_w_mm, 1.0)
    sy = float(H_px) / max(page_h_mm, 1.0)
    px_size_mm = 25.4 / float(dpi)

    # Group handwritten GLYPH nodes by parent LINE node so continuous prose lines render holistically!
    line_children: Dict[int, List[int]] = {}
    isolated_glyphs: List[int] = []
    for nid in range(graph.num_nodes):
        if int(graph.node_type[nid]) != int(NodeType.GLYPH):
            continue
        flags = int(graph.constraints[nid])
        if not (flags & int(ConstraintFlag.HANDWRITTEN)):
            continue
        ch = graph.content_of(nid)
        if not ch or ch.isspace():
            continue
        pid = int(graph.parent_id[nid])
        role = str(graph.payload[nid].get("role", ""))
        is_grid_or_cell = (role in ("grid_glyph", "table_cell_glyph", "math_glyph")) or bool(
            flags & int(ConstraintFlag.LOCK_BOX)
        )
        if (
            not is_grid_or_cell
            and pid >= 0
            and int(graph.node_type[pid]) == int(NodeType.LINE)
        ):
            line_children.setdefault(pid, []).append(nid)
        else:
            isolated_glyphs.append(nid)

    # Sort glyphs left-to-right within each continuous line (route purely non-CJK/formula lines to isolated StrokeBank!)
    continuous_lines: List[Tuple[int, str, Tuple[float, float, float, float]]] = []
    for lid, gids in sorted(line_children.items()):
        if len(gids) < 2:
            isolated_glyphs.extend(gids)
            continue
        gids_sorted = sorted(gids, key=lambda g: float(graph.box_xyxy_mm[g][0]))
        txt = "".join(graph.content_of(g) for g in gids_sorted)
        cjk_count = sum(1 for ch in txt if _is_cjk_char(ch))
        non_cjk_alnum = sum(1 for ch in txt if ch.isascii() and (ch.isalnum() or ch in "=+*/-()"))
        # If a line is predominantly numeric/formula/Latin (e.g. 'l = 0.760 m, T = 1.75 s'), render via crisp handwritten strokes!
        if cjk_count < 2 or (non_cjk_alnum > cjk_count):
            isolated_glyphs.extend(gids_sorted)
            continue
        xs0 = min(float(graph.box_xyxy_mm[g][0]) for g in gids_sorted)
        ys0 = min(float(graph.box_xyxy_mm[g][1]) for g in gids_sorted)
        xs1 = max(float(graph.box_xyxy_mm[g][2]) for g in gids_sorted)
        ys1 = max(float(graph.box_xyxy_mm[g][3]) for g in gids_sorted)
        continuous_lines.append((lid, txt, (xs0, ys0, xs1, ys1)))

    page_density = np.zeros((H_px, W_px), dtype=np.float32)
    rng = np.random.default_rng(int(seed))

    # 1. Synthesize & composite continuous prose lines
    line_stroke_widths: List[float] = []
    if continuous_lines:
        l_texts = [t for _, t, _ in continuous_lines]
        l_target_ws: Optional[List[int]] = None
        if not synthesizer.is_elastic_line:
            l_target_ws = []
            for _, _, (x0m, y0m, x1m, y1m) in continuous_lines:
                box_h = max(y1m - y0m, 4.0)
                box_w = max(x1m - x0m, 8.0)
                # Map physical aspect ratio into 64px strip space (inner height ~44px)
                l_target_ws.append(max(32, min(744, int(round((box_w / box_h) * 44.0)))))
        strips = synthesizer.synthesize_lines_batch(
            l_texts,
            style,
            target_ink_widths=l_target_ws,
            ode_steps=ode_steps,
            cfg_scale=cfg_s,
            content_cfg_scale=cfg_c,
            neatness=eff_neat,
            seed=seed,
        )
        for (_, _, (x0m, y0m, x1m, y1m)), strip in zip(continuous_lines, strips):
            # Tighten horizontally to active ink span so the strip maps neatly onto [x0m, x1m]
            col_m = strip.max(axis=0)
            xs = np.where(col_m > 0.05)[0]
            if xs.size > 0:
                strip = strip[:, max(0, int(xs[0]) - 2) : min(strip.shape[1], int(xs[-1]) + 3)]
            if strip.size > 0:
                line_stroke_widths.append(float((strip > 0.15).mean()))
            wobble_px = int(round(rng.normal(0.0, max(0.0, baseline_wobble) * 1.2)))
            # Measure real active ink vertical span inside the 64px strip so characters naturally fill ~75-80% of ruled line gap!
            ink_ys, _ = np.where(strip > 0.10)
            if ink_ys.size >= 16:
                y_lo = float(np.percentile(ink_ys, 2.0))
                y_hi = float(np.percentile(ink_ys, 98.0))
                raw_ink_h = max(18.0, y_hi - y_lo + 1.0)
                eff_ink_h = float(np.clip(0.55 * raw_ink_h + 0.45 * 40.0, 32.0, 52.0))
                ink_bot_frac = float(np.clip(y_hi / max(float(strip.shape[0]), 1.0), 0.72, 0.96))
            else:
                eff_ink_h = 40.0
                ink_bot_frac = 0.86

            target_active_h_px = max(12.0, (y1m - y0m) * sy * (0.94 if synthesizer.is_elastic_line else 0.90))
            px_scale = target_active_h_px / eff_ink_h
            box_h_px = max(14, int(round(float(strip.shape[0]) * px_scale)))
            box_w_px = max(16, int(round((x1m - x0m) * sx)))
            est_w_px = int(round(float(strip.shape[1]) * px_scale))
            if est_w_px > box_w_px:
                # Never horizontally squash glyphs severely; gently step height down if a line is slightly wide
                ratio = float(box_w_px) / max(float(est_w_px), 1.0)
                if ratio < 0.88:
                    h_adj = float(np.clip(ratio / 0.88, 0.80, 1.0))
                    box_h_px = max(12, int(round(box_h_px * h_adj)))
                draw_w = box_w_px
            else:
                draw_w = max(16, est_w_px)
            # Rest actual active ink bottom cleanly just above the ruled underline!
            draw_y = int(round(y1m * sy + 0.06 * (y1m - y0m) * sy - ink_bot_frac * box_h_px)) + wobble_px
            draw_x = int(round(x0m * sx))
            _paste_density_field(page_density, strip, draw_x, draw_y, draw_w, box_h_px, ink_gain=1.04)

    # 2. Synthesize & composite isolated glyphs (grid cells, table cells, math, single glyphs)
    if isolated_glyphs:
        model_gids: List[int] = []
        model_chars: List[str] = []
        punct_gids: List[int] = []
        stroke_bank_gids: List[int] = []
        for gid in isolated_glyphs:
            ch = graph.content_of(gid)
            if ch in "，。、；：！？,.!?;:·":
                punct_gids.append(gid)
            elif not _is_cjk_char(ch):
                stroke_bank_gids.append(gid)
            else:
                model_gids.append(gid)
                model_chars.append(ch)

        glyph_fields = (
            synthesizer.synthesize_chars_batch(
                model_chars,
                style,
                ode_steps=ode_steps,
                cfg_scale=cfg_s,
                content_cfg_scale=cfg_c,
                neatness=eff_neat,
                seed=seed + 1009,
            )
            if model_chars
            else []
        )
        # Estimate writer's natural fine pen weight so math formulas & table digits harmonize with Chinese prose!
        if line_stroke_widths:
            mean_active = float(np.mean(line_stroke_widths))
            writer_stroke_w = float(np.clip(1.9 + mean_active * 7.5, 2.0, 3.3))
        elif glyph_fields:
            mean_active = float(np.mean([float((gf > 0.15).mean()) for gf in glyph_fields[:24]]))
            writer_stroke_w = float(np.clip(2.0 + mean_active * 7.5, 2.1, 3.5))
        else:
            writer_stroke_w = float(np.clip(1.9 + style.stroke_width_ratio * 8.0, 2.1, 3.3))

        for gid, gf in zip(model_gids, glyph_fields):
            x0m, y0m, x1m, y1m = [float(v) for v in graph.box_xyxy_mm[gid]]
            wob_x = int(round(rng.normal(0.0, max(0.0, baseline_wobble) * 0.6)))
            wob_y = int(round(rng.normal(0.0, max(0.0, baseline_wobble) * 0.8)))
            base_w = max(6.0, (x1m - x0m) * sx)
            base_h = max(6.0, (y1m - y0m) * sy)
            gw = max(6, int(round(base_w * 1.12)))
            gh = max(6, int(round(base_h * 1.12)))
            gx0 = int(round((x0m + x1m) * 0.5 * sx - 0.5 * gw)) + wob_x
            gy0 = int(round(y1m * sy - 0.96 * gh)) + wob_y
            _paste_density_field(page_density, gf, gx0, gy0, gw, gh, ink_gain=1.05)

        if stroke_bank_gids:
            sb = StrokeBank()
            for gid in stroke_bank_gids:
                ch = graph.content_of(gid)
                sf = _render_stroke_bank_glyph(ch, writer_stroke_w * 0.86, rng, sb)
                if sf is None:
                    sf = synthesizer.glyph_renderer.render(ch)
                x0m, y0m, x1m, y1m = [float(v) for v in graph.box_xyxy_mm[gid]]
                wob_x = int(round(rng.normal(0.0, max(0.0, baseline_wobble) * 0.40)))
                wob_y = int(round(rng.normal(0.0, max(0.0, baseline_wobble) * 0.50)))
                base_w = max(6.0, (x1m - x0m) * sx)
                base_h = max(6.0, (y1m - y0m) * sy)
                gw = max(6, int(round(base_w * 0.88)))
                gh = max(6, int(round(base_h * 0.88)))
                gx0 = int(round((x0m + x1m) * 0.5 * sx - 0.5 * gw)) + wob_x
                gy0 = int(round((y0m + y1m) * 0.5 * sy - 0.48 * gh)) + wob_y
                _paste_density_field(page_density, sf, gx0, gy0, gw, gh, ink_gain=0.98)

        for gid in punct_gids:
            ch = graph.content_of(gid)
            pf = _render_handwritten_punctuation(ch, writer_stroke_w, rng)
            if pf is None:
                continue
            x0m, y0m, x1m, y1m = [float(v) for v in graph.box_xyxy_mm[gid]]
            base_w = max(6.0, (x1m - x0m) * sx)
            base_h = max(6.0, (y1m - y0m) * sy)
            gw = max(6, int(round(base_w * 1.05)))
            gh = max(6, int(round(base_h * 1.05)))
            gx0 = int(round((x0m + x1m) * 0.5 * sx - 0.5 * gw))
            gy0 = int(round(y1m * sy - 0.96 * gh))
            _paste_density_field(page_density, pf, gx0, gy0, gw, gh, ink_gain=1.00)

    # 2b. Render handwritten non-glyph geometry (formula fraction bars, radicals, plot markers, curves, error bars)
    geom_w = max(1.15, float(dpi) / 90.0)
    geom_dens = 0.94
    for nid in range(graph.num_nodes):
        flags = int(graph.constraints[nid])
        if not (flags & int(ConstraintFlag.HANDWRITTEN)):
            continue
        nt = int(graph.node_type[nid])
        payload = graph.payload[nid]
        role = str(payload.get("role", ""))
        x0m, y0m, x1m, y1m = [float(v) for v in graph.box_xyxy_mm[nid]]
        x0p, y0p, x1p, y1p = x0m * sx, y0m * sy, x1m * sx, y1m * sy

        if nt == int(NodeType.RULE):
            if role == "error_bar" or payload.get("orientation") == "vertical":
                xm = 0.5 * (x0p + x1p)
                _draw_handwritten_stroke_line(
                    page_density, [(xm, y0p), (xm, y1p)], width_px=geom_w * 0.85, density=geom_dens, rng=rng, jitter_px=0.25
                )
                cap = max(2.2, 0.55 * sx)
                _draw_handwritten_stroke_line(
                    page_density, [(xm - cap, y0p), (xm + cap, y0p)], width_px=geom_w * 0.8, density=geom_dens, rng=rng, jitter_px=0.15
                )
                _draw_handwritten_stroke_line(
                    page_density, [(xm - cap, y1p), (xm + cap, y1p)], width_px=geom_w * 0.8, density=geom_dens, rng=rng, jitter_px=0.15
                )
            else:
                ym = 0.5 * (y0p + y1p)
                _draw_handwritten_stroke_line(
                    page_density, [(x0p, ym), (x1p, ym)], width_px=geom_w, density=geom_dens, rng=rng, jitter_px=0.35
                )
        elif nt == int(NodeType.RADICAL):
            # Hand-drawn √ connecting cleanly to the radical_overbar at (x1p, y0p)
            pts_r = [
                (x0p, y0p + 0.58 * (y1p - y0p)),
                (x0p + 0.36 * (x1p - x0p), y1p),
                (x1p, y0p + 0.04 * (y1p - y0p)),
            ]
            _draw_handwritten_stroke_line(
                page_density, pts_r, width_px=geom_w, density=geom_dens, rng=rng, jitter_px=0.30
            )
        elif nt == int(NodeType.MARKER):
            anchors = payload.get("anchors_mm")
            if isinstance(anchors, list) and anchors and len(anchors[0]) >= 2:
                cx, cy = float(anchors[0][0]) * sx, float(anchors[0][1]) * sy
            else:
                cx, cy = 0.5 * (x0p + x1p), 0.5 * (y0p + y1p)
            r = max(3.0, 0.35 * max(x1p - x0p, y1p - y0p))
            _draw_handwritten_stroke_line(
                page_density, [(cx - r, cy - r), (cx + r, cy + r)], width_px=geom_w * 0.95, density=geom_dens, rng=rng, jitter_px=0.20
            )
            _draw_handwritten_stroke_line(
                page_density, [(cx - r, cy + r), (cx + r, cy - r)], width_px=geom_w * 0.95, density=geom_dens, rng=rng, jitter_px=0.20
            )
        elif nt == int(NodeType.CURVE):
            pts_mm = payload.get("points_mm") or payload.get("anchors_mm") or []
            if isinstance(pts_mm, list) and len(pts_mm) >= 2:
                pts_px = [(float(pt[0]) * sx, float(pt[1]) * sy) for pt in pts_mm if len(pt) >= 2]
                _draw_handwritten_stroke_line(
                    page_density, pts_px, width_px=geom_w * 1.05, density=geom_dens, rng=rng, jitter_px=0.25
                )

    # 3. Elevate full-page optical density D(u) through OpenWriting's physical Tier R2 Kubelka-Munk!
    dens_t = torch.from_numpy(page_density)
    alpha_t = torch.clamp(1.0 - torch.exp(-1.18 * dens_t), 0.0, 1.0)
    # Procedural paper micro-relief in physical world coordinates
    xs_mm = torch.linspace(0.0, page_w_mm, W_px, dtype=torch.float32)
    ys_mm = torch.linspace(0.0, page_h_mm, H_px, dtype=torch.float32)
    yy_mm, xx_mm = torch.meshgrid(ys_mm, xs_mm, indexing="ij")
    paper_h = paper_heightmap_mm(xx_mm, yy_mm, seed=int(seed))
    indent_t = torch.clamp(dens_t * 0.55, 0.0, 1.0)

    ink_lin = _parse_hex_to_linear_rgb(ink_color)
    pen_enum = PenType[str(pen_type or "gel").upper()]
    material = make_sample_material_posterior(
        batch_size=1,
        pen_type=pen_enum,
        ink_rgb_linear=ink_lin,
        as_torch=True,
        seed=int(seed),
    )
    decoded_mat = decode_material(material, dtype=torch.float32, device="cpu")
    r1_dummy = R1TileOutput(
        density=dens_t,
        rgb_linear=loaded.background_linear,
        alpha=alpha_t,
        indentation=indent_t,
        paper_height=paper_h,
        pen_weights=decoded_mat.pen_weights,
        per_pen_density={str(pen_type): dens_t},
    )
    is_photo = str(output_mode).lower().strip() == "photo"
    r2_out = apply_r2_tile(
        r1_dummy,
        loaded.background_linear,
        material,
        pixel_size_mm=px_size_mm,
        use_kubelka_munk=True,
        enable_specular=is_photo,
        enable_relief=is_photo,
        relief_strength=1.0 if is_photo else 0.0,
        specular_strength=1.0 if is_photo else 0.0,
    )

    rgb_lin = r2_out.rgb_linear
    if is_photo:
        cam_cfg = CameraConfig.from_seed(int(seed))
        final_srgb, _ = apply_camera_pipeline(rgb_lin, config=cam_cfg, seed=int(seed))
    else:
        final_srgb = linear_to_srgb(rgb_lin)

    img_u8 = np.clip(final_srgb.permute(1, 2, 0).detach().cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
    pil_out = Image.fromarray(img_u8, mode="RGB")
    png_buf = io.BytesIO()
    pil_out.save(png_buf, format="PNG")
    png_bytes = png_buf.getvalue()

    pdf_bytes: Optional[bytes] = None
    if not is_photo:
        # Build crisp transparent RGBA ink-only overlay for vector-preserving template PDF merging
        ink_srgb = tuple(int(np.clip((c ** (1.0 / 2.2)) * 255.0, 0, 255)) for c in ink_lin)
        overlay = np.zeros((H_px, W_px, 4), dtype=np.uint8)
        overlay[:, :, 0] = ink_srgb[0]
        overlay[:, :, 1] = ink_srgb[1]
        overlay[:, :, 2] = ink_srgb[2]
        overlay[:, :, 3] = np.clip(alpha_t.numpy() * 255.0, 0, 255).astype(np.uint8)
        try:
            pdf_bytes = export_print_pdf(
                pil_out,
                page_size_mm=loaded.page_size_mm,
                overlay_rgba_srgb=overlay,
                template_pdf_path=loaded.source_pdf_path,
                template_pdf_page=loaded.source_pdf_page,
            )
        except Exception:
            pdf_buf = io.BytesIO()
            pil_out.save(pdf_buf, format="PDF", resolution=float(dpi))
            pdf_bytes = pdf_buf.getvalue()

    meta = {
        "inkflow_encoder_version": synthesizer.encoder_version,
        "inkflow_supports_lines": synthesizer.supports_lines,
        "inkflow_is_elastic_line": synthesizer.is_elastic_line,
        "inkflow_cfg_used": [round(cfg_s, 3), round(cfg_c, 3)],
        "measured_pacing": round(style.measured_pacing, 4) if style.measured_pacing is not None else None,
        "estimated_neatness": round(style.estimated_neatness, 4),
        "effective_neatness": round(eff_neat, 4),
        "lora_adapted": bool(style.adapted),
        "lora_tta": style.tta_metrics,
        "continuous_lines_rendered": len(continuous_lines),
        "isolated_glyphs_rendered": len(isolated_glyphs),
        "enrolled_patches": style.num_patches,
        "enrolled_ocr_matched": style.num_ocr_matched,
        "profile_id": style.profile_id,
    }
    return png_bytes, pdf_bytes, meta
