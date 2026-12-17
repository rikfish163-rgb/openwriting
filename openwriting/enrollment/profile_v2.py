"""Safe pure-data persistent Writer Profile v2 (`.owprofile` JSON + safetensors).

Replaces unsafe `torch.load(..., weights_only=False)` pickle serialization with a strict,
schema-validated, pure-data archive (`manifest.json` + `tensors.safetensors` inside a
size-checked zip bundle or directory):
- Zero pickle / zero arbitrary code execution on untrusted external imports.
- Per-script visual memory buckets (`chinese`, `latin`, `digits`, `math_symbols`) so users
  register once and incrementally append English or Math photos without retraining or
  overwriting existing scripts.
- Hard enrollment gate: rejects blank / ruled-only / zero-valid-character uploads from
  creating a valid profile.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence
import zipfile

import numpy as np
import torch

try:
    from safetensors.torch import load as safetensors_load
    from safetensors.torch import save as safetensors_save

    HAS_SAFETENSORS = True
except Exception:  # pragma: no cover
    HAS_SAFETENSORS = False

PROFILE_SCHEMA_VERSION = "openwriting_profile_v2"
VALID_SCRIPTS: tuple[str, ...] = ("chinese", "latin", "digits", "math_symbols")
MAX_PROFILE_BYTES = 32 * 1024 * 1024  # 32 MB hard import cap


@dataclass
class ScriptMemoryStats:
    """Per-script coverage & quality telemetry stored in `.owprofile`."""

    num_samples: int = 0
    num_unique_chars: int = 0
    quality_score: float = 0.0
    source_sessions: int = 0
    has_transcripts: bool = False


@dataclass
class WriterProfileV2:
    """Safe, versioned, persistent multi-script personal handwriting profile."""

    profile_id: str
    display_name: str
    encoder_version: str = "inkflow_v2_poc"
    preprocess_version: str = "preprocess_v2_clean"
    schema_version: str = PROFILE_SCHEMA_VERSION
    # Per-script compact style memory tensors: script -> {"tokens": [K, D], "global": [D]}
    script_memories: Dict[str, Dict[str, torch.Tensor]] = field(default_factory=dict)
    script_stats: Dict[str, ScriptMemoryStats] = field(default_factory=dict)
    writing_scale_mm: float = 6.0
    line_rhythm: Dict[str, float] = field(default_factory=dict)
    material_preferences: Dict[str, Any] = field(
        default_factory=lambda: {"pen_type": "gel", "ink_color": "#141928"}
    )
    lora_adapter: Dict[str, torch.Tensor] = field(default_factory=dict)
    extra_metadata: Dict[str, Any] = field(default_factory=dict)

    def validate(self, *, min_valid_chars: int = 1, min_quality: float = 0.10) -> None:
        """Enforce strict finite-tensor, shape, schema, and non-empty enrollment invariants."""
        if self.schema_version != PROFILE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported profile schema_version: {self.schema_version!r}")
        if not self.script_memories:
            raise ValueError("Cannot save/load empty profile: no script memories present.")

        total_chars = 0
        max_qual = 0.0
        for script, tensors in self.script_memories.items():
            if script not in VALID_SCRIPTS:
                raise ValueError(f"Unsupported script bucket: {script!r}")
            if "tokens" not in tensors or "global" not in tensors:
                raise ValueError(f"Script {script!r} missing required 'tokens'/'global' tensors.")
            tok = tensors["tokens"]
            glb = tensors["global"]
            if not (isinstance(tok, torch.Tensor) and isinstance(glb, torch.Tensor)):
                raise TypeError(f"Script {script!r} entries must be torch.Tensor.")
            if tok.ndim != 2 or glb.ndim != 1 or tok.shape[-1] != glb.shape[-1]:
                raise ValueError(
                    f"Invalid tensor shapes for {script!r}: tokens={tuple(tok.shape)}, global={tuple(glb.shape)}"
                )
            if tok.shape[0] < 1 or tok.shape[0] > 256 or tok.shape[1] > 2048:
                raise ValueError(f"Out-of-bounds style tensor shape for {script!r}: {tuple(tok.shape)}")
            if not (torch.isfinite(tok).all() and torch.isfinite(glb).all()):
                raise ValueError(f"Non-finite values detected in profile tensors for {script!r}.")

            st = self.script_stats.get(script, ScriptMemoryStats())
            total_chars += int(st.num_samples)
            max_qual = max(max_qual, float(st.quality_score))

        if total_chars < int(min_valid_chars):
            raise ValueError(
                f"Insufficient handwriting evidence ({total_chars} valid chars < {min_valid_chars}); "
                "blank or ruled-only uploads cannot create a valid profile."
            )
        if max_qual < float(min_quality):
            raise ValueError(
                f"Reference quality too low ({max_qual:.3f} < {min_quality:.3f}); "
                "please re-upload a clearer handwriting photo."
            )

        if self.lora_adapter:
            if len(self.lora_adapter) > 512:
                raise ValueError(f"Too many LoRA adapter tensors ({len(self.lora_adapter)} > 512).")
            for k, t in self.lora_adapter.items():
                if not isinstance(t, torch.Tensor):
                    raise TypeError(f"LoRA adapter entry {k!r} must be torch.Tensor.")
                if t.ndim not in (2, 4) or t.numel() > 262144:
                    raise ValueError(f"Invalid LoRA adapter tensor {k!r} shape {tuple(t.shape)}.")
                if not torch.isfinite(t).all():
                    raise ValueError(f"Non-finite values in LoRA adapter tensor {k!r}.")

    def merge_script_observation(
        self,
        script: str,
        tokens: torch.Tensor,
        global_vec: torch.Tensor,
        *,
        num_samples: int,
        num_unique_chars: int,
        quality_score: float,
        has_transcripts: bool = False,
    ) -> None:
        """Incrementally update a single script bucket without touching other scripts."""
        if script not in VALID_SCRIPTS:
            raise ValueError(f"Unsupported script bucket: {script!r}")
        if num_samples <= 0 or quality_score <= 0.0:
            raise ValueError("Refusing to merge empty or zero-quality script observation.")

        tok_cpu = tokens.detach().to(device="cpu", dtype=torch.float32)
        glb_cpu = global_vec.detach().to(device="cpu", dtype=torch.float32)
        if tok_cpu.ndim == 3 and tok_cpu.shape[0] == 1:
            tok_cpu = tok_cpu[0]
        if glb_cpu.ndim == 2 and glb_cpu.shape[0] == 1:
            glb_cpu = glb_cpu[0]
        if not (torch.isfinite(tok_cpu).all() and torch.isfinite(glb_cpu).all()):
            raise ValueError("Cannot merge non-finite style tensors.")

        prev = self.script_memories.get(script)
        prev_st = self.script_stats.get(script)
        if prev is None or prev_st is None or prev_st.num_samples <= 0:
            self.script_memories[script] = {"tokens": tok_cpu.clone(), "global": glb_cpu.clone()}
            self.script_stats[script] = ScriptMemoryStats(
                num_samples=int(num_samples),
                num_unique_chars=int(num_unique_chars),
                quality_score=float(quality_score),
                source_sessions=1,
                has_transcripts=bool(has_transcripts),
            )
            return

        if prev["tokens"].shape != tok_cpu.shape or prev["global"].shape != glb_cpu.shape:
            raise ValueError(
                f"Incompatible shape merge for {script!r}: existing {tuple(prev['tokens'].shape)} "
                f"vs new {tuple(tok_cpu.shape)}"
            )

        w_old = float(prev_st.num_samples) * max(float(prev_st.quality_score), 0.1)
        w_new = float(num_samples) * max(float(quality_score), 0.1)
        alpha = w_new / max(w_old + w_new, 1e-6)
        self.script_memories[script] = {
            "tokens": (1.0 - alpha) * prev["tokens"] + alpha * tok_cpu,
            "global": (1.0 - alpha) * prev["global"] + alpha * glb_cpu,
        }
        self.script_stats[script] = ScriptMemoryStats(
            num_samples=prev_st.num_samples + int(num_samples),
            num_unique_chars=max(prev_st.num_unique_chars, int(num_unique_chars)),
            quality_score=(1.0 - alpha) * prev_st.quality_score + alpha * float(quality_score),
            source_sessions=prev_st.source_sessions + 1,
            has_transcripts=prev_st.has_transcripts or bool(has_transcripts),
        )


def _pack_tensors_pure_data(flat_tensors: Dict[str, torch.Tensor]) -> tuple[str, bytes]:
    """Serialize tensors with safetensors (preferred) or uncompressed pure-numpy .npz (allow_pickle=False)."""
    if HAS_SAFETENSORS:
        return "tensors.safetensors", safetensors_save(flat_tensors)
    buf = io.BytesIO()
    np_map = {k: v.detach().cpu().numpy() for k, v in flat_tensors.items()}
    np.savez(buf, **np_map)
    return "tensors.npz", buf.getvalue()


def _unpack_tensors_pure_data(name: str, raw: bytes) -> Dict[str, torch.Tensor]:
    if name == "tensors.safetensors":
        if not HAS_SAFETENSORS:
            raise RuntimeError("safetensors is required to load .safetensors profile archives.")
        return {k: v.to(dtype=torch.float32) for k, v in safetensors_load(raw).items()}
    if name == "tensors.npz":
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            return {k: torch.from_numpy(np.asarray(z[k], dtype=np.float32)) for k in z.files}
    raise ValueError(f"Unexpected tensor payload member: {name!r}")


def save_profile_v2(path: str | Path, profile: WriterProfileV2) -> Path:
    """Atomically write a validated pure-data `.owprofile` archive (JSON + safetensors, zero pickle)."""
    profile.validate()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    flat_tensors: Dict[str, torch.Tensor] = {}
    for script, tmap in sorted(profile.script_memories.items()):
        flat_tensors[f"{script}__tokens"] = tmap["tokens"].detach().to(device="cpu", dtype=torch.float32).contiguous()
        flat_tensors[f"{script}__global"] = tmap["global"].detach().to(device="cpu", dtype=torch.float32).contiguous()

    lora_keys: list[str] = []
    for lk, lt in sorted(profile.lora_adapter.items()):
        flat_tensors[f"lora__{lk}"] = lt.detach().to(device="cpu", dtype=torch.float16).contiguous()
        lora_keys.append(str(lk))

    tensor_member_name, tensor_bytes = _pack_tensors_pure_data(flat_tensors)
    manifest = {
        "schema_version": profile.schema_version,
        "profile_id": profile.profile_id,
        "display_name": profile.display_name,
        "encoder_version": profile.encoder_version,
        "preprocess_version": profile.preprocess_version,
        "tensor_member": tensor_member_name,
        "scripts": sorted(profile.script_memories.keys()),
        "lora_keys": lora_keys,
        "script_stats": {k: asdict(v) for k, v in sorted(profile.script_stats.items())},
        "writing_scale_mm": float(profile.writing_scale_mm),
        "line_rhythm": {str(k): float(v) for k, v in profile.line_rhythm.items()},
        "material_preferences": dict(profile.material_preferences),
        "extra_metadata": dict(profile.extra_metadata),
    }
    manifest_bytes = json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")

    tmp = target.with_suffix(target.suffix + ".tmp")
    with zipfile.ZipFile(tmp, mode="w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("manifest.json", manifest_bytes)
        zf.writestr(tensor_member_name, tensor_bytes)
    os.replace(tmp, target)
    return target


def load_profile_v2(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    expected_encoder_version: Optional[str] = None,
) -> WriterProfileV2:
    """Safely load and strictly validate a pure-data `.owprofile` archive (zero pickle)."""
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"Profile not found: {target}")
    if target.stat().st_size > MAX_PROFILE_BYTES:
        raise ValueError(f"Profile exceeds safety cap ({MAX_PROFILE_BYTES} bytes): {target}")
    if not zipfile.is_zipfile(target):
        raise ValueError(f"Invalid .owprofile archive (expected pure-data zip, not pickle): {target}")

    with zipfile.ZipFile(target, mode="r") as zf:
        names = set(zf.namelist())
        if "manifest.json" not in names:
            raise ValueError("Malformed .owprofile: missing manifest.json")
        for info in zf.infolist():
            if info.file_size > MAX_PROFILE_BYTES:
                raise ValueError(f"Member {info.filename!r} exceeds safety cap.")
            if "/" in info.filename or "\\" in info.filename or ".." in info.filename:
                raise ValueError(f"Unsafe archive member path: {info.filename!r}")

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        if not isinstance(manifest, dict) or manifest.get("schema_version") != PROFILE_SCHEMA_VERSION:
            raise ValueError(f"Unsupported profile schema: {manifest.get('schema_version')!r}")
        if (
            expected_encoder_version is not None
            and manifest.get("encoder_version") != expected_encoder_version
        ):
            raise ValueError(
                f"Profile encoder mismatch: profile={manifest.get('encoder_version')!r} "
                f"!= expected={expected_encoder_version!r}"
            )

        tensor_member = str(manifest.get("tensor_member", ""))
        if tensor_member not in names:
            raise ValueError(f"Missing tensor member {tensor_member!r} in profile archive.")
        flat_tensors = _unpack_tensors_pure_data(tensor_member, zf.read(tensor_member))

    dev = torch.device(device)
    script_memories: Dict[str, Dict[str, torch.Tensor]] = {}
    for script in manifest.get("scripts", []):
        tk_key = f"{script}__tokens"
        gl_key = f"{script}__global"
        if tk_key not in flat_tensors or gl_key not in flat_tensors:
            raise ValueError(f"Missing tensors for script {script!r}")
        script_memories[str(script)] = {
            "tokens": flat_tensors[tk_key].to(device=dev, dtype=torch.float32),
            "global": flat_tensors[gl_key].to(device=dev, dtype=torch.float32),
        }

    script_stats: Dict[str, ScriptMemoryStats] = {}
    for script, raw_st in (manifest.get("script_stats") or {}).items():
        script_stats[str(script)] = ScriptMemoryStats(
            num_samples=int(raw_st.get("num_samples", 0)),
            num_unique_chars=int(raw_st.get("num_unique_chars", 0)),
            quality_score=float(raw_st.get("quality_score", 0.0)),
            source_sessions=int(raw_st.get("source_sessions", 0)),
            has_transcripts=bool(raw_st.get("has_transcripts", False)),
        )

    lora_adapter: Dict[str, torch.Tensor] = {}
    for lk in manifest.get("lora_keys", []):
        fkey = f"lora__{lk}"
        if fkey not in flat_tensors:
            raise ValueError(f"Missing LoRA adapter tensor {lk!r} in profile archive.")
        lora_adapter[str(lk)] = flat_tensors[fkey].to(device="cpu", dtype=torch.float16)

    prof = WriterProfileV2(
        profile_id=str(manifest["profile_id"]),
        display_name=str(manifest.get("display_name", manifest["profile_id"])),
        encoder_version=str(manifest.get("encoder_version", "inkflow_v2_poc")),
        preprocess_version=str(manifest.get("preprocess_version", "preprocess_v2_clean")),
        schema_version=str(manifest["schema_version"]),
        script_memories=script_memories,
        script_stats=script_stats,
        writing_scale_mm=float(manifest.get("writing_scale_mm", 6.0)),
        line_rhythm={str(k): float(v) for k, v in (manifest.get("line_rhythm") or {}).items()},
        material_preferences=dict(manifest.get("material_preferences") or {}),
        lora_adapter=lora_adapter,
        extra_metadata=dict(manifest.get("extra_metadata") or {}),
    )
    prof.validate()
    return prof
