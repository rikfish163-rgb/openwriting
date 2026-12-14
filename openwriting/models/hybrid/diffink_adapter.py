"""Optional DiffInk pretrained checkpoint inspector & adapter hook for MotorHybrid.

Safely scans `/content/openwriting/raw/diffink_drive/` (or any specified directory
or checkpoint file) for pretrained DiffInk `.pt`/`.pth`/`.ckpt`/`.safetensors`
weights, inspects tensor keys/shapes without crashing on missing files or unknown
architectures, and opportunistically warm-starts shape-compatible projection or
Transformer weights when present.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

_CKPT_SUFFIXES = (".pt", ".pth", ".ckpt", ".bin", ".safetensors")


@dataclass
class DiffInkCheckpointInfo:
    """Summary of a single candidate checkpoint discovered in a DiffInk directory."""

    path: str
    size_mb: float
    num_tensors: int
    total_params: int
    architecture_guess: str
    sample_keys: List[str] = field(default_factory=list)
    error: Optional[str] = None


@dataclass
class DiffInkAdapterReport:
    """Structured diagnostic report returned by `inspect_diffink_directory` / `try_load_diffink_priors`."""

    root: str
    exists: bool
    checkpoints: List[DiffInkCheckpointInfo] = field(default_factory=list)
    dataset_files_count: int = 0
    matched_keys: List[str] = field(default_factory=list)
    skipped_keys_count: int = 0
    loaded_from: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _extract_state_dict(payload: Any) -> Optional[Dict[str, torch.Tensor]]:
    """Extract a flat `{str: Tensor}` state dict from common PyTorch checkpoint layouts."""
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model", "ema", "net", "dit", "vae"):
            sub = payload.get(key)
            if isinstance(sub, dict) and any(isinstance(v, torch.Tensor) for v in sub.values()):
                return {str(k): v for k, v in sub.items() if isinstance(v, torch.Tensor)}
        if any(isinstance(v, torch.Tensor) for v in payload.values()):
            return {str(k): v for k, v in payload.items() if isinstance(v, torch.Tensor)}
    return None


def _guess_architecture(keys: List[str]) -> str:
    joined = " ".join(keys[:64]).lower()
    if any(k in joined for k in ("residual_flow", "flow_dit", "adaln")):
        return "dit_flow"
    if any(k in joined for k in ("encoder", "decoder", "quant", "vae", "to_mu")):
        return "motor_vae"
    if any(k in joined for k in ("down_blocks", "up_blocks", "mid_block", "unet")):
        return "diffink_unet"
    if any(k in joined for k in ("transformer", "blocks.", "self_attn", "qkv")):
        return "transformer_backbone"
    return "unknown"


def _load_raw_state_dict(path: Path) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[str]]:
    try:
        if path.suffix.lower() == ".safetensors":
            try:
                from safetensors.torch import load_file as st_load_file  # type: ignore

                sd = st_load_file(str(path), device="cpu")
                return {str(k): v for k, v in sd.items()}, None
            except Exception as exc:
                return None, f"safetensors unavailable/failed: {exc}"
        payload = torch.load(path, map_location="cpu", weights_only=False)
        sd = _extract_state_dict(payload)
        if sd is None:
            return None, "no tensor state_dict found in checkpoint payload"
        return sd, None
    except Exception as exc:
        return None, str(exc)


def inspect_diffink_directory(
    diffink_path: str | Path,
    *,
    max_files: int = 16,
) -> DiffInkAdapterReport:
    """Safely inspect a DiffInk directory or file for pretrained checkpoints."""
    root = Path(diffink_path)
    if not root.exists():
        return DiffInkAdapterReport(
            root=str(root),
            exists=False,
            notes="DiffInk path does not exist locally (normal outside Colab NVMe).",
        )

    candidates: List[Path] = []
    dataset_count = 0
    if root.is_file():
        if root.suffix.lower() in _CKPT_SUFFIXES:
            candidates.append(root)
    else:
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf in _CKPT_SUFFIXES:
                candidates.append(p)
            elif suf in (".h5", ".hdf5", ".npz", ".parquet", ".pot", ".gnt"):
                dataset_count += 1

    infos: List[DiffInkCheckpointInfo] = []
    for p in candidates[:max_files]:
        size_mb = float(p.stat().st_size) / (1024.0 * 1024.0)
        sd, err = _load_raw_state_dict(p)
        if sd is None:
            infos.append(
                DiffInkCheckpointInfo(
                    path=str(p),
                    size_mb=size_mb,
                    num_tensors=0,
                    total_params=0,
                    architecture_guess="unreadable",
                    error=err,
                )
            )
            continue
        keys = list(sd.keys())
        total_params = sum(int(v.numel()) for v in sd.values())
        infos.append(
            DiffInkCheckpointInfo(
                path=str(p),
                size_mb=size_mb,
                num_tensors=len(keys),
                total_params=total_params,
                architecture_guess=_guess_architecture(keys),
                sample_keys=keys[:8],
            )
        )

    notes = (
        f"Found {len(infos)} checkpoint(s) and {dataset_count} dataset file(s)."
        if infos
        else f"No pretrained checkpoints found ({dataset_count} dataset file(s) present)."
    )
    return DiffInkAdapterReport(
        root=str(root),
        exists=True,
        checkpoints=infos,
        dataset_files_count=dataset_count,
        notes=notes,
    )


def try_load_diffink_priors(
    model: nn.Module,
    diffink_path: str | Path,
    *,
    strict_shape: bool = True,
) -> DiffInkAdapterReport:
    """Opportunistically load exact name+shape-compatible weights from a DiffInk checkpoint.

    Never raises on incompatible architectures or dataset-only directories; returns a
    structured `DiffInkAdapterReport` recording every matched vs skipped key.
    """
    report = inspect_diffink_directory(diffink_path)
    if not report.exists or not report.checkpoints:
        return report

    target_sd = model.state_dict()
    best_match: Optional[Tuple[str, Dict[str, torch.Tensor], int]] = None

    for info in report.checkpoints:
        if info.error is not None or info.num_tensors == 0:
            continue
        sd, err = _load_raw_state_dict(Path(info.path))
        if sd is None or err is not None:
            continue

        matched: Dict[str, torch.Tensor] = {}
        # Try direct key match and common prefix stripping ("residual_flow.", "module.", "model.")
        for raw_k, tensor in sd.items():
            candidates_k = [raw_k]
            for prefix in ("module.", "model.", "residual_flow.", "backbone."):
                if raw_k.startswith(prefix):
                    candidates_k.append(raw_k[len(prefix) :])
                else:
                    candidates_k.append(prefix + raw_k)
            for cand_k in candidates_k:
                if cand_k in target_sd:
                    if not strict_shape or tuple(tensor.shape) == tuple(target_sd[cand_k].shape):
                        matched[cand_k] = tensor.to(
                            device=target_sd[cand_k].device, dtype=target_sd[cand_k].dtype
                        )
                        break

        skipped = max(len(sd) - len(matched), 0)
        if matched and (best_match is None or len(matched) > len(best_match[1])):
            best_match = (info.path, matched, skipped)

    if best_match is None:
        report.skipped_keys_count = sum(c.num_tensors for c in report.checkpoints)
        report.notes = (
            f"Inspected {len(report.checkpoints)} checkpoint(s); 0 shape-compatible keys "
            f"matched {type(model).__name__} (cleanly skipped)."
        )
        return report

    ckpt_path, matched_sd, skipped = best_match
    model.load_state_dict(matched_sd, strict=False)
    report.loaded_from = ckpt_path
    report.matched_keys = sorted(matched_sd.keys())
    report.skipped_keys_count = skipped
    report.notes = (
        f"Warm-started {len(matched_sd)} compatible tensor(s) from {ckpt_path} "
        f"(skipped {skipped} incompatible key(s))."
    )
    return report
