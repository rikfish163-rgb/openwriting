"""Resumable BF16 AdamW training script & utilities for Route A (MotorFlow).

Features:
- BF16 mixed-precision autocast on CUDA (clean FP32 fallback on CPU)
- AdamW (lr=2e-4), linear warmup + cosine decay, grad norm clip 1.0
- Full checkpoint save & exact resume of model, optimizer, scheduler, step, and
  Python / NumPy / PyTorch CPU & CUDA RNG states
- Built-in peak VRAM profiler
"""

from __future__ import annotations

import argparse
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from openwriting.contracts.document_graph import DocumentGraph
from openwriting.contracts.fixtures import (
    make_sample_document_graph,
    make_sample_motor_ir,
    make_sample_writer_posterior,
)
from openwriting.contracts.motor_ir import MotorIR, Observation
from openwriting.contracts.writer_posterior import WriterPosterior

from .model import MotorFlowConfig, MotorFlowModel


@dataclass
class MotorFlowTrainConfig:
    """Hyperparameters for MotorFlow training (A100 40GB BF16 default)."""

    preset: str = "full"
    stage: str = "joint"  # "vae", "flow", or "joint"
    lr: float = 2e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    total_steps: int = 1000
    warmup_steps: int = 100
    use_bf16: bool = True
    seed: int = 42
    checkpoint_dir: Optional[str] = None
    save_every_steps: int = 200
    vae_weight: float = 1.0
    flow_weight: float = 1.0


def capture_rng_state() -> Dict[str, Any]:
    """Capture full Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore Python, NumPy, PyTorch CPU, and CUDA RNG states."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        cpu_state = state["torch_cpu"]
        if not isinstance(cpu_state, torch.ByteTensor):
            cpu_state = torch.as_tensor(cpu_state, dtype=torch.uint8)
        torch.set_rng_state(cpu_state)
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = state["torch_cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.05,
) -> LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio."""
    warmup = max(0, int(warmup_steps))
    total = max(1, int(total_steps))

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = min(
            max(float(step - warmup) / float(max(total - warmup, 1)), 0.0), 1.0
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


class VRAMProfiler:
    """Tracks peak and current CUDA memory allocation in MB (0.0 on CPU)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.is_cuda = device.type == "cuda" and torch.cuda.is_available()
        if self.is_cuda:
            torch.cuda.reset_peak_memory_stats(device)

    def snapshot(self) -> Dict[str, float]:
        if not self.is_cuda:
            return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_allocated_mb": 0.0}
        mb = 1024.0 * 1024.0
        return {
            "allocated_mb": float(torch.cuda.memory_allocated(self.device) / mb),
            "reserved_mb": float(torch.cuda.memory_reserved(self.device) / mb),
            "peak_allocated_mb": float(torch.cuda.max_memory_allocated(self.device) / mb),
        }


def save_checkpoint(
    path: str | Path,
    model: MotorFlowModel,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    step: int,
    train_config: MotorFlowTrainConfig,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save resumable MotorFlow checkpoint with optimizer, scheduler, and RNG states."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": int(step),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_config": asdict(train_config),
        "preset": model.config.preset,
        "rng_state": capture_rng_state(),
        "extra": dict(extra or {}),
    }
    tmp = target.with_suffix(target.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(target)
    return target


def load_checkpoint(
    path: str | Path,
    model: MotorFlowModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LambdaLR] = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Restore MotorFlow checkpoint including optimizer, scheduler, and RNG states."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng and "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return ckpt


def _default_synthetic_batch_fn(
    step: int,
) -> Tuple[DocumentGraph, MotorIR, WriterPosterior]:
    """Tiny synthetic training sample with MEASURED tags for local smoke runs."""
    graph = make_sample_document_graph(seed=100 + step, include_correction=(step % 2 == 0))
    motor_ir = make_sample_motor_ir(graph, seed=100 + step)
    # Mark geometry, duration, time_warp, and pressure as MEASURED for training supervision
    motor_ir.observation[:, :4] = int(Observation.MEASURED)
    writer = make_sample_writer_posterior(batch_size=1, seed=100 + step, as_torch=True)
    return graph, motor_ir, writer


def train_motorflow(
    model: MotorFlowModel,
    train_config: MotorFlowTrainConfig,
    batch_fn: Optional[Callable[[int], Tuple[DocumentGraph, MotorIR, WriterPosterior]]] = None,
    *,
    device: Optional[torch.device] = None,
    resume_from: Optional[str | Path] = None,
    stop_after_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Run resumable BF16 AdamW training loop for Route A (MotorFlow)."""
    dev = device or (
        torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    )
    model = model.to(dev)
    model.train()

    optimizer = AdamW(
        model.parameters(),
        lr=train_config.lr,
        betas=train_config.betas,
        weight_decay=train_config.weight_decay,
    )
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=train_config.warmup_steps,
        total_steps=train_config.total_steps,
        min_lr_ratio=train_config.min_lr_ratio,
    )

    start_step = 0
    if resume_from is not None:
        ckpt = load_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            map_location=dev,
            restore_rng=True,
        )
        start_step = int(ckpt["step"])
    else:
        seed_everything(train_config.seed)

    profiler = VRAMProfiler(dev)
    use_bf16 = bool(
        train_config.use_bf16
        and dev.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    get_batch = batch_fn or _default_synthetic_batch_fn

    end_step = train_config.total_steps
    if stop_after_steps is not None:
        end_step = min(end_step, start_step + int(stop_after_steps))

    history: List[Dict[str, float]] = []
    t_start = time.perf_counter()

    for step in range(start_step, end_step):
        graph, motor_ir, writer = get_batch(step)
        optimizer.zero_grad(set_to_none=True)

        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                losses = model.compute_training_loss(
                    graph,
                    motor_ir,
                    writer,
                    stage=train_config.stage,
                    vae_weight=train_config.vae_weight,
                    flow_weight=train_config.flow_weight,
                )
        else:
            losses = model.compute_training_loss(
                graph,
                motor_ir,
                writer,
                stage=train_config.stage,
                vae_weight=train_config.vae_weight,
                flow_weight=train_config.flow_weight,
            )

        loss = losses["loss"]
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip).item()
        )
        optimizer.step()
        scheduler.step()

        record = {
            "step": float(step + 1),
            "loss": float(loss.detach().item()),
            "loss_vae": float(losses["loss_vae"].item()),
            "loss_flow": float(losses["loss_flow"].item()),
            "lr": float(scheduler.get_last_lr()[0]),
            "grad_norm": grad_norm,
        }
        history.append(record)

        if (
            train_config.checkpoint_dir is not None
            and train_config.save_every_steps > 0
            and (step + 1) % train_config.save_every_steps == 0
        ):
            ckpt_path = Path(train_config.checkpoint_dir) / f"motorflow_step_{step + 1}.pt"
            save_checkpoint(ckpt_path, model, optimizer, scheduler, step + 1, train_config)

    elapsed = time.perf_counter() - t_start
    vram = profiler.snapshot()

    last_ckpt: Optional[Path] = None
    if train_config.checkpoint_dir is not None:
        last_ckpt = save_checkpoint(
            Path(train_config.checkpoint_dir) / "motorflow_latest.pt",
            model,
            optimizer,
            scheduler,
            end_step,
            train_config,
        )

    return {
        "final_step": end_step,
        "history": history,
        "elapsed_sec": elapsed,
        "vram": vram,
        "use_bf16": use_bf16,
        "checkpoint_path": str(last_ckpt) if last_ckpt is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route A (MotorFlow)")
    parser.add_argument("--preset", choices=("tiny", "full"), default="tiny")
    parser.add_argument("--stage", choices=("vae", "flow", "joint"), default="joint")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = MotorFlowTrainConfig(
        preset=args.preset,
        stage=args.stage,
        lr=args.lr,
        total_steps=args.steps,
        warmup_steps=min(10, max(1, args.steps // 5)),
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )
    model = MotorFlowModel.from_preset(args.preset)
    result = train_motorflow(model, cfg, resume_from=args.resume)
    last = result["history"][-1] if result["history"] else {}
    print(
        f"[MotorFlow] preset={args.preset} step={result['final_step']} "
        f"loss={last.get('loss', 0.0):.4f} peak_vram_mb={result['vram']['peak_allocated_mb']:.1f}"
    )


if __name__ == "__main__":
    main()
