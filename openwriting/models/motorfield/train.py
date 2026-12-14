"""Resumable BF16 Colab A100 / FP32 training loop for Route C — MotorField.

Features:
- AdamW with decoupled weight decay (excluding biases, norms, embeddings)
- Linear warmup + Cosine decay schedule
- Native BF16 autocast on CUDA (graceful FP32 fallback on CPU/non-BF16 devices)
- Atomic checkpoint save & exact restore (model + optimizer + scheduler + RNG states)
- Periodic 15-minute time-based checkpointing (for Colab preemption resilience)
- Peak VRAM tracking and structured step metrics
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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
from openwriting.models.motorfield.model import MotorFieldConfig, MotorFieldModel

SampleItem = Tuple[DocumentGraph, WriterPosterior, MotorIR]


@dataclass
class TrainConfig:
    """Configuration for MotorFieldTrainer."""

    preset: str = "full"
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip_norm: float = 1.0
    max_steps: int = 10000
    warmup_steps: int = 500
    use_bf16: bool = True
    seed: int = 42
    checkpoint_dir: str = "checkpoints/motorfield"
    checkpoint_interval_sec: float = 900.0  # 15 minutes
    checkpoint_every_steps: int = 500
    log_every_steps: int = 20
    device: str = "auto"


def capture_rng_state() -> Dict[str, Any]:
    """Capture complete Python, NumPy, and PyTorch (CPU + CUDA) RNG state."""
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def restore_rng_state(state: Dict[str, Any]) -> None:
    """Restore complete Python, NumPy, and PyTorch (CPU + CUDA) RNG state."""
    if "python" in state and state["python"] is not None:
        random.setstate(state["python"])
    if "numpy" in state and state["numpy"] is not None:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state and state["torch_cpu"] is not None:
        cpu_state = state["torch_cpu"]
        if isinstance(cpu_state, torch.Tensor):
            cpu_state = cpu_state.detach().to(device="cpu", dtype=torch.uint8).contiguous()
        else:
            cpu_state = torch.as_tensor(cpu_state, dtype=torch.uint8, device="cpu")
        torch.set_rng_state(cpu_state)
    if (
        "torch_cuda" in state
        and state["torch_cuda"] is not None
        and torch.cuda.is_available()
    ):
        cuda_states = [
            s.detach().to(device="cpu", dtype=torch.uint8).contiguous()
            if isinstance(s, torch.Tensor)
            else torch.as_tensor(s, dtype=torch.uint8, device="cpu")
            for s in state["torch_cuda"]
        ]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def build_optimizer(model: MotorFieldModel, config: TrainConfig) -> AdamW:
    """Create AdamW with decoupled weight decay excluding biases, norms, and embeddings."""
    decay_params: List[torch.nn.Parameter] = []
    no_decay_params: List[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (
            param.ndim <= 1
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "emb" in name.lower()
            or "prior" in name.lower()
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return AdamW(
        [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.lr,
        betas=config.betas,
    )


def build_cosine_scheduler(optimizer: torch.optim.Optimizer, config: TrainConfig) -> LambdaLR:
    """Linear warmup followed by cosine decay down to `min_lr_ratio * lr`."""
    warmup = max(0, int(config.warmup_steps))
    total = max(1, int(config.max_steps))
    min_ratio = float(config.min_lr_ratio)

    def lr_lambda(step: int) -> float:
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        if total <= warmup:
            return 1.0
        progress = min(1.0, max(0.0, float(step - warmup) / float(total - warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


class MotorFieldTrainer:
    """Resumable BF16/FP32 trainer for Route C MotorField."""

    def __init__(
        self,
        model: MotorFieldModel,
        config: Optional[TrainConfig] = None,
    ) -> None:
        self.config = config or TrainConfig(preset=model.config.preset)
        self.device = resolve_device(self.config.device)
        self.model = model.to(self.device)
        self.optimizer = build_optimizer(self.model, self.config)
        self.scheduler = build_cosine_scheduler(self.optimizer, self.config)

        self.step: int = 0
        self.epoch: int = 0
        self.best_loss: float = float("inf")
        self._last_ckpt_time: float = time.monotonic()

        self._amp_enabled = bool(self.config.use_bf16) and self._supports_bf16()
        self._amp_dtype = torch.bfloat16 if self._amp_enabled else torch.float32

    def _supports_bf16(self) -> bool:
        if self.device.type == "cuda":
            return bool(torch.cuda.is_bf16_supported())
        # CPU supports bfloat16 autocast in PyTorch 2.x
        return bool(self.config.use_bf16)

    def peak_vram_mb(self) -> float:
        if self.device.type == "cuda" and torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 * 1024.0)
        return 0.0

    def reset_peak_vram(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

    def train_step(
        self,
        graph: DocumentGraph,
        writer: WriterPosterior,
        target_motor_ir: MotorIR,
        *,
        step_seed: Optional[int] = None,
    ) -> Dict[str, float]:
        """Run one forward + backward + optimizer/scheduler step with BF16/FP32 autocast."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        seed = (self.config.seed + self.step) if step_seed is None else int(step_seed)
        if self._amp_enabled:
            with torch.amp.autocast(device_type=self.device.type, dtype=self._amp_dtype):
                loss_dict = self.model.compute_loss(graph, writer, target_motor_ir, seed=seed)
        else:
            loss_dict = self.model.compute_loss(graph, writer, target_motor_ir, seed=seed)

        loss = loss_dict["loss"]
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
        )
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1

        loss_val = float(loss.detach().item())
        if loss_val < self.best_loss:
            self.best_loss = loss_val

        return {
            "step": float(self.step),
            "loss": loss_val,
            "l_geom": float(loss_dict["l_geom"].item()),
            "l_time": float(loss_dict["l_time"].item()),
            "l_pressure": float(loss_dict["l_pressure"].item()),
            "l_tilt": float(loss_dict["l_tilt"].item()),
            "l_prior": float(loss_dict["l_prior"].item()),
            "grad_norm": grad_norm,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "peak_vram_mb": self.peak_vram_mb(),
            "bf16": float(self._amp_enabled),
        }

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically save model, optimizer, scheduler, counters, and full RNG state."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_suffix(target.suffix + ".tmp")

        payload = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "step": self.step,
            "epoch": self.epoch,
            "best_loss": self.best_loss,
            "rng_state": capture_rng_state(),
            "train_config": asdict(self.config),
            "model_preset": self.model.config.preset,
        }
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
        self._last_ckpt_time = time.monotonic()
        return target

    def load_checkpoint(self, path: str | Path) -> Dict[str, Any]:
        """Restore model, optimizer, scheduler, step/epoch counters, and RNG state."""
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.step = int(ckpt["step"])
        self.epoch = int(ckpt["epoch"])
        self.best_loss = float(ckpt.get("best_loss", float("inf")))
        if "rng_state" in ckpt:
            restore_rng_state(ckpt["rng_state"])
        self._last_ckpt_time = time.monotonic()
        return ckpt

    def maybe_periodic_checkpoint(self, force: bool = False) -> Optional[Path]:
        """Save `latest.pt` when 15-min timer or step cadence triggers."""
        now = time.monotonic()
        time_due = (now - self._last_ckpt_time) >= float(self.config.checkpoint_interval_sec)
        step_due = (
            self.config.checkpoint_every_steps > 0
            and self.step > 0
            and (self.step % self.config.checkpoint_every_steps == 0)
        )
        if force or time_due or step_due:
            ckpt_dir = Path(self.config.checkpoint_dir)
            latest = self.save_checkpoint(ckpt_dir / "latest.pt")
            return latest
        return None

    def fit(
        self,
        dataset: Sequence[SampleItem],
        *,
        num_steps: Optional[int] = None,
        resume_from: Optional[str | Path] = None,
        on_step: Optional[Callable[[Dict[str, float]], None]] = None,
    ) -> List[Dict[str, float]]:
        """Train for `num_steps` (or up to `config.max_steps`) with resumable checkpointing."""
        if not dataset:
            raise ValueError("dataset must contain at least one (DocumentGraph, WriterPosterior, MotorIR) item")

        if resume_from is not None and Path(resume_from).exists():
            self.load_checkpoint(resume_from)
        elif self.step == 0:
            seed_everything(self.config.seed)

        self.reset_peak_vram()
        target_step = self.config.max_steps if num_steps is None else (self.step + int(num_steps))
        history: List[Dict[str, float]] = []

        while self.step < target_step:
            idx = self.step % len(dataset)
            self.epoch = self.step // len(dataset)
            graph, writer, motor_ir = dataset[idx]
            metrics = self.train_step(graph, writer, motor_ir)
            history.append(metrics)
            if on_step is not None:
                on_step(metrics)
            self.maybe_periodic_checkpoint(force=False)

        return history


def make_synthetic_training_batch(num_samples: int = 4, seed: int = 42) -> List[SampleItem]:
    """Create tiny synthetic samples with MEASURED geometry & timing masks for smoke/Colab warmup."""
    items: List[SampleItem] = []
    for i in range(num_samples):
        g = make_sample_document_graph(seed=seed + i, include_correction=(i % 2 == 1))
        w = make_sample_writer_posterior(batch_size=1, seed=seed + i)
        m = make_sample_motor_ir(g, seed=seed + i)
        # Mark geometry, duration, time_warp as MEASURED; leave pressure/tilt UNAVAILABLE
        # on half the samples to exercise strict MEASURED masking!
        obs = m.observation.copy()
        obs[:, 0] = int(Observation.MEASURED)
        obs[:, 1] = int(Observation.MEASURED)
        obs[:, 2] = int(Observation.MEASURED)
        if i % 2 == 0:
            obs[:, 3] = int(Observation.MEASURED)
        else:
            obs[:, 3:] = int(Observation.UNAVAILABLE)
        m_sup = MotorIR(
            node_id=m.node_id,
            stroke_id=m.stroke_id,
            operation=m.operation,
            bezier_mm=m.bezier_mm,
            duration_ms=m.duration_ms,
            time_warp=m.time_warp,
            pressure=m.pressure,
            tilt_xy=m.tilt_xy,
            nib_angle=m.nib_angle,
            observation=obs,
            confidence=m.confidence,
            metadata=dict(m.metadata),
        )
        items.append((g, w, m_sup))
    return items


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Train Route C MotorField model.")
    parser.add_argument("--preset", choices=["tiny", "medium", "full"], default="tiny")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints/motorfield")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    cfg = TrainConfig(
        preset=args.preset,
        lr=args.lr,
        max_steps=args.steps,
        warmup_steps=max(1, args.steps // 10),
        use_bf16=not args.no_bf16,
        seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
    )
    model = MotorFieldModel(MotorFieldConfig.from_preset(args.preset))
    trainer = MotorFieldTrainer(model, cfg)
    data = make_synthetic_training_batch(num_samples=4, seed=args.seed)
    history = trainer.fit(data, num_steps=args.steps, resume_from=args.resume)
    trainer.save_checkpoint(Path(args.checkpoint_dir) / "latest.pt")
    last = history[-1]
    print(
        f"MotorField[{args.preset}] params={model.parameter_breakdown()['total']/1e6:.2f}M "
        f"step={int(last['step'])} loss={last['loss']:.4f} peak_vram_mb={last['peak_vram_mb']:.1f}"
    )


if __name__ == "__main__":
    main()
