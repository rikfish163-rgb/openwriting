"""Resumable BF16 teacher-forcing training & free-running evaluation script for Route B (MotorCode).

Features:
- BF16 mixed-precision autocast on CUDA (clean FP32 fallback on CPU)
- AdamW (lr=3e-4), linear warmup + cosine decay, grad norm clip 1.0
- Full checkpoint save & exact resume (model + optimizer + scheduler + RNG states)
- Built-in free-running grammar-validity & Contract v1.0 invariant evaluation
- Peak VRAM profiler
"""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from openwriting.contracts.validation import validate
from openwriting.contracts.writer_posterior import WriterPosterior
from openwriting.models.motorflow.train import (
    VRAMProfiler,
    build_cosine_scheduler,
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)

from .model import MotorCodeModel


@dataclass
class MotorCodeTrainConfig:
    """Hyperparameters for Route B (MotorCode) training (A100 40GB BF16 default)."""

    preset: str = "full"
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    total_steps: int = 1000
    warmup_steps: int = 100
    use_bf16: bool = True
    seed: int = 42
    rfsq_weight: float = 0.25
    max_seq_steps: int = 256
    eval_every_steps: int = 0
    eval_rollouts: int = 4
    checkpoint_dir: Optional[str] = None
    save_every_steps: int = 200


def save_checkpoint(
    path: str | Path,
    model: MotorCodeModel,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    step: int,
    train_config: MotorCodeTrainConfig,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save resumable MotorCode checkpoint with optimizer, scheduler, and RNG states."""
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
    model: MotorCodeModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[LambdaLR] = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    """Restore MotorCode checkpoint including optimizer, scheduler, and RNG states."""
    ckpt = torch.load(Path(path), map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng and "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return ckpt


@torch.no_grad()
def evaluate_free_running(
    model: MotorCodeModel,
    num_rollouts: int = 5,
    base_seed: int = 1000,
) -> Dict[str, float]:
    """Evaluate free-running grammar validity rate and Contract v1.0 invariant pass rate."""
    was_training = model.training
    model.eval()
    grammar_ok = 0
    contract_ok = 0
    total_len = 0

    try:
        for i in range(num_rollouts):
            seed = base_seed + i
            graph = make_sample_document_graph(seed=seed, include_correction=(i % 2 == 1))
            writer = make_sample_writer_posterior(batch_size=1, seed=seed, as_torch=True)
            program, info = model.decode_program(
                graph, writer, seed=seed, max_steps=160
            )
            if info["is_valid"]:
                grammar_ok += 1
            total_len += len(program.ops)

            motor_ir = model.executor.execute(
                program, graph, model.rfsq, seed=seed, preset=model.config.preset
            )
            report = validate(graph, motor_ir)
            if report.passed:
                contract_ok += 1
    finally:
        if was_training:
            model.train()

    n = max(num_rollouts, 1)
    return {
        "rollouts": float(num_rollouts),
        "grammar_valid_rate": float(grammar_ok) / float(n),
        "contract_pass_rate": float(contract_ok) / float(n),
        "mean_program_len": float(total_len) / float(n),
    }


def _default_synthetic_batch_fn(
    step: int,
) -> Tuple[DocumentGraph, MotorIR, WriterPosterior]:
    graph = make_sample_document_graph(seed=200 + step, include_correction=(step % 2 == 0))
    motor_ir = make_sample_motor_ir(graph, seed=200 + step)
    motor_ir.observation[:, :4] = int(Observation.MEASURED)
    writer = make_sample_writer_posterior(batch_size=1, seed=200 + step, as_torch=True)
    return graph, motor_ir, writer


def train_motorcode(
    model: MotorCodeModel,
    train_config: MotorCodeTrainConfig,
    batch_fn: Optional[Callable[[int], Tuple[DocumentGraph, MotorIR, WriterPosterior]]] = None,
    *,
    device: Optional[torch.device] = None,
    resume_from: Optional[str | Path] = None,
    stop_after_steps: Optional[int] = None,
) -> Dict[str, Any]:
    """Run resumable BF16 teacher-forcing training + free-running eval for Route B (MotorCode)."""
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
    eval_history: List[Dict[str, float]] = []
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
                    rfsq_weight=train_config.rfsq_weight,
                    max_steps=train_config.max_seq_steps,
                )
        else:
            losses = model.compute_training_loss(
                graph,
                motor_ir,
                writer,
                rfsq_weight=train_config.rfsq_weight,
                max_steps=train_config.max_seq_steps,
            )

        loss = losses["loss"]
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.grad_clip).item()
        )
        optimizer.step()
        scheduler.step()

        history.append(
            {
                "step": float(step + 1),
                "loss": float(loss.detach().item()),
                "loss_lm": float(losses["loss_lm"].item()),
                "loss_rfsq_codec": float(losses["loss_rfsq_codec"].item()),
                "loss_op": float(losses["loss_op"].item()),
                "loss_cont": float(losses["loss_cont"].item()),
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm": grad_norm,
            }
        )

        if (
            train_config.eval_every_steps > 0
            and (step + 1) % train_config.eval_every_steps == 0
        ):
            ev = evaluate_free_running(
                model,
                num_rollouts=train_config.eval_rollouts,
                base_seed=train_config.seed + step * 100,
            )
            ev["step"] = float(step + 1)
            eval_history.append(ev)

        if (
            train_config.checkpoint_dir is not None
            and train_config.save_every_steps > 0
            and (step + 1) % train_config.save_every_steps == 0
        ):
            ckpt_path = Path(train_config.checkpoint_dir) / f"motorcode_step_{step + 1}.pt"
            save_checkpoint(ckpt_path, model, optimizer, scheduler, step + 1, train_config)

    elapsed = time.perf_counter() - t_start
    vram = profiler.snapshot()

    last_ckpt: Optional[Path] = None
    if train_config.checkpoint_dir is not None:
        last_ckpt = save_checkpoint(
            Path(train_config.checkpoint_dir) / "motorcode_latest.pt",
            model,
            optimizer,
            scheduler,
            end_step,
            train_config,
        )

    return {
        "final_step": end_step,
        "history": history,
        "eval_history": eval_history,
        "elapsed_sec": elapsed,
        "vram": vram,
        "use_bf16": use_bf16,
        "checkpoint_path": str(last_ckpt) if last_ckpt is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route B (MotorCode)")
    parser.add_argument("--preset", choices=("tiny", "full"), default="tiny")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--checkpoint-dir", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = MotorCodeTrainConfig(
        preset=args.preset,
        lr=args.lr,
        total_steps=args.steps,
        warmup_steps=min(10, max(1, args.steps // 5)),
        eval_every_steps=args.eval_every,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )
    model = MotorCodeModel.from_preset(args.preset)
    result = train_motorcode(model, cfg, resume_from=args.resume)
    last = result["history"][-1] if result["history"] else {}
    print(
        f"[MotorCode] preset={args.preset} step={result['final_step']} "
        f"loss={last.get('loss', 0.0):.4f} peak_vram_mb={result['vram']['peak_allocated_mb']:.1f}"
    )


if __name__ == "__main__":
    main()
