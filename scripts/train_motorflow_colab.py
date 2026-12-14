#!/usr/bin/env python3
"""Colab A100 BF16 real-data training script for Route A — MotorFlow (97.41M).

Two-stage (or joint) training pipeline:
- Stage 1 (MotorVAE, 14.00M): geometry reconstruction + strictly masked dynamics
  (``Observation == MEASURED`` only) + KL regularization on real CASIA-OLHWDB &
  MathWriting Bezier+time segments.
- Stage 2 (FlowDiT, 12L, d=640, 10H): Rectified Flow velocity matching on
  ``z_t = (1-t)*eps + t*z_1`` conditioned on ``DocumentGraph`` + ``WriterPosterior``
  with CFG dropout, BF16, AdamW (lr=2e-4), cosine schedule, activation
  checkpointing + gradient accumulation (enforcing peak VRAM <= 36 GB),
  4-8 step ODE validation sampling, and 15-minute atomic resumable checkpointing
  to ``/content/openwriting/runs/motorflow/``.

Usage:
  # Local fast verification (<10s on CPU or local GPU):
  python scripts/train_motorflow_colab.py --smoke

  # Colab A100 full two-stage training:
  python scripts/train_motorflow_colab.py \
      --preset full --stage all \
      --data-root /content/openwriting \
      --output-dir /content/openwriting/runs/motorflow \
      --stage1-steps 3000 --stage2-steps 8000 \
      --grad-accum 4 --grad-checkpointing --auto-resume
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.optim import AdamW

# Ensure repository root is importable when invoked as a standalone script
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.contracts.validation import validate
from openwriting.models.motorflow import (
    MotorFlowConfig,
    MotorFlowModel,
    MotorFlowTrainConfig,
    VRAMProfiler,
)
from openwriting.models.motorflow.colab_data import (
    ManifestTrainingCorpus,
    build_smoke_manifest_corpus,
)
from openwriting.models.motorflow.train import (
    build_cosine_scheduler,
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)

DEFAULT_OUTPUT_DIR = Path("/content/openwriting/runs/motorflow")
DEFAULT_DATA_ROOT = Path("/content/openwriting")


@dataclass
class MotorFlowColabArgs:
    preset: str = "full"
    stage: str = "all"  # "vae", "flow", "joint", or "all" (Stage 1 -> Stage 2)
    data_root: str = str(DEFAULT_DATA_ROOT)
    manifest_dir: Optional[str] = None
    train_manifest: Optional[str] = None
    val_manifest: Optional[str] = None
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    stage1_steps: int = 2000
    stage2_steps: int = 6000
    warmup_steps: int = 200
    lr: float = 2e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    grad_accum: int = 4
    cfg_drop_prob: float = 0.1
    content_reg_weight: float = 0.15
    style_reg_weight: float = 0.15
    grad_checkpointing: bool = True
    use_bf16: bool = True
    vram_limit_gb: float = 36.0
    max_train_samples: int = 8000
    max_val_samples: int = 400
    max_segments: int = 192
    mixed_doc_ratio: float = 0.15
    eval_every_steps: int = 500
    eval_samples: int = 4
    save_every_steps: int = 500
    save_every_minutes: float = 15.0
    resume: Optional[str] = None
    auto_resume: bool = False
    seed: int = 42
    smoke: bool = False


def _save_colab_checkpoint(
    path: Path,
    *,
    model: MotorFlowModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    stage: str,
    step: int,
    global_step: int,
    gpu_hours: float,
    args_dict: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "route": "motorflow",
        "preset": model.config.preset,
        "stage": stage,
        "step": int(step),
        "global_step": int(global_step),
        "gpu_hours": float(gpu_hours),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "train_config": args_dict,
        "rng_state": capture_rng_state(),
        "metrics": metrics,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def _load_colab_checkpoint(
    path: Path,
    *,
    model: MotorFlowModel,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    map_location: str | torch.device = "cpu",
    restore_rng: bool = True,
) -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    if restore_rng and "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])
    return ckpt


@torch.no_grad()
def evaluate_motorflow_ode(
    model: MotorFlowModel,
    corpus: ManifestTrainingCorpus,
    *,
    device: torch.device,
    num_samples: int = 4,
    ode_steps_list: Tuple[int, ...] = (4, 8),
    seed: int = 42,
) -> Dict[str, float]:
    """Run 4-8 step ODE validation sampling and verify all 9 Contract v1.0 invariants."""
    was_training = model.training
    model.eval()
    val_items = corpus.iter_val(max_items=num_samples, device=device)

    metrics: Dict[str, float] = {}
    max_anchor_err = 0.0
    total_mse = 0.0
    n_vae_eval = 0

    try:
        # Measure MotorVAE validation reconstruction loss on measured channels
        for idx, (graph, motor_ir, writer) in enumerate(val_items):
            vae_res = model.compute_training_loss(graph, motor_ir, writer, stage="vae")
            total_mse += float(vae_res["loss_geom"].item())
            n_vae_eval += 1

        metrics["val_vae_geom_mse"] = total_mse / max(n_vae_eval, 1)

        # Evaluate 4-step & 8-step ODE sampling
        for steps in ode_steps_list:
            passed = 0
            t0 = time.perf_counter()
            for idx, (graph, _, writer) in enumerate(val_items):
                ir_gen = model.generate(
                    graph,
                    writer,
                    seed=seed + idx,
                    steps=steps,
                    solver="heun",
                    cfg_scale=1.25,
                )
                rep = validate(graph, ir_gen)
                if rep.passed:
                    passed += 1
                err = float(rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0)
                max_anchor_err = max(max_anchor_err, err)
            dt = time.perf_counter() - t0
            metrics[f"val_ode_{steps}step_pass_rate"] = passed / max(len(val_items), 1)
            metrics[f"val_ode_{steps}step_ms"] = (dt / max(len(val_items), 1)) * 1000.0

        metrics["val_max_anchor_err_ticks"] = max_anchor_err
    finally:
        if was_training:
            model.train()

    return metrics


def _set_stage_trainability(model: MotorFlowModel, stage: str) -> List[torch.nn.Parameter]:
    """Select trainable parameters per stage (Stage 1: MotorVAE; Stage 2: FlowDiT+encoders)."""
    if stage == "vae":
        for p in model.parameters():
            p.requires_grad = False
        for p in model.motor_vae.parameters():
            p.requires_grad = True
    elif stage == "flow":
        for p in model.parameters():
            p.requires_grad = True
        for p in model.motor_vae.parameters():
            p.requires_grad = False
    else:  # joint
        for p in model.parameters():
            p.requires_grad = True
    return [p for p in model.parameters() if p.requires_grad]


def _run_stage(
    *,
    model: MotorFlowModel,
    corpus: ManifestTrainingCorpus,
    stage: str,
    total_steps: int,
    cfg: MotorFlowColabArgs,
    device: torch.device,
    output_dir: Path,
    log_path: Path,
    resume_ckpt: Optional[Dict[str, Any]],
    global_step_offset: int,
    prior_gpu_hours: float,
) -> Dict[str, Any]:
    trainable = _set_stage_trainability(model, stage)
    model.train()
    model.set_gradient_checkpointing(cfg.grad_checkpointing)
    model.flow_dit.config.cfg_drop_prob = cfg.cfg_drop_prob
    model.motor_vae.config.content_reg_weight = cfg.content_reg_weight
    model.motor_vae.config.style_reg_weight = cfg.style_reg_weight

    optimizer = AdamW(
        trainable,
        lr=cfg.lr,
        betas=(0.9, 0.95),
        weight_decay=cfg.weight_decay,
    )
    warmup = min(cfg.warmup_steps, max(1, total_steps // 10))
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=warmup,
        total_steps=total_steps,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    start_step = 0
    if resume_ckpt is not None and resume_ckpt.get("stage") == stage:
        if "optimizer_state_dict" in resume_ckpt:
            optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in resume_ckpt:
            scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
        if "rng_state" in resume_ckpt:
            restore_rng_state(resume_ckpt["rng_state"])
        start_step = int(resume_ckpt.get("step", 0))

    profiler = VRAMProfiler(device)
    use_bf16 = bool(
        cfg.use_bf16
        and device.type == "cuda"
        and torch.cuda.is_available()
        and torch.cuda.is_bf16_supported()
    )
    vram_limit_mb = cfg.vram_limit_gb * 1024.0
    grad_accum = max(1, int(cfg.grad_accum))

    t_stage_start = time.perf_counter()
    last_save_wall = t_stage_start
    best_loss = float("inf")
    history: List[Dict[str, Any]] = []
    last_val: Dict[str, float] = {}
    samples_seen = 0

    for step in range(start_step, total_steps):
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_vae = 0.0
        accum_flow = 0.0
        accum_content_reg = 0.0
        accum_style_reg = 0.0

        for micro in range(grad_accum):
            sample_idx = (global_step_offset + step) * grad_accum + micro
            graph, motor_ir, writer = corpus.sample_train(sample_idx, device=device)
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    losses = model.compute_training_loss(
                        graph, motor_ir, writer, stage=stage
                    )
            else:
                losses = model.compute_training_loss(
                    graph, motor_ir, writer, stage=stage
                )

            scaled_loss = losses["loss"] / float(grad_accum)
            scaled_loss.backward()

            accum_loss += float(losses["loss"].detach().item()) / float(grad_accum)
            accum_vae += float(losses["loss_vae"].item()) / float(grad_accum)
            accum_flow += float(losses["loss_flow"].item()) / float(grad_accum)
            accum_content_reg += float(losses["loss_content_reg"].item()) / float(grad_accum)
            accum_style_reg += float(losses["loss_style_reg"].item()) / float(grad_accum)
            samples_seen += 1

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip).item()
        )
        optimizer.step()
        scheduler.step()

        elapsed_sec = max(time.perf_counter() - t_stage_start, 1e-6)
        steps_done = step - start_step + 1
        steps_per_sec = steps_done / elapsed_sec
        samples_per_sec = samples_seen / elapsed_sec
        gpu_hours = prior_gpu_hours + elapsed_sec / 3600.0
        vram = profiler.snapshot()

        if vram["peak_allocated_mb"] > vram_limit_mb:
            raise RuntimeError(
                f"MotorFlow peak VRAM {vram['peak_allocated_mb']:.1f} MB exceeded "
                f"limit {vram_limit_mb:.1f} MB ({cfg.vram_limit_gb} GB)"
            )

        rec: Dict[str, Any] = {
            "route": "motorflow",
            "stage": stage,
            "step": step + 1,
            "global_step": global_step_offset + step + 1,
            "loss": accum_loss,
            "loss_vae": accum_vae,
            "loss_flow": accum_flow,
            "loss_content_reg": accum_content_reg,
            "loss_style_reg": accum_style_reg,
            "lr": float(scheduler.get_last_lr()[0]),
            "grad_norm": grad_norm,
            "steps_per_sec": steps_per_sec,
            "samples_per_sec": samples_per_sec,
            "gpu_hours": gpu_hours,
            "peak_vram_mb": vram["peak_allocated_mb"],
        }

        if cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0:
            last_val = evaluate_motorflow_ode(
                model,
                corpus,
                device=device,
                num_samples=cfg.eval_samples,
                ode_steps_list=(4, 8),
                seed=cfg.seed + step,
            )
            rec.update(last_val)

        history.append(rec)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")

        now_wall = time.perf_counter()
        time_due = (
            cfg.save_every_minutes > 0.0
            and (now_wall - last_save_wall) >= cfg.save_every_minutes * 60.0
        )
        step_due = cfg.save_every_steps > 0 and (step + 1) % cfg.save_every_steps == 0
        if step_due or time_due:
            _save_colab_checkpoint(
                output_dir / "motorflow_latest.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                stage=stage,
                step=step + 1,
                global_step=global_step_offset + step + 1,
                gpu_hours=gpu_hours,
                args_dict=asdict(cfg),
                metrics=rec,
            )
            last_save_wall = now_wall

        if accum_loss < best_loss:
            best_loss = accum_loss
            if (step_due or (cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0)) and (
                stage in ("flow", "joint") or cfg.stage == stage
            ):
                _save_colab_checkpoint(
                    output_dir / "motorflow_best.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    stage=stage,
                    step=step + 1,
                    global_step=global_step_offset + step + 1,
                    gpu_hours=gpu_hours,
                    args_dict=asdict(cfg),
                    metrics=rec,
                )

    # Final validation & stage checkpoint
    if not last_val:
        last_val = evaluate_motorflow_ode(
            model,
            corpus,
            device=device,
            num_samples=cfg.eval_samples,
            ode_steps_list=(4, 8),
            seed=cfg.seed + 777,
        )

    elapsed_sec = max(time.perf_counter() - t_stage_start, 1e-6)
    steps_done = max(total_steps - start_step, 1)
    gpu_hours = prior_gpu_hours + elapsed_sec / 3600.0
    vram = profiler.snapshot()

    stage_summary = {
        "stage": stage,
        "final_step": total_steps,
        "global_step": global_step_offset + total_steps,
        "final_loss": history[-1]["loss"] if history else best_loss,
        "final_loss_content_reg": history[-1]["loss_content_reg"] if history else 0.0,
        "final_loss_style_reg": history[-1]["loss_style_reg"] if history else 0.0,
        "best_loss": best_loss,
        "steps_per_sec": steps_done / elapsed_sec,
        "samples_per_sec": samples_seen / elapsed_sec,
        "elapsed_sec": elapsed_sec,
        "gpu_hours": gpu_hours,
        "peak_vram_mb": vram["peak_allocated_mb"],
        "use_bf16": use_bf16,
        **last_val,
    }

    ckpt_stage = output_dir / f"motorflow_stage_{stage}.pt"
    _save_colab_checkpoint(
        ckpt_stage,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        stage=stage,
        step=total_steps,
        global_step=global_step_offset + total_steps,
        gpu_hours=gpu_hours,
        args_dict=asdict(cfg),
        metrics=stage_summary,
    )
    _save_colab_checkpoint(
        output_dir / "motorflow_latest.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        stage=stage,
        step=total_steps,
        global_step=global_step_offset + total_steps,
        gpu_hours=gpu_hours,
        args_dict=asdict(cfg),
        metrics=stage_summary,
    )
    best_path = output_dir / "motorflow_best.pt"
    if stage in ("flow", "joint") or cfg.stage == stage or not best_path.exists():
        if not best_path.exists() or stage_summary["final_loss"] <= best_loss + 1e-6:
            _save_colab_checkpoint(
                best_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                stage=stage,
                step=total_steps,
                global_step=global_step_offset + total_steps,
                gpu_hours=gpu_hours,
                args_dict=asdict(cfg),
                metrics=stage_summary,
            )
    return stage_summary


def run_motorflow_colab(cfg: MotorFlowColabArgs) -> Dict[str, Any]:
    """Execute full or smoke MotorFlow training with resumable checkpointing."""
    seed_everything(cfg.seed)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    tmp_ctx = None
    if cfg.smoke:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ow_motorflow_smoke_")
        smoke_root = Path(tmp_ctx.name)
        output_dir = smoke_root / "runs" / "motorflow"
        corpus = build_smoke_manifest_corpus(smoke_root / "data", num_train=4, num_val=2, seed=cfg.seed)
        cfg.preset = "tiny"
        cfg.stage1_steps = min(cfg.stage1_steps, 2)
        cfg.stage2_steps = min(cfg.stage2_steps, 2)
        cfg.warmup_steps = 1
        cfg.grad_accum = 2
        cfg.eval_every_steps = 2
        cfg.eval_samples = 2
        cfg.save_every_steps = 2
    else:
        output_dir = Path(cfg.output_dir)
        corpus = ManifestTrainingCorpus.from_manifests_or_raw(
            data_root=cfg.data_root,
            manifest_dir=cfg.manifest_dir,
            train_manifest=cfg.train_manifest,
            val_manifest=cfg.val_manifest,
            max_train_samples=cfg.max_train_samples,
            max_val_samples=cfg.max_val_samples,
            max_segments=cfg.max_segments,
            mixed_doc_ratio=cfg.mixed_doc_ratio,
            seed=cfg.seed,
        )

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        log_path = output_dir / "train_log.jsonl"

        model = MotorFlowModel.from_preset(cfg.preset).to(device)
        param_counts = model.count_parameters()

        # Resolve optional resume checkpoint
        resume_ckpt: Optional[Dict[str, Any]] = None
        resume_path: Optional[Path] = None
        if cfg.resume:
            resume_path = Path(cfg.resume)
        elif cfg.auto_resume and (output_dir / "motorflow_latest.pt").exists():
            resume_path = output_dir / "motorflow_latest.pt"

        if resume_path is not None and resume_path.exists():
            resume_ckpt = _load_colab_checkpoint(
                resume_path, model=model, map_location=device, restore_rng=True
            )

        stages_to_run: List[Tuple[str, int]]
        if cfg.stage == "all":
            stages_to_run = [("vae", cfg.stage1_steps), ("flow", cfg.stage2_steps)]
        elif cfg.stage == "vae":
            stages_to_run = [("vae", cfg.stage1_steps)]
        elif cfg.stage == "flow":
            stages_to_run = [("flow", cfg.stage2_steps)]
        elif cfg.stage == "joint":
            stages_to_run = [("joint", cfg.stage2_steps)]
        else:
            raise ValueError(f"Unsupported stage: {cfg.stage!r}")

        stage_results: Dict[str, Any] = {}
        global_step_offset = 0
        gpu_hours = float(resume_ckpt.get("gpu_hours", 0.0)) if resume_ckpt else 0.0
        resume_stage = resume_ckpt.get("stage") if resume_ckpt else None
        skip_prior_stage = False

        if resume_stage == "flow" and cfg.stage == "all":
            skip_prior_stage = True
            global_step_offset = cfg.stage1_steps

        for st_name, st_steps in stages_to_run:
            if skip_prior_stage and st_name == "vae":
                continue
            res = _run_stage(
                model=model,
                corpus=corpus,
                stage=st_name,
                total_steps=st_steps,
                cfg=cfg,
                device=device,
                output_dir=output_dir,
                log_path=log_path,
                resume_ckpt=resume_ckpt if resume_stage == st_name else None,
                global_step_offset=global_step_offset,
                prior_gpu_hours=gpu_hours,
            )
            stage_results[st_name] = res
            global_step_offset += st_steps
            gpu_hours = float(res["gpu_hours"])

        # Smoke test explicit resume verification
        resume_verified = False
        if cfg.smoke:
            ckpt_file = output_dir / "motorflow_latest.pt"
            assert (output_dir / "motorflow_best.pt").exists(), "Missing motorflow_best.pt!"
            fresh = MotorFlowModel.from_preset(cfg.preset).to(device)
            _load_colab_checkpoint(ckpt_file, model=fresh, map_location=device, restore_rng=False)
            for p1, p2 in zip(model.parameters(), fresh.parameters()):
                assert torch.allclose(p1, p2), "Smoke resume weight mismatch!"
            resume_verified = True

        summary = {
            "route": "motorflow",
            "preset": cfg.preset,
            "device": str(device),
            "smoke": cfg.smoke,
            "parameters": param_counts,
            "corpus": corpus.summary(),
            "stages": stage_results,
            "total_gpu_hours": gpu_hours,
            "peak_vram_mb": max(
                (float(r.get("peak_vram_mb", 0.0)) for r in stage_results.values()),
                default=0.0,
            ),
            "vram_limit_gb": cfg.vram_limit_gb,
            "resume_verified": resume_verified,
            "checkpoint_path": str(output_dir / "motorflow_latest.pt"),
            "best_checkpoint_path": str(output_dir / "motorflow_best.pt"),
        }
        (output_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Optional[List[str]] = None) -> MotorFlowColabArgs:
    p = argparse.ArgumentParser(description="Colab A100 BF16 trainer for Route A (MotorFlow)")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--stage", choices=("vae", "flow", "joint", "all"), default="all")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--manifest-dir", type=str, default=None)
    p.add_argument("--train-manifest", type=str, default=None)
    p.add_argument("--val-manifest", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--stage1-steps", type=int, default=2000)
    p.add_argument("--stage2-steps", type=int, default=6000)
    p.add_argument("--warmup-steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--cfg-drop-prob", type=float, default=0.1)
    p.add_argument("--content-reg-weight", type=float, default=0.15)
    p.add_argument("--style-reg-weight", type=float, default=0.15)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false", default=True)
    p.add_argument("--vram-limit-gb", type=float, default=36.0)
    p.add_argument("--max-train-samples", type=int, default=8000)
    p.add_argument("--max-val-samples", type=int, default=400)
    p.add_argument("--max-segments", type=int, default=192)
    p.add_argument("--mixed-doc-ratio", type=float, default=0.15)
    p.add_argument("--eval-every-steps", type=int, default=500)
    p.add_argument("--eval-samples", type=int, default=4)
    p.add_argument("--save-every-steps", type=int, default=500)
    p.add_argument("--save-every-minutes", type=float, default=15.0)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--auto-resume", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", default=False)
    ns = p.parse_args(argv)
    return MotorFlowColabArgs(**vars(ns))


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_args(argv)
    summary = run_motorflow_colab(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
