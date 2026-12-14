#!/usr/bin/env python3
"""Colab A100 BF16 real-data training script for Route B — MotorCode (123.56M).

Pipeline:
1. Extracts ground-truth discrete executable MotorCode program tokens +
   Residual-FSQ gesture codes + continuous parameter targets (strictly masked by
   ``Observation == MEASURED``) from real CASIA-OLHWDB + MathWriting writer-disjoint
   manifests (``openwriting.data.manifests``).
2. Optional R-FSQ gesture codec warmup followed by BF16 teacher-forcing
   ``ProgramLM`` (16L, d=704, 11H, context 2048-4096) training with AdamW
   (lr=3e-4), cosine schedule, activation checkpointing + gradient accumulation
   (enforcing peak VRAM <= 36 GB).
3. Periodic free-running grammar-masked validation tracking >=99.95% syntactic
   validity, 9/9 Contract v1.0 execution fidelity, R-FSQ reconstruction MSE,
   throughput (steps/s, samples/s, GPU-hours, VRAM), and 15-minute atomic
   resumable checkpointing to ``/content/openwriting/runs/motorcode/``.

Usage:
  # Local fast verification (<10s on CPU or local GPU):
  python scripts/train_motorcode_colab.py --smoke

  # Colab A100 full training:
  python scripts/train_motorcode_colab.py \
      --preset full \
      --data-root /content/openwriting \
      --output-dir /content/openwriting/runs/motorcode \
      --total-steps 8000 --rfsq-warmup-steps 500 \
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
from typing import Any, Dict, List, Optional

import torch
from torch.optim import AdamW

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.contracts.validation import validate
from openwriting.models.motorcode import (
    MotorCodeModel,
    compile_motor_ir_to_program,
    validate_program_ops,
)
from openwriting.models.motorflow.colab_data import (
    ManifestTrainingCorpus,
    build_smoke_manifest_corpus,
)
from openwriting.models.motorflow.train import (
    VRAMProfiler,
    build_cosine_scheduler,
    capture_rng_state,
    restore_rng_state,
    seed_everything,
)

DEFAULT_OUTPUT_DIR = Path("/content/openwriting/runs/motorcode")
DEFAULT_DATA_ROOT = Path("/content/openwriting")


@dataclass
class MotorCodeColabArgs:
    preset: str = "full"
    data_root: str = str(DEFAULT_DATA_ROOT)
    manifest_dir: Optional[str] = None
    train_manifest: Optional[str] = None
    val_manifest: Optional[str] = None
    output_dir: str = str(DEFAULT_OUTPUT_DIR)
    rfsq_warmup_steps: int = 400
    total_steps: int = 8000
    warmup_steps: int = 300
    lr: float = 3e-4
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    grad_accum: int = 4
    rfsq_weight: float = 0.25
    max_seq_steps: int = 512
    grad_checkpointing: bool = True
    use_bf16: bool = True
    vram_limit_gb: float = 36.0
    max_train_samples: int = 8000
    max_val_samples: int = 400
    max_segments: int = 192
    mixed_doc_ratio: float = 0.15
    eval_every_steps: int = 500
    eval_rollouts: int = 8
    save_every_steps: int = 500
    save_every_minutes: float = 15.0
    resume: Optional[str] = None
    auto_resume: bool = False
    seed: int = 42
    smoke: bool = False


def _save_colab_checkpoint(
    path: Path,
    *,
    model: MotorCodeModel,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    phase: str,
    step: int,
    gpu_hours: float,
    args_dict: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "route": "motorcode",
        "preset": model.config.preset,
        "phase": phase,
        "step": int(step),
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
    model: MotorCodeModel,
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
def evaluate_motorcode_free_running(
    model: MotorCodeModel,
    corpus: ManifestTrainingCorpus,
    *,
    device: torch.device,
    num_rollouts: int = 8,
    max_decode_steps: int = 160,
    use_cache: bool = True,
    seed: int = 42,
) -> Dict[str, float]:
    """Evaluate free-running grammar-masked decoding validity & execution fidelity."""
    was_training = model.training
    model.eval()
    val_items = corpus.iter_val(max_items=num_rollouts, device=device)

    grammar_ok = 0
    contract_ok = 0
    realization_sum = 0.0
    max_anchor_err = 0.0
    rfsq_mse_sum = 0.0
    prog_len_sum = 0
    t0 = time.perf_counter()

    try:
        for idx in range(num_rollouts):
            graph, gt_ir, writer = val_items[idx % len(val_items)]
            run_seed = seed + idx

            # 1. Measure R-FSQ gesture reconstruction fidelity on real trajectory
            compiled = compile_motor_ir_to_program(
                graph=graph,
                motor_ir=gt_ir,
                rfsq_codec=model.rfsq,
                max_steps=min(max_decode_steps, model.config.program_lm.context_len),
            )
            rfsq_out = model.rfsq(compiled["canon_beziers"])
            rfsq_mse_sum += float(rfsq_out["loss"].item())

            # 2. Grammar-masked free-running rollout (KV-cached by default) & execution
            program, info = model.decode_program(
                graph,
                writer,
                seed=run_seed,
                max_steps=max_decode_steps,
                use_cache=use_cache,
            )
            ok_gram, _ = validate_program_ops(program.ops, min_glyphs=1)
            if info["is_valid"] and ok_gram:
                grammar_ok += 1
            prog_len_sum += len(program.ops)

            ir_exec = model.executor.execute(
                program,
                graph,
                model.rfsq,
                seed=run_seed,
                preset=model.config.preset,
            )
            rep = validate(graph, ir_exec)
            if rep.passed:
                contract_ok += 1
            realization_sum += float(rep.metrics.get("realization_rate", 1.0) or 1.0)
            err = float(rep.metrics.get("max_plot_anchor_error_ticks", 0.0) or 0.0)
            max_anchor_err = max(max_anchor_err, err)
    finally:
        if was_training:
            model.train()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = max(num_rollouts, 1)
    return {
        "val_rollouts": float(num_rollouts),
        "val_grammar_valid_rate": float(grammar_ok) / float(n),
        "val_contract_pass_rate": float(contract_ok) / float(n),
        "val_node_realization_rate": realization_sum / float(n),
        "val_max_anchor_err_ticks": max_anchor_err,
        "val_rfsq_recon_mse": rfsq_mse_sum / float(n),
        "val_mean_program_len": float(prog_len_sum) / float(n),
        "val_decode_ms_per_doc": elapsed_ms / float(n),
    }


def run_motorcode_colab(cfg: MotorCodeColabArgs) -> Dict[str, Any]:
    """Execute full or smoke MotorCode training with grammar-masked validation & resume."""
    seed_everything(cfg.seed)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    tmp_ctx = None
    if cfg.smoke:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="ow_motorcode_smoke_")
        smoke_root = Path(tmp_ctx.name)
        output_dir = smoke_root / "runs" / "motorcode"
        corpus = build_smoke_manifest_corpus(smoke_root / "data", num_train=4, num_val=2, seed=cfg.seed)
        cfg.preset = "tiny"
        cfg.rfsq_warmup_steps = min(cfg.rfsq_warmup_steps, 2)
        cfg.total_steps = min(cfg.total_steps, 3)
        cfg.warmup_steps = 1
        cfg.grad_accum = 2
        cfg.max_seq_steps = 128
        cfg.eval_every_steps = 3
        cfg.eval_rollouts = 4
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

        model = MotorCodeModel.from_preset(cfg.preset).to(device)
        model.set_gradient_checkpointing(cfg.grad_checkpointing)
        param_counts = model.count_parameters()

        profiler = VRAMProfiler(device)
        use_bf16 = bool(
            cfg.use_bf16
            and device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        vram_limit_mb = cfg.vram_limit_gb * 1024.0
        grad_accum = max(1, int(cfg.grad_accum))

        # Check optional resume checkpoint
        resume_path: Optional[Path] = None
        if cfg.resume:
            resume_path = Path(cfg.resume)
        elif cfg.auto_resume and (output_dir / "motorcode_latest.pt").exists():
            resume_path = output_dir / "motorcode_latest.pt"

        # ------------------------------------------------------------------
        # Phase 1: Optional R-FSQ Gesture Codebook Warmup on Real Strokes
        # ------------------------------------------------------------------
        rfsq_warmup_loss = 0.0
        t_start = time.perf_counter()
        if cfg.rfsq_warmup_steps > 0 and resume_path is None:
            rfsq_opt = AdamW(model.rfsq.parameters(), lr=1e-3, weight_decay=1e-4)
            model.rfsq.train()
            for w_step in range(cfg.rfsq_warmup_steps):
                graph, motor_ir, _ = corpus.sample_train(w_step, device=device)
                compiled = compile_motor_ir_to_program(
                    graph,
                    motor_ir,
                    model.rfsq,
                    max_steps=min(cfg.max_seq_steps, model.config.program_lm.context_len),
                )
                rfsq_opt.zero_grad(set_to_none=True)
                out = model.rfsq(compiled["canon_beziers"])
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.rfsq.parameters(), cfg.grad_clip)
                rfsq_opt.step()
                rfsq_warmup_loss = float(out["loss"].detach().item())

        # ------------------------------------------------------------------
        # Phase 2: Joint Teacher-Forcing ProgramLM + R-FSQ BF16 Training
        # ------------------------------------------------------------------
        optimizer = AdamW(
            model.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            weight_decay=cfg.weight_decay,
        )
        warmup = min(cfg.warmup_steps, max(1, cfg.total_steps // 10))
        scheduler = build_cosine_scheduler(
            optimizer,
            warmup_steps=warmup,
            total_steps=cfg.total_steps,
            min_lr_ratio=cfg.min_lr_ratio,
        )

        start_step = 0
        prior_gpu_hours = 0.0
        if resume_path is not None and resume_path.exists():
            ckpt = _load_colab_checkpoint(
                resume_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                map_location=device,
                restore_rng=True,
            )
            start_step = int(ckpt.get("step", 0))
            prior_gpu_hours = float(ckpt.get("gpu_hours", 0.0))

        model.train()
        t_train_start = time.perf_counter()
        last_save_wall = t_train_start
        history: List[Dict[str, Any]] = []
        last_val: Dict[str, float] = {}
        samples_seen = 0
        best_loss = float("inf")

        for step in range(start_step, cfg.total_steps):
            optimizer.zero_grad(set_to_none=True)
            accum_loss = 0.0
            accum_op = 0.0
            accum_rfsq = 0.0
            accum_cont = 0.0

            for micro in range(grad_accum):
                sample_idx = step * grad_accum + micro
                graph, motor_ir, writer = corpus.sample_train(sample_idx, device=device)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        losses = model.compute_training_loss(
                            graph,
                            motor_ir,
                            writer,
                            rfsq_weight=cfg.rfsq_weight,
                            max_steps=cfg.max_seq_steps,
                        )
                else:
                    losses = model.compute_training_loss(
                        graph,
                        motor_ir,
                        writer,
                        rfsq_weight=cfg.rfsq_weight,
                        max_steps=cfg.max_seq_steps,
                    )

                (losses["loss"] / float(grad_accum)).backward()
                accum_loss += float(losses["loss"].detach().item()) / float(grad_accum)
                accum_op += float(losses["loss_op"].item()) / float(grad_accum)
                accum_rfsq += float(losses["loss_rfsq_tok"].item()) / float(grad_accum)
                accum_cont += float(losses["loss_cont"].item()) / float(grad_accum)
                samples_seen += 1

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
            )
            optimizer.step()
            scheduler.step()

            elapsed_sec = max(time.perf_counter() - t_train_start, 1e-6)
            steps_done = step - start_step + 1
            steps_per_sec = steps_done / elapsed_sec
            samples_per_sec = samples_seen / elapsed_sec
            gpu_hours = prior_gpu_hours + (time.perf_counter() - t_start) / 3600.0
            vram = profiler.snapshot()

            if vram["peak_allocated_mb"] > vram_limit_mb:
                raise RuntimeError(
                    f"MotorCode peak VRAM {vram['peak_allocated_mb']:.1f} MB exceeded "
                    f"limit {vram_limit_mb:.1f} MB ({cfg.vram_limit_gb} GB)"
                )

            rec: Dict[str, Any] = {
                "route": "motorcode",
                "step": step + 1,
                "loss": accum_loss,
                "loss_op": accum_op,
                "loss_rfsq_tok": accum_rfsq,
                "loss_cont": accum_cont,
                "lr": float(scheduler.get_last_lr()[0]),
                "grad_norm": grad_norm,
                "steps_per_sec": steps_per_sec,
                "samples_per_sec": samples_per_sec,
                "gpu_hours": gpu_hours,
                "peak_vram_mb": vram["peak_allocated_mb"],
            }

            if cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0:
                last_val = evaluate_motorcode_free_running(
                    model,
                    corpus,
                    device=device,
                    num_rollouts=cfg.eval_rollouts,
                    max_decode_steps=min(160, cfg.max_seq_steps),
                    seed=cfg.seed + step * 10,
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
                    output_dir / "motorcode_latest.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    phase="program_lm",
                    step=step + 1,
                    gpu_hours=gpu_hours,
                    args_dict=asdict(cfg),
                    metrics=rec,
                )
                last_save_wall = now_wall

            if accum_loss < best_loss:
                best_loss = accum_loss
                if step_due or (cfg.eval_every_steps > 0 and (step + 1) % cfg.eval_every_steps == 0):
                    _save_colab_checkpoint(
                        output_dir / "motorcode_best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        phase="program_lm",
                        step=step + 1,
                        gpu_hours=gpu_hours,
                        args_dict=asdict(cfg),
                        metrics=rec,
                    )

        if not last_val:
            last_val = evaluate_motorcode_free_running(
                model,
                corpus,
                device=device,
                num_rollouts=cfg.eval_rollouts,
                max_decode_steps=min(160, cfg.max_seq_steps),
                seed=cfg.seed + 999,
            )

        elapsed_sec = max(time.perf_counter() - t_train_start, 1e-6)
        steps_done = max(cfg.total_steps - start_step, 1)
        gpu_hours = prior_gpu_hours + (time.perf_counter() - t_start) / 3600.0
        vram = profiler.snapshot()

        final_metrics = {
            **last_val,
            "final_loss": history[-1]["loss"] if history else best_loss,
        }
        final_ckpt = _save_colab_checkpoint(
            output_dir / "motorcode_latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            phase="program_lm",
            step=cfg.total_steps,
            gpu_hours=gpu_hours,
            args_dict=asdict(cfg),
            metrics=final_metrics,
        )
        best_ckpt = output_dir / "motorcode_best.pt"
        if not best_ckpt.exists() or final_metrics["final_loss"] <= best_loss + 1e-6:
            _save_colab_checkpoint(
                best_ckpt,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                phase="program_lm",
                step=cfg.total_steps,
                gpu_hours=gpu_hours,
                args_dict=asdict(cfg),
                metrics=final_metrics,
            )

        # Smoke test explicit checkpoint reload verification
        resume_verified = False
        if cfg.smoke:
            assert best_ckpt.exists(), "Missing motorcode_best.pt!"
            fresh = MotorCodeModel.from_preset(cfg.preset).to(device)
            _load_colab_checkpoint(final_ckpt, model=fresh, map_location=device, restore_rng=False)
            for p1, p2 in zip(model.parameters(), fresh.parameters()):
                assert torch.allclose(p1, p2), "Smoke resume weight mismatch!"
            assert last_val.get("val_grammar_valid_rate", 0.0) >= 0.9995
            assert last_val.get("val_contract_pass_rate", 0.0) == 1.0
            resume_verified = True

        summary = {
            "route": "motorcode",
            "preset": cfg.preset,
            "device": str(device),
            "smoke": cfg.smoke,
            "parameters": param_counts,
            "corpus": corpus.summary(),
            "rfsq_warmup_steps": cfg.rfsq_warmup_steps,
            "rfsq_warmup_final_loss": rfsq_warmup_loss,
            "final_step": cfg.total_steps,
            "final_loss": history[-1]["loss"] if history else best_loss,
            "best_loss": best_loss,
            "steps_per_sec": steps_done / elapsed_sec,
            "samples_per_sec": samples_seen / elapsed_sec,
            "elapsed_sec": elapsed_sec,
            "total_gpu_hours": gpu_hours,
            "peak_vram_mb": vram["peak_allocated_mb"],
            "vram_limit_gb": cfg.vram_limit_gb,
            "use_bf16": use_bf16,
            "validation": last_val,
            "resume_verified": resume_verified,
            "checkpoint_path": str(final_ckpt),
            "best_checkpoint_path": str(best_ckpt),
        }
        (output_dir / "train_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def parse_args(argv: Optional[List[str]] = None) -> MotorCodeColabArgs:
    p = argparse.ArgumentParser(description="Colab A100 BF16 trainer for Route B (MotorCode)")
    p.add_argument("--preset", choices=("tiny", "full"), default="full")
    p.add_argument("--data-root", type=str, default=str(DEFAULT_DATA_ROOT))
    p.add_argument("--manifest-dir", type=str, default=None)
    p.add_argument("--train-manifest", type=str, default=None)
    p.add_argument("--val-manifest", type=str, default=None)
    p.add_argument("--output-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    p.add_argument("--rfsq-warmup-steps", type=int, default=400)
    p.add_argument("--total-steps", type=int, default=8000)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--rfsq-weight", type=float, default=0.25)
    p.add_argument("--max-seq-steps", type=int, default=512)
    p.add_argument("--grad-checkpointing", action="store_true", default=True)
    p.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    p.add_argument("--no-bf16", dest="use_bf16", action="store_false", default=True)
    p.add_argument("--vram-limit-gb", type=float, default=36.0)
    p.add_argument("--max-train-samples", type=int, default=8000)
    p.add_argument("--max-val-samples", type=int, default=400)
    p.add_argument("--max-segments", type=int, default=192)
    p.add_argument("--mixed-doc-ratio", type=float, default=0.15)
    p.add_argument("--eval-every-steps", type=int, default=500)
    p.add_argument("--eval-rollouts", type=int, default=8)
    p.add_argument("--save-every-steps", type=int, default=500)
    p.add_argument("--save-every-minutes", type=float, default=15.0)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--auto-resume", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", default=False)
    ns = p.parse_args(argv)
    return MotorCodeColabArgs(**vars(ns))


def main(argv: Optional[List[str]] = None) -> None:
    cfg = parse_args(argv)
    summary = run_motorcode_colab(cfg)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
