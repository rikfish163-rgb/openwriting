#!/usr/bin/env python3
"""OpenWriting Interactive Web Demo & Headless CLI.

Examples:
  # Launch interactive HTML5/Gradio web studio (local or Colab):
  python scripts/demo_web.py --host 127.0.0.1 --port 7860 --checkpoint-dir /content/openwriting/runs

  # Run headless CLI synthesis (saves PNG, optional print PDF, and validation_report.json):
  python scripts/demo_web.py --cli --template full_lab_report --route motorfield \\
      --pen gel --ink-color "#141928" --mode print --dpi 150 --output-dir /tmp/ow_demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from openwriting.app import (
    GenerationRequest,
    OpenWritingService,
    serve_web_app,
)
from openwriting.app.engine import VALID_MODES, VALID_PENS, VALID_ROUTES, VALID_TEMPLATES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenWriting Studio Web UI and Headless CLI")
    parser.add_argument("--cli", action="store_true", help="Run single headless CLI generation instead of starting a web server.")
    parser.add_argument("--host", default="127.0.0.1", help="Web server bind host.")
    parser.add_argument("--port", type=int, default=7860, help="Web server port.")
    parser.add_argument("--backend", choices=("auto", "stdlib", "gradio"), default="auto", help="Web UI backend.")
    parser.add_argument("--share", action="store_true", help="Enable Gradio share link when using Gradio.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Directory holding trained .pt checkpoints (enrollment, motorfield, motorhybrid, motorflow, motorcode, verifier).")
    parser.add_argument("--stroke-bank", type=str, default=None, help="Optional explicit path to stroke_bank_real.npz (auto-discovered from --checkpoint-dir if omitted).")
    parser.add_argument("--hybrid-ckpt", type=str, default=None, help="Optional explicit path to MotorHybrid checkpoint (hybrid_best.pt).")
    parser.add_argument("--preset", choices=("tiny", "full"), default="tiny", help="Fallback model preset when checkpoints absent.")
    parser.add_argument("--device", default="cpu", help="Torch execution device (cpu / cuda).")

    # Generation parameters (for --cli)
    parser.add_argument("--template", default="full_lab_report", help=f"One of {VALID_TEMPLATES} or a path to a PDF/PNG template.")
    parser.add_argument("--reference", type=str, default=None, help="Optional path to casual handwriting reference photo.")
    parser.add_argument("--title", type=str, default=None, help="Optional title override.")
    parser.add_argument("--prose", type=str, default=None, help="Optional Chinese prose text (newline-separated paragraphs).")
    parser.add_argument("--formula", type=str, default=None, help="Optional display LaTeX formula override.")
    parser.add_argument("--table-csv", type=str, default=None, help="Optional path to CSV file or inline CSV string.")
    parser.add_argument("--plot-points", type=str, default=None, help="Optional path to plot points file or inline 'x,y[,err]' text.")
    parser.add_argument("--route", choices=VALID_ROUTES, default="motorfield", help="Generative model route (motorfield, motorhybrid, motorflow, motorcode).")
    parser.add_argument("--ode-steps", type=int, default=4, help="Rectified-flow ODE steps for motorhybrid/motorflow.")
    parser.add_argument("--residual-scale", type=float, default=1.0, help="Bounded residual flow scale for motorhybrid.")
    parser.add_argument("--cfg-scale", type=float, default=1.5, help="Classifier-free guidance scale for motorhybrid.")
    parser.add_argument("--pen", choices=VALID_PENS, default="gel", help="Physical pen type.")
    parser.add_argument("--ink-color", default="#141928", help="Hex ('#141928') or 'r,g,b' or named ink color.")
    parser.add_argument("--baseline-wobble", type=float, default=0.25, help="Baseline wobble imperfection strength [0..1].")
    parser.add_argument("--cell-squeeze", type=float, default=0.20, help="Table cell squeeze strength [0..1].")
    parser.add_argument("--cross-out-prob", type=float, default=0.0, help="Explicit cross-out correction probability [0..1].")
    parser.add_argument("--casualness", type=float, default=1.0, help="Human casualness dial [0.0..1.8] for motorfield/motorhybrid.")
    parser.add_argument("--adapt", action="store_true", help="Enable constrained latent test-time adaptation.")
    parser.add_argument("--adapt-budget", type=float, default=15.0, help="Latent adaptation time budget in seconds.")
    parser.add_argument("--adapt-seconds", type=float, default=None, help="Alias for --adapt --adapt-budget <seconds>.")
    parser.add_argument("--mode", choices=VALID_MODES, default="print", help="Output rendering mode.")
    parser.add_argument("--dpi", type=int, default=150, help="Output DPI (72..600).")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--output-dir", type=str, default="/tmp/openwriting_web_cli", help="Directory for --cli outputs.")
    return parser


def _maybe_read_text(value: str | None) -> str | None:
    if value is None:
        return None
    p = Path(value)
    if p.is_file():
        return p.read_text(encoding="utf-8")
    return value


def run_cli(args: argparse.Namespace) -> dict[str, object]:
    service = OpenWritingService(
        checkpoint_dir=args.checkpoint_dir,
        stroke_bank_path=args.stroke_bank,
        hybrid_ckpt_path=args.hybrid_ckpt,
        preset=args.preset,
        device=args.device,
    )
    template_kind = args.template
    if template_kind == "full_physics":
        template_kind = "full_lab_report"
    template_bytes: bytes | None = None
    template_filename: str | None = None
    if template_kind not in VALID_TEMPLATES:
        tpath = Path(template_kind)
        if not tpath.is_file():
            raise FileNotFoundError(f"Template path does not exist: {tpath}")
        template_bytes = tpath.read_bytes()
        template_filename = tpath.name
        template_kind = "custom"

    ref_bytes: bytes | None = None
    if args.reference:
        rpath = Path(args.reference)
        if not rpath.is_file():
            raise FileNotFoundError(f"Reference image does not exist: {rpath}")
        ref_bytes = rpath.read_bytes()

    req = GenerationRequest(
        template_kind=template_kind,
        title=args.title,
        prose_text=_maybe_read_text(args.prose),
        formulas_text=_maybe_read_text(args.formula),
        table_csv=_maybe_read_text(args.table_csv),
        plot_points_text=_maybe_read_text(args.plot_points),
        template_bytes=template_bytes,
        template_filename=template_filename,
        reference_image_bytes=ref_bytes,
        route=args.route,
        pen_type=args.pen,
        ink_color=args.ink_color,
        baseline_wobble=args.baseline_wobble,
        cell_squeeze=args.cell_squeeze,
        cross_out_prob=args.cross_out_prob,
        casualness=float(args.casualness),
        enable_adapt=bool(args.adapt or (args.adapt_seconds is not None and args.adapt_seconds > 0)),
        adapt_budget_seconds=float(args.adapt_seconds if args.adapt_seconds is not None else args.adapt_budget),
        ode_steps=int(args.ode_steps),
        residual_scale=float(args.residual_scale),
        cfg_scale=float(args.cfg_scale),
        output_mode=args.mode,
        dpi=args.dpi,
        seed=args.seed,
    )
    res = service.generate(req)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.route}_{args.pen}_{args.mode}"
    png_path = out_dir / f"{stem}.png"
    png_path.write_bytes(res.png_bytes)

    pdf_path: Path | None = None
    if res.pdf_bytes is not None:
        pdf_path = out_dir / f"{stem}.pdf"
        pdf_path.write_bytes(res.pdf_bytes)

    report_path = out_dir / f"{stem}_validation.json"
    summary = {
        "png_path": str(png_path),
        "pdf_path": str(pdf_path) if pdf_path else None,
        "validation_passed": res.validation["passed"],
        "metadata": res.metadata,
        "validation": res.validation,
    }
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "png_path": str(png_path),
                "pdf_path": str(pdf_path) if pdf_path else None,
                "report_path": str(report_path),
                "validation_passed": res.validation["passed"],
                "elapsed_ms": res.metadata["elapsed_ms"],
                "num_nodes": res.metadata["num_nodes"],
                "num_segments": res.metadata["num_segments"],
            },
            ensure_ascii=False,
        )
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cli:
        run_cli(args)
        return 0
    service = OpenWritingService(
        checkpoint_dir=args.checkpoint_dir,
        stroke_bank_path=args.stroke_bank,
        hybrid_ckpt_path=args.hybrid_ckpt,
        preset=args.preset,
        device=args.device,
    )
    serve_web_app(
        service,
        host=args.host,
        port=args.port,
        backend=args.backend,
        share=args.share,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
