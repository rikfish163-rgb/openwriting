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
    build_sample_reference_photo,
    serve_web_app,
)
from openwriting.app.engine import (
    VALID_INKFLOW_MODES,
    VALID_MODES,
    VALID_PENS,
    VALID_ROUTES,
    VALID_TEMPLATES,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="OpenWriting Studio Web UI and Headless CLI")
    parser.add_argument("--cli", action="store_true", help="Run single headless CLI generation instead of starting a web server.")
    parser.add_argument(
        "--assess-only",
        action="store_true",
        help="Assess uploaded reference photo(s) sufficiency & expected similarity, print JSON + Chinese summary, and exit.",
    )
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
    parser.add_argument(
        "--reference",
        action="append",
        default=None,
        help="Optional path to casual handwriting reference photo (repeatable for multi-photo upload).",
    )
    parser.add_argument("--profile", type=str, default=None, help="Optional saved pure-data .owprofile v2 path.")
    parser.add_argument("--title", type=str, default=None, help="Optional title override.")
    parser.add_argument("--prose", type=str, default=None, help="Optional Chinese prose text (newline-separated paragraphs).")
    parser.add_argument("--formula", type=str, default=None, help="Optional display LaTeX formula override.")
    parser.add_argument("--table-csv", type=str, default=None, help="Optional path to CSV file or inline CSV string.")
    parser.add_argument("--plot-points", type=str, default=None, help="Optional path to plot points file or inline 'x,y[,err]' text.")
    parser.add_argument("--route", choices=VALID_ROUTES, default="inkflow_v2", help="Generative model route (inkflow_v2, motorfield, motorhybrid, motorflow, motorcode).")
    parser.add_argument("--inkflow-mode", choices=VALID_INKFLOW_MODES, default="elastic", help="InkFlow v2 style mode: elastic (Stage 3 continuous lines) or neat (Stage 2A neat 行楷).")
    parser.add_argument("--ode-steps", type=int, default=16, help="Rectified-flow ODE steps for inkflow_v2/motorhybrid/motorflow.")
    parser.add_argument("--residual-scale", type=float, default=1.0, help="Bounded residual flow scale for motorhybrid.")
    parser.add_argument("--cfg-scale", type=float, default=None, help="Classifier-free style guidance scale (auto-selected per model if omitted).")
    parser.add_argument("--content-cfg-scale", type=float, default=None, help="Classifier-free content guidance scale for inkflow_v2 (auto-selected per model if omitted).")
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
    if "\n" in value or "\r" in value or len(value.encode("utf-8")) > 255:
        return value
    try:
        p = Path(value)
        if p.is_file():
            return p.read_text(encoding="utf-8")
    except OSError:
        return value
    return value


def format_sufficiency_summary_zh(report: dict[str, object]) -> str:
    """Format a concise Chinese terminal summary of an UploadSufficiencyReport dict."""
    n_chars = int(report.get("n_valid_chars", 0))  # type: ignore[arg-type]
    n_lines = int(report.get("n_lines", 0))  # type: ignore[arg-type]
    prim = float(report.get("primitive_coverage_pct", 0.0))  # type: ignore[arg-type]
    qual = float(report.get("image_quality_score", 0.0))  # type: ignore[arg-type]
    dh = float(report.get("entropy_reduction_bits", 0.0))  # type: ignore[arg-type]
    lo = float(report.get("expected_similarity_low_pct", 0.0))  # type: ignore[arg-type]
    hi = float(report.get("expected_similarity_high_pct", 0.0))  # type: ignore[arg-type]
    grade = str(report.get("confidence_grade", "D"))
    cats = report.get("category_coverage") or {}
    recs = report.get("recommendations_zh") or []

    lines = [
        "=== 字迹充分度与预期相似度评估摘要 ===",
        f"识别字数：{n_chars} 字（{n_lines} 行） | 96基元覆盖率：{prim:.1f}% | 拍摄质量：{qual:.1f}/100 | 信息增益 ΔH：{dh:.2f} bits",
        f"预期相似度：{lo:.1f}%–{hi:.1f}%（评级 {grade}）",
    ]
    if isinstance(cats, dict) and cats:
        cat_str = " | ".join(f"{k} {float(v) * 100.0:.0f}%" for k, v in cats.items())
        lines.append(f"六大运笔类别：{cat_str}")
    if isinstance(recs, list) and recs:
        lines.append("中文建议：")
        for r in recs:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def run_assess_only(args: argparse.Namespace) -> dict[str, object]:
    service = OpenWritingService(
        checkpoint_dir=args.checkpoint_dir,
        stroke_bank_path=args.stroke_bank,
        hybrid_ckpt_path=args.hybrid_ckpt,
        preset=args.preset,
        device=args.device,
    )
    if args.reference:
        photos: list[object] = []
        for raw_p in args.reference:
            rpath = Path(raw_p)
            if not rpath.is_file():
                raise FileNotFoundError(f"Reference image does not exist: {rpath}")
            photos.append(rpath)
        payload: object = photos if len(photos) > 1 else photos[0]
    else:
        payload = build_sample_reference_photo(seed=args.seed)

    report = service.assess_reference_photos(payload, seed=args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print()
    print(format_sufficiency_summary_zh(report))
    return report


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
    ref_images_bytes: list[bytes] | None = None
    if args.reference:
        loaded: list[bytes] = []
        for raw_p in args.reference:
            rpath = Path(raw_p)
            if not rpath.is_file():
                raise FileNotFoundError(f"Reference image does not exist: {rpath}")
            loaded.append(rpath.read_bytes())
        if loaded:
            ref_bytes = loaded[0]
            ref_images_bytes = loaded

    prof_bytes: bytes | None = None
    if args.profile:
        ppath = Path(args.profile)
        if not ppath.is_file():
            raise FileNotFoundError(f"Profile does not exist: {ppath}")
        prof_bytes = ppath.read_bytes()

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
        reference_images_bytes=ref_images_bytes,
        profile_bytes=prof_bytes,
        route=args.route,
        inkflow_mode=args.inkflow_mode,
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
        cfg_scale=float(args.cfg_scale) if args.cfg_scale is not None else None,
        content_cfg_scale=float(args.content_cfg_scale) if args.content_cfg_scale is not None else None,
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
    if args.assess_only:
        run_assess_only(args)
        return 0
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
