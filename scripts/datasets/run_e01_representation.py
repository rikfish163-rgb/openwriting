#!/usr/bin/env python3
"""E01 Representation Evaluation Runner (Cubic-Bézier + Monotonic Time-Warp).

Measures:
1. Median & P95 geometric reconstruction error normalized by median glyph height.
2. Median & P95 timing error (on datasets with MEASURED timestamps).
3. Exact serialized byte compression ratio including ALL MotorIR channel overhead.
4. Provenance audit confirming 0 fabricated ``Observation.MEASURED`` labels.
5. Contract v1.0 MotorIR validation pass rate (0 NaNs, 0 negative durations, etc.).

Supports ``--synthetic`` for zero-disk local CI verification, or real dataset
inputs via ``--pot``, ``--inkml-dir``, ``--inkml-tgz``, or ``--makemeahanzi``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from openwriting.contracts.motor_ir import MotorIR, Observation  # noqa: E402
from openwriting.contracts.validation import validate_motor_ir  # noqa: E402
from openwriting.data.bezier_fit import (  # noqa: E402
    BezierFitConfig,
    RawStroke,
    evaluate_e01_corpus,
    fit_strokes_to_motor_ir,
)
from openwriting.data.casia_loader import (  # noqa: E402
    iter_diffink_h5_chars,
    iter_diffink_h5_lines,
    iter_pot_file,
)
from openwriting.data.makemeahanzi_loader import iter_graphics_jsonl  # noqa: E402
from openwriting.data.mathwriting_loader import (  # noqa: E402
    iter_mathwriting_dir,
    iter_mathwriting_tgz,
)


def make_synthetic_e01_corpus(
    num_samples: int = 24,
    *,
    seed: int = 42,
    glyph_height_mm: float = 10.0,
) -> list[tuple[list[RawStroke], float]]:
    """Generate diverse smooth + sharp-corner synthetic trajectories with timing."""
    rng = np.random.default_rng(seed)
    corpus: list[tuple[list[RawStroke], float]] = []

    for idx in range(num_samples):
        strokes: list[RawStroke] = []
        t_cursor = 0.0
        n_strokes = int(rng.integers(3, 6))
        has_timing = (idx % 2 == 0)  # Half MathWriting-like (timed), half CASIA-like (untimed)

        for sid in range(n_strokes):
            kind = (idx + sid) % 4
            n_pts = int(rng.integers(48, 84))
            u = np.linspace(0.0, 1.0, n_pts)
            h = glyph_height_mm * float(rng.uniform(0.85, 1.15))

            if kind == 0:
                # Smooth S-curve calligraphy stroke (e.g., 捺 / integral)
                x = h * (0.1 + 0.8 * u)
                y = h * (0.2 + 0.6 * u + 0.18 * np.sin(2.0 * np.pi * u))
            elif kind == 1:
                # Sharp corner 折笔 (horizontal + sharp 95-deg turn down + hook)
                n1 = n_pts // 2
                n2 = n_pts - n1
                u1 = np.linspace(0.0, 1.0, n1, endpoint=False)
                u2 = np.linspace(0.0, 1.0, n2)
                x = np.concatenate([h * (0.15 + 0.65 * u1), h * (0.80 - 0.08 * u2)])
                y = np.concatenate([h * (0.20 - 0.04 * u1), h * (0.16 + 0.72 * u2)])
            elif kind == 2:
                # Closed-ish loop (e.g., 0, 8, alpha, 口)
                theta = np.linspace(0.1, 2.05 * np.pi, n_pts)
                x = h * (0.5 + 0.36 * np.cos(theta))
                y = h * (0.5 + 0.40 * np.sin(theta))
            else:
                # Curved downward sweep (撇)
                x = h * (0.78 - 0.60 * (u ** 1.35))
                y = h * (0.12 + 0.78 * (u ** 0.85))

            xy = np.stack([x, y], axis=1) + rng.normal(0.0, 0.008, size=(n_pts, 2))
            if has_timing:
                # Non-uniform realistic writing speed (slower at endpoints)
                dur = float(rng.uniform(180.0, 420.0))
                tau = 0.5 - 0.5 * np.cos(np.pi * u)
                t_ms = t_cursor + dur * tau
                t_cursor = float(t_ms[-1]) + float(rng.uniform(40.0, 100.0))
            else:
                t_ms = None

            strokes.append(
                RawStroke(
                    xy=xy,
                    t_ms=t_ms,
                    pressure=None,
                    tilt_xy=None,
                    nib_angle=None,
                    pen_down=True,
                    node_id=idx,
                    stroke_id=sid,
                    geometry_obs=int(Observation.MEASURED),
                    timing_obs=int(Observation.MEASURED if has_timing else Observation.UNAVAILABLE),
                    pressure_obs=int(Observation.UNAVAILABLE),
                    tilt_obs=int(Observation.UNAVAILABLE),
                    nib_angle_obs=int(Observation.UNAVAILABLE),
                )
            )
        corpus.append((strokes, glyph_height_mm))
    return corpus


def run_e01_benchmark(
    raw_corpus: Sequence[tuple[Sequence[RawStroke], float | None]],
    *,
    fit_config: BezierFitConfig | None = None,
    source_provenance: str = "real_anonymous",
) -> dict[str, Any]:
    """Fit every sample in ``raw_corpus`` and run full E01 + contract validation."""
    cfg = fit_config or BezierFitConfig(max_error_mm=0.05, emit_air_moves=True)
    fitted: list[tuple[Sequence[RawStroke], MotorIR, float | None]] = []
    contract_failures = 0

    for idx, (strokes, gh) in enumerate(raw_corpus):
        motor_ir = fit_strokes_to_motor_ir(
            strokes,
            config=cfg,
            source_provenance=source_provenance,
            seed=idx,
        )
        rep = validate_motor_ir(motor_ir)
        if not rep.passed:
            contract_failures += 1
        fitted.append((strokes, motor_ir, gh))

    metrics = evaluate_e01_corpus(fitted)
    metrics["contract_validation_failures"] = contract_failures
    metrics["e01_all_gates_pass"] = bool(
        metrics["e01_geom_gate_pass"] and contract_failures == 0
    )
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run E01 cubic-Bézier + time-warp benchmark.")
    parser.add_argument("--synthetic", action="store_true", help="Run built-in synthetic benchmark.")
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--pot", type=Path, default=None, help="Path to CASIA .pot file.")
    parser.add_argument("--diffink-h5", type=Path, default=None, help="Path to DiffInk CASIA-OLHWDB2 .h5 file.")
    parser.add_argument(
        "--diffink-mode",
        choices=("char", "line"),
        default="char",
        help="Evaluate DiffInk HDF5 at aligned char level or full text-line level.",
    )
    parser.add_argument("--inkml-dir", type=Path, default=None, help="Directory of MathWriting .inkml files.")
    parser.add_argument("--inkml-tgz", type=Path, default=None, help="MathWriting .tgz archive.")
    parser.add_argument("--inkml-split-prefix", type=str, default="train/", help="Split prefix inside MathWriting .tgz.")
    parser.add_argument("--makemeahanzi", type=Path, default=None, help="MakeMeAHanzi graphics.txt path.")
    parser.add_argument("--max-error-mm", type=float, default=0.05)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = BezierFitConfig(max_error_mm=args.max_error_mm, emit_air_moves=True)
    corpus: list[tuple[Sequence[RawStroke], float | None]] = []
    provenance = "real_anonymous"

    if args.pot is not None:
        provenance = "real_single_writer"
        for sample in iter_pot_file(args.pot, max_samples=args.num_samples):
            corpus.append((sample.to_raw_strokes(target_height_mm=10.0), 10.0))
    elif args.diffink_h5 is not None:
        provenance = "real_single_writer"
        if args.diffink_mode == "line":
            for line in iter_diffink_h5_lines(args.diffink_h5, max_lines=args.num_samples):
                st = line.to_raw_strokes(target_line_height_mm=10.0)
                if st:
                    corpus.append((st, 10.0))
        else:
            for _, _, st in iter_diffink_h5_chars(args.diffink_h5, max_chars=args.num_samples, target_height_mm=10.0):
                if st:
                    corpus.append((st, 10.0))
    elif args.inkml_dir is not None:
        for sample in iter_mathwriting_dir(args.inkml_dir, max_samples=args.num_samples):
            corpus.append((sample.to_raw_strokes(target_height_mm=12.0), 12.0))
    elif args.inkml_tgz is not None:
        for sample in iter_mathwriting_tgz(
            args.inkml_tgz,
            split_prefix=args.inkml_split_prefix or None,
            max_samples=args.num_samples,
        ):
            st = sample.to_raw_strokes(target_height_mm=12.0)
            if st:
                corpus.append((st, 12.0))
    elif args.makemeahanzi is not None:
        provenance = "canonical_template"
        for glyph in iter_graphics_jsonl(args.makemeahanzi, max_entries=args.num_samples):
            corpus.append((glyph.to_raw_strokes(em_size_mm=10.0), 10.0))
    else:
        corpus = list(make_synthetic_e01_corpus(num_samples=args.num_samples))

    report = run_e01_benchmark(corpus, fit_config=cfg, source_provenance=provenance)
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")

    return 0 if report["e01_all_gates_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
