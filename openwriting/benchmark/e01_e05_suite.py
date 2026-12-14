"""E01-E05 pilot evaluation harness with quantitative GO/NO-GO thresholds.

Experiments:
- E01: Cubic-Bezier + monotonic time-warp trajectory representation & compression.
- E02: Casual offline enrollment fidelity, Bayesian prior/padding invariants & few-shot scaling.
- E03: DocumentGraph -> MotorIR structural fidelity (prose, 2D math, table, constrained plot).
- E04: Multi-route comparison (MotorField vs MotorFlow vs MotorCode) & naturalness/variant ablation.
- E05: Physics renderer gradients (R0 FD < 1%), resampling invariance (R1), dual print/photo & material invariance.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - optional torch environments
    torch = None  # type: ignore[assignment]

from openwriting.benchmark.metrics import (
    baseline_and_spacing_autocorrelation,
    extract_numeric_tokens,
    numeric_exact_match,
    plot_anchor_error,
    repeated_character_diversity,
    table_cell_assignment_accuracy,
)


@dataclass(frozen=True)
class ExperimentResult:
    """Quantitative outcome of a single pilot experiment (E01-E05)."""

    experiment_id: str
    name: str
    passed: bool
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PilotSuiteReport:
    """Aggregate report covering E01 through E05."""

    passed: bool
    results: list[ExperimentResult]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "experiments_passed": sum(1 for r in self.results if r.passed),
            "experiments_total": len(self.results),
            "results": [r.to_dict() for r in self.results],
        }


def _make_synthetic_trajectories(seed: int = 42, count: int = 12) -> list[dict[str, np.ndarray]]:
    """Generate smooth synthetic handwriting strokes (mm, ms) for E01 testing."""
    rng = np.random.default_rng(seed)
    trajs: list[dict[str, np.ndarray]] = []
    for idx in range(count):
        n_pts = int(rng.integers(32, 65))
        s = np.linspace(0.0, 1.0, n_pts, dtype=np.float64)
        # Smooth cubic + sinusoidal hook stroke of height ~8-12 mm
        scale_h = float(rng.uniform(8.0, 12.0))
        scale_w = float(rng.uniform(6.0, 11.0))
        phase = float(rng.uniform(0.0, math.pi))
        x = scale_w * (s + 0.18 * np.sin(2.0 * math.pi * s + phase))
        y = scale_h * (0.5 * s**2 + 0.25 * np.cos(1.5 * math.pi * s + 0.3 * idx))
        # Monotonic non-uniform timing (slower at start/end, faster mid-stroke)
        t_norm = 0.5 * (1.0 - np.cos(math.pi * s))
        dur = float(rng.uniform(120.0, 320.0))
        t_ms = t_norm * dur
        trajs.append(
            {
                "xy": np.stack([x, y], axis=-1).astype(np.float32),
                "t_ms": t_ms.astype(np.float32),
                "glyph_height_mm": np.float32(scale_h),
            }
        )
    return trajs


def _eval_cubic_bezier(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    t = t[:, None]
    omt = 1.0 - t
    return (
        (omt**3) * ctrl[0:1]
        + 3.0 * (omt**2) * t * ctrl[1:2]
        + 3.0 * omt * (t**2) * ctrl[2:3]
        + (t**3) * ctrl[3:4]
    )


def _check_motor_ir_numerics_valid(motor_ir: Any) -> tuple[bool, dict[str, int]]:
    """Independent check for Gate #4: zero NaNs/Infs, positive durations, bounded pressure."""
    bezier = np.asarray(motor_ir.bezier_mm, dtype=np.float64)
    dur = np.asarray(motor_ir.duration_ms, dtype=np.float64)
    warp = np.asarray(motor_ir.time_warp, dtype=np.float64)
    press = np.asarray(motor_ir.pressure, dtype=np.float64)
    tilt = np.asarray(motor_ir.tilt_xy, dtype=np.float64)
    nib = np.asarray(motor_ir.nib_angle, dtype=np.float64)
    ops = np.asarray(motor_ir.operation, dtype=np.uint8)

    nan_count = sum(
        int(np.count_nonzero(~np.isfinite(arr)))
        for arr in (bezier, dur, warp, press, tilt, nib)
    )
    neg_dur = int(np.count_nonzero(dur <= 0.0))
    bad_pressure = int(np.count_nonzero((press < -1e-5) | (press > 1.0 + 1e-5)))
    bad_op = int(np.count_nonzero(ops > 6))
    # Pen-up segments (LIFT=2, AIR_MOVE=3) should not carry non-zero ink pressure
    pen_up = (ops == 2) | (ops == 3)
    bad_penup_pressure = int(np.count_nonzero(press[pen_up] > 1e-4)) if bool(pen_up.any()) else 0

    counts = {
        "num_segments": int(bezier.shape[0]),
        "nan_or_inf_values": nan_count,
        "non_positive_durations": neg_dur,
        "out_of_range_pressure": bad_pressure,
        "invalid_operations": bad_op,
        "nonzero_penup_pressure": bad_penup_pressure,
    }
    ok = (
        bezier.shape[0] > 0
        and nan_count == 0
        and neg_dur == 0
        and bad_pressure == 0
        and bad_op == 0
    )
    return ok, counts


def _extract_expected_numbers_from_graph(graph: Any) -> list[str]:
    """Extract source numeric tokens present in non-template handwritten nodes of DocumentGraph."""
    node_types = np.asarray(graph.node_type, dtype=np.int32)
    content_ids = np.asarray(graph.content_id, dtype=np.int32)
    constraints = np.asarray(getattr(graph, "constraints", np.zeros_like(node_types)), dtype=np.uint32)
    content_table = list(graph.content_table)
    payloads = list(getattr(graph, "payload", [{}] * len(node_types)))
    boxes = np.asarray(graph.box_xyxy_mm, dtype=np.float64)
    parent_ids = np.asarray(graph.parent_id, dtype=np.int32)

    _FLAG_TEMPLATE_LOCKED = 1 << 5
    _FLAG_HANDWRITTEN = 1 << 9

    by_parent: dict[int, list[tuple[float, str]]] = {}
    glyph_code = 3
    for nid, nt in enumerate(node_types.tolist()):
        if nt != glyph_code:
            continue
        flags = int(constraints[nid])
        if (flags & _FLAG_TEMPLATE_LOCKED) and not (flags & _FLAG_HANDWRITTEN):
            continue
        p = payloads[nid] if nid < len(payloads) else {}
        if p.get("template_only") or p.get("is_template"):
            continue
        cid = int(content_ids[nid])
        ch = content_table[cid] if 0 <= cid < len(content_table) else ""
        if ch:
            by_parent.setdefault(int(parent_ids[nid]), []).append((float(boxes[nid, 0]), ch))

    numbers: list[str] = []
    for parent_id in sorted(by_parent.keys()):
        items = sorted(by_parent[parent_id], key=lambda t: t[0])
        joined = "".join(ch for _, ch in items)
        numbers.extend(extract_numeric_tokens(joined))
    return numbers


def _extract_realized_numbers_from_motor_ir(graph: Any, motor_ir: Any) -> list[str]:
    """Extract numeric literals realized by contact segments in MotorIR via DocumentGraph node mapping."""
    node_types = np.asarray(graph.node_type, dtype=np.int32)
    content_ids = np.asarray(graph.content_id, dtype=np.int32)
    constraints = np.asarray(getattr(graph, "constraints", np.zeros_like(node_types)), dtype=np.uint32)
    content_table = list(graph.content_table)
    boxes = np.asarray(graph.box_xyxy_mm, dtype=np.float64)
    parent_ids = np.asarray(graph.parent_id, dtype=np.int32)
    payloads = list(getattr(graph, "payload", [{}] * len(node_types)))

    _FLAG_TEMPLATE_LOCKED = 1 << 5
    _FLAG_HANDWRITTEN = 1 << 9

    ops = np.asarray(motor_ir.operation, dtype=np.uint8)
    seg_nodes = np.asarray(motor_ir.node_id, dtype=np.int32)
    contact = (ops != 2) & (ops != 3)
    realized_node_ids = set(int(n) for n in seg_nodes[contact].tolist() if n >= 0)

    by_parent: dict[int, list[tuple[float, str]]] = {}
    glyph_code = 3
    for nid, nt in enumerate(node_types.tolist()):
        if nt != glyph_code or nid not in realized_node_ids:
            continue
        flags = int(constraints[nid])
        if (flags & _FLAG_TEMPLATE_LOCKED) and not (flags & _FLAG_HANDWRITTEN):
            continue
        p = payloads[nid] if nid < len(payloads) else {}
        if p.get("template_only") or p.get("is_template"):
            continue
        cid = int(content_ids[nid])
        ch = content_table[cid] if 0 <= cid < len(content_table) else ""
        if ch:
            by_parent.setdefault(int(parent_ids[nid]), []).append((float(boxes[nid, 0]), ch))

    numbers: list[str] = []
    for parent_id in sorted(by_parent.keys()):
        items = sorted(by_parent[parent_id], key=lambda t: t[0])
        joined = "".join(ch for _, ch in items)
        numbers.extend(extract_numeric_tokens(joined))
    return numbers


# ---------------------------------------------------------------------------
# E01: Trajectory Representation & Compression
# ---------------------------------------------------------------------------


def run_e01_representation(
    *,
    fit_fn: Callable[..., Any] | None = None,
    trajectories: Sequence[Mapping[str, np.ndarray]] | None = None,
    median_error_limit: float = 0.01,
    p95_error_limit: float = 0.03,
) -> ExperimentResult:
    """Evaluate E01: cubic Bézier + monotonic time-warp geometric error, compression & obs masks."""
    trajs = list(trajectories) if trajectories is not None else _make_synthetic_trajectories()
    failures: list[str] = []
    errors_norm: list[float] = []
    raw_bytes_total = 0
    compressed_bytes_total = 0
    obs_integrity_ok = True

    if fit_fn is None:
        try:
            from openwriting.data.bezier_fit import (  # type: ignore
                RawStroke,
                fit_strokes_to_motor_ir,
            )

            def _default_fit(xy_arr: np.ndarray, t_arr: np.ndarray) -> Any:
                stroke = RawStroke(xy=xy_arr, t_ms=t_arr, pen_down=True)
                return fit_strokes_to_motor_ir([stroke])

            fit_fn = _default_fit
        except Exception:
            fit_fn = None

    if fit_fn is None:
        return ExperimentResult(
            experiment_id="E01",
            name="Trajectory Representation & Compression",
            passed=False,
            summary="openwriting.data.bezier_fit not available",
            metrics={},
            failures=["Could not import fitter from openwriting.data.bezier_fit"],
        )

    for traj in trajs:
        xy = np.asarray(traj["xy"], dtype=np.float32)
        t_ms = np.asarray(traj["t_ms"], dtype=np.float32)
        glyph_h = max(float(traj.get("glyph_height_mm", np.ptp(xy[:, 1]))), 1.0)
        raw_bytes_total += int(xy.nbytes + t_ms.nbytes)

        result = fit_fn(xy, t_ms)
        # Support either MotorIR return or dict/object with bezier_mm/segments
        if hasattr(result, "bezier_mm"):
            ctrl = np.asarray(result.bezier_mm, dtype=np.float64)
            ops = np.asarray(result.operation, dtype=np.uint8)
            contact = (ops != 2) & (ops != 3)
            ctrl_c = ctrl[contact]
            # Check observation mask integrity: missing pressure/tilt/nib MUST NOT be MEASURED (1)
            obs = np.asarray(result.observation, dtype=np.uint8)
            if obs.ndim == 2 and obs.shape[1] == 7:
                # channels 3..6 are pressure, tilt_x, tilt_y, nib_angle (unprovided in xy/t_ms)
                if bool(np.any(obs[:, 3:7] == 1)):
                    obs_integrity_ok = False
            # Serialized payload byte estimate (all channels included)
            compressed_bytes_total += int(
                result.bezier_mm.nbytes
                + result.duration_ms.nbytes
                + result.time_warp.nbytes
                + result.operation.nbytes
                + result.observation.nbytes
            )
        elif isinstance(result, Mapping) and "bezier_mm" in result:
            ctrl_c = np.asarray(result["bezier_mm"], dtype=np.float64)
            compressed_bytes_total += int(ctrl_c.astype(np.float32).nbytes + ctrl_c.shape[0] * 24)
        else:
            failures.append(f"Unsupported fitter output type: {type(result)!r}")
            continue

        if ctrl_c.ndim == 2:
            ctrl_c = ctrl_c[None, :, :]
        if ctrl_c.shape[0] == 0:
            failures.append("Fitter returned zero contact segments")
            continue

        # Dense curve reconstruction error normalized by glyph height
        curve_pts = np.concatenate(
            [_eval_cubic_bezier(seg, np.linspace(0.0, 1.0, 32)) for seg in ctrl_c],
            axis=0,
        )
        dmat = np.linalg.norm(
            xy.astype(np.float64)[:, None, :] - curve_pts[None, :, :], axis=-1
        )
        point_errs = dmat.min(axis=1) / glyph_h
        errors_norm.extend(point_errs.tolist())

    if not errors_norm:
        return ExperimentResult(
            experiment_id="E01",
            name="Trajectory Representation & Compression",
            passed=False,
            summary="No trajectories evaluated",
            metrics={},
            failures=failures or ["No reconstruction errors computed"],
        )

    err_arr = np.asarray(errors_norm, dtype=np.float64)
    median_err = float(np.median(err_arr))
    p95_err = float(np.percentile(err_arr, 95))
    compression_ratio = float(raw_bytes_total) / float(max(compressed_bytes_total, 1))

    if median_err > median_error_limit:
        failures.append(
            f"Median normalized geometric error {median_err:.4f} > {median_error_limit:.4f}"
        )
    if p95_err > p95_error_limit:
        failures.append(
            f"P95 normalized geometric error {p95_err:.4f} > {p95_error_limit:.4f}"
        )
    if not obs_integrity_ok:
        failures.append("Fabricated Observation.MEASURED tag on unprovided physical channels")

    passed = len(failures) == 0
    return ExperimentResult(
        experiment_id="E01",
        name="Trajectory Representation & Compression",
        passed=passed,
        summary=(
            f"med_err={median_err*100:.2f}%, p95={p95_err*100:.2f}%, "
            f"comp={compression_ratio:.2f}x, obs_ok={obs_integrity_ok}"
        ),
        metrics={
            "median_geom_error_norm": median_err,
            "p95_geom_error_norm": p95_err,
            "compression_ratio": compression_ratio,
            "raw_bytes": raw_bytes_total,
            "compressed_bytes": compressed_bytes_total,
            "observation_mask_integrity": obs_integrity_ok,
        },
        failures=failures,
    )


# ---------------------------------------------------------------------------
# E02: Enrollment Fidelity, Zero-Evidence Prior, Padding & Few-Shot Scaling
# ---------------------------------------------------------------------------


def run_e02_enrollment_fidelity(
    *,
    encode_fn: Callable[[Any], tuple[Any, Any]] | None = None,
    reference_batch_factory: Callable[[int, int], Any] | None = None,
    tol: float = 1e-5,
) -> ExperimentResult:
    """Evaluate E02: zero-evidence prior, padding invariance, unknown content_id=-1, monotonic uncertainty."""
    failures: list[str] = []

    if encode_fn is None:
        try:
            from openwriting.enrollment import encode as _enc  # type: ignore

            encode_fn = _enc
        except Exception as exc:
            return ExperimentResult(
                experiment_id="E02",
                name="Casual Enrollment & Bayesian Posterior Fidelity",
                passed=False,
                summary=f"openwriting.enrollment unavailable: {exc}",
                failures=[str(exc)],
            )

    if reference_batch_factory is None:
        from openwriting.contracts.writer_posterior import ReferenceBatch  # type: ignore

        def _default_factory(n_valid: int, seed: int) -> Any:
            g = torch.Generator().manual_seed(seed)
            n_max = 64
            rgb = torch.ones((1, n_max, 3, 96, 96), dtype=torch.float32)
            hw = torch.zeros((1, n_max, 1, 96, 96), dtype=torch.float32)
            occ = torch.zeros((1, n_max, 1, 96, 96), dtype=torch.float32)
            valid = torch.zeros((1, n_max), dtype=torch.bool)
            boxes = torch.zeros((1, n_max, 4), dtype=torch.float32)
            line_id = torch.zeros((1, n_max), dtype=torch.int32)
            content_id = torch.full((1, n_max), -1, dtype=torch.int32)
            content_conf = torch.zeros((1, n_max), dtype=torch.float32)
            line_features = torch.zeros((1, 16, 128), dtype=torch.float32)
            line_valid = torch.zeros((1, 16), dtype=torch.bool)

            for i in range(min(n_valid, n_max)):
                # Synthetic stroke pattern inside 96x96 patch
                stroke = torch.zeros((96, 96), dtype=torch.float32)
                x0 = 16 + (i * 7) % 30
                y0 = 18 + (i * 5) % 24
                stroke[y0 : y0 + 40, x0 : x0 + 4] = 0.85
                stroke[y0 + 18 : y0 + 22, x0 : x0 + 36] = 0.85
                noise = 0.03 * torch.rand((3, 96, 96), generator=g)
                rgb[0, i] = (1.0 - stroke.unsqueeze(0) * 0.8 + noise).clamp(0.0, 1.0)
                hw[0, i, 0] = stroke
                valid[0, i] = True
                boxes[0, i] = torch.tensor([i * 12.0, 10.0, i * 12.0 + 10.0, 20.0])
                line_id[0, i] = i // 10
            if n_valid > 0:
                line_valid[0, 0] = True
                line_features[0, 0] = torch.randn((128,), generator=g) * 0.2
            return ReferenceBatch(
                rgb=rgb,
                handwriting=hw,
                occlusion=occ,
                valid=valid,
                box_xyxy=boxes,
                line_id=line_id,
                content_id=content_id,
                content_conf=content_conf,
                skeleton=None,
                line_features=line_features,
                line_valid=line_valid,
            )

        reference_batch_factory = _default_factory

    def _to_np(x: Any) -> np.ndarray:
        if torch is not None and isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    # 1. Zero-evidence batch
    ref_zero = reference_batch_factory(0, 101)
    wp_zero, mp_zero = encode_fn(ref_zero)
    zero_ev_sum = float(np.abs(_to_np(wp_zero.gesture_evidence)).sum())
    if zero_ev_sum > tol:
        failures.append(f"Zero-evidence batch produced non-zero gesture_evidence sum={zero_ev_sum}")

    # 2. 20-char casual enrollment & padding invariance
    ref_20 = reference_batch_factory(20, 202)
    wp_20, mp_20 = encode_fn(ref_20)

    # Corrupt padded slots [20:64] heavily and verify identical posterior
    ref_20_corrupt = reference_batch_factory(20, 202)
    ref_20_corrupt.rgb[:, 20:] = 0.0
    ref_20_corrupt.handwriting[:, 20:] = 1.0
    ref_20_corrupt.box_xyxy[:, 20:] = 9999.0
    wp_20_c, _ = encode_fn(ref_20_corrupt)

    pad_diff_global = float(np.max(np.abs(_to_np(wp_20.global_mean) - _to_np(wp_20_c.global_mean))))
    pad_diff_gesture = float(np.max(np.abs(_to_np(wp_20.gesture_mean) - _to_np(wp_20_c.gesture_mean))))
    pad_diff_ev = float(np.max(np.abs(_to_np(wp_20.gesture_evidence) - _to_np(wp_20_c.gesture_evidence))))
    max_pad_diff = max(pad_diff_global, pad_diff_gesture, pad_diff_ev)
    if max_pad_diff > tol:
        failures.append(f"Padding slots leaked into WriterPosterior (max_diff={max_pad_diff:.3e})")

    # 3. Few-shot uncertainty contraction: 0 -> 20 -> 40 chars
    ref_40 = reference_batch_factory(40, 202)
    wp_40, _ = encode_fn(ref_40)
    logvar_0 = float(np.mean(_to_np(wp_zero.gesture_logvar)))
    logvar_20 = float(np.mean(_to_np(wp_20.gesture_logvar)))
    logvar_40 = float(np.mean(_to_np(wp_40.gesture_logvar)))
    ev_20 = float(np.sum(_to_np(wp_20.gesture_evidence)))
    ev_40 = float(np.sum(_to_np(wp_40.gesture_evidence)))

    uncertainty_contracts = (logvar_20 <= logvar_0 + 1e-5) and (logvar_40 <= logvar_20 + 1e-5)
    if not uncertainty_contracts:
        failures.append(
            f"Posterior logvar failed to contract with evidence: 0={logvar_0:.4f}, 20={logvar_20:.4f}, 40={logvar_40:.4f}"
        )
    if ev_20 <= 0.0 or ev_40 < ev_20 - 1e-5:
        failures.append(f"Gesture evidence did not grow cleanly: ev_20={ev_20:.3f}, ev_40={ev_40:.3f}")

    # 4. Finite outputs on unknown content_id == -1
    for name, arr in (
        ("global_mean", wp_20.global_mean),
        ("global_logvar", wp_20.global_logvar),
        ("gesture_mean", wp_20.gesture_mean),
        ("gesture_logvar", wp_20.gesture_logvar),
        ("pen_logits", mp_20.pen_logits),
        ("ink_rgb_linear", mp_20.ink_rgb_linear),
    ):
        arr_np = _to_np(arr)
        if not bool(np.all(np.isfinite(arr_np))):
            failures.append(f"Non-finite values in {name}")

    passed = len(failures) == 0
    return ExperimentResult(
        experiment_id="E02",
        name="Casual Enrollment & Bayesian Posterior Fidelity",
        passed=passed,
        summary=(
            f"zero_ev={zero_ev_sum:.2e}, pad_diff={max_pad_diff:.2e}, "
            f"logvar(0/20/40)={logvar_0:.3f}/{logvar_20:.3f}/{logvar_40:.3f}"
        ),
        metrics={
            "zero_evidence_sum": zero_ev_sum,
            "padding_max_diff": max_pad_diff,
            "logvar_0": logvar_0,
            "logvar_20": logvar_20,
            "logvar_40": logvar_40,
            "evidence_20": ev_20,
            "evidence_40": ev_40,
            "uncertainty_contracts": uncertainty_contracts,
        },
        failures=failures,
    )


# ---------------------------------------------------------------------------
# E03: Structural Fidelity (Prose, 2D Math, Table, Constrained Plot)
# ---------------------------------------------------------------------------


def run_e03_structural_fidelity(
    graph: Any,
    motor_ir: Any,
    *,
    expected_numbers: Sequence[str] | None = None,
    plot_tolerance_tick: float = 0.05,
) -> ExperimentResult:
    """Evaluate E03: structural invariants, numeric exact match, table cell accuracy, plot anchors."""
    failures: list[str] = []

    # 1. Numeric/segment health
    num_ok, seg_stats = _check_motor_ir_numerics_valid(motor_ir)
    if not num_ok:
        failures.append(f"Invalid MotorIR segments/NaNs/durations: {seg_stats}")

    # 2. Contract validator (all 9 invariants) if present
    contract_valid = True
    contract_errors: list[str] = []
    try:
        from openwriting.contracts.validation import validate  # type: ignore

        val_report = validate(graph, motor_ir, plot_anchor_tol_ticks=plot_tolerance_tick)
        contract_valid = bool(val_report.passed)
        if not contract_valid:
            contract_errors = [
                f"{inv.name}: {inv.message}" for inv in val_report.failed_invariants()
            ]
            failures.append(f"Contract validation failed: {contract_errors[:5]}")
    except Exception as exc:
        contract_valid = False
        failures.append(f"Contract validator raised error: {exc}")

    # 3. Source numeric preservation (Gate #3)
    exp_nums = (
        list(expected_numbers)
        if expected_numbers is not None
        else _extract_expected_numbers_from_graph(graph)
    )
    obs_nums = _extract_realized_numbers_from_motor_ir(graph, motor_ir)
    num_res = numeric_exact_match(exp_nums, obs_nums)
    if not num_res.passed:
        failures.append(
            f"Numeric mismatch: missing={num_res.missing}, duplicated={num_res.duplicated}, "
            f"substituted={num_res.substituted}"
        )

    # 4. Table cell assignment (Gate #5)
    table_res = table_cell_assignment_accuracy(graph, motor_ir)
    if not table_res.passed:
        failures.append(
            f"Table cell assignment {table_res.accuracy*100:.1f}% "
            f"(oob_segs={table_res.out_of_bounds_segments})"
        )

    # 5. Plot anchor error (Gate #6)
    plot_res = plot_anchor_error(graph, motor_ir, tolerance_tick=plot_tolerance_tick)
    if not plot_res.passed:
        failures.append(
            f"Plot anchor max error {plot_res.max_error_tick:.4f} tick > {plot_tolerance_tick}"
        )

    passed = len(failures) == 0
    return ExperimentResult(
        experiment_id="E03",
        name="Document Layout, Math, Table & Plot Structural Fidelity",
        passed=passed,
        summary=(
            f"contract_ok={contract_valid}, nums={num_res.exact_match_rate*100:.0f}%, "
            f"table={table_res.accuracy*100:.0f}%, plot_max={plot_res.max_error_tick:.4f} tick"
        ),
        metrics={
            "segment_health": seg_stats,
            "contract_valid": contract_valid,
            "numeric_match": num_res.to_dict(),
            "table_cells": table_res.to_dict(),
            "plot_anchors": plot_res.to_dict(),
        },
        failures=failures,
    )


# ---------------------------------------------------------------------------
# E04: Multi-Route Comparison & Naturalness / Variant Diversity
# ---------------------------------------------------------------------------


def run_e04_route_comparison(
    graph: Any,
    writer: Any,
    routes: Mapping[str, Callable[..., Any]],
    *,
    seed: int = 42,
) -> ExperimentResult:
    """Evaluate E04: execute all generator routes on SAME DocumentGraph + WriterPosterior."""
    failures: list[str] = []
    per_route: dict[str, Any] = {}

    if not routes:
        return ExperimentResult(
            experiment_id="E04",
            name="Multi-Route Architecture Comparison (MotorField/MotorFlow/MotorCode)",
            passed=False,
            summary="No generator routes provided",
            failures=["No routes provided to E04"],
        )

    for route_name, gen_fn in routes.items():
        ir_a = gen_fn(graph, writer, seed=seed)
        ir_b = gen_fn(graph, writer, seed=seed)

        # Determinism under fixed seed
        det_ok = bool(
            np.allclose(ir_a.bezier_mm, ir_b.bezier_mm, atol=1e-5)
            and np.allclose(ir_a.duration_ms, ir_b.duration_ms, atol=1e-5)
            and np.array_equal(ir_a.operation, ir_b.operation)
        )
        if not det_ok:
            failures.append(f"Route '{route_name}' is not deterministic for seed={seed}")

        seg_ok, seg_stats = _check_motor_ir_numerics_valid(ir_a)
        if not seg_ok:
            failures.append(f"Route '{route_name}' failed segment validity: {seg_stats}")

        div = repeated_character_diversity(graph, ir_a)
        auto = baseline_and_spacing_autocorrelation(graph, ir_a)
        plot = plot_anchor_error(graph, ir_a)
        tbl = table_cell_assignment_accuracy(graph, ir_a)

        if not plot.passed:
            failures.append(
                f"Route '{route_name}' plot anchor error {plot.max_error_tick:.4f} > 0.05 tick"
            )
        if not tbl.passed:
            failures.append(
                f"Route '{route_name}' table cell accuracy {tbl.accuracy*100:.1f}% < 100%"
            )

        per_route[route_name] = {
            "deterministic": det_ok,
            "num_segments": seg_stats["num_segments"],
            "valid_segments": seg_ok,
            "d_repeat_mean": div.mean_d_repeat,
            "num_repeated_chars": div.num_repeated_chars,
            "is_clone_collapsed": div.is_clone_collapsed,
            "baseline_lag1_autocorr": auto.baseline_autocorr_by_lag.get(1, 0.0),
            "spacing_lag1_autocorr": auto.spacing_autocorr_by_lag.get(1, 0.0),
            "plot_max_error_tick": plot.max_error_tick,
            "table_accuracy": tbl.accuracy,
        }

    passed = len(failures) == 0
    route_summaries = [
        f"{r}(segs={d['num_segments']},Drep={d['d_repeat_mean']:.3f},det={d['deterministic']})"
        for r, d in per_route.items()
    ]
    return ExperimentResult(
        experiment_id="E04",
        name="Multi-Route Architecture Comparison (MotorField/MotorFlow/MotorCode)",
        passed=passed,
        summary="; ".join(route_summaries),
        metrics={"routes": per_route},
        failures=failures,
    )


# ---------------------------------------------------------------------------
# E05: Physics Rendering Gradients, Resampling Invariance & Material Disentanglement
# ---------------------------------------------------------------------------


def run_e05_material_and_physics(
    *,
    r0_fd_check_fn: Callable[[], float] | None = None,
    r1_resample_check_fn: Callable[[], float] | None = None,
    pen_render_fn: Callable[[str], np.ndarray] | None = None,
    fd_error_limit: float = 0.01,
    resample_delta_limit: float = 0.02,
) -> ExperimentResult:
    """Evaluate E05: R0 finite-difference gradient (<1%), R1 resampling invariance (<2%), 4-pen distinctness."""
    failures: list[str] = []
    metrics: dict[str, Any] = {}

    if r0_fd_check_fn is not None:
        rel_err = float(r0_fd_check_fn())
        metrics["r0_fd_relative_error"] = rel_err
        if not math.isfinite(rel_err) or rel_err >= fd_error_limit:
            failures.append(
                f"R0 finite-difference relative error {rel_err:.4%} >= {fd_error_limit:.1%}"
            )
    else:
        failures.append("No R0 finite-difference check callback provided")

    if r1_resample_check_fn is not None:
        res_delta = float(r1_resample_check_fn())
        metrics["r1_resampling_delta"] = res_delta
        if not math.isfinite(res_delta) or res_delta >= resample_delta_limit:
            failures.append(
                f"R1 resampling optical-density delta {res_delta:.4%} >= {resample_delta_limit:.1%}"
            )

    if pen_render_fn is not None:
        pens = ("gel", "ballpoint", "fountain", "pencil")
        imgs = {p: np.asarray(pen_render_fn(p), dtype=np.float32) for p in pens}
        pair_diffs: dict[str, float] = {}
        for i in range(len(pens)):
            for j in range(i + 1, len(pens)):
                pa, pb = pens[i], pens[j]
                mad = float(np.mean(np.abs(imgs[pa] - imgs[pb])))
                pair_diffs[f"{pa}_vs_{pb}"] = mad
                if mad <= 1e-4:
                    failures.append(f"Pen types {pa} and {pb} rendered identically (MAD={mad:.2e})")
        metrics["pen_pairwise_mad"] = pair_diffs

    passed = len(failures) == 0
    fd_str = (
        f"R0_FD={metrics['r0_fd_relative_error']*100:.3f}%"
        if "r0_fd_relative_error" in metrics
        else "R0_FD=N/A"
    )
    rs_str = (
        f", R1_resamp={metrics['r1_resampling_delta']*100:.2f}%"
        if "r1_resampling_delta" in metrics
        else ""
    )
    return ExperimentResult(
        experiment_id="E05",
        name="Physics Rendering Gradients, Resampling & Material Disentanglement",
        passed=passed,
        summary=f"{fd_str}{rs_str}",
        metrics=metrics,
        failures=failures,
    )


def run_e01_e05_suite(
    *,
    e01_kwargs: dict[str, Any] | None = None,
    e02_kwargs: dict[str, Any] | None = None,
    e03_kwargs: dict[str, Any] | None = None,
    e04_kwargs: dict[str, Any] | None = None,
    e05_kwargs: dict[str, Any] | None = None,
) -> PilotSuiteReport:
    """Run all five pilot experiments (E01-E05) and assemble an aggregate PilotSuiteReport."""
    results: list[ExperimentResult] = []
    if e01_kwargs is not None:
        results.append(run_e01_representation(**e01_kwargs))
    if e02_kwargs is not None:
        results.append(run_e02_enrollment_fidelity(**e02_kwargs))
    if e03_kwargs is not None:
        results.append(run_e03_structural_fidelity(**e03_kwargs))
    if e04_kwargs is not None:
        results.append(run_e04_route_comparison(**e04_kwargs))
    if e05_kwargs is not None:
        results.append(run_e05_material_and_physics(**e05_kwargs))
    return PilotSuiteReport(passed=all(r.passed for r in results), results=results)
