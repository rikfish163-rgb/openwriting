"""Machine-readable JSON and Markdown GO/NO-GO scorecard report generator."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class GateResult:
    """Single verifiable hard GO/NO-GO acceptance gate result."""

    gate_id: str
    name: str
    passed: bool
    measured: str
    threshold: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScorecardReport:
    """Aggregate OpenWriting verification scorecard (Vertical Slice + E01-E05 + Biometrics)."""

    title: str
    overall_go: bool
    gates: list[GateResult]
    experiments: list[dict[str, Any]] = field(default_factory=list)
    biometrics: dict[str, Any] = field(default_factory=dict)
    leakage_audit: dict[str, Any] = field(default_factory=dict)
    artifacts: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    generated_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "generated_utc": self.generated_utc,
            "overall_status": "GO" if self.overall_go else "NO-GO",
            "overall_go": self.overall_go,
            "gates_passed": sum(1 for g in self.gates if g.passed),
            "gates_total": len(self.gates),
            "gates": [g.to_dict() for g in self.gates],
            "experiments": self.experiments,
            "biometrics": self.biometrics,
            "leakage_audit": self.leakage_audit,
            "artifacts": self.artifacts,
            "metadata": self.metadata,
        }


def generate_scorecard_json(report: ScorecardReport) -> str:
    """Serialize a ``ScorecardReport`` to formatted JSON."""
    return json.dumps(report.to_dict(), indent=2, ensure_ascii=False)


def generate_scorecard_markdown(report: ScorecardReport) -> str:
    """Render a concise Markdown GO/NO-GO scorecard table."""
    passed_cnt = sum(1 for g in report.gates if g.passed)
    status_badge = "GO" if report.overall_go else "NO-GO"
    lines: list[str] = [
        f"# {report.title}",
        "",
        f"- **Decision**: **{status_badge}** ({passed_cnt}/{len(report.gates)} hard gates passed)",
        f"- **Generated (UTC)**: `{report.generated_utc}`",
        "",
        "## Hard Acceptance Gates",
        "",
        "| Gate | Check | Measured | Threshold | Status |",
        "|------|-------|----------|-----------|--------|",
    ]
    for g in report.gates:
        st = "PASS" if g.passed else "FAIL"
        lines.append(
            f"| {g.gate_id} | {g.name} | `{g.measured}` | `{g.threshold}` | **{st}** |"
        )

    if report.experiments:
        lines.extend(
            [
                "",
                "## E01-E05 Pilot Evaluation Suite",
                "",
                "| Experiment | Focus | Status | Key Metrics |",
                "|------------|-------|--------|-------------|",
            ]
        )
        for exp in report.experiments:
            st = "PASS" if exp.get("passed") else "FAIL"
            summary = exp.get("summary", "")
            lines.append(
                f"| {exp.get('experiment_id', '')} | {exp.get('name', '')} | **{st}** | {summary} |"
            )

    if report.biometrics:
        lines.extend(["", "## Biometric & Calibration Summary", ""])
        for k, v in report.biometrics.items():
            lines.append(f"- **{k}**: `{v}`")

    if report.leakage_audit:
        lines.extend(["", "## Leakage Guard Audit", ""])
        la = report.leakage_audit
        lines.append(
            f"- **Disjointness Passed**: `{la.get('passed')}` "
            f"(splits={la.get('splits_checked')}, records={la.get('total_records')})"
        )

    if report.artifacts:
        lines.extend(["", "## Rendered & Verification Artifacts", ""])
        for art in report.artifacts:
            lines.append(f"- `{art.get('path', '')}` — {art.get('description', '')}")

    lines.append("")
    return "\n".join(lines)


def write_scorecard_artifacts(
    report: ScorecardReport,
    output_dir: str | Path,
    *,
    stem: str = "scorecard",
) -> tuple[Path, Path]:
    """Write ``<stem>.json`` and ``<stem>.md`` into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    json_path.write_text(generate_scorecard_json(report), encoding="utf-8")
    md_path.write_text(generate_scorecard_markdown(report), encoding="utf-8")
    return json_path, md_path
