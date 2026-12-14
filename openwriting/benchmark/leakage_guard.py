"""Zero-leakage split auditing and frozen split manifest verification.

Verifies four strict disjointness axes across dataset splits (train/val/eval/hidden_test):
1. Writer disjointness (``writer_id``)
2. Document disjointness (``document_id``)
3. Text-content disjointness (normalized ``text_hash``)
4. Capture-session disjointness (``session_id``)

Also enforces genuine-only provenance hygiene for biometric evaluation splits
so synthetically composed samples can never contaminate writer verification.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from openwriting.verification.provenance import (
    GENUINE_PROVENANCE_TAGS,
    SYNTHETIC_PROVENANCE_TAGS,
    compute_object_sha256,
)


def normalize_text_hash(text: str) -> str:
    """Compute canonical SHA-256 text fingerprint ignoring formatting/whitespace drift."""
    compact = re.sub(r"\s+", "", text.strip().lower())
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()[:24]


@dataclass(frozen=True)
class SplitRecord:
    """Metadata row describing a single sample's split assignment and identity keys."""

    sample_id: str
    split: str
    writer_id: str
    document_id: str
    text_hash: str
    session_id: str
    source_provenance: str = "genuine_single_writer"

    @classmethod
    def from_raw_text(
        cls,
        *,
        sample_id: str,
        split: str,
        writer_id: str,
        document_id: str,
        text: str,
        session_id: str,
        source_provenance: str = "genuine_single_writer",
    ) -> SplitRecord:
        return cls(
            sample_id=sample_id,
            split=split,
            writer_id=writer_id,
            document_id=document_id,
            text_hash=normalize_text_hash(text),
            session_id=session_id,
            source_provenance=source_provenance,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LeakageReport:
    """Machine-readable audit result across all four disjointness axes + provenance."""

    passed: bool
    splits_checked: list[str]
    total_records: int
    writer_overlaps: dict[str, list[str]] = field(default_factory=dict)
    document_overlaps: dict[str, list[str]] = field(default_factory=dict)
    text_overlaps: dict[str, list[str]] = field(default_factory=dict)
    session_overlaps: dict[str, list[str]] = field(default_factory=dict)
    provenance_violations: list[str] = field(default_factory=list)
    duplicate_sample_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_split_disjointness(
    records: Sequence[SplitRecord],
    *,
    require_writer_disjoint: bool = True,
    require_document_disjoint: bool = True,
    require_text_disjoint: bool = True,
    require_session_disjoint: bool = True,
    eval_splits_requiring_genuine: Sequence[str] = ("val", "eval", "test", "hidden_test"),
) -> LeakageReport:
    """Audit split records for writer, document, text, session, and provenance leakage."""
    by_split: dict[str, list[SplitRecord]] = {}
    seen_sample_ids: set[str] = set()
    dup_ids: list[str] = []

    for rec in records:
        if rec.sample_id in seen_sample_ids:
            dup_ids.append(rec.sample_id)
        seen_sample_ids.add(rec.sample_id)
        by_split.setdefault(rec.split, []).append(rec)

    split_names = sorted(by_split.keys())
    writer_sets = {s: {r.writer_id for r in recs if r.writer_id} for s, recs in by_split.items()}
    doc_sets = {s: {r.document_id for r in recs if r.document_id} for s, recs in by_split.items()}
    text_sets = {s: {r.text_hash for r in recs if r.text_hash} for s, recs in by_split.items()}
    sess_sets = {s: {r.session_id for r in recs if r.session_id} for s, recs in by_split.items()}

    writer_overlaps: dict[str, list[str]] = {}
    doc_overlaps: dict[str, list[str]] = {}
    text_overlaps: dict[str, list[str]] = {}
    sess_overlaps: dict[str, list[str]] = {}

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            sa, sb = split_names[i], split_names[j]
            pair_key = f"{sa}<->{sb}"

            w_ov = sorted(writer_sets[sa] & writer_sets[sb])
            if w_ov:
                writer_overlaps[pair_key] = w_ov

            d_ov = sorted(doc_sets[sa] & doc_sets[sb])
            if d_ov:
                doc_overlaps[pair_key] = d_ov

            t_ov = sorted(text_sets[sa] & text_sets[sb])
            if t_ov:
                text_overlaps[pair_key] = t_ov

            s_ov = sorted(sess_sets[sa] & sess_sets[sb])
            if s_ov:
                sess_overlaps[pair_key] = s_ov

    # Provenance check on evaluation/hidden splits
    prov_violations: list[str] = []
    eval_split_set = set(eval_splits_requiring_genuine)
    for split_name in split_names:
        if split_name not in eval_split_set:
            continue
        for rec in by_split[split_name]:
            if rec.source_provenance in SYNTHETIC_PROVENANCE_TAGS:
                prov_violations.append(
                    f"[{split_name}] {rec.sample_id}: synthetic provenance '{rec.source_provenance}'"
                )
            elif rec.source_provenance not in GENUINE_PROVENANCE_TAGS:
                prov_violations.append(
                    f"[{split_name}] {rec.sample_id}: non-genuine provenance '{rec.source_provenance}'"
                )

    passed = (
        len(dup_ids) == 0
        and len(prov_violations) == 0
        and (not require_writer_disjoint or len(writer_overlaps) == 0)
        and (not require_document_disjoint or len(doc_overlaps) == 0)
        and (not require_text_disjoint or len(text_overlaps) == 0)
        and (not require_session_disjoint or len(sess_overlaps) == 0)
    )
    return LeakageReport(
        passed=passed,
        splits_checked=split_names,
        total_records=len(records),
        writer_overlaps=writer_overlaps,
        document_overlaps=doc_overlaps,
        text_overlaps=text_overlaps,
        session_overlaps=sess_overlaps,
        provenance_violations=prov_violations,
        duplicate_sample_ids=sorted(set(dup_ids)),
    )


@dataclass(frozen=True)
class SplitFreezeManifest:
    """Cryptographically frozen split snapshot preventing hidden-test drift."""

    name: str
    schema_version: str
    split_counts: dict[str, int]
    split_hashes: dict[str, str]
    manifest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> SplitFreezeManifest:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=str(raw["name"]),
            schema_version=str(raw["schema_version"]),
            split_counts={str(k): int(v) for k, v in raw["split_counts"].items()},
            split_hashes={str(k): str(v) for k, v in raw["split_hashes"].items()},
            manifest_sha256=str(raw["manifest_sha256"]),
        )


def build_split_freeze_manifest(
    name: str,
    records: Sequence[SplitRecord],
) -> SplitFreezeManifest:
    """Freeze a verified split assignment into a tamper-evident SHA-256 manifest."""
    by_split: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_split.setdefault(rec.split, []).append(rec.to_dict())

    split_counts: dict[str, int] = {}
    split_hashes: dict[str, str] = {}
    for split_name in sorted(by_split.keys()):
        sorted_rows = sorted(by_split[split_name], key=lambda d: d["sample_id"])
        split_counts[split_name] = len(sorted_rows)
        split_hashes[split_name] = compute_object_sha256(sorted_rows)

    manifest_sha256 = compute_object_sha256(
        {"name": name, "split_counts": split_counts, "split_hashes": split_hashes}
    )
    return SplitFreezeManifest(
        name=name,
        schema_version="1.0",
        split_counts=split_counts,
        split_hashes=split_hashes,
        manifest_sha256=manifest_sha256,
    )


def verify_split_freeze_manifest(
    manifest: SplitFreezeManifest,
    records: Sequence[SplitRecord],
) -> tuple[bool, list[str]]:
    """Verify current split records match a frozen ``SplitFreezeManifest`` byte-for-byte."""
    rebuilt = build_split_freeze_manifest(manifest.name, records)
    errors: list[str] = []
    if rebuilt.split_counts != manifest.split_counts:
        errors.append(
            f"Split counts drifted: expected {manifest.split_counts}, got {rebuilt.split_counts}"
        )
    if rebuilt.split_hashes != manifest.split_hashes:
        for split_name in sorted(set(manifest.split_hashes) | set(rebuilt.split_hashes)):
            exp_h = manifest.split_hashes.get(split_name)
            got_h = rebuilt.split_hashes.get(split_name)
            if exp_h != got_h:
                errors.append(
                    f"Split '{split_name}' hash mismatch: expected {exp_h}, got {got_h}"
                )
    if rebuilt.manifest_sha256 != manifest.manifest_sha256:
        errors.append(
            f"Manifest SHA-256 mismatch: expected {manifest.manifest_sha256}, got {rebuilt.manifest_sha256}"
        )
    return len(errors) == 0, errors
