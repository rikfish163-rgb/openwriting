"""Cryptographic provenance tracking and synthetic-composition guards.

Enforces OpenWriting's core data integrity invariant:
- Unrelated datasets composed into synthetic mixed documents MUST carry
  ``source_provenance == "synthetic_composed"`` and MUST NEVER enter genuine
  single-writer biometric evaluation splits.
- Every frozen split, checkpoint, and evaluation artifact records deterministic
  SHA-256 fingerprints for auditability and reproducibility.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

GENUINE_PROVENANCE_TAGS: frozenset[str] = frozenset(
    {
        "real_single_writer",
        "genuine_single_writer",
        "genuine_online_capture",
        "genuine_offline_scan",
        "genuine_offline_photo",
        "casia_olhwdb_genuine",
        "casia_hwdb_genuine",
        "mathwriting_genuine",
        "dcoh_genuine",
        "scut_ept_genuine",
    }
)

SYNTHETIC_PROVENANCE_TAGS: frozenset[str] = frozenset(
    {
        "synthetic_composed",
        "synthetic_fixture",
        "synthetic_smoke",
        "synthetic_stress_cohort",
        "hybrid_stress_test_real_plus_biomechanical_synthetic",
        "generated_motorfield",
        "generated_motorflow",
        "generated_motorcode",
        "counterfactual_rerender",
    }
)


def compute_file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_object_sha256(obj: Any) -> str:
    """Compute deterministic SHA-256 digest of a JSON-serializable object."""
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_array_fingerprint(arr: np.ndarray) -> str:
    """Compute deterministic SHA-256 fingerprint of a NumPy array (shape, dtype, bytes)."""
    contiguous = np.ascontiguousarray(arr)
    hasher = hashlib.sha256()
    hasher.update(str(contiguous.shape).encode("ascii"))
    hasher.update(b"|")
    hasher.update(str(contiguous.dtype).encode("ascii"))
    hasher.update(b"|")
    hasher.update(contiguous.tobytes())
    return hasher.hexdigest()


@dataclass(frozen=True)
class ProvenanceRecord:
    """Immutable provenance record for a sample, split, checkpoint, or rendered artifact."""

    sample_id: str
    source_provenance: str
    writer_id: str | None = None
    document_id: str | None = None
    session_id: str | None = None
    text_hash: str | None = None
    route: str | None = None
    seed: int | None = None
    content_sha256: str | None = None
    created_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_genuine_single_writer(self) -> bool:
        """Return True iff provenance tag certifies genuine single-writer origin."""
        if self.source_provenance in SYNTHETIC_PROVENANCE_TAGS:
            return False
        return self.source_provenance in GENUINE_PROVENANCE_TAGS

    @property
    def is_synthetic_composed(self) -> bool:
        """Return True iff sample was synthetically composed from disparate sources."""
        return self.source_provenance == "synthetic_composed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProvenanceRecord:
        return cls(
            sample_id=str(data["sample_id"]),
            source_provenance=str(data["source_provenance"]),
            writer_id=data.get("writer_id"),
            document_id=data.get("document_id"),
            session_id=data.get("session_id"),
            text_hash=data.get("text_hash"),
            route=data.get("route"),
            seed=data.get("seed"),
            content_sha256=data.get("content_sha256"),
            created_utc=str(
                data.get(
                    "created_utc",
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                )
            ),
            extra=dict(data.get("extra", {})),
        )


def verify_genuine_only(
    records: Iterable[ProvenanceRecord],
    *,
    allow_unknown: bool = False,
) -> tuple[bool, list[str]]:
    """Verify every record in an evaluation set has genuine single-writer provenance.

    Returns ``(passed, violations)`` where ``violations`` lists offending sample IDs
    and reasons. Synthetic-composed samples are ALWAYS rejected.
    """
    violations: list[str] = []
    for rec in records:
        if rec.source_provenance in SYNTHETIC_PROVENANCE_TAGS:
            violations.append(
                f"{rec.sample_id}: forbidden synthetic provenance '{rec.source_provenance}'"
            )
        elif not rec.is_genuine_single_writer and not allow_unknown:
            violations.append(
                f"{rec.sample_id}: unrecognized non-genuine provenance '{rec.source_provenance}'"
            )
    return len(violations) == 0, violations


class ProvenanceLedger:
    """Append-only provenance ledger with tamper-evident manifest digest."""

    def __init__(self, records: Sequence[ProvenanceRecord] | None = None) -> None:
        self._records: list[ProvenanceRecord] = list(records) if records else []

    def add(self, record: ProvenanceRecord) -> None:
        self._records.append(record)

    @property
    def records(self) -> tuple[ProvenanceRecord, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    def digest(self) -> str:
        """Compute deterministic SHA-256 digest of the entire ledger."""
        payload = [r.to_dict() for r in self._records]
        return compute_object_sha256(payload)

    def filter_by_provenance(self, tag: str) -> list[ProvenanceRecord]:
        return [r for r in self._records if r.source_provenance == tag]

    def verify_no_synthetic_in_genuine_eval(self) -> tuple[bool, list[str]]:
        return verify_genuine_only(self._records)

    def to_json(self) -> str:
        payload = {
            "schema_version": "1.0",
            "digest_sha256": self.digest(),
            "count": len(self._records),
            "records": [r.to_dict() for r in self._records],
        }
        return json.dumps(payload, indent=2, ensure_ascii=False)

    def save(self, path: str | Path) -> str:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.to_json(), encoding="utf-8")
        return self.digest()

    @classmethod
    def load(cls, path: str | Path, *, verify_digest: bool = True) -> ProvenanceLedger:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        records = [ProvenanceRecord.from_dict(r) for r in raw.get("records", [])]
        ledger = cls(records)
        if verify_digest and "digest_sha256" in raw:
            expected = raw["digest_sha256"]
            actual = ledger.digest()
            if actual != expected:
                raise ValueError(
                    f"Provenance ledger digest mismatch: expected {expected}, got {actual}"
                )
        return ledger
