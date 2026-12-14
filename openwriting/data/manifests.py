"""Multi-dataset manifest system, storage layout, and split/provenance guards.

Local disk on this development machine has ~2-4.5 GB free, so all real dataset
storage targets Colab NVMe (``/content/openwriting/...``) and Google Drive
(``/content/drive/MyDrive/OpenWriting/...``). Local tests use tiny fixtures only.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

# ---------------------------------------------------------------------------
# Canonical Storage Paths (Colab NVMe + Google Drive)
# ---------------------------------------------------------------------------

COLAB_NVME_ROOT = Path("/content/openwriting")
COLAB_NVME_DIRS: dict[str, Path] = {
    "raw": COLAB_NVME_ROOT / "raw",
    "processed": COLAB_NVME_ROOT / "processed",
    "shards": COLAB_NVME_ROOT / "shards",
    "cache": COLAB_NVME_ROOT / "cache",
    "runs": COLAB_NVME_ROOT / "runs",
}

DRIVE_ROOT = Path("/content/drive/MyDrive/OpenWriting")
DRIVE_DIRS: dict[str, Path] = {
    "manifests": DRIVE_ROOT / "manifests",
    "checkpoints": DRIVE_ROOT / "checkpoints",
    "evaluation": DRIVE_ROOT / "evaluation",
    "approved_archives": DRIVE_ROOT / "approved_archives",
}

VALID_LICENSE_TIERS: frozenset[str] = frozenset(
    {"open_downloadable", "gated_approved", "synthetic_composed", "private_user"}
)
VALID_PROVENANCES: frozenset[str] = frozenset(
    {"real_single_writer", "real_anonymous", "synthetic_composed", "canonical_template"}
)
VALID_SPLITS: frozenset[str] = frozenset(
    {"train", "val", "test_seen_writer", "test_unseen_writer", "test_unseen_text", "test_hidden"}
)
VALID_DOMAINS: frozenset[str] = frozenset(
    {"zh_prose", "zh_char", "math", "table_numeric", "plot", "mixed"}
)
VALID_MODALITIES: frozenset[str] = frozenset(
    {"online_motor", "offline_image", "paired_online_offline", "canonical_stroke"}
)
VALID_CHANNELS: frozenset[str] = frozenset(
    {"geometry", "duration", "time_warp", "pressure", "tilt_x", "tilt_y", "nib_angle"}
)


# ---------------------------------------------------------------------------
# Dataset Registry (Open Downloadable + Gated Approved)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata and provenance specification for a supported dataset."""

    name: str
    license_tier: str
    default_provenance: str
    modality: str
    domain: str
    has_measured_timing: bool
    has_measured_pressure: bool
    has_measured_tilt: bool
    has_writer_id: bool
    expected_size_gb: float
    urls: tuple[str, ...] = ()
    sha256: dict[str, str] = field(default_factory=dict)
    notes: str = ""


OPEN_DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "mathwriting": DatasetSpec(
        name="mathwriting",
        license_tier="open_downloadable",
        default_provenance="real_anonymous",
        modality="online_motor",
        domain="math",
        has_measured_timing=True,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=False,
        expected_size_gb=2.9,
        urls=(
            "https://storage.googleapis.com/mathwriting_data/mathwriting-2024.tgz",
        ),
        notes="Google Research MathWriting InkML corpus (~630K math expressions with real timestamps).",
    ),
    "makemeahanzi": DatasetSpec(
        name="makemeahanzi",
        license_tier="open_downloadable",
        default_provenance="canonical_template",
        modality="canonical_stroke",
        domain="zh_char",
        has_measured_timing=False,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=False,
        expected_size_gb=0.05,
        urls=(
            "https://raw.githubusercontent.com/skishore/makemeahanzi/master/graphics.txt",
            "https://raw.githubusercontent.com/skishore/makemeahanzi/master/dictionary.txt",
        ),
        notes="Canonical Chinese character SVG strokes, medians, and IDS component decompositions (~9.5K chars).",
    ),
    "casia_hwdb2_line": DatasetSpec(
        name="casia_hwdb2_line",
        license_tier="open_downloadable",
        default_provenance="real_single_writer",
        modality="offline_image",
        domain="zh_prose",
        has_measured_timing=False,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=True,
        expected_size_gb=1.8,
        urls=("hf://datasets/Teklia/CASIA-HWDB2-line",),
        notes="Hugging Face Teklia/CASIA-HWDB2-line offline Chinese text lines with writer IDs.",
    ),
    "diffink_assets": DatasetSpec(
        name="diffink_assets",
        license_tier="open_downloadable",
        default_provenance="real_anonymous",
        modality="online_motor",
        domain="zh_char",
        has_measured_timing=False,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=False,
        expected_size_gb=0.15,
        urls=("https://github.com/DiffInk/DiffInk/archive/refs/heads/main.zip",),
        notes="DiffInk public assets and reference preprocessing metadata.",
    ),
    "casia_olhwdb": DatasetSpec(
        name="casia_olhwdb",
        license_tier="open_downloadable",
        default_provenance="real_single_writer",
        modality="online_motor",
        domain="zh_char",
        has_measured_timing=False,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=True,
        expected_size_gb=2.2,
        urls=(
            "http://www.nlpr.ia.ac.cn/databases/Download/Online/CharData/Pot1.0Train.zip",
            "http://www.nlpr.ia.ac.cn/databases/Download/Online/CharData/Pot1.0Test.zip",
            "http://www.nlpr.ia.ac.cn/databases/Download/Online/CharData/Pot1.1Train.zip",
            "http://www.nlpr.ia.ac.cn/databases/Download/Online/CharData/Pot1.1Test.zip",
        ),
        notes="NLPR CASIA-OLHWDB .pot online isolated Chinese characters (geometry measured, timing unavailable).",
    ),
}

GATED_DATASET_REGISTRY: dict[str, DatasetSpec] = {
    "dcoh_120k": DatasetSpec(
        name="dcoh_120k",
        license_tier="gated_approved",
        default_provenance="real_single_writer",
        modality="online_motor",
        domain="zh_prose",
        has_measured_timing=True,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=True,
        expected_size_gb=4.5,
        notes="Place approved DCOH-120K JSON archives in /content/drive/MyDrive/OpenWriting/approved_archives/dcoh_120k/.",
    ),
    "casia_ondo": DatasetSpec(
        name="casia_ondo",
        license_tier="gated_approved",
        default_provenance="real_single_writer",
        modality="online_motor",
        domain="mixed",
        has_measured_timing=False,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=True,
        expected_size_gb=3.0,
        notes="Place approved CASIA-onDo online document archives in approved_archives/casia_ondo/.",
    ),
    "scut_ept": DatasetSpec(
        name="scut_ept",
        license_tier="gated_approved",
        default_provenance="real_single_writer",
        modality="offline_image",
        domain="mixed",
        has_measured_timing=False,
        has_measured_pressure=False,
        has_measured_tilt=False,
        has_writer_id=True,
        expected_size_gb=2.5,
        notes="Place approved SCUT-EPT exam-paper archives in approved_archives/scut_ept/.",
    ),
}

ALL_DATASET_REGISTRY: dict[str, DatasetSpec] = {
    **OPEN_DATASET_REGISTRY,
    **GATED_DATASET_REGISTRY,
}


# ---------------------------------------------------------------------------
# Manifest Schema & Provenance / Leakage Validation
# ---------------------------------------------------------------------------


def compute_text_hash(text: str) -> str:
    """Deterministic SHA256 hash of normalized text for text-disjointness guards."""
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def compute_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Streaming SHA256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ManifestSample:
    """One indexed sample in OpenWriting's multi-dataset JSONL manifest."""

    sample_id: str
    dataset: str
    license_tier: str
    source_provenance: str
    split: str
    writer_id: str | None
    document_id: str
    text_hash: str
    language_or_domain: str
    modality: str
    measured_channels: list[str]
    shard_path: str
    shard_offset: int | None = None
    sha256: str = ""
    num_strokes: int = 0
    num_segments: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if not self.sample_id or not self.sample_id.strip():
            raise ValueError("sample_id must be non-empty")
        if self.license_tier not in VALID_LICENSE_TIERS:
            raise ValueError(f"Invalid license_tier: {self.license_tier!r}")
        if self.source_provenance not in VALID_PROVENANCES:
            raise ValueError(f"Invalid source_provenance: {self.source_provenance!r}")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"Invalid split: {self.split!r}")
        if self.language_or_domain not in VALID_DOMAINS:
            raise ValueError(f"Invalid language_or_domain: {self.language_or_domain!r}")
        if self.modality not in VALID_MODALITIES:
            raise ValueError(f"Invalid modality: {self.modality!r}")

        unknown_ch = set(self.measured_channels) - VALID_CHANNELS
        if unknown_ch:
            raise ValueError(f"Unknown measured_channels: {sorted(unknown_ch)}")
        if self.num_strokes < 0 or self.num_segments < 0:
            raise ValueError("num_strokes and num_segments must be >= 0")

        # HARD PROVENANCE INVARIANT:
        # Synthetic composed documents MUST NEVER claim real_single_writer or attach a real writer_id
        if self.license_tier == "synthetic_composed" and self.source_provenance != "synthetic_composed":
            raise ValueError(
                "license_tier='synthetic_composed' requires source_provenance='synthetic_composed'"
            )
        if self.source_provenance == "synthetic_composed" and self.writer_id is not None:
            raise ValueError(
                "synthetic_composed samples MUST NOT carry a real writer_id (must be None)"
            )
        if self.source_provenance == "real_single_writer" and not self.writer_id:
            raise ValueError(
                "real_single_writer samples MUST specify a non-empty namespaced writer_id"
            )

        # Ensure shard_path does not hardcode local user home directory
        if str(self.shard_path).startswith("/home/"):
            raise ValueError(
                f"shard_path must be relative or Colab/Drive path, not local home path: {self.shard_path!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestSample:
        return cls(**data)


@dataclass
class SplitAuditReport:
    """Result of checking writer/document/text disjointness across manifest splits."""

    passed: bool
    num_samples: int
    writer_leaks: list[str] = field(default_factory=list)
    document_leaks: list[str] = field(default_factory=list)
    text_leaks: list[str] = field(default_factory=list)
    provenance_violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_split_disjointness(samples: Sequence[ManifestSample]) -> SplitAuditReport:
    """Verify strict writer, document, and text disjointness across splits."""
    train_writers: set[str] = set()
    unseen_writer_test: set[str] = set()
    doc_splits: dict[str, set[str]] = {}
    train_texts: set[str] = set()
    unseen_text_test: set[str] = set()
    prov_violations: list[str] = []

    for s in samples:
        doc_splits.setdefault(s.document_id, set()).add(s.split)
        if s.split == "train":
            if s.writer_id:
                train_writers.add(s.writer_id)
            if s.text_hash:
                train_texts.add(s.text_hash)
        elif s.split in ("test_unseen_writer", "test_hidden"):
            if s.writer_id:
                unseen_writer_test.add(s.writer_id)
        if s.split in ("test_unseen_text", "test_hidden") and s.text_hash:
            unseen_text_test.add(s.text_hash)

        if (
            s.metadata.get("constituent_sources")
            and s.source_provenance != "synthetic_composed"
        ):
            prov_violations.append(
                f"{s.sample_id}: has constituent_sources but provenance={s.source_provenance}"
            )

    writer_leaks = sorted(train_writers & unseen_writer_test)
    document_leaks = sorted(
        doc_id for doc_id, splits in doc_splits.items() if len(splits) > 1
    )
    text_leaks = sorted(train_texts & unseen_text_test)
    passed = not (writer_leaks or document_leaks or text_leaks or prov_violations)
    return SplitAuditReport(
        passed=passed,
        num_samples=len(samples),
        writer_leaks=writer_leaks,
        document_leaks=document_leaks,
        text_leaks=text_leaks,
        provenance_violations=prov_violations,
    )


def write_manifest(path: str | Path, samples: Iterable[ManifestSample]) -> int:
    """Atomically write a JSONL manifest file, returning record count."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    count = 0
    with tmp.open("w", encoding="utf-8") as f:
        for sample in samples:
            sample.validate()
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    tmp.replace(target)
    return count


def append_manifest(path: str | Path, samples: Iterable[ManifestSample]) -> int:
    """Append validated records to a JSONL manifest file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("a", encoding="utf-8") as f:
        for sample in samples:
            sample.validate()
            f.write(json.dumps(sample.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def iter_manifest(path: str | Path) -> Iterator[ManifestSample]:
    """Stream ``ManifestSample`` entries from a JSONL manifest."""
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            yield ManifestSample.from_dict(data)


def read_manifest(path: str | Path) -> list[ManifestSample]:
    """Load all ``ManifestSample`` entries from a JSONL manifest."""
    return list(iter_manifest(path))


def summarize_manifest(samples: Sequence[ManifestSample]) -> dict[str, Any]:
    """Aggregate dataset, split, domain, provenance, and channel counts."""
    by_dataset: dict[str, int] = {}
    by_split: dict[str, int] = {}
    by_domain: dict[str, int] = {}
    by_provenance: dict[str, int] = {}
    by_license: dict[str, int] = {}
    by_channel: dict[str, int] = {}
    writers: set[str] = set()

    for s in samples:
        by_dataset[s.dataset] = by_dataset.get(s.dataset, 0) + 1
        by_split[s.split] = by_split.get(s.split, 0) + 1
        by_domain[s.language_or_domain] = by_domain.get(s.language_or_domain, 0) + 1
        by_provenance[s.source_provenance] = by_provenance.get(s.source_provenance, 0) + 1
        by_license[s.license_tier] = by_license.get(s.license_tier, 0) + 1
        for ch in s.measured_channels:
            by_channel[ch] = by_channel.get(ch, 0) + 1
        if s.writer_id:
            writers.add(s.writer_id)

    return {
        "total_samples": len(samples),
        "unique_writers": len(writers),
        "by_dataset": by_dataset,
        "by_split": by_split,
        "by_domain": by_domain,
        "by_provenance": by_provenance,
        "by_license_tier": by_license,
        "measured_channel_counts": by_channel,
    }
