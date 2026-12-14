"""Pluggable adapters for license-gated handwriting datasets.

These datasets are NEVER downloaded automatically. Once an operator obtains
authorization and places approved archives under:
``/content/drive/MyDrive/OpenWriting/approved_archives/<dataset_name>/``
these adapters parse them cleanly into ``RawStroke`` / ``MotorIR`` / ``ManifestSample``
records with zero downstream code changes.

Supported gated datasets:
- ``dcoh_120k``: DCOH-120K online Chinese handwriting JSON archives.
- ``casia_ondo``: CASIA-onDo online multi-region handwritten document archives.
- ``scut_ept``: SCUT-EPT offline Chinese exam-paper text line archives.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from openwriting.data.bezier_fit import (
    BezierFitConfig,
    MotorIR,
    Observation,
    RawStroke,
    fit_strokes_to_motor_ir,
)
from openwriting.data.manifests import (
    DRIVE_DIRS,
    GATED_DATASET_REGISTRY,
    ManifestSample,
    compute_text_hash,
)


class GatedArchiveUnavailableError(FileNotFoundError):
    """Raised when a gated dataset archive has not been placed in approved_archives/."""


@dataclass
class ApprovedArchiveStatus:
    """Availability status for one gated dataset inside ``approved_archives/``."""

    dataset: str
    archive_dir: str
    available: bool
    matched_files: list[str] = field(default_factory=list)
    instructions: str = ""


@dataclass
class GatedOnlineSample:
    """Parsed online sample from DCOH-120K or CASIA-onDo."""

    sample_id: str
    dataset: str
    writer_id: str
    document_id: str
    text: str
    strokes: list[RawStroke]
    domain: str = "zh_prose"
    regions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_motor_ir(
        self,
        *,
        config: BezierFitConfig | None = None,
        seed: int = 0,
    ) -> MotorIR:
        return fit_strokes_to_motor_ir(
            self.strokes,
            config=config,
            source_provenance="real_single_writer",
            seed=seed,
            extra_metadata={
                "dataset": self.dataset,
                "writer_id": self.writer_id,
                "document_id": self.document_id,
                "text": self.text,
            },
        )

    def to_manifest(
        self,
        *,
        split: str,
        shard_path: str,
        num_segments: int = 0,
    ) -> ManifestSample:
        measured = ["geometry"]
        if any(s.t_ms is not None for s in self.strokes):
            measured.extend(["duration", "time_warp"])
        if any(s.pressure is not None for s in self.strokes):
            measured.append("pressure")
        if any(s.tilt_xy is not None for s in self.strokes):
            measured.extend(["tilt_x", "tilt_y"])
        return ManifestSample(
            sample_id=f"{self.dataset}:{self.sample_id}",
            dataset=self.dataset,
            license_tier="gated_approved",
            source_provenance="real_single_writer",
            split=split,
            writer_id=self.writer_id,
            document_id=self.document_id,
            text_hash=compute_text_hash(self.text),
            language_or_domain=self.domain,
            modality="online_motor",
            measured_channels=measured,
            shard_path=shard_path,
            num_strokes=len(self.strokes),
            num_segments=num_segments,
            metadata=dict(self.metadata),
        )


@dataclass
class GatedOfflineLineSample:
    """Parsed offline line sample from SCUT-EPT exam paper archives."""

    sample_id: str
    dataset: str
    writer_id: str
    document_id: str
    text: str
    image_relpath: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_manifest(self, *, split: str, shard_path: str) -> ManifestSample:
        return ManifestSample(
            sample_id=f"{self.dataset}:{self.sample_id}",
            dataset=self.dataset,
            license_tier="gated_approved",
            source_provenance="real_single_writer",
            split=split,
            writer_id=self.writer_id,
            document_id=self.document_id,
            text_hash=compute_text_hash(self.text),
            language_or_domain="mixed",
            modality="offline_image",
            measured_channels=[],
            shard_path=shard_path,
            metadata={"image_relpath": self.image_relpath, **self.metadata},
        )


class GatedDatasetAdapter(ABC):
    """Base interface for gated datasets located in ``approved_archives/``."""

    dataset_name: str
    expected_patterns: tuple[str, ...]

    def __init__(self, archives_root: str | Path | None = None) -> None:
        self.archives_root = Path(archives_root or DRIVE_DIRS["approved_archives"])
        self.dataset_dir = self.archives_root / self.dataset_name

    def check_status(self) -> ApprovedArchiveStatus:
        spec = GATED_DATASET_REGISTRY[self.dataset_name]
        matched: list[str] = []
        if self.dataset_dir.exists():
            for pat in self.expected_patterns:
                matched.extend(
                    str(p.relative_to(self.dataset_dir))
                    for p in sorted(self.dataset_dir.rglob(pat))
                )
        return ApprovedArchiveStatus(
            dataset=self.dataset_name,
            archive_dir=str(self.dataset_dir),
            available=len(matched) > 0,
            matched_files=matched,
            instructions=spec.notes,
        )

    def require_available(self) -> ApprovedArchiveStatus:
        status = self.check_status()
        if not status.available:
            raise GatedArchiveUnavailableError(
                f"Gated dataset '{self.dataset_name}' not found under {self.dataset_dir}. "
                f"{status.instructions}"
            )
        return status

    @abstractmethod
    def iter_samples(self, *, max_samples: int | None = None) -> Iterator[Any]:
        """Yield parsed samples from approved local/Drive archive directory."""


def _parse_json_strokes(
    raw_strokes: list[Any],
    *,
    coord_scale_mm: float = 1.0,
    node_id: int = 0,
) -> list[RawStroke]:
    """Parse flexible stroke JSON layouts: ``[[x, y, t?, p?], ...]`` or ``{"points": [...]}``."""
    out: list[RawStroke] = []
    for sid, entry in enumerate(raw_strokes):
        pts = entry.get("points", []) if isinstance(entry, dict) else entry
        if not pts:
            continue
        if isinstance(pts[0], dict):
            xy = np.asarray([[float(p["x"]), float(p["y"])] for p in pts], dtype=np.float64) * coord_scale_mm
            has_t = all("t" in p and p["t"] is not None for p in pts)
            t_ms = np.asarray([float(p["t"]) for p in pts], dtype=np.float64) if has_t else None
            has_p = all("p" in p and p["p"] is not None for p in pts)
            pressure = np.clip(np.asarray([float(p["p"]) for p in pts], dtype=np.float64), 0.0, 1.0) if has_p else None
        else:
            mat = np.asarray(pts, dtype=np.float64)
            if mat.ndim != 2 or mat.shape[1] < 2:
                continue
            xy = mat[:, :2] * coord_scale_mm
            t_ms = mat[:, 2] if mat.shape[1] >= 3 else None
            pressure = np.clip(mat[:, 3], 0.0, 1.0) if mat.shape[1] >= 4 else None

        out.append(
            RawStroke(
                xy=xy,
                t_ms=t_ms,
                pressure=pressure,
                tilt_xy=None,
                nib_angle=None,
                pen_down=True,
                node_id=node_id,
                stroke_id=sid,
                geometry_obs=int(Observation.MEASURED),
                timing_obs=int(Observation.MEASURED) if t_ms is not None else int(Observation.UNAVAILABLE),
                pressure_obs=int(Observation.MEASURED) if pressure is not None else int(Observation.UNAVAILABLE),
                tilt_obs=int(Observation.UNAVAILABLE),
                nib_angle_obs=int(Observation.UNAVAILABLE),
            )
        )
    return out


class Dcoh120kAdapter(GatedDatasetAdapter):
    """Adapter for approved DCOH-120K JSON / JSONL online handwriting archives."""

    dataset_name = "dcoh_120k"
    expected_patterns = ("*.json", "*.jsonl")

    def __init__(
        self,
        archives_root: str | Path | None = None,
        *,
        coord_scale_mm: float = 0.05,
    ) -> None:
        super().__init__(archives_root)
        self.coord_scale_mm = float(coord_scale_mm)

    def _parse_record(self, obj: dict[str, Any], default_id: str) -> GatedOnlineSample:
        raw_wid = str(obj.get("writer_id") or obj.get("writer") or "unknown")
        wid = raw_wid if raw_wid.startswith("dcoh_120k:") else f"dcoh_120k:{raw_wid}"
        text = str(obj.get("text") or obj.get("character") or obj.get("label") or "")
        sample_id = str(obj.get("sample_id") or obj.get("id") or default_id)
        doc_id = str(obj.get("document_id") or obj.get("page_id") or f"dcoh_120k:{sample_id}")
        strokes = _parse_json_strokes(obj.get("strokes", []), coord_scale_mm=self.coord_scale_mm)
        return GatedOnlineSample(
            sample_id=sample_id,
            dataset=self.dataset_name,
            writer_id=wid,
            document_id=doc_id,
            text=text,
            strokes=strokes,
            domain="zh_char" if len(text) <= 1 else "zh_prose",
            metadata={"device": obj.get("device", "unknown")},
        )

    def iter_samples(self, *, max_samples: int | None = None) -> Iterator[GatedOnlineSample]:
        self.require_available()
        count = 0
        files = sorted(
            list(self.dataset_dir.rglob("*.jsonl")) + list(self.dataset_dir.rglob("*.json"))
        )
        for fp in files:
            if fp.suffix == ".jsonl":
                with fp.open("r", encoding="utf-8") as f:
                    for idx, line in enumerate(f):
                        if not line.strip():
                            continue
                        yield self._parse_record(json.loads(line), f"{fp.stem}_{idx}")
                        count += 1
                        if max_samples is not None and count >= max_samples:
                            return
            else:
                payload = json.loads(fp.read_text(encoding="utf-8"))
                records = payload if isinstance(payload, list) else payload.get("samples", [payload])
                for idx, rec in enumerate(records):
                    yield self._parse_record(rec, f"{fp.stem}_{idx}")
                    count += 1
                    if max_samples is not None and count >= max_samples:
                        return


class CasiaOnDoAdapter(GatedDatasetAdapter):
    """Adapter for approved CASIA-onDo online multi-region handwritten documents."""

    dataset_name = "casia_ondo"
    expected_patterns = ("*.json", "*.jsonl")

    def __init__(
        self,
        archives_root: str | Path | None = None,
        *,
        coord_scale_mm: float = 0.05,
    ) -> None:
        super().__init__(archives_root)
        self.coord_scale_mm = float(coord_scale_mm)

    def iter_samples(self, *, max_samples: int | None = None) -> Iterator[GatedOnlineSample]:
        self.require_available()
        count = 0
        files = sorted(
            list(self.dataset_dir.rglob("*.json")) + list(self.dataset_dir.rglob("*.jsonl"))
        )
        for fp in files:
            raw_items: list[dict[str, Any]]
            if fp.suffix == ".jsonl":
                raw_items = [json.loads(ln) for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            else:
                data = json.loads(fp.read_text(encoding="utf-8"))
                raw_items = data if isinstance(data, list) else [data]

            for idx, doc in enumerate(raw_items):
                raw_wid = str(doc.get("writer_id") or fp.stem.split("_")[0])
                wid = raw_wid if raw_wid.startswith("casia_ondo:") else f"casia_ondo:{raw_wid}"
                doc_id = str(doc.get("document_id") or f"casia_ondo:{fp.stem}_{idx}")
                regions = list(doc.get("regions", []))
                all_strokes: list[RawStroke] = []
                texts: list[str] = []
                if regions:
                    for r_idx, reg in enumerate(regions):
                        if reg.get("text"):
                            texts.append(str(reg["text"]))
                        reg_strokes = _parse_json_strokes(
                            reg.get("strokes", []),
                            coord_scale_mm=self.coord_scale_mm,
                            node_id=r_idx,
                        )
                        for st in reg_strokes:
                            st.stroke_id = len(all_strokes)
                            all_strokes.append(st)
                else:
                    texts.append(str(doc.get("text", "")))
                    all_strokes = _parse_json_strokes(
                        doc.get("strokes", []),
                        coord_scale_mm=self.coord_scale_mm,
                    )

                yield GatedOnlineSample(
                    sample_id=str(doc.get("sample_id") or f"{fp.stem}_{idx}"),
                    dataset=self.dataset_name,
                    writer_id=wid,
                    document_id=doc_id,
                    text="\n".join(t for t in texts if t),
                    strokes=all_strokes,
                    domain="mixed",
                    regions=regions,
                    metadata={"num_regions": len(regions)},
                )
                count += 1
                if max_samples is not None and count >= max_samples:
                    return


class ScutEptAdapter(GatedDatasetAdapter):
    """Adapter for approved SCUT-EPT offline Chinese exam-paper line archives."""

    dataset_name = "scut_ept"
    expected_patterns = ("*.txt", "*.jsonl", "*.json")

    def iter_samples(self, *, max_samples: int | None = None) -> Iterator[GatedOfflineLineSample]:
        self.require_available()
        count = 0
        # Support standard tab-separated annotation files: `<rel_img_path>\t<text>[\t<writer_id>]`
        # or JSONL index files: `{"image": ..., "text": ..., "writer_id": ...}`
        index_files = sorted(
            list(self.dataset_dir.rglob("*.jsonl")) + list(self.dataset_dir.rglob("*.txt"))
        )
        for fp in index_files:
            with fp.open("r", encoding="utf-8") as f:
                for line_no, raw_line in enumerate(f):
                    line = raw_line.strip()
                    if not line:
                        continue
                    if fp.suffix == ".jsonl":
                        obj = json.loads(line)
                        img_rel = str(obj["image"])
                        text = str(obj["text"])
                        raw_wid = str(obj.get("writer_id") or Path(img_rel).stem.split("_")[0])
                        page_id = str(obj.get("document_id") or Path(img_rel).parent.name or fp.stem)
                    else:
                        parts = line.split("\t")
                        if len(parts) < 2:
                            continue
                        img_rel = parts[0].strip()
                        text = parts[1].strip()
                        raw_wid = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else Path(img_rel).stem.split("_")[0]
                        page_id = Path(img_rel).parent.name or fp.stem

                    wid = raw_wid if raw_wid.startswith("scut_ept:") else f"scut_ept:{raw_wid}"
                    yield GatedOfflineLineSample(
                        sample_id=f"{fp.stem}_{line_no}",
                        dataset=self.dataset_name,
                        writer_id=wid,
                        document_id=f"scut_ept:{page_id}",
                        text=text,
                        image_relpath=img_rel,
                        metadata={"index_file": fp.name},
                    )
                    count += 1
                    if max_samples is not None and count >= max_samples:
                        return


GATED_ADAPTER_CLASSES: dict[str, type[GatedDatasetAdapter]] = {
    "dcoh_120k": Dcoh120kAdapter,
    "casia_ondo": CasiaOnDoAdapter,
    "scut_ept": ScutEptAdapter,
}


def get_gated_adapter(
    dataset_name: str,
    archives_root: str | Path | None = None,
    **kwargs: Any,
) -> GatedDatasetAdapter:
    """Instantiate the registered gated dataset adapter by name."""
    if dataset_name not in GATED_ADAPTER_CLASSES:
        raise KeyError(
            f"Unknown gated dataset {dataset_name!r}. Supported: {sorted(GATED_ADAPTER_CLASSES)}"
        )
    return GATED_ADAPTER_CLASSES[dataset_name](archives_root=archives_root, **kwargs)


def inspect_all_gated_archives(
    archives_root: str | Path | None = None,
) -> dict[str, ApprovedArchiveStatus]:
    """Return non-destructive availability status for all gated datasets."""
    return {
        name: cls(archives_root=archives_root).check_status()
        for name, cls in GATED_ADAPTER_CLASSES.items()
    }
