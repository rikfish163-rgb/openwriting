"""Google Research MathWriting InkML parser and MotorIR converter.

Supports parsing individual ``.inkml`` files, raw XML strings, directory trees,
and streaming directly from ``mathwriting-2024.tgz`` without extracting 2.9 GB
onto disk. Preserves MathWriting's REAL measured timestamps (``Observation.MEASURED``
for geometry, duration, time_warp) while marking unobserved pressure/tilt/nib_angle
as ``Observation.UNAVAILABLE``.
"""

from __future__ import annotations

import tarfile
import xml.etree.ElementTree as ET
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
from openwriting.data.manifests import ManifestSample, compute_text_hash


@dataclass
class MathWritingTrace:
    """Single InkML trace with raw coordinates and optional measured channels."""

    trace_id: str
    xy: np.ndarray  # (T, 2) float64
    t_ms: np.ndarray | None = None  # (T,) float64 in milliseconds
    pressure: np.ndarray | None = None
    tilt_xy: np.ndarray | None = None


@dataclass
class MathWritingSample:
    """Parsed MathWriting InkML mathematical expression."""

    sample_id: str
    label: str
    normalized_label: str
    split_tag: str
    creation_method: str
    traces: list[MathWritingTrace]
    annotations: dict[str, str] = field(default_factory=dict)
    writer_id: str | None = None
    source_file: str = ""

    def to_raw_strokes(
        self,
        *,
        target_height_mm: float = 12.0,
        coord_scale_mm: float | None = None,
        origin_mm: tuple[float, float] = (0.0, 0.0),
        node_id: int = 0,
    ) -> list[RawStroke]:
        """Normalize trace coordinates to physical mm (+Y down) preserving timing."""
        valid = [tr for tr in self.traces if len(tr.xy) > 0]
        if not valid:
            return []

        all_pts = np.concatenate([tr.xy for tr in valid], axis=0)
        xy_min = np.min(all_pts, axis=0)
        xy_max = np.max(all_pts, axis=0)
        span = xy_max - xy_min

        if coord_scale_mm is not None:
            scale = float(coord_scale_mm)
        else:
            ref_span = max(float(span[1]), 0.20 * float(span[0]), 1.0)
            scale = float(target_height_mm) / ref_span

        ox, oy = float(origin_mm[0]), float(origin_mm[1])
        strokes: list[RawStroke] = []
        for sid, tr in enumerate(valid):
            xy_mm = (tr.xy - xy_min[None, :]) * scale
            xy_mm[:, 0] += ox
            xy_mm[:, 1] += oy

            has_t = tr.t_ms is not None and len(tr.t_ms) == len(tr.xy)
            has_p = tr.pressure is not None and len(tr.pressure) == len(tr.xy)
            has_tilt = tr.tilt_xy is not None and len(tr.tilt_xy) == len(tr.xy)

            strokes.append(
                RawStroke(
                    xy=xy_mm,
                    t_ms=tr.t_ms.copy() if has_t and tr.t_ms is not None else None,
                    pressure=tr.pressure.copy() if has_p and tr.pressure is not None else None,
                    tilt_xy=tr.tilt_xy.copy() if has_tilt and tr.tilt_xy is not None else None,
                    nib_angle=None,
                    pen_down=True,
                    node_id=node_id,
                    stroke_id=sid,
                    geometry_obs=int(Observation.MEASURED),
                    timing_obs=int(Observation.MEASURED) if has_t else int(Observation.UNAVAILABLE),
                    pressure_obs=int(Observation.MEASURED) if has_p else int(Observation.UNAVAILABLE),
                    tilt_obs=int(Observation.MEASURED) if has_tilt else int(Observation.UNAVAILABLE),
                    nib_angle_obs=int(Observation.UNAVAILABLE),
                )
            )
        return strokes

    def to_motor_ir(
        self,
        *,
        target_height_mm: float = 12.0,
        coord_scale_mm: float | None = None,
        origin_mm: tuple[float, float] = (0.0, 0.0),
        node_id: int = 0,
        config: BezierFitConfig | None = None,
        seed: int = 0,
    ) -> MotorIR:
        """Fit MathWriting expression into Contract v1.0 ``MotorIR``."""
        raw_strokes = self.to_raw_strokes(
            target_height_mm=target_height_mm,
            coord_scale_mm=coord_scale_mm,
            origin_mm=origin_mm,
            node_id=node_id,
        )
        provenance = "real_single_writer" if self.writer_id else "real_anonymous"
        return fit_strokes_to_motor_ir(
            raw_strokes,
            config=config,
            source_provenance=provenance,
            seed=seed,
            extra_metadata={
                "dataset": "mathwriting",
                "sample_id": self.sample_id,
                "label": self.label,
                "normalized_label": self.normalized_label,
                "split_tag": self.split_tag,
                "creation_method": self.creation_method,
            },
        )


def _strip_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def _parse_trace_format(root: ET.Element) -> tuple[list[str], dict[str, str]]:
    """Extract ordered channel names and units from ``<traceFormat>``."""
    channels: list[str] = []
    units: dict[str, str] = {}
    for elem in root.iter():
        if _strip_ns(elem.tag) == "traceFormat":
            for child in elem:
                if _strip_ns(child.tag) == "channel":
                    name = (child.attrib.get("name") or "").strip().upper()
                    if name:
                        channels.append(name)
                        if "units" in child.attrib:
                            units[name] = child.attrib["units"].strip().lower()
            if channels:
                break
    return channels, units


def _convert_timestamps_to_ms(t_raw: np.ndarray, unit: str | None) -> np.ndarray:
    """Convert raw InkML timestamps to milliseconds cleanly."""
    if unit in ("ms", "msec", "millisecond", "milliseconds"):
        return t_raw.astype(np.float64)
    if unit in ("s", "sec", "second", "seconds"):
        return t_raw.astype(np.float64) * 1000.0
    if unit in ("us", "usec", "microsecond", "microseconds"):
        return t_raw.astype(np.float64) * 1e-3
    # Heuristic when InkML omits units: MathWriting often stores seconds (dt ~ 0.008..0.05)
    diffs = np.diff(t_raw)
    pos_diffs = diffs[diffs > 0]
    span = float(t_raw[-1] - t_raw[0]) if len(t_raw) >= 2 else 0.0
    if len(pos_diffs) > 0 and float(np.median(pos_diffs)) < 0.5 and span < 600.0:
        return t_raw.astype(np.float64) * 1000.0
    return t_raw.astype(np.float64)


def parse_inkml_string(xml_text: str, *, source_file: str = "") -> MathWritingSample:
    """Parse a MathWriting InkML XML string into ``MathWritingSample``."""
    root = ET.fromstring(xml_text)

    annotations: dict[str, str] = {}
    for elem in root.iter():
        if _strip_ns(elem.tag) == "annotation":
            key = elem.attrib.get("type", "").strip()
            val = (elem.text or "").strip()
            if key:
                annotations[key] = val

    channels, units = _parse_trace_format(root)
    ch_index = {name: i for i, name in enumerate(channels)}

    traces: list[MathWritingTrace] = []
    for idx, elem in enumerate(root.iter()):
        if _strip_ns(elem.tag) != "trace":
            continue
        raw_text = (elem.text or "").strip()
        if not raw_text:
            continue
        rows: list[list[float]] = []
        for token in raw_text.split(","):
            parts = token.strip().split()
            if len(parts) < 2:
                continue
            rows.append([float(v) for v in parts])
        if not rows:
            continue

        ncols = min(len(r) for r in rows)
        mat = np.asarray([r[:ncols] for r in rows], dtype=np.float64)

        ix = ch_index.get("X", 0)
        iy = ch_index.get("Y", 1)
        if ix >= ncols or iy >= ncols:
            ix, iy = 0, 1
        xy = mat[:, [ix, iy]]

        # Timing channel: explicit T in traceFormat OR default 3rd column in MathWriting
        t_ms: np.ndarray | None = None
        if "T" in ch_index and ch_index["T"] < ncols:
            t_ms = _convert_timestamps_to_ms(mat[:, ch_index["T"]], units.get("T"))
        elif not channels and ncols >= 3:
            t_ms = _convert_timestamps_to_ms(mat[:, 2], None)

        pressure: np.ndarray | None = None
        for pname in ("F", "P", "PRESSURE"):
            if pname in ch_index and ch_index[pname] < ncols:
                p_vals = mat[:, ch_index[pname]]
                if np.max(p_vals) > 1.0:
                    p_vals = p_vals / max(float(np.max(p_vals)), 1.0)
                pressure = np.clip(p_vals, 0.0, 1.0)
                break

        tilt_xy: np.ndarray | None = None
        if "TX" in ch_index and "TY" in ch_index and max(ch_index["TX"], ch_index["TY"]) < ncols:
            tilt_xy = mat[:, [ch_index["TX"], ch_index["TY"]]]

        traces.append(
            MathWritingTrace(
                trace_id=elem.attrib.get("id", str(idx)),
                xy=xy,
                t_ms=t_ms,
                pressure=pressure,
                tilt_xy=tilt_xy,
            )
        )

    sample_id = (
        annotations.get("sampleId")
        or annotations.get("sample_id")
        or Path(source_file).stem
        or "mathwriting_sample"
    )
    label = annotations.get("label", "")
    norm_label = annotations.get("normalizedLabel", label)
    split_tag = annotations.get("splitTagOriginal", annotations.get("split", "train"))
    creation = annotations.get("inkCreationMethod", "human")
    writer_id = annotations.get("writerId") or None
    if writer_id:
        writer_id = f"mathwriting:{writer_id}"

    return MathWritingSample(
        sample_id=sample_id,
        label=label,
        normalized_label=norm_label,
        split_tag=split_tag,
        creation_method=creation,
        traces=traces,
        annotations=annotations,
        writer_id=writer_id,
        source_file=source_file,
    )


def parse_inkml_file(path: str | Path) -> MathWritingSample:
    """Read and parse a single ``.inkml`` file."""
    p = Path(path)
    return parse_inkml_string(p.read_text(encoding="utf-8"), source_file=p.name)


def iter_mathwriting_dir(
    root_dir: str | Path,
    *,
    max_samples: int | None = None,
) -> Iterator[MathWritingSample]:
    """Stream ``MathWritingSample`` objects from a directory tree of ``.inkml`` files."""
    count = 0
    for inkml_path in sorted(Path(root_dir).rglob("*.inkml")):
        yield parse_inkml_file(inkml_path)
        count += 1
        if max_samples is not None and count >= max_samples:
            break


def iter_mathwriting_tgz(
    tgz_path: str | Path,
    *,
    split_prefix: str | None = None,
    max_samples: int | None = None,
) -> Iterator[MathWritingSample]:
    """Stream ``.inkml`` entries directly from ``mathwriting-2024.tgz`` without extraction."""
    count = 0
    with tarfile.open(tgz_path, mode="r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".inkml"):
                continue
            if split_prefix and split_prefix not in member.name:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            xml_text = fh.read().decode("utf-8", errors="replace")
            yield parse_inkml_string(xml_text, source_file=member.name)
            count += 1
            if max_samples is not None and count >= max_samples:
                break


def mathwriting_sample_to_manifest(
    sample: MathWritingSample,
    *,
    split: str,
    shard_path: str,
    num_segments: int = 0,
    sha256: str = "",
) -> ManifestSample:
    """Create a validated ``ManifestSample`` for a MathWriting InkML expression."""
    has_timing = any(tr.t_ms is not None and len(tr.t_ms) >= 2 for tr in sample.traces)
    measured = ["geometry"]
    if has_timing:
        measured.extend(["duration", "time_warp"])
    if any(tr.pressure is not None for tr in sample.traces):
        measured.append("pressure")
    if any(tr.tilt_xy is not None for tr in sample.traces):
        measured.extend(["tilt_x", "tilt_y"])

    provenance = "real_single_writer" if sample.writer_id else "real_anonymous"
    return ManifestSample(
        sample_id=f"mathwriting:{sample.sample_id}",
        dataset="mathwriting",
        license_tier="open_downloadable",
        source_provenance=provenance,
        split=split,
        writer_id=sample.writer_id,
        document_id=f"mathwriting:{sample.sample_id}",
        text_hash=compute_text_hash(sample.normalized_label or sample.label),
        language_or_domain="math",
        modality="online_motor",
        measured_channels=measured,
        shard_path=shard_path,
        sha256=sha256,
        num_strokes=len(sample.traces),
        num_segments=num_segments,
        metadata={
            "label": sample.label,
            "normalized_label": sample.normalized_label,
            "split_tag": sample.split_tag,
            "creation_method": sample.creation_method,
        },
    )
