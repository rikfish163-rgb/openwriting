"""MakeMeAHanzi JSONL parsers (graphics.txt & dictionary.txt) and MotorIR builder.

MakeMeAHanzi coordinates live in an SVG font grid ``[0, 1024] x [-124, 900]``
with ``+Y UP`` (baseline at 0, ascender at 900). This module flips Y cleanly to
OpenWriting's physical millimeter convention (top-left origin, ``+Y DOWN``) and
tags canonical stroke skeletons honestly as ``source_provenance = "canonical_template"``
with ``Observation.INFERRED`` geometry and ``Observation.UNAVAILABLE`` timing/pressure/tilt.
"""

from __future__ import annotations

import json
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

MAKEMEAHANZI_EM_UNITS = 1024.0
MAKEMEAHANZI_TOP_Y = 900.0


@dataclass
class MakeMeAHanziGlyph:
    """Canonical stroke entry from MakeMeAHanzi ``graphics.txt``."""

    character: str
    strokes_svg: list[str]
    medians: list[np.ndarray]  # Each: (T_i, 2) float64 in original SVG space (+Y up)

    def to_raw_strokes(
        self,
        *,
        em_size_mm: float = 10.0,
        origin_mm: tuple[float, float] = (0.0, 0.0),
        node_id: int = 0,
        geometry_obs: int = int(Observation.INFERRED),
    ) -> list[RawStroke]:
        """Convert SVG median trajectories (+Y up) into physical mm (+Y down)."""
        scale = float(em_size_mm) / MAKEMEAHANZI_EM_UNITS
        ox, oy = float(origin_mm[0]), float(origin_mm[1])
        out: list[RawStroke] = []
        for sid, med in enumerate(self.medians):
            arr = np.asarray(med, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) == 0:
                continue
            xy_mm = np.empty_like(arr, dtype=np.float64)
            xy_mm[:, 0] = arr[:, 0] * scale + ox
            xy_mm[:, 1] = (MAKEMEAHANZI_TOP_Y - arr[:, 1]) * scale + oy
            out.append(
                RawStroke(
                    xy=xy_mm,
                    t_ms=None,
                    pressure=None,
                    tilt_xy=None,
                    nib_angle=None,
                    pen_down=True,
                    node_id=node_id,
                    stroke_id=sid,
                    geometry_obs=int(geometry_obs),
                    timing_obs=int(Observation.UNAVAILABLE),
                    pressure_obs=int(Observation.UNAVAILABLE),
                    tilt_obs=int(Observation.UNAVAILABLE),
                    nib_angle_obs=int(Observation.UNAVAILABLE),
                )
            )
        return out

    def to_motor_ir(
        self,
        *,
        em_size_mm: float = 10.0,
        origin_mm: tuple[float, float] = (0.0, 0.0),
        node_id: int = 0,
        config: BezierFitConfig | None = None,
        seed: int = 0,
    ) -> MotorIR:
        """Fit canonical MakeMeAHanzi medians into a Contract v1.0 ``MotorIR``."""
        raw_strokes = self.to_raw_strokes(
            em_size_mm=em_size_mm,
            origin_mm=origin_mm,
            node_id=node_id,
        )
        return fit_strokes_to_motor_ir(
            raw_strokes,
            config=config,
            source_provenance="canonical_template",
            seed=seed,
            extra_metadata={
                "dataset": "makemeahanzi",
                "character": self.character,
                "num_canonical_strokes": len(self.medians),
            },
        )


@dataclass
class MakeMeAHanziDictEntry:
    """Dictionary & IDS decomposition entry from MakeMeAHanzi ``dictionary.txt``."""

    character: str
    definition: str = ""
    pinyin: list[str] = field(default_factory=list)
    decomposition: str = ""
    radical: str = ""
    etymology: dict[str, Any] = field(default_factory=dict)
    matches: list[Any] = field(default_factory=list)


def iter_graphics_jsonl(
    path: str | Path, *, max_entries: int | None = None
) -> Iterator[MakeMeAHanziGlyph]:
    """Stream ``MakeMeAHanziGlyph`` records from ``graphics.txt`` JSONL."""
    count = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on line {line_no} of {path}: {exc}") from exc

            char = str(obj["character"])
            strokes_svg = list(obj.get("strokes", []))
            medians = [
                np.asarray(m, dtype=np.float64)
                for m in obj.get("medians", [])
                if len(m) > 0
            ]
            yield MakeMeAHanziGlyph(
                character=char,
                strokes_svg=strokes_svg,
                medians=medians,
            )
            count += 1
            if max_entries is not None and count >= max_entries:
                break


def load_graphics_jsonl(
    path: str | Path, *, max_entries: int | None = None
) -> dict[str, MakeMeAHanziGlyph]:
    """Load MakeMeAHanzi ``graphics.txt`` indexed by Unicode character."""
    return {g.character: g for g in iter_graphics_jsonl(path, max_entries=max_entries)}


def iter_dictionary_jsonl(
    path: str | Path, *, max_entries: int | None = None
) -> Iterator[MakeMeAHanziDictEntry]:
    """Stream ``MakeMeAHanziDictEntry`` records from ``dictionary.txt`` JSONL."""
    count = 0
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Malformed JSON on line {line_no} of {path}: {exc}") from exc

            yield MakeMeAHanziDictEntry(
                character=str(obj["character"]),
                definition=str(obj.get("definition", "")),
                pinyin=list(obj.get("pinyin", [])),
                decomposition=str(obj.get("decomposition", "")),
                radical=str(obj.get("radical", "")),
                etymology=dict(obj.get("etymology") or {}),
                matches=list(obj.get("matches") or []),
            )
            count += 1
            if max_entries is not None and count >= max_entries:
                break


def load_dictionary_jsonl(
    path: str | Path, *, max_entries: int | None = None
) -> dict[str, MakeMeAHanziDictEntry]:
    """Load MakeMeAHanzi ``dictionary.txt`` indexed by Unicode character."""
    return {e.character: e for e in iter_dictionary_jsonl(path, max_entries=max_entries)}


def makemeahanzi_to_manifest(
    glyph: MakeMeAHanziGlyph,
    *,
    shard_path: str,
    split: str = "train",
    num_segments: int = 0,
    dict_entry: MakeMeAHanziDictEntry | None = None,
) -> ManifestSample:
    """Create a validated ``ManifestSample`` for a canonical MakeMeAHanzi glyph."""
    meta: dict[str, Any] = {"character": glyph.character}
    if dict_entry is not None:
        meta["decomposition"] = dict_entry.decomposition
        meta["radical"] = dict_entry.radical
    return ManifestSample(
        sample_id=f"makemeahanzi:{ord(glyph.character):04x}",
        dataset="makemeahanzi",
        license_tier="open_downloadable",
        source_provenance="canonical_template",
        split=split,
        writer_id=None,
        document_id=f"makemeahanzi:{ord(glyph.character):04x}",
        text_hash=compute_text_hash(glyph.character),
        language_or_domain="zh_char",
        modality="canonical_stroke",
        measured_channels=[],  # Canonical templates have NO measured human dynamics
        shard_path=shard_path,
        num_strokes=len(glyph.medians),
        num_segments=num_segments,
        metadata=meta,
    )
