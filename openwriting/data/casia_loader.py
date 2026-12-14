"""Parsers and writers for CASIA binary handwriting formats (.pot, .gnt, .dgrl).

Formats supported:
- ``.pot`` (CASIA-OLHWDB online isolated characters): measured 2D geometry,
  UNAVAILABLE timing/pressure/tilt (NEVER fabricated as MEASURED).
- ``.gnt`` (CASIA-HWDB offline isolated characters): grayscale character bitmaps.
- ``.dgrl`` (CASIA-HWDB2 offline handwritten document text lines): page-level
  bounding boxes, transcriptions, and 1-bit/8-bit line bitmaps.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from openwriting.data.bezier_fit import (
    BezierFitConfig,
    MotorIR,
    Observation,
    RawStroke,
    fit_strokes_to_motor_ir,
)
from openwriting.data.manifests import ManifestSample, compute_text_hash


# ---------------------------------------------------------------------------
# Tag decoding helpers (GBK / GB18030 / ASCII)
# ---------------------------------------------------------------------------


def decode_pot_tag_code(tag_code: int, encoding: str = "gb18030") -> str:
    """Decode NLPR CASIA ``.pot`` uint32 ``tag_code`` (big-endian GBK packed in uint32)."""
    if tag_code == 0:
        return ""
    if tag_code < 0x100:
        return bytes([tag_code]).decode("ascii", errors="replace")
    if tag_code <= 0xFFFF:
        return struct.pack(">H", tag_code).decode(encoding, errors="replace")
    return struct.pack(">I", tag_code).lstrip(b"\x00").decode(encoding, errors="replace")


def decode_casia_tag(raw_bytes: bytes, encoding: str = "gb18030") -> str:
    """Decode raw 2-byte/multi-byte CASIA ``.gnt``/``.dgrl`` tag bytes (big-endian GBK)."""
    stripped = raw_bytes.rstrip(b"\x00\xff").lstrip(b"\x00")
    if not stripped:
        return ""
    if len(stripped) == 1 and stripped[0] < 0x80:
        return stripped.decode("ascii", errors="replace")
    return stripped.decode(encoding, errors="replace")


def encode_casia_tag(char: str, width: int = 2, encoding: str = "gb18030") -> bytes:
    """Encode a character into CASIA binary tag bytes padded with null bytes."""
    raw = char.encode(encoding)[:width]
    return raw.ljust(width, b"\x00")


# ---------------------------------------------------------------------------
# .pot (CASIA-OLHWDB online isolated character trajectories)
# ---------------------------------------------------------------------------


@dataclass
class PotSample:
    """One online character sample parsed from a CASIA-OLHWDB ``.pot`` file."""

    tag: str
    strokes: list[np.ndarray]  # Each element: (T_i, 2) float64 in raw tablet units (+Y down)
    writer_id: str | None = None
    sample_index: int = 0
    source_file: str = ""

    def to_raw_strokes(
        self,
        *,
        target_height_mm: float = 10.0,
        coord_scale_mm: float | None = None,
        origin_mm: tuple[float, float] = (0.0, 0.0),
        node_id: int = 0,
    ) -> list[RawStroke]:
        """Convert tablet coordinates to mm ``RawStroke`` list (NO fabricated timing)."""
        valid = [np.asarray(st, dtype=np.float64) for st in self.strokes if len(st) > 0]
        if not valid:
            return []
        all_pts = np.concatenate(valid, axis=0)
        xy_min = np.min(all_pts, axis=0)
        xy_max = np.max(all_pts, axis=0)
        span = xy_max - xy_min

        if coord_scale_mm is not None:
            scale = float(coord_scale_mm)
        else:
            ref_span = max(float(span[1]), 0.25 * float(span[0]), 1.0)
            scale = float(target_height_mm) / ref_span

        ox, oy = float(origin_mm[0]), float(origin_mm[1])
        out: list[RawStroke] = []
        for sid, st in enumerate(valid):
            xy_mm = (st - xy_min[None, :]) * scale
            xy_mm[:, 0] += ox
            xy_mm[:, 1] += oy
            out.append(
                RawStroke(
                    xy=xy_mm,
                    t_ms=None,  # CASIA-OLHWDB .pot does NOT contain timestamps!
                    pressure=None,
                    tilt_xy=None,
                    nib_angle=None,
                    pen_down=True,
                    node_id=node_id,
                    stroke_id=sid,
                    geometry_obs=int(Observation.MEASURED),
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
        target_height_mm: float = 10.0,
        coord_scale_mm: float | None = None,
        origin_mm: tuple[float, float] = (0.0, 0.0),
        node_id: int = 0,
        config: BezierFitConfig | None = None,
        seed: int = 0,
    ) -> MotorIR:
        """Fit CASIA `.pot` strokes to ``MotorIR`` with honest provenance masks."""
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
                "dataset": "casia_olhwdb",
                "tag": self.tag,
                "writer_id": self.writer_id,
            },
        )


def _infer_casia_writer_id(path: Path, dataset_prefix: str) -> str:
    stem = path.stem.split("-")[0]
    return f"{dataset_prefix}:{stem}"


def iter_pot_file(
    path: str | Path,
    *,
    writer_id: str | None = None,
    max_samples: int | None = None,
) -> Iterator[PotSample]:
    """Stream ``PotSample`` records from a CASIA-OLHWDB ``.pot`` binary file."""
    p = Path(path)
    wid = writer_id or _infer_casia_writer_id(p, "casia_olhwdb")
    count = 0

    with p.open("rb") as f:
        while True:
            hdr = f.read(8)
            if not hdr:
                break
            if len(hdr) < 8:
                raise ValueError(f"Truncated .pot header in {p} at sample {count}")
            sample_size, tag_code, _stroke_num = struct.unpack("<HIH", hdr)
            if sample_size < 8:
                raise ValueError(f"Invalid .pot sample_size={sample_size} in {p}")
            body_len = sample_size - 8
            body = f.read(body_len)
            if len(body) < body_len:
                raise ValueError(f"Truncated .pot body in {p} at sample {count}")

            tag = decode_pot_tag_code(tag_code)

            n_pairs = len(body) // 4
            coords = np.frombuffer(body[: n_pairs * 4], dtype="<i2").reshape(n_pairs, 2)

            strokes: list[np.ndarray] = []
            current: list[tuple[int, int]] = []
            for x, y in coords:
                xi, yi = int(x), int(y)
                if xi == -1 and yi == 0:
                    if current:
                        strokes.append(np.asarray(current, dtype=np.float64))
                        current = []
                elif xi == -1 and yi == -1:
                    if current:
                        strokes.append(np.asarray(current, dtype=np.float64))
                        current = []
                    break
                else:
                    current.append((xi, yi))
            if current:
                strokes.append(np.asarray(current, dtype=np.float64))

            yield PotSample(
                tag=tag,
                strokes=strokes,
                writer_id=wid,
                sample_index=count,
                source_file=p.name,
            )
            count += 1
            if max_samples is not None and count >= max_samples:
                break


def read_pot_file(
    path: str | Path,
    *,
    writer_id: str | None = None,
    max_samples: int | None = None,
) -> list[PotSample]:
    """Read all (or up to ``max_samples``) samples from a ``.pot`` file."""
    return list(iter_pot_file(path, writer_id=writer_id, max_samples=max_samples))


def write_pot_file(path: str | Path, samples: Sequence[PotSample]) -> Path:
    """Write ``PotSample`` records in standard NLPR CASIA ``.pot`` binary format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as f:
        for sample in samples:
            gbk = sample.tag.encode("gb18030")
            if len(gbk) == 1:
                tag_code = gbk[0]
            elif len(gbk) >= 2:
                # Official NLPR little-endian dword of big-endian 2-byte GBK
                tag_code = (gbk[0] << 8) | gbk[1]
            else:
                tag_code = 0

            pairs: list[tuple[int, int]] = []
            for st in sample.strokes:
                arr = np.asarray(st, dtype=np.float64)
                if len(arr) == 0:
                    continue
                for pt in arr:
                    pairs.append((int(round(pt[0])), int(round(pt[1]))))
                pairs.append((-1, 0))
            pairs.append((-1, -1))

            body = np.asarray(pairs, dtype="<i2").tobytes()
            sample_size = 8 + len(body)
            if sample_size > 65535:
                raise ValueError(f"Sample exceeds uint16 .pot record limit: {sample_size} bytes")
            hdr = struct.pack("<HIH", sample_size, tag_code, len(sample.strokes))
            f.write(hdr)
            f.write(body)
    return target


# ---------------------------------------------------------------------------
# .gnt (CASIA-HWDB offline isolated character grayscale bitmaps)
# ---------------------------------------------------------------------------


@dataclass
class GntSample:
    """One offline isolated character image from a CASIA-HWDB ``.gnt`` file."""

    tag: str
    width: int
    height: int
    image: np.ndarray  # (height, width) uint8 grayscale (255=bg, 0=ink)
    writer_id: str | None = None
    sample_index: int = 0
    source_file: str = ""


def iter_gnt_file(
    path: str | Path,
    *,
    writer_id: str | None = None,
    max_samples: int | None = None,
) -> Iterator[GntSample]:
    """Stream ``GntSample`` records from a CASIA-HWDB ``.gnt`` binary file."""
    p = Path(path)
    wid = writer_id or _infer_casia_writer_id(p, "casia_hwdb")
    count = 0
    with p.open("rb") as f:
        while True:
            hdr = f.read(10)
            if not hdr:
                break
            if len(hdr) < 10:
                raise ValueError(f"Truncated .gnt header in {p} at sample {count}")
            sample_size, tag_raw, width, height = struct.unpack("<I2sHH", hdr)
            expected_pixels = width * height
            if sample_size < 10 + expected_pixels:
                raise ValueError(
                    f"Inconsistent .gnt record size {sample_size} for {width}x{height} in {p}"
                )
            bitmap = f.read(expected_pixels)
            if len(bitmap) < expected_pixels:
                raise ValueError(f"Truncated .gnt bitmap in {p} at sample {count}")
            extra = sample_size - 10 - expected_pixels
            if extra > 0:
                f.read(extra)

            img = np.frombuffer(bitmap, dtype=np.uint8).reshape(height, width).copy()
            yield GntSample(
                tag=decode_casia_tag(tag_raw),
                width=width,
                height=height,
                image=img,
                writer_id=wid,
                sample_index=count,
                source_file=p.name,
            )
            count += 1
            if max_samples is not None and count >= max_samples:
                break


def read_gnt_file(
    path: str | Path,
    *,
    writer_id: str | None = None,
    max_samples: int | None = None,
) -> list[GntSample]:
    """Read all (or up to ``max_samples``) samples from a ``.gnt`` file."""
    return list(iter_gnt_file(path, writer_id=writer_id, max_samples=max_samples))


def write_gnt_file(path: str | Path, samples: Sequence[GntSample]) -> Path:
    """Write ``GntSample`` records in standard CASIA ``.gnt`` binary format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as f:
        for sample in samples:
            img = np.asarray(sample.image, dtype=np.uint8)
            h, w = img.shape
            tag_bytes = encode_casia_tag(sample.tag, width=2)
            sample_size = 10 + w * h
            f.write(struct.pack("<I2sHH", sample_size, tag_bytes, w, h))
            f.write(img.tobytes())
    return target


# ---------------------------------------------------------------------------
# .dgrl (CASIA-HWDB2 offline handwritten page / text line documents)
# ---------------------------------------------------------------------------


@dataclass
class DgrlLine:
    """One handwritten text line inside a CASIA-HWDB2 ``.dgrl`` document."""

    text: str
    top: int
    left: int
    height: int
    width: int
    image: np.ndarray  # (height, width) uint8 grayscale
    line_index: int = 0


@dataclass
class DgrlDocument:
    """Parsed CASIA-HWDB2 ``.dgrl`` handwritten page document."""

    format_code: str
    illustration: str
    code_type: str
    code_length: int
    bits_per_pixel: int
    image_height: int
    image_width: int
    lines: list[DgrlLine] = field(default_factory=list)
    writer_id: str | None = None
    source_file: str = ""


def _decode_dgrl_label(raw: bytes, code_length: int, code_type: str) -> str:
    encoding = "utf-8" if "UTF" in code_type.upper() else "gb18030"
    chars: list[str] = []
    for i in range(0, len(raw), max(1, code_length)):
        chunk = raw[i : i + code_length]
        cleaned = chunk.replace(b"\x00", b"").replace(b"\xff", b"")
        if not cleaned:
            continue
        try:
            chars.append(cleaned.decode(encoding))
        except UnicodeDecodeError:
            chars.append(decode_casia_tag(cleaned, encoding=encoding))
    return "".join(chars)


def read_dgrl_file(path: str | Path, *, writer_id: str | None = None) -> DgrlDocument:
    """Read a CASIA-HWDB2 ``.dgrl`` binary document file."""
    p = Path(path)
    wid = writer_id or _infer_casia_writer_id(p, "casia_hwdb2")
    with p.open("rb") as f:
        hdr_size_raw = f.read(4)
        if len(hdr_size_raw) < 4:
            raise ValueError(f"Truncated .dgrl header size in {p}")
        (header_size,) = struct.unpack("<I", hdr_size_raw)
        if header_size < 36:
            raise ValueError(f"Invalid .dgrl header_size={header_size} in {p}")

        format_code = f.read(8).rstrip(b"\x00").decode("ascii", errors="replace")
        illus_len = header_size - 36
        illustration = f.read(illus_len).rstrip(b"\x00").decode("gb18030", errors="replace")
        code_type = f.read(20).rstrip(b"\x00").decode("ascii", errors="replace")
        code_length, bits_per_pixel = struct.unpack("<HH", f.read(4))
        image_height, image_width, line_number = struct.unpack("<III", f.read(12))

        lines: list[DgrlLine] = []
        for idx in range(line_number):
            char_num_raw = f.read(4)
            if len(char_num_raw) < 4:
                raise ValueError(f"Truncated .dgrl line {idx} in {p}")
            (char_number,) = struct.unpack("<I", char_num_raw)
            label_raw = f.read(char_number * code_length)
            text = _decode_dgrl_label(label_raw, code_length, code_type)
            top, left, height, width = struct.unpack("<IIII", f.read(16))

            if bits_per_pixel == 8:
                n_bytes = height * width
                buf = f.read(n_bytes)
                if len(buf) < n_bytes:
                    raise ValueError(f"Truncated .dgrl 8-bit line bitmap {idx} in {p}")
                img = np.frombuffer(buf, dtype=np.uint8).reshape(height, width).copy()
            elif bits_per_pixel == 1:
                row_bytes = (width + 7) // 8
                n_bytes = height * row_bytes
                buf = f.read(n_bytes)
                if len(buf) < n_bytes:
                    raise ValueError(f"Truncated .dgrl 1-bit line bitmap {idx} in {p}")
                packed = np.frombuffer(buf, dtype=np.uint8).reshape(height, row_bytes)
                img = (np.unpackbits(packed, axis=1)[:, :width] * 255).astype(np.uint8)
            else:
                raise ValueError(f"Unsupported .dgrl bits_per_pixel={bits_per_pixel} in {p}")

            lines.append(
                DgrlLine(
                    text=text,
                    top=top,
                    left=left,
                    height=height,
                    width=width,
                    image=img,
                    line_index=idx,
                )
            )

    return DgrlDocument(
        format_code=format_code,
        illustration=illustration,
        code_type=code_type,
        code_length=code_length,
        bits_per_pixel=bits_per_pixel,
        image_height=image_height,
        image_width=image_width,
        lines=lines,
        writer_id=wid,
        source_file=p.name,
    )


def write_dgrl_file(path: str | Path, doc: DgrlDocument) -> Path:
    """Write a ``DgrlDocument`` in standard CASIA-HWDB2 ``.dgrl`` binary format."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    illus_bytes = doc.illustration.encode("gb18030")
    header_size = 36 + len(illus_bytes)
    fmt_bytes = doc.format_code.encode("ascii")[:8].ljust(8, b"\x00")
    code_type_bytes = doc.code_type.encode("ascii")[:20].ljust(20, b"\x00")
    encoding = "utf-8" if "UTF" in doc.code_type.upper() else "gb18030"

    with target.open("wb") as f:
        f.write(struct.pack("<I", header_size))
        f.write(fmt_bytes)
        f.write(illus_bytes)
        f.write(code_type_bytes)
        f.write(struct.pack("<HH", doc.code_length, doc.bits_per_pixel))
        f.write(struct.pack("<III", doc.image_height, doc.image_width, len(doc.lines)))

        for line in doc.lines:
            encoded_chars: list[bytes] = []
            for ch in line.text:
                cb = ch.encode(encoding)[: doc.code_length].ljust(doc.code_length, b"\x00")
                encoded_chars.append(cb)
            f.write(struct.pack("<I", len(encoded_chars)))
            for cb in encoded_chars:
                f.write(cb)
            img = np.asarray(line.image, dtype=np.uint8)
            h, w = img.shape
            f.write(struct.pack("<IIII", line.top, line.left, h, w))
            if doc.bits_per_pixel == 8:
                f.write(img.tobytes())
            elif doc.bits_per_pixel == 1:
                bits = (img > 127).astype(np.uint8)
                f.write(np.packbits(bits, axis=1).tobytes())
            else:
                raise ValueError(f"Unsupported bits_per_pixel={doc.bits_per_pixel}")
    return target


def pot_sample_to_manifest(
    sample: PotSample,
    *,
    split: str,
    shard_path: str,
    num_segments: int = 0,
    sha256: str = "",
) -> ManifestSample:
    """Create a validated ``ManifestSample`` for a CASIA-OLHWDB ``.pot`` character."""
    wid = sample.writer_id or "casia_olhwdb:unknown"
    return ManifestSample(
        sample_id=f"casia_olhwdb:{wid}:{sample.sample_index}",
        dataset="casia_olhwdb",
        license_tier="open_downloadable",
        source_provenance="real_single_writer",
        split=split,
        writer_id=wid,
        document_id=f"casia_olhwdb:{sample.source_file or wid}",
        text_hash=compute_text_hash(sample.tag),
        language_or_domain="zh_char",
        modality="online_motor",
        measured_channels=["geometry"],  # Timing/pressure/tilt are UNAVAILABLE
        shard_path=shard_path,
        sha256=sha256,
        num_strokes=len(sample.strokes),
        num_segments=num_segments,
        metadata={"tag": sample.tag, "source_file": sample.source_file},
    )


# ---------------------------------------------------------------------------
# DiffInk / CASIA-OLHWDB 2.x HDF5 online Chinese text lines & aligned chars
# ---------------------------------------------------------------------------


@dataclass
class DiffInkLineSample:
    """One real CASIA-OLHWDB 2.x online Chinese text line from DiffInk HDF5."""

    line_key: str
    text: str
    writer_id: str
    point_seq: np.ndarray  # (T, 5) float32: [x, y (+Y up), p_draw, p_stroke_end, p_char_end]
    char_points_idx: np.ndarray  # (C,) int32 cumulative end index per character
    source_file: str = ""

    def to_raw_strokes(
        self,
        *,
        target_line_height_mm: float = 10.0,
        origin_mm: tuple[float, float] = (0.0, 0.0),
    ) -> list[RawStroke]:
        """Convert 5D DiffInk ``point_seq`` (+Y up) into physical mm ``RawStroke`` list (+Y down)."""
        return parse_diffink_point_seq(
            self.point_seq,
            char_points_idx=self.char_points_idx,
            target_height_mm=target_line_height_mm,
            origin_mm=origin_mm,
        )

    def to_char_strokes(
        self,
        *,
        target_height_mm: float = 10.0,
    ) -> list[tuple[str, list[RawStroke]]]:
        """Slice aligned per-character ``(char, strokes)`` pairs using ``char_points_idx``."""
        out: list[tuple[str, list[RawStroke]]] = []
        n_chars = min(len(self.text), len(self.char_points_idx))
        prev = 0
        for idx in range(n_chars):
            end = int(self.char_points_idx[idx])
            if end > prev and end <= len(self.point_seq):
                sub_seq = self.point_seq[prev:end]
                strokes = parse_diffink_point_seq(
                    sub_seq,
                    char_points_idx=None,
                    target_height_mm=target_height_mm,
                    node_id=idx,
                )
                if strokes:
                    out.append((self.text[idx], strokes))
            prev = end
        return out

    def to_motor_ir(
        self,
        *,
        target_line_height_mm: float = 10.0,
        origin_mm: tuple[float, float] = (0.0, 0.0),
        config: BezierFitConfig | None = None,
        seed: int = 0,
    ) -> MotorIR:
        raw_strokes = self.to_raw_strokes(
            target_line_height_mm=target_line_height_mm,
            origin_mm=origin_mm,
        )
        return fit_strokes_to_motor_ir(
            raw_strokes,
            config=config,
            source_provenance="real_single_writer",
            seed=seed,
            extra_metadata={
                "dataset": "casia_olhwdb2_diffink",
                "line_key": self.line_key,
                "writer_id": self.writer_id,
                "text": self.text,
            },
        )


def parse_diffink_point_seq(
    point_seq: np.ndarray,
    *,
    char_points_idx: np.ndarray | None = None,
    target_height_mm: float = 10.0,
    origin_mm: tuple[float, float] = (0.0, 0.0),
    node_id: int = 0,
) -> list[RawStroke]:
    """Parse DiffInk 5D ``[x, y, p_draw, p_stroke_end, p_char_end]`` into mm ``RawStroke`` list.

    DiffInk stores coordinates with ``+Y UP``; this flips Y to OpenWriting's
    top-left ``+Y DOWN`` millimeter convention and marks geometry ``MEASURED``
    while keeping timing/pressure/tilt strictly ``UNAVAILABLE``.
    """
    arr = np.asarray(point_seq, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 4 or len(arr) == 0:
        return []

    # Flip Y (+Y up -> +Y down) and scale preserving aspect ratio
    xy_down = np.stack([arr[:, 0], -arr[:, 1]], axis=1)
    xy_min = np.min(xy_down, axis=0)
    xy_max = np.max(xy_down, axis=0)
    span_y = float(xy_max[1] - xy_min[1])
    span_x = float(xy_max[0] - xy_min[0])
    ref_h = max(span_y, 0.25 * span_x, 1e-3) if char_points_idx is None else max(span_y, 1.0)
    scale = float(target_height_mm) / ref_h

    ox, oy = float(origin_mm[0]), float(origin_mm[1])
    xy_mm = (xy_down - xy_min[None, :]) * scale
    xy_mm[:, 0] += ox
    xy_mm[:, 1] += oy

    # Pen-up flags: column 3 = stroke end, column 4 (if present) = char end
    is_end = (arr[:, 3] > 0.5)
    if arr.shape[1] >= 5:
        is_end = is_end | (arr[:, 4] > 0.5)

    # Precompute character index per point if char_points_idx provided
    char_bounds = None if char_points_idx is None else np.asarray(char_points_idx, dtype=np.int64)

    strokes: list[RawStroke] = []
    start = 0
    sid = 0
    n = len(arr)
    for i in range(n):
        if is_end[i] or i == n - 1:
            seg = xy_mm[start : i + 1]
            if len(seg) > 0:
                if char_bounds is not None and len(char_bounds) > 0:
                    nid = int(np.searchsorted(char_bounds, start, side="right"))
                else:
                    nid = int(node_id)
                strokes.append(
                    RawStroke(
                        xy=seg,
                        t_ms=None,  # CASIA-OLHWDB 2.x has NO timestamps
                        pressure=None,
                        tilt_xy=None,
                        nib_angle=None,
                        pen_down=True,
                        node_id=nid,
                        stroke_id=sid,
                        geometry_obs=int(Observation.MEASURED),
                        timing_obs=int(Observation.UNAVAILABLE),
                        pressure_obs=int(Observation.UNAVAILABLE),
                        tilt_obs=int(Observation.UNAVAILABLE),
                        nib_angle_obs=int(Observation.UNAVAILABLE),
                    )
                )
                sid += 1
            start = i + 1
    return strokes


def iter_diffink_h5_lines(
    path: str | Path,
    *,
    max_lines: int | None = None,
    writer_prefix: str = "casia_olhwdb2",
) -> Iterator[DiffInkLineSample]:
    """Stream ``DiffInkLineSample`` records from a DiffInk CASIA-OLHWDB 2.x ``.h5`` file."""
    import h5py

    p = Path(path)
    count = 0
    with h5py.File(p, "r") as f:
        for key in f.keys():
            g = f[key]
            raw_wid = g["writer_id"][()]
            wid_str = raw_wid.decode("utf-8") if isinstance(raw_wid, bytes) else str(raw_wid)
            wid = wid_str if ":" in wid_str else f"{writer_prefix}:{wid_str}"
            raw_txt = g["line_text"][()]
            txt = raw_txt.decode("utf-8", errors="replace") if isinstance(raw_txt, bytes) else str(raw_txt)
            yield DiffInkLineSample(
                line_key=str(key),
                text=txt,
                writer_id=wid,
                point_seq=g["point_seq"][:],
                char_points_idx=g["char_points_idx"][:],
                source_file=p.name,
            )
            count += 1
            if max_lines is not None and count >= max_lines:
                break


def iter_diffink_h5_chars(
    path: str | Path,
    *,
    max_chars: int | None = None,
    target_height_mm: float = 10.0,
) -> Iterator[tuple[str, str, list[RawStroke]]]:
    """Stream ``(writer_id, char, raw_strokes)`` isolated characters from DiffInk HDF5."""
    count = 0
    for line in iter_diffink_h5_lines(path):
        for ch, strokes in line.to_char_strokes(target_height_mm=target_height_mm):
            yield line.writer_id, ch, strokes
            count += 1
            if max_chars is not None and count >= max_chars:
                return
