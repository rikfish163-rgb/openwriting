# OpenWriting

OpenWriting is a modular, physics-grounded personalized handwriting generation system for structured documents combining Chinese prose, 2D mathematical expressions, numeric data tables, and constrained scientific plots.

## Architecture Overview

- `openwriting/contracts/`: Frozen Contract v1.0 schemas (`DocumentGraph`, `MotorIR`, `ReferenceBatch`, `GestureEvidence`, `WriterPosterior`, `MaterialPosterior`), all 9 structural/physical contract invariants (`validation.py`), and deterministic typed fixtures (`fixtures.py`).
- `openwriting/compiler/`: Deterministic document compiler (`layout.py`, `math_compiler.py`, `table_compiler.py`, `plot_compiler.py`, `pdf_parser.py`, `report_compiler.py`) translating structured specifications and optional PDF/image templates into verified `DocumentGraph` instances with exact linearly constrained GP curve projection.
- `openwriting/data/`: Dataset ingestion, cubic-Bézier + monotonic time-warp trajectory fitting, and manifests.
- `openwriting/enrollment/`: Casual offline handwriting enrollment producing `WriterPosterior` and `MaterialPosterior`.
- `openwriting/models/`: Shared graph/writer conditioning and generator architectures (`MotorField`, `MotorFlow`, `MotorCode`).
- `openwriting/renderer/`: Three-tier physical pen/ink/paper/camera rendering (`R0`, `R1`, `R2`) for printable PDF and photographed PNG modes.
- `openwriting/verification/` & `openwriting/benchmark/`: Independent writer verification, leakage guards, and end-to-end acceptance gates.

## Frozen Contract v1.0 Coordinate Convention

All spatial coordinates in `DocumentGraph` and `MotorIR` use **millimeters (`mm`)**, **top-left origin `(0, 0)`**, and **`+Y` pointing downward**.

## Running Unit Tests

```bash
pytest tests/unit/test_contracts.py tests/unit/test_compiler.py
```
