# Road Damage Detection System

Dashcam-based road damage instance segmentation with GPS geotagging.

The implementation sequence, module contracts, and configuration keys are
defined in `IMPLEMENTATION_PLAN.md`.

## Prerequisites

- Python 3.11
- A CUDA-capable GPU for model training
- Node.js and npm for the Phase 7 dashboard

## Python Setup

On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

On Linux or macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Copy `.env.example` to `.env` and add `ROBOFLOW_API_KEY` before downloading
datasets. Never commit `.env`.

## GPU Check

After installing the Python dependencies:

```bash
python scripts/check_gpu.py
```

CUDA must be available for practical YOLOv11 and Mask R-CNN training.
Mask R-CNN will use MMDetection as its training and inference backend.

## Day 0 Stub Fixtures

Generate the shared contract fixtures before individual track work starts:

```bash
python scripts/generate_stub_dataset.py
python scripts/generate_stub_gps.py
```

These commands create `data/stub/` and `data/stub_gps/` so every track can
build against the same COCO, GPS, `DetectionResult`, and GeoJSON contracts.

## Tests

```bash
pytest tests -v --tb=short
```

## Current Status

The repository structure, environment manifests, and Day 0 contract fixtures
are scaffolded. Individual track implementation has not started.
