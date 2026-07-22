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

Track-specific shortcuts:

```bash
bash scripts/check_code.sh --track-a
bash scripts/check_code.sh --track-b
```

## Track B YOLOv11 Workflow

The detailed plan lives in `TRACK_B_LUI_yolov11.md`. Current Track B tooling is
implemented, but the real 50-epoch run still depends on the CP1 dataset being
available on HPC.

After Track A dataset preparation finishes:

```bash
python scripts/track_b_status.py
bash scripts/run_training_yolo.sh --mode real --prepare-only
python scripts/check_yolo_dataset.py --dataset-yaml data/splits/dataset.yaml
bash scripts/run_training_yolo.sh --mode real --device 0
python scripts/check_yolov11_run.py --run-dir runs/yolov11/road_damage_seg
python -m src.models.yolov11.spot_check --max-images 10
```

## Current Status

Day 0 fixtures and the A-D track scaffolding are present. Track A reports CP1
completion on HPC; this local checkout does not include the real dataset files.
Track B has stub/real conversion, training, predictor, status, and validation
tooling in place, but still needs the real HPC dataset and real YOLO training
artifacts before CP2 handoff.
