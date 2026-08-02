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

The detailed implementation notes live in `TRACK_B_LUI_yolov11.md`. The final
production taxonomy is `Cracks` and `Potholes`. The completed 50-epoch YOLOv11
run and the comparison Mask R-CNN run both use
`pothole_mix_two_class_unbalanced_de104_deleaked_v2`; their checkpoints and
evaluation evidence are stored outside Git in the project Drive.

The commands below remain available when the published dataset is restored
under the `paths.data_splits` directory declared in `config.yaml`:

```bash
python scripts/track_b_status.py
bash scripts/run_training_yolo.sh --mode real --prepare-only
python scripts/check_yolo_dataset.py --dataset-yaml data/splits/dataset.yaml
bash scripts/run_training_yolo.sh --mode real --device 0
python scripts/check_yolov11_run.py --run-dir runs/yolov11/road_damage_seg
python -m src.models.yolov11.spot_check --max-images 10
```

## Current Status

YOLOv11-seg and Mask R-CNN training, validation, test evaluation, and
qualitative galleries are complete for the final two-class dataset. YOLOv11-seg
is the selected dashboard model. Before starting the API, restore its published
`best.pt` and set `ROAD_DAMAGE_WEIGHTS` to that exact file; model loading rejects
any checkpoint whose SHA-256, class IDs, class names, or class order differ from
the published production identity in `config.yaml`.
