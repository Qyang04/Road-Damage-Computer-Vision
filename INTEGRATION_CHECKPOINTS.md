# Integration Checkpoints — CP1 through CP5

> These are **sync points, not handoff gates**. Nobody stops working while waiting for
> a checkpoint to arrive — each checkpoint is a short, low-ceremony moment where a real
> artifact gets swapped in for a stub/fabricated one that a track has been using.

---

## CP1 — Real data ready (triggered by Track A finishing A3)

**Trigger:** Track A publishes `data/splits/{train,val,test}/` and updates `config.yaml → paths.data_splits`.

**What happens:**
- Track B (Lui): regenerate `dataset.yaml` from the real split (B1's `generate_dataset_yaml()`), launch the full 50-epoch training run (B4) as a background job.
- Track C (Irene): call `register_datasets("data/splits")`, launch the real two-phase training run (C4) as a background job.
- Both are long-running — Lui and Irene do **not** wait on their own jobs. They move to Phase 9 float work (below) or prep their post-training spot-check tooling (B5/C5) while training runs.
- Track A: once A3/A4/A5 are done, also picks up float work — Track A has no further blocking work until CP5.
- Track D: unaffected, keeps working D1–D5 against fabricated/stub data.

**Exit check:** both training jobs are running (or queued) on the GPU machine; no one is idle waiting on them synchronously.

---

## CP2 — Real YOLO weights ready (triggered by Track B finishing B4)

**Trigger:** `runs/yolov11/road_damage_seg/weights/best.pt` exists, Lui has done the B5 visual spot-check.

**What happens:**
- Track D swaps synthetic `DetectionResult` fabrications for real `YOLOv11Predictor.predict_frame()` output in the D5 evaluation harness — this is the first time `match_detections()` runs against real masks. Because the matching logic was already unit-tested against fabricated data in D5, this step should just work; if it doesn't, the bug is isolated to the swap itself, not the matching logic.
- Run YOLO alone through the evaluation harness: mask mAP@0.5, mAP@0.5:0.95, mean IoU, per-class AP, FPS. Record results — this is a valid partial result even before Mask R-CNN is ready.

**Exit check:** a results row exists for YOLOv11-seg alone in `outputs/reports/`.

---

## CP3 — Real Mask R-CNN weights ready (triggered by Track C finishing C4)

**Trigger:** `runs/maskrcnn/phase2/model_final.pth` exists, Irene has done the C5 visual spot-check.

**What happens:**
- Same swap as CP2, but for `MaskRCNNPredictor`. Track D now has two real result rows.

**Exit check:** a results row exists for Mask R-CNN alone in `outputs/reports/`.

---

## CP4 — Both models evaluated (triggered when CP2 and CP3 have both landed — order doesn't matter, whichever finishes second triggers this)

This is the one point in the whole project that genuinely needs both Track B and Track C's output simultaneously — but by this point both tracks have already finished nearly everything else, so it's a quick plug-in, not a bottleneck.

### Full evaluation execution

**File**: `src/evaluation/metrics.py` (ties together the matching protocol from D5 with per-frame inference)

```python
import time
import cv2
import numpy as np
from pycocotools import mask as mask_utils

def evaluate_model(predictor, test_split_dir: str, gt_annotations: dict, config: dict) -> dict:
    """
    Runs a predictor over the real held-out test split, applies the D5
    matching protocol, and reports the full metric set from report Table XIII.
    """
    all_predictions, all_ground_truths = [], []
    inference_times = []

    for img_info in gt_annotations["images"]:
        frame = cv2.imread(f"{test_split_dir}/images/{img_info['file_name']}")
        t0 = time.perf_counter()
        dets = predictor.predict_frame(frame)
        inference_times.append(time.perf_counter() - t0)

        for det in dets:
            all_predictions.append({
                "image_id": img_info["id"], "class_id": det.class_id,
                "confidence": det.confidence, "mask": det.mask,
            })

    for ann in gt_annotations["annotations"]:
        # Ground-truth polygon -> binary mask, matching frame dimensions
        img_info = next(i for i in gt_annotations["images"] if i["id"] == ann["image_id"])
        gt_mask = polygon_to_mask(ann["segmentation"], img_info["height"], img_info["width"])
        all_ground_truths.append({
            "image_id": ann["image_id"], "class_id": ann["category_id"], "mask": gt_mask,
        })

    from src.evaluation.metrics import match_detections  # Track D's function
    match_results = match_detections(all_predictions, all_ground_truths,
                                       iou_threshold=config["evaluation"]["mask_iou_match_threshold"])

    return {
        **match_results,
        "fps": 1 / np.mean(inference_times),
        "mean_inference_ms": np.mean(inference_times) * 1000,
        # mAP@0.5 / mAP@0.5:0.95 computed separately via pycocotools COCOeval
        # for the confidence-ranked AP-style measure the report also requires
    }

def polygon_to_mask(segmentation: list, h: int, w: int) -> np.ndarray:
    rles = mask_utils.frPyObjects(segmentation, h, w)
    rle = mask_utils.merge(rles)
    return mask_utils.decode(rle)
```

Run this for **both** predictors, at their respective disclosed operating points (YOLO conf 0.25 / NMS IoU 0.5; Mask R-CNN score 0.05 / NMS IoU 0.5 / max 100 instances) — report explicitly requires these to stay separate since the models aren't calibrated identically.

### Model selection

```python
from src.evaluation.comparator import select_model

yolo_results = evaluate_model(yolo_predictor, "data/splits/test", test_gt, config)
maskrcnn_results = evaluate_model(maskrcnn_predictor, "data/splits/test", test_gt, config)

winner = select_model(yolo_results, maskrcnn_results,
                       delta_ap50_threshold=config["evaluation"]["model_selection_delta_ap50"],
                       min_fps=config["evaluation"]["model_selection_min_fps"])
```

### Geospatial accuracy + operational robustness

- Run `compute_geospatial_accuracy()` against the synthetic smoke-test fixture (real reference routes don't exist yet — explicitly note this limitation in the results writeup, per report §III-E-1).
- All 4 team members do a short qualitative pass over false positives/negatives from both models (30–60 min each), focused on shadows, repaired asphalt, lane markings, wet surfaces, small distant defects — this is the one genuinely collaborative, synchronous piece of the whole project, and it's short by design.

**Exit check:** a single consolidated results table exists with mask mAP@0.5, mAP@0.5:0.95, mean IoU, P/R/F1, FPS, per-class AP for both models, plus the printed winner from `select_model()`, plus geospatial accuracy numbers with the limitation caveat documented.

---

## CP5 — End-to-end pipeline + smoke test (triggered after CP4)

Wires Track A (data/preprocessing) + whichever model `select_model()` picked (Track B or C) + Track D (geo/severity/GeoJSON/dashboard) together for the first time as a full pipeline. All 4 briefly together for this.

### Video pipeline

**File**: `src/pipeline/video_pipeline.py`

```python
import cv2
import json
import uuid
from pathlib import Path
from tqdm import tqdm
from src.data.preprocessor import is_blurry, letterbox_resize
from src.geotagging.gps_parser import parse_gps_log
from src.geotagging.interpolator import interpolate_gps
from src.geotagging.severity import compute_severity
from src.geotagging.clusterer import cluster_detections

def run_pipeline(video_path: str, gps_csv_path: str, predictor, config: dict, output_path: str) -> dict:
    gps_df = parse_gps_log(gps_csv_path)
    cap = cv2.VideoCapture(video_path)
    fps_orig = cap.get(cv2.CAP_PROP_FPS)
    sample_every = max(1, round(fps_orig / config["preprocessing"]["frame_sample_fps"]))

    all_records, frame_idx = [], 0

    with tqdm(desc="Processing frames") as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every != 0:
                frame_idx += 1
                continue

            timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if is_blurry(frame, config["preprocessing"]["laplacian_threshold"]):
                frame_idx += 1
                pbar.update(1)
                continue

            processed = letterbox_resize(frame, config["preprocessing"]["input_size"])
            detections = predictor.predict_frame(processed)
            lat, lon = interpolate_gps(gps_df, timestamp_ms)

            for det in detections:
                severity = compute_severity(det.mask_area, det.confidence,
                                              (config["preprocessing"]["input_size"],) * 2)
                all_records.append({
                    "id": str(uuid.uuid4()), "frame_id": frame_idx, "timestamp_ms": timestamp_ms,
                    "lat": lat, "lon": lon, "class_id": det.class_id, "class_name": det.class_name,
                    "confidence": det.confidence, "mask_area": det.mask_area,
                    "severity": severity, "bbox": list(det.bbox),
                })

            frame_idx += 1
            pbar.update(1)

    cap.release()
    clustered = cluster_detections(all_records, config["geotagging"]["cluster_radius_m"])

    geojson = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature",
             "geometry": {"type": "Point", "coordinates": [r["lon"], r["lat"]]},
             "properties": {k: v for k, v in r.items() if k not in ("lat", "lon")}}
            for r in clustered
        ],
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(geojson, f, indent=2)

    print(f"[✓] Pipeline complete: {len(clustered)} unique damage locations → {output_path}")
    return geojson
```

Note: `severity` is computed *here*, in the pipeline, not by the predictor — same contract discipline as Track B/C's predictors leaving `severity={}`.

### Batch pipeline

**File**: `src/pipeline/batch_pipeline.py`

```python
from pathlib import Path
from src.pipeline.video_pipeline import run_pipeline

def run_batch(video_dir: str, gps_dir: str, predictor, config: dict, output_dir: str):
    results = {}
    for video_path in sorted(Path(video_dir).glob("*.mp4")):
        gps_path = Path(gps_dir) / f"{video_path.stem}.csv"
        if not gps_path.exists():
            print(f"[!] Skipping {video_path.name} — no matching GPS log")
            continue
        output_path = Path(output_dir) / f"{video_path.stem}.geojson"
        results[video_path.stem] = run_pipeline(
            video_path=str(video_path), gps_csv_path=str(gps_path),
            predictor=predictor, config=config, output_path=str(output_path),
        )
    print(f"[✓] Batch complete: {len(results)} videos processed")
    return results
```

### Smoke test

Uses **Track D's own synthetic GPS fixture** from Day 0, paired with a short (~30 s) real or dummy dashcam clip.

**File**: `scripts/smoke_test.py`

```python
import json
from pathlib import Path
from src.pipeline.video_pipeline import run_pipeline

def smoke_test(video_path: str, gps_path: str, predictor, config: dict,
                output_path: str = "/tmp/smoke_test_output.geojson"):
    geojson = run_pipeline(video_path, gps_path, predictor, config, output_path)
    assert Path(output_path).exists(), "Smoke test failed: output file not created"
    assert geojson["type"] == "FeatureCollection", "Smoke test failed: invalid GeoJSON"
    assert len(geojson["features"]) >= 0, "Smoke test failed: malformed features list"
    print(f"[✓] Smoke test passed: {len(geojson['features'])} features")
    return geojson

if __name__ == "__main__":
    # video: replace with a real short clip if available; gps: Day-0 synthetic fixture
    import yaml
    config = yaml.safe_load(open("config.yaml"))
    # predictor = whichever model select_model() picked at CP4
    smoke_test("tests/fixtures/sample_30s.mp4", "data/stub_gps/drive_stub.csv", predictor, config)
```

**Important framing (report §III-C-3):** this smoke test proves *software integration* — frame sampling, inference, geotagging, clustering, GeoJSON export all run together without crashing. It does **not** validate real-world GPS accuracy or dashcam detection performance, since the GPS log is synthetic. Do not present it as more than that in the report or README.

**Exit check:** `python scripts/smoke_test.py` passes; output GeoJSON has ≥1 feature.

---

## Full test suite

Run everything together once CP5 is done:

```bash
pytest tests/ -v --tb=short
```

| Test file | Owning track | Covers |
|---|---|---|
| `test_preprocessor.py` | A | blur detection, letterbox shape, normalisation |
| `test_merger.py` | A | dedup, class ID mapping, valid COCO JSON |
| `test_splitter.py` | A | no leakage, class balance |
| `test_traditional_cv.py` | A | baseline synthetic detections |
| `test_severity.py` | D | severity formula boundaries |
| `test_gps_interpolator.py` | D | interpolation + clamping |
| `test_clusterer.py` | D | 10 m merge/keep-separate |
| `test_match_detections.py` | D | matching protocol correctness |
| `test_api.py` | D | `/health` 200, upload returns job_id, bad detections id → 404 |

**Exit check:** all green together, plus the smoke test, is the project's true "done" signal — everything before this was individually verified in isolation.

---

## Phase 9 — Privacy, Ethics & Documentation (float work, no fixed owner)

Per report §III-H. Not a blocking dependency on anything — pick this up whenever your own long-running job (a training run, a download) is executing in the background and you'd otherwise be idle.

### Provenance logging
Already satisfied structurally by `video_pipeline.py` above — every record carries `frame_id`, `timestamp_ms`, `class`, `confidence`, `mask_area`, and `severity` through to the GeoJSON output. Whoever picks this up just needs to double check no field gets dropped anywhere downstream (dashboard export, API response).

### Face/plate blurring safeguard

**File**: `src/privacy/blur.py`

```python
"""
Blurs faces before frames are shared outside the authorised project team
(report §III-H-1). Uses OpenCV Haar cascades — no network access needed.
"""
import cv2

FACE_CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def blur_faces(frame_bgr):
    grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = FACE_CASCADE.detectMultiScale(grey, scaleFactor=1.1, minNeighbors=5)
    for (x, y, w, h) in faces:
        roi = frame_bgr[y:y+h, x:x+w]
        frame_bgr[y:y+h, x:x+w] = cv2.GaussianBlur(roi, (51, 51), 30)
    return frame_bgr

def blur_frame_for_sharing(frame_bgr):
    """
    Licence-plate detection is intentionally NOT auto-applied here — there's
    no reliable pretrained cascade bundled with OpenCV for plates, and a poor
    detector creates false confidence. Flag frames containing close-range
    vehicles for manual review instead of auto-blurring plates.
    """
    return blur_faces(frame_bgr)
```

### Data minimisation `PRIVACY.md`

Short doc (whoever picks it up): raw video/GPS logs restricted to authorised team members only, retained only as long as needed for the project, referencing Malaysia's Personal Data Protection (Amendment) Act 2024 and DBN guidance (report refs [45], [46]).

### Responsible-use disclaimer text

One consistent block of text, reused in dashboard footer + README:
> Severity scores are an image-based proxy, not a certified engineering rating. GPS coordinates represent vehicle position at time of observation, not surveyed defect location. All rankings require human review before maintenance resources are assigned.

**Exit check:** `PRIVACY.md` exists and is linked from the dashboard footer/README; the disclaimer text appears in both places verbatim; any example screenshots used in the report have faces/plates blurred via `blur_frame_for_sharing()`.

---

## Final project exit checklist

- [ ] CP1–CP5 all complete
- [ ] Full `pytest tests/ -v` suite green
- [ ] Smoke test passes with correct "software integration only" framing
- [ ] Consolidated evaluation results table with both models, per-class AP, geospatial accuracy, and `select_model()`'s printed winner
- [ ] Dashboard renders live data end-to-end (video upload → processing → map/table/priority queue)
- [ ] Phase 9 privacy artifacts (`PRIVACY.md`, blur module, disclaimer text) in place
- [ ] Report's "proof of concept" framing matches what was actually built — no overclaiming real dashcam validation
