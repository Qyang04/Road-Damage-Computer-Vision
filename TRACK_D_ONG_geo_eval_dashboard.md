# Track D — Ong Boon Heng: Geotagging + Evaluation Harness + Dashboard/API

> **Depends on**: Day 0 contract only (`DetectionResult` shape + GeoJSON schema).
> **This is the most independent track in the whole project.** Nothing here needs a
> trained model to exist — every input is fabricated from the Day-0 contract. You can
> finish ~90% of this track's scope before Tracks B and C produce anything real.

---

## D1 — Geotagging Core (severity, GPS parsing, interpolation, clustering)

All four modules below are built and unit-tested against **hand-crafted fake `DetectionResult` objects** and **`data/stub_gps/drive_stub.csv`** — never against a real model.

### Severity scoring (formula locked from the final report)

**File**: `src/geotagging/severity.py`

```python
import numpy as np

def compute_severity(
    mask_area_px: int,
    confidence: float,
    frame_shape: tuple[int, int],   # (height, width)
    low_threshold: float = 0.33,
    high_threshold: float = 0.66,
) -> dict:
    """
    Sᵢ = clip(5 × Aᵢ × cᵢ, 0, 1), where Aᵢ = |Mᵢ| / (H × W)
    This exact formula and the ×5 scaling factor are locked per the final report
    (§III-F-1) — do not tune without updating the report's methodology section too.
    """
    h, w = frame_shape
    max_area = h * w
    raw = (mask_area_px / max_area) * confidence
    score = float(np.clip(raw * 5, 0, 1))

    if score < low_threshold:
        label, colour = "LOW", "#2ecc71"
    elif score < high_threshold:
        label, colour = "MEDIUM", "#f39c12"
    else:
        label, colour = "HIGH", "#e74c3c"

    return {"score": round(score, 4), "label": label, "colour": colour}
```

**Unit tests** (`test_severity.py`): zero mask area → score 0; large mask + high confidence → HIGH; boundary values exactly at 0.33 and 0.66.

### GPS parsing + interpolation

**File**: `src/geotagging/gps_parser.py`

```python
import pandas as pd

def parse_gps_log(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"timestamp_ms", "latitude", "longitude"}
    assert required.issubset(df.columns), f"GPS log missing columns: {required - set(df.columns)}"
    return df.sort_values("timestamp_ms").reset_index(drop=True)
```

**File**: `src/geotagging/interpolator.py`

```python
import numpy as np
import pandas as pd

def interpolate_gps(gps_df: pd.DataFrame, frame_timestamp_ms: float) -> tuple[float, float]:
    """
    Linear interpolation. If the frame timestamp falls outside the GPS log's
    range, clips to the nearest endpoint — this is an end-point coordinate,
    NOT a new measurement, per report §III-E-1. Log/flag this case wherever
    the result is consumed downstream.
    """
    ts, lat, lon = gps_df["timestamp_ms"].values, gps_df["latitude"].values, gps_df["longitude"].values
    frame_ts = np.clip(frame_timestamp_ms, ts[0], ts[-1])
    return float(np.interp(frame_ts, ts, lat)), float(np.interp(frame_ts, ts, lon))
```

**Unit tests** (`test_gps_interpolator.py`): interpolation between two known points returns expected midpoint; clamping at log boundaries verified.

### Spatial clustering (10 m radius, keep highest severity, never average)

**File**: `src/geotagging/clusterer.py`

```python
from scipy.spatial import cKDTree
import numpy as np

CLUSTER_RADIUS_M = 10

def cluster_detections(records: list[dict], radius_m: float = CLUSTER_RADIUS_M) -> list[dict]:
    """
    Each record: {"lat": float, "lon": float, "severity": {"score": float}, ...}
    Merges within radius_m; keeps the single highest-severity record per cluster
    — no averaging, no synthesised coordinate (report §III-E-2).
    """
    if not records:
        return []

    coords = np.array([[r["lat"], r["lon"]] for r in records])
    coords_m = coords * np.array([111_320, 111_320 * np.cos(np.radians(coords[:, 0].mean()))])

    tree = cKDTree(coords_m)
    visited = [False] * len(records)
    clusters = []

    for i in range(len(records)):
        if visited[i]:
            continue
        neighbours = tree.query_ball_point(coords_m[i], r=radius_m)
        best_idx = max(neighbours, key=lambda j: records[j]["severity"]["score"])
        clusters.append(records[best_idx])
        for j in neighbours:
            visited[j] = True

    return clusters
```

**Unit tests** (`test_clusterer.py`): two records 5 m apart → merge to 1; two records 15 m apart → kept as 2; highest severity retained.

---

## D2 — FastAPI Backend

Build against **D1's fake pipeline output** — no real model, no real video needed yet.

**File**: `src/api/main.py`

```python
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routers import upload, process, detections, health

app = FastAPI(title="Road Damage Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["*"], allow_headers=["*"],
)

app.include_router(health.router, tags=["health"])
app.include_router(upload.router, prefix="/upload", tags=["upload"])
app.include_router(process.router, prefix="/process", tags=["process"])
app.include_router(detections.router, prefix="/detections", tags=["detections"])
```

**Endpoints**: `GET /health` · `POST /upload/video` · `POST /upload/gps` · `POST /process/{job_id}` · `GET /detections/{job_id}` (GeoJSON) · `GET /detections/{job_id}/summary`

**File**: `src/api/schemas.py`

```python
from pydantic import BaseModel
from typing import Optional

class DetectionRecord(BaseModel):
    id: str
    frame_id: int
    timestamp_ms: float
    lat: float
    lon: float
    class_id: int
    class_name: str
    confidence: float
    mask_area: int
    severity: dict
    bbox: list[float]

class JobStatus(BaseModel):
    job_id: str
    status: str   # "pending" | "processing" | "done" | "failed"
    progress: Optional[float]
    error: Optional[str]
```

**Dev-time trick to stay unblocked:** for `/process/{job_id}`, stub the handler to just call D1's functions on the fabricated `DetectionResult` list from D1's own test fixtures and return canned GeoJSON — this lets `/detections/{job_id}` be fully built and tested against realistic-shaped output before D4 wires it to the real pipeline.

---

## D3 — Dashboard (build against a static sample GeoJSON file — no backend needed to start)

**Stack**: React 18 + Vite + Leaflet.js + Tailwind CSS

**File**: `dashboard/src/components/MapView.jsx` — `react-leaflet` map, `CircleMarker` per detection coloured by `severity.colour`, `leaflet.heat` heatmap toggle, popup with class/confidence/severity/mask area/GPS.

**File**: `dashboard/src/components/DamageTable.jsx` — sortable by class/severity/confidence/location, filter by class + severity label, GeoJSON export button.

**File**: `dashboard/src/components/PriorityQueue.jsx` — top-20 by severity descending, fly-to-location on row click.

**File**: `dashboard/src/utils/severityColor.js`

```javascript
export const severityColor = (score) => {
  if (score < 0.33) return '#2ecc71';   // LOW
  if (score < 0.66) return '#f39c12';   // MEDIUM
  return '#e74c3c';                      // HIGH
};
```

**Build order to stay unblocked:** point `useDetections.js` at the static `data/stub/sample_output.geojson` from Day 0 first (hardcoded fetch or local import). Every component renders correctly against this before D4 wires it to a live API call.

---

## D4 — Wire Dashboard → Live API (only real dependency inside this track, and it's on your own D2 work)

Once D2's endpoints are stable, swap `useDetections.js`'s data source from the static file to `fetch(\`${apiBaseUrl}/detections/${jobId}\`)`. Nothing external required.

---

## D5 — Evaluation Harness (new vs. v1/v2 — this proves the logic correct *before* any real model exists)

### Matching protocol (exact spec from report §III-C-2)

Descending-confidence, one-to-one, same-class, mask IoU ≥ 0.50 — distinct from raw `COCOeval`, needed for traceable TP/FP/FN and per-class counts.

**File**: `src/evaluation/metrics.py` (Track D's section — coordinate with Track A's baseline section in the same file via clear `# === Track A ===` / `# === Track D ===` comment blocks to avoid merge conflicts)

```python
import numpy as np
from collections import defaultdict

def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    return intersection / union if union > 0 else 0.0

def match_detections(predictions: list, ground_truths: list, iou_threshold: float = 0.50) -> dict:
    """
    predictions: [{class_id, confidence, mask, image_id}, ...]
    ground_truths: [{class_id, mask, image_id}, ...]
    """
    preds_sorted = sorted(predictions, key=lambda p: -p["confidence"])

    gt_by_image_class = defaultdict(list)
    for i, gt in enumerate(ground_truths):
        gt_by_image_class[(gt["image_id"], gt["class_id"])].append(i)

    matched_gt = set()
    tp, fp, matched_ious = [], [], []
    per_class_tp, per_class_fp, per_class_fn = defaultdict(int), defaultdict(int), defaultdict(int)

    for pred in preds_sorted:
        key = (pred["image_id"], pred["class_id"])
        candidates = [i for i in gt_by_image_class.get(key, []) if i not in matched_gt]

        best_iou, best_idx = 0.0, None
        for gt_idx in candidates:
            iou = mask_iou(pred["mask"], ground_truths[gt_idx]["mask"])
            if iou > best_iou:
                best_iou, best_idx = iou, gt_idx

        if best_idx is not None and best_iou >= iou_threshold:
            matched_gt.add(best_idx)
            tp.append(pred)
            matched_ious.append(best_iou)
            per_class_tp[pred["class_id"]] += 1
        else:
            fp.append(pred)
            per_class_fp[pred["class_id"]] += 1

    fn = [gt for i, gt in enumerate(ground_truths) if i not in matched_gt]
    for gt in fn:
        per_class_fn[gt["class_id"]] += 1

    precision = len(tp) / (len(tp) + len(fp)) if (tp or fp) else 0.0
    recall    = len(tp) / (len(tp) + len(fn)) if (tp or fn) else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    mean_iou  = float(np.mean(matched_ious)) if matched_ious else 0.0

    return {
        "tp": len(tp), "fp": len(fp), "fn": len(fn),
        "precision": precision, "recall": recall, "f1": f1, "mean_iou": mean_iou,
        "per_class_tp": dict(per_class_tp), "per_class_fp": dict(per_class_fp), "per_class_fn": dict(per_class_fn),
    }
```

**Prove it correct today:** write `test_match_detections.py` with 3–4 fabricated predictions and ground truths (perfect overlap, no overlap, wrong class, duplicate detections of the same instance) and assert the TP/FP/FN counts by hand. This test suite is what gets trusted at CP4 — you're not debugging matching logic under deadline pressure once real models exist, you're just plugging in real masks.

### Model selection rule (locked)

**File**: `src/evaluation/comparator.py`

```python
def select_model(yolo_metrics: dict, maskrcnn_metrics: dict,
                  delta_ap50_threshold: float = 0.05, min_fps: float = 30) -> str:
    """
    ΔAP50 = MaskRCNN mask mAP@0.5 − YOLO mask mAP@0.5
    YOLO selected iff ΔAP50 ≤ 0.05 AND YOLO FPS ≥ 30. Otherwise Mask R-CNN.
    """
    delta_ap50 = maskrcnn_metrics["mAP_50"] - yolo_metrics["mAP_50"]
    yolo_fps = yolo_metrics["fps"]

    if delta_ap50 <= delta_ap50_threshold and yolo_fps >= min_fps:
        winner, reason = "YOLOv11-seg", f"ΔAP50={delta_ap50:.3f} ≤ 0.05 and FPS={yolo_fps:.1f} ≥ 30"
    else:
        winner, reason = "Mask R-CNN", f"ΔAP50={delta_ap50:.3f} exceeds 0.05, or YOLO FPS below 30"

    print(f"\n[MODEL SELECTION] Winner: {winner}\n  Reason: {reason}")
    print(f"  YOLOv11  — mAP@0.5: {yolo_metrics['mAP_50']:.3f}  FPS: {yolo_fps:.1f}")
    print(f"  MaskRCNN — mAP@0.5: {maskrcnn_metrics['mAP_50']:.3f}  FPS: {maskrcnn_metrics['fps']:.1f}")
    return winner
```

**Prove it correct today:** unit test with fabricated metric dicts covering both branches of the rule.

### Geospatial accuracy metric (new — report Table XIII row 3)

**File**: `src/evaluation/metrics.py` (Track D's section, continued)

```python
from geopy.distance import geodesic
import numpy as np

def compute_geospatial_accuracy(interpolated_points: list, reference_points: list) -> dict:
    """
    Both args: list of (lat, lon) tuples, same length/order.
    NOTE: no reference route exists on the public Roboflow-only evaluation —
    this only runs against the D1/Phase-8 synthetic smoke-test fixture until
    genuinely time-aligned video+GPS is collected (report §III-C-2/§III-E-1).
    """
    assert len(interpolated_points) == len(reference_points)
    errors_m = np.array([geodesic(i, r).meters for i, r in zip(interpolated_points, reference_points)])
    return {
        "mean_error_m": float(np.mean(errors_m)),
        "median_error_m": float(np.median(errors_m)),
        "p95_error_m": float(np.percentile(errors_m, 95)),
        "n_points": len(errors_m),
    }
```

### Operational robustness review (Table XIII row 4 — process, not code)

Once real predictions exist (post-CP2/CP3), review false positives/negatives, fragmented masks, merged instances — focus on shadows, repaired asphalt, lane markings, wet surfaces, small distant defects. This is a qualitative pass; capture examples as figures for the report's error-analysis section. Can't be faked against the stub in a meaningful way (there's nothing to be "wrong" about on synthetic blobs), so this specific piece **does** wait until CP4 — but it's a small, bounded task, not a blocker on the rest of D5.

---

## Why this track has almost no waiting

- D1 needs nothing external — fabricate the inputs yourself.
- D2 needs nothing but D1's own output shape.
- D3 needs nothing but the Day-0 GeoJSON sample.
- D4 needs nothing but your own D2.
- D5's matching protocol, selection rule, and geospatial metric are all provably correct against fabricated data *before* CP2/CP3 — only the final "run it for real" step needs Track B/C's weights, and by then the logic is already trusted.
- Only the qualitative robustness review genuinely needs real predictions to be meaningful — everything else in this document can be fully built and tested standalone.

---

## Track D summary checklist

- [ ] D1: severity/GPS/interpolation/clustering unit-tested against fabricated data
- [ ] D2: FastAPI endpoints return correctly-shaped responses against D1's fake pipeline
- [ ] D3: dashboard renders correctly against the static sample GeoJSON
- [ ] D4: dashboard wired to live API
- [ ] D5: matching protocol + `select_model()` + geospatial metric all unit-tested against fabricated predictions/metrics
- [ ] **CP2 received** → swap real YOLO predictions into D5's harness
- [ ] **CP3 received** → swap real Mask R-CNN predictions into D5's harness
- [ ] **CP4** → run full evaluation for real, execute `select_model()`, do the qualitative robustness review
