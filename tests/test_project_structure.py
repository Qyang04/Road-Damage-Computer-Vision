"""Verify the initial project scaffold."""

import csv
import json
from pathlib import Path
import numpy as np
import yaml
from src.pipeline.schemas import DetectionResult

ROOT = Path(__file__).resolve().parents[1]
PRODUCTION_YOLO_SHA256 = (
    "d2931823522e8c30460376c02e443a5ffaf3292834ccc7d242177757a0ca2b90"
)
REQUIRED_GPS_COLUMNS = {
    "timestamp_ms",
    "latitude",
    "longitude",
    "altitude_m",
    "speed_kmh",
}

def test_required_top_level_files_exist() -> None:
    required = {
        "IMPLEMENTATION_PLAN.md",
        "README.md",
        "config.yaml",
        "requirements.txt",
        "requirements-dev.txt",
    }

    assert all((ROOT / path).is_file() for path in required)


def test_image_dependencies_use_the_compatible_production_versions() -> None:
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()

    assert "Pillow==12.3.0" in requirements
    assert "pillow-heif==1.5.0" in requirements
    assert "Pillow==10.4.0" not in requirements


def test_api_dependencies_use_security_patched_versions() -> None:
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()

    assert "python-multipart==0.0.31" in requirements
    assert "python-dotenv==1.2.2" in requirements

def test_day_zero_contract_files_exist() -> None:
    required = {
        "src/pipeline/schemas.py",
        "scripts/generate_stub_dataset.py",
        "scripts/generate_stub_gps.py",
        "data/stub/instances.json",
        "data/stub/sample_output.geojson",
        "data/stub_gps/drive_stub.csv",
    }

    assert all((ROOT / path).is_file() for path in required)

def test_dataset_split_ratios_total_one() -> None:
    with (ROOT / "config.yaml").open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    dataset = config["dataset"]
    total = dataset["train_ratio"] + dataset["val_ratio"] + dataset["test_ratio"]

    assert total == 1.0
    assert dataset["random_seed"] == 42

def test_config_has_day_zero_stub_and_evaluation_keys() -> None:
    with (ROOT / "config.yaml").open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    assert config["paths"]["data_stub"] == "data/stub"
    assert config["evaluation"]["mask_iou_match_threshold"] == 0.50
    assert config["evaluation"]["model_selection_delta_ap50"] == 0.05
    assert config["evaluation"]["model_selection_min_fps"] == 30
    assert config["maskrcnn"]["backend"] == "mmdetection"
    assert config["maskrcnn"]["phase1_epochs"] == 5
    assert config["maskrcnn"]["phase2_epochs"] == 20

def test_production_class_mapping_has_two_classes() -> None:
    # The published production checkpoints use this exact class order.
    with (ROOT / "config.yaml").open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    assert config["classes"] == {0: "Cracks", 1: "Potholes"}
    assert config["dataset"]["source_name_pothole_mix"] == (
        "pothole_mix_two_class_unbalanced_de104_deleaked_v2"
    )
    assert config["dataset"]["archive_sha256"] == (
        "de104a235c3c84e97fbd189d8014054cab33853b7bb882301a11469176c57947"
    )
    assert config["yolov11"]["production_weights_sha256"] == (
        PRODUCTION_YOLO_SHA256
    )

def test_detection_result_contract_shape() -> None:
    mask = np.zeros((640, 640), dtype=np.uint8)
    detection = DetectionResult(
        bbox=(120.5, 88.2, 340.1, 210.4),
        class_id=6,
        class_name="D40",
        confidence=0.87,
        mask_area=3452,
        mask=mask,
        severity={},
    )

    assert detection.bbox == (120.5, 88.2, 340.1, 210.4)
    assert detection.class_id == 6
    assert detection.class_name == "D40"
    assert detection.confidence == 0.87
    assert detection.mask_area == 3452
    assert detection.mask.shape == (640, 640)
    assert detection.severity == {}

def test_stub_dataset_has_twenty_images_and_all_classes() -> None:
    stub_dir = ROOT / "data" / "stub"
    images_dir = stub_dir / "images"
    with (stub_dir / "instances.json").open(encoding="utf-8") as coco_file:
        coco = json.load(coco_file)

    image_files = sorted(images_dir.glob("*.jpg"))
    category_ids = {category["id"] for category in coco["categories"]}
    annotation_class_ids = {
        annotation["category_id"] for annotation in coco["annotations"]
    }

    assert len(image_files) == 20
    assert len(coco["images"]) == 20
    assert category_ids == set(range(10))
    assert annotation_class_ids == set(range(10))

def test_stub_gps_has_required_columns() -> None:
    with (ROOT / "data" / "stub_gps" / "drive_stub.csv").open(
        encoding="utf-8", newline=""
    ) as gps_file:
        reader = csv.DictReader(gps_file)
        rows = list(reader)

    assert set(reader.fieldnames or []) == REQUIRED_GPS_COLUMNS
    assert len(rows) > 0

def test_sample_geojson_matches_day_zero_contract() -> None:
    with (ROOT / "data" / "stub" / "sample_output.geojson").open(
        encoding="utf-8"
    ) as geojson_file:
        geojson = json.load(geojson_file)

    feature = geojson["features"][0]
    properties = feature["properties"]

    assert geojson["type"] == "FeatureCollection"
    assert feature["geometry"]["type"] == "Point"
    assert feature["geometry"]["coordinates"] == [101.6869, 3.1390]
    assert properties["class_id"] == 6
    assert properties["class_name"] == "D40"
    assert properties["severity"]["label"] == "HIGH"
