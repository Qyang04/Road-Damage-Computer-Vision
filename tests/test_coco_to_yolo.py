"""Tests for Track B COCO to YOLO segmentation conversion."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
import yaml

from src.data.coco_to_yolo import (
    coco_to_yolo_seg,
    generate_dataset_yaml,
    prepare_yolo_split_dataset,
    prepare_yolo_stub_dataset,
)

ROOT = Path(__file__).resolve().parents[1]

def test_coco_to_yolo_seg_writes_stub_labels_with_normalised_polygons(
    tmp_path: Path,
) -> None:
    coco_json_path = ROOT / "data" / "stub" / "instances.json"
    labels_out_dir = tmp_path / "labels"

    written_files = coco_to_yolo_seg(coco_json_path, labels_out_dir)

    with coco_json_path.open(encoding="utf-8") as coco_file:
        coco = json.load(coco_file)

    assert len(written_files) == 20
    assert sorted(path.name for path in labels_out_dir.glob("*.txt")) == [
        f"stub_{index:03d}.txt" for index in range(20)
    ]

    first_image = coco["images"][0]
    first_annotation = next(
        annotation
        for annotation in coco["annotations"]
        if annotation["image_id"] == first_image["id"]
    )
    first_polygon = first_annotation["segmentation"][0]
    expected_values = [
        str(first_annotation["category_id"]),
        *[
            f"{coordinate / first_image['width']:.6f}"
            if index % 2 == 0
            else f"{coordinate / first_image['height']:.6f}"
            for index, coordinate in enumerate(first_polygon)
        ],
    ]

    first_line = (
        (labels_out_dir / "stub_000.txt").read_text(encoding="utf-8").splitlines()[0]
    )
    assert first_line.split() == expected_values

    for label_path in labels_out_dir.glob("*.txt"):
        for line in label_path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            assert parts[0].isdigit()
            assert len(parts[1:]) >= 6
            assert len(parts[1:]) % 2 == 0
            assert all(0.0 <= float(value) <= 1.0 for value in parts[1:])

def test_generate_dataset_yaml_writes_ultralytics_dataset_contract(
    tmp_path: Path,
) -> None:
    splits_dir = tmp_path / "splits"
    output_path = tmp_path / "dataset.yaml"
    class_names = [
        "D00",
        "D01",
        "D0w0",
        "D10",
        "D11",
        "D20",
        "D40",
        "D43",
        "D44",
        "D50",
    ]

    generate_dataset_yaml(splits_dir, class_names, output_path)

    dataset_yaml = yaml.safe_load(output_path.read_text(encoding="utf-8"))
    assert dataset_yaml == {
        "path": str(splits_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 10,
        "names": class_names,
    }

def test_coco_to_yolo_seg_rejects_invalid_polygon_shape(tmp_path: Path) -> None:
    coco_json_path = tmp_path / "bad_instances.json"
    coco_json_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "bad.jpg", "width": 640, "height": 640}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 0,
                        "segmentation": [[10.0, 20.0, 30.0, 40.0, 50.0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="even number"):
        coco_to_yolo_seg(coco_json_path, tmp_path / "labels")

def test_coco_to_yolo_seg_clamps_points_slightly_outside_bounds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Real exported datasets (e.g. Roboflow's COCO Segmentation export)
    # can have a polygon point a fraction of a pixel outside the image
    # due to resize/export rounding — this must be clamped, not rejected.
    coco_json_path = tmp_path / "instances.json"
    coco_json_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "edge.jpg", "width": 640, "height": 640}
                ],
                "annotations": [
                    {
                        "id": 642,
                        "image_id": 1,
                        "category_id": 0,
                        # x=642.0 is 2px past the 640-wide image's edge.
                        "segmentation": [[600.0, 600.0, 642.0, 241.99992, 600.0, 100.0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    labels_out_dir = tmp_path / "labels"
    coco_to_yolo_seg(coco_json_path, labels_out_dir)

    line = (labels_out_dir / "edge.txt").read_text(encoding="utf-8").strip()
    parts = line.split()
    assert all(0.0 <= float(value) <= 1.0 for value in parts[1:])
    # x=642.0 clamped to 640.0 -> normalised to exactly 1.0.
    assert parts[3] == "1.000000"

    captured = capsys.readouterr()
    assert "clamped 1 polygon point" in captured.out

def test_coco_to_yolo_seg_rejects_non_finite_coordinates(tmp_path: Path) -> None:
    coco_json_path = tmp_path / "nan_instances.json"
    coco_json_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "bad.jpg", "width": 640, "height": 640}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 0,
                        "segmentation": [[10.0, 10.0, float("nan"), 20.0, 30.0, 30.0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="non-finite"):
        coco_to_yolo_seg(coco_json_path, tmp_path / "labels")

def test_coco_to_yolo_seg_rejects_zero_area_polygon(tmp_path: Path) -> None:
    coco_json_path = tmp_path / "zero_area_instances.json"
    coco_json_path.write_text(
        json.dumps(
            {
                "images": [
                    {"id": 1, "file_name": "bad.jpg", "width": 640, "height": 640}
                ],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 0,
                        "segmentation": [[10.0, 10.0, 20.0, 20.0, 30.0, 30.0]],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="zero-area"):
        coco_to_yolo_seg(coco_json_path, tmp_path / "labels")

def test_prepare_yolo_stub_dataset_creates_train_val_test_layout(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "yolo_stub"
    class_names = [
        "D00",
        "D01",
        "D0w0",
        "D10",
        "D11",
        "D20",
        "D40",
        "D43",
        "D44",
        "D50",
    ]

    dataset_yaml_path = prepare_yolo_stub_dataset(
        ROOT / "data" / "stub",
        output_dir,
        class_names,
        seed=42,
    )

    assert dataset_yaml_path == output_dir / "dataset.yaml"
    dataset_yaml = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8"))
    assert dataset_yaml["path"] == str(output_dir.resolve())
    assert dataset_yaml["train"] == "train/images"
    assert dataset_yaml["val"] == "val/images"
    assert dataset_yaml["test"] == "test/images"
    assert dataset_yaml["names"] == class_names

    split_counts = {
        split: len(list((output_dir / split / "images").glob("*.jpg")))
        for split in ("train", "val", "test")
    }
    assert split_counts == {"train": 14, "val": 3, "test": 3}

    copied_images = []
    for split in ("train", "val", "test"):
        image_dir = output_dir / split / "images"
        label_dir = output_dir / split / "labels"
        assert image_dir.is_dir()
        assert label_dir.is_dir()
        for image_path in image_dir.glob("*.jpg"):
            copied_images.append(image_path.name)
            label_path = label_dir / f"{image_path.stem}.txt"
            assert label_path.is_file()
            assert label_path.read_text(encoding="utf-8").strip()

    assert sorted(copied_images) == [f"stub_{index:03d}.jpg" for index in range(20)]

def test_prepare_yolo_split_dataset_converts_track_a_split_layout(
    tmp_path: Path,
) -> None:
    splits_dir = tmp_path / "splits"
    class_names = ["D00", "D40"]

    for split_name in ("train", "val", "test"):
        image_dir = splits_dir / split_name / "images"
        label_dir = splits_dir / split_name / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()
        (label_dir / "stale.txt").write_text("old label", encoding="utf-8")

        image_name = f"{split_name}_001.jpg"
        (image_dir / image_name).write_bytes(b"fake image bytes")
        (splits_dir / split_name / "annotations.json").write_text(
            json.dumps(
                {
                    "images": [
                        {
                            "id": 1,
                            "file_name": image_name,
                            "width": 100,
                            "height": 50,
                        }
                    ],
                    "annotations": [
                        {
                            "id": 1,
                            "image_id": 1,
                            "category_id": 1,
                            "segmentation": [[0, 0, 100, 0, 100, 50, 0, 50]],
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    dataset_yaml_path = prepare_yolo_split_dataset(splits_dir, class_names)

    dataset_yaml = yaml.safe_load(dataset_yaml_path.read_text(encoding="utf-8"))
    assert dataset_yaml == {
        "path": str(splits_dir.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "nc": 2,
        "names": class_names,
    }

    for split_name in ("train", "val", "test"):
        label_dir = splits_dir / split_name / "labels"
        assert not (label_dir / "stale.txt").exists()
        label_path = label_dir / f"{split_name}_001.txt"
        assert label_path.read_text(encoding="utf-8") == (
            "1 0.000000 0.000000 1.000000 0.000000 "
            "1.000000 1.000000 0.000000 1.000000"
        )

def test_prepare_yolo_split_dataset_raises_if_split_missing(tmp_path: Path) -> None:
    splits_dir = tmp_path / "splits"
    (splits_dir / "train" / "images").mkdir(parents=True)
    (splits_dir / "train" / "annotations.json").write_text("{}", encoding="utf-8")
    # val/ and test/ deliberately not created.

    with pytest.raises(FileNotFoundError, match="CP1 real dataset is not ready"):
        prepare_yolo_split_dataset(splits_dir, ["D00", "D40"])
