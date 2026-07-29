"""Tests for the three-class true-instance annotation pilot workflow."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from pycocotools import mask as mask_utils

from scripts.prepare_three_class_instance_pilot import main as prepare_main
from scripts.validate_three_class_instance_pilot import main as validate_main
from src.data.instance_annotation_pilot import (
    prepare_true_instance_annotation_pilot,
)
from src.data.instance_annotation_validation import (
    validate_true_instance_annotation_pilot,
)
from src.data.pothole_mix_final_types import FINAL_CLASS_ORDER


def test_prepare_pilot_is_balanced_auditable_and_read_only(tmp_path: Path) -> None:
    dataset, subset_annotations, subset_manifest = _write_dataset_fixture(tmp_path)
    source_hashes = _dataset_hashes(dataset)
    output = tmp_path / "pilot"

    manifest = prepare_true_instance_annotation_pilot(
        dataset_root=dataset,
        subset_annotations_path=subset_annotations,
        subset_manifest_path=subset_manifest,
        output_dir=output,
    )

    assert manifest["summary"] == {
        "class_images": {
            "Alligator Crack": 7,
            "Longitudinal Crack": 7,
            "Transverse Crack": 6,
        },
        "human_annotation_status": "pending",
        "images": 20,
        "maximum_proxy_instances_per_image": 3,
        "proxy_instances": 34,
        "training_dataset_ready": False,
    }
    blank = _read_json(output / "annotations" / "instances_pilot_blank.json")
    assert len(blank["images"]) == 20
    assert blank["annotations"] == []
    assert [item["name"] for item in blank["categories"]] == list(
        FINAL_CLASS_ORDER
    )
    assert len(list((output / "images").iterdir())) == 20
    assert len(list((output / "reference_masks").glob("*.png"))) == 20
    assert len(list((output / "reference_overlays").glob("*.png"))) == 20
    assert (output / "annotation_protocol.md").is_file()
    assert (output / "review_decisions.csv").is_file()
    assert manifest == _read_json(output / "manifest.json")
    assert all(
        _sha256(path) == digest for path, digest in source_hashes.items()
    )


def test_prepare_pilot_is_deterministic_across_destinations(tmp_path: Path) -> None:
    dataset, subset_annotations, subset_manifest = _write_dataset_fixture(tmp_path)

    first = prepare_true_instance_annotation_pilot(
        dataset_root=dataset,
        subset_annotations_path=subset_annotations,
        subset_manifest_path=subset_manifest,
        output_dir=tmp_path / "pilot_a",
    )
    second = prepare_true_instance_annotation_pilot(
        dataset_root=dataset,
        subset_annotations_path=subset_annotations,
        subset_manifest_path=subset_manifest,
        output_dir=tmp_path / "pilot_b",
    )

    assert first == second
    assert (tmp_path / "pilot_a" / "summary.md").read_bytes() == (
        tmp_path / "pilot_b" / "summary.md"
    ).read_bytes()


def test_prepare_pilot_rejects_tampered_image_without_partial_output(
    tmp_path: Path,
) -> None:
    dataset, subset_annotations, subset_manifest = _write_dataset_fixture(tmp_path)
    image_path = next((dataset / "train" / "images").iterdir())
    image_path.write_bytes(image_path.read_bytes() + b"tampered")
    output = tmp_path / "pilot"

    with pytest.raises(ValueError, match="image SHA-256 differs"):
        prepare_true_instance_annotation_pilot(
            dataset_root=dataset,
            subset_annotations_path=subset_annotations,
            subset_manifest_path=subset_manifest,
            output_dir=output,
        )

    assert not output.exists()
    assert not list(tmp_path.glob(".pilot.tmp-*"))


def test_prepare_pilot_rejects_output_inside_dataset(tmp_path: Path) -> None:
    dataset, subset_annotations, subset_manifest = _write_dataset_fixture(tmp_path)

    with pytest.raises(ValueError, match="outside the source dataset"):
        prepare_true_instance_annotation_pilot(
            dataset_root=dataset,
            subset_annotations_path=subset_annotations,
            subset_manifest_path=subset_manifest,
            output_dir=dataset / "pilot",
        )


def test_validate_human_annotations_generates_all_overlays(
    tmp_path: Path,
) -> None:
    pilot = _prepared_pilot(tmp_path)
    human_annotations = _write_human_annotations(pilot, tmp_path / "human.json")
    output = tmp_path / "validation"

    report = validate_true_instance_annotation_pilot(
        pilot_dir=pilot,
        annotations_path=human_annotations,
        output_dir=output,
    )

    assert report["summary"] == {
        "annotations": 20,
        "classes": 3,
        "exact_rectangle_masks": 0,
        "human_overlay_review_pending": True,
        "images": 20,
        "machine_validation_passed": True,
        "maximum_instances_per_image": 1,
        "training_dataset_ready": False,
    }
    assert len(list((output / "overlays").glob("*.png"))) == 20
    assert (output / "validated_annotations.json").is_file()
    assert (output / "overlay_review.csv").is_file()
    assert report == _read_json(output / "validation_report.json")


def test_validate_rejects_exact_rectangle_without_partial_output(
    tmp_path: Path,
) -> None:
    pilot = _prepared_pilot(tmp_path)
    annotations_path = _write_human_annotations(
        pilot,
        tmp_path / "human.json",
    )
    payload = _read_json(annotations_path)
    payload["annotations"][0]["segmentation"] = [
        [5, 5, 25, 5, 25, 20, 5, 20]
    ]
    payload["annotations"][0]["bbox"] = [5, 5, 20, 15]
    payload["annotations"][0]["area"] = 300
    annotations_path.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "validation"

    with pytest.raises(ValueError, match="rectangle-like mask"):
        validate_true_instance_annotation_pilot(
            pilot_dir=pilot,
            annotations_path=annotations_path,
            output_dir=output,
        )

    assert not output.exists()


def test_validate_rejects_image_missing_its_expected_class(
    tmp_path: Path,
) -> None:
    pilot = _prepared_pilot(tmp_path)
    annotations_path = _write_human_annotations(
        pilot,
        tmp_path / "human.json",
    )
    payload = _read_json(annotations_path)
    payload["annotations"][0]["category_id"] = 1
    annotations_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="expected class is missing"):
        validate_true_instance_annotation_pilot(
            pilot_dir=pilot,
            annotations_path=annotations_path,
            output_dir=tmp_path / "validation",
        )


def test_validate_accepts_standard_compressed_coco_rle(tmp_path: Path) -> None:
    pilot = _prepared_pilot(tmp_path)
    annotations_path = _write_human_annotations(
        pilot,
        tmp_path / "human.json",
    )
    payload = _read_json(annotations_path)
    mask = np.zeros((32, 48), dtype=np.uint8)
    mask[5:19, 7:9] = 1
    mask[17:19, 7:22] = 1
    encoded = mask_utils.encode(np.asfortranarray(mask))
    payload["annotations"][0]["segmentation"] = {
        "counts": encoded["counts"].decode("ascii"),
        "size": [32, 48],
    }
    payload["annotations"][0]["bbox"] = mask_utils.toBbox(encoded).tolist()
    payload["annotations"][0]["area"] = float(mask_utils.area(encoded))
    annotations_path.write_text(json.dumps(payload), encoding="utf-8")

    report = validate_true_instance_annotation_pilot(
        pilot_dir=pilot,
        annotations_path=annotations_path,
        output_dir=tmp_path / "validation",
    )

    assert report["summary"]["machine_validation_passed"] is True


def test_prepare_and_validate_clis_report_status(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dataset, subset_annotations, subset_manifest = _write_dataset_fixture(tmp_path)
    pilot = tmp_path / "pilot"

    assert (
        prepare_main(
            [
                "--dataset-root",
                str(dataset),
                "--subset-annotations",
                str(subset_annotations),
                "--subset-manifest",
                str(subset_manifest),
                "--output-dir",
                str(pilot),
            ]
        )
        == 0
    )
    assert "Human annotation status: PENDING" in capsys.readouterr().out

    human_annotations = _write_human_annotations(pilot, tmp_path / "human.json")
    validation = tmp_path / "validation"
    assert (
        validate_main(
            [
                "--pilot-dir",
                str(pilot),
                "--annotations",
                str(human_annotations),
                "--output-dir",
                str(validation),
            ]
        )
        == 0
    )
    output = capsys.readouterr().out
    assert "Machine validation: PASSED" in output
    assert "Human overlay review: PENDING" in output


def _prepared_pilot(tmp_path: Path) -> Path:
    dataset, subset_annotations, subset_manifest = _write_dataset_fixture(tmp_path)
    pilot = tmp_path / "pilot"
    prepare_true_instance_annotation_pilot(
        dataset_root=dataset,
        subset_annotations_path=subset_annotations,
        subset_manifest_path=subset_manifest,
        output_dir=pilot,
    )
    return pilot


def _write_dataset_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    dataset = tmp_path / "dataset"
    images_dir = dataset / "train" / "images"
    images_dir.mkdir(parents=True)
    categories = [
        {"id": index, "name": name, "supercategory": "road_crack"}
        for index, name in enumerate(FINAL_CLASS_ORDER)
    ]
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    annotation_id = 1
    class_counts = (7, 7, 6)
    image_id = 1
    for class_id, count in enumerate(class_counts):
        for class_index in range(count):
            file_name = f"pilot_{image_id:02d}.png"
            image_path = images_dir / file_name
            image = np.full((32, 48, 3), 40 + image_id, dtype=np.uint8)
            assert cv2.imwrite(str(image_path), image)
            image_sha256 = _sha256(image_path)
            images.append(
                {
                    "canonical_class": FINAL_CLASS_ORDER[class_id],
                    "file_name": file_name,
                    "height": 32,
                    "id": image_id,
                    "source_image_sha256": image_sha256,
                    "source_mask_sha256": hashlib.sha256(
                        f"mask:{image_id}".encode()
                    ).hexdigest(),
                    "width": 48,
                }
            )
            proxy_instances = 3 if class_id == 0 else 1
            for instance_index in range(proxy_instances):
                x = 3 + instance_index * 10
                annotations.append(
                    {
                        "area": 30,
                        "bbox": [x, 6, 7, 8],
                        "category_id": class_id,
                        "id": annotation_id,
                        "image_id": image_id,
                        "iscrowd": 0,
                        "segmentation": [
                            [x, 6, x + 7, 8, x + 3, 14, x + 1, 10]
                        ],
                    }
                )
                annotation_id += 1
            image_id += 1
    source_payload = {
        "info": {"description": "fixture"},
        "categories": categories,
        "images": images,
        "annotations": annotations,
    }
    source_annotations = dataset / "train" / "annotations.json"
    _write_json(source_annotations, source_payload)
    artifact_hashes = {
        "train/annotations.json": _sha256(source_annotations),
        **{
            f"train/images/{image['file_name']}": _sha256(
                images_dir / image["file_name"]
            )
            for image in images
        },
    }
    _write_json(
        dataset / "dataset_manifest.json",
        {
            "schema_version": "1.0",
            "mode": "construct_pothole_mix_three_crack_stage_b",
            "artifact_hashes": artifact_hashes,
            "summary": {
                "dataset_construction_passed": True,
                "training_dataset_ready": False,
            },
        },
    )
    subset_dir = dataset / "mit_mask2former_overfit_balanced_v3"
    subset_dir.mkdir()
    subset_annotations = subset_dir / "annotations.json"
    _write_json(subset_annotations, source_payload)
    category_instances = {
        name: sum(
            annotation["category_id"] == class_id
            for annotation in annotations
        )
        for class_id, name in enumerate(FINAL_CLASS_ORDER)
    }
    subset_manifest = subset_dir / "manifest.json"
    _write_json(
        subset_manifest,
        {
            "schema_version": "1.1",
            "status": "pass",
            "engineering_only": True,
            "selection_policy": "class_balanced_low_density",
            "source_annotation_sha256": _sha256(source_annotations),
            "subset_annotation_sha256": _sha256(subset_annotations),
            "subset_size": 20,
            "selected_image_ids": list(range(1, 21)),
            "selected_positive_images": 20,
            "selected_negative_images": 0,
            "minimum_images_per_class": 2,
            "class_image_targets": dict(zip(FINAL_CLASS_ORDER, class_counts)),
            "category_images": dict(zip(FINAL_CLASS_ORDER, class_counts)),
            "category_instances": category_instances,
            "max_instances_per_image": 3,
            "class_balance_passed": True,
            "known_limitation": "engineering-only fixture",
        },
    )
    return dataset, subset_annotations, subset_manifest


def _write_human_annotations(pilot: Path, destination: Path) -> Path:
    blank = _read_json(pilot / "annotations" / "instances_pilot_blank.json")
    manifest = _read_json(pilot / "manifest.json")
    expected_by_file = {
        item["file_name"]: item["expected_class"]
        for item in manifest["images"]
    }
    category_by_name = {
        item["name"]: item["id"] for item in blank["categories"]
    }
    annotations = []
    for annotation_id, image in enumerate(blank["images"], start=1):
        category_id = category_by_name[expected_by_file[image["file_name"]]]
        offset = annotation_id % 4
        annotations.append(
            {
                "area": 46,
                "bbox": [5 + offset, 5, 14, 14],
                "category_id": category_id,
                "id": annotation_id,
                "image_id": image["id"],
                "iscrowd": 0,
                "segmentation": [
                    [
                        5 + offset,
                        5,
                        19 + offset,
                        8,
                        13 + offset,
                        19,
                        8 + offset,
                        13,
                    ]
                ],
            }
        )
    payload = {**blank, "annotations": annotations}
    _write_json(destination, payload)
    return destination


def _dataset_hashes(dataset: Path) -> dict[Path, str]:
    return {
        path: _sha256(path)
        for path in sorted(dataset.rglob("*"))
        if path.is_file()
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
