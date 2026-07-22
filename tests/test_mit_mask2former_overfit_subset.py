"""Tests for the deterministic CP1 MiT-Mask2Former overfit subset."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest  # type: ignore[reportMissingImports]
import yaml

from scripts.prepare_mit_mask2former_overfit import main
from src.models.mit_mask2former.contracts import ROAD_DAMAGE_CLASSES
from src.models.mit_mask2former.overfit_subset import create_overfit_subset


def _source_coco(
    *,
    reverse: bool = False,
    image_count: int = 24,
    classes: tuple[str, ...] = ROAD_DAMAGE_CLASSES,
) -> dict[str, Any]:
    images = [
        {
            "id": image_id,
            "file_name": f"img_{image_id:06d}.jpg",
            "width": 640,
            "height": 640,
        }
        for image_id in range(1, image_count + 1)
    ]
    annotations: list[dict[str, Any]] = []
    for image_id in range(1, max(1, image_count - 1)):
        category_id = 100 + ((image_id - 1) % len(classes))
        polygon = (
            [10, 10, 50, 10, 50, 50, 10, 50]
            if image_id != 2
            else [10, 10, 50, 10, 55, 30, 40, 50, 10, 45]
        )
        annotations.append(
            {
                "id": 1000 + image_id,
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [10, 10, 40, 40],
                "area": 1600,
                "iscrowd": 0,
                "segmentation": [polygon],
            }
        )
    categories = [
        {"id": 100 + index, "name": name}
        for index, name in enumerate(classes)
    ]
    if reverse:
        images.reverse()
        annotations.reverse()
        categories.reverse()
    return {
        "info": {"description": "CP1 fixture"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }


def _write_source(
    path: Path,
    *,
    reverse: bool = False,
    image_count: int = 24,
    classes: tuple[str, ...] = ROAD_DAMAGE_CLASSES,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            _source_coco(
                reverse=reverse,
                image_count=image_count,
                classes=classes,
            )
        ),
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_create_overfit_subset_is_deterministic_and_auditable(tmp_path: Path) -> None:
    source = tmp_path / "train" / "annotations.json"
    subset = tmp_path / "overfit" / "annotations.json"
    manifest = tmp_path / "overfit" / "manifest.json"
    _write_source(source)

    report = create_overfit_subset(
        source,
        subset,
        manifest,
        subset_size=20,
        seed=42,
    )

    payload = json.loads(subset.read_text(encoding="utf-8"))
    assert report["status"] == "pass"
    assert report["engineering_only"] is True
    assert report["seed"] == 42
    assert report["subset_size"] == 20
    assert report["source_annotation_sha256"] == _sha256(source)
    assert report["subset_annotation_sha256"] == _sha256(subset)
    assert report["selected_positive_images"] == 18
    assert report["selected_negative_images"] == 2
    assert report["selected_exact_rectangle_images"] >= 1
    assert report["selected_irregular_images"] >= 1
    assert len(report["selected_image_ids"]) == 20
    assert len(set(report["selected_image_ids"])) == 20
    assert set(report["category_instances"]) == set(ROAD_DAMAGE_CLASSES)
    assert all(report["category_instances"][name] >= 1 for name in ROAD_DAMAGE_CLASSES)
    assert [image["id"] for image in payload["images"]] == sorted(
        report["selected_image_ids"]
    )
    assert all(
        annotation["image_id"] in set(report["selected_image_ids"])
        for annotation in payload["annotations"]
    )
    assert [category["name"] for category in payload["categories"]] == list(
        ROAD_DAMAGE_CLASSES
    )
    assert json.loads(manifest.read_text(encoding="utf-8")) == report


def test_subset_selection_ignores_source_list_order(tmp_path: Path) -> None:
    source_a = tmp_path / "a.json"
    source_b = tmp_path / "b.json"
    _write_source(source_a)
    _write_source(source_b, reverse=True)

    report_a = create_overfit_subset(
        source_a,
        tmp_path / "a-subset.json",
        tmp_path / "a-manifest.json",
    )
    report_b = create_overfit_subset(
        source_b,
        tmp_path / "b-subset.json",
        tmp_path / "b-manifest.json",
    )

    assert report_a["selected_image_ids"] == report_b["selected_image_ids"]
    assert report_a["subset_annotation_sha256"] == report_b[
        "subset_annotation_sha256"
    ]


@pytest.mark.parametrize("subset_size", [19, 51])
def test_subset_rejects_size_outside_engineering_contract(
    tmp_path: Path,
    subset_size: int,
) -> None:
    source = tmp_path / "annotations.json"
    _write_source(source)

    with pytest.raises(ValueError, match="between 20 and 50"):
        create_overfit_subset(
            source,
            tmp_path / "subset.json",
            tmp_path / "manifest.json",
            subset_size=subset_size,
        )


def test_subset_rejects_source_smaller_than_requested(tmp_path: Path) -> None:
    source = tmp_path / "annotations.json"
    _write_source(source, image_count=19)

    with pytest.raises(ValueError, match="fewer images"):
        create_overfit_subset(
            source,
            tmp_path / "subset.json",
            tmp_path / "manifest.json",
        )


def test_subset_refuses_to_overwrite_source_annotations(tmp_path: Path) -> None:
    source = tmp_path / "annotations.json"
    _write_source(source)

    with pytest.raises(ValueError, match="must differ from the source"):
        create_overfit_subset(
            source,
            source,
            tmp_path / "manifest.json",
        )


def test_overfit_subset_cli_writes_outputs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    candidate_classes = ("Pothole", "Manhole", "Alligator Crack", "Patch")
    source = tmp_path / "annotations.json"
    subset = tmp_path / "subset.json"
    manifest = tmp_path / "manifest.json"
    _write_source(source, classes=candidate_classes)
    candidate_config = tmp_path / "candidate.yaml"
    candidate_config.write_text(
        yaml.safe_dump(
            {"classes": dict(enumerate(candidate_classes))},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "--config",
                str(candidate_config),
                "--source-annotations",
                str(source),
                "--output-annotations",
                str(subset),
                "--manifest",
                str(manifest),
            ]
        )
        == 0
    )
    assert subset.is_file()
    assert manifest.is_file()
    report = json.loads(manifest.read_text(encoding="utf-8"))
    assert set(report["category_instances"]) == set(candidate_classes)
    assert "[OK] MiT-Mask2Former overfit subset prepared" in capsys.readouterr().out


def test_overfit_subset_cli_reports_failure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--source-annotations", str(tmp_path / "missing.json")]) == 2
    assert "FileNotFoundError" in capsys.readouterr().err
