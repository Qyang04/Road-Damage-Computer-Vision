"""Tests for the pre-training MiT-Mask2Former dataset/GT preview gate."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest  # type: ignore[reportMissingImports]
import torch
import yaml

from scripts.check_mit_mask2former_dataset import main
from src.models.mit_mask2former.contracts import (
    ROAD_DAMAGE_CLASSES,
    class_names_from_config,
)
from src.models.mit_mask2former.dataset_gate import (
    DatasetPreviewRuntime,
    InstanceDatasetSpec,
    build_dataloader_config,
    build_dataset_config,
    inspect_coco_dataset,
    run_dataset_preview,
)


def _write_coco_fixture(root: Path) -> InstanceDatasetSpec:
    image_dir = root / "train" / "images"
    image_dir.mkdir(parents=True)
    (image_dir / "sample.jpg").write_bytes(b"image fixture")
    categories = [
        {"id": 101 + index, "name": name}
        for index, name in enumerate(ROAD_DAMAGE_CLASSES)
    ]
    coco = {
        "images": [
            {"id": 42, "file_name": "sample.jpg", "width": 10, "height": 8}
        ],
        "annotations": [
            {
                "id": 7,
                "image_id": 42,
                "category_id": 101,
                "bbox": [1, 1, 6, 5],
                "area": 30,
                "iscrowd": 0,
                "segmentation": [[1, 1, 7, 1, 7, 6, 1, 6]],
            }
        ],
        "categories": categories,
    }
    (root / "train" / "annotations.json").write_text(
        json.dumps(coco),
        encoding="utf-8",
    )
    return InstanceDatasetSpec(
        name="fixture",
        data_root=root,
        ann_file="train/annotations.json",
        image_prefix="train/images",
    )


def _append_annotated_image(
    spec: InstanceDatasetSpec,
    *,
    image_id: int = 84,
    file_name: str = "requested.jpg",
) -> None:
    (spec.image_root / file_name).write_bytes(b"requested image fixture")
    coco = json.loads(spec.annotation_path.read_text(encoding="utf-8"))
    coco["images"].append(
        {"id": image_id, "file_name": file_name, "width": 10, "height": 8}
    )
    coco["annotations"].append(
        {
            "id": 8,
            "image_id": image_id,
            "category_id": 101,
            "bbox": [2, 2, 4, 3],
            "area": 12,
            "iscrowd": 0,
            "segmentation": [[2, 2, 6, 2, 6, 5, 2, 5]],
        }
    )
    spec.annotation_path.write_text(json.dumps(coco), encoding="utf-8")


def test_current_cp1_contract_has_the_expected_ten_class_names() -> None:
    assert ROAD_DAMAGE_CLASSES == (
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
    )


def test_active_class_contract_matches_project_config() -> None:
    config_path = Path(__file__).resolve().parents[1] / "config.yaml"
    project_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    configured_classes = tuple(project_config["classes"].values())

    assert class_names_from_config(project_config) == configured_classes


def test_dataset_spec_is_swappable_without_requiring_zero_based_coco_ids(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path)

    evidence = inspect_coco_dataset(spec)

    assert evidence["category_ids_by_class"] == {
        name: 101 + index for index, name in enumerate(ROAD_DAMAGE_CLASSES)
    }
    assert evidence["selected_image_id"] == 42
    assert evidence["selected_image_path"] == str(
        (tmp_path / "train" / "images" / "sample.jpg").resolve()
    )
    assert evidence["images"] == 1
    assert evidence["annotations"] == 1
    assert evidence["max_instances_per_image"] == 1
    assert evidence["selected_dataset_index"] == 0


def test_coco_preflight_selects_requested_annotated_image_id(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path)
    _append_annotated_image(spec)

    evidence = inspect_coco_dataset(spec, image_id=84)

    assert evidence["selected_image_id"] == 84
    assert evidence["selected_dataset_index"] == 1
    assert evidence["selected_instances"] == 1
    assert evidence["selected_image_path"] == str(
        (tmp_path / "train" / "images" / "requested.jpg").resolve()
    )


def test_selected_dataset_index_matches_framework_filtering_with_crowd_image(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path)
    (spec.image_root / "crowd.jpg").write_bytes(b"crowd image fixture")
    coco = json.loads(spec.annotation_path.read_text(encoding="utf-8"))
    coco["images"].insert(
        0,
        {"id": 21, "file_name": "crowd.jpg", "width": 10, "height": 8},
    )
    coco["annotations"].insert(
        0,
        {
            "id": 6,
            "image_id": 21,
            "category_id": 101,
            "bbox": [1, 1, 6, 5],
            "area": 30,
            "iscrowd": 1,
            "segmentation": [[1, 1, 7, 1, 7, 6, 1, 6]],
        },
    )
    spec.annotation_path.write_text(json.dumps(coco), encoding="utf-8")

    evidence = inspect_coco_dataset(spec, image_id=42)

    assert evidence["selected_dataset_index"] == 1


def test_coco_preflight_rejects_unknown_requested_image_id(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path)

    with pytest.raises(ValueError, match="requested image_id 999 does not exist"):
        inspect_coco_dataset(spec, image_id=999)


def test_coco_preflight_rejects_requested_image_without_instances(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path)
    coco = json.loads(spec.annotation_path.read_text(encoding="utf-8"))
    coco["images"].append(
        {"id": 84, "file_name": "empty.jpg", "width": 10, "height": 8}
    )
    spec.annotation_path.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(ValueError, match="requested image_id 84 has no non-crowd"):
        inspect_coco_dataset(spec, image_id=84)


def test_coco_preflight_rejects_category_name_drift(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path)
    annotation_path = tmp_path / "train" / "annotations.json"
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    coco["categories"][0]["name"] = "pothole"
    annotation_path.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(ValueError, match="category names"):
        inspect_coco_dataset(spec)


def test_coco_preflight_rejects_missing_selected_image(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path)
    (tmp_path / "train" / "images" / "sample.jpg").unlink()

    with pytest.raises(FileNotFoundError, match="selected image"):
        inspect_coco_dataset(spec)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("image_id", 999, "unknown image_id"),
        ("category_id", 999, "unknown category_id"),
        ("bbox", [1, 1, 0, 5], "width and height"),
        ("segmentation", [], "must not be empty"),
    ],
)
def test_coco_preflight_rejects_broken_instance_contracts(
    tmp_path: Path,
    field: str,
    value: object,
    message: str,
) -> None:
    spec = _write_coco_fixture(tmp_path)
    annotation_path = tmp_path / "train" / "annotations.json"
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))
    coco["annotations"][0][field] = value
    annotation_path.write_text(json.dumps(coco), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        inspect_coco_dataset(spec)


def test_dataset_spec_rejects_paths_outside_data_root(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="relative path"):
        InstanceDatasetSpec(
            name="unsafe",
            data_root=tmp_path,
            ann_file="../annotations.json",
            image_prefix="images",
        )


def test_dataset_spec_accepts_dataset_driven_class_names(tmp_path: Path) -> None:
    spec = InstanceDatasetSpec(
        name="candidate",
        data_root=tmp_path,
        ann_file="annotations.json",
        image_prefix="images",
        classes=("pothole",),
    )

    assert spec.classes == ("pothole",)


def test_dataset_configs_are_deterministic_and_keep_masks_aligned(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path)

    original = build_dataset_config(spec, transformed=False, image_size=640)
    transformed = build_dataset_config(spec, transformed=True, image_size=640)

    assert original["data_root"] == str(tmp_path.resolve())
    assert original["ann_file"] == "train/annotations.json"
    assert original["data_prefix"] == {"img": "train/images/"}
    assert original["metainfo"] == {"classes": ROAD_DAMAGE_CLASSES}
    assert original["pipeline"] == [
        {"type": "LoadImageFromFile"},
        {
            "type": "LoadAnnotations",
            "with_bbox": True,
            "with_mask": True,
            "poly2mask": True,
        },
        {"type": "PackDetInputs"},
    ]
    assert transformed["pipeline"] == [
        {"type": "LoadImageFromFile"},
        {
            "type": "LoadAnnotations",
            "with_bbox": True,
            "with_mask": True,
            "poly2mask": True,
        },
        {"type": "Resize", "scale": (640, 640), "keep_ratio": True},
        {
            "type": "Pad",
            "size": (640, 640),
            "pad_val": {"img": 0, "masks": 0, "seg": 255},
        },
        {"type": "PackDetInputs"},
    ]


def test_dataset_config_can_select_one_filtered_dataset_index(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path)

    config = build_dataset_config(
        spec,
        transformed=False,
        image_size=640,
        dataset_index=3,
    )

    assert config["indices"] == [3]


def test_dataloader_config_is_a_single_deterministic_batch() -> None:
    dataset = object()

    config = build_dataloader_config(dataset)

    assert config == {
        "batch_size": 1,
        "num_workers": 0,
        "persistent_workers": False,
        "drop_last": False,
        "sampler": {"type": "DefaultSampler", "shuffle": False},
        "collate_fn": {"type": "pseudo_collate"},
        "dataset": dataset,
    }


def test_dataset_config_rejects_model_incompatible_image_size(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path)

    with pytest.raises(ValueError, match="divisible by 32"):
        build_dataset_config(spec, transformed=True, image_size=100)


class FakeMasks:
    def __init__(self, height: int, width: int) -> None:
        self._values = np.ones((1, height, width), dtype=np.uint8)

    def to_ndarray(self) -> np.ndarray:
        return self._values.copy()


class FakeSample:
    def __init__(self, height: int, width: int) -> None:
        self.metainfo = {
            "img_id": 42,
            "img_path": "sample.jpg",
            "ori_shape": (8, 10),
            "img_shape": (height, width),
        }
        self.gt_instances = SimpleNamespace(
            labels=torch.tensor([0]),
            masks=FakeMasks(height, width),
        )


class FakeDataset:
    def __init__(self, transformed: bool) -> None:
        height, width = ((640, 640) if transformed else (8, 10))
        self.metainfo = {"classes": ROAD_DAMAGE_CLASSES}
        self.batch = {
            "inputs": [torch.zeros((3, height, width), dtype=torch.uint8)],
            "data_samples": [FakeSample(height, width)],
        }


def test_preview_gate_loads_same_real_sample_and_writes_gt_evidence(
    tmp_path: Path,
) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")
    registrations: list[bool] = []
    built_configs: list[dict[str, object]] = []
    rendered: list[Path] = []

    def build_dataset(config: dict[str, object]) -> FakeDataset:
        built_configs.append(config)
        transformed = any(
            step.get("type") == "Resize"
            for step in config["pipeline"]  # type: ignore[union-attr]
        )
        return FakeDataset(transformed)

    def build_dataloader(config: dict[str, object]):
        return [cast(FakeDataset, config["dataset"]).batch]

    def render_sample(
        input_tensor: torch.Tensor,
        data_sample: FakeSample,
        dataset_meta: Mapping[str, Any],
        output_path: Path,
    ) -> None:
        assert tuple(input_tensor.shape)[0] == 3
        assert data_sample.metainfo["img_id"] == 42
        assert dataset_meta["classes"] == ROAD_DAMAGE_CLASSES
        output_path.write_bytes(b"rendered")
        rendered.append(output_path)

    runtime = DatasetPreviewRuntime(
        register_modules=lambda: registrations.append(True),
        build_dataset=build_dataset,
        build_dataloader=build_dataloader,
        render_sample=render_sample,
    )

    report = run_dataset_preview(
        spec,
        output_dir=tmp_path / "preview",
        image_size=640,
        image_id=42,
        runtime=runtime,
    )

    assert report["status"] == "pass"
    assert report["engineering_only"] is True
    assert report["prediction_visualization"] is False
    dataset_report = cast(dict[str, object], report["dataset"])
    original_report = cast(dict[str, object], report["original"])
    transformed_report = cast(dict[str, object], report["transformed"])
    assert dataset_report["selected_image_id"] == 42
    assert original_report["input_shape"] == [3, 8, 10]
    assert transformed_report["input_shape"] == [3, 640, 640]
    assert original_report["labels"] == [0]
    assert transformed_report["labels"] == [0]
    assert original_report["mask_areas"] == [80]
    assert transformed_report["mask_areas"] == [409600]
    assert registrations == [True]
    assert len(built_configs) == 2
    assert all(config["indices"] == [0] for config in built_configs)
    assert rendered == [
        tmp_path / "preview" / "original_gt.png",
        tmp_path / "preview" / "transformed_gt.png",
    ]
    assert json.loads(
        (tmp_path / "preview" / "report.json").read_text(encoding="utf-8")
    ) == report


def test_preview_gate_rejects_sample_mismatch(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")

    def build_dataset(config: dict[str, object]) -> FakeDataset:
        transformed = any(
            step.get("type") == "Resize"
            for step in config["pipeline"]  # type: ignore[union-attr]
        )
        dataset = FakeDataset(transformed)
        if transformed:
            dataset.batch["data_samples"][0].metainfo["img_id"] = 99
        return dataset

    runtime = DatasetPreviewRuntime(
        register_modules=lambda: None,
        build_dataset=build_dataset,
        build_dataloader=lambda config: [
            cast(FakeDataset, config["dataset"]).batch
        ],
        render_sample=lambda *args: None,
    )

    with pytest.raises(RuntimeError, match="same image"):
        run_dataset_preview(
            spec,
            output_dir=tmp_path / "preview",
            runtime=runtime,
        )


def test_preview_gate_rejects_changed_labels(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")

    def build_dataset(config: dict[str, object]) -> FakeDataset:
        transformed = any(
            step.get("type") == "Resize"
            for step in config["pipeline"]  # type: ignore[union-attr]
        )
        dataset = FakeDataset(transformed)
        if transformed:
            dataset.batch["data_samples"][0].gt_instances.labels = torch.tensor([1])
        return dataset

    runtime = DatasetPreviewRuntime(
        register_modules=lambda: None,
        build_dataset=build_dataset,
        build_dataloader=lambda config: [
            cast(FakeDataset, config["dataset"]).batch
        ],
        render_sample=lambda *args: None,
    )

    with pytest.raises(RuntimeError, match="class labels"):
        run_dataset_preview(
            spec,
            output_dir=tmp_path / "preview",
            runtime=runtime,
        )


def test_preview_gate_requires_rendered_files(tmp_path: Path) -> None:
    spec = _write_coco_fixture(tmp_path / "dataset")

    def build_dataset(config: dict[str, object]) -> FakeDataset:
        transformed = any(
            step.get("type") == "Resize"
            for step in config["pipeline"]  # type: ignore[union-attr]
        )
        return FakeDataset(transformed)

    runtime = DatasetPreviewRuntime(
        register_modules=lambda: None,
        build_dataset=build_dataset,
        build_dataloader=lambda config: [
            cast(FakeDataset, config["dataset"]).batch
        ],
        render_sample=lambda *args: None,
    )

    with pytest.raises(RuntimeError, match="was not written"):
        run_dataset_preview(
            spec,
            output_dir=tmp_path / "preview",
            runtime=runtime,
        )


def test_dataset_gate_cli_passes_swappable_paths_to_runner(
    tmp_path: Path,
    capsys,
) -> None:
    observed: dict[str, object] = {}
    candidate_classes = ("Pothole", "Manhole", "Alligator Crack", "Patch")
    candidate_config = tmp_path / "candidate.yaml"
    candidate_config.write_text(
        yaml.safe_dump(
            {"classes": dict(enumerate(candidate_classes))},
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    def runner(spec: InstanceDatasetSpec, **kwargs: object) -> dict[str, object]:
        observed.update(spec=spec, **kwargs)
        return {"status": "pass", "dataset": {"selected_image_id": 42}}

    exit_code = main(
        [
            "--config",
            str(candidate_config),
            "--data-root",
            str(tmp_path),
            "--ann-file",
            "custom/instances.json",
            "--image-prefix",
            "custom/images",
            "--output-dir",
            str(tmp_path / "out"),
            "--image-size",
            "512",
            "--image-id",
            "84",
            "--json",
        ],
        runner=runner,
    )

    assert exit_code == 0
    assert observed["spec"] == InstanceDatasetSpec(
        name="current-cp1-train",
        data_root=tmp_path,
        ann_file="custom/instances.json",
        image_prefix="custom/images",
        classes=candidate_classes,
    )
    assert observed["output_dir"] == tmp_path / "out"
    assert observed["image_size"] == 512
    assert observed["image_id"] == 84
    assert json.loads(capsys.readouterr().out)["status"] == "pass"


def test_dataset_gate_cli_reports_failure(capsys) -> None:
    def runner(*args: object, **kwargs: object) -> dict[str, object]:
        raise RuntimeError("dataset gate failed")

    assert main([], runner=runner) == 2
    assert capsys.readouterr().err == "ERROR: RuntimeError: dataset gate failed\n"


def test_dataset_gate_cli_reports_invalid_spec(capsys) -> None:
    assert main(["--ann-file", "../outside.json"]) == 2
    assert "annotation file must be a relative path" in capsys.readouterr().err


def test_dataset_gate_cli_human_output(capsys) -> None:
    report = {
        "status": "pass",
        "dataset": {"selected_image_id": 42},
        "original": {"input_shape": [3, 8, 10]},
        "transformed": {"input_shape": [3, 640, 640]},
        "outputs": {"report": "report.json"},
    }

    assert main([], runner=lambda *args, **kwargs: report) == 0

    output = capsys.readouterr().out
    assert "Original GT:" in output
    assert "Transformed GT:" in output
    assert "[OK] MiT-Mask2Former dataset/GT preview gate passed" in output
