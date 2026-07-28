"""Tests for immutable construction of the final three-crack Stage-B dataset."""

from __future__ import annotations

import hashlib
import json
import stat
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest  # type: ignore[reportMissingImports]
import yaml

from scripts.build_pothole_mix_three_class_dataset import main
from scripts.check_yolo_dataset import validate_yolo_dataset
from src.data.pothole_mix_final_dataset import (
    FINAL_CLASS_ORDER,
    build_pothole_mix_three_class_dataset,
)
from src.data.pothole_mix_final_materializer import _validated_archive_members


GROUPS = (
    ("Longitudinal Crack", ("096", "097")),
    ("Transverse Crack", ("154", "521")),
    ("Transverse Crack", ("248", "252")),
)


def test_constructor_builds_deterministic_group_aware_coco_and_yolo(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)
    output = tmp_path / "stage_b_three_class_v1"

    report = _build(evidence, output)

    assert report["summary"] == {
        "candidate_images": 386,
        "classes": 3,
        "dataset_construction_passed": True,
        "max_instances_per_image": 1,
        "model_input_validation_ready": True,
        "scene_groups": 3,
        "training_dataset_ready": False,
    }
    assert report["splits"]["image_counts"] == {
        "test": 57,
        "train": 270,
        "val": 59,
    }
    assert report["splits"]["class_image_counts"] == {
        "Alligator Crack": {"test": 4, "train": 22, "val": 5},
        "Longitudinal Crack": {"test": 7, "train": 35, "val": 8},
        "Transverse Crack": {"test": 46, "train": 213, "val": 46},
    }
    assignments = {
        (item["canonical_class"], item["canonical_stem"]): item["split"]
        for item in report["assignments"]
    }
    for class_name, stems in GROUPS:
        assert len({assignments[(class_name, stem)] for stem in stems}) == 1

    observed_image_hashes: set[str] = set()
    observed_candidates: set[tuple[str, str]] = set()
    for split in ("train", "val", "test"):
        coco = _read_json(output / split / "annotations.json")
        assert coco["categories"] == [
            {"id": index, "name": class_name, "supercategory": "road_crack"}
            for index, class_name in enumerate(FINAL_CLASS_ORDER)
        ]
        assert len(coco["images"]) == report["splits"]["image_counts"][split]
        image_ids = {image["id"] for image in coco["images"]}
        assert len(image_ids) == len(coco["images"])
        for image in coco["images"]:
            image_path = output / split / "images" / image["file_name"]
            assert image_path.is_file()
            assert image["source_image_sha256"] == _sha256(image_path)
            assert image["source_image_sha256"] not in observed_image_hashes
            observed_image_hashes.add(image["source_image_sha256"])
            observed_candidates.add(
                (image["canonical_class"], image["canonical_stem"])
            )
        for annotation in coco["annotations"]:
            assert annotation["image_id"] in image_ids
            assert annotation["iscrowd"] == 0
            assert annotation["area"] > 0
            assert len(annotation["segmentation"]) == 1
            assert len(annotation["segmentation"][0]) >= 6
            assert annotation["proxy_instance_identity"] == (
                "external_contour_after_7px_dilation"
            )

    assert observed_candidates == set(evidence["candidate_keys"])
    assert len(observed_image_hashes) == 386
    yolo_summary = validate_yolo_dataset(output / "dataset.yaml")
    assert {
        split: counts["images"] for split, counts in yolo_summary.items()
    } == report["splits"]["image_counts"]
    assert {
        split: counts["instances"] for split, counts in yolo_summary.items()
    } == report["splits"]["annotation_counts"]

    dataset_yaml = yaml.safe_load(
        (output / "dataset.yaml").read_text(encoding="utf-8")
    )
    assert dataset_yaml["names"] == list(FINAL_CLASS_ORDER)
    assert dataset_yaml["nc"] == 3
    project_config = yaml.safe_load(
        (output / "project_config.yaml").read_text(encoding="utf-8")
    )
    assert project_config["classes"] == {
        0: "Alligator Crack",
        1: "Longitudinal Crack",
        2: "Transverse Crack",
    }
    assert project_config["paths"]["data_splits"] == str(output.resolve())
    assert project_config["sentinel"] == "preserved"
    manifest = _read_json(output / "dataset_manifest.json")
    assert manifest["summary"] == report["summary"]
    assert manifest["artifact_hashes"]
    assert "dataset_manifest.json" not in manifest["artifact_hashes"]


def test_constructor_is_deterministic_without_reusing_original_splits(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)

    first = _build(evidence, tmp_path / "first")
    second = _build(evidence, tmp_path / "second")

    assert first["assignments"] == second["assignments"]
    assert first["splits"] == second["splits"]
    assert {
        item["split"] for item in first["assignments"]
    } == {"train", "val", "test"}
    alligator = [
        item
        for item in first["assignments"]
        if item["canonical_class"] == "Alligator Crack"
    ]
    assert {item["split"] for item in alligator} == {
        "train",
        "val",
        "test",
    }


def test_constructor_rejects_stale_or_incomplete_evidence_atomically(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(tmp_path)

    with pytest.raises(ValueError, match="provenance report SHA-256 differs"):
        build_pothole_mix_three_class_dataset(
            selected_archive_path=evidence["archive"],
            selected_archive_sha256=_sha256(evidence["archive"]),
            conversion_policy_path=evidence["conversion_policy"],
            conversion_policy_sha256=_sha256(evidence["conversion_policy"]),
            provenance_report_path=evidence["provenance"],
            provenance_report_sha256="0" * 64,
            split_audit_report_path=evidence["split_audit"],
            split_audit_report_sha256=_sha256(evidence["split_audit"]),
            scene_policy_path=evidence["scene_policy"],
            scene_policy_sha256=_sha256(evidence["scene_policy"]),
            project_config_path=evidence["project_config"],
            project_config_sha256=_sha256(evidence["project_config"]),
            output_dir=tmp_path / "wrong-hash",
        )
    assert not (tmp_path / "wrong-hash").exists()

    with pytest.raises(ValueError, match="project config SHA-256 differs"):
        _build(
            evidence,
            tmp_path / "wrong-config-hash",
            project_config_sha256="0" * 64,
        )
    assert not (tmp_path / "wrong-config-hash").exists()

    wrong_upstream = _write_evidence(tmp_path / "wrong-upstream")
    provenance = _read_json(wrong_upstream["provenance"])
    provenance["upstream_evidence"]["conversion_policy_manifest"][
        "sha256"
    ] = "0" * 64
    _write_json(wrong_upstream["provenance"], provenance)
    with pytest.raises(
        ValueError,
        match="not bound to the conversion policy",
    ):
        _build(wrong_upstream, tmp_path / "wrong-upstream-output")
    assert not (tmp_path / "wrong-upstream-output").exists()

    scene_policy = _read_json(evidence["scene_policy"])
    scene_policy["scene_groups"].pop()
    _write_json(evidence["scene_policy"], scene_policy)
    with pytest.raises(ValueError, match="scene policy does not resolve every"):
        _build(evidence, tmp_path / "incomplete-groups")
    assert not (tmp_path / "incomplete-groups").exists()

    reduced = _write_evidence(
        tmp_path / "reduced",
        omit_last_candidate=True,
    )
    with pytest.raises(
        ValueError,
        match="conversion and provenance candidate sets differ",
    ):
        _build(reduced, tmp_path / "wrong-candidate-count")
    assert not (tmp_path / "wrong-candidate-count").exists()


def test_constructor_rejects_empty_converted_mask_and_existing_output(
    tmp_path: Path,
) -> None:
    evidence = _write_evidence(
        tmp_path,
        blank_key=("Alligator Crack", "a001"),
    )

    with pytest.raises(ValueError, match="produced no proxy instances"):
        _build(evidence, tmp_path / "empty-mask")
    assert not (tmp_path / "empty-mask").exists()

    evidence = _write_evidence(tmp_path / "second")
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError, match="already exists"):
        _build(evidence, existing)


def test_cli_publishes_versioned_dataset_but_keeps_training_gate_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evidence = _write_evidence(tmp_path)
    output = tmp_path / "stage_b_three_class_v1"

    exit_code = main(
        [
            "--selected-archive",
            str(evidence["archive"]),
            "--selected-archive-sha256",
            _sha256(evidence["archive"]),
            "--conversion-policy",
            str(evidence["conversion_policy"]),
            "--conversion-policy-sha256",
            _sha256(evidence["conversion_policy"]),
            "--provenance-report",
            str(evidence["provenance"]),
            "--provenance-report-sha256",
            _sha256(evidence["provenance"]),
            "--split-audit-report",
            str(evidence["split_audit"]),
            "--split-audit-report-sha256",
            _sha256(evidence["split_audit"]),
            "--scene-policy",
            str(evidence["scene_policy"]),
            "--scene-policy-sha256",
            _sha256(evidence["scene_policy"]),
            "--project-config",
            str(evidence["project_config"]),
            "--project-config-sha256",
            _sha256(evidence["project_config"]),
            "--output-dir",
            str(output),
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "[OK] Final three-class Stage-B dataset constructed" in captured.out
    assert "images: 386" in captured.out
    assert "Training dataset ready: NO" in captured.out


@pytest.mark.parametrize(
    ("kind", "message"),
    (
        ("unsafe", "unsafe path"),
        ("duplicate", "duplicate path"),
        ("symlink", "symbolic link"),
    ),
)
def test_archive_member_validation_rejects_unsafe_inputs(
    tmp_path: Path,
    kind: str,
    message: str,
) -> None:
    archive_path = tmp_path / f"{kind}.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        if kind == "unsafe":
            archive.writestr("../escape.png", b"unsafe")
        elif kind == "duplicate":
            archive.writestr("images/sample.png", b"first")
            archive.writestr("IMAGES/SAMPLE.PNG", b"second")
        else:
            member = zipfile.ZipInfo("images/link.png")
            member.create_system = 3
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
            archive.writestr(member, b"target.png")

    with zipfile.ZipFile(archive_path) as archive:
        with pytest.raises(ValueError, match=message):
            _validated_archive_members(archive)


def test_archive_member_validation_rejects_encrypted_member() -> None:
    member = zipfile.ZipInfo("images/encrypted.png")
    member.flag_bits = 0x1

    class EncryptedArchive:
        @staticmethod
        def infolist() -> list[zipfile.ZipInfo]:
            return [member]

    with pytest.raises(ValueError, match="encrypted file"):
        _validated_archive_members(EncryptedArchive())  # type: ignore[arg-type]


def _build(
    evidence: dict,
    output: Path,
    *,
    project_config_sha256: str | None = None,
) -> dict:
    return build_pothole_mix_three_class_dataset(
        selected_archive_path=evidence["archive"],
        selected_archive_sha256=_sha256(evidence["archive"]),
        conversion_policy_path=evidence["conversion_policy"],
        conversion_policy_sha256=_sha256(evidence["conversion_policy"]),
        provenance_report_path=evidence["provenance"],
        provenance_report_sha256=_sha256(evidence["provenance"]),
        split_audit_report_path=evidence["split_audit"],
        split_audit_report_sha256=_sha256(evidence["split_audit"]),
        scene_policy_path=evidence["scene_policy"],
        scene_policy_sha256=_sha256(evidence["scene_policy"]),
        project_config_path=evidence["project_config"],
        project_config_sha256=(
            project_config_sha256
            if project_config_sha256 is not None
            else _sha256(evidence["project_config"])
        ),
        output_dir=output,
        seed=42,
    )


def _write_evidence(
    root: Path,
    *,
    blank_key: tuple[str, str] | None = None,
    omit_last_candidate: bool = False,
) -> dict:
    root.mkdir(parents=True, exist_ok=True)
    candidates = [
        *[
            ("Alligator Crack", f"a{index:03d}")
            for index in range(1, 32)
        ],
        ("Longitudinal Crack", "096"),
        ("Longitudinal Crack", "097"),
        *[
            ("Longitudinal Crack", f"l{index:03d}")
            for index in range(3, 51)
        ],
        ("Transverse Crack", "154"),
        ("Transverse Crack", "521"),
        ("Transverse Crack", "248"),
        ("Transverse Crack", "252"),
        *[
            ("Transverse Crack", f"t{index:03d}")
            for index in range(5, 306)
        ],
    ]
    if omit_last_candidate:
        candidates = candidates[:-1]
    archive_path = root / "selected.zip"
    provenance_candidates = []
    policy_decisions = []
    with zipfile.ZipFile(archive_path, "w") as archive:
        for index, (class_name, stem) in enumerate(candidates):
            image_member = f"selected/{class_name}/Images/{stem}.png"
            mask_member = f"selected/{class_name}/Masks/{stem}.png"
            image = _encoded_image(index)
            mask = _encoded_mask(blank=(class_name, stem) == blank_key)
            archive.writestr(image_member, image)
            archive.writestr(mask_member, mask)
            provenance_candidates.append(
                {
                    "canonical_class": class_name,
                    "canonical_stem": stem,
                    "status": "resolved",
                    "selected": {
                        "image_member": image_member,
                        "image_sha256": _sha256_bytes(image),
                        "mask_member": mask_member,
                        "mask_sha256": _sha256_bytes(mask),
                    },
                    "original": {
                        "image_member": (
                            f"pothole-mix/training/source/images/{stem}.png"
                        ),
                        "mask_member": (
                            f"pothole-mix/training/source/masks/{stem}.png"
                        ),
                        "split": "training",
                        "subdataset": "source",
                    },
                }
            )
            policy_decisions.append(
                {
                    "canonical_class": class_name,
                    "canonical_stem": stem,
                    "image_member": image_member,
                    "mask_member": mask_member,
                    "current_instances": 1,
                    "disposition": "candidate",
                    "reasons": [],
                    "review_flags": [],
                }
            )

    conversion_policy_path = root / "conversion_policy.json"
    policy_decisions.extend(
        {
            "canonical_class": "Alligator Crack",
            "canonical_stem": f"excluded-over-capacity-{index}",
            "image_member": (
                f"selected/Alligator Crack/Images/excluded-{index}.png"
            ),
            "mask_member": (
                f"selected/Alligator Crack/Masks/excluded-{index}.png"
            ),
            "current_instances": 100 + index,
            "disposition": "quarantined",
            "reasons": ["current_instances_exceed_query_capacity"],
            "review_flags": [],
        }
        for index in range(1, 6)
    )
    conversion_policy = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_conversion_policy_decision",
        "taxonomy": _taxonomy(),
        "conversion_policy": {
            "accepted": True,
            "background_rule": "most_common_mask_colour",
            "contour_retrieval": "external_only",
            "current_merge_gap_px": 7,
            "instance_definition": (
                "each external contour after seven-pixel elliptical dilation "
                "and minimum-area filtering is one proxy instance"
            ),
            "instance_identity": "proxy_not_human_annotated",
            "min_area": 64.0,
            "raw_mask_semantics": "binary_class_mask_without_instance_identity",
        },
        "capacity_policy": {"query_capacity": 100},
        "summary": {
            "candidate_pairs": len(candidates),
            "comparison_pairs": len(policy_decisions),
            "conversion_policy_frozen": True,
            "proxy_instance_definition_frozen": True,
            "quarantined_over_capacity": 5,
            "training_dataset_ready": False,
        },
        "pair_decisions": policy_decisions,
    }
    _write_json(conversion_policy_path, conversion_policy)

    provenance_path = root / "provenance.json"
    provenance = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_candidate_provenance_reconstruction",
        "archives": {
            "selected": {
                "bytes": archive_path.stat().st_size,
                "sha256": _sha256(archive_path),
            }
        },
        "taxonomy": _taxonomy(),
        "upstream_evidence": {
            "conversion_policy_manifest": {
                "sha256": _sha256(conversion_policy_path),
            }
        },
        "summary": {
            "candidate_ambiguous": 0,
            "candidate_pairs": len(candidates),
            "candidate_resolved": len(candidates),
            "candidate_unresolved": 0,
            "provenance_gate_passed": True,
            "training_dataset_ready": False,
        },
        "candidates": provenance_candidates,
    }
    _write_json(provenance_path, provenance)

    split_audit_path = root / "split_audit.json"
    near_pairs = [
        _near_pair(class_name, stems, provenance_candidates)
        for class_name, stems in GROUPS
    ]
    split_audit = {
        "schema_version": "1.0",
        "mode": "read_only_pothole_mix_candidate_split_feasibility_audit",
        "inputs": {
            "selected_archive": {"sha256": _sha256(archive_path)},
            "provenance_report": {"sha256": _sha256(provenance_path)},
        },
        "taxonomy": _taxonomy(),
        "summary": {
            "candidate_images": len(candidates),
            "exact_duplicate_image_groups": 0,
            "near_duplicate_pairs": len(near_pairs),
            "original_split_reuse_ready": False,
            "scene_family_groups_frozen": False,
            "split_construction_ready": False,
            "training_dataset_ready": False,
        },
        "exact_duplicate_groups": [],
        "near_duplicate_pairs": near_pairs,
    }
    _write_json(split_audit_path, split_audit)

    scene_policy_path = root / "scene_policy.json"
    scene_policy = {
        "schema_version": "1.0",
        "mode": "frozen_pothole_mix_scene_group_decision",
        "split_audit_report_sha256": _sha256(split_audit_path),
        "taxonomy": _taxonomy(),
        "scene_groups": [
            {
                "group_id": f"scene-{index + 1:02d}",
                "canonical_class": class_name,
                "canonical_stems": list(stems),
                "decision": "same_scene_keep_in_one_split",
            }
            for index, (class_name, stems) in enumerate(GROUPS)
        ],
        "summary": {
            "all_near_duplicate_pairs_resolved": True,
            "scene_groups": 3,
            "training_dataset_ready": False,
        },
    }
    _write_json(scene_policy_path, scene_policy)
    project_config_path = root / "config.yaml"
    project_config_path.write_text(
        yaml.safe_dump(
            {
                "paths": {"data_splits": "data/splits"},
                "dataset": {
                    "train_ratio": 0.70,
                    "val_ratio": 0.15,
                    "test_ratio": 0.15,
                    "random_seed": 42,
                },
                "classes": {index: name for index, name in enumerate(FINAL_CLASS_ORDER)},
                "sentinel": "preserved",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return {
        "archive": archive_path,
        "candidate_keys": candidates,
        "conversion_policy": conversion_policy_path,
        "project_config": project_config_path,
        "provenance": provenance_path,
        "scene_policy": scene_policy_path,
        "split_audit": split_audit_path,
    }


def _near_pair(
    class_name: str,
    stems: tuple[str, ...],
    candidates: list[dict],
) -> dict:
    records = {
        (item["canonical_class"], item["canonical_stem"]): item
        for item in candidates
    }
    left = records[(class_name, stems[0])]
    right = records[(class_name, stems[1])]
    return {
        "crosses_class": False,
        "crosses_original_split": False,
        "hamming_distance": 2,
        "left": {
            "canonical_class": class_name,
            "canonical_stem": stems[0],
            "image_sha256": left["selected"]["image_sha256"],
        },
        "right": {
            "canonical_class": class_name,
            "canonical_stem": stems[1],
            "image_sha256": right["selected"]["image_sha256"],
        },
    }


def _taxonomy() -> dict:
    return {
        "class_ids": {
            class_name: index
            for index, class_name in enumerate(FINAL_CLASS_ORDER)
        },
        "class_order": list(FINAL_CLASS_ORDER),
    }


def _encoded_image(seed: int) -> bytes:
    image = np.full((64, 64, 3), (seed * 17) % 255, dtype=np.uint8)
    image[seed % 32 : seed % 32 + 8, 8:56] = (40, 120, 200)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def _encoded_mask(*, blank: bool) -> bytes:
    mask = np.zeros((64, 64, 3), dtype=np.uint8)
    if not blank:
        mask[20:44, 12:52] = (255, 255, 255)
    ok, encoded = cv2.imencode(".png", mask)
    assert ok
    return encoded.tobytes()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()
