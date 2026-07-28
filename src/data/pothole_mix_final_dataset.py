"""Construct the immutable final three-crack Stage-B model dataset."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
from typing import Any

from src.data.pothole_mix_final_artifacts import publish_final_dataset
from src.data.pothole_mix_final_evidence import (
    assert_frozen_file_unchanged as _assert_frozen_file_unchanged,
    freeze_expected_file as _freeze_expected_file,
    load_frozen_json as _load_frozen_json,
    load_frozen_yaml as _load_frozen_yaml,
)
from src.data.pothole_mix_final_materializer import materialize_dataset
from src.data.pothole_mix_final_types import (
    APPROVED_CANDIDATE_COUNTS,
    CONVERSION_POLICY_MODE,
    DEFAULT_RATIOS,
    FINAL_CLASS_ORDER,
    PROVENANCE_MODE,
    SCENE_POLICY_MODE,
    SCHEMA_VERSION,
    SPLIT_AUDIT_MODE,
    SPLITS,
    Candidate as _Candidate,
    FrozenFile as _FrozenFile,
    SceneGroup as _SceneGroup,
)
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_APPROVED_SCENE_POLICY_PATH = (
    Path(__file__).resolve().parent
    / "policies"
    / "stage_b_three_class_scene_groups_v1.json"
)


def build_pothole_mix_three_class_dataset(
    *,
    selected_archive_path: str | Path,
    selected_archive_sha256: str,
    conversion_policy_path: str | Path,
    conversion_policy_sha256: str,
    provenance_report_path: str | Path,
    provenance_report_sha256: str,
    split_audit_report_path: str | Path,
    split_audit_report_sha256: str,
    scene_policy_path: str | Path,
    scene_policy_sha256: str,
    project_config_path: str | Path,
    project_config_sha256: str,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Build COCO and YOLO inputs from the exact approved candidate evidence."""

    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(
            f"Final dataset output directory already exists: {destination}"
        )
    if not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    archive = _freeze_expected_file(
        Path(selected_archive_path).resolve(),
        expected_sha256=selected_archive_sha256,
        label="selected archive",
    )
    conversion, conversion_file = _load_frozen_json(
        Path(conversion_policy_path).resolve(),
        expected_sha256=conversion_policy_sha256,
        label="conversion policy",
    )
    provenance, provenance_file = _load_frozen_json(
        Path(provenance_report_path).resolve(),
        expected_sha256=provenance_report_sha256,
        label="provenance report",
    )
    split_audit, split_audit_file = _load_frozen_json(
        Path(split_audit_report_path).resolve(),
        expected_sha256=split_audit_report_sha256,
        label="split audit report",
    )
    scene_policy, scene_policy_file = _load_frozen_json(
        Path(scene_policy_path).resolve(),
        expected_sha256=scene_policy_sha256,
        label="scene policy",
    )
    config, config_file = _load_frozen_yaml(
        Path(project_config_path).resolve(),
        expected_sha256=project_config_sha256,
        label="project config",
    )
    candidates, min_area, merge_gap_px, query_capacity = _validate_chain(
        archive=archive,
        conversion=conversion,
        conversion_file=conversion_file,
        provenance=provenance,
        provenance_file=provenance_file,
        split_audit=split_audit,
        split_audit_file=split_audit_file,
    )
    groups = _validate_scene_policy(
        scene_policy,
        scene_policy_file=scene_policy_file,
        split_audit=split_audit,
        split_audit_file=split_audit_file,
        candidate_keys={candidate.key for candidate in candidates},
    )
    assignments, split_details = _assign_groups(
        candidates,
        groups,
        seed=seed,
    )

    frozen_inputs = (
        archive,
        conversion_file,
        provenance_file,
        split_audit_file,
        scene_policy_file,
        config_file,
    )

    def verify_inputs() -> None:
        for frozen in frozen_inputs:
            _assert_frozen_file_unchanged(frozen)

    def build_staging(staging: Path) -> dict[str, Any]:
        return materialize_dataset(
            staging=staging,
            destination=destination,
            archive=archive,
            candidates=candidates,
            assignments=assignments,
            groups=groups,
            split_details=split_details,
            min_area=min_area,
            merge_gap_px=merge_gap_px,
            query_capacity=query_capacity,
            seed=seed,
            config=config,
            evidence_files={
                "conversion_policy": conversion_file,
                "project_config": config_file,
                "provenance_report": provenance_file,
                "scene_policy": scene_policy_file,
                "split_audit_report": split_audit_file,
            },
        )

    return publish_final_dataset(
        destination,
        build_staging=build_staging,
        pre_publish_check=verify_inputs,
    )


def _validate_chain(
    *,
    archive: _FrozenFile,
    conversion: dict[str, Any],
    conversion_file: _FrozenFile,
    provenance: dict[str, Any],
    provenance_file: _FrozenFile,
    split_audit: dict[str, Any],
    split_audit_file: _FrozenFile,
) -> tuple[list[_Candidate], float, int, int]:
    _validate_document_identity(
        conversion,
        expected_mode=CONVERSION_POLICY_MODE,
        label="conversion policy",
    )
    _validate_document_identity(
        provenance,
        expected_mode=PROVENANCE_MODE,
        label="provenance report",
    )
    _validate_document_identity(
        split_audit,
        expected_mode=SPLIT_AUDIT_MODE,
        label="split audit report",
    )
    for label, document in (
        ("conversion policy", conversion),
        ("provenance report", provenance),
        ("split audit report", split_audit),
    ):
        _validate_taxonomy(document.get("taxonomy"), label=label)

    conversion_rule = conversion.get("conversion_policy")
    capacity_rule = conversion.get("capacity_policy")
    conversion_summary = conversion.get("summary")
    if (
        not isinstance(conversion_rule, dict)
        or conversion_rule.get("accepted") is not True
        or conversion_rule.get("background_rule")
        != "most_common_mask_colour"
        or conversion_rule.get("contour_retrieval") != "external_only"
        or conversion_rule.get("instance_identity")
        != "proxy_not_human_annotated"
        or not isinstance(conversion_summary, dict)
        or conversion_summary.get("conversion_policy_frozen") is not True
        or conversion_summary.get("proxy_instance_definition_frozen")
        is not True
        or conversion_summary.get("training_dataset_ready") is not False
        or not isinstance(capacity_rule, dict)
    ):
        raise ValueError("conversion policy is not frozen for construction")
    min_area = conversion_rule.get("min_area")
    merge_gap_px = conversion_rule.get("current_merge_gap_px")
    query_capacity = capacity_rule.get("query_capacity")
    if (
        not isinstance(min_area, (int, float))
        or float(min_area) <= 0
        or not isinstance(merge_gap_px, int)
        or merge_gap_px != 7
        or not isinstance(query_capacity, int)
        or query_capacity <= 0
    ):
        raise ValueError("conversion or capacity parameters are invalid")

    archive_record = provenance.get("archives", {}).get("selected")
    provenance_summary = provenance.get("summary")
    raw_candidates = provenance.get("candidates")
    if (
        not isinstance(archive_record, dict)
        or archive_record.get("sha256") != archive.sha256
        or archive_record.get("bytes") != archive.path.stat().st_size
        or not isinstance(provenance_summary, dict)
        or provenance_summary.get("provenance_gate_passed") is not True
        or provenance_summary.get("candidate_ambiguous") != 0
        or provenance_summary.get("candidate_unresolved") != 0
        or provenance_summary.get("training_dataset_ready") is not False
        or not isinstance(raw_candidates, list)
        or not raw_candidates
    ):
        raise ValueError("provenance report is not construction-ready evidence")

    decisions = conversion.get("pair_decisions")
    if not isinstance(decisions, list):
        raise ValueError("conversion policy lacks pair decisions")
    decisions_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    all_decision_keys: set[tuple[str, str]] = set()
    quarantined = 0
    for decision in decisions:
        if not isinstance(decision, dict):
            raise ValueError("conversion pair decisions must be objects")
        key = (
            decision.get("canonical_class"),
            decision.get("canonical_stem"),
        )
        if (
            key[0] not in FINAL_CLASS_ORDER
            or not isinstance(key[1], str)
            or not key[1]
            or key in all_decision_keys
        ):
            raise ValueError("conversion policy contains an invalid pair key")
        all_decision_keys.add(key)
        instances = decision.get("current_instances")
        disposition = decision.get("disposition")
        if (
            not isinstance(instances, int)
            or instances <= 0
            or not isinstance(decision.get("review_flags"), list)
        ):
            raise ValueError(f"conversion decision is invalid for {key}")
        if disposition == "candidate":
            if decision.get("reasons") != [] or instances > query_capacity:
                raise ValueError(f"candidate policy is invalid for {key}")
            decisions_by_key[key] = decision
        elif disposition == "quarantined":
            if (
                instances <= query_capacity
                or decision.get("reasons")
                != ["current_instances_exceed_query_capacity"]
            ):
                raise ValueError(f"quarantine policy is invalid for {key}")
            quarantined += 1
        else:
            raise ValueError(f"conversion disposition is invalid for {key}")

    candidates = [
        _candidate_from_record(raw, decisions_by_key)
        for raw in raw_candidates
    ]
    observed_keys = {candidate.key for candidate in candidates}
    observed_counts = {
        class_name: sum(
            candidate.canonical_class == class_name
            for candidate in candidates
        )
        for class_name in FINAL_CLASS_ORDER
    }
    if (
        len(observed_keys) != len(candidates)
        or observed_keys != set(decisions_by_key)
        or observed_counts != APPROVED_CANDIDATE_COUNTS
        or provenance_summary.get("candidate_pairs") != len(candidates)
        or provenance_summary.get("candidate_resolved") != len(candidates)
        or conversion_summary.get("candidate_pairs") != len(candidates)
        or conversion_summary.get("comparison_pairs") != len(decisions)
        or conversion_summary.get("quarantined_over_capacity") != quarantined
    ):
        raise ValueError("conversion and provenance candidate sets differ")

    provenance_upstream = provenance.get("upstream_evidence")
    conversion_evidence = (
        provenance_upstream.get("conversion_policy_manifest")
        if isinstance(provenance_upstream, dict)
        else None
    )
    if (
        not isinstance(conversion_evidence, dict)
        or conversion_evidence.get("sha256") != conversion_file.sha256
    ):
        raise ValueError(
            "provenance report is not bound to the conversion policy"
        )

    audit_inputs = split_audit.get("inputs")
    audit_summary = split_audit.get("summary")
    if (
        not isinstance(audit_inputs, dict)
        or audit_inputs.get("selected_archive", {}).get("sha256")
        != archive.sha256
        or audit_inputs.get("provenance_report", {}).get("sha256")
        != provenance_file.sha256
        or not isinstance(audit_summary, dict)
        or audit_summary.get("candidate_images") != len(candidates)
        or audit_summary.get("exact_duplicate_image_groups") != 0
        or audit_summary.get("original_split_reuse_ready") is not False
        or audit_summary.get("scene_family_groups_frozen") is not False
        or audit_summary.get("split_construction_ready") is not False
        or audit_summary.get("training_dataset_ready") is not False
        or split_audit.get("exact_duplicate_groups") != []
    ):
        raise ValueError("split audit is not valid construction evidence")
    if split_audit_file.sha256 == provenance_file.sha256:
        raise ValueError("split audit and provenance evidence identities collide")
    return candidates, float(min_area), merge_gap_px, query_capacity


def _candidate_from_record(
    raw: Any,
    decisions: dict[tuple[str, str], dict[str, Any]],
) -> _Candidate:
    if not isinstance(raw, dict) or raw.get("status") != "resolved":
        raise ValueError("every provenance candidate must be resolved")
    key = (raw.get("canonical_class"), raw.get("canonical_stem"))
    selected = raw.get("selected")
    original = raw.get("original")
    decision = decisions.get(key)
    if (
        key[0] not in FINAL_CLASS_ORDER
        or not isinstance(key[1], str)
        or not key[1]
        or not isinstance(selected, dict)
        or not isinstance(original, dict)
        or decision is None
    ):
        raise ValueError("provenance contains an invalid candidate")
    image_member = selected.get("image_member")
    mask_member = selected.get("mask_member")
    image_sha256 = selected.get("image_sha256")
    mask_sha256 = selected.get("mask_sha256")
    for member in (image_member, mask_member):
        if not isinstance(member, str) or _unsafe_member(member):
            raise ValueError(f"candidate contains an unsafe member path: {member}")
    for digest in (image_sha256, mask_sha256):
        if not isinstance(digest, str) or _SHA256_PATTERN.fullmatch(digest) is None:
            raise ValueError("candidate contains an invalid source hash")
    if (
        decision.get("image_member") != image_member
        or decision.get("mask_member") != mask_member
    ):
        raise ValueError(f"candidate policy identity differs for {key}")
    original_image = original.get("image_member")
    original_mask = original.get("mask_member")
    if (
        not isinstance(original_image, str)
        or _unsafe_member(original_image)
        or not isinstance(original_mask, str)
        or _unsafe_member(original_mask)
        or not isinstance(original.get("split"), str)
        or not isinstance(original.get("subdataset"), str)
    ):
        raise ValueError("candidate original provenance is invalid")
    return _Candidate(
        canonical_class=str(key[0]),
        canonical_stem=key[1],
        image_member=image_member,
        image_sha256=image_sha256,
        mask_member=mask_member,
        mask_sha256=mask_sha256,
        original_image_member=original_image,
        original_mask_member=original_mask,
        original_split=original["split"],
        original_subdataset=original["subdataset"],
        expected_instances=decision["current_instances"],
        review_flags=tuple(decision["review_flags"]),
    )


def _validate_scene_policy(
    scene_policy: dict[str, Any],
    *,
    scene_policy_file: _FrozenFile,
    split_audit: dict[str, Any],
    split_audit_file: _FrozenFile,
    candidate_keys: set[tuple[str, str]],
) -> list[_SceneGroup]:
    _validate_document_identity(
        scene_policy,
        expected_mode=SCENE_POLICY_MODE,
        label="scene policy",
    )
    _validate_taxonomy(scene_policy.get("taxonomy"), label="scene policy")
    summary = scene_policy.get("summary")
    raw_groups = scene_policy.get("scene_groups")
    if (
        scene_policy.get("split_audit_report_sha256")
        != split_audit_file.sha256
        or not isinstance(summary, dict)
        or summary.get("all_near_duplicate_pairs_resolved") is not True
        or summary.get("training_dataset_ready") is not False
        or not isinstance(raw_groups, list)
    ):
        raise ValueError("scene policy is not frozen against the split audit")
    groups: list[_SceneGroup] = []
    grouped_keys: set[tuple[str, str]] = set()
    for raw in raw_groups:
        if not isinstance(raw, dict):
            raise ValueError("scene groups must be objects")
        group_id = raw.get("group_id")
        class_name = raw.get("canonical_class")
        stems = raw.get("canonical_stems")
        if (
            not isinstance(group_id, str)
            or not group_id
            or class_name not in FINAL_CLASS_ORDER
            or not isinstance(stems, list)
            or len(stems) < 2
            or len(stems) != len(set(stems))
            or raw.get("decision") != "same_scene_keep_in_one_split"
        ):
            raise ValueError("scene policy contains an invalid group")
        keys = tuple((class_name, stem) for stem in stems)
        if (
            any(not isinstance(stem, str) or not stem for stem in stems)
            or not set(keys).issubset(candidate_keys)
            or grouped_keys.intersection(keys)
        ):
            raise ValueError("scene policy contains invalid candidate membership")
        grouped_keys.update(keys)
        groups.append(
            _SceneGroup(
                group_id=group_id,
                canonical_class=class_name,
                candidate_keys=keys,
            )
        )
    audit_pairs = {
        frozenset(
            (
                (
                    pair["left"]["canonical_class"],
                    pair["left"]["canonical_stem"],
                ),
                (
                    pair["right"]["canonical_class"],
                    pair["right"]["canonical_stem"],
                ),
            )
        )
        for pair in split_audit.get("near_duplicate_pairs", [])
        if isinstance(pair, dict)
    }
    resolved_pairs = {
        pair
        for group in groups
        for pair in _pairs(group.candidate_keys)
    }
    if audit_pairs != resolved_pairs:
        raise ValueError(
            "scene policy does not resolve every split-audit pair exactly"
        )
    approved_groups = _load_approved_scene_groups()
    observed_groups = {
        (
            group.canonical_class,
            frozenset(key[1] for key in group.candidate_keys),
        )
        for group in groups
    }
    if (
        summary.get("scene_groups") != len(groups)
        or len({group.group_id for group in groups}) != len(groups)
        or observed_groups != approved_groups
        or scene_policy_file.sha256 == split_audit_file.sha256
    ):
        raise ValueError("scene policy summary or identity is invalid")
    return sorted(groups, key=lambda item: item.group_id)


def _load_approved_scene_groups() -> set[tuple[str, frozenset[str]]]:
    if not _APPROVED_SCENE_POLICY_PATH.is_file():
        raise FileNotFoundError(
            "checked-in Stage-B scene policy does not exist: "
            f"{_APPROVED_SCENE_POLICY_PATH}"
        )
    try:
        policy = json.loads(
            _APPROVED_SCENE_POLICY_PATH.read_text(encoding="utf-8")
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            "checked-in Stage-B scene policy is not valid JSON"
        ) from exc
    if not isinstance(policy, dict):
        raise ValueError("checked-in Stage-B scene policy must be an object")
    _validate_document_identity(
        policy,
        expected_mode=SCENE_POLICY_MODE,
        label="checked-in scene policy",
    )
    _validate_taxonomy(
        policy.get("taxonomy"),
        label="checked-in scene policy",
    )
    raw_groups = policy.get("scene_groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise ValueError("checked-in Stage-B scene policy has no groups")
    approved: set[tuple[str, frozenset[str]]] = set()
    for raw in raw_groups:
        if not isinstance(raw, dict):
            raise ValueError("checked-in scene groups must be objects")
        class_name = raw.get("canonical_class")
        stems = raw.get("canonical_stems")
        if (
            class_name not in FINAL_CLASS_ORDER
            or not isinstance(stems, list)
            or len(stems) < 2
            or any(not isinstance(stem, str) or not stem for stem in stems)
        ):
            raise ValueError("checked-in scene group is invalid")
        approved.add((class_name, frozenset(stems)))
    if len(approved) != len(raw_groups):
        raise ValueError("checked-in scene policy contains duplicate groups")
    return approved


def _assign_groups(
    candidates: list[_Candidate],
    scene_groups: list[_SceneGroup],
    *,
    seed: int,
) -> tuple[dict[tuple[str, str], str], dict[str, Any]]:
    by_key = {candidate.key: candidate for candidate in candidates}
    groups_by_class: dict[str, list[tuple[str, tuple[tuple[str, str], ...]]]] = {
        class_name: [] for class_name in FINAL_CLASS_ORDER
    }
    grouped: set[tuple[str, str]] = set()
    for group in scene_groups:
        groups_by_class[group.canonical_class].append(
            (group.group_id, group.candidate_keys)
        )
        grouped.update(group.candidate_keys)
    for candidate in candidates:
        if candidate.key not in grouped:
            groups_by_class[candidate.canonical_class].append(
                (
                    f"singleton:{candidate.canonical_class}:{candidate.canonical_stem}",
                    (candidate.key,),
                )
            )

    assignments: dict[tuple[str, str], str] = {}
    targets_by_class: dict[str, dict[str, int]] = {}
    group_assignments: list[dict[str, Any]] = []
    for class_name in FINAL_CLASS_ORDER:
        class_groups = groups_by_class[class_name]
        class_total = sum(len(keys) for _, keys in class_groups)
        targets = _target_counts(class_total)
        targets_by_class[class_name] = targets
        remaining = dict(targets)
        ordered = sorted(
            class_groups,
            key=lambda item: (
                -len(item[1]),
                _stable_order(seed, class_name, item[0]),
                item[0],
            ),
        )
        for group_id, keys in ordered:
            size = len(keys)
            fits = [split for split in SPLITS if remaining[split] >= size]
            if not fits:
                raise ValueError(
                    f"scene groups cannot satisfy split targets for {class_name}"
                )
            split = max(
                fits,
                key=lambda value: (
                    remaining[value] / max(targets[value], 1),
                    remaining[value],
                    -SPLITS.index(value),
                ),
            )
            remaining[split] -= size
            for key in keys:
                if key not in by_key or key in assignments:
                    raise ValueError("split assignment contains an invalid candidate")
                assignments[key] = split
            group_assignments.append(
                {
                    "canonical_class": class_name,
                    "candidate_stems": [key[1] for key in keys],
                    "group_id": group_id,
                    "split": split,
                }
            )
        if any(remaining.values()):
            raise ValueError(f"split targets were not filled for {class_name}")
    if set(assignments) != set(by_key):
        raise ValueError("split assignment does not cover every candidate")
    return assignments, {
        "group_assignments": sorted(
            group_assignments,
            key=lambda item: (item["canonical_class"], item["group_id"]),
        ),
        "ratios": dict(DEFAULT_RATIOS),
        "seed": seed,
        "targets_by_class": targets_by_class,
    }


def _target_counts(total: int) -> dict[str, int]:
    raw = {split: total * DEFAULT_RATIOS[split] for split in SPLITS}
    counts = {split: math.floor(raw[split]) for split in SPLITS}
    missing = total - sum(counts.values())
    order = sorted(
        SPLITS,
        key=lambda split: (-(raw[split] - counts[split]), SPLITS.index(split)),
    )
    for split in order[:missing]:
        counts[split] += 1
    if total >= len(SPLITS):
        for split in SPLITS:
            if counts[split] > 0:
                continue
            donor = max(
                SPLITS,
                key=lambda value: (counts[value], -SPLITS.index(value)),
            )
            if counts[donor] <= 1:
                raise ValueError("cannot provide every split with class support")
            counts[donor] -= 1
            counts[split] += 1
    return counts


def _validate_document_identity(
    document: dict[str, Any],
    *,
    expected_mode: str,
    label: str,
) -> None:
    if (
        document.get("schema_version") != SCHEMA_VERSION
        or document.get("mode") != expected_mode
    ):
        raise ValueError(f"{label} identity is invalid")


def _validate_taxonomy(value: Any, *, label: str) -> None:
    expected_ids = {
        class_name: index
        for index, class_name in enumerate(FINAL_CLASS_ORDER)
    }
    if (
        not isinstance(value, dict)
        or tuple(value.get("class_order", ())) != FINAL_CLASS_ORDER
        or value.get("class_ids") != expected_ids
    ):
        raise ValueError(f"{label} taxonomy differs from the frozen scope")


def _pairs(
    keys: tuple[tuple[str, str], ...],
) -> set[frozenset[tuple[str, str]]]:
    return {
        frozenset((keys[left], keys[right]))
        for left in range(len(keys))
        for right in range(left + 1, len(keys))
    }


def _stable_order(seed: int, class_name: str, group_id: str) -> str:
    return hashlib.sha256(
        f"{seed}|{class_name}|{group_id}".encode("utf-8")
    ).hexdigest()


def _unsafe_member(value: str) -> bool:
    normalized = value.replace("\\", "/")
    path = PurePosixPath(normalized)
    return (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(part.endswith(":") for part in path.parts)
    )
