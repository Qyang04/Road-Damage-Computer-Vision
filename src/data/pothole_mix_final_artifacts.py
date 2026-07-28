"""Atomic publication helpers for the final three-crack Stage-B dataset."""

from __future__ import annotations

import json
import hashlib
import shutil
import tempfile
from pathlib import Path
from typing import Any, Callable


DatasetBuilder = Callable[[Path], dict[str, Any]]


def publish_final_dataset(
    output_dir: Path,
    *,
    build_staging: DatasetBuilder,
    pre_publish_check: Callable[[], None],
) -> dict[str, Any]:
    """Build into a sibling staging directory and publish with one rename."""

    destination = output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        report = build_staging(staging)
        pre_publish_check()
        staging.rename(destination)
        return report
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def write_json(path: Path, value: dict[str, Any]) -> None:
    """Write canonical, finite JSON."""

    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def artifact_hashes(root: Path) -> dict[str, str]:
    """Hash every published artifact except the self-describing manifest."""

    return {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "dataset_manifest.json"
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render_summary(report: dict[str, Any]) -> str:
    """Render the construction result and remaining stop gates."""

    summary = report["summary"]
    image_counts = report["splits"]["image_counts"]
    annotation_counts = report["splits"]["annotation_counts"]
    class_counts = report["splits"]["class_image_counts"]
    lines = [
        "# Stage-B Three-Crack Dataset Construction",
        "",
        "This is a new versioned dataset. Existing `data/splits` was not changed.",
        "",
        "## Status",
        "",
        "- Dataset construction passed: YES",
        "- Model-input validation ready: YES",
        "- Training dataset ready: NO",
        "",
        "The training gate remains closed until ground-truth overlays and the "
        "controlled overfit checks pass.",
        "",
        "## Totals",
        "",
        f"- Candidate images: {summary['candidate_images']}",
        f"- Classes: {summary['classes']}",
        (
            "- Maximum proxy instances in one image: "
            f"{summary['max_instances_per_image']}"
        ),
        f"- Frozen scene groups: {summary['scene_groups']}",
        "",
        "## Splits",
        "",
        "| Split | Images | Proxy instances |",
        "|---|---:|---:|",
    ]
    for split in ("train", "val", "test"):
        lines.append(
            f"| {split} | {image_counts[split]} | "
            f"{annotation_counts[split]} |"
        )
    lines.extend(
        (
            "",
            "## Class Image Counts",
            "",
            "| Class | Train | Validation | Test |",
            "|---|---:|---:|---:|",
        )
    )
    for class_name in report["taxonomy"]["class_order"]:
        counts = class_counts[class_name]
        lines.append(
            f"| {class_name} | {counts['train']} | "
            f"{counts['val']} | {counts['test']} |"
        )
    lines.extend(
        (
            "",
            "## Evidence",
            "",
            "- [construction_report.json](construction_report.json)",
            "- [dataset_manifest.json](dataset_manifest.json)",
            "- [dataset.yaml](dataset.yaml)",
            "- [project_config.yaml](project_config.yaml)",
            "",
        )
    )
    return "\n".join(lines)
