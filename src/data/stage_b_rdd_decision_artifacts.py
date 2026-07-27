"""Atomic artifacts for the reviewed Stage-B RDD source/class decision."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


def publish_rdd_decision(
    destination: str | Path,
    report: dict[str, Any],
) -> None:
    """Atomically publish only RDD decision evidence outside the dataset."""

    output_dir = Path(destination).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.tmp-",
            dir=output_dir.parent,
        )
    ).resolve()
    try:
        (staging / "rdd_decision_manifest.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_rdd_decision_summary(report),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(output_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def render_rdd_decision_summary(report: dict[str, Any]) -> str:
    """Render the RDD policy and unresolved next gate."""

    summary = report["summary"]
    policy = report["class_policy"]
    lines = [
        "# Stage-B RDD Source/Class Review Decision",
        "",
        "No dataset file was rewritten, moved, quarantined, or deleted.",
        "",
        "## Decision",
        "",
        (
            "- RDD Pothole: "
            f"{policy['Pothole']['disposition'].upper()} — "
            f"{policy['Pothole']['review_finding']}"
        ),
        (
            "- RDD Alligator Crack: "
            f"{policy['Alligator Crack']['disposition'].upper()} — "
            f"{policy['Alligator Crack']['review_finding']}"
        ),
        (
            "- RDD Patch: "
            f"{policy['Patch']['disposition'].upper()} — "
            f"{policy['Patch']['review_finding']}"
        ),
        "",
        "## Resulting Annotation Counts",
        "",
        f"- Classified: {summary['annotations_total']}",
        f"- Retained: {summary['retained']}",
        f"- Quarantined: {summary['quarantined']}",
        f"- Rejected: {summary['rejected']}",
        f"- Newly changed to rejected: {summary['changed_to_rejected']}",
        "- RDD decision gate: PASSED",
        "- Training dataset ready: NO",
        "",
        "## Evidence Boundary",
        "",
        (
            "The class policy is based on the class-stratified RDD gallery. "
            "It is a source/class decision and is not a claim that every unsampled "
            "annotation was individually reviewed."
        ),
        "",
        "## Next Gate",
        "",
        (
            "Pothole-Mix remains unresolved. Obtain its original semantic masks, "
            "verify image-mask alignment, compare converted polygons, and freeze "
            "the connected-component instance definition before any dataset rewrite."
        ),
        "",
        "## Evidence Files",
        "",
        "- [rdd_decision_manifest.json](rdd_decision_manifest.json)",
        "",
    ]
    return "\n".join(lines)
