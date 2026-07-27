"""Atomic publication for the Stage-B R3 quarantine dry run."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any


def publish_quarantine_manifest(
    destination: str | Path,
    report: dict[str, Any],
) -> None:
    """Publish only evidence files, atomically, outside the frozen dataset."""

    output_dir = Path(destination).resolve()
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.tmp-{uuid.uuid4().hex}"
    try:
        staging.mkdir()
        (staging / "quarantine_manifest.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_quarantine_summary(report),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(output_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def render_quarantine_summary(report: dict[str, Any]) -> str:
    """Render a concise human-review index with explicit safety boundaries."""

    summary = report["summary"]
    lines = [
        "# Stage-B R3 Quarantine Dry Run",
        "",
        "No dataset file was rewritten, moved, or deleted.",
        "",
        (
            "This manifest classifies current annotations under the proposed R3 "
            "policy. It does not approve a training dataset and it does not apply "
            "any quarantine or rejection."
        ),
        "",
        "## Status",
        "",
        f"- Annotations classified: {summary['annotations_total']}",
        f"- Retained: {summary['retained']}",
        f"- Quarantined: {summary['quarantined']}",
        f"- Rejected: {summary['rejected']}",
        (
            "- R3 classification gate: "
            + ("PASSED" if summary["r3_exit_gate_passed"] else "NOT PASSED")
        ),
        "- Training dataset ready: NO",
        "",
        "A zero retained count is intentional at this dry-run stage: RDD and "
        "Pothole-Mix candidates still require the human and methodology decisions "
        "specified by the remediation plan.",
        "",
        "## Proposed Counts by Source",
        "",
        "| Source | Retained | Quarantined | Rejected |",
        "|---|---:|---:|---:|",
    ]
    for source, counts in report["breakdowns"]["by_source"].items():
        lines.append(
            f"| {_md(source)} | {counts['retained']} | "
            f"{counts['quarantined']} | {counts['rejected']} |"
        )
    lines.extend(
        (
            "",
            "## Proposed Counts by Class",
            "",
            "| Class | Retained | Quarantined | Rejected |",
            "|---|---:|---:|---:|",
        )
    )
    for category, counts in report["breakdowns"]["by_class"].items():
        lines.append(
            f"| {_md(category)} | {counts['retained']} | "
            f"{counts['quarantined']} | {counts['rejected']} |"
        )
    lines.extend(
        (
            "",
            "## Reason Counts",
            "",
            "| Reason | Annotations |",
            "|---|---:|",
        )
    )
    for reason, count in report["breakdowns"]["by_reason"].items():
        lines.append(f"| `{_md(reason)}` | {count} |")
    lines.extend(
        (
            "",
            "## Required Next Decision",
            "",
            "Review nonrectangular RDD masks and freeze a defensible Pothole-Mix "
            "instance definition before producing any filtered COCO dataset.",
            "",
            "## Evidence Files",
            "",
            "- [quarantine_manifest.json](quarantine_manifest.json)",
            "",
        )
    )
    return "\n".join(lines)


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
