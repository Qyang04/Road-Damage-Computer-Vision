"""Atomic artifacts for the Pothole-Mix conversion-policy decision."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


def publish_pothole_mix_conversion_decision(
    output_dir: Path,
    report: dict[str, Any],
) -> None:
    """Publish a manifest and summary without creating dataset artifacts."""

    destination = output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        (staging / "conversion_policy_decision_manifest.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_pothole_mix_conversion_decision_summary(report),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def render_pothole_mix_conversion_decision_summary(
    report: dict[str, Any],
) -> str:
    """Render the accepted proxy rule and its conservative exclusions."""

    summary = report["summary"]
    parameters = report["conversion_policy"]
    lines = [
        "# Pothole-Mix Crack Conversion Policy Decision",
        "",
        "No source archive, mask, image, split, or annotation file was changed.",
        "",
        "## Frozen Policy",
        "",
        "- Seven-pixel conversion accepted: YES",
        "- Proxy-instance definition accepted: YES",
        "- Human-labelled instance identity available: NO",
        f"- Minimum polygon area: {parameters['min_area']}",
        f"- Merge gap / dilation: {parameters['current_merge_gap_px']} pixels",
        "- Contours: external only",
        "",
        (
            "Each external contour after seven-pixel elliptical dilation and "
            "minimum-area filtering is treated as one proxy instance. This is "
            "semantic-mask-derived supervision, not original instance annotation."
        ),
        "",
        "## Pair Decisions",
        "",
        f"- Compared: {summary['comparison_pairs']}",
        f"- Candidate: {summary['candidate_pairs']}",
        (
            "- Quarantined because converted instances exceed the 100-query "
            f"capacity: {summary['quarantined_over_capacity']}"
        ),
        (
            "- Candidate pairs retaining a dropped-raw-pixel review flag: "
            f"{summary['flagged_dropped_raw_pixels']}"
        ),
        "",
        "| Class | Compared | Candidate | Quarantined | Dropped-pixel flags |",
        "|---|---:|---:|---:|---:|",
    ]
    for item in report["breakdown_by_class"]:
        lines.append(
            f"| {item['canonical_class']} | {item['comparison_pairs']} | "
            f"{item['candidate_pairs']} | "
            f"{item['quarantined_over_capacity']} | "
            f"{item['flagged_dropped_raw_pixels']} |"
        )
    lines.extend(
        (
            "",
            "## Status",
            "",
            "- Conversion policy frozen: YES",
            "- Training dataset ready: NO",
            "",
            (
                "The next step is to build a new versioned three-class candidate "
                "dataset outside data/splits, then verify split provenance, class "
                "support, mask overlays, and a controlled overfit before retraining."
            ),
            "",
            "## Evidence Files",
            "",
            (
                "- [conversion_policy_decision_manifest.json]"
                "(conversion_policy_decision_manifest.json)"
            ),
            "",
        )
    )
    return "\n".join(lines)
