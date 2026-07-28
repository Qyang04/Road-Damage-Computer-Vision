"""Atomic artifacts for the corrected Stage-B taxonomy decision."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


def publish_stage_b_taxonomy_decision(
    output_dir: Path,
    report: dict[str, Any],
) -> None:
    """Publish the decision manifest and summary without touching the dataset."""

    destination = output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        (staging / "taxonomy_decision_manifest.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_stage_b_taxonomy_summary(report),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def render_stage_b_taxonomy_summary(report: dict[str, Any]) -> str:
    """Render the frozen scope and its still-open annotation gates."""

    taxonomy = report["final_taxonomy"]
    scope = report["pothole_mix_scope"]
    summary = report["summary"]
    final_classes = ", ".join(taxonomy["class_order"])
    removed_classes = ", ".join(taxonomy["removed_classes"])
    return "\n".join(
        (
            "# Corrected Stage-B Taxonomy Scope Decision",
            "",
            "No dataset file was rewritten, moved, or deleted.",
            "",
            "## Frozen Scope",
            "",
            f"- Final class order: {final_classes}",
            f"- Removed classes: {removed_classes}",
            "- Taxonomy scope frozen: YES",
            "- R4 exit gate: NOT PASSED",
            "- Training dataset ready: NO",
            "",
            "The class list is frozen, but the three retained crack classes still "
            "require valid class-specific instance masks, sufficient independent "
            "support, and recovered source/split provenance.",
            "",
            "## Pothole Exclusion",
            "",
            (
                f"- Excluded {scope['excluded_selected_pothole_pairs']} selected "
                "Pothole image-mask pairs from the future corrected dataset."
            ),
            (
                f"- {scope['remaining_selected_crack_pairs']} selected crack "
                "image-mask pairs remain under review."
            ),
            (
                "- Source files remain preserved as evidence; exclusion is applied "
                "only when a new corrected dataset is constructed."
            ),
            "",
            "## Resulting Current-Annotation Decisions",
            "",
            f"- Classified: {summary['annotations_total']}",
            f"- Retained: {summary['retained']}",
            f"- Quarantined: {summary['quarantined']}",
            f"- Rejected: {summary['rejected']}",
            f"- Newly changed to rejected: {summary['changed_to_rejected']}",
            "",
            "## Next Gate",
            "",
            (
                "Validate Alligator Crack, Longitudinal Crack, and Transverse Crack "
                "mask class purity and instance definition. Do not rewrite "
                "data/splits or update the active training config before that gate."
            ),
            "",
            "## Evidence Files",
            "",
            "- [taxonomy_decision_manifest.json](taxonomy_decision_manifest.json)",
            "",
        )
    )
