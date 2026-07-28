"""Atomic artifacts for Pothole-Mix candidate provenance reconstruction."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any


def publish_pothole_mix_provenance(
    output_dir: Path,
    report: dict[str, Any],
) -> None:
    """Publish provenance evidence without creating dataset files."""

    destination = output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        (staging / "provenance_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_pothole_mix_provenance_summary(report),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def render_pothole_mix_provenance_summary(
    report: dict[str, Any],
) -> str:
    """Render a concise index of resolved and open provenance records."""

    summary = report["summary"]
    gate = "PASSED" if summary["provenance_gate_passed"] else "NOT PASSED"
    lines = [
        "# Pothole-Mix Candidate Provenance Reconstruction",
        "",
        "No archive member was extracted, rewritten, renamed, or deleted.",
        "",
        "## Status",
        "",
        f"- Provenance gate: {gate}",
        "- Training dataset ready: NO",
        "",
        "## Candidate Coverage",
        "",
        f"- Candidate pairs: {summary['candidate_pairs']}",
        f"- Resolved: {summary['candidate_resolved']}",
        f"- Ambiguous: {summary['candidate_ambiguous']}",
        f"- Unresolved: {summary['candidate_unresolved']}",
        (
            "- Excluded Pothole pairs preserved outside candidate scope: "
            f"{summary['taxonomy_excluded_pairs']}"
        ),
        (
            "- Capacity-quarantined crack pairs: "
            f"{summary['capacity_quarantined_pairs']}"
        ),
        "",
        "## Exact-Match Policy",
        "",
        (
            "A candidate resolves only when exact image SHA-256 and exact mask "
            "SHA-256 identify one original split/subdataset pair."
        ),
        "- Filenames and perceptual similarity are not accepted as provenance.",
        "- Duplicate exact pairs remain ambiguous.",
        "- Missing exact pairs remain unresolved.",
        "",
        "## Resolved Coverage",
        "",
        "| Original split | Resolved candidates |",
        "|---|---:|",
    ]
    for split, count in report["coverage"]["resolved_by_split"].items():
        lines.append(f"| {split} | {count} |")
    lines.extend(
        (
            "",
            "| Original subdataset | Resolved candidates |",
            "|---|---:|",
        )
    )
    for source, count in report["coverage"]["resolved_by_subdataset"].items():
        lines.append(f"| {source} | {count} |")
    lines.extend(
        (
            "",
            "## Next Gate",
            "",
            (
                "Resolve or explicitly quarantine every ambiguous/unresolved "
                "candidate before constructing a versioned three-class dataset."
            ),
            "",
            "## Evidence Files",
            "",
            "- [provenance_report.json](provenance_report.json)",
            "",
        )
    )
    return "\n".join(lines)
