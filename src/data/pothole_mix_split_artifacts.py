"""Atomic artifacts for the Pothole-Mix split-feasibility audit."""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageOps


def publish_split_audit(
    output_dir: Path,
    report: dict[str, Any],
    *,
    selected_archive_path: Path,
    pre_publish_check: Callable[[], None],
) -> None:
    """Write reports and bounded near-duplicate previews atomically."""

    destination = output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        previews_dir = staging / "previews"
        previews_dir.mkdir()
        manifest_entries = _render_previews(
            selected_archive_path,
            report["near_duplicate_pairs"],
            output_dir=staging,
        )
        manifest = {
            "schema_version": report["schema_version"],
            "mode": report["mode"],
            "entries": manifest_entries,
            "summary": {
                "near_duplicate_pairs": len(
                    report["near_duplicate_pairs"]
                ),
                "previews": sum(
                    entry["preview"] is not None
                    for entry in manifest_entries
                ),
            },
        }
        _write_json(staging / "split_audit_report.json", report)
        _write_json(staging / "manifest.json", manifest)
        (staging / "summary.md").write_text(
            render_split_audit_summary(report),
            encoding="utf-8",
            newline="\n",
        )
        pre_publish_check()
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


def _render_previews(
    archive_path: Path,
    pairs: list[dict[str, Any]],
    *,
    output_dir: Path,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(archive_path) as archive:
        for pair in pairs:
            preview = pair["preview"]
            entry = {
                "crosses_class": pair["crosses_class"],
                "crosses_original_split": pair["crosses_original_split"],
                "hamming_distance": pair["hamming_distance"],
                "left": dict(pair["left"]),
                "preview": preview,
                "right": dict(pair["right"]),
            }
            entries.append(entry)
            if preview is None:
                continue
            left = _load_rgb(archive, pair["left"]["image_member"])
            right = _load_rgb(archive, pair["right"]["image_member"])
            canvas = _comparison_canvas(left, right, pair)
            preview_path = output_dir / preview
            preview_path.parent.mkdir(parents=True, exist_ok=True)
            canvas.save(preview_path, format="PNG")
    return entries


def _load_rgb(archive: zipfile.ZipFile, member: str) -> Image.Image:
    payload = archive.read(member)
    with Image.open(BytesIO(payload)) as source:
        return ImageOps.exif_transpose(source).convert("RGB")


def _comparison_canvas(
    left: Image.Image,
    right: Image.Image,
    pair: dict[str, Any],
) -> Image.Image:
    canvas = Image.new("RGB", (1000, 420), "white")
    draw = ImageDraw.Draw(canvas)
    left_view = _fit(left, (470, 320))
    right_view = _fit(right, (470, 320))
    canvas.paste(left_view, (15 + (470 - left_view.width) // 2, 55))
    canvas.paste(right_view, (515 + (470 - right_view.width) // 2, 55))
    draw.text(
        (15, 12),
        (
            f"pHash distance={pair['hamming_distance']} | "
            f"cross-split={pair['crosses_original_split']} | "
            f"cross-class={pair['crosses_class']}"
        ),
        fill="black",
    )
    draw.text(
        (15, 385),
        _caption(pair["left"]),
        fill="black",
    )
    draw.text(
        (515, 385),
        _caption(pair["right"]),
        fill="black",
    )
    return canvas


def _fit(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    copy = image.copy()
    copy.thumbnail(size, Image.Resampling.LANCZOS)
    return copy


def _caption(record: dict[str, Any]) -> str:
    value = (
        f"{record['canonical_class']} | {record['original_split']} | "
        f"{record['canonical_stem']}"
    )
    return value if len(value) <= 72 else value[:69] + "..."


def render_split_audit_summary(report: dict[str, Any]) -> str:
    """Render the human-readable split-feasibility result."""

    summary = report["summary"]
    support = report["support"]["by_class_and_original_split"]
    lines = [
        "# Pothole-Mix Candidate Split-Feasibility Audit",
        "",
        "No archive member or dataset split was changed.",
        "",
        "## Status",
        "",
        (
            "- Original recovered split reusable: "
            + ("YES" if summary["original_split_reuse_ready"] else "NO")
        ),
        (
            "- Original split class-support gate: "
            + (
                "PASSED"
                if summary["original_split_support_gate_passed"]
                else "NOT PASSED"
            )
        ),
        "- Scene-family groups frozen: NO",
        "- Split construction ready: NO",
        "- Training dataset ready: NO",
        "",
        "## Candidate Support",
        "",
        "| Class | Training | Validation | Testing |",
        "|---|---:|---:|---:|",
    ]
    for class_name in report["taxonomy"]["class_order"]:
        counts = support[class_name]
        lines.append(
            f"| {class_name} | {counts['training']} | "
            f"{counts['validation']} | {counts['testing']} |"
        )
    lines.extend(
        (
            "",
            "## Duplicate Screen",
            "",
            (
                "- Exact duplicate image groups: "
                f"{summary['exact_duplicate_image_groups']}"
            ),
            (
                "- Perceptual near-duplicate candidate pairs: "
                f"{summary['near_duplicate_pairs']}"
            ),
            (
                "- Perceptual near-duplicate clusters: "
                f"{summary['near_duplicate_clusters']}"
            ),
            (
                "- Cross-split exact duplicate groups: "
                f"{summary['cross_split_exact_duplicate_groups']}"
            ),
            (
                "- Cross-split perceptual candidate pairs: "
                f"{summary['cross_split_near_duplicate_pairs']}"
            ),
            "",
            (
                "Perceptual matches are review candidates, not automatic "
                "duplicate decisions."
            ),
            "",
            "## Next Gate",
            "",
            (
                "Review every perceptual candidate pair and freeze stable "
                "scene-family groups before generating any new split."
            ),
            "",
            "## Evidence Files",
            "",
            "- [split_audit_report.json](split_audit_report.json)",
            "- [manifest.json](manifest.json)",
            "",
        )
    )
    return "\n".join(lines)


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
