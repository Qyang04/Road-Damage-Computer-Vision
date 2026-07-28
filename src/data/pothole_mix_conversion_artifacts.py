"""Atomic artifacts for Pothole-Mix crack conversion comparison."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import cv2  # type: ignore[reportMissingImports]
import numpy as np

from src.data.pothole_mix_prepare import _extract_polygons_from_mask


def publish_pothole_mix_conversion_comparison(
    *,
    archive_path: Path,
    output_dir: Path,
    report: dict[str, Any],
    selected: list[tuple[dict[str, Any], str]],
    samples_per_class: int,
    seed: int,
) -> dict[str, Any]:
    """Render comparison previews and atomically publish all evidence."""

    destination = output_dir.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    ).resolve()
    try:
        report_bytes = _format_json(report).encode("utf-8")
        (staging / "comparison_report.json").write_bytes(report_bytes)
        with zipfile.ZipFile(archive_path) as archive:
            samples = [
                _render_comparison(archive, staging, pair, sample_kind)
                for pair, sample_kind in selected
            ]
        manifest = {
            "schema_version": "1.0",
            "mode": "pothole_mix_crack_conversion_comparison_gallery",
            "comparison": {
                "path": "comparison_report.json",
                "sha256": hashlib.sha256(report_bytes).hexdigest(),
            },
            "selection": {
                "diagnostic_only": True,
                "samples_per_class": samples_per_class,
                "seed": seed,
                "strategy": "metric-extremes-then-deterministic-fill",
            },
            "samples": samples,
            "summary": {
                "classes": len(report["classes"]),
                "previews": len(samples),
                "training_dataset_ready": False,
            },
        }
        (staging / "manifest.json").write_text(
            _format_json(manifest),
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_pothole_mix_conversion_summary(report, manifest),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def _render_comparison(
    archive: zipfile.ZipFile,
    staging: Path,
    pair: dict[str, Any],
    sample_kind: str,
) -> dict[str, Any]:
    image_bytes = archive.read(pair["image_member"])
    mask_bytes = archive.read(pair["mask_member"])
    if hashlib.sha256(image_bytes).hexdigest() != pair["image_sha256"]:
        raise ValueError(
            f"Image member changed during comparison: {pair['image_member']}"
        )
    if hashlib.sha256(mask_bytes).hexdigest() != pair["mask_sha256"]:
        raise ValueError(
            f"Mask member changed during comparison: {pair['mask_member']}"
        )
    image = _decode(image_bytes)
    mask_bgr = _decode(mask_bytes)
    background = np.asarray(pair["raw"]["background_bgr"], dtype=np.uint8)
    raw = np.any(mask_bgr != background, axis=-1).astype(np.uint8)
    without_dilation = _converted_mask(
        mask_bgr,
        min_area=pair["parameters"]["min_area"],
        merge_gap_px=1,
    )
    current = _converted_mask(
        mask_bgr,
        min_area=pair["parameters"]["min_area"],
        merge_gap_px=pair["parameters"]["current_merge_gap_px"],
    )
    image, masks = _resize_for_preview(
        image,
        (raw, without_dilation, current),
    )
    panels = [
        _labelled_overlay(image, masks[0], "RAW SEMANTIC MASK"),
        _labelled_overlay(image, masks[1], "NO DILATION"),
        _labelled_overlay(
            image,
            masks[2],
            ("CURRENT " f"{pair['parameters']['current_merge_gap_px']}PX DILATION"),
        ),
    ]
    panel = np.concatenate(panels, axis=1)
    panel = cv2.copyMakeBorder(
        panel,
        76,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    label = (
        f"{pair['canonical_class']} | {sample_kind} | "
        f"raw={pair['raw']['components_8_connected']} | "
        f"instances={pair['without_dilation']['instances']} -> "
        f"{pair['current_conversion']['instances']} | "
        f"area_ratio={pair['current_conversion']['area_ratio_to_raw']:.3f}"
    )
    cv2.putText(
        panel,
        label,
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    encoded, buffer = cv2.imencode(
        ".png",
        panel,
        [cv2.IMWRITE_PNG_COMPRESSION, 3],
    )
    if not encoded:
        raise OSError(f"Failed to encode comparison preview: {pair['canonical_stem']}")
    preview_bytes = buffer.tobytes()
    relative = _preview_path(pair, sample_kind)
    preview_path = staging / relative
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_bytes(preview_bytes)
    return {
        "canonical_class": pair["canonical_class"],
        "canonical_stem": pair["canonical_stem"],
        "sample_kind": sample_kind,
        "flags": list(pair["comparison"]["flags"]),
        "image_member": pair["image_member"],
        "mask_member": pair["mask_member"],
        "preview": relative.as_posix(),
        "preview_sha256": hashlib.sha256(preview_bytes).hexdigest(),
    }


def _converted_mask(
    mask_bgr: np.ndarray,
    *,
    min_area: float,
    merge_gap_px: int,
) -> np.ndarray:
    polygons = _extract_polygons_from_mask(
        mask_bgr,
        min_area=min_area,
        merge_gap_px=merge_gap_px,
    )
    output = np.zeros(mask_bgr.shape[:2], dtype=np.uint8)
    for polygon in polygons:
        points = np.asarray(
            polygon["segmentation"],
            dtype=np.float32,
        ).reshape(-1, 2)
        cv2.fillPoly(output, [np.rint(points).astype(np.int32)], 1)
    return output


def _decode(data: bytes) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError("Comparison archive member is unreadable")
    return decoded


def _resize_for_preview(
    image: np.ndarray,
    masks: tuple[np.ndarray, ...],
    *,
    max_side: int = 640,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image, masks
    size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    return (
        cv2.resize(image, size, interpolation=cv2.INTER_AREA),
        tuple(
            cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) for mask in masks
        ),
    )


def _labelled_overlay(
    image: np.ndarray,
    foreground: np.ndarray,
    label: str,
) -> np.ndarray:
    overlay = image.copy()
    red = np.zeros_like(image)
    red[:, :] = (0, 0, 255)
    blended = cv2.addWeighted(image, 0.55, red, 0.45, 0)
    overlay[foreground > 0] = blended[foreground > 0]
    contours, _ = cv2.findContours(
        foreground,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 1)
    overlay = cv2.copyMakeBorder(
        overlay,
        34,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(42, 42, 42),
    )
    cv2.putText(
        overlay,
        label,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return overlay


def _preview_path(pair: dict[str, Any], sample_kind: str) -> Path:
    digest = hashlib.sha256(
        (
            f"{pair['canonical_class']}|{pair['canonical_stem']}|"
            f"{pair['image_member']}|{pair['mask_member']}|{sample_kind}"
        ).encode("utf-8")
    ).hexdigest()[:12]
    return (
        Path("galleries")
        / _slug(pair["canonical_class"])
        / sample_kind
        / f"{_slug(pair['canonical_stem'])}_{digest}.png"
    )


def render_pothole_mix_conversion_summary(
    report: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    """Render a compact index without making an acceptance decision."""

    lines = [
        "# Pothole-Mix Crack Conversion Comparison",
        "",
        "No archive member was extracted, rewritten, renamed, or deleted.",
        "",
        "## Status",
        "",
        "- Comparison completed: YES",
        "- Instance definition frozen: NO",
        "- Training dataset ready: NO",
        "",
        "## Scope",
        "",
        f"- Crack pairs compared: {report['summary']['pairs']}",
        (
            "- Pothole pairs excluded by the frozen taxonomy: "
            f"{report['summary']['excluded_pothole_pairs']}"
        ),
        "",
        "## Per-Class Conversion Diagnostics",
        "",
        (
            "| Class | Pairs | Raw components >100 | Current instances >100 | "
            "Current empty | Dilation changed instance count |"
        ),
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in report["classes"]:
        lines.append(
            f"| {_md(item['canonical_class'])} | {item['pairs']} | "
            f"{item['raw_components_over_100']} | "
            f"{item['current_instances_over_100']} | "
            f"{item['current_empty']} | "
            f"{item['dilation_changed_instance_count']} |"
        )
    lines.extend(
        (
            "",
            "## Review Index",
            "",
            "| Class | Stem | Kind | Flags | Preview |",
            "|---|---|---|---|---|",
        )
    )
    for sample in manifest["samples"]:
        flags = ", ".join(sample["flags"]) or "none"
        lines.append(
            f"| {_md(sample['canonical_class'])} | "
            f"`{_md(sample['canonical_stem'])}` | "
            f"{_md(sample['sample_kind'])} | {_md(flags)} | "
            f"[preview]({sample['preview']}) |"
        )
    lines.extend(
        (
            "",
            "## Evidence Boundary",
            "",
            (
                "These diagnostics quantify deterministic geometry changes. "
                "They do not establish class purity or define physical instances."
            ),
            "",
            "## Next Gate",
            "",
            (
                "Review the comparison overlays and choose a defensible instance "
                "definition before constructing any corrected COCO dataset."
            ),
            "",
            "## Evidence Files",
            "",
            "- [comparison_report.json](comparison_report.json)",
            "- [manifest.json](manifest.json)",
            "",
        )
    )
    return "\n".join(lines)


def _format_json(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def _slug(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "-", value.strip().lower()).strip("-")
    return normalized or "item"


def _md(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")
