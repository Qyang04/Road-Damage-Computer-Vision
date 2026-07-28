"""Atomic artifacts for the read-only Pothole-Mix selected ZIP audit."""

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


def publish_pothole_mix_source_audit(
    *,
    archive_path: Path,
    output_dir: Path,
    report: dict[str, Any],
    selected: list[tuple[dict[str, Any], str]],
    samples_per_class: int,
    seed: int,
) -> dict[str, Any]:
    """Render raw-mask previews and atomically publish audit evidence."""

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
        (staging / "audit_report.json").write_bytes(report_bytes)
        with zipfile.ZipFile(archive_path) as archive:
            samples = [
                _render_pair(archive, staging, pair, sample_kind)
                for pair, sample_kind in selected
            ]
        manifest = {
            "schema_version": "1.0",
            "mode": "pothole_mix_selected_zip_review_gallery",
            "audit": {
                "path": "audit_report.json",
                "sha256": hashlib.sha256(report_bytes).hexdigest(),
            },
            "selection": {
                "diagnostic_only": True,
                "samples_per_class": samples_per_class,
                "seed": seed,
                "strategy": "diagnostic-priority-then-deterministic-fill",
            },
            "samples": samples,
            "unavailable": [],
            "summary": {
                "classes": len(report["classes"]),
                "previews": len(samples),
                "training_dataset_ready": False,
                "unavailable": 0,
            },
        }
        (staging / "manifest.json").write_text(
            _format_json(manifest),
            encoding="utf-8",
            newline="\n",
        )
        (staging / "summary.md").write_text(
            render_pothole_mix_source_summary(report, manifest),
            encoding="utf-8",
            newline="\n",
        )
        staging.rename(destination)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    return manifest


def _render_pair(
    archive: zipfile.ZipFile,
    staging: Path,
    pair: dict[str, Any],
    sample_kind: str,
) -> dict[str, Any]:
    image_bytes = archive.read(pair["image_member"])
    mask_bytes = archive.read(pair["mask_member"])
    if hashlib.sha256(image_bytes).hexdigest() != pair["image"]["sha256"]:
        raise ValueError(
            f"Image member changed during audit: {pair['image_member']}"
        )
    if hashlib.sha256(mask_bytes).hexdigest() != pair["mask"]["sha256"]:
        raise ValueError(
            f"Mask member changed during audit: {pair['mask_member']}"
        )
    image = _decode(image_bytes, cv2.IMREAD_COLOR)
    mask = _decode(mask_bytes, cv2.IMREAD_COLOR)
    background = np.asarray(pair["mask"]["background_bgr"], dtype=np.uint8)
    foreground = np.any(mask != background, axis=-1).astype(np.uint8)
    if foreground.shape != image.shape[:2]:
        foreground = cv2.resize(
            foreground,
            (image.shape[1], image.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    image, foreground = _resize_for_preview(image, foreground)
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
    panel = np.concatenate((image, overlay), axis=1)
    panel = cv2.copyMakeBorder(
        panel,
        58,
        0,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(24, 24, 24),
    )
    label = (
        f"{pair['canonical_class']} | {sample_kind} | "
        f"components={pair['mask']['foreground']['components_8_connected']} | "
        f"foreground={pair['mask']['foreground']['ratio']:.4f}"
    )
    cv2.putText(
        panel,
        label,
        (12, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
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
        raise OSError(f"Failed to encode preview for {pair['canonical_stem']}")
    preview_bytes = buffer.tobytes()
    relative = _preview_path(pair, sample_kind)
    preview_path = staging / relative
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_bytes(preview_bytes)
    return {
        "source_class_folder": pair["source_class_folder"],
        "canonical_class": pair["canonical_class"],
        "canonical_stem": pair["canonical_stem"],
        "pairing": pair["pairing"],
        "sample_kind": sample_kind,
        "flags": list(pair["flags"]),
        "image_member": pair["image_member"],
        "mask_member": pair["mask_member"],
        "image_sha256": pair["image"]["sha256"],
        "mask_sha256": pair["mask"]["sha256"],
        "preview": relative.as_posix(),
        "preview_sha256": hashlib.sha256(preview_bytes).hexdigest(),
    }


def _decode(data: bytes, mode: int) -> np.ndarray:
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), mode)
    if decoded is None:
        raise ValueError("Archive member became unreadable during preview rendering")
    return decoded


def _resize_for_preview(
    image: np.ndarray,
    foreground: np.ndarray,
    *,
    max_side: int = 800,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale == 1.0:
        return image, foreground
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    return (
        cv2.resize(
            image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA,
        ),
        cv2.resize(
            foreground,
            (resized_width, resized_height),
            interpolation=cv2.INTER_NEAREST,
        ),
    )


def _preview_path(pair: dict[str, Any], sample_kind: str) -> Path:
    class_slug = _slug(pair["canonical_class"])
    digest = hashlib.sha256(
        (
            f"{pair['canonical_class']}|{pair['canonical_stem']}|"
            f"{pair['image_member']}|{pair['mask_member']}|{sample_kind}"
        ).encode("utf-8")
    ).hexdigest()[:12]
    return (
        Path("galleries")
        / class_slug
        / sample_kind
        / f"{_slug(pair['canonical_stem'])}_{digest}.png"
    )


def render_pothole_mix_source_summary(
    report: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    """Render the pairing, raw-mask diagnostics, and review index."""

    pairing = report["pairing"]
    totals = report["totals"]
    lines = [
        "# Pothole-Mix Selected ZIP Read-Only Audit",
        "",
        "No archive member was extracted, rewritten, renamed, or deleted.",
        "",
        "## Gate Status",
        "",
        (
            "- Pairing gate: "
            + ("PASSED" if pairing["pairing_gate_passed"] else "NOT PASSED")
        ),
        (
            "- Raw-mask integrity gate: "
            + (
                "PASSED"
                if totals["mask_integrity_gate_passed"]
                else "NOT PASSED"
            )
        ),
        "- Instance-definition decision: PENDING",
        "- Training dataset ready: NO",
        "",
        "## Pairing",
        "",
        f"- Images: {pairing['images']}",
        f"- Masks: {pairing['masks']}",
        f"- Exact pairs: {pairing['exact_pairs']}",
        f"- Deterministic alias pairs: {pairing['alias_pairs']}",
        f"- Total pairs: {pairing['pairs']}",
        "",
        "## Per-Class Raw Diagnostics",
        "",
        (
            "| Class | Pairs | Aliases | Dimension mismatch | "
            "Empty inferred | Single-colour | Max components |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["classes"]:
        lines.append(
            f"| {_md(item['canonical_class'])} | {item['pairs']} | "
            f"{item['alias_pairs']} | {item['dimension_mismatches']} | "
            f"{item['empty_by_background_inference']} | "
            f"{item['single_colour_masks']} | "
            f"{item['maximum_raw_components']} |"
        )
    lines.extend(
        (
            "",
            "## Review Index",
            "",
            "| Class | Stem | Kind | Pairing | Flags | Preview |",
            "|---|---|---|---|---|---|",
        )
    )
    for sample in manifest["samples"]:
        flags = ", ".join(sample["flags"]) or "none"
        lines.append(
            f"| {_md(sample['canonical_class'])} | "
            f"`{_md(sample['canonical_stem'])}` | "
            f"{_md(sample['sample_kind'])} | {_md(sample['pairing'])} | "
            f"{_md(flags)} | [preview]({sample['preview']}) |"
        )
    lines.extend(
        (
            "",
            "## Next Gate",
            "",
            (
                "Review these raw overlays before comparing the accepted masks "
                "against connected-component extraction, seven-pixel dilation, "
                "and the current COCO polygons."
            ),
            "",
            "## Evidence Files",
            "",
            "- [audit_report.json](audit_report.json)",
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
