"""Known Stage-B source catalogue definitions and discovery."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

EXPECTED_SOURCE_DATASETS = (
    "kaggle_road_damage_rome_sacrofano",
    "pothole_mix_manually_classified",
    "rdd_dataset_11_v2",
)


@dataclass(frozen=True)
class SourceSpec:
    """One source COCO catalogue and the metadata needed by the R2 report."""

    dataset: str
    version: str
    coco_path: Path
    images_dir: Path
    preparation_method: str
    original_annotation_type: str
    geometry_transformed: bool
    licence_reference: str | None
    annotation_id_semantics: str = "original"


def discover_default_source_specs(
    data_root: str | Path,
) -> tuple[list[SourceSpec], dict[str, Any]]:
    """Discover only the three source catalogues used by the Stage-B merger."""

    root = Path(data_root).resolve()
    specs: list[SourceSpec] = []

    kaggle_prepared = root / "prepared" / "kaggle"
    kaggle_raw = root / "raw" / "kaggle_road_damage"
    if (kaggle_prepared / "annotations" / "instances.json").is_file():
        specs.append(
            SourceSpec(
                dataset="kaggle_road_damage_rome_sacrofano",
                version="unspecified",
                coco_path=kaggle_prepared / "annotations" / "instances.json",
                images_dir=kaggle_prepared / "images",
                preparation_method=(
                    "Crack removed; normalized four-point YOLO quadrilaterals "
                    "scaled to pixels and attached to bbox-only COCO records"
                ),
                original_annotation_type="bbox_plus_four_point_quadrilateral",
                geometry_transformed=True,
                licence_reference=None,
            )
        )
    elif (kaggle_raw / "annotations_coco.json").is_file():
        specs.append(
            SourceSpec(
                dataset="kaggle_road_damage_rome_sacrofano",
                version="unspecified",
                coco_path=kaggle_raw / "annotations_coco.json",
                images_dir=kaggle_raw / "images",
                preparation_method=(
                    "Raw bbox-only COCO catalogue; polygon evidence unavailable"
                ),
                original_annotation_type="bbox",
                geometry_transformed=False,
                licence_reference=None,
            )
        )

    rdd_root = root / "raw" / "rdd_road_damage"
    for coco_path in sorted(rdd_root.rglob("_annotations.coco.json")):
        specs.append(
            SourceSpec(
                dataset="rdd_dataset_11_v2",
                version="v2",
                coco_path=coco_path,
                images_dir=coco_path.parent,
                preparation_method=(
                    "Roboflow COCO Segmentation export merged without geometry changes"
                ),
                original_annotation_type="coco_polygon",
                geometry_transformed=False,
                licence_reference=None,
            )
        )

    pothole_mix = root / "prepared" / "pothole_mix"
    pothole_mix_coco = pothole_mix / "annotations" / "instances.json"
    if pothole_mix_coco.is_file():
        specs.append(
            SourceSpec(
                dataset="pothole_mix_manually_classified",
                version="unspecified",
                coco_path=pothole_mix_coco,
                images_dir=pothole_mix / "images",
                preparation_method=(
                    "Manual image classification followed by semantic-mask dilation "
                    "and one polygon per connected foreground component"
                ),
                original_annotation_type="semantic_raster_mask",
                geometry_transformed=True,
                licence_reference=None,
                annotation_id_semantics="derived_component",
            )
        )

    available_datasets = {spec.dataset for spec in specs}
    discovery = {
        "mode": "known_stage_b_paths",
        "data_root": str(root),
        "available_catalogs": len(specs),
        "available_source_datasets": sorted(available_datasets),
        "missing_expected_sources": sorted(
            set[str](EXPECTED_SOURCE_DATASETS) - available_datasets
        ),
    }
    return specs, discovery
