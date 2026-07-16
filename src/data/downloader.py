"""Download source datasets from Roboflow.

Track A1. Downloads all three Roboflow datasets in COCO segmentation format.
Requires ROBOFLOW_API_KEY in the environment or a .env file at the repo root.

Usage:
    python -m src.data.downloader
"""

from __future__ import annotations

import os
from pathlib import Path

# Dataset short-name -> config.yaml key suffixes under `dataset:`.
DATASET_SOURCES = [
    ("uag", "workspace_uag", "project_uag", "version_uag"),
    ("mithun", "workspace_mithun", "project_mithun", "version_mithun"),
    ("finder", "workspace_finder", "project_finder", "version_finder"),
]

# Post-download sanity-check counts. mithun/finder match report Table XI;
# uag is version 2 (the only non-augmented export), which carries 3,321
# images vs the 2,821 the report cites — the project grew after the report
# snapshot.
EXPECTED_IMAGE_COUNTS = {"uag": 3321, "mithun": 7655, "finder": 9883}


def _count_images(directory: Path) -> int:
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    if not directory.exists():
        return 0
    return sum(
        1 for p in directory.rglob("*") if p.suffix.lower() in image_extensions
    )


def download_all(
    config: dict, api_key: str, output_dir: str, max_attempts: int = 3
) -> list[str]:
    """Download every configured Roboflow dataset into ``output_dir``.

    Each dataset lands in ``{output_dir}/{name}_road_damage/`` in COCO
    segmentation format. A dataset that already has images on disk is
    skipped, so the script is safe to re-run after a partial download.

    When Roboflow has to generate the export on first request, the library
    can return without downloading anything — so every download is verified
    by counting images on disk and retried (with ``overwrite=True``) until
    files actually appear or ``max_attempts`` is exhausted.

    Returns the names of datasets that still have no images after retries.
    """
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    failed: list[str] = []

    for name, ws_key, proj_key, ver_key in DATASET_SOURCES:
        workspace = config["dataset"][f"roboflow_{ws_key}"]
        project_id = config["dataset"][f"roboflow_{proj_key}"]
        version_num = config["dataset"][f"roboflow_{ver_key}"]

        location = os.path.join(output_dir, f"{name}_road_damage")
        if _count_images(Path(location)) > 0:
            print(f"[OK] {name} already on disk, skipping -> {location}")
            continue

        project = rf.workspace(workspace).project(project_id)
        version = project.version(version_num)

        for attempt in range(1, max_attempts + 1):
            version.download(
                model_format="coco-segmentation",
                location=location,
                # A leftover empty folder from a failed attempt makes the
                # library skip silently unless overwrite is set.
                overwrite=True,
            )
            n = _count_images(Path(location))
            if n > 0:
                print(f"[OK] Downloaded {name} dataset ({n} images) -> {location}")
                break
            print(
                f"[!] {name}: export generated but no files downloaded "
                f"(attempt {attempt}/{max_attempts}) — retrying..."
            )
        else:
            print(f"[!] {name}: FAILED after {max_attempts} attempts")
            failed.append(name)

    return failed


def verify_download(output_dir: str) -> dict[str, int]:
    """Count downloaded images per dataset and compare with report Table XI.

    Returns a mapping of dataset name -> image count found on disk. A count
    mismatch is a prompt to investigate (Roboflow version exports can differ
    slightly from the published figures), not a fatal error.
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    counts: dict[str, int] = {}

    for name, expected in EXPECTED_IMAGE_COUNTS.items():
        dataset_dir = Path(output_dir) / f"{name}_road_damage"
        if not dataset_dir.exists():
            print(f"[!] {name}: missing directory {dataset_dir}")
            counts[name] = 0
            continue

        n_images = sum(
            1 for p in dataset_dir.rglob("*") if p.suffix.lower() in image_extensions
        )
        counts[name] = n_images

        annotation_files = list(dataset_dir.rglob("_annotations.coco.json"))
        status = "OK" if n_images == expected else "!"
        print(
            f"[{status}] {name}: {n_images} images (expected {expected}), "
            f"{len(annotation_files)} COCO annotation file(s)"
        )

    total = sum(counts.values())
    expected_total = sum(EXPECTED_IMAGE_COUNTS.values())
    print(f"[i] Total images on disk: {total} (expected ~{expected_total:,} before dedup)")
    return counts


if __name__ == "__main__":
    import yaml

    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    api_key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not api_key:
        raise SystemExit(
            "ROBOFLOW_API_KEY is not set. Copy .env.example to .env and fill "
            "in your key, or set the environment variable directly."
        )

    with open("config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_dir = cfg["paths"]["data_raw"]
    failed = download_all(cfg, api_key, raw_dir)
    counts = verify_download(raw_dir)

    if failed or any(n == 0 for n in counts.values()):
        raise SystemExit(
            f"ERROR: incomplete download ({failed or 'zero-image dataset'}). "
            "Re-run this command; do NOT merge/split until all three "
            "datasets are on disk."
        )
