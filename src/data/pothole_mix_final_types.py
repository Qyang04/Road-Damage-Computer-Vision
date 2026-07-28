"""Shared contracts for final Pothole-Mix dataset construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = "1.0"
MODE = "construct_pothole_mix_three_crack_stage_b"
PROVENANCE_MODE = (
    "read_only_pothole_mix_candidate_provenance_reconstruction"
)
CONVERSION_POLICY_MODE = (
    "read_only_pothole_mix_conversion_policy_decision"
)
SPLIT_AUDIT_MODE = (
    "read_only_pothole_mix_candidate_split_feasibility_audit"
)
SCENE_POLICY_MODE = "frozen_pothole_mix_scene_group_decision"
FINAL_CLASS_ORDER = (
    "Alligator Crack",
    "Longitudinal Crack",
    "Transverse Crack",
)
APPROVED_CANDIDATE_COUNTS = {
    "Alligator Crack": 31,
    "Longitudinal Crack": 50,
    "Transverse Crack": 305,
}
SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class FrozenFile:
    """Identity and filesystem snapshot for immutable input evidence."""

    path: Path
    sha256: str
    snapshot: tuple[int, int]


@dataclass(frozen=True)
class Candidate:
    """One exact, policy-approved image-and-mask candidate."""

    canonical_class: str
    canonical_stem: str
    image_member: str
    image_sha256: str
    mask_member: str
    mask_sha256: str
    original_image_member: str
    original_mask_member: str
    original_split: str
    original_subdataset: str
    expected_instances: int
    review_flags: tuple[str, ...]

    @property
    def key(self) -> tuple[str, str]:
        return self.canonical_class, self.canonical_stem


@dataclass(frozen=True)
class SceneGroup:
    """Candidates that must be assigned to the same final split."""

    group_id: str
    canonical_class: str
    candidate_keys: tuple[tuple[str, str], ...]
