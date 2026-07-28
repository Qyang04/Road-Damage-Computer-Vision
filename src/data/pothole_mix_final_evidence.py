"""Immutable input-evidence helpers for final Stage-B construction."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import yaml

from src.data.pothole_mix_final_types import FrozenFile


_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


def load_frozen_json(
    path: Path,
    *,
    expected_sha256: str,
    label: str,
) -> tuple[dict[str, Any], FrozenFile]:
    frozen, payload = _read_frozen_file(
        path,
        expected_sha256=expected_sha256,
        label=label,
    )
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object")
    return value, frozen


def load_frozen_yaml(
    path: Path,
    *,
    expected_sha256: str,
    label: str,
) -> tuple[dict[str, Any], FrozenFile]:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    frozen, payload = _read_frozen_file(
        path,
        expected_sha256=expected_sha256,
        label=label,
    )
    try:
        value = yaml.safe_load(payload.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ValueError(f"{label} is not valid YAML: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a mapping")
    return value, frozen


def freeze_expected_file(
    path: Path,
    *,
    expected_sha256: str,
    label: str,
) -> FrozenFile:
    expected = _normalized_sha256(expected_sha256, label=label)
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    before = _file_snapshot(path)
    observed = sha256_file(path)
    after = _file_snapshot(path)
    if before != after:
        raise ValueError(f"{label} changed while it was being hashed")
    if observed != expected:
        raise ValueError(
            f"{label} SHA-256 differs: expected {expected}, observed {observed}"
        )
    return FrozenFile(
        path=path,
        sha256=observed,
        snapshot=after,
    )


def assert_frozen_file_unchanged(frozen: FrozenFile) -> None:
    before = _file_snapshot(frozen.path)
    observed = sha256_file(frozen.path)
    after = _file_snapshot(frozen.path)
    if (
        before != frozen.snapshot
        or after != frozen.snapshot
        or observed != frozen.sha256
    ):
        raise ValueError(
            f"input evidence changed during construction: {frozen.path}"
        )


def _read_frozen_file(
    path: Path,
    *,
    expected_sha256: str,
    label: str,
) -> tuple[FrozenFile, bytes]:
    expected = _normalized_sha256(expected_sha256, label=label)
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")
    before = _file_snapshot(path)
    payload = path.read_bytes()
    after = _file_snapshot(path)
    if before != after:
        raise ValueError(f"{label} changed while it was being read")
    observed = hashlib.sha256(payload).hexdigest()
    if observed != expected:
        raise ValueError(
            f"{label} SHA-256 differs: expected {expected}, observed {observed}"
        )
    return (
        FrozenFile(path=path, sha256=observed, snapshot=after),
        payload,
    )


def _normalized_sha256(value: str, *, label: str) -> str:
    normalized = str(value).strip()
    if _SHA256_PATTERN.fullmatch(normalized) is None:
        raise ValueError(
            f"{label} SHA-256 must contain 64 lowercase hexadecimal characters"
        )
    return normalized


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file without loading it all into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_snapshot(path: Path) -> tuple[int, int]:
    result = path.stat()
    return result.st_size, result.st_mtime_ns
