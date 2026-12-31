"""Checksums that prove a model or dataset is exactly the expected one."""
import hashlib
from collections.abc import Collection
from pathlib import Path

DATASET_FILES = {"images": ".jpg", "labels": ".txt"}


class ArtifactError(Exception):
    """A file or dataset is not the expected one."""


def calculate_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_checksum(path: Path, expected: str) -> None:
    """
    Raises:
        FileNotFoundError: If the file is missing.
        ArtifactError: If its contents are not the expected ones.
    """
    actual = calculate_sha256(path)
    if actual != expected:
        raise ArtifactError(
            f"{path}: checksum does not match\n  expected {expected}\n  actual   {actual}"
        )


def dataset_fingerprint(root: Path, image_ids: Collection[str] | None = None) -> str:
    """
    Calculate one checksum for all images and labels of a dataset.

    It depends on the contents and relative paths only, so it is the same on every
    machine. Other files, such as the cache Ultralytics writes, do not count.

    Args:
        root: Folder with images/ and labels/.
        image_ids: Only include these images and their labels.

    Raises:
        ArtifactError: If there are no images or no labels.
    """
    digest = hashlib.sha256()
    for folder, suffix in DATASET_FILES.items():
        files = {
            path.relative_to(root).as_posix(): path
            for path in (root / folder).rglob(f"*{suffix}")
            if image_ids is None or path.stem in image_ids
        }
        if not files:
            raise ArtifactError(f"{root}: no {folder}")
        for name in sorted(files):
            digest.update(f"{name} {calculate_sha256(files[name])}\n".encode())
    return digest.hexdigest()


def verify_dataset(
    root: Path, expected: str, image_ids: Collection[str] | None = None
) -> None:
    """
    Raises:
        ArtifactError: If any image or label is missing, added or changed.
    """
    actual = dataset_fingerprint(root, image_ids)
    if actual != expected:
        raise ArtifactError(
            f"{root}: dataset does not match its fingerprint\n"
            f"  expected {expected}\n  actual   {actual}"
        )
