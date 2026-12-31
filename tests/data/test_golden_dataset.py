"""Integrity checks for the committed golden dataset."""
import json
import re

import pytest

from src.artifacts import calculate_sha256
from src.dataset import find_dataset_errors, find_image_error, load_manifest
from src.labels import find_label_errors, parse_labels
from src.paths import ASSETS_MANIFEST_PATH, GOLDEN_DIR

IMAGE_DIR = GOLDEN_DIR / "images"
LABEL_FILES = sorted((GOLDEN_DIR / "labels").glob("*.txt"))

MANIFEST = load_manifest(GOLDEN_DIR)
ENTRIES = {entry["id"]: entry for entry in MANIFEST["images"]}

BACKGROUND_IMAGES = {"000000000250", "000000000508"}

needs_images = pytest.mark.skipif(
    not IMAGE_DIR.exists(),
    reason="golden images missing; run: python -m scripts.prepare_golden",
)


def test_manifest_has_a_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+", MANIFEST["version"])


def test_assets_manifest_describes_this_version():
    datasets = json.loads(ASSETS_MANIFEST_PATH.read_text())["datasets"]

    assert datasets["golden"]["version"] == MANIFEST["version"]
    assert datasets["smoke"]["version"] == MANIFEST["version"]


def test_golden_has_50_unique_images():
    assert len(MANIFEST["images"]) == len(ENTRIES) == 50


def test_smoke_has_16_images():
    assert sum(entry["smoke"] for entry in ENTRIES.values()) == 16


def test_labels_and_manifest_list_the_same_images():
    assert {path.stem for path in LABEL_FILES} == set(ENTRIES)


@pytest.mark.parametrize("path", LABEL_FILES, ids=lambda path: path.stem)
def test_labels_are_valid(path):
    assert find_label_errors(path.read_text()) == []


def test_only_background_images_have_no_labels():
    """An unexpected empty file means an image was never labelled."""
    empty = {path.stem for path in LABEL_FILES if not path.read_text().strip()}

    assert empty == BACKGROUND_IMAGES


def test_object_counts_match_manifest():
    counts = {path.stem: len(parse_labels(path.read_text())) for path in LABEL_FILES}

    assert counts == {image_id: entry["objects"] for image_id, entry in ENTRIES.items()}


def test_labels_match_checksums():
    changed = [
        path.name
        for path in LABEL_FILES
        if calculate_sha256(path) != ENTRIES[path.stem]["label_sha256"]
    ]

    assert changed == []


@needs_images
def test_images_and_manifest_list_the_same_images():
    assert {path.stem for path in IMAGE_DIR.iterdir()} == set(ENTRIES)


@needs_images
def test_images_are_readable():
    assert [p.name for p in IMAGE_DIR.iterdir() if find_image_error(p)] == []


@needs_images
def test_dataset_has_no_errors():
    """The single check used as the data quality gate, including checksums."""
    assert find_dataset_errors(GOLDEN_DIR) == []
