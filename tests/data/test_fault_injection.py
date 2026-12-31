"""Damage a small valid dataset on purpose and check that it is detected."""
import json

import pytest
from PIL import Image

from src.artifacts import calculate_sha256
from src.dataset import find_dataset_errors


@pytest.fixture
def dataset(tmp_path):
    """A valid dataset: image "a" has one object, "b" is a background image."""
    entries = []
    for name, text in {"a": "0 0.5 0.5 0.2 0.4\n", "b": ""}.items():
        label = tmp_path / "labels" / f"{name}.txt"
        image = tmp_path / "images" / f"{name}.jpg"
        label.parent.mkdir(exist_ok=True)
        image.parent.mkdir(exist_ok=True)
        label.write_text(text)
        Image.new("RGB", (32, 32)).save(image)
        entries.append({
            "id": name,
            "objects": len(text.splitlines()),
            "label_sha256": calculate_sha256(label),
            "image_sha256": calculate_sha256(image),
        })
    (tmp_path / "manifest.json").write_text(json.dumps({"images": entries}))
    return tmp_path


def write_label(text):
    return lambda root: (root / "labels" / "a.txt").write_text(text)


def truncate_image(root):
    path = root / "images" / "a.jpg"
    path.write_bytes(path.read_bytes()[:200])


def replace_image(root):
    Image.new("RGB", (32, 32), "red").save(root / "images" / "a.jpg")


def duplicate_manifest_entry(root):
    path = root / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["images"].append(manifest["images"][0])
    path.write_text(json.dumps(manifest))


def test_valid_dataset_has_no_errors(dataset):
    assert find_dataset_errors(dataset) == []


@pytest.mark.parametrize("damage, expected", [
    pytest.param(
        lambda root: (root / "labels" / "a.txt").unlink(),
        "a.txt: missing file", id="missing_label",
    ),
    pytest.param(
        lambda root: (root / "images" / "a.jpg").unlink(),
        "a.jpg: missing file", id="missing_image",
    ),
    pytest.param(
        lambda root: (root / "labels" / "c.txt").touch(),
        "c.txt: not listed in manifest", id="orphan_label",
    ),
    pytest.param(
        write_label("80 0.5 0.5 0.2 0.4\n"),
        "a.txt: line 1: class ID must be", id="invalid_class",
    ),
    pytest.param(
        write_label("0 0.95 0.5 0.2 0.4\n"),
        "a.txt: line 1: box is outside", id="box_outside_image",
    ),
    pytest.param(
        write_label(""), "a.txt: expected 1 objects", id="emptied_label",
    ),
    pytest.param(
        write_label("0 0.4 0.5 0.2 0.4\n"),
        "a.txt: label does not match manifest checksum", id="moved_box",
    ),
    pytest.param(
        truncate_image, "a.jpg: unreadable image", id="truncated_image",
    ),
    pytest.param(
        replace_image,
        "a.jpg: image does not match manifest checksum", id="replaced_image",
    ),
    pytest.param(
        duplicate_manifest_entry,
        "a: listed twice in manifest", id="duplicate_manifest_entry",
    ),
])
def test_damage_is_detected(dataset, damage, expected):
    damage(dataset)

    errors = find_dataset_errors(dataset)

    assert any(error.startswith(expected) for error in errors), errors


def test_missing_images_can_be_ignored(dataset):
    """Labels can still be checked before the images are fetched."""
    for image in (dataset / "images").iterdir():
        image.unlink()

    assert find_dataset_errors(dataset, check_images=False) == []
