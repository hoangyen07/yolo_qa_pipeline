import hashlib

import pytest

from scripts import prepare_golden as golden_script
from scripts import prepare_model as model_script
from scripts.prepare_golden import prepare_golden
from scripts.prepare_model import prepare_model
from src.artifacts import ArtifactError, dataset_fingerprint

GOOD = b"weights"
SHA256 = hashlib.sha256(GOOD).hexdigest()


@pytest.fixture
def downloads(monkeypatch):
    """Replace the download. Set `content` to choose what arrives."""

    class Downloads:
        content = GOOD
        count = 0

        def __call__(self, path):
            self.count += 1
            path.write_bytes(self.content)

    fake = Downloads()
    monkeypatch.setattr(model_script, "attempt_download_asset", fake)
    return fake


def test_model_is_downloaded_once(tmp_path, downloads):
    path = tmp_path / "models" / "model.pt"

    assert prepare_model(path, SHA256) == "downloaded"
    modified = path.stat().st_mtime_ns
    assert prepare_model(path, SHA256) == "already valid"

    assert downloads.count == 1
    assert path.stat().st_mtime_ns == modified
    assert list(path.parent.iterdir()) == [path]  # no temporary files left


def test_broken_download_is_not_put_in_place(tmp_path, downloads):
    downloads.content = GOOD[:-1]

    with pytest.raises(ArtifactError):
        prepare_model(tmp_path / "model.pt", SHA256)

    assert list(tmp_path.iterdir()) == []


def test_different_local_model_is_kept_by_default(tmp_path, downloads):
    path = tmp_path / "model.pt"
    path.write_bytes(b"my own weights")

    with pytest.raises(ArtifactError):
        prepare_model(path, SHA256)

    assert path.read_bytes() == b"my own weights"
    assert downloads.count == 0


def test_corrupted_model_can_be_replaced(tmp_path, downloads):
    path = tmp_path / "model.pt"
    path.write_bytes(b"corrupted")

    assert prepare_model(path, SHA256, replace_invalid=True) == "replaced"
    assert path.read_bytes() == GOOD


def test_failed_replacement_keeps_the_old_file(tmp_path, downloads):
    path = tmp_path / "model.pt"
    path.write_bytes(b"corrupted")
    downloads.content = b"also corrupted"

    with pytest.raises(ArtifactError):
        prepare_model(path, SHA256, replace_invalid=True)

    assert path.read_bytes() == b"corrupted"


@pytest.fixture
def golden(tmp_path, monkeypatch):
    """A golden dataset without images, its fingerprint, and the image source."""
    source = tmp_path / "coco128"
    root = tmp_path / "golden"
    for folder in (source, root / "images", root / "labels"):
        folder.mkdir(parents=True)
    for name in "ab":
        (root / "labels" / f"{name}.txt").write_text(name)
        for folder in (source, root / "images"):
            (folder / f"{name}.jpg").write_text(name)
    fingerprint = dataset_fingerprint(root)
    for image in (root / "images").iterdir():
        image.unlink()

    calls = []
    monkeypatch.setattr(
        golden_script,
        "check_det_dataset",
        lambda name: calls.append(name) or {"train": str(source)},
    )
    return root, fingerprint, source, calls


def test_golden_images_are_copied_once(golden):
    root, fingerprint, _, calls = golden

    assert prepare_golden(root, fingerprint) == "copied"
    assert prepare_golden(root, fingerprint) == "already valid"

    assert len(calls) == 1  # COCO128 was not needed the second time


def test_corrupted_golden_image_is_repaired(golden):
    root, fingerprint, _, _ = golden
    prepare_golden(root, fingerprint)
    (root / "images" / "a.jpg").write_text("corrupted")

    assert prepare_golden(root, fingerprint) == "copied"
    assert (root / "images" / "a.jpg").read_text() == "a"


def test_wrong_source_images_are_reported(golden):
    root, fingerprint, source, _ = golden
    (source / "a.jpg").write_text("another image")

    with pytest.raises(ArtifactError):
        prepare_golden(root, fingerprint)
