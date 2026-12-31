import hashlib
import os
import shutil

import pytest

from src.artifacts import (
    ArtifactError,
    calculate_sha256,
    dataset_fingerprint,
    verify_checksum,
    verify_dataset,
)


@pytest.fixture
def dataset(tmp_path):
    root = tmp_path / "dataset"
    for folder, suffix in (("images", "jpg"), ("labels", "txt")):
        (root / folder).mkdir(parents=True)
        for name in "abc":
            (root / folder / f"{name}.{suffix}").write_text(f"{folder} {name}")
    return root


def test_sha256_of_a_known_value(tmp_path):
    """Published test vector for the text "abc"."""
    path = tmp_path / "file"
    path.write_bytes(b"abc")

    assert calculate_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


@pytest.mark.parametrize("size", [0, 3_000_000])
def test_sha256_of_empty_and_large_files(tmp_path, size):
    path = tmp_path / "file"
    path.write_bytes(b"x" * size)

    assert calculate_sha256(path) == hashlib.sha256(b"x" * size).hexdigest()


def test_correct_checksum_is_accepted(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"abc")

    verify_checksum(path, hashlib.sha256(b"abc").hexdigest())


@pytest.mark.parametrize("content", [b"", b"ab", b"abd", b"abc\n"])
def test_corrupted_file_is_rejected(tmp_path, content):
    path = tmp_path / "file"
    path.write_bytes(content)

    with pytest.raises(ArtifactError, match="checksum does not match"):
        verify_checksum(path, hashlib.sha256(b"abc").hexdigest())


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(FileNotFoundError):
        verify_checksum(tmp_path / "missing", "")


def test_fingerprint_does_not_depend_on_location_time_or_creation_order(dataset, tmp_path):
    copy = tmp_path / "copy"
    files = sorted((path for path in dataset.rglob("*.*")), reverse=True)
    for path in files:
        target = copy / path.relative_to(dataset)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        os.utime(target, (0, 0))

    assert dataset_fingerprint(copy) == dataset_fingerprint(dataset)


def test_fingerprint_does_not_depend_on_listing_order(dataset, monkeypatch):
    """File systems list files in different orders."""
    expected = dataset_fingerprint(dataset)
    rglob = type(dataset).rglob
    monkeypatch.setattr(
        type(dataset),
        "rglob",
        lambda path, pattern: sorted(rglob(path, pattern), reverse=True),
    )

    assert dataset_fingerprint(dataset) == expected


def test_fingerprint_ignores_files_that_are_not_data(dataset):
    expected = dataset_fingerprint(dataset)
    (dataset / "labels" / "train.cache").touch()
    (dataset / "README.md").touch()

    assert dataset_fingerprint(dataset) == expected


def change_image(root):
    (root / "images" / "a.jpg").write_text("changed")


def change_label(root):
    (root / "labels" / "a.txt").write_text("changed")


def remove_label(root):
    (root / "labels" / "a.txt").unlink()


def add_image(root):
    (root / "images" / "d.jpg").touch()


def rename_image(root):
    """Keeps the order of the files, so only the name differs."""
    (root / "images" / "c.jpg").rename(root / "images" / "d.jpg")


def swap_labels(root):
    a, b = root / "labels" / "a.txt", root / "labels" / "b.txt"
    text = a.read_text()
    a.write_text(b.read_text())
    b.write_text(text)


@pytest.mark.parametrize(
    "change",
    [change_image, change_label, remove_label, add_image, rename_image, swap_labels],
)
def test_any_change_to_the_data_is_rejected(dataset, change):
    expected = dataset_fingerprint(dataset)
    verify_dataset(dataset, expected)

    change(dataset)

    with pytest.raises(ArtifactError, match="fingerprint"):
        verify_dataset(dataset, expected)


def test_fingerprint_of_selected_images_ignores_the_others(dataset):
    expected = dataset_fingerprint(dataset, ["a", "b"])
    assert expected != dataset_fingerprint(dataset)

    (dataset / "labels" / "c.txt").write_text("changed")
    assert dataset_fingerprint(dataset, ["b", "a"]) == expected

    change_label(dataset)
    assert dataset_fingerprint(dataset, ["a", "b"]) != expected


@pytest.mark.parametrize("folder", ["images", "labels"])
def test_dataset_without_images_or_labels_is_rejected(dataset, folder):
    shutil.rmtree(dataset / folder)

    with pytest.raises(ArtifactError, match=f"no {folder}"):
        dataset_fingerprint(dataset)
