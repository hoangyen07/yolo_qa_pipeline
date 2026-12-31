"""Validation for a dataset folder described by a manifest.json file."""
import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from PIL import Image

from src.artifacts import calculate_sha256
from src.labels import find_label_errors, parse_labels


def load_manifest(root: Path) -> dict:
    return json.loads((root / "manifest.json").read_text())


def smoke_ids(manifest: dict) -> list[str]:
    return [entry["id"] for entry in manifest["images"] if entry["smoke"]]


@contextmanager
def temporary_yolo_dataset(
    root: Path, class_names: dict[int, str], image_ids: list[str] | None = None
) -> Iterator[str]:
    """
    Yield the path of a dataset file that Ultralytics can evaluate.

    Ultralytics writes a cache file next to the labels, so it gets a copy: of all
    images, or only of image_ids.
    """
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder).resolve()
        for name in ("images", "labels"):
            (copy / name).mkdir()
            for path in (root / name).iterdir():
                if image_ids is None or path.stem in image_ids:
                    shutil.copy2(path, copy / name)
        config = copy / "dataset.yaml"
        config.write_text(json.dumps({  # JSON is valid YAML
            "path": str(copy),
            "train": "images",
            "val": "images",
            "names": class_names,
        }))
        yield str(config)


def find_image_error(path: Path) -> str | None:
    """Return a message if the file cannot be decoded as an image."""
    try:
        with Image.open(path) as image:
            image.load()
    except (OSError, SyntaxError) as error:
        return f"unreadable image ({type(error).__name__})"
    return None


def find_dataset_errors(root: Path, check_images: bool = True) -> list[str]:
    """
    Compare a dataset folder with its manifest.

    Args:
        root: Folder with manifest.json, labels/ and images/.
        check_images: Set to False when the images have not been fetched.

    Returns:
        One message per problem, or an empty list if the dataset is valid.
    """
    entries = load_manifest(root)["images"]
    ids = [entry["id"] for entry in entries]
    errors = [f"{i}: listed twice in manifest" for i in set(ids) if ids.count(i) > 1]

    errors += _find_file_set_errors(root / "labels", ".txt", set(ids))
    if check_images:
        errors += _find_file_set_errors(root / "images", ".jpg", set(ids))

    for entry in entries:
        label = root / "labels" / f"{entry['id']}.txt"
        if label.exists():
            errors += _find_label_file_errors(label, entry)

        image = root / "images" / f"{entry['id']}.jpg"
        if check_images and image.exists():
            problem = find_image_error(image)
            if problem is None and calculate_sha256(image) != entry["image_sha256"]:
                problem = "image does not match manifest checksum"
            if problem is not None:
                errors.append(f"{image.name}: {problem}")

    return sorted(errors)


def _find_file_set_errors(folder: Path, suffix: str, ids: set[str]) -> list[str]:
    expected = {f"{i}{suffix}" for i in ids}
    actual = {p.name for p in folder.iterdir()} if folder.exists() else set()
    return [f"{name}: missing file" for name in expected - actual] + [
        f"{name}: not listed in manifest" for name in actual - expected
    ]


def _find_label_file_errors(path: Path, entry: dict) -> list[str]:
    text = path.read_text()
    problems = find_label_errors(text)
    if not problems and len(parse_labels(text)) != entry["objects"]:
        problems.append(f"expected {entry['objects']} objects")
    if calculate_sha256(path) != entry["label_sha256"]:
        problems.append("label does not match manifest checksum")
    return [f"{path.name}: {problem}" for problem in problems]
