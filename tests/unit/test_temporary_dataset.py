import json
from pathlib import Path

import pytest

from src.dataset import temporary_yolo_dataset


@pytest.fixture
def root(tmp_path):
    for name, suffix in {"images": "jpg", "labels": "txt"}.items():
        (tmp_path / name).mkdir()
        for image_id in ("a", "b", "c"):
            (tmp_path / name / f"{image_id}.{suffix}").touch()
    return tmp_path


@pytest.mark.parametrize("image_ids, expected", [
    pytest.param(None, {"a", "b", "c"}, id="all"),
    pytest.param(["a", "c"], {"a", "c"}, id="subset"),
])
def test_copy_holds_the_chosen_images_with_their_labels(root, image_ids, expected):
    with temporary_yolo_dataset(root, {0: "person"}, image_ids) as config:
        copy = Path(json.loads(Path(config).read_text())["path"])
        assert copy != root
        assert {path.stem for path in (copy / "images").iterdir()} == expected
        assert {path.stem for path in (copy / "labels").iterdir()} == expected

    assert not copy.exists()
