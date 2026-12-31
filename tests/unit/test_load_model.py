import json

import pytest

from src import inference
from src.artifacts import ArtifactError, calculate_sha256


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A project model whose checksum is recorded. Loading it returns its path."""
    path = tmp_path / "model.pt"
    path.write_bytes(b"weights")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"model": {"sha256": calculate_sha256(path)}}))
    monkeypatch.setattr(inference, "MODEL_PATH", path)
    monkeypatch.setattr(inference, "ASSETS_MANIFEST_PATH", manifest)
    monkeypatch.setattr(inference, "YOLO", lambda name: name)
    return path


def test_valid_model_is_loaded(model):
    assert inference.load_project_model() == str(model)


def test_corrupted_model_never_reaches_the_framework(model, monkeypatch):
    monkeypatch.setattr(inference, "YOLO", lambda name: pytest.fail("Model was opened"))
    model.write_bytes(b"corrupted")

    with pytest.raises(ArtifactError, match="checksum"):
        inference.load_project_model()


def test_another_model_can_be_loaded_without_a_checksum(model):
    model.write_bytes(b"candidate")

    assert inference.load_model(model) == str(model)
