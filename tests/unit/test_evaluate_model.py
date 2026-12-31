import json

import pytest

from scripts import evaluate_model
from scripts.evaluate_model import DatasetError, check_golden, evaluate
from src.artifacts import ArtifactError
from src.paths import MODEL_PATH


def test_unknown_dataset_raises_error():
    with pytest.raises(ValueError, match="Unknown dataset: nightly"):
        evaluate("nightly")


def test_missing_golden_images_stop_the_evaluation(tmp_path):
    with pytest.raises(DatasetError, match="prepare_golden"):
        check_golden(tmp_path)


def test_damaged_golden_dataset_stops_the_evaluation(tmp_path):
    """The manifest lists an image that is not there."""
    (tmp_path / "images").mkdir()
    (tmp_path / "manifest.json").write_text(json.dumps({"images": [{"id": "a"}]}))

    with pytest.raises(DatasetError, match="a.jpg: missing file"):
        check_golden(tmp_path)


@pytest.mark.parametrize("dataset", ["golden", "smoke"])
def test_golden_is_checked_before_the_model_is_loaded(tmp_path, monkeypatch, dataset):
    def fail_to_load():
        pytest.fail("The model must not be loaded")

    monkeypatch.setattr(evaluate_model, "GOLDEN_DIR", tmp_path)
    monkeypatch.setattr(evaluate_model, "load_project_model", fail_to_load)

    with pytest.raises(DatasetError):
        evaluate(dataset)


def test_wrong_fingerprint_stops_the_evaluation(tmp_path, monkeypatch):
    """Every file matches the dataset manifest, but the recorded dataset is another."""
    manifest = json.loads(evaluate_model.ASSETS_MANIFEST_PATH.read_text())
    manifest["datasets"]["smoke"]["fingerprint"] = "0"
    path = tmp_path / "assets_manifest.json"
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(evaluate_model, "ASSETS_MANIFEST_PATH", path)
    monkeypatch.setattr(evaluate_model, "check_golden", lambda root: None)
    monkeypatch.setattr(
        evaluate_model, "load_project_model", lambda: pytest.fail("Model was loaded")
    )

    with pytest.raises(DatasetError, match="fingerprint|no images"):
        evaluate("smoke")


def test_project_model_is_verified_under_any_path(monkeypatch):
    """A relative path must not skip the checksum."""

    def refuse():
        raise ArtifactError("verified")

    monkeypatch.setattr(evaluate_model, "check_golden", lambda root: None)
    monkeypatch.setattr(evaluate_model, "verify_dataset", lambda *args: None)
    monkeypatch.setattr(evaluate_model, "load_project_model", refuse)

    with pytest.raises(ArtifactError, match="verified"):
        evaluate("golden", MODEL_PATH.parent / ".." / "models" / MODEL_PATH.name)
