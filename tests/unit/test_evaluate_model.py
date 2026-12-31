import json

import pytest

from scripts import evaluate_model
from scripts.evaluate_model import DatasetError, check_golden, evaluate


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
    def fail_to_load(path):
        pytest.fail("The model must not be loaded")

    monkeypatch.setattr(evaluate_model, "GOLDEN_DIR", tmp_path)
    monkeypatch.setattr(evaluate_model, "load_model", fail_to_load)

    with pytest.raises(DatasetError):
        evaluate(dataset)
