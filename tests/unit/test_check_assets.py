import json

import pytest

from scripts import check_assets
from src.artifacts import calculate_sha256, dataset_fingerprint


@pytest.fixture
def assets(tmp_path, monkeypatch):
    """Valid assets in a temporary folder."""
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    golden = tmp_path / "golden"
    image = golden / "images" / "a.jpg"
    label = golden / "labels" / "a.txt"
    for path in (image, label):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"data")
    manifest = tmp_path / "assets_manifest.json"
    manifest.write_text(json.dumps({
        "model": {"sha256": calculate_sha256(model)},
        "datasets": {"golden": {"fingerprint": dataset_fingerprint(golden)}},
    }))

    monkeypatch.setattr(check_assets, "MODEL_PATH", model)
    monkeypatch.setattr(check_assets, "ASSETS_MANIFEST_PATH", manifest)
    monkeypatch.setattr(check_assets, "GOLDEN_DIR", golden)
    return model, image


def test_valid_assets_have_no_errors(assets):
    assert check_assets.find_asset_errors() == []


def test_missing_model_is_reported(assets):
    assets[0].unlink()

    assert "prepare_model" in check_assets.find_asset_errors()[0]


def test_changed_model_is_reported(assets):
    assets[0].write_bytes(b"other weights")

    assert "checksum" in check_assets.find_asset_errors()[0]


def test_missing_images_are_reported(assets):
    assets[1].unlink()

    assert "prepare_golden" in check_assets.find_asset_errors()[0]


def test_changed_image_is_reported(assets):
    assets[1].write_bytes(b"other image")

    assert "fingerprint" in check_assets.find_asset_errors()[0]
