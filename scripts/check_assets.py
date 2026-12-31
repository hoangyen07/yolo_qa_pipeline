"""Verify the model and golden dataset by checksum, without downloading anything.

Usage:
    python -m scripts.check_assets
"""
import sys

from src.artifacts import ArtifactError, verify_checksum, verify_dataset
from src.paths import ASSETS_MANIFEST_PATH, GOLDEN_DIR, MODEL_PATH
from src.quality_gate import load_json


def find_asset_errors() -> list[str]:
    assets = load_json(ASSETS_MANIFEST_PATH)
    errors = []
    try:
        verify_checksum(MODEL_PATH, assets["model"]["sha256"])
    except FileNotFoundError:
        errors.append(f"Missing {MODEL_PATH}; run: python -m scripts.prepare_model")
    except ArtifactError as error:
        errors.append(str(error))

    try:
        verify_dataset(GOLDEN_DIR, assets["datasets"]["golden"]["fingerprint"])
    except ArtifactError as error:
        errors.append(f"{error}\nIf images are missing, run: python -m scripts.prepare_golden")
    return errors


def main() -> int:
    errors = find_asset_errors()
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
