"""Check that the model weights and golden images are in place, without downloading.

Usage:
    python -m scripts.check_assets
"""
import sys

from src.dataset import file_sha256
from src.paths import GOLDEN_DIR, MODEL_PATH, MODEL_SHA256


def find_asset_errors() -> list[str]:
    errors = []
    if not MODEL_PATH.is_file():
        errors.append(f"Missing {MODEL_PATH}; run: python -m scripts.prepare_model")
    elif file_sha256(MODEL_PATH) != MODEL_SHA256:
        errors.append(f"Unexpected weights in {MODEL_PATH}: checksum does not match")

    if not any((GOLDEN_DIR / "images").glob("*.jpg")):
        errors.append(
            f"Missing images in {GOLDEN_DIR}; run: python -m scripts.prepare_golden"
        )
    return errors


def main() -> int:
    errors = find_asset_errors()
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
