"""Download the model weights if needed and verify their checksum.

Usage:
    python -m scripts.prepare_model
"""
import sys

from ultralytics.utils.downloads import attempt_download_asset

from src.dataset import file_sha256
from src.paths import MODEL_PATH, MODEL_SHA256


def main() -> int:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(MODEL_PATH)

    actual = file_sha256(MODEL_PATH)
    if actual != MODEL_SHA256:
        print(f"Unexpected weights in {MODEL_PATH}\nsha256: {actual}")
        return 1

    print(f"Model ready: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
