"""Download the model weights unless the right ones are already there.

New weights are checked before they are put in place, so a broken download never
ends up where the model is loaded from.

Usage:
    python -m scripts.prepare_model
    python -m scripts.prepare_model --replace-invalid
"""
import argparse
import sys
import tempfile
from pathlib import Path

from ultralytics.utils.downloads import attempt_download_asset

from src.artifacts import ArtifactError, verify_checksum
from src.paths import ASSETS_MANIFEST_PATH, MODEL_PATH
from src.quality_gate import load_json


def prepare_model(path: Path, sha256: str, replace_invalid: bool = False) -> str:
    """
    Returns:
        What was done: "already valid", "downloaded" or "replaced".

    Raises:
        ArtifactError: If the existing file is a different one and replace_invalid
            is not set, or if the download is not the expected file.
    """
    action = "downloaded"
    if path.exists():
        try:
            verify_checksum(path, sha256)
            return "already valid"
        except ArtifactError as error:
            if not replace_invalid:
                raise
            print(f"Replacing {error}")
            action = "replaced"

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        download = Path(folder) / path.name
        attempt_download_asset(download)
        verify_checksum(download, sha256)
        download.replace(path)
    return action


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--replace-invalid",
        action="store_true",
        help="overwrite a model file with the wrong checksum",
    )
    args = parser.parse_args()

    sha256 = load_json(ASSETS_MANIFEST_PATH)["model"]["sha256"]
    try:
        action = prepare_model(MODEL_PATH, sha256, args.replace_invalid)
    except (ArtifactError, OSError) as error:  # OSError: no connection
        print(error, file=sys.stderr)
        return 1
    print(f"Model {action}: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
