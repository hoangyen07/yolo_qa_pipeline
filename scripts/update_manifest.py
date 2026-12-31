"""Rebuild checksums and object counts in the golden dataset manifest.

Run this only after an intended change. The smoke selection is kept.

Usage:
    python -m scripts.update_manifest --version 1.0.1
"""
import argparse
import json

from src.artifacts import calculate_sha256
from src.dataset import load_manifest
from src.labels import parse_labels
from src.paths import GOLDEN_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    manifest = load_manifest(GOLDEN_DIR)
    smoke = {entry["id"] for entry in manifest["images"] if entry["smoke"]}

    manifest["version"] = args.version
    manifest["images"] = [
        {
            "id": label.stem,
            "objects": len(parse_labels(label.read_text())),
            "smoke": label.stem in smoke,
            "label_sha256": calculate_sha256(label),
            "image_sha256": calculate_sha256(GOLDEN_DIR / "images" / f"{label.stem}.jpg"),
        }
        for label in sorted((GOLDEN_DIR / "labels").glob("*.txt"))
    ]

    path = GOLDEN_DIR / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(manifest['images'])} images to {path}")


if __name__ == "__main__":
    main()
