"""Record the checksums of the current model and datasets in assets_manifest.json.

Run this only after an intended change, and review the difference in Git.

Usage:
    python -m scripts.update_assets_manifest
"""
from pathlib import Path

from ultralytics.data.utils import check_det_dataset

from src.artifacts import calculate_sha256, dataset_fingerprint
from src.dataset import load_manifest, smoke_ids
from src.paths import ASSETS_MANIFEST_PATH, GOLDEN_DIR, MODEL_PATH
from src.quality_gate import save_json


def main() -> None:
    golden = load_manifest(GOLDEN_DIR)
    coco128 = Path(check_det_dataset("coco128.yaml")["path"])
    save_json(ASSETS_MANIFEST_PATH, {
        "model": {
            "name": MODEL_PATH.name,
            "source": "Ultralytics release assets v8.4.0",
            "size_bytes": MODEL_PATH.stat().st_size,
            "sha256": calculate_sha256(MODEL_PATH),
        },
        "datasets": {
            "smoke": {
                "version": golden["version"],
                "images": len(smoke_ids(golden)),
                "fingerprint": dataset_fingerprint(GOLDEN_DIR, smoke_ids(golden)),
            },
            "golden": {
                "version": golden["version"],
                "images": len(golden["images"]),
                "fingerprint": dataset_fingerprint(GOLDEN_DIR),
            },
            "coco128": {
                "images": len(list((coco128 / "images").rglob("*.jpg"))),
                "fingerprint": dataset_fingerprint(coco128),
            },
        },
    })
    print(f"Wrote {ASSETS_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
