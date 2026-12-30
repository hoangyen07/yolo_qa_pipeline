"""Evaluate the model on COCO128 and compare it with the stored baseline.

Exits with status 1 if a metric regressed or a new baseline was refused.

Usage:
    python -m scripts.evaluate_model
    python -m scripts.evaluate_model --imgsz 160
    python -m scripts.evaluate_model --save-baseline
    python -m scripts.evaluate_model --save-baseline --reason "why it may drop"
"""
import argparse
import sys
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

from src.dataset import file_sha256
from src.quality_gate import check_quality, load_json, save_baseline, save_json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "assets" / "models" / "yolo26n.pt"
BASELINE_PATH = PROJECT_ROOT / "baselines" / "yolo26n_coco128.json"
THRESHOLDS_PATH = PROJECT_ROOT / "configs" / "quality_thresholds.json"
OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"

IMAGE_SIZE = 640
BATCH_SIZE = 4  # fixed, because padding depends on it and shifts the scores


def evaluate(
    model_path: Path = MODEL_PATH,
    imgsz: int = IMAGE_SIZE,
    output_dir: Path = OUTPUT_DIR,
    plots: bool = False,
) -> dict:
    """Score a model on COCO128 and return a report that can be saved as JSON."""
    model = YOLO(str(model_path))
    results = model.val(
        data="coco128.yaml",
        device="cpu",
        imgsz=imgsz,
        batch=BATCH_SIZE,
        workers=0,
        plots=plots,
        verbose=False,
        project=str(output_dir),
        name="coco128",
    )
    return {
        "model": {"name": model_path.name, "sha256": file_sha256(model_path)},
        "dataset": "coco128",
        "settings": {"imgsz": imgsz, "batch": BATCH_SIZE, "device": "cpu"},
        "versions": {
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "metrics": {
            "precision": round(float(results.box.mp), 6),
            "recall": round(float(results.box.mr), 6),
            "map50": round(float(results.box.map50), 6),
            "map50_95": round(float(results.box.map), 6),
        },
    }


def print_comparison(report: dict, baseline: dict) -> None:
    print(f"\n{'Metric':<12}{'Baseline':>10}{'Current':>10}{'Change':>10}")
    for name, expected in baseline["metrics"].items():
        actual = report["metrics"][name]
        print(f"{name:<12}{expected:>10.4f}{actual:>10.4f}{actual - expected:>+10.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--plots", action="store_true")
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="accept these scores as the new baseline instead of checking them",
    )
    parser.add_argument(
        "--reason",
        help="why the new baseline may be lower than the current one",
    )
    args = parser.parse_args()
    if args.reason is not None and not args.save_baseline:
        parser.error("--reason only applies to --save-baseline")

    thresholds = load_json(THRESHOLDS_PATH)
    report = evaluate(args.model, args.imgsz, plots=args.plots)

    if args.save_baseline:
        drops = save_baseline(BASELINE_PATH, report, thresholds, args.reason)
        if drops:
            print()
            for drop in drops:
                print(f"LOWER {drop}")
            print('\nBaseline not saved. To accept the drop, add --reason "..."')
            return 1
        print(f"\nSaved baseline to {BASELINE_PATH}")
        return 0

    save_json(OUTPUT_DIR / "report.json", report)
    baseline = load_json(BASELINE_PATH)
    failures = check_quality(report, baseline, thresholds)

    print_comparison(report, baseline)
    for failure in failures:
        print(f"FAIL {failure}")
    print("\nQuality gate:", "FAILED" if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
