"""Evaluate the model on a dataset and compare it with that dataset's baseline.

Exits with status 1 if a metric regressed, a new baseline was refused or the
golden dataset is damaged.

Usage:
    python -m scripts.evaluate_model
    python -m scripts.evaluate_model --dataset golden
    python -m scripts.evaluate_model --dataset smoke
    python -m scripts.evaluate_model --imgsz 160
    python -m scripts.evaluate_model --save-baseline
    python -m scripts.evaluate_model --save-baseline --reason "why it may drop"
"""
import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

import torch
import ultralytics
from ultralytics.data.utils import check_det_dataset
from ultralytics.utils.metrics import smooth

from src.artifacts import ArtifactError, calculate_sha256, verify_dataset
from src.class_metrics import extract_class_metrics
from src.dataset import (
    find_dataset_errors,
    load_manifest,
    smoke_ids,
    temporary_yolo_dataset,
)
from src.inference import load_model, load_project_model
from src.paths import (
    ARTIFACTS_DIR,
    ASSETS_MANIFEST_PATH,
    BASELINE_DIR,
    GOLDEN_DIR,
    MODEL_PATH,
    THRESHOLDS_PATH,
)
from src.quality_gate import (
    check_quality,
    evaluate_class_quality,
    load_json,
    save_baseline,
    save_json,
)

OUTPUT_DIR = ARTIFACTS_DIR / "evaluation"

DATASETS = ("smoke", "golden", "coco128")  # smoke is part of golden
IMAGE_SIZE = 640
BATCH_SIZE = 4  # fixed, because padding depends on it and shifts the scores


class DatasetError(Exception):
    """The dataset is damaged, so scores from it would mean nothing."""


def baseline_path(dataset: str) -> Path:
    return BASELINE_DIR / f"yolo26n_{dataset}.json"


def check_golden(root: Path) -> None:
    """
    Raises:
        DatasetError: If the golden dataset does not match its manifest.
    """
    if not (root / "images").exists():
        raise DatasetError("images missing; run: python -m scripts.prepare_golden")
    errors = find_dataset_errors(root)
    if errors:
        raise DatasetError("\n".join(errors))


def evaluate(
    dataset: str = "coco128",
    model_path: Path = MODEL_PATH,
    imgsz: int = IMAGE_SIZE,
    output_dir: Path = OUTPUT_DIR,
    plots: bool = False,
) -> dict:
    """
    Score a model on a dataset and return a report that can be saved as JSON.

    Raises:
        ValueError: If the dataset name is unknown.
        DatasetError: If the dataset is damaged.
        FileNotFoundError: If the model file is missing.
        ArtifactError: If the project model has the wrong checksum.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    fingerprint = load_json(ASSETS_MANIFEST_PATH)["datasets"][dataset]["fingerprint"]
    root, image_ids = GOLDEN_DIR, None
    if dataset == "coco128":
        root = Path(check_det_dataset("coco128.yaml")["path"])
    else:
        check_golden(root)  # names the damaged file, unlike the fingerprint
        if dataset == "smoke":
            image_ids = smoke_ids(load_manifest(root))
    try:
        verify_dataset(root, fingerprint, image_ids)
    except ArtifactError as error:
        raise DatasetError(
            f"{error}\nAfter an intended change, run: "
            "python -m scripts.update_assets_manifest"
        ) from error

    # Another model may be passed on purpose, but the project's own is pinned
    is_project_model = model_path.resolve() == MODEL_PATH.resolve()
    model = load_project_model() if is_project_model else load_model(model_path)
    dataset_info = {"dataset": dataset, "dataset_fingerprint": fingerprint}
    data = nullcontext("coco128.yaml")  # built into Ultralytics, has no version
    if dataset != "coco128":
        dataset_info["dataset_version"] = load_manifest(root)["version"]
        data = temporary_yolo_dataset(root, model.names, image_ids)

    with data as config:
        results = model.val(
            data=config,
            device="cpu",
            imgsz=imgsz,
            batch=BATCH_SIZE,
            workers=0,
            plots=plots,
            verbose=False,
            project=str(output_dir),
            name=dataset,
        )
    # Precision and recall are those at the confidence with the best smoothed mean F1
    best = smooth(results.box.f1_curve.mean(0), 0.1).argmax()
    return {
        "model": {"name": model_path.name, "sha256": calculate_sha256(model_path)},
        **dataset_info,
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
        "best_confidence": round(float(results.box.px[best]), 6),
        "classes": extract_class_metrics(results),
    }


def print_comparison(report: dict, baseline: dict) -> None:
    print(f"\n{'Metric':<12}{'Baseline':>10}{'Current':>10}{'Change':>10}")
    for name, expected in baseline["metrics"].items():
        actual = report["metrics"][name]
        print(f"{name:<12}{expected:>10.4f}{actual:>10.4f}{actual - expected:>+10.4f}")


def print_critical_classes(report: dict, baseline: dict, config: dict) -> None:
    results = evaluate_class_quality(report["classes"], baseline["classes"], config)
    print(f"\n{'Class':<12}{'Objects':>10}{'Baseline':>10}{'Recall':>10}  Status")
    for name, result in results.items():
        current = report["classes"].get(name, {})
        expected = baseline["classes"].get(name, {}).get("recall", float("nan"))
        recall = current.get("recall", float("nan"))
        print(
            f"{name:<12}{current.get('support', 0):>10}{expected:>10.4f}"
            f"{recall:>10.4f}  {result.status.value}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=DATASETS, default="coco128")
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
    path = baseline_path(args.dataset)
    try:
        report = evaluate(args.dataset, args.model, args.imgsz, plots=args.plots)
    except DatasetError as error:
        print(f"{error}\n\nDataset check: FAILED, model not evaluated")
        return 1
    except (ArtifactError, FileNotFoundError) as error:
        print(error)
        return 1

    if args.save_baseline:
        problems = save_baseline(path, report, thresholds, args.reason)
        if problems:
            print()
            for problem in problems:
                print(f"REFUSED {problem}")
            print('\nBaseline not saved. To accept this, add --reason "..."')
            return 1
        print(f"\nSaved baseline to {path}")
        return 0

    save_json(OUTPUT_DIR / f"report_{args.dataset}.json", report)
    baseline = load_json(path)
    failures = check_quality(report, baseline, thresholds)

    print_comparison(report, baseline)
    print_critical_classes(report, baseline, thresholds["critical_classes"])
    if failures:
        print()
    for failure in failures:
        print(f"FAIL {failure}")
    print("\nQuality gate:", "FAILED" if failures else "PASSED")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
