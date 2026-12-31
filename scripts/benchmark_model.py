"""Measure latency, FPS, CPU and memory of single-image inference.

Exits with status 1 if a result is outside its limit. Close other programs first,
and only compare results from the same machine.

Usage:
    python -m scripts.benchmark_model
    python -m scripts.benchmark_model --stress
    python -m scripts.benchmark_model --imgsz 320 --threads 1
"""
import argparse
import platform
import sys

import psutil
import torch
import ultralytics
from ultralytics.utils.torch_utils import get_cpu_info

from src.benchmark import (
    find_limit_violations,
    measure_for,
    measure_iterations,
    summarize_latencies,
    warm_up,
)
from src.inference import load_model, predict
from src.paths import ARTIFACTS_DIR, MODEL_PATH, PERFORMANCE_PATH, SAMPLE_IMAGE
from src.quality_gate import load_json, save_json
from src.resource_monitor import MEGABYTE, ResourceMonitor

OUTPUT_DIR = ARTIFACTS_DIR / "performance"
IMAGE_SIZE = 640


def describe_environment() -> dict:
    return {
        "platform": platform.platform(),
        "cpu": get_cpu_info(),
        "cpu_cores": psutil.cpu_count(logical=False),
        "ram_mb": psutil.virtual_memory().total // MEGABYTE,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "torch_threads": torch.get_num_threads(),
    }


def run_benchmark(
    model, config: dict, imgsz: int = IMAGE_SIZE, threads: int | None = None
) -> dict:
    """
    Run inference on one image repeatedly and return a report.

    The time covers reading the image, preprocessing, inference and
    postprocessing. It runs for config["duration_s"] if given, otherwise for
    config["iterations"] calls. threads is the number of CPU threads for PyTorch;
    by default Ultralytics chooses it.
    """
    detections = []

    def infer() -> None:
        result = predict(model, str(SAMPLE_IMAGE), imgsz=imgsz)[0]
        detections.append(len(result.boxes))

    if threads:
        infer()  # Ultralytics sets the thread count in its first call
        torch.set_num_threads(threads)
    warm_up(infer, config["warmup_iterations"])
    detections.clear()

    with ResourceMonitor(config["sample_interval_s"]) as monitor:
        if "duration_s" in config:
            latencies = measure_for(infer, config["duration_s"])
        else:
            latencies = measure_iterations(infer, config["iterations"])

    return {
        "environment": describe_environment(),
        "settings": {"imgsz": imgsz, "warmup_iterations": config["warmup_iterations"]},
        "results": {**summarize_latencies(latencies), **monitor.summary()},
        "measured_s": round(sum(latencies) / 1000, 1),
        "detections_per_call": sorted(set(detections)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stress", action="store_true", help="run for a fixed time")
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--threads", type=int, help="CPU threads used by PyTorch")
    args = parser.parse_args()

    mode = "stress" if args.stress else "benchmark"
    config = load_json(PERFORMANCE_PATH)[mode]
    report = run_benchmark(load_model(MODEL_PATH), config, args.imgsz, args.threads)
    save_json(OUTPUT_DIR / f"{mode}.json", report)

    for section in ("environment", "results"):
        print(f"\n{section.capitalize()}")
        for name, value in report[section].items():
            print(f"  {name:<20}{value}")

    violations = find_limit_violations(report["results"], config["limits"])
    print()
    for violation in violations:
        print(f"FAIL {violation}")
    print("Performance gate:", "FAILED" if violations else "PASSED")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
