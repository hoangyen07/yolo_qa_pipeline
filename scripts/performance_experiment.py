"""Compare the speed of three configurations, changing one setting at a time.

The configurations take turns, so a machine that slows down over time affects all
of them. The median of the rounds is reported.

Usage:
    python -m scripts.performance_experiment
"""
from statistics import median

from scripts.benchmark_model import OUTPUT_DIR, describe_environment, run_benchmark
from src.inference import load_model
from src.paths import MODEL_PATH, PERFORMANCE_PATH
from src.quality_gate import load_json, save_json

ROUNDS = 3
CONFIGURATIONS = {
    "A: default": {"imgsz": 640, "threads": 8},
    "B: smaller input": {"imgsz": 320, "threads": 8},
    "C: one thread": {"imgsz": 640, "threads": 1},
}
METRICS = ("p50_ms", "p95_ms", "p99_ms", "fps", "cpu_mean_percent", "rss_peak_mb")


def main() -> None:
    config = load_json(PERFORMANCE_PATH)["benchmark"]
    model = load_model(MODEL_PATH)
    rounds = {name: [] for name in CONFIGURATIONS}

    for _ in range(ROUNDS):
        for name, settings in CONFIGURATIONS.items():
            report = run_benchmark(model, config, **settings)
            used = report["environment"]["torch_threads"]
            if used != settings["threads"]:
                raise RuntimeError(f"{name}: ran with {used} threads")
            rounds[name].append(report["results"])

    summary = {
        name: {metric: median(r[metric] for r in results) for metric in METRICS}
        for name, results in rounds.items()
    }
    save_json(OUTPUT_DIR / "experiment.json", {
        "environment": describe_environment(),
        "configurations": CONFIGURATIONS,
        "summary": summary,
        "rounds": rounds,
    })

    print(f"\n{'Configuration':<18}" + "".join(f"{metric:>18}" for metric in METRICS))
    for name, values in summary.items():
        print(f"{name:<18}" + "".join(f"{values[metric]:>18.1f}" for metric in METRICS))


if __name__ == "__main__":
    main()
