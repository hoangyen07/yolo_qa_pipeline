"""Write summary.md from the reports of a test run. Used by run_tests.sh.

Usage:
    python -m scripts.write_summary --suite smoke --exit-code 0 --reports reports
"""
import argparse
from pathlib import Path

from src.paths import BASELINE_DIR, THRESHOLDS_PATH
from src.quality_gate import load_json
from src.summary import build_summary, read_test_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", required=True)
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()

    junit = args.reports / f"{args.suite}.xml"
    reports = [load_json(p) for p in sorted(args.reports.glob("metrics-*.json"))]
    summary = build_summary(
        suite=args.suite,
        passed=args.exit_code == 0,
        tests=read_test_results(junit) if junit.exists() else None,
        evaluations=[
            (report, load_json(BASELINE_DIR / f"yolo26n_{report['dataset']}.json"))
            for report in reports
        ],
        thresholds=load_json(THRESHOLDS_PATH),
    )
    (args.reports / "summary.md").write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()
