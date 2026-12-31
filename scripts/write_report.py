"""Write quality-report.json and summary.md for a test run. Used by run_tests.sh.

Exits with status 1 if the quality gate failed or its result cannot be proven.

Usage:
    python -m scripts.write_report --suite smoke --exit-code 0 --reports reports
"""
import argparse
import sys
from pathlib import Path

from src.paths import BASELINE_DIR, THRESHOLDS_PATH
from src.quality_gate import load_json, save_json
from src.quality_report import PASSED, SUITE_DATASETS, build_quality_report
from src.summary import PARTIAL_NOTE, build_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--suite", choices=SUITE_DATASETS, required=True)
    parser.add_argument("--exit-code", type=int, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--partial", action="store_true", help="only some tests ran")
    args = parser.parse_args()

    report = build_quality_report(
        suite=args.suite,
        exit_code=args.exit_code,
        reports_dir=args.reports,
        baseline_dir=BASELINE_DIR,
        thresholds=load_json(THRESHOLDS_PATH),
        partial=args.partial,
    )
    save_json(args.reports / "quality-report.json", report)
    (args.reports / "summary.md").write_text(build_summary(report), encoding="utf-8")

    print(f"\nQuality gate: {report['gate']['result']}")
    for problem in report["gate"]["problems"]:
        print(f"  {problem}")
    if args.partial:
        print(PARTIAL_NOTE)
    return 0 if report["gate"]["result"] == PASSED else 1


if __name__ == "__main__":
    sys.exit(main())
