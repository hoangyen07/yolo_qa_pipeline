#!/usr/bin/env bash
# Run one test suite, the same way locally, in Docker and in CI.
#
# Usage: ./run_tests.sh [smoke|full|performance|stress] [pytest options]
#
#   smoke        unit, data, functional and integration tests, and accuracy on
#                the 16 smoke images (default)
#   full         smoke, plus accuracy on the golden set and COCO128
#   performance  latency, FPS, CPU and memory
#   stress       60 seconds of constant load
#
# Writes to reports/, or to REPORT_DIR:
#   quality-report.json     scores, baselines, thresholds and the gate result
#   summary.md              the same for people
#   <suite>.xml, .log       JUnit results and log
#   metrics-<dataset>.json  raw scores
#
# Exit codes: 0 passed, 1 tests or quality gate failed, or files or results are
# missing, 2 unknown suite,
# 5 no tests collected. Other codes come from pytest.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

suite="${1-smoke}"  # an empty name is an error, not the default
if [ $# -gt 0 ]; then shift; fi

case "$suite" in
    smoke)       markers="smoke or not (regression or perf or stress)" ;;
    full)        markers="not (perf or stress)" ;;
    performance) markers="perf" ;;
    stress)      markers="stress" ;;
    *)
        echo "Unknown suite: $suite" >&2
        echo "Usage: ./run_tests.sh [smoke|full|performance|stress] [pytest options]" >&2
        exit 2
        ;;
esac

if [ -z "${PYTHON:-}" ]; then
    PYTHON=python
    if [ -x .venv/bin/python ]; then PYTHON=.venv/bin/python; fi
fi

# Tests that need missing files would be skipped, which could look like a pass
"$PYTHON" -m scripts.check_assets

export REPORT_DIR="${REPORT_DIR:-reports}"  # the tests save their scores here
mkdir -p "$REPORT_DIR"
# Old results must not end up in the new report
rm -f "$REPORT_DIR/$suite.xml" "$REPORT_DIR"/metrics-*.json \
    "$REPORT_DIR/quality-report.json" "$REPORT_DIR/summary.md"

# With extra pytest options only some tests may run, so scores can be absent
partial=""
if [ $# -gt 0 ]; then partial="--partial"; fi

status=0
"$PYTHON" -m pytest -m "$markers" \
    --junitxml="$REPORT_DIR/$suite.xml" \
    -o log_file="$REPORT_DIR/$suite.log" \
    "$@" || status=$?

# Passing tests are not enough: without a passing report the run fails too
"$PYTHON" -m scripts.write_report --suite "$suite" --exit-code "$status" \
    --reports "$REPORT_DIR" $partial \
    || { if [ "$status" -eq 0 ]; then status=1; fi; }

exit "$status"
