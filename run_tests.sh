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
# Writes <suite>.xml (JUnit) and <suite>.log to reports/, or to REPORT_DIR.
#
# Exit codes: 0 passed, 1 tests failed or files are missing, 2 unknown suite,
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

report_dir="${REPORT_DIR:-reports}"
mkdir -p "$report_dir"

exec "$PYTHON" -m pytest -m "$markers" \
    --junitxml="$report_dir/$suite.xml" \
    -o log_file="$report_dir/$suite.log" \
    "$@"
