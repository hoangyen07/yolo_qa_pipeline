"""Check run_tests.sh with a stand-in for Python, so no real tests are started."""
import os
import subprocess

import pytest

from src.paths import PROJECT_ROOT
from src.tiers import tier_expression

# Records its arguments. Each of the three commands can be told to fail.
FAKE_PYTHON = """#!/usr/bin/env bash
printf '%s\\n' "$@" >> "$CALLS"
if [ "$2" = scripts.check_assets ]; then exit "${ASSETS_EXIT:-0}"; fi
if [ "$2" = scripts.write_report ]; then exit "${REPORT_EXIT:-0}"; fi
exit "${PYTEST_EXIT:-0}"
"""


@pytest.fixture
def run(tmp_path):
    python = tmp_path / "python"
    python.write_text(FAKE_PYTHON)
    python.chmod(0o755)
    calls = tmp_path / "calls.txt"
    calls.touch()

    def run_script(*args, **env):
        process = subprocess.run(
            [str(PROJECT_ROOT / "run_tests.sh"), *args],
            env={
                **os.environ,
                "PYTHON": str(python),
                "CALLS": str(calls),
                "REPORT_DIR": str(tmp_path / "reports"),
                **env,
            },
            cwd=tmp_path,
            capture_output=True,
            text=True,
        )
        return process, calls.read_text().splitlines()

    return run_script


@pytest.mark.parametrize("args, suite, markers", [
    ([], "smoke", tier_expression("smoke")),
    (["smoke"], "smoke", tier_expression("smoke")),
    (["full"], "full", tier_expression("full")),
    (["nightly"], "nightly", tier_expression("nightly")),
    (["performance"], "performance", "perf"),
    (["stress"], "stress", "stress"),
])
def test_suite_selects_tests_and_report(run, tmp_path, args, suite, markers):
    process, calls = run(*args)

    assert process.returncode == 0
    assert calls[calls.index("-m", calls.index("pytest")) + 1] == markers
    assert f"--junitxml={tmp_path}/reports/{suite}.xml" in calls


def test_extra_options_reach_pytest(run):
    _, calls = run("smoke", "-k", "iou and not box")

    position = calls.index("-k")
    assert calls[position + 1] == "iou and not box"
    assert position < calls.index("scripts.write_report")
    assert "--partial" in calls


@pytest.mark.parametrize("suite", ["weekly", "Smoke", "", "-k"])
def test_unknown_suite_exits_with_2_and_runs_nothing(run, suite):
    process, calls = run(suite)

    assert process.returncode == 2
    assert "Usage" in process.stderr
    assert calls == []


@pytest.mark.parametrize("code", [1, 5], ids=["tests_failed", "no_tests_collected"])
def test_pytest_exit_code_is_kept(run, code):
    process, calls = run("smoke", PYTEST_EXIT=str(code))

    assert process.returncode == code
    assert calls[calls.index("--exit-code") + 1] == str(code)


@pytest.mark.parametrize("pytest_code, expected", [(0, 1), (5, 5)])
def test_failed_report_never_gives_a_green_run(run, pytest_code, expected):
    process, calls = run("smoke", PYTEST_EXIT=str(pytest_code), REPORT_EXIT="1")

    assert process.returncode == expected
    assert "--partial" not in calls


def test_results_of_an_earlier_run_are_removed(run, tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    for name in (
        "smoke.xml", "metrics-smoke.json", "scenarios-golden.json",
        "performance-stress.json", "quality-report.json", "summary.md",
    ):
        (reports / name).touch()

    run("smoke")

    assert list(reports.iterdir()) == []


def test_missing_assets_stop_the_run(run):
    process, calls = run("smoke", ASSETS_EXIT="1")

    assert process.returncode == 1
    assert "pytest" not in calls
