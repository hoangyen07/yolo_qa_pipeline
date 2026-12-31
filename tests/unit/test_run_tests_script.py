"""Check run_tests.sh with a stand-in for Python, so no real tests are started."""
import os
import subprocess

import pytest

from src.paths import PROJECT_ROOT

# Records its arguments. "-m scripts.check_assets" and "-m pytest" can each fail.
FAKE_PYTHON = """#!/usr/bin/env bash
printf '%s\\n' "$@" >> "$CALLS"
if [ "$2" = scripts.check_assets ]; then exit "${ASSETS_EXIT:-0}"; fi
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
    ([], "smoke", "smoke or not (regression or perf or stress)"),
    (["smoke"], "smoke", "smoke or not (regression or perf or stress)"),
    (["full"], "full", "not (perf or stress)"),
    (["performance"], "performance", "perf"),
    (["stress"], "stress", "stress"),
])
def test_suite_selects_tests_and_report(run, tmp_path, args, suite, markers):
    process, calls = run(*args)

    assert process.returncode == 0
    assert markers in calls
    assert f"--junitxml={tmp_path}/reports/{suite}.xml" in calls


def test_extra_options_reach_pytest(run):
    _, calls = run("smoke", "-k", "iou and not box")

    assert calls[-2:] == ["-k", "iou and not box"]


@pytest.mark.parametrize("suite", ["nightly", "Smoke", "", "-k"])
def test_unknown_suite_exits_with_2_and_runs_nothing(run, suite):
    process, calls = run(suite)

    assert process.returncode == 2
    assert "Usage" in process.stderr
    assert calls == []


@pytest.mark.parametrize("code", [1, 5], ids=["tests_failed", "no_tests_collected"])
def test_pytest_exit_code_is_kept(run, code):
    process, _ = run("smoke", PYTEST_EXIT=str(code))

    assert process.returncode == code


def test_missing_assets_stop_the_run(run):
    process, calls = run("smoke", ASSETS_EXIT="1")

    assert process.returncode == 1
    assert "pytest" not in calls
