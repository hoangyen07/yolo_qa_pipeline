import pytest

from src.tiers import TIERS, find_tier, tier_expression

pytest_plugins = "pytester"


def test_test_without_a_tier_runs_in_smoke():
    assert find_tier({"functional"}) == "smoke"


@pytest.mark.parametrize("tier", TIERS)
def test_marked_tier_is_used(tier):
    assert find_tier({"regression", tier}) == tier


def test_two_tiers_are_an_error():
    with pytest.raises(ValueError, match="smoke, nightly"):
        find_tier({"nightly", "smoke"})


def test_each_tier_includes_the_ones_before_it():
    assert [tier_expression(tier) for tier in TIERS] == [
        "smoke", "smoke or full", "smoke or full or nightly",
    ]


def test_every_project_marker_is_registered(pytestconfig):
    registered = {line.split(":")[0] for line in pytestconfig.getini("markers")}

    assert {*TIERS, "functional", "regression", "critical", "perf", "stress"} <= registered


def test_misspelled_marker_is_an_error(pytester, pytestconfig):
    """Without --strict-markers the test would silently get the wrong tier."""
    pytester.makeini(pytestconfig.inipath.read_text())
    pytester.makepyfile("import pytest\n@pytest.mark.nigthly\ndef test_a(): pass")

    result = pytester.runpytest_inprocess("-p", "no:cacheprovider", ".")

    assert result.ret != 0
    result.stdout.fnmatch_lines(["*'nigthly' not found in `markers`*"])
