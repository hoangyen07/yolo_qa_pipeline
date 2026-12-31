"""Execution tiers of the tests. Each tier also runs the ones before it."""
from collections.abc import Collection

TIERS = ("smoke", "full", "nightly")


def find_tier(markers: Collection[str]) -> str:
    """
    Return the tier of a test from its marker names.

    A test without a tier belongs to smoke, so a forgotten marker means that the
    test runs too often instead of never.

    Raises:
        ValueError: If there is more than one tier.
    """
    tiers = [tier for tier in TIERS if tier in markers]
    if len(tiers) > 1:
        raise ValueError(f"more than one tier: {', '.join(tiers)}")
    return tiers[0] if tiers else TIERS[0]


def tier_expression(tier: str) -> str:
    """Return the value for pytest -m that runs a tier and the ones before it."""
    return " or ".join(TIERS[: TIERS.index(tier) + 1])
