"""Print the test suite that a list of changed files needs.

Needs no installed packages, so CI can run it before building the image.

Usage:
    git diff --no-renames --name-only main... | python3 -m scripts.select_suite
"""
import sys

from src.suite_selector import select_suite


def main() -> None:
    suite, reasons = select_suite(sys.stdin)
    for reason in reasons:
        print(f"Needs the full suite: {reason}", file=sys.stderr)
    print(suite)


if __name__ == "__main__":
    main()
