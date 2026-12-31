"""Convenience entry point for the Careerly AI test suite.

Pytest is the project's standard testing framework.
For advanced options, use `python -m pytest` directly.
"""

from __future__ import annotations

import sys


def main() -> int:
    try:
        import pytest
    except ImportError:
        print(
            "pytest is not installed. "
            "Install development dependencies before running tests.",
            file=sys.stderr,
        )
        return 2

    arguments = sys.argv[1:] or ["-v"]
    result = pytest.main(arguments)

    return int(result)


if __name__ == "__main__":
    raise SystemExit(main())
