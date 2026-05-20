from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    coverage_path = Path(tempfile.gettempdir()) / ".coverage-precommit"
    os.environ["COVERAGE_FILE"] = str(coverage_path)

    args = [
        "--cov=helpers",
        "--cov-report=term-missing",
        "--cov-fail-under=90",
    ]
    exit_code = pytest.main(args)

    if coverage_path.exists():
        coverage_path.unlink(missing_ok=True)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
