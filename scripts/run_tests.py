#!/usr/bin/env python3
"""Run the complete PharmaToxAI pytest suite from any working directory.

Usage:
    python scripts/run_tests.py
    python scripts/run_tests.py --verbose
    python scripts/run_tests.py --coverage
    python scripts/run_tests.py -- -k leakage
    python scripts/run_tests.py -- tests/test_cv_preprocessing_leakage.py -vv

Requires: python -m pip install -e ".[test]"
For --coverage: python -m pip install pytest-cov

The script exits with pytest's exit code (0 = all passing).
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Run PharmaToxAI tests.")
    parser.add_argument("--verbose", action="store_true", help="Show individual test results.")
    parser.add_argument("--coverage", action="store_true", help="Measure coverage with pytest-cov.")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "test-results",
        help="Directory for JUnit XML and optional coverage files.",
    )
    options, pytest_args = parser.parse_known_args()
    if pytest_args and pytest_args[0] == "--":
        pytest_args = pytest_args[1:]

    if importlib.util.find_spec("pytest") is None:
        print('pytest not installed. Run: python -m pip install -e ".[test]"', file=sys.stderr)
        return 2
    if options.coverage and importlib.util.find_spec("pytest_cov") is None:
        print("pytest-cov not installed. Run: python -m pip install pytest-cov", file=sys.stderr)
        return 2

    report_dir = options.report_dir.expanduser().resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    # Ensure source imports work even without an editable installation.
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH", "")]))

    command = [
        sys.executable, "-m", "pytest",
        str(ROOT / "tests"),
        "--tb=short",
        f"--junitxml={report_dir / 'junit.xml'}",
    ]
    if options.verbose:
        command.append("-v")
    if options.coverage:
        command.extend([
            "--cov=pharmatoxai",
            "--cov-report=term-missing",
            f"--cov-report=xml:{report_dir / 'coverage.xml'}",
        ])
    # Explicit pytest arguments are appended so callers can filter or override.
    command.extend(pytest_args)

    print("Running:", " ".join(command), flush=True)
    print("Report directory:", report_dir, flush=True)
    return subprocess.call(command, cwd=ROOT, env=env)


if __name__ == "__main__":
    sys.exit(main())
