"""Shared test configuration.

* Subprocesses started by tests (``python -m data_generators...``) do not see
  pytest's ``pythonpath`` setting, so ``src`` is exported through ``PYTHONPATH``.
* ``data_generators`` is imported first so that cctbx is loaded before numpy.
* The generated files under ``data/`` and ``build-data/`` are not tracked in
  git. A test that needs one is skipped, with the missing path as the reason,
  when the data has not been built, instead of failing with a traceback.
"""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path

import pytest

# Loads cctbx before any test module imports numpy (see data_generators/__init__.py).
import data_generators  # noqa: F401,E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA_DIR = ROOT / "data"
BUILD_DATA_DIR = ROOT / "build-data"
SCHEMA_DEFS_DIR = ROOT / "dependencies" / "schemas" / "httk-schemas" / "defs" / "v0.1"

_GENERATED_DIRS = (str(DATA_DIR), str(BUILD_DATA_DIR))

_existing_pythonpath = os.environ.get("PYTHONPATH", "")
if str(SRC) not in _existing_pythonpath.split(os.pathsep):
    os.environ["PYTHONPATH"] = str(SRC) + (os.pathsep + _existing_pythonpath if _existing_pythonpath else "")


def generated_file(relative: str) -> Path:
    """Return a generated file below the repository root, or skip the test if it is not built."""
    path = ROOT / relative
    if not path.is_file():
        pytest.skip(f"generated data not built: {relative} (run 'make data-json')")
    return path


def load_generated(relative: str) -> dict:
    with gzip.open(generated_file(relative), "rt", encoding="utf-8") as handle:
        return json.load(handle)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    excinfo = outcome.excinfo
    if excinfo is None or not issubclass(excinfo[0], FileNotFoundError):
        return
    error = excinfo[1]
    text = " ".join(str(part) for part in (getattr(error, "filename", None), error) if part)
    if any(directory in text for directory in _GENERATED_DIRS):
        outcome.force_exception(pytest.skip.Exception(f"generated data not built: {error} (run 'make data-json')"))
