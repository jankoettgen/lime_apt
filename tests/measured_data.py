"""Measured datasets for the tests that need them: only from the folder `APT_TEST_DATA` names.

There is no default folder. Without the variable, or without a file in that folder, a test that
needs it is skipped and says which file was not found.

    SB = ("a.EPOS", "a.RRNG")

    @skip_without_data(*SB)          # at collection
    def test_something():
        epos_path, rrng_path = data_files(*SB)

`data_files` also skips by itself, for a test that finds out late which files it needs.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

VARIABLE = "APT_TEST_DATA"


def data_folder() -> Path | None:
    """The folder `APT_TEST_DATA` names, or None when the variable is not set (or empty)."""
    value = os.environ.get(VARIABLE, "").strip()
    return Path(value) if value else None


def missing_data(*names: str) -> str | None:
    """Why the files `names` of the data folder are not there, or None when they all are."""
    folder = data_folder()
    if folder is None:
        return f"measured data not found: {VARIABLE} is not set"
    missing = [name for name in names if not (folder / name).is_file()]
    if missing:
        return f"{', '.join(missing)} not found in {folder}"
    return None


def skip_without_data(*names: str) -> pytest.MarkDecorator:
    """A mark that skips the test unless every file of `names` is in the data folder."""
    reason = missing_data(*names)
    return pytest.mark.skipif(reason is not None, reason=reason or "")


def data_files(*names: str) -> tuple[Path, ...]:
    """The paths of `names` in the data folder; skips the calling test when one is not there."""
    reason = missing_data(*names)
    if reason is not None:
        pytest.skip(reason)
    folder = data_folder()
    return tuple(folder / name for name in names)
