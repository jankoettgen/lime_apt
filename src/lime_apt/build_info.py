"""The LIME version and commit that exports, logs and the About dialog record.

No Qt here: the log of a start that failed before Qt could load (`app/_startup_errors.py`) and the
session file of the meta analysis (`io/compare_session.py`) record them too.
"""

from __future__ import annotations

import subprocess
from functools import lru_cache
from importlib import metadata as importlib_metadata
from pathlib import Path


@lru_cache(maxsize=1)
def lime_version() -> str:
    try:
        return importlib_metadata.version("lime-apt")
    except importlib_metadata.PackageNotFoundError:
        return "unknown"


# Written by the frozen build (`packaging/lime.spec`, into `lime_apt/app`), which has no git at run
# time; absent in a source checkout or an installed wheel.
BUILD_COMMIT_FILE = Path(__file__).resolve().parent / "app" / "_build_commit.txt"


@lru_cache(maxsize=1)
def lime_commit() -> str:
    """The commit a frozen build recorded in `BUILD_COMMIT_FILE`, else the git commit of the
    source this runs from (`+dirty` with uncommitted changes), else "unknown".

    The build's file comes first: the frozen program has no git of its own, and asking a git
    found on the PATH would open a console window from the windowed program, or report the
    commit of whatever checkout the program happens to lie in."""
    return _build_commit() or _git_commit() or "unknown"


def _git_commit() -> str | None:
    here = Path(__file__).resolve().parent
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=here, capture_output=True, text=True, timeout=5, check=False
        )
        if commit.returncode != 0:
            return None
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=here, capture_output=True, text=True, timeout=5, check=False
        )
        dirty = status.returncode == 0 and status.stdout.strip() != ""
        return commit.stdout.strip() + ("+dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return None


def _build_commit() -> str | None:
    try:
        return BUILD_COMMIT_FILE.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None
