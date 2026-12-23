"""Version and commit in the frozen Windows program (issue #60).

The frozen program carries the package metadata (`copy_metadata` in `packaging/lime.spec`) for the
version, and has no git: the build writes the commit into a file that `lime_commit()` reads first.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytest.importorskip("PySide6")


def test_lime_version_is_the_project_version():
    """The version shown in the title, About and exports is the one in pyproject.toml (the frozen
    build carries the package metadata for it, `packaging/lime.spec`)."""
    from lime_apt.app._plot_export import lime_version

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
    assert lime_version() == project["project"]["version"]


def test_lime_commit_falls_back_to_the_commit_file_written_at_build_time(tmp_path, monkeypatch):
    """A frozen program has no git: the build writes the commit into a file next to the module,
    which `lime_commit()` reads instead."""
    import subprocess

    from lime_apt import build_info

    def no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    commit_file = tmp_path / "commit.txt"
    commit_file.write_text("0123456789ab+dirty\n", encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", no_git)
    monkeypatch.setattr(build_info, "BUILD_COMMIT_FILE", commit_file)
    build_info.lime_commit.cache_clear()
    try:
        assert build_info.lime_commit() == "0123456789ab+dirty"
    finally:
        build_info.lime_commit.cache_clear()


def test_lime_commit_is_unknown_without_git_and_without_a_commit_file(tmp_path, monkeypatch):
    import subprocess

    from lime_apt import build_info

    def no_git(*_args, **_kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    monkeypatch.setattr(build_info, "BUILD_COMMIT_FILE", tmp_path / "missing.txt")
    build_info.lime_commit.cache_clear()
    try:
        assert build_info.lime_commit() == "unknown"
    finally:
        build_info.lime_commit.cache_clear()


def test_the_commit_file_is_where_the_build_puts_it_and_the_module_needs_no_qt():
    """`lime.spec` puts the file into `lime_apt/app` (the module moved out of `app/_plot_export.py`
    for issue #139); `build_info` imports no Qt, so a start that failed before Qt and the session
    file can record the commit, and the exports use the same functions."""
    import subprocess
    import sys

    from lime_apt import build_info
    from lime_apt.app import _plot_export

    assert build_info.BUILD_COMMIT_FILE.parent.name == "app"
    assert build_info.BUILD_COMMIT_FILE.parent.parent == Path(build_info.__file__).resolve().parent
    spec = (Path(__file__).parents[1] / "packaging" / "lime.spec").read_text(encoding="utf-8")
    assert '(str(commit_file), "lime_apt/app")' in spec
    assert _plot_export.lime_commit is build_info.lime_commit and _plot_export.lime_version is build_info.lime_version
    code = "import sys, lime_apt.build_info as b; b.lime_commit(); print(any(m.startswith('PySide6') for m in sys.modules))"
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, check=False)
    assert completed.stdout.strip() == "False", completed.stdout + completed.stderr
