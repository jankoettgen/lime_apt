"""The test workflow (`.github/workflows/tests.yml`, issue #146): ruff and the test suite, on Linux
under a virtual X server with Mesa's software OpenGL, and without measured data.

On every push and pull request in the public repository; in any other one (the development
repository, a fork) only when started by hand, so that the same file can lie in both. The workflow
runs only on GitHub; these tests read its text. A change to it is checked with
`uvx --from actionlint-py actionlint` (packaging/README.md).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / ".github" / "workflows" / "tests.yml").read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)
INSTALLER = (ROOT / ".github" / "workflows" / "installer.yml").read_text(encoding="utf-8")
# Qt 6's xcb platform plugin and what it loads, the virtual X server, Mesa's software OpenGL.
PACKAGES = {
    "xvfb",
    "libxcb-cursor0",
    "libxcb-icccm4",
    "libxcb-image0",
    "libxcb-keysyms1",
    "libxcb-randr0",
    "libxcb-render-util0",
    "libxcb-shape0",
    "libxcb-xinerama0",
    "libxcb-xkb1",
    "libxkbcommon-x11-0",
    "libgl1-mesa-dri",
    "libegl1",
}


def _job() -> dict:
    (job,) = WORKFLOW["jobs"].values()
    return job


def _runs() -> list[str]:
    return [" ".join(step["run"].split()) for step in _job()["steps"] if "run" in step]


def test_it_runs_on_push_and_pull_request_only_in_the_public_repository():
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))  # YAML 1.1 reads a bare `on` as true
    assert set(triggers) == {"push", "pull_request", "workflow_dispatch"}
    assert _job()["if"] == "github.event_name == 'workflow_dispatch' || github.repository == 'jankoettgen/lime_apt'"
    assert WORKFLOW["permissions"] == {"contents": "read"}


def test_it_runs_on_linux_under_xvfb_with_software_opengl_and_no_measured_data():
    job = _job()
    assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] == 90
    assert job["env"]["QT_QPA_PLATFORM"] == "xcb"
    assert job["env"]["LIBGL_ALWAYS_SOFTWARE"] == "1"
    assert "APT_TEST_DATA" not in str(WORKFLOW)  # neither set nor used (comments aside)
    (install,) = [run for run in _runs() if "apt-get install" in run]
    assert PACKAGES <= set(install.split())


def test_the_python_version_is_the_patch_version_of_the_development_machine():
    """`.python-version` names the minor version only; the workflow pins the patch version the
    development machine runs, so that a difference between patch versions does not show up as a
    failure in one place only."""
    pinned = _job()["env"]["UV_PYTHON"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", pinned)
    assert pinned.startswith((ROOT / ".python-version").read_text(encoding="utf-8").strip() + ".")
    assert f"uv python install {pinned}" in _runs()


def test_it_checks_with_ruff_and_runs_the_suite_without_the_slow_tests_on_a_full_hd_screen():
    runs = _runs()
    assert "uv sync --locked --extra gui" in runs
    assert "uv run python -m ruff check ." in runs
    assert 'xvfb-run -a -s "-screen 0 1920x1080x24" uv run python -m pytest -m "not slow" -rs' in runs


def test_it_uses_the_actions_of_the_installer_workflow():
    used = set(re.findall(r"uses:\s*(\S+)", TEXT))
    assert used == {"actions/checkout@v7", re.search(r"uses:\s*(astral-sh/setup-uv@\S+)", INSTALLER).group(1)}
