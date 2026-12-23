"""The self-test (`--self-test`, issue #60).

`--self-test` loads a small synthetic dataset, builds every view in a main window shown off the
screen, lets each compute once, exports PNG and CSV into a temporary folder and ends with exit code
0, or non-zero if anything failed. It is what the installer build runs on the frozen program.

Here it runs in a child process through `main()`: the main window is shown there (a plot is only
exported while shown), which is avoided inside the test process, and the exit
code is the real one. The child redirects the log folder as `conftest.py` does; the self-test uses
temporary settings of its own.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")

# Run in the child: redirect the log folder (argv[1]); argv[2] "break" breaks the multiplicity
# computation, "nogl" makes the OpenGL check find nothing usable, "nofont" leaves the shipped fonts
# out (an empty font folder), "noicons" the tab icons; the remaining arguments go to
# `main(["...", "--self-test", ...])`.
_CHILD = """
import sys
from pathlib import Path

from lime_apt.app import _log_file

_log_file.log_directory = lambda: Path(sys.argv[1])
if sys.argv[2] == "break":
    from lime_apt.app import multiplicity_view

    def broken(*_args, **_kwargs):
        raise RuntimeError("injected failure")

    for name in ("multiplicity_statistics", "multiplicity_statistics_reranged", "multiplicity_statistics_ranged_only"):
        setattr(multiplicity_view, name, broken)
if sys.argv[2] == "nogl":
    from lime_apt.app import self_test

    self_test._opengl_problem = lambda: "simulated: no OpenGL"
if sys.argv[2] == "nofont":
    from lime_apt.app import _fonts

    _fonts.FONTS_DIR = Path(sys.argv[1]).parent / "no_fonts"
if sys.argv[2] == "noicons":
    from lime_apt.app import _tab_icons

    _tab_icons.icon_directory = lambda: Path(sys.argv[1]).parent / "no_icons"
from lime_apt.app.main import main

main(["lime-apt-gui", "--self-test", *sys.argv[3:]])
"""


_VIEWS_2D = (
    "MassSpectrumView", "MultiplicityView", "PulseStatisticsView", "CompositionView", "CoevaporationView",
    "SuccessionView", "FieldView", "SaxeyView", "CorrelationsView", "DeadTimeView", "PairCorrelationView",
)
_VIEWS_3D = ("InterfaceView", "PmeVolumeView")


def _run_self_test(tmp_path, mode: str, *args: str) -> tuple[int, str]:
    logs = tmp_path / "logs"
    env = {k: v for k, v in os.environ.items() if k != "QT_QPA_PLATFORM"}
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD, str(logs), mode, *args],
        capture_output=True, text=True, timeout=600, env=env, check=False
    )
    log = "\n".join(p.read_text(encoding="utf-8") for p in sorted(logs.glob("lime-apt.log*")))
    return completed.returncode, log + "\n--- stderr ---\n" + completed.stderr


def test_self_test_switch_runs_the_self_test_and_exits_with_zero(tmp_path):
    code, log = _run_self_test(tmp_path, "normal")
    assert code == 0, log
    assert "Self-test passed" in log
    # Every view of a dataset was computed; 2D plots went out as PNG and CSV, 3D ones as PNG.
    for view in (*_VIEWS_2D, *_VIEWS_3D):
        assert f"view {view}: ok" in log, log
    assert "exported PNG MultiplicityView_0.png" in log and "exported CSV MultiplicityView_0.csv" in log, log
    assert "exported PNG PmeVolumeView_0.png" in log, log
    assert "3D views skipped" not in log, log
    assert "font Carlito registered; exports use " in log, log
    assert "14 tab icons loaded" in log, log  # 13 tabs and the meta analysis entry (issue #114)


def test_without_usable_opengl_the_self_test_fails(tmp_path):
    """Without OpenGL >= 2 that PyOpenGL can use, the 3D views cannot draw: by default (a local
    build, an installation) that is a failure, named as such."""
    code, log = _run_self_test(tmp_path, "nogl")
    assert code == 1, log
    assert "no OpenGL ≥ 2 for the 3D views (simulated: no OpenGL)" in log, log
    assert "Self-test passed" not in log


def test_allow_no_gl_skips_the_3d_views_and_checks_everything_else(tmp_path):
    """`--allow-no-gl` (only the GitHub workflow sets it; its runner has no graphics card) skips the
    3D views with a clear line and still requires every other view to pass."""
    code, log = _run_self_test(tmp_path, "nogl", "--allow-no-gl")
    assert code == 0, log
    assert "3D views skipped: no OpenGL ≥ 2 (simulated: no OpenGL)" in log, log
    for view in _VIEWS_2D:
        assert f"view {view}: ok" in log, log
    for view in _VIEWS_3D:
        assert f"view {view}: ok" not in log and f"{view}_0.png" not in log, log
    assert "Self-test passed" in log


def test_allow_no_gl_still_fails_when_a_2d_view_fails(tmp_path):
    code, log = _run_self_test(tmp_path, "break", "--allow-no-gl")
    assert code == 1, log
    assert "view MultiplicityView: shows an error" in log, log


def test_self_test_fails_with_non_zero_when_a_view_fails(tmp_path):
    """A computation that fails in a view (its error banner) makes the self-test fail; it must not
    report success for a program that would show an error to the user."""
    code, log = _run_self_test(tmp_path, "break")
    assert code == 1, log
    assert "view MultiplicityView: shows an error" in log and "injected failure" in log, log
    assert "Self-test passed" not in log


def test_the_self_test_fails_when_carlito_is_not_shipped(tmp_path):
    """Issue #61: Carlito, the export font where Calibri is missing, must be in the program (in
    the frozen one through `packaging/lime.spec`) and registered with Qt."""
    code, log = _run_self_test(tmp_path, "nofont")
    assert code == 1, log
    assert "the font Carlito is not registered" in log, log
    assert "Self-test passed" not in log


def test_the_self_test_fails_when_the_tab_icons_are_not_shipped(tmp_path):
    """Issue #92: the SVG icons of the tabs must be in the program (in the frozen one through
    `packaging/lime.spec`); the self-test names each one it cannot load."""
    code, log = _run_self_test(tmp_path, "noicons")
    assert code == 1, log
    assert "tab icon saxey.svg of SaxeyView is missing" in log, log
    assert "Self-test passed" not in log
