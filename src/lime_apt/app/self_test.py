"""`--self-test` (issue #60): does this installation of LIME work, without a user and without data?

Writes a small synthetic `.epos` and `.rrng` into a temporary folder, loads them into a main window
that is never shown (through the same loader as "File → Open"), sends every view of the dataset the
show event it would get when its tab is opened, waits until each has computed, then exports every
2D plot as PNG and CSV and every 3D plot as PNG into the same folder. It also checks that Carlito, the
export font where Calibri is missing (issue #61), is shipped and registered with Qt, and that every
tab icon (issue #92) loads. Progress goes to the log
(`_log_file`). The result is an exit code: 0 if every step worked and no view showed an error, 1
otherwise. The installer build runs it on the frozen program, where it catches what the freezing
left out (a plugin, a DLL, package data, the package metadata).

The 3D views need OpenGL >= 2 that PyOpenGL, through which pyqtgraph draws, can use in Qt's
context. The self-test checks that before them (`_opengl_problem`, the check of `_opengl.py`, which
the 3D views use too); without it, it fails. With
`--allow-no-gl` it skips the 3D views instead, with the line "3D views skipped: no OpenGL ≥ 2" in
the log, and everything else must still pass. Only the GitHub workflow sets that switch: its runner
has no graphics card, and Qt's software OpenGL (`QT_OPENGL=software`, `opengl32sw.dll`) does not
help, because PyOpenGL always calls Windows' own `opengl32.dll`, where Qt's context is not current.

No analysis here (see "Code conventions" in CONTRIBUTING.md): it only drives the views, as a user would.
The synthetic dataset has no physical meaning; it only has to give every view something to compute.
"""

from __future__ import annotations

import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Self

import numpy as np

# The tests replace `_opengl_problem` in this module by name (`tests/test_self_test.py`).
from lime_apt.app._opengl import opengl_problem as _opengl_problem

log = logging.getLogger("lime_apt.self_test")

SELF_TEST_FLAG = "--self-test"
ALLOW_NO_GL_FLAG = "--allow-no-gl"
NO_GL_SKIPPED = "3D views skipped: no OpenGL ≥ 2"

# Per step (loading, one view's computation): far above what the synthetic dataset needs (a few
# seconds at most), so only a hang ends the wait.
STEP_TIMEOUT_S = 120.0

_N_EVENTS = 60_000
_RADIUS_NM = 10.0
_LENGTH_NM = 60.0
_RRNG = """[Ions]
Number=2
Ion1=Al
Ion2=Ni
[Ranges]
Number=4
Range1=13.3000 13.7000 Vol:0.01661 Al:1 Color:33A02C
Range2=26.7000 27.3000 Vol:0.01661 Al:1 Color:33A02C
Range3=28.7000 29.3000 Vol:0.01094 Ni:1 Color:1F78B4
Range4=57.6000 58.4000 Vol:0.01094 Ni:1 Color:1F78B4
"""


def write_synthetic_dataset(directory: Path, seed: int = 0) -> tuple[Path, Path]:
    """Write `self_test.epos` and `self_test.rrng` into `directory`; returns their paths.

    A cylinder of `_RADIUS_NM` and `_LENGTH_NM` (about 8 ions per nm^3, enough for the default
    voxels of the 3D views), Al in the lower half and Ni in the upper, each at its 1+ and 2+ peak,
    plus 10 % uniform background. Events are mostly single in the lower half and mostly multiple
    in the upper, so the local PME crosses the interface view's default threshold in the middle
    and a plane can be fitted. `ipp` and `pslep` on the first ion of each event only (CONTRIBUTING.md, "Code conventions")."""
    from lime_apt.io.epos import EPOS_DTYPE

    rng = np.random.default_rng(seed)
    event_z = np.sort(rng.uniform(0.0, _LENGTH_NM, _N_EVENTS))
    upper = event_z > _LENGTH_NM / 2
    mult = np.where(
        upper,
        rng.choice([1, 2, 3], size=_N_EVENTS, p=[0.1, 0.4, 0.5]),
        rng.choice([1, 2, 3], size=_N_EVENTS, p=[0.8, 0.15, 0.05]),
    ).astype(np.uint32)
    n = int(mult.sum())
    records = np.zeros(n, dtype=EPOS_DTYPE)
    z = np.repeat(event_z, mult) + rng.normal(0.0, 0.2, n)
    radius = _RADIUS_NM * np.sqrt(rng.uniform(0.0, 1.0, n))
    angle = rng.uniform(0.0, 2 * np.pi, n)
    records["x"] = radius * np.cos(angle)
    records["y"] = radius * np.sin(angle)
    records["z"] = z
    nickel = rng.uniform(0.0, 1.0, n) < np.clip((z - 0.4 * _LENGTH_NM) / (0.2 * _LENGTH_NM), 0.02, 0.98)
    mass = np.where(nickel, 58.0, 27.0)
    charge = rng.choice([1.0, 2.0], size=n, p=[0.7, 0.3])
    m_n = mass / charge + rng.normal(0.0, 0.05, n)
    background = rng.uniform(0.0, 1.0, n) < 0.1
    m_n[background] = rng.uniform(1.0, 80.0, int(background.sum()))
    records["m_n"] = m_n
    v_dc = np.linspace(3000.0, 6000.0, n)
    records["v_dc"] = v_dc
    records["v_pulse"] = 0.2 * v_dc
    records["tof"] = 400.0 * np.sqrt(np.clip(m_n, 0.5, None) / 27.0)
    det_radius = 35.0 * np.sqrt(rng.uniform(0.0, 1.0, n))
    det_angle = rng.uniform(0.0, 2 * np.pi, n)
    records["det_x"] = det_radius * np.cos(det_angle)
    records["det_y"] = det_radius * np.sin(det_angle)
    first = np.concatenate(([0], np.cumsum(mult, dtype=np.int64)[:-1]))
    records["pslep"][first] = rng.integers(1, 1000, size=_N_EVENTS)
    records["ipp"][first] = mult
    epos_path = directory / "self_test.epos"
    rrng_path = directory / "self_test.rrng"
    records.tofile(epos_path)
    rrng_path.write_text(_RRNG, encoding="utf-8")
    return epos_path, rrng_path


class _Failures:
    """Collects what went wrong: failed steps, error records in the log, unhandled exceptions
    (also those raised in a Qt slot, which PySide hands to `sys.excepthook`)."""

    def __init__(self) -> None:
        self.messages: list[str] = []
        failures = self

        class _Handler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.name != log.name:  # the self-test's own errors are added directly
                    failures.messages.append(f"logged {record.levelname}: {record.getMessage()}")

        self._handler = _Handler(level=logging.ERROR)

    def add(self, message: str) -> None:
        log.error("%s", message)
        self.messages.append(message)

    def __enter__(self) -> Self:
        logging.getLogger().addHandler(self._handler)
        self._previous_hook = sys.excepthook

        def hook(kind, value, traceback):
            self.messages.append(f"unhandled {kind.__name__}: {value}")
            self._previous_hook(kind, value, traceback)

        sys.excepthook = hook
        return self

    def __exit__(self, *exc) -> None:
        sys.excepthook = self._previous_hook
        logging.getLogger().removeHandler(self._handler)


def _pump_until(app, done, seconds: float = STEP_TIMEOUT_S) -> bool:
    """Process events until `done()` holds; False after `seconds`."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        if done():
            return True
        time.sleep(0.005)
    return False


def _pump_until_idle(app, seconds: float = STEP_TIMEOUT_S) -> bool:
    """Process events until no `BusyThread` has run for 0.2 s (a computation a view starts from a
    finished one, or from a short timer, counts as part of the same step); False after `seconds`."""
    from lime_apt.app._busy import busy_count

    quiet_since = [None]

    def idle() -> bool:
        if busy_count() != 0:
            quiet_since[0] = None
            return False
        now = time.monotonic()
        if quiet_since[0] is None:
            quiet_since[0] = now
        return now - quiet_since[0] >= 0.2

    return _pump_until(app, idle, seconds)


def _shown_errors(view) -> list[str]:
    from lime_apt.app._error_common import ErrorBanner

    return [b.text() for b in view.findChildren(ErrorBanner) if b.isVisibleTo(view)]


def _export(view, directory: Path, failures: _Failures) -> int:
    """Export every plot `view` registered: PNG, and CSV for a 2D plot. Returns the files written."""
    from lime_apt.app._plot_data import CSV, export_data
    from lime_apt.app._plot_export import (
        PNG,
        ExportSettings,
        exportable_plots,
        render_plot,
    )

    written = 0
    for number, entry in enumerate(exportable_plots(view)):
        stem = directory / f"{type(view).__name__}_{number}"
        if not entry.widget.isVisible():  # e.g. in a collapsed section
            log.info("not exported, not shown: %s '%s'", type(view).__name__, entry.title)
            continue
        try:
            rendered = render_plot(entry, ExportSettings(fmt=PNG, dpi=100))
            if not rendered.data.startswith(b"\x89PNG"):
                raise RuntimeError("the result is not a PNG")
            stem.with_suffix(".png").write_bytes(rendered.data)
            log.info("exported PNG %s (%d x %d px)", stem.with_suffix(".png").name, *(rendered.pixels or (0, 0)))
            written += 1
            if entry.has_data:
                path = export_data(entry, stem.with_suffix(".csv"), CSV)
                if path.stat().st_size == 0:
                    raise RuntimeError("the CSV is empty")
                log.info("exported CSV %s", path.name)
                written += 1
        except Exception as exc:  # noqa: BLE001 - every failure is reported, the test goes on
            failures.add(f"export of {type(view).__name__} '{entry.title}' failed: {exc!r}")
    return written


def _is_3d(view) -> bool:
    import pyqtgraph.opengl as gl

    return bool(view.findChildren(gl.GLViewWidget))


def _close(window) -> None:
    """Delete the main window through Qt, after its workers are done (as `tests/test_app.py`'s
    `_close_widget`; deleting a running `QThread` aborts the process)."""
    import gc

    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent, QThread
    from PySide6.QtWidgets import QApplication

    if window is None or not shiboken6.isValid(window):
        return
    for thread in window.findChildren(QThread):
        if thread.isRunning():
            thread.wait(int(STEP_TIMEOUT_S * 1000))
    QApplication.processEvents()
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    QApplication.processEvents()
    gc.collect()


def run_self_test(directory: Path | None = None, allow_no_gl: bool = False) -> int:
    """Run the self-test (module docstring) in `directory` (a new temporary folder if None, removed
    afterwards if everything passed). Needs a `QApplication`. `allow_no_gl`: skip the 3D views
    without usable OpenGL instead of failing. Returns the exit code: 0 passed, 1 failed."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QShowEvent
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._fonts import (
        FALLBACK_EXPORT_FONT,
        export_font_family,
        register_fonts,
    )
    from lime_apt.app._plot_export import lime_commit, lime_version
    from lime_apt.app._tab_icons import check_icons, icon_stems
    from lime_apt.app.main_window import MainWindow

    app = QApplication.instance()
    started = time.monotonic()
    temporary = directory is None
    if temporary:
        directory = Path(tempfile.mkdtemp(prefix="lime-self-test-"))
    directory.mkdir(parents=True, exist_ok=True)
    window = None
    with _Failures() as failures:
        version, commit = lime_version(), lime_commit()
        log.info("Self-test of LIME %s (%s) in %s", version, commit, directory)
        if version == "unknown":
            failures.add("the version is unknown (package metadata missing)")
        # `main` registered the shipped fonts at start; this returns what it registered.
        if FALLBACK_EXPORT_FONT in register_fonts():
            log.info("font %s registered; exports use %s", FALLBACK_EXPORT_FONT, export_font_family("Calibri"))
        else:
            failures.add(f"the font {FALLBACK_EXPORT_FONT} is not registered (resources/fonts missing or unreadable)")
        icon_problems = check_icons()
        for problem in icon_problems:
            failures.add(problem)
        if not icon_problems:
            log.info("%d tab icons loaded", len(icon_stems()))
        try:
            epos_path, rrng_path = write_synthetic_dataset(directory)
            window = MainWindow()
            # A plot is exported only while it is shown, a 3D one only with an OpenGL context: the
            # window is shown, but not on the screen.
            window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
            window.show()
            window._start_load(epos_path, rrng_path)
            # "Open" is enabled again once the loader has finished, after its result was handled.
            if not _pump_until(app, window._open_action.isEnabled):
                failures.add("loading the synthetic dataset did not finish")
            elif not window._datasets:
                failures.add(f"loading the synthetic dataset failed: {window.statusBar().currentMessage()}")
            else:
                dataset = window._datasets[0]
                log.info("loaded %d ions in %d events", dataset.n_ions, dataset.n_events)
                tabs = window._view_area.currentWidget()
                exported = 0
                gl_problem = _opengl_problem()
                if gl_problem is not None:
                    if allow_no_gl:
                        log.warning("%s (%s)", NO_GL_SKIPPED, gl_problem)
                    else:
                        failures.add(f"no OpenGL ≥ 2 for the 3D views ({gl_problem})")
                for i in range(tabs.count()):
                    view = tabs.widget(i)
                    name = type(view).__name__
                    if gl_problem is not None and _is_3d(view):
                        log.info("view %s: not shown, no OpenGL", name)
                        continue
                    tabs.setCurrentIndex(i)
                    QApplication.sendEvent(view, QShowEvent())
                    if not _pump_until_idle(app):
                        failures.add(f"view {name}: the computation did not finish")
                        continue
                    errors = _shown_errors(view)
                    if errors:
                        failures.add(f"view {name}: shows an error: {'; '.join(errors)}")
                        continue
                    log.info("view %s: ok", name)
                    exported += _export(view, directory, failures)
                if exported == 0:
                    failures.add("nothing was exported")
        except Exception as exc:
            log.exception("self-test aborted")
            failures.add(f"self-test aborted: {exc!r}")
        finally:
            try:
                _close(window)
            except Exception as exc:  # noqa: BLE001
                failures.add(f"closing the main window failed: {exc!r}")
        messages = list(failures.messages)
    seconds = time.monotonic() - started
    if messages:
        log.error("Self-test FAILED after %.1f s (%d problems); files kept in %s", seconds, len(messages), directory)
        for message in messages:
            log.error("  %s", message)
        return 1
    log.info("Self-test passed in %.1f s", seconds)
    if temporary:
        shutil.rmtree(directory, ignore_errors=True)
    return 0
