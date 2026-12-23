"""Shared pytest fixtures for lime_apt's test suite."""

import gc
import os
import sys
import traceback

import pytest

# PyOpenGL's platform for each Qt platform plugin that has an OpenGL context. PyOpenGL picks its
# own from the session ("EGLPlatform" in a Wayland session), but Qt's xcb plugin makes a GLX
# context, and a PyOpenGL call that looks up "the current context" (the shader tests'
# glVertexAttribPointer with array data) then finds none: 17 GL tests failed under
# QT_QPA_PLATFORM=xcb in a Wayland session (issue #57).
_PYOPENGL_PLATFORM_OF_QT = {"xcb": "glx", "wayland": "egl", "wayland-egl": "egl", "eglfs": "egl"}


def _set_pyopengl_platform() -> None:
    """Set `PYOPENGL_PLATFORM` to the one that fits the Qt platform plugin, unless it is set.

    Must run before anything imports `OpenGL`; a pytest hook that runs before test modules are
    collected. Needs the platform's name, which only a `QGuiApplication` knows, so it makes the
    test run's `QApplication` here (every test takes `QApplication.instance()` or makes one)."""
    if not sys.platform.startswith("linux") or "PYOPENGL_PLATFORM" in os.environ:
        return
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return
    app = QApplication.instance() or QApplication([])
    platform = _PYOPENGL_PLATFORM_OF_QT.get(app.platformName())
    if platform is not None:
        os.environ["PYOPENGL_PLATFORM"] = platform


def pytest_configure(config):
    _set_pyopengl_platform()
    config.addinivalue_line(
        "markers",
        "allow_hidden_leftovers(reason): the test may leave hidden top-level widgets alive; "
        "the reason is required (see the leftover guard below)",
    )


@pytest.fixture(scope="session", autouse=True)
def _qt_application_exists():
    """Make sure the run has a `QApplication` before the first test, if PySide6 can be imported.

    A test file that builds a widget without making the application itself (`test_no_opengl.py`)
    ran only because an earlier file in the same run had made one: run alone, Qt aborted the
    process (`QWidget: Must construct a QApplication before a QWidget`, exit code 0xC0000409, with
    no Python traceback; the message shows only with `QT_FORCE_STDERR_LOGGING=1`). Tests that need
    to run without one start a subprocess (`test_startup_errors.py`)."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        yield None
        return
    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _isolate_qsettings(tmp_path):
    """Redirect QSettings to a disposable ini file under this test's own tmp_path.

    `CollapsibleExplanation` (`lime_apt.app._explanation_common`) reads and writes settings for
    its shared expanded/collapsed state via `lime_apt.app._settings_common.make_settings`, and
    every view that has an explanatory text goes through it — without this, every test that
    constructs one of those views would read and write the real per-user settings store (the
    Windows registry, on this OS) instead of a throwaway one. This only works because
    `make_settings` uses the no-argument `QSettings()` constructor, which reads
    `QCoreApplication.organizationName()`/`applicationName()` and respects `setDefaultFormat`/
    `setPath` below; the two-argument `QSettings(organization, application)` form always uses
    `NativeFormat` and ignores both, so it would silently escape this fixture (see
    `_settings_common.py`'s docstring, and `tests/test_settings.py` which guards against a future
    settings user regressing to that form). It also gives the application the names `main()`
    gives it: without them `make_settings` hands out a throwaway store of the process, which
    would carry settings from one test to the next.
    """
    try:
        from lime_apt.app._settings_common import isolate_settings
    except ImportError:
        return
    isolate_settings(tmp_path)


@pytest.fixture(autouse=True)
def _isolate_log_file(tmp_path):
    """Redirect LIME's log folder (`lime_apt.app._log_file.log_directory`) to this test's own
    `tmp_path`, as `_isolate_qsettings` does with the settings: no test writes to, or opens, the
    user's real log, whether it configures logging itself or opens the folder from the menu.

    Set and set back by hand, not with `monkeypatch`: an autouse fixture that requests it sets
    `monkeypatch` up before the leftover guard below, so what a test patched with it (e.g. a
    function holding a view) would be undone only after the guard had looked -- six tests of
    `test_plot_export_gl.py` then failed for widgets left behind."""
    try:
        from lime_apt.app import _log_file
    except ImportError:
        yield
        return
    original = _log_file.log_directory
    _log_file.log_directory = lambda: tmp_path / "logs"
    try:
        yield
    finally:
        _log_file.log_directory = original


def _qt_application():
    """The running `QApplication`, or None (no GUI extra installed, or no Qt used so far)."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return None
    return QApplication.instance()


def _widget_count() -> int:
    from PySide6.QtWidgets import QApplication

    return len(QApplication.allWidgets())


def qt_state():
    """What the leftover guard compares before and after a test: the top-level widgets alive, and
    the running `QThread`s and active `QTimer`s found in the Qt object tree (every worker in
    `app/` is parented to its view or window, every 3D view's timer to its view), each by the
    address of its C++ object."""
    import shiboken6
    from PySide6.QtCore import QThread, QTimer
    from PySide6.QtWidgets import QApplication

    app = _qt_application()
    if app is None:
        return {}, {}, {}
    roots = [app, *(w for w in QApplication.topLevelWidgets() if shiboken6.isValid(w))]
    widgets = {shiboken6.getCppPointer(w)[0]: w for w in roots[1:]}
    threads, timers = {}, {}
    for root in roots:
        for thread in root.findChildren(QThread):
            if thread.isRunning():
                threads[shiboken6.getCppPointer(thread)[0]] = thread
        for timer in root.findChildren(QTimer):
            if timer.isActive():
                timers[shiboken6.getCppPointer(timer)[0]] = timer
    return widgets, threads, timers


def qt_leftovers(before, allow_hidden: bool = False) -> list[str]:
    """What appeared since `before` (a `qt_state()`) and is still there: top-level widgets,
    visible or hidden (hidden ones only unless `allow_hidden`), running threads, active timers --
    one description each, empty if nothing."""
    widgets, threads, timers = qt_state()
    old_widgets, old_threads, old_timers = before
    found = []
    for ptr, w in widgets.items():
        if ptr in old_widgets:
            continue
        if w.isVisible():
            found.append(f"visible top-level widget {type(w).__name__}")
        elif not allow_hidden:
            found.append(f"hidden top-level widget {type(w).__name__}")
    found += [f"running thread {type(t).__name__}" for ptr, t in threads.items() if ptr not in old_threads]
    found += [
        f"active timer {type(t).__name__} of {type(t.parent()).__name__ if t.parent() else 'no parent'}"
        for ptr, t in timers.items()
        if ptr not in old_timers
    ]
    return found


def _clear_failed_frames() -> None:
    """Drop the locals of a failed test's frames.

    A failed test's traceback stays referenced (pytest keeps it in `sys.last_traceback` /
    `sys.last_exc` for post-mortem debugging), and its frames hold the test's locals: the views'
    Python wrappers and, through them, pyqtgraph's parentless menus, which the leftover guard then
    reported as left behind on top of the real failure (issue #102). The report is written by now,
    so a failed test is collected like a passed one."""
    failed_tb = getattr(sys, "last_traceback", None)
    if failed_tb is not None:
        traceback.clear_frames(failed_tb)


def qt_unclosed_views(before) -> list[str]:
    """The top-level widgets that appeared since `before` (a `qt_state()`), are still alive and
    hold a LIME view or widget, or OpenGL content -- one description each. To be asked before a
    garbage collection, which would destroy those a reference cycle alone still holds."""
    from PySide6.QtOpenGLWidgets import QOpenGLWidget
    from PySide6.QtWidgets import QWidget

    found = []
    for ptr, top in qt_state()[0].items():
        if ptr in before[0]:
            continue
        for w in (top, *top.findChildren(QWidget)):
            if type(w).__module__.startswith("lime_apt.") or isinstance(w, QOpenGLWidget):
                inside = "" if w is top else f" with {type(w).__name__}"
                found.append(f"unclosed view {type(top).__name__}{inside}")
                break
    return found


@pytest.fixture(autouse=True)
def _no_qt_leftovers(request):
    """After every test: fail it if it left a LIME view or a widget with OpenGL content open
    (issue #135); then collect the test's garbage here, in the main thread, and fail the test if
    it left a top-level widget alive -- visible or hidden --, a running thread or an active timer
    behind (issues #42, #48).

    The views are looked for before the collection, which would destroy one a test did not delete
    but dropped into a reference cycle -- the destruction by garbage collection that can corrupt
    the heap. So that no automatic collection does the same unnoticed in the middle of the test,
    the collector is off while it runs, as it is in the app (`lime_apt.app.main`).

    Then `gc.collect()`, so what the test merely left unreachable -- e.g. the parentless context
    menus pyqtgraph creates for every plot -- is destroyed now, deterministically and in the
    main thread, instead of whenever and in whichever thread the next automatic collection
    happens to run, possibly in a later test or in a worker thread. It does not flush deferred
    deletions (`sendPostedEvents(None, DeferredDelete)`: that has corrupted the heap).

    A hidden top-level widget still alive after the collection is something the test still holds
    or that Qt holds for it (e.g. a widget handed to Qt with `deleteLater()` outside an event
    loop, or a lambda capturing a widget connected to its own child's signal: the connection, the child and the
    widget keep each other alive through Qt). A test whose leftover cannot be removed carries
    `@pytest.mark.allow_hidden_leftovers(reason="...")`; the reason is required. Visible windows,
    threads and timers are never allowed."""
    marker = request.node.get_closest_marker("allow_hidden_leftovers")
    allow_hidden = marker is not None
    if allow_hidden and not str(marker.kwargs.get("reason", "")).strip():
        pytest.fail(f"{request.node.nodeid}: allow_hidden_leftovers needs a reason=...", pytrace=False)
    # Without a QApplication yet, everything Qt the test leaves is its own (it made the app).
    had_app = _qt_application() is not None
    before = qt_state() if had_app else ({}, {}, {})
    widgets_before = _widget_count() if had_app else 0
    collecting = gc.isenabled()
    gc.disable()
    try:
        yield
        unclosed = []
        if _qt_application() is not None:
            _clear_failed_frames()
            unclosed = qt_unclosed_views(before)
    finally:
        if collecting:
            gc.enable()  # only now: the first allocation after it may collect
    if _qt_application() is None:
        return
    failed_tb = getattr(sys, "last_traceback", None)
    # A collection costs about 70 ms; only a test that built or dropped widgets needs one.
    if not had_app or failed_tb is not None or _widget_count() != widgets_before:
        gc.collect()
    found = unclosed + [
        text for text in qt_leftovers(before, allow_hidden=allow_hidden)
        # a widget still alive after the collection is named once, as the unclosed view it is
        if not (unclosed and "top-level widget" in text)
    ]
    if found:
        pytest.fail(f"{request.node.nodeid} left behind: " + "; ".join(found), pytrace=False)
