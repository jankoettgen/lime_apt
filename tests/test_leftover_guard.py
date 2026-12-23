"""The leftover guard in conftest.py (issues #42, #48) must fail a test that leaves a window --
visible or hidden --, an active timer or a running thread behind, name what it left, and let a
clean test pass. A hidden leftover is allowed only with `allow_hidden_leftovers(reason=...)`, and
the marker without a reason fails. Run in a pytest session of its own (`pytester`) with this
directory's real conftest.py."""

from pathlib import Path

import pytest

pytest.importorskip("PySide6")

pytest_plugins = ["pytester"]

DIRTY_TESTS = '''
import threading

import pytest
from PySide6.QtCore import QThread, QTimer
from PySide6.QtWidgets import QApplication, QLabel

KEPT = []
RELEASE = threading.Event()


class _Waiting(QThread):
    def run(self):
        RELEASE.wait(30)


def _app():
    return QApplication.instance() or QApplication([])


def test_leaves_a_window_open():
    _app()
    label = QLabel("left open")
    label.show()
    KEPT.append(label)


def test_leaves_a_timer_running():
    timer = QTimer(_app())
    timer.start(60_000)
    KEPT.append(timer)


def test_leaves_a_thread_running():
    thread = _Waiting(_app())
    thread.start()
    KEPT.append(thread)


def test_leaves_a_hidden_widget_alive():
    _app()
    KEPT.append(QLabel("never shown, still held"))


@pytest.mark.allow_hidden_leftovers(reason="the test needs it for the next one")
def test_may_leave_a_hidden_widget_with_a_reason():
    _app()
    KEPT.append(QLabel("allowed"))


@pytest.mark.allow_hidden_leftovers
def test_the_marker_needs_a_reason():
    _app()


def test_cleans_up():
    _app()
    label = QLabel("closed again")
    label.show()
    label.close()


def test_a_hidden_widget_it_drops_is_no_leftover():
    _app()
    label = QLabel("dropped")
    label.setText("still dropped")


def teardown_module():
    RELEASE.set()
    for obj in KEPT:
        if isinstance(obj, QThread):
            obj.wait()
'''


def test_the_leftover_guard_fails_a_test_that_leaves_a_window_a_timer_or_a_thread(pytester):
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(test_dirty=DIRTY_TESTS)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "no:randomly")
    result.assert_outcomes(passed=7, errors=5)  # the marker without a reason fails at setup: not run
    result.stdout.fnmatch_lines_random(
        [
            "*test_leaves_a_window_open left behind: visible top-level widget QLabel*",
            "*test_leaves_a_timer_running left behind: active timer QTimer of QApplication*",
            "*test_leaves_a_thread_running left behind: running thread _Waiting*",
            "*test_leaves_a_hidden_widget_alive left behind: hidden top-level widget QLabel*",
            "*test_the_marker_needs_a_reason: allow_hidden_leftovers needs a reason=...*",
        ]
    )
    out = result.stdout.str()
    for clean in ("test_cleans_up", "test_a_hidden_widget_it_drops_is_no_leftover", "test_may_leave_a_hidden_widget_with_a_reason"):
        assert f"{clean} left behind" not in out, clean


FAILING_TESTS = '''
from PySide6.QtWidgets import QApplication, QLabel

KEPT = []


def _app():
    return QApplication.instance() or QApplication([])


def test_fails_holding_a_hidden_widget_in_a_local():
    _app()
    label = QLabel("only the failed frame holds me")
    assert label is None, "a real failure"


def test_fails_and_keeps_a_hidden_widget_alive():
    _app()
    KEPT.append(QLabel("held by the module"))
    assert False, "another real failure"
'''


def test_a_failed_test_is_not_charged_with_what_only_its_traceback_holds(pytester):
    """Issue #102: pytest keeps a failed test's traceback (`sys.last_traceback`), whose frames hold
    the test's locals -- a view's Python wrappers and with them pyqtgraph's parentless menus --, and
    the guard reported those as left behind on top of the real failure. It drops the frames' locals
    first; what the test keeps alive otherwise is still reported."""
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(test_failing=FAILING_TESTS)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "no:randomly")
    result.assert_outcomes(failed=2, errors=1)
    out = result.stdout.str()
    assert "test_fails_holding_a_hidden_widget_in_a_local left behind" not in out
    result.stdout.fnmatch_lines(["*test_fails_and_keeps_a_hidden_widget_alive left behind: hidden top-level widget QLabel*"])


UNCLOSED_VIEWS = '''
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget

from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.app.interface_view import InterfaceView


def _app():
    return QApplication.instance() or QApplication([])


def _cycle(widget):
    widget.held_by_a_cycle = widget  # only garbage collection can destroy it now


def test_leaves_a_view_open():
    _app()
    _cycle(InterfaceView())


def test_leaves_a_lime_widget_to_the_garbage_collector():
    _app()
    _cycle(ErrorBanner())


def test_leaves_an_opengl_widget_to_the_garbage_collector():
    _app()
    container = QWidget()
    QVBoxLayout(container).addWidget(QOpenGLWidget())
    _cycle(container)


def test_deletes_its_view():
    _app()
    view = InterfaceView()
    try:
        pass
    finally:
        view.close()
        view.deleteLater()
        QCoreApplication.sendPostedEvents(view, QEvent.Type.DeferredDelete)


def test_drops_a_lime_widget_nothing_else_holds():
    _app()
    DoubleSpinBox()


def test_a_plain_widget_in_a_cycle_is_collected_as_before():
    _app()
    _cycle(QLabel("no view"))
'''


def test_a_view_left_to_the_garbage_collector_fails_its_test(pytester):
    """Issue #135: the guard collected first and so destroyed a view a test had not deleted by
    garbage collection itself, and the test passed. A LIME view or a widget with OpenGL content
    that only the collector can still destroy is reported before the collection."""
    pytester.makeconftest(Path(__file__).with_name("conftest.py").read_text(encoding="utf-8"))
    pytester.makepyfile(test_views=UNCLOSED_VIEWS)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider", "-p", "no:randomly")
    result.assert_outcomes(passed=6, errors=3)
    result.stdout.fnmatch_lines_random(
        [
            "*test_leaves_a_view_open left behind: unclosed view InterfaceView*",
            "*test_leaves_a_lime_widget_to_the_garbage_collector left behind: unclosed view ErrorBanner*",
            "*test_leaves_an_opengl_widget_to_the_garbage_collector left behind: unclosed view QWidget with QOpenGLWidget*",
        ]
    )
