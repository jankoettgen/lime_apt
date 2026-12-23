"""Helpers shared by the GUI tests (see "Tests with widgets" in "Code conventions" of CONTRIBUTING.md)."""

from __future__ import annotations

import time

# How long a compositor gets, after the window is on screen, to send its first configure: some
# (COSMIC, measured) answer a new window with a size of their own, whatever it asked for, a few
# tens of milliseconds after it appeared.
_CONFIGURE_GRACE_S = 0.15
_STABLE_ITERATIONS = 5
_MAX_RESIZES = 5  # tries to get the size asked for before taking the nearest the window system gives


def show_at(widget, width: int, height: int, timeout: float = 5.0) -> None:
    """Show `widget` with the size `width` x `height` it asked for, and wait until it has it.

    A new top-level window is not always given the size it was resized to: a tiling or
    configuring compositor overrules it with its own at the window's first configure (COSMIC:
    1460 x 860 asked, 1112 x 526 got, measured), and a test that reads geometry after a few
    `processEvents()` then measures a window of another size, or one still being resized. Here the
    window is shown, waited for until it is on screen and has had `_CONFIGURE_GRACE_S` for that
    first configure, and resized again to what was asked until it has kept that size for a few
    event-loop passes. A window system that cannot give the exact size (X11 under fractional scaling
    rounds a width of 1000 to 1001) is asked five times, then the size it keeps is taken. Where
    nothing overrules the size (Windows, offscreen) this costs the grace time and changes nothing.
    The test's own limits stay as they are; this only makes the window the size the test says it
    has.

    A widget that is not a window just gets the size. A window that is still changing at
    `timeout` is left as it is."""
    from PySide6.QtCore import QSize
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    asked = QSize(width, height)
    widget.resize(asked)
    widget.show()
    if not widget.isWindow():
        app.processEvents()
        return
    QTest.qWaitForWindowExposed(widget, int(timeout * 1000))
    start = time.monotonic()
    attempts = 0
    stable = 0
    last = widget.size()
    while time.monotonic() - start < timeout:
        app.processEvents()
        size = widget.size()
        if size != asked and attempts < _MAX_RESIZES:
            attempts += 1
            widget.resize(asked)
            stable = 0
        elif size != last:
            stable = 0
        elif time.monotonic() - start > _CONFIGURE_GRACE_S:
            stable += 1
            if stable >= _STABLE_ITERATIONS:
                return  # the size it asked for, or the nearest the window system keeps (see above)
        last = size
        time.sleep(0.005)
    # Not given the size within the timeout (a screen smaller than the window, say): the test goes on
    # with what the window has, as it would have without this.


class WorkerGate:
    """Hold every `run` of a worker class while the gate is closed (issues #156, #157).

    `run` of `cls` is replaced for the test (`monkeypatch`): a run that starts while the gate is
    closed waits, on the worker's own thread, until `release()` (that run and every other one
    waiting) or `open()` (all, and the gate stays open). `held` counts the runs that waited, so a test
    can wait for the computation it started to be held before it changes something. Always `open()`
    the gate in the test's `finally`, before the view is closed: `_close_widget` waits for its
    threads."""

    def __init__(self, monkeypatch, cls, timeout: float = 60.0) -> None:
        import threading

        self.closed = False
        self.held = 0
        self._lock = threading.Lock()
        self._waiting: list = []
        original = cls.run
        gate = self

        def run(worker) -> None:
            event = None
            with gate._lock:
                if gate.closed:
                    event = threading.Event()
                    gate._waiting.append(event)
                    gate.held += 1
            if event is not None:
                event.wait(timeout)
            original(worker)

        monkeypatch.setattr(cls, "run", run)

    def release(self) -> None:
        """Let the runs waiting now go on; the gate stays closed for later runs."""
        with self._lock:
            waiting, self._waiting = self._waiting, []
        for event in waiting:
            event.set()

    def open(self) -> None:
        self.closed = False
        self.release()

    def wait_held(self, app, count: int, timeout: float = 10.0) -> None:
        """Process events until `count` runs in all have waited at the gate."""
        deadline = time.monotonic() + timeout
        while self.held < count:
            if time.monotonic() > deadline:
                raise AssertionError(f"{count} computation(s) expected at the gate, {self.held} came")
            app.processEvents()
            time.sleep(0.005)
