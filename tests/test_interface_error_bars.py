"""Error bars of the interface view's proxigram after a change of the field (issue #81).

`_show_no_plane_proxigram` cleared the proxigram's `pg.ErrorBarItem` with empty `x`/`y` only;
`ErrorBarItem.setData` merges, so the 80 `top`/`bottom` values of the last result stayed and every
paint raised `ValueError: operands could not be broadcast together with shapes (0,) (80,)` (reported
by Qt as "Error calling Python override of QGraphicsObject::boundingRect()").

The tests collect what pyqtgraph reports while painting (Python exceptions that Qt hands to
`sys.excepthook`, unraisable ones, Qt messages) and demand none, with painting forced by `grab()`.
"""

import sys
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class _PaintErrors:
    """Everything reported while the context is active: exceptions, unraisable ones, Qt messages."""

    def __enter__(self):
        from PySide6.QtCore import qInstallMessageHandler

        self.reports: list[str] = []
        self._excepthook, self._unraisablehook = sys.excepthook, sys.unraisablehook
        sys.excepthook = lambda kind, value, tb: self.reports.append(f"{kind.__name__}: {value}")
        sys.unraisablehook = lambda args: self.reports.append(f"unraisable {args.exc_type.__name__}: {args.exc_value}")
        self._previous = qInstallMessageHandler(lambda mode, context, message: self.reports.append(message))
        return self

    def __exit__(self, *exc):
        from PySide6.QtCore import qInstallMessageHandler

        qInstallMessageHandler(self._previous)
        sys.excepthook, sys.unraisablehook = self._excepthook, self._unraisablehook


def _settle(app, view, timeout=30.0):
    """Process events until no computation runs; the item is painted on the way."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        worker = view._worker
        if (worker is None or not worker.isRunning()) and getattr(view, "_running_method", None) is None:
            app.processEvents()
            return
        time.sleep(0.005)
    raise AssertionError("timed out waiting for the computation")


def _paint(view) -> None:
    """Force the proxigram to paint (the bounding rect and `paint` of its items run)."""
    view._side_widget.grab()


def _assert_consistent(view) -> None:
    """x, y and the error values of the error bars always have one length."""
    opts = view._proxigram_errorbars.opts
    lengths = {
        name: np.size(opts[name])
        for name in ("x", "y", "top", "bottom", "height")
        if opts.get(name) is not None
    }
    assert len(set(lengths.values())) == 1, f"error bar arrays differ in length: {lengths}"


from test_volume_view_cancel import _wait


def _make_view():
    from test_volume_view_cancel import _make_view

    return _make_view("interface")


def test_changing_the_field_leaves_no_paint_error(tmp_path):
    """Every field of the combo, one after the other, with a proxigram on display, after a cancel
    and after "Reset to defaults": nothing is reported while painting."""
    app = _app()
    from test_app import _close_widget
    from test_volume_view_cancel import _plane_dataset

    view = _make_view()
    try:
        with _PaintErrors() as errors:
            view.set_dataset(_plane_dataset(tmp_path))
            _wait(app, lambda: view._last_proxigram_result is not None, what="the proxigram")
            _settle(app, view)
            _paint(view)
            _assert_consistent(view)
            assert view._proxigram_errorbars.opts["x"].size > 0, "the test needs a proxigram on display"

            combo = view._field_combo
            for _ in range(2):
                for index in range(combo.count()):
                    combo.setCurrentIndex(index)
                    combo.activated.emit(index)
                    _paint(view)
                    _assert_consistent(view)
                    _settle(app, view)
                    _paint(view)
                    _assert_consistent(view)

            # change the field during a running computation, cancel another, then reset
            other = 1 - combo.currentIndex()
            combo.setCurrentIndex(other)
            combo.activated.emit(other)
            _paint(view)
            view.stale_hint.request_cancel()
            _settle(app, view)
            _paint(view)
            _assert_consistent(view)

            view._view_settings.reset()
            _paint(view)
            _settle(app, view)
            _paint(view)
            _assert_consistent(view)
        assert errors.reports == []
    finally:
        _close_widget(view)


def test_clearing_the_proxigram_clears_all_error_bar_data(tmp_path):
    """"No plane yet" empties x, y and the error values together."""
    app = _app()
    from test_app import _close_widget
    from test_volume_view_cancel import _plane_dataset

    view = _make_view()
    try:
        with _PaintErrors() as errors:
            view.set_dataset(_plane_dataset(tmp_path))
            _wait(app, lambda: view._last_proxigram_result is not None, what="the proxigram")
            _settle(app, view)
            assert view._proxigram_errorbars.opts["top"].size > 0
            view._show_no_plane_proxigram()
            _paint(view)
            opts = view._proxigram_errorbars.opts
            assert all(np.size(opts[name]) == 0 for name in ("x", "y", "top", "bottom"))
        assert errors.reports == []
    finally:
        _close_widget(view)
