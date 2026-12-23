"""Error bars in an export: beams no wider than half the bar they stand on, with flat ends (a
square or round end sticks out by half the line width on either side), and no beam on an error
bar shorter than the line is wide. Measured on the exported PNG's pixels; the screen is
unchanged."""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_export_ticks import _gray
from test_plot_export import _app

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

BAR_WIDTH = 0.6


def _error_bar_view():
    """Two light bars of height 5: the first with an error of ±2 and a beam (0.8) wider than the
    bar, the second with an error of ±0.01, far shorter than a line is wide."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from lime_apt.app import _plot_common
    from lime_apt.app._plot_export import register_plot

    _app()

    class ErrorBarView(QWidget):
        EXPORT_VIEW_TITLE = "Error bar view"

        def __init__(self) -> None:
            super().__init__()
            self._dataset = None
            self.plot = pg.PlotWidget(self)
            QVBoxLayout(self).addWidget(self.plot)
            x = np.array([1.0, 2.0])
            self.plot.addItem(pg.BarGraphItem(x=x, height=[5.0, 5.0], width=BAR_WIDTH, brush=(230, 230, 230), pen=pg.mkPen(None)))
            self.errors = pg.ErrorBarItem(x=x, y=np.array([5.0, 5.0]), top=np.array([2.0, 0.01]), bottom=np.array([2.0, 0.01]), beam=0.8, pen=pg.mkPen((0, 0, 0), width=1))
            self.plot.addItem(self.errors)
            self.plot.setXRange(0.0, 3.0, padding=0)
            self.plot.setYRange(0.0, 10.0, padding=0)
            for side in ("left", "bottom"):
                self.plot.hideAxis(side)
            self.entry = register_plot(self, self.plot, "Error bars")
            _plot_common.on_theme_changed(self._apply_theme)
            self._apply_theme()

        def _apply_theme(self, *_args) -> None:
            _plot_common.restyle_view(self.plot)

        def plot_parameters(self) -> dict:
            return {}

    view = ErrorBarView()
    view.resize(800, 600)
    view.show()
    for _ in range(5):
        _app().processEvents()
    return view


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of each run of True."""
    idx = np.flatnonzero(mask)
    if not idx.size:
        return []
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [(int(g[0]), int(g.size)) for g in groups]


def measure(data: bytes) -> dict:
    gray = _gray(data)
    bar = (gray > 215) & (gray < 245)  # the light bars
    dark = gray < 100  # the error bars
    middle = int(np.argmax(bar.sum(axis=1)))  # a row through both bars
    (left0, bar_px), (right0, _) = _runs(bar[middle])[:2]
    pixels_per_unit = bar_px / BAR_WIDTH
    out = {"bar_px": bar_px, "pixels_per_unit": pixels_per_unit}
    for name, start in (("first", left0), ("second", right0)):
        columns = slice(start, start + bar_px)  # the bar itself: a beam within it, by design
        rows = np.flatnonzero(dark[:, columns].any(axis=1))
        widths = [max(length for _, length in _runs(dark[r, columns])) for r in rows]
        out[name] = {"widest_px": max(widths), "line_px": min(widths)}
    return out


def _export(view, **settings):
    from lime_apt.app._plot_export import ExportSettings, render_plot

    defaults = {"width_mm": 120.0, "height_mm": 80.0, "dpi": 300, "line_width_pt": 2.0, "font_size_pt": 9}
    return render_plot(view.entry, ExportSettings(**{**defaults, **settings})).data


def test_beams_are_at_most_half_the_bar_wide_with_flat_ends():
    view = _error_bar_view()
    try:
        m = measure(_export(view))
        beam = m["first"]["widest_px"]
        # half the bar, to the pixel: no line end beyond the beam's own width
        assert abs(beam - BAR_WIDTH / 2 * m["pixels_per_unit"]) <= 1.5, m
    finally:
        _close_widget(view)


def test_an_error_bar_shorter_than_the_line_width_has_no_beam():
    view = _error_bar_view()
    try:
        m = measure(_export(view))
        second = m["second"]
        assert second["widest_px"] <= second["line_px"] + 1, m  # only the (short) vertical line
    finally:
        _close_widget(view)


def test_the_screen_keeps_its_error_bars_after_an_export():
    view = _error_bar_view()
    try:
        before = (dict(view.errors.opts)["beam"], "paint" in view.errors.__dict__)
        _export(view)
        assert (view.errors.opts["beam"], "paint" in view.errors.__dict__) == before
    finally:
        _close_widget(view)
