"""Ticks in an export: every tick opaque in the axis color, a labeled tick a full one, an unlabeled
(minor) one half as long. pyqtgraph draws each finer level shorter and fainter whether it carries a
label or not, so on an integer axis (multiplicity) every other labeled tick came out gray and
short. Measured on the exported PNG's pixels."""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export import _app

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _integer_axis_view():
    """A view with a bar chart over multiplicities 1-12 on an integer axis, as the multiplicity
    view draws it, and a count axis with minor ticks."""
    import pyqtgraph as pg
    from PySide6.QtWidgets import QVBoxLayout, QWidget

    from lime_apt.app import _plot_common
    from lime_apt.app._plot_common import IntegerTickAxisItem
    from lime_apt.app._plot_export import register_plot

    _app()

    class TickView(QWidget):
        EXPORT_VIEW_TITLE = "Tick view"

        def __init__(self) -> None:
            super().__init__()
            self._dataset = None
            self.plot = pg.PlotWidget(self, axisItems={"bottom": IntegerTickAxisItem("bottom")})
            QVBoxLayout(self).addWidget(self.plot)
            x = np.arange(1, 13, dtype=float)
            self.plot.addItem(pg.BarGraphItem(x=x, height=1000.0 / x, width=0.6, brush=(230, 230, 230), pen=pg.mkPen(None)))
            self.plot.setXRange(0.5, 12.5, padding=0)
            self.plot.setYRange(0, 1000, padding=0)
            self.entry = register_plot(self, self.plot, "Ticks")
            _plot_common.on_theme_changed(self._apply_theme)
            self._apply_theme()

        def _apply_theme(self, *_args) -> None:
            _plot_common.restyle_view(self.plot)

        def plot_parameters(self) -> dict:
            return {}

    view = TickView()
    view.resize(800, 600)
    view.show()
    for _ in range(5):
        _app().processEvents()
    return view


def _gray(data: bytes) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = QImage.fromData(data).convertToFormat(QImage.Format.Format_RGB888)
    width, height = image.width(), image.height()
    raw = np.frombuffer(image.constBits(), dtype=np.uint8, count=image.bytesPerLine() * height)
    rgb = raw.reshape(height, image.bytesPerLine())[:, : width * 3].reshape(height, width, 3)
    return rgb.astype(float).mean(axis=2)


def bottom_ticks(data: bytes) -> tuple[list[tuple[int, float, int]], float]:
    """The ticks below the bottom axis line of a light export -- (column, darkest gray value,
    length in pixels) per tick, left to right -- and the gray value of the axis line itself."""
    gray = _gray(data)
    dark = gray < 200
    height = gray.shape[0]
    # the axis line: the row in the lower half with the longest run of dark pixels
    lower = range(height // 2, height)
    axis_row = max(lower, key=lambda r: int(dark[r].sum()))
    line_rows = [r for r in range(axis_row, height) if dark[r].sum() > 0.5 * dark[axis_row].sum()]
    below = line_rows[-1] + 1
    # right of the left axis line (the column with the longest dark run): its lowest label, "0",
    # reaches below the bottom axis line
    left_axis = int(np.argmax(dark[: axis_row + 1].sum(axis=0)))
    columns = np.flatnonzero(dark[below])
    columns = columns[columns > left_axis + 2]
    ticks = []
    for run in np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1):
        if not run.size:
            continue
        center = int(run[run.size // 2])
        length = 0
        while below + length < height and dark[below + length, run].any():
            length += 1
        ticks.append((center, float(gray[below : below + length, run].min()), length))
    return ticks, float(gray[line_rows[0] : below].min())


def _export(view, **settings):
    from lime_apt.app._plot_export import ExportSettings, render_plot

    defaults = {"width_mm": 120.0, "height_mm": 80.0, "dpi": 300, "line_width_pt": 1.0, "font_size_pt": 9}
    return render_plot(view.entry, ExportSettings(**{**defaults, **settings})).data


def test_every_tick_is_opaque_and_labeled_ticks_are_full_ones_unlabeled_half():
    view = _integer_axis_view()
    try:
        ticks, line = bottom_ticks(_export(view))
        # 1 ... 12 all labeled at this size: twelve full, black ticks, none faded
        assert len(ticks) == 12, ticks
        assert all(abs(darkest - line) <= 10 for _, darkest, _ in ticks), (line, ticks)
        lengths = {length for _, _, length in ticks}
        assert max(lengths) - min(lengths) <= 1, ticks
    finally:
        _close_widget(view)


def test_unlabeled_minor_ticks_are_half_as_long_and_just_as_dark():
    """A narrow export of the same axis: pyqtgraph labels only every other multiplicity; the
    others stay as minor ticks, half as long, in the same color."""
    view = _integer_axis_view()
    try:
        ticks, line = bottom_ticks(_export(view, width_mm=40.0, height_mm=40.0, font_size_pt=12))
        lengths = sorted({length for _, _, length in ticks})
        assert len(ticks) == 12, ticks
        assert all(abs(darkest - line) <= 10 for _, darkest, _ in ticks), (line, ticks)
        # visible below the axis line, which covers the first part of each tick
        full, half = max(lengths), min(lengths)
        assert half < 0.6 * full, ticks
        labeled = [length for _, _, length in ticks if length == full]
        assert 2 <= len(labeled) < 12, ticks
    finally:
        _close_widget(view)


def test_the_screen_keeps_pyqtgraphs_ticks_after_an_export():
    view = _integer_axis_view()
    try:
        axis = view.plot.getAxis("bottom")
        before = (axis.style["tickAlpha"], axis.style["tickLength"], "generateDrawSpecs" in axis.__dict__)
        _export(view)
        assert (axis.style["tickAlpha"], axis.style["tickLength"], "generateDrawSpecs" in axis.__dict__) == before
    finally:
        _close_widget(view)


def test_in_the_export_an_unlabeled_tick_is_exactly_half_a_labeled_one():
    """The lengths themselves, from the axis's drawing data while it is restyled for the export."""
    from PySide6.QtGui import QImage, QPainter

    from lime_apt.app._plot_export import ExportSettings, render_plot

    view = _integer_axis_view()
    try:
        axis = view.plot.getAxis("bottom")
        seen = []

        def describe(*_size):
            image = QImage(10, 10, QImage.Format.Format_ARGB32)
            painter = QPainter(image)
            try:
                _axis_spec, ticks, texts = axis.generateDrawSpecs(painter)
            finally:
                painter.end()
            labeled = {round(rect.center().x(), 3) for rect, _flags, _text in texts}
            for pen, start, stop in ticks:
                seen.append((round(start.x(), 3) in labeled, abs(stop.y() - start.y()), pen.color().alpha()))
            return {}

        render_plot(view.entry, ExportSettings(width_mm=40.0, height_mm=40.0, dpi=300, font_size_pt=12), describe=describe)
        full = abs(axis.style["tickLength"])  # set back: the screen's (negative) length
        assert {alpha for _, _, alpha in seen} == {255}
        lengths = {is_labeled: {length for labeled, length, _ in seen if labeled == is_labeled} for is_labeled in (True, False)}
        assert len(lengths[True]) == 1 and len(lengths[False]) == 1, seen
        (labeled_length,), (unlabeled_length,) = lengths[True], lengths[False]
        assert unlabeled_length == pytest.approx(labeled_length / 2)
        assert labeled_length == pytest.approx(full)
    finally:
        _close_widget(view)
