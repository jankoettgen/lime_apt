"""The tick labels of the symmetric color bars (`_color_levels_common.RangeColorBarItem`).

pyqtgraph picks the ticks of an axis from its length alone, not from the size of the text: with a
short bar or a large font the labels overlapped, and a label at the very end of the bar was cut
off by the edge of the plot (seen on the screenshots of the successor matrix: "0.20" at the top).
`RangeColorBarItem` now thins the ticks of its automatic axis so that the label rectangles neither
overlap nor reach beyond the axis. Tested over the rectangles pyqtgraph computes for the labels.
"""

from __future__ import annotations

import math
import time
from itertools import pairwise

import pytest
from test_app import _close_color_levels_control, _close_widget

pytest.importorskip("PySide6")

# (center, half-width) of the bar's levels: a probability, a pulse gap excess, z, a count excess.
SCALES = [(0.0769, 0.121), (0.1311, 0.163), (0.0, 0.05), (0.0, 8000.0), (0.0, 120.0), (0.5, 0.0004), (0.0, 1.0)]


def _bar_in_a_plot(height, center, half, point_size=None):
    """(widget, bar, control) of a bare symmetric color bar, shown `height` pixels high."""
    import pyqtgraph as pg
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._color_levels_common import (
        SYMMETRIC,
        ColorLevelsControl,
        RangeColorBarItem,
    )

    app = QApplication.instance() or QApplication([])
    widget = pg.PlotWidget()
    image = pg.ImageItem()
    widget.addItem(image)
    bar = RangeColorBarItem(colorMap=pg.colormap.get("RdBu_r", source="matplotlib"), colorMapMenu=False)
    bar.setImageItem(image, insert_in=widget.getPlotItem())
    control = ColorLevelsControl(bar)
    control.set_scale(SYMMETRIC, center=center)
    control.set_auto_levels(center - half, center + half)
    if point_size is not None:
        font = QFont()
        font.setPointSize(point_size)
        bar.getAxis("right").setStyle(tickFont=font)
    widget.resize(500, height)
    widget.show()
    deadline = time.monotonic() + 5
    previous, unchanged = None, 0
    while unchanged < 5 and time.monotonic() < deadline:  # until the layout has stopped moving
        app.processEvents()
        widget.grab()  # draw it: the axis widens for text that did not fit, and only then shows it
        time.sleep(0.005)
        axis = bar.getAxis("right")
        current = (widget.size(), round(axis.height(), 1), round(axis.width(), 1))
        unchanged = unchanged + 1 if current == previous else 0
        previous = current
    return widget, bar, control


def _label_rects(axis):
    """The rectangles (axis coordinates) and texts of the tick labels pyqtgraph draws now."""
    from PySide6.QtGui import QImage, QPainter

    image = QImage(200, 2000, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    return sorted(((rect, text) for rect, _flags, text in specs[2]), key=lambda pair: pair[0].top())


@pytest.mark.parametrize("point_size", [None, 10])
@pytest.mark.parametrize("height", [200, 300, 450, 800])
@pytest.mark.parametrize(("center", "half"), SCALES)
def test_tick_labels_do_not_overlap_and_stay_inside_the_axis(center, half, height, point_size):
    widget, bar, control = _bar_in_a_plot(height, center, half, point_size)
    try:
        axis = bar.getAxis("right")
        labels = _label_rects(axis)
        assert labels, "no tick label at all"
        for rect, text in labels:
            assert rect.top() >= 0 and rect.bottom() <= axis.height() + 1e-6, (text, rect, axis.height())
        for (above, _a), (below, _b) in pairwise(labels):
            assert above.bottom() <= below.top(), (above, below)
        if height >= 450 and point_size is None:  # a tall bar with the normal font is not left bare
            assert len(labels) >= 3
    finally:
        _close_color_levels_control(control)
        _close_widget(widget)


def test_the_labels_are_round_values_of_the_axis_spacing():
    """Thinning keeps round values (multiples of 1, 2 or 5 times a power of ten), no arbitrary
    every-third-tick of a finer spacing."""
    widget, bar, control = _bar_in_a_plot(250, 0.0769, 0.121, 12)
    try:
        values = [float(text) for _rect, text in _label_rects(bar.getAxis("right"))]
        assert len(values) >= 2
        steps = {round(abs(b - a), 9) for a, b in pairwise(values)}
        assert len(steps) == 1, steps  # regular
        step = steps.pop()
        mantissa = step / 10 ** math.floor(math.log10(step))
        assert round(mantissa, 6) in (1.0, 2.0, 5.0), step
    finally:
        _close_color_levels_control(control)
        _close_widget(widget)


@pytest.mark.parametrize("point_size", [None, 10, 14])
@pytest.mark.parametrize(("center", "half"), [(0.5, 0.0004), (0.0, 8000.0), (0.0769, 0.121)])
def test_the_axis_is_as_wide_as_its_widest_label_needs(center, half, point_size):
    """pyqtgraph fixes a color bar's axis at 45 px and then leaves out every label that does not
    fit: at 10 pt "0.5002" is 41 px wide and the bar had no label at all. The axis is as wide as
    its widest label needs, and every tick the thinning keeps carries its label."""
    from PySide6.QtGui import QFontMetricsF

    widget, bar, control = _bar_in_a_plot(300, center, half, point_size)
    try:
        axis = bar.getAxis("right")
        labels = _label_rects(axis)
        kept = axis.tickValues(*axis.range, axis.height())[0][1]
        assert len(labels) == len(kept) >= 2
        metrics = QFontMetricsF(axis.style["tickFont"] or axis.font())
        widest = max(metrics.horizontalAdvance(text) for _rect, text in labels)
        assert axis.width() >= widest + max(0, axis.style["tickLength"]) + axis.style["tickTextOffset"][0]
        assert axis.width() >= 45
        for rect, text in labels:
            assert rect.right() <= axis.width() + 1e-6, (text, rect, axis.width())
    finally:
        _close_color_levels_control(control)
        _close_widget(widget)


def test_the_axis_width_follows_the_font_and_the_range():
    """Worked out again when the font changes (also the export's, which sets it and sets it back)
    and when the range does, without waiting for a paint."""
    from PySide6.QtGui import QFont

    widget, bar, control = _bar_in_a_plot(300, 0.5, 0.0004, None)
    try:
        axis = bar.getAxis("right")
        normal = axis.maximumWidth()
        large = QFont()
        large.setPointSize(16)
        axis.setStyle(tickFont=large)
        assert axis.maximumWidth() > normal + 10
        axis.setStyle(tickFont=None)
        assert axis.maximumWidth() == normal
        control.set_scale("symmetric", center=0.0)
        control.set_auto_levels(-1.0, 1.0)
        _bar_settle(widget, bar)
        assert axis.maximumWidth() == 45  # short labels: the width pyqtgraph used to fix
    finally:
        _close_color_levels_control(control)
        _close_widget(widget)


def _bar_settle(widget, bar, rounds=6):
    from PySide6.QtWidgets import QApplication

    for _ in range(rounds):
        QApplication.processEvents()
        widget.grab()


def test_an_export_sets_the_axis_for_its_font_and_sets_the_width_back():
    """In the export the bar's labels are set in the export font and all of them fit, and the
    screen's axis has the width it had before."""
    from PySide6.QtGui import QFontMetricsF
    from test_plot_export import _make_view, _settings

    from lime_apt.app._plot_export import render_plot

    view = _make_view()
    try:
        axis = view.bar.getAxis("right")
        before = (axis.width(), axis.minimumWidth(), axis.maximumWidth())
        seen = {}

        def describe(*_args):
            labels = _label_rects(axis)
            metrics = QFontMetricsF(axis.style["tickFont"])
            seen["export"] = (axis.width(), len(labels), len(axis.tickValues(*axis.range, axis.height())[0][1]),
                              max(metrics.horizontalAdvance(text) for _r, text in labels))
            return {}

        render_plot(view.entry, _settings(fmt="png", font_size_pt=16), describe=describe)
        width, labels, kept, widest = seen["export"]
        assert labels == kept >= 2
        assert width >= widest
        assert (axis.width(), axis.minimumWidth(), axis.maximumWidth()) == before
    finally:
        _close_widget(view)
