"""A legend in an export lies inside the plot area and covers no data, or the export says it cannot
(issue #153).

At small export sizes a legend could cover the curves or be cut off: it keeps its offset from the
corner the view gave it, and its text is set in the export's font, a larger share of a small figure.
The export helpers (`_plot_export`) now move a legend that covers data or leaves the plot area to a
free corner of it, and where there is none, the export's warning says so (the dialog shows it). A
view that places its legend itself (Multiplicity, Meta analysis: `save_layout`) keeps doing so; its
own tests cover it.

Covered is measured here on the data, independently of the export's own test: a vertex of a curve
(the steps of a histogram included), a point of a scatter or a corner of a bar inside the legend's
rectangle.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import pyqtgraph as pg
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
from test_app import _close_widget
from test_plot_export_views import VIEWS, _built_view

from lime_apt.app._plot_export import (
    ExportSettings,
    exportable_plots,
    register_plot,
    render_plot,
)

# (width mm, height mm, font pt): the dialog's sizes from small to the default and beyond, a large font
SIZES = [(40, 30, 9), (60, 45, 9), (90, 60, 9), (90, 90, 9), (120, 90, 9), (160, 50, 9), (90, 90, 14), (200, 150, 9)]


def _app():
    return QApplication.instance() or QApplication([])


def _vertices(leaf) -> np.ndarray:
    """The points a data item draws, in scene coordinates: (n, 2)."""
    if isinstance(leaf, pg.PlotCurveItem):
        x, y = leaf.xData, leaf.yData
        if x is None or y is None or not len(y):
            return np.empty((0, 2))
        x, y = np.asarray(x, float), np.asarray(y, float)
        if len(x) == len(y) + 1:  # a histogram's steps: both edges of every bin
            x, y = np.repeat(x, 2)[1:-1], np.repeat(y, 2)
        points = [(a, b) for a, b in zip(x, y, strict=True) if np.isfinite(a) and np.isfinite(b)]
    elif isinstance(leaf, pg.ScatterPlotItem):
        points = [(p.pos().x(), p.pos().y()) for p in leaf.points() if p.isVisible()]
    elif isinstance(leaf, pg.BarGraphItem):
        rect = leaf.shape().boundingRect()
        points = []
        for polygon in leaf.shape().toSubpathPolygons():
            points.extend((p.x(), p.y()) for p in polygon)
        if not points and not rect.isEmpty():
            points = [(rect.left(), rect.top()), (rect.right(), rect.bottom())]
    else:
        return np.empty((0, 2))
    mapped = [leaf.mapToScene(QPointF(a, b)) for a, b in points]
    return np.array([(p.x(), p.y()) for p in mapped]).reshape(-1, 2)


def _seen(legend) -> dict:
    view_box = legend.parentItem()
    rect = legend.sceneBoundingRect()
    area = view_box.sceneBoundingRect()
    inner = rect.adjusted(0.5, 0.5, -0.5, -0.5)
    covered = 0
    for item in view_box.addedItems:
        for leaf in (item, *_all_children(item)):
            if leaf.isVisible() and leaf is not legend:
                v = _vertices(leaf)
                covered += int(
                    np.count_nonzero(
                        (v[:, 0] > inner.left()) & (v[:, 0] < inner.right()) & (v[:, 1] > inner.top()) & (v[:, 1] < inner.bottom())
                    )
                )
    whole = area.adjusted(-0.5, -0.5, 0.5, 0.5).contains(rect)
    return {"whole": whole, "covered": covered, "rect": rect.getRect(), "area": area.getRect()}


def _all_children(item) -> list:
    out = []
    for child in item.childItems():
        out.append(child)
        out.extend(_all_children(child))
    return out


def _legends_in_view_boxes(entry) -> list:
    return [legend for legend in entry.legends() if isinstance(legend.parentItem(), pg.ViewBox)]


def _problems(entry, sizes=SIZES) -> list[str]:
    """Per size: a legend that is cut off or covers data while the export says nothing about it."""
    problems = []
    for width, height, font in sizes:
        seen = {}

        def describe(*_args, seen=seen):
            seen["legends"] = [_seen(legend) for legend in _legends_in_view_boxes(entry)]
            return {}

        rendered = render_plot(
            entry, ExportSettings(width_mm=width, height_mm=height, font_size_pt=font, dpi=100), measure_only=True, describe=describe
        )
        for found in seen["legends"]:
            if (not found["whole"] or found["covered"]) and not rendered.warning:
                problems.append(f"{entry.title} {width} x {height} mm, {font} pt: {found}, no warning")
    return problems


class _View(QWidget):
    """Two falling curves: the top left corner, where the legend starts, is full of data at small
    sizes, the top right is free."""

    def __init__(self):
        super().__init__()
        self.plot = pg.PlotWidget()
        QVBoxLayout(self).addWidget(self.plot)
        self.legend = self.plot.addLegend(offset=(10, 10))
        x = np.linspace(0, 10, 200)
        self.plot.plot(x, 10 * np.exp(-x / 1.2), name="observed distribution")
        self.plot.plot(x, 8 * np.exp(-x / 0.9), name="expected distribution")
        self.entry = register_plot(self, self.plot, "curves")
        self.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self.resize(500, 400)
        self.show()
        _app().processEvents()

    def plot_parameters(self):
        return {}


@pytest.fixture
def curves():
    """A factory, not the view: pytest keeps a fixture's value until after the leftover guard, and the
    view's wrapper keeps pyqtgraph's parentless menus alive."""
    _app()
    built = []

    def make():
        built.append(_View())
        return built[-1]

    try:
        yield make
    finally:
        while built:
            _close_widget(built.pop())


def test_a_legend_on_the_data_moves_to_a_free_corner_or_the_export_says_so(curves):
    assert not _problems(curves().entry)


def test_at_the_default_size_the_legend_moves_to_the_free_corner_and_back_on_screen(curves):
    view = curves()
    entry, legend = view.entry, view.legend
    before = (tuple(legend.opts['offset']), legend.pos())
    seen = {}

    def describe(*_args):
        seen.update(_seen(legend), offset=tuple(legend.opts['offset']))
        return {}

    rendered = render_plot(entry, ExportSettings(dpi=100), describe=describe)
    assert seen["whole"] and not seen["covered"], seen
    assert seen["offset"][0] < 0 and seen["offset"][1] > 0  # top right
    assert rendered.warning == ""
    assert (tuple(legend.opts['offset']), legend.pos()) == before  # the screen as it was


def test_a_legend_clear_of_the_data_stays_where_it_is():
    _app()
    view = _View()
    try:
        view.plot.clear()
        x = np.linspace(0, 10, 50)
        view.plot.plot(x, x, name="rising")  # from the bottom left to the top right: the top left is free
        seen = {}

        def describe(*_args):
            seen.update(_seen(view.legend), offset=tuple(view.legend.opts['offset']))
            return {}

        render_plot(view.entry, ExportSettings(dpi=100), describe=describe)
        assert seen["offset"] == (10, 10) and not seen["covered"], seen
    finally:
        _close_widget(view)


def test_where_no_corner_is_free_the_export_says_so(curves):
    view = curves()
    x = np.linspace(0, 10, 200)
    view.plot.plot(x, x, name="rising")  # an X: no corner is free of data
    view.plot.plot(x, np.full_like(x, 5.0), name="flat")
    _app().processEvents()
    rendered = render_plot(view.entry, ExportSettings(width_mm=60, height_mm=45, dpi=100), measure_only=True)
    assert "legend" in rendered.warning.lower(), rendered.warning
    off = render_plot(view.entry, ExportSettings(width_mm=60, height_mm=45, dpi=100, legend=False), measure_only=True)
    assert off.warning == ""


@pytest.mark.parametrize(("module", "name"), VIEWS, ids=[n for _, n in VIEWS])
def test_every_legend_of_every_view_is_whole_and_clear_or_the_export_says_so(tmp_path, module, name):
    """Every plot of every view with a legend in its plot area, at every size of `SIZES`."""
    view = _built_view(tmp_path, module, name)
    try:
        problems = []
        for entry in exportable_plots(view):
            if entry.is_gl or entry._save_layout is not None or not _legends_in_view_boxes(entry):
                continue
            problems += _problems(entry)
        assert not problems, "\n".join(problems)
    finally:
        _close_widget(view)



def _pump(view):
    from test_plot_export_views import _pump_until_idle

    _pump_until_idle(_app())


def test_the_detector_distances_legend_is_whole_and_clear_or_the_export_says_so(tmp_path):
    """The two histograms of "Multiples vs. successive singles", legend top right."""
    view = _built_view(tmp_path, "detector_view", "PairCorrelationView")
    try:
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("successive_singles"))
        _pump(view)
        entries = [e for e in exportable_plots(view) if _legends_in_view_boxes(e)]
        assert entries
        problems = [p for e in entries for p in _problems(e)]
        assert not problems, "\n".join(problems)
    finally:
        _close_widget(view)


def test_the_split_events_legend_is_whole_and_clear_or_the_export_says_so(tmp_path):
    """The Multiplicity tab's "Events split across pulses", opened: measured and shuffled control."""
    view = _built_view(tmp_path, "multiplicity_view", "MultiplicityView")
    try:
        view._split_panel.set_expanded(True)
        _pump(view)
        entries = [e for e in exportable_plots(view) if e._save_layout is None and _legends_in_view_boxes(e)]
        assert entries
        problems = [p for e in entries for p in _problems(e)]
        assert not problems, "\n".join(problems)
    finally:
        _close_widget(view)
