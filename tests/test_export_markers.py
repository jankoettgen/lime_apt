"""Markers in a plot export (issue #69): a scatter marker is 0.7 x the font size wide on the page
(its outline; the edge, as thick as the export's line width, adds half of that on each side),
whatever its size on screen and the line width, and at most as wide as the bar it stands over.

Before, pyqtgraph multiplied the screen size (14 px for the triangle of a negative corrected count)
by the line width: 28 pt wide at 2 pt, as wide as two bars.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget, _multiplicity_stats_from_event_counts, _showing
from test_plot_export import snapshot_of

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

PEN, BRUSH = (120, 53, 15), (253, 230, 138)  # the triangle's edge and fill in the light theme
ACCENT = (100, 127, 62)  # the bars in the light theme
DPI = 300


def _rgb(png: bytes) -> np.ndarray:
    from PySide6.QtGui import QImage

    image = QImage.fromData(png, "PNG").convertToFormat(QImage.Format.Format_RGB888)
    data = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(image.height(), image.bytesPerLine())
    return data[:, : image.width() * 3].reshape(image.height(), image.width(), 3).astype(int)


def _span(rgb: np.ndarray, colors, tolerance: int) -> tuple[int, int]:
    """First and last column holding a pixel of one of `colors`, and how many columns lie between."""
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    for color in colors:
        mask |= np.abs(rgb - np.array(color)).max(axis=2) <= tolerance
    columns = np.flatnonzero(mask.any(axis=0))
    return int(columns[0]), int(columns[-1])


def _multiplicity_png(view, line_pt, font_pt) -> bytes:
    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    entry = exportable_plots(view)[0]
    return render_plot(entry, ExportSettings(width_mm=120, height_mm=80, dpi=DPI, line_width_pt=line_pt, font_size_pt=font_pt, style="light")).data


@pytest.mark.parametrize("font_pt", [9, 14])
@pytest.mark.parametrize("line_pt", [1, 2])
def test_the_triangle_of_a_negative_corrected_count_follows_the_rule_in_the_export(line_pt, font_pt):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app.multiplicity_view import MultiplicityView

    QApplication.instance() or QApplication([])
    view = _showing(MultiplicityView())
    try:
        view._on_result(_multiplicity_stats_from_event_counts([5000, 2000, 900, 400, 180, 90, 90]))
        view._correction_checkbox.setChecked(True)
        assert view._negative_markers is not None
        entry = exportable_plots(view)[0]
        before = snapshot_of(entry.widget, entry.item)
        screen_size = view._negative_markers.opts["size"]
        rgb = _rgb(_multiplicity_png(view, line_pt, font_pt))
        assert snapshot_of(entry.widget, entry.item) == before  # the screen is as it was
        assert view._negative_markers.opts["size"] == screen_size == 14
        assert "paint" not in view._negative_markers.__dict__

        # the triangle in the band of the x axis, right of the last bar
        first, last = _span(rgb[int(rgb.shape[0] * 0.70) : int(rgb.shape[0] * 0.90)], [PEN, BRUSH], 25)
        width = last - first + 1
        px_per_pt = DPI / 72.0
        rule = (0.7 * font_pt + line_pt) * px_per_pt  # outline 0.7 x font, plus the edge
        # as wide as the bars beside it at most: the bar's fill plus its line
        bar_width = _single_bar_width(rgb, line_pt * px_per_pt)
        assert width <= bar_width + 1, (width, bar_width)
        assert width == pytest.approx(min(rule, bar_width), abs=2.0), (width, rule, bar_width)
    finally:
        _close_widget(view)


def _single_bar_width(rgb: np.ndarray, line_px: float) -> float:
    """The width of one bar (fill and the line around it) in the rows where only the lowest bars are."""
    # A row below the legend (top right, issue #86) and the top of the frame it leaves room for,
    # where the tallest bars are.
    row = rgb[int(rgb.shape[0] * 0.60)]
    mask = np.abs(row - np.array(ACCENT)).max(axis=1) <= 30
    columns = np.flatnonzero(mask)
    runs = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    return float(max(len(run) for run in runs if len(run))) + line_px


def test_a_scatter_marker_of_another_view_is_drawn_at_the_rule(tmp_path, monkeypatch):
    """The points of the pair correlation view (g(r)) (screen size 6) are 0.7 x the font size wide in the export."""
    from pyqtgraph.graphicsItems import ScatterPlotItem as scatter_module
    from test_plot_export_views import _built_view

    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    view = _built_view(tmp_path, "detector_view", "PairCorrelationView")
    try:
        entry = exportable_plots(view)[0]
        drawn = []
        real = scatter_module.drawSymbol

        def spy(painter, symbol, size, pen, brush):
            drawn.append((size, pen.widthF()))
            real(painter, symbol, size, pen, brush)

        monkeypatch.setattr(scatter_module, "drawSymbol", spy)
        for line_pt, font_pt in ((1, 9), (2, 14)):
            drawn.clear()
            render_plot(entry, ExportSettings(width_mm=100, height_mm=70, dpi=DPI, line_width_pt=line_pt, font_size_pt=font_pt, style="light"))
            px_per_pt = DPI / 72.0
            sizes = {round(size, 3) for size, _ in drawn if size > 0}
            assert sizes, "no marker drawn"
            assert max(sizes) == pytest.approx(0.7 * font_pt * px_per_pt, abs=1.0), (sizes, font_pt)
            exported = [(size, width) for size, width in drawn if size == pytest.approx(0.7 * font_pt * px_per_pt, abs=1.0)]
            assert exported, drawn[:3]  # (the draws of the screen's size are the probes the layout makes)
            assert all(width == pytest.approx(line_pt * px_per_pt, abs=0.5) for _s, width in exported), exported[:3]  # edge: the line width
    finally:
        _close_widget(view)
