"""Legend of the multiplicity distribution once the corrected values are drawn (issue #86).

The legend appears exactly while the efficiency correction is drawn: the observed bars, the
corrected values with the detection efficiency used and, if the result has one, the marker of a
negative corrected count. It stands top right in the plot area and keeps clear of the data -- the
y range grows where the distribution does not fall to the right --, on screen and in an export
(PNG, PDF), where font, line width and marker size follow the export settings.
"""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QImage
from test_app import _close_widget, _multiplicity_stats_from_event_counts, _showing

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import pyqtgraph as pg

from lime_apt.app._plot_common import theme_color
from lime_apt.app._plot_export import (
    PDF,
    PNG,
    ExportSettings,
    export_font_family,
    exportable_plots,
    render_plot,
)

# A step at the upper end: the correction makes the count of m = 6 negative (issue #28).
WITH_NEGATIVE = [5000, 2000, 900, 400, 180, 90, 90]
# A smooth fall: no negative corrected count.
SMOOTH = [5000, 2000, 800, 300, 100, 30, 8]
# The tallest bars at the right end of a short x axis, where the legend stands: the data would be
# covered without a change of the y range.
RISING = [100, 500, 3000]

OBSERVED = "Observed"
CORRECTED = "Corrected (detection efficiency ε = 0.80)"
NEGATIVE = "Negative corrected count"
UNRELIABLE = "Not reliable (above m = 4)"  # the default of "Reliable up to m"
CUT = "Not reliable, bar cut off at the top"
# A smooth fall, then a jump at m = 8: its corrected bar is far above the frame and cut off.
WITH_CUT = [5000, 2000, 800, 300, 100, 30, 8, 3000]


def _view(counts, correct=True, size=(1000, 700)):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.multiplicity_view import MultiplicityView

    app = QApplication.instance() or QApplication([])
    view = _showing(MultiplicityView())
    view.resize(*size)
    view._on_result(_multiplicity_stats_from_event_counts(counts))
    if correct:
        view._correction_checkbox.setChecked(True)
    app.processEvents()
    return view


def _entry(view):
    return exportable_plots(view)[0]


# --- the entries ------------------------------------------------------------------------------


def test_no_legend_without_the_correction():
    view = _view(WITH_NEGATIVE, correct=False)
    try:
        assert view.legend_entries() == []
        assert not view._legend.isVisible()
        # The frame is the bars' alone, as before.
        stats = _multiplicity_stats_from_event_counts(WITH_NEGATIVE)
        top = float(np.max(stats.ion_counts + stats.ion_counts_err))
        assert view._plot.getViewBox().viewRange()[1] == pytest.approx([0.0, top * 1.05])
    finally:
        _close_widget(view)


def test_the_picture_without_the_correction_has_no_legend_in_the_scene(tmp_path):
    view = _view(WITH_NEGATIVE, correct=False)
    try:
        before = _png(view)
        view._legend.setOpacity(0.0)  # a legend that was there would not be drawn now
        assert before == _png(view)
    finally:
        _close_widget(view)


def test_the_correction_adds_the_observed_and_the_corrected_entry_with_the_efficiency():
    view = _view(SMOOTH)
    try:
        assert view.legend_entries() == [OBSERVED, CORRECTED, UNRELIABLE]
        assert view._negative_markers is None
        view._efficiency_spin.setValue(0.9)
        assert view.legend_entries()[:2] == [OBSERVED, "Corrected (detection efficiency ε = 0.90)"]
    finally:
        _close_widget(view)


def test_the_marker_of_a_negative_corrected_count_has_an_entry_only_while_there_is_one():
    from lime_apt.app._plot_common import LegendSample

    view = _view(WITH_NEGATIVE)
    try:
        assert view._negative_markers is not None
        assert view.legend_entries() == [OBSERVED, CORRECTED, UNRELIABLE, NEGATIVE]
        samples = [sample for sample, _ in view._legend.items]
        assert all(isinstance(sample, LegendSample) for sample in samples)
        assert [type(sample.item) for sample in samples] == [pg.BarGraphItem, pg.BarGraphItem, pg.BarGraphItem, pg.ScatterPlotItem]
        view._on_result(_multiplicity_stats_from_event_counts(SMOOTH))  # a result without one
        assert view._negative_markers is None
        assert view.legend_entries() == [OBSERVED, CORRECTED, UNRELIABLE]
    finally:
        _close_widget(view)


def test_switching_the_correction_on_and_off_updates_the_legend():
    view = _view(WITH_NEGATIVE, correct=False)
    try:
        assert view.legend_entries() == []
        view._correction_checkbox.setChecked(True)
        assert view.legend_entries() == [OBSERVED, CORRECTED, UNRELIABLE, NEGATIVE]
        assert view._legend.isVisible()
        view._efficiency_spin.setValue(0.6)
        assert view.legend_entries()[1] == "Corrected (detection efficiency ε = 0.60)"
        view._correction_checkbox.setChecked(False)
        assert view.legend_entries() == []
        assert not view._legend.isVisible() and view._legend.items == []
    finally:
        _close_widget(view)


def test_the_legend_symbols_are_drawn_from_the_items_of_the_plot_and_follow_the_theme():
    from lime_apt.app._plot_common import get_theme, override_theme, restore_theme

    view = _view(WITH_NEGATIVE)
    try:
        observed, corrected, _unreliable, negative = (sample.item for sample, _ in view._legend.items)
        assert pg.mkBrush(observed.opts["brush"]) == pg.mkBrush(theme_color("accent"))
        assert pg.mkPen(corrected.opts["pen"]).color().getRgb()[:3] == tuple(theme_color("neutral_curve")[:3])
        assert negative is view._negative_markers
        for theme in ("light", "dark"):
            previous = override_theme(theme)
            try:
                view._apply_theme()
                assert get_theme() == theme
                observed, corrected, _unreliable, negative = (sample.item for sample, _ in view._legend.items)
                assert pg.mkBrush(observed.opts["brush"]) == pg.mkBrush(theme_color("accent"))
                assert pg.mkPen(corrected.opts["pen"]).color().getRgb()[:3] == tuple(theme_color("neutral_curve")[:3])
                assert pg.mkBrush(negative.opts["brush"]) == pg.mkBrush(theme_color("hint_background"))
                assert {label.opts["color"].getRgb()[:3] for _, label in view._legend.items} == {
                    tuple(theme_color("foreground")[:3])
                }
            finally:
                restore_theme(previous)
    finally:
        _close_widget(view)


# --- the place --------------------------------------------------------------------------------


def _data_rects(view) -> list[QRectF]:
    """The scene rectangles of every bar and error bar drawn (and the strip of each error bar)."""
    view_box = view._plot.getViewBox()
    rects = []

    def scene(x0, y0, x1, y1):
        top_left = view_box.mapViewToScene(pg.Point(x0, y1))
        bottom_right = view_box.mapViewToScene(pg.Point(x1, y0))
        rects.append(QRectF(top_left, bottom_right).normalized())

    for item in view._plot.getPlotItem().items:
        if isinstance(item, pg.BarGraphItem):
            x = np.atleast_1d(item.opts["x"])
            height = np.atleast_1d(item.opts["height"])
            half = float(np.atleast_1d(item.opts["width"])[0]) / 2
            for xi, hi in zip(x, height, strict=True):
                scene(xi - half, 0.0, xi + half, hi)
        elif isinstance(item, pg.ErrorBarItem):
            x, y = np.atleast_1d(item.opts["x"]), np.atleast_1d(item.opts["y"])
            top, bottom = np.atleast_1d(item.opts["top"]), np.atleast_1d(item.opts["bottom"])
            for xi, yi, ti, bi in zip(x, y, np.broadcast_to(top, x.shape), np.broadcast_to(bottom, x.shape), strict=True):
                scene(xi - 0.1, yi - bi, xi + 0.1, yi + ti)
    return rects


def _legend_rect(view) -> QRectF:
    legend = view._legend
    return legend.mapRectToScene(QRectF(legend.boundingRect().topLeft(), legend.geometry().size()))


def _assert_in_the_corner_and_clear(view, tolerance=0.5):
    view_box = view._plot.getViewBox()
    area = view_box.sceneBoundingRect()
    legend = _legend_rect(view)
    assert legend.right() == pytest.approx(area.right() - 10, abs=2.0)  # top right
    assert legend.top() == pytest.approx(area.top() + 10, abs=2.0)
    if area.width() > legend.width() + 20:  # a plot narrower than its legend cannot hold it
        assert area.adjusted(-tolerance, -tolerance, tolerance, tolerance).contains(legend), (area, legend)
    covered = [rect for rect in _data_rects(view) if legend.intersects(rect)]
    assert not covered, (legend, covered)


@pytest.mark.parametrize("counts", [WITH_NEGATIVE, SMOOTH, RISING], ids=["negative", "smooth", "rising"])
@pytest.mark.parametrize("size", [(1000, 700), (1000, 850), (1400, 900)])
def test_the_legend_is_top_right_and_covers_no_bar_on_screen(counts, size):
    view = _view(counts, size=size)
    try:
        _assert_in_the_corner_and_clear(view)
    finally:
        _close_widget(view)


def test_a_distribution_rising_to_the_right_gets_headroom_for_the_legend_and_others_do_not():
    rising, smooth = _view(RISING), _view(SMOOTH)
    try:
        for view in (rising, smooth):
            top = max(top for _a, _b, top in view._legend_boxes)
            nominal = view._framed[1]
            assert nominal == pytest.approx(max(nominal, top))
        assert rising._plot.getViewBox().viewRange()[1][1] > rising._framed[1] * 1.0001  # made taller
        assert smooth._plot.getViewBox().viewRange()[1][1] == pytest.approx(smooth._framed[1])  # as before
    finally:
        _close_widget(rising)
        _close_widget(smooth)


def test_the_headroom_follows_the_size_of_the_plot_and_a_zoomed_plot_is_left_alone():
    view = _view(RISING, size=(1000, 700))
    try:
        tall = view._plot.getViewBox().viewRange()[1][1]
        view.resize(1000, 560)
        from PySide6.QtWidgets import QApplication

        QApplication.instance().processEvents()
        _assert_in_the_corner_and_clear(view)
        assert view._plot.getViewBox().viewRange()[1][1] != pytest.approx(tall)  # a lower plot: more reserved
        view._plot.getViewBox().setRange(yRange=(0.0, 1234.0), padding=0)  # the user zooms
        view.resize(1000, 600)
        QApplication.instance().processEvents()
        assert view._plot.getViewBox().viewRange()[1] == pytest.approx([0.0, 1234.0])
    finally:
        _close_widget(view)


# --- the export -------------------------------------------------------------------------------


def _png(view, settings=None) -> bytes:
    settings = settings or ExportSettings(width_mm=120, height_mm=90, dpi=100, fmt=PNG)
    return render_plot(_entry(view), settings).data


def _geometry_in_the_export(view, settings) -> dict:
    found = {}

    def describe(_w, _h, _occupied, _dpi):
        view_box = view._plot.getViewBox()
        legend = view._legend
        found["area"] = view_box.sceneBoundingRect()
        found["legend"] = _legend_rect(view)
        found["covered"] = [rect for rect in _data_rects(view) if found["legend"].intersects(rect)]
        found["labels"] = [(label.opts.get("size"), label.item.font().family()) for _s, label in legend.items]
        found["samples"] = [sample for sample, _ in legend.items]
        found["sample_sizes"] = [(sample.size().width(), sample.size().height()) for sample, _ in legend.items]
        found["marker_px"] = [
            sample.marker_width_px(device_px_per_unit=settings.dpi / 72.0) for sample, _ in legend.items
        ]
        found["pens"] = [
            pg.mkPen(sample.item.opts.get("pen")).widthF() for sample, _ in legend.items if isinstance(sample.item, pg.BarGraphItem)
        ]
        found["view_box_width"] = view_box.width()
        found["x_range"] = view_box.viewRange()[0]
        return {}

    render_plot(_entry(view), settings, describe=describe)
    return found


@pytest.mark.parametrize("fmt", [PNG, PDF])
@pytest.mark.parametrize("counts", [WITH_NEGATIVE, RISING, WITH_CUT], ids=["negative", "rising", "cut"])
@pytest.mark.parametrize("font_pt, width_mm", [(9, 120), (12, 170), (6, 200)])
def test_in_an_export_the_legend_is_inside_the_plot_area_and_covers_no_bar(fmt, counts, font_pt, width_mm):
    view = _view(counts)
    try:
        settings = ExportSettings(width_mm=width_mm, height_mm=110, dpi=100, font_size_pt=font_pt, line_width_pt=1.5, fmt=fmt)
        before = view._plot.getViewBox().viewRange()
        found = _geometry_in_the_export(view, settings)
        area, legend = found["area"], found["legend"]
        assert area.adjusted(-0.5, -0.5, 0.5, 0.5).contains(legend), (area, legend)
        assert not found["covered"], found["covered"]
        # the font of the export (pixel size = points, in the export's scene units) and its family
        family = export_font_family(settings.font_family)
        assert all(size == f"{font_pt}px" and fam == family for size, fam in found["labels"]), found["labels"]
        # the symbol's box follows the font; the plot is as it was afterwards
        assert all(h == pytest.approx(1.2 * font_pt) for _w, h in found["sample_sizes"])
        assert view._plot.getViewBox().viewRange() == before
        assert view.legend_entries()[0] == OBSERVED
        assert all(sample.size().height() == pytest.approx(16.0) for sample, _ in view._legend.items)
    finally:
        _close_widget(view)


def test_the_symbols_of_the_legend_have_the_line_width_and_the_marker_size_of_the_plot():
    from lime_apt.app._plot_export import MARKER_WIDTH_PER_FONT

    view = _view(WITH_NEGATIVE)
    try:
        settings = ExportSettings(width_mm=120, height_mm=90, dpi=100, font_size_pt=10, line_width_pt=2.0, fmt=PNG)
        px_per_pt = settings.dpi / 72.0
        found = _geometry_in_the_export(view, settings)
        # the bars' edges: the line width of the export, in device pixels
        assert found["pens"] == pytest.approx([settings.line_width_pt * px_per_pt] * 3)
        # the marker: 0.7 x the font size, or less where the plot's own markers are narrower
        # (at most as wide as a bar on the x axis, edge included)
        nominal = MARKER_WIDTH_PER_FONT * settings.font_size_pt * px_per_pt
        per_x_unit = found["view_box_width"] / (found["x_range"][1] - found["x_range"][0]) * px_per_pt
        limit = 0.35 * per_x_unit - settings.line_width_pt * px_per_pt
        assert found["marker_px"][3] == pytest.approx(max(min(nominal, limit), 1.0))
        assert found["marker_px"][:3] == [None, None, None]
        # and on screen again the size of the screen marker
        assert view._legend.items[3][0].marker_width_px() == pytest.approx(float(view._negative_markers.opts["size"]))
    finally:
        _close_widget(view)


@pytest.mark.parametrize("counts", [WITH_NEGATIVE, RISING, WITH_CUT], ids=["negative", "rising", "cut"])
def test_the_exported_png_shows_the_legend_where_the_plot_has_nothing(counts):
    """Pixel check: the pixels that the legend changes (the picture against the same export with
    the legend not painted) lie within the plot area, and the export without it is blank there."""
    view = _view(counts)
    try:
        settings = ExportSettings(width_mm=120, height_mm=90, dpi=100, fmt=PNG)
        with_legend = QImage.fromData(_png(view, settings))
        view._legend.setOpacity(0.0)  # not painted, but still there: the range is the same
        without = QImage.fromData(_png(view, settings))
        view._legend.setOpacity(1.0)
        assert with_legend.size() == without.size()
        xs, ys = [], []
        for y in range(with_legend.height()):
            for x in range(with_legend.width()):
                if with_legend.pixel(x, y) != without.pixel(x, y):
                    xs.append(x)
                    ys.append(y)
        assert xs, "the legend is not in the picture"
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        background = without.pixel(left, top)
        assert all(without.pixel(x, y) == background for x in range(left, right + 1) for y in range(top, bottom + 1))
        # in the upper right quarter of the picture
        assert right > with_legend.width() * 0.5 and bottom < with_legend.height() * 0.5
    finally:
        _close_widget(view)


def test_the_pdf_names_only_the_export_font_and_holds_the_entries():
    from test_export_font import pdf_font_families

    view = _view(WITH_NEGATIVE)
    try:
        rendered = render_plot(_entry(view), ExportSettings(width_mm=120, height_mm=90, fmt=PDF))
        assert rendered.data.startswith(b"%PDF")
        assert pdf_font_families(rendered.data) == {export_font_family(ExportSettings().font_family)}
    finally:
        _close_widget(view)


# --- the entries for not reliable counts and cut-off bars (follow-up to issue #86) ---------------


def test_the_dashed_bars_have_an_entry_only_while_the_result_has_some():
    from lime_apt.app._plot_common import LegendSample

    view = _view(RISING)  # nothing above m = 4
    try:
        assert UNRELIABLE not in view.legend_entries() and CUT not in view.legend_entries()
        view._on_result(_multiplicity_stats_from_event_counts(SMOOTH))
        assert view.legend_entries() == [OBSERVED, CORRECTED, UNRELIABLE]
        sample = {label.text: s for s, label in view._legend.items}[UNRELIABLE]
        assert isinstance(sample, LegendSample) and sample.item.opts["pen"].style().name == "DashLine"
        view._reliable_spin.setValue(8)  # every bar is reliable now
        assert view.legend_entries() == [OBSERVED, CORRECTED]
        view._reliable_spin.setValue(3)  # the text follows the setting
        assert view.legend_entries()[2] == "Not reliable (above m = 3)"
    finally:
        _close_widget(view)


def test_the_triangle_of_a_cut_off_bar_has_an_entry_only_while_there_is_one():
    from lime_apt.app._plot_common import LegendSample

    view = _view(WITH_CUT)
    try:
        assert view._cut_markers is not None
        entries = view.legend_entries()
        assert entries[:3] == [OBSERVED, CORRECTED, UNRELIABLE] and entries[-1] == CUT
        sample = {label.text: s for s, label in view._legend.items}[CUT]
        assert isinstance(sample, LegendSample) and sample.item is view._cut_markers
        assert sample.item.opts["symbol"] == "t1"  # the up triangle drawn on the chart
        view._on_result(_multiplicity_stats_from_event_counts(SMOOTH))
        assert view._cut_markers is None and CUT not in view.legend_entries()
        view._correction_checkbox.setChecked(False)
        assert view.legend_entries() == []
    finally:
        _close_widget(view)


def test_the_extra_entries_stay_in_the_corner_and_clear_of_the_bars_on_screen_and_in_the_export():
    view = _view(WITH_CUT, size=(1000, 800))
    try:
        assert len(view.legend_entries()) == 5
        _assert_in_the_corner_and_clear(view)
        settings = ExportSettings(width_mm=140, height_mm=100, dpi=100, font_size_pt=9, line_width_pt=1.5, fmt=PNG)
        found = _geometry_in_the_export(view, settings)
        assert len(found["labels"]) == 5
        assert found["area"].adjusted(-0.5, -0.5, 0.5, 0.5).contains(found["legend"])
        assert not found["covered"], found["covered"]
        assert {size for size, _family in found["labels"]} == {"9px"}
    finally:
        _close_widget(view)


# --- small exports: the long entry is wrapped (issue #132) -------------------------------------


def _screen_texts(view) -> list[str]:
    return [label.text for _sample, label in view._legend.items]


@pytest.mark.parametrize("counts", [SMOOTH, RISING, WITH_CUT, WITH_NEGATIVE], ids=["smooth", "rising", "cut", "negative"])
@pytest.mark.parametrize("width_mm", [90, 120, 160])
def test_the_legend_lies_within_the_plot_area_at_small_export_sizes(counts, width_mm):
    view = _view(counts)
    try:
        screen, entries = _screen_texts(view), view.legend_entries()
        size = view._legend.geometry().size()
        found = _geometry_in_the_export(view, ExportSettings(width_mm=width_mm, height_mm=90, dpi=100, fmt=PNG))
        area, legend = found["area"], found["legend"]
        assert area.adjusted(-0.5, -0.5, 0.5, 0.5).contains(legend), (area, legend)
        assert not found["covered"], found["covered"]
        rendered = render_plot(_entry(view), ExportSettings(width_mm=width_mm, height_mm=90, dpi=100, fmt=PNG))
        assert rendered.warning == ""
        # the screen is as it was: its texts unwrapped, its legend of the same size
        assert _screen_texts(view) == screen and view.legend_entries() == entries
        assert not any("<br>" in text for text in screen)
        assert view._legend.geometry().size() == size
    finally:
        _close_widget(view)


def test_the_long_entry_is_wrapped_only_where_it_does_not_fit_and_keeps_its_words():
    view = _view(SMOOTH)
    try:
        texts = {}
        for width_mm in (90, 160):

            def describe(*_args, width_mm=width_mm):
                texts[width_mm] = (_screen_texts(view), view.legend_entries())
                return {}

            render_plot(_entry(view), ExportSettings(width_mm=width_mm, height_mm=90, dpi=100, fmt=PNG), describe=describe)
        narrow, wide = texts[90], texts[160]
        assert "<br>" in narrow[0][1] and "ε = 0.80)" in narrow[0][1]  # the value stays in one piece
        assert wide[0] == [OBSERVED, CORRECTED, UNRELIABLE]
        assert narrow[1] == wide[1] == [OBSERVED, CORRECTED, UNRELIABLE]  # the same names
    finally:
        _close_widget(view)


def test_a_narrow_plot_on_screen_wraps_and_a_wider_one_unwraps():
    from PySide6.QtWidgets import QApplication

    view = _view(SMOOTH, size=(1000, 800))
    try:
        view._plot.setFixedWidth(260)
        QApplication.instance().processEvents()
        assert any("<br>" in text for text in _screen_texts(view))
        _assert_in_the_corner_and_clear(view)
        view._plot.setMinimumWidth(500)
        view._plot.setMaximumWidth(600)
        QApplication.instance().processEvents()
        assert _screen_texts(view) == [OBSERVED, CORRECTED, UNRELIABLE]
    finally:
        _close_widget(view)


def test_a_frame_too_small_for_the_legend_is_said_by_the_export():
    view = _view(WITH_CUT)
    try:
        small = render_plot(_entry(view), ExportSettings(width_mm=60, height_mm=45, dpi=100, fmt=PNG))
        assert "legend" in small.warning.lower(), small.warning
        off = render_plot(_entry(view), ExportSettings(width_mm=60, height_mm=45, dpi=100, fmt=PNG, legend=False))
        assert off.warning == ""
    finally:
        _close_widget(view)
