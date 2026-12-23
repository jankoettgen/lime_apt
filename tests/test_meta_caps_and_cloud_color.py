"""Meta analysis: caps on the error bars and the color of the local points with several pairs (issue #128).

Both are remembered switches whose default is the plot as before: no caps, the local points in the
color of their measurement. The caps are markers of a fixed size on screen (pyqtgraph's `beam` is in
data units, of x for the vertical bars and of y for the horizontal ones), drawn on screen and in an
export alike, and left out of "Export data…" (a hint, not data).
"""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_meta_analysis_view import (  # noqa: F401
    _means_items,
    _pair_view,
    _view_with,
    files,
    pair_files,
)

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _caps(view):
    import pyqtgraph as pg

    items = view._plot.getPlotItem().items
    return [i for i in items if isinstance(i, pg.ScatterPlotItem) and i.opts["symbol"] in ("_", "|") and i.isVisible()]


def _clouds(view):
    import pyqtgraph as pg

    return [i for i in view._plot.getPlotItem().items if isinstance(i, pg.ScatterPlotItem) and i.zValue() == 1]


def test_caps_are_off_by_default_and_sit_at_the_ends_of_every_error_bar(files):  # noqa: F811
    import pyqtgraph as pg

    from lime_apt.app._plot_data import _annotation
    from lime_apt.app.meta_analysis_view import CAP_SIZE

    _, view = _view_with(files)
    try:
        assert not view._caps_check.isChecked() and not _caps(view)
        assert view.plot_parameters()["Error bar caps"] is False
        view._caps_check.setChecked(True)
        caps = _caps(view)
        bars = [i for i in view._plot.getPlotItem().items if isinstance(i, pg.ErrorBarItem)]
        assert bars and len(caps) == 2 * len(bars)  # "_" at y ± ye and "|" at x ± xe of every mean
        ends = {(round(float(x), 9), round(float(y), 9)) for c in caps for x, y in zip(*c.getData(), strict=True)}
        for bar in bars:
            x, y = float(bar.opts["x"][0]), float(bar.opts["y"][0])
            half_h, half_w = float(bar.opts["height"][0]) / 2, float(bar.opts["width"][0]) / 2
            for end in ((x, y - half_h), (x, y + half_h), (x - half_w, y), (x + half_w, y)):
                assert (round(end[0], 9), round(end[1], 9)) in ends
        for cap in caps:
            assert cap.opts["size"] == CAP_SIZE and _annotation(cap)["exclude"]
            assert cap.opts["pen"].color().getRgb()[:3] in {b.opts["pen"].color().getRgb()[:3] for b in bars}
        assert view.plot_parameters()["Error bar caps"] is True
        view._error_bars_check.setChecked(False)  # no bars: no caps, and the switch is off for now
        assert not _caps(view) and not view._caps_check.isEnabled()
        view._error_bars_check.setChecked(True)
        assert _caps(view) and view._caps_check.isEnabled()
    finally:
        _close_widget(view)


def test_an_export_draws_the_caps_as_the_screen_does(files):  # noqa: F811
    from lime_apt.app._plot_export import ExportSettings, exportable_plots, render_plot

    _, view = _view_with(files)
    try:
        view._caps_check.setChecked(True)
        on_screen = len(_caps(view))
        seen = {}

        def describe(*_args):
            seen["caps"] = len(_caps(view))
            return {}

        (entry,) = exportable_plots(view)
        render_plot(entry, ExportSettings(width_mm=120.0, height_mm=80.0, dpi=150), describe=describe)
        assert on_screen > 0 and seen["caps"] == on_screen and len(_caps(view)) == on_screen
    finally:
        _close_widget(view)


def test_the_switches_are_remembered_and_saved_in_the_session(files, tmp_path):  # noqa: F811
    from lime_apt.app.meta_analysis_view import LOCAL_COLOR_SERIES, MetaAnalysisView

    _, view = _view_with(files, compute=False)
    try:
        view._caps_check.setChecked(True)
        view._cloud_color_combo.setCurrentIndex(view._cloud_color_combo.findData(LOCAL_COLOR_SERIES))
        assert view.plot_choices()["error_bar_caps"] is True
        assert view.plot_choices()["local_points_color"] == LOCAL_COLOR_SERIES
        path = tmp_path / "s.limecompare"
        view.save_session(path)
    finally:
        _close_widget(view)
    again = MetaAnalysisView()  # the remembered settings of the view
    try:
        assert again._caps_check.isChecked() and again._cloud_color_combo.currentData() == LOCAL_COLOR_SERIES
        again._view_settings.reset()
        assert not again._caps_check.isChecked() and again._cloud_color_combo.currentData() == "measurement"
        again.open_session(path)  # and those of the session
        assert again._caps_check.isChecked() and again._cloud_color_combo.currentData() == LOCAL_COLOR_SERIES
        again._view_settings.reset()
    finally:
        _close_widget(again)


def test_the_local_points_take_the_color_of_their_series_on_request(pair_files):  # noqa: F811
    from lime_apt.app.meta_analysis_view import LOCAL_COLOR_SERIES, series_colors

    _, view = _pair_view(pair_files, pairs=("Al:1", "Si:1"))
    try:
        view._clouds_check.setChecked(True)
        view._color_check.setChecked(False)  # a fixed color per measurement: different from the series'
        assert view._cloud_color_combo.isEnabled()
        means = {m.label: i.opts["brush"].color().getRgb()[:3] for m, i in zip(view.measurements(), _means_items(view), strict=False)}
        default = {c.opts["brush"].color().getRgb()[:3] for c in _clouds(view)}
        assert default and default <= set(means.values())  # each in its measurement's color
        view._cloud_color_combo.setCurrentIndex(view._cloud_color_combo.findData(LOCAL_COLOR_SERIES))
        by_series = {c.opts["brush"].color().getRgb()[:3] for c in _clouds(view)}
        assert by_series == set(series_colors()[:2])
        assert view.plot_parameters()["Local point color"] == "per series"
        view.set_pairs(["Al:1"])  # one pair: one series, the measurement's color, the choice off
        assert not view._cloud_color_combo.isEnabled()
        assert {c.opts["brush"].color().getRgb()[:3] for c in _clouds(view)} <= set(means.values())
        assert view.plot_parameters()["Local point color"] == "per measurement"
        view._view_settings.reset()
    finally:
        _close_widget(view)
