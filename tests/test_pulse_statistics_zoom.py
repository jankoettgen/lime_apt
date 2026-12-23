"""Pulse statistics: zoom and an adjustable bin width (issue #120).

The plot zooms like the mass spectrum's (rectangle zoom, zoom along an axis, Ctrl + wheel, right-button
pan, "Reset zoom" or a double-click), and the bin width of "pulses since previous event" is a remembered
setting. Its default ("auto") is today's width, bit for bit: one pulse per bin, or the width that keeps
the histogram within `_MAX_BINS` bins.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

MAX_BINS = 500


def _reference_histogram(pulse_gaps):
    """The histogram before issue #120, copied here so the default stays the one that was."""
    if pulse_gaps.size == 0:
        return np.array([0.0, 1.0]), np.array([0])
    max_gap = int(pulse_gaps.max())
    bin_width = max(1, math.ceil((max_gap + 1) / MAX_BINS))
    edges = np.arange(0, max_gap + bin_width + 1, bin_width, dtype=np.float64)
    counts, edges = np.histogram(pulse_gaps, bins=edges)
    return edges, counts


GAPS = {
    "empty": np.array([], dtype=np.int64),
    "small": np.array([1, 1, 2, 5, 5, 5, 9, 40]),
    "capped": np.array([1, 2, 3, 999, 1000, 2500, 40_000, 40_001, 7]),
    "random": np.random.default_rng(3).geometric(0.02, size=20_000),
}


@pytest.mark.parametrize("name", list(GAPS))
@pytest.mark.parametrize("bin_width", [None, 0])
def test_the_default_histogram_is_the_one_before_the_setting(name, bin_width):
    from lime_apt.app.pulse_statistics_view import _pulse_gap_histogram

    edges, counts = _pulse_gap_histogram(GAPS[name], bin_width)
    ref_edges, ref_counts = _reference_histogram(GAPS[name])
    assert edges.dtype == ref_edges.dtype and counts.dtype == ref_counts.dtype
    assert np.array_equal(edges, ref_edges) and np.array_equal(counts, ref_counts)


def test_a_chosen_width_sets_the_bins_and_never_goes_below_the_cap():
    from lime_apt.app.pulse_statistics_view import _pulse_gap_histogram

    gaps = GAPS["random"]
    edges, counts = _pulse_gap_histogram(gaps, 7)
    assert np.all(np.diff(edges) == 7) and edges[0] == 0
    assert int(counts.sum()) == gaps.size
    assert edges[-1] > gaps.max()  # the last gap is in a bin
    # A width below what keeps the histogram within the bin cap is raised to it: one outlier gap of
    # 40 000 pulses with a width of 1 would be 40 000 steps.
    capped = GAPS["capped"]
    edges, counts = _pulse_gap_histogram(capped, 1)
    ref_edges, _ = _reference_histogram(capped)
    assert np.array_equal(edges, ref_edges)
    assert counts.size <= MAX_BINS + 1
    edges, _ = _pulse_gap_histogram(capped, 500)
    assert np.all(np.diff(edges) == 500)


def _built(tmp_path):
    from lime_apt.app.pulse_statistics_view import PulseStatisticsView

    app = _app()
    view = PulseStatisticsView()
    view.resize(1200, 800)
    view.show()
    view.set_dataset(_dataset(tmp_path))
    _pump_until_idle(app)
    return view


def _shut(view):
    _pump_until_idle(_app())
    _close_widget(view)


def _shown_curve(view):
    # the plot's y axis is logarithmic: `getData` has log10 of the counts, `xData`/`yData` the data given
    return np.asarray(view._curve.xData), np.asarray(view._curve.yData)


def test_the_view_shows_todays_histogram_at_the_default_width(tmp_path):
    view = _built(tmp_path)
    try:
        gaps = view._result.pulse_gaps
        ref_edges, ref_counts = _reference_histogram(gaps)
        x, y = _shown_curve(view)
        assert np.array_equal(x, ref_edges)
        assert np.array_equal(y, ref_counts)
        assert view._bin_width_spin.value() == 0 and view._bin_width_spin.text() == "auto"
        assert view.plot_parameters()["bin width [pulses]"] == float(ref_edges[1] - ref_edges[0])
    finally:
        _shut(view)


def test_the_bin_width_setting_rebins_the_curve_and_the_exported_parameter(tmp_path):
    view = _built(tmp_path)
    try:
        view._bin_width_spin.setValue(6)
        _pump_until_idle(_app())
        x, y = _shown_curve(view)
        assert np.all(np.diff(x) == 6)
        assert int(y.sum()) == view._result.pulse_gaps.size
        assert view.plot_parameters()["bin width [pulses]"] == 6.0
        view._bin_width_spin.setValue(0)
        _pump_until_idle(_app())
        ref_edges, _ = _reference_histogram(view._result.pulse_gaps)
        assert np.array_equal(_shown_curve(view)[0], ref_edges)
    finally:
        _shut(view)


def test_the_bin_width_is_remembered_and_reset(tmp_path):
    from lime_apt.app.pulse_statistics_view import PulseStatisticsView

    view = _built(tmp_path)
    second = None
    try:
        view._bin_width_spin.setValue(4)
        _pump_until_idle(_app())
        _shut(view)
        view = None
        second = PulseStatisticsView()
        assert second._bin_width_spin.value() == 4
        second._view_settings.reset()
        assert second._bin_width_spin.value() == 0
    finally:
        if second is not None:
            _shut(second)
        if view is not None:
            _shut(view)


def test_the_view_remembers_exactly_the_bin_width():
    from lime_apt.app.pulse_statistics_view import PulseStatisticsView

    _app()
    view = PulseStatisticsView()
    try:
        assert set(view._view_settings.names()) == {"bin_width"}
    finally:
        _close_widget(view)


def test_the_plot_zooms_like_the_mass_spectrum(tmp_path):
    """Rectangle zoom, zoom along either axis, a "Reset zoom" button and a double-click."""
    import pyqtgraph as pg

    from lime_apt.app._plot_common import ZoomAxisItem

    view = _built(tmp_path)
    try:
        view_box = view._plot.getViewBox()
        assert view_box.state["mouseMode"] == pg.ViewBox.RectMode
        assert isinstance(view._plot.getAxis("bottom"), ZoomAxisItem)
        assert isinstance(view._plot.getAxis("left"), ZoomAxisItem)
        x0, x1 = view_box.viewRange()[0]
        # a zoom as the rubber band makes it
        view_box.setXRange(x0 + 2, x0 + 5, padding=0)
        zoomed = view_box.viewRange()[0]
        assert zoomed[1] - zoomed[0] < (x1 - x0)
        view._reset_zoom_button.click()
        restored = view_box.viewRange()[0]
        assert restored[0] <= x0 + 1e-6 and restored[1] >= x1 - 1e-6
        assert view._reset_zoom_button.toolTip()
    finally:
        _shut(view)


def test_zoom_stays_when_the_bin_width_changes_only_as_a_reset_to_the_new_range(tmp_path):
    """A new bin width draws a new curve: the view shows its whole range again."""
    view = _built(tmp_path)
    try:
        view_box = view._plot.getViewBox()
        view_box.setXRange(1, 3, padding=0)
        view._bin_width_spin.setValue(3)
        _pump_until_idle(_app())
        x, _ = _shown_curve(view)
        lo, hi = view_box.viewRange()[0]
        assert lo <= x[0] + 1e-9 and hi >= x[-1] - 1e-9
    finally:
        _shut(view)


def test_the_explanation_and_the_controls_are_documented(tmp_path):
    view = _built(tmp_path)
    try:
        assert view._bin_width_spin.toolTip() and "auto" in view._bin_width_spin.toolTip()
        assert view._plot.toolTip()
    finally:
        _shut(view)
