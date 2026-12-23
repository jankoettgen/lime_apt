"""The color bars of the two 3D views (issue #64): each handle moves its own bound only.

`PmeVolumeView` and `InterfaceView` use the 2D views' `RangeColorBarItem` on a linear scale
limited to 0..1: handles exactly at the bounds, the lower never above the upper, "Color min"/"max"
fields, and "Fix range to 0-1" choosing what "auto" (the reset, the double-click) is. A centered
scale (`SYMMETRIC`: the field view, Saxey significance, the matrices) keeps moving both handles
together: that is a property of the scale (`ColorLevelsControl.symmetric`), not of a view.
"""

from __future__ import annotations

import numpy as np
import pytest
from gui_helpers import show_at
from test_app import _close_widget, _drag_color_bar, _settle_layout

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

KINDS = ["pme", "interface"]


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _pme_view():
    from lime_apt.app.pme_volume_view import PmeVolumeView, PmeVolumeWorker

    x = np.array([0.1, 0.2, 0.3, 0.4, 2.1, 2.2, 2.3, 2.4])
    y = np.full(8, 0.1)
    z = np.full(8, 0.1)
    mult = np.array([2, 1, 1, 1, 2, 2, 2, 1])
    view = PmeVolumeView()
    results = []
    worker = PmeVolumeWorker(x, y, z, mult, 1.0, 1, 0, view._fixed_range_checkbox.isChecked())
    worker.finished_result.connect(results.append)
    worker.run()
    return view, results[0], view._plots_widget


def _interface_view():
    from lime_apt.app._gl_volume_common import scalar_field_index
    from lime_apt.app.interface_view import InterfaceResult, InterfaceView

    view = InterfaceView()
    n = 5
    field = np.linspace(0.25, 0.75, n**3).reshape(n, n, n)
    edges = np.arange(n + 1, dtype=float)
    idx, valid, lo, hi = scalar_field_index(field, *view._default_range())
    result = InterfaceResult(
        x_edges=edges, y_edges=edges, z_edges=edges, bin_size=1.0, field=field, idx=idx, valid=valid, lo=lo, hi=hi,
        points=np.zeros((0, 3)), axis_counts=np.zeros(3, dtype=int), plane=None, proxigram=None,
    )
    return view, result, view._side_widget


def _shown(kind):
    """(view, graphics widget of the bar, bar, control) with a result and the bar laid out."""
    _app()
    view, result, widget = _pme_view() if kind == "pme" else _interface_view()
    show_at(view, 1200, 900)
    view._on_result(result)
    bar, control = view._color_bar, view._color_levels
    _settle_layout(widget, bar)
    return view, widget, bar, control


@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("kind", KINDS)
def test_dragging_the_upper_handle_leaves_the_lower_bound_and_the_other_way_round(kind, fixed):
    view, widget, bar, control = _shown(kind)
    try:
        view._fixed_range_checkbox.setChecked(fixed)
        _settle_layout(widget, bar)
        assert not control.symmetric
        lo, hi = bar.levels()
        assert (lo, hi) == pytest.approx((0.0, 1.0) if fixed else (0.25, 0.75), abs=1e-6)

        released = _drag_color_bar(widget, bar, hi, hi - 0.15)
        new_lo, new_hi = bar.levels()
        assert new_lo == lo  # exactly: nothing moved it
        assert new_hi == pytest.approx(released, abs=0.01) and new_hi < hi

        _settle_layout(widget, bar)
        released = _drag_color_bar(widget, bar, new_lo, new_lo + 0.1)
        lo2, hi2 = bar.levels()
        assert hi2 == new_hi
        assert lo2 == pytest.approx(released, abs=0.01) and lo2 > new_lo

        # the volume follows the bar: the cached result carries the levels it is drawn with
        assert (view._last_result.lo, view._last_result.hi) == pytest.approx((lo2, hi2))
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", KINDS)
def test_the_lower_handle_never_goes_above_the_upper_and_nothing_leaves_zero_to_one(kind):
    view, widget, bar, _control = _shown(kind)
    try:
        view._fixed_range_checkbox.setChecked(False)
        _settle_layout(widget, bar)
        lo, hi = bar.levels()
        _drag_color_bar(widget, bar, lo, hi + 0.2)  # the lower handle dragged past the upper
        new_lo, new_hi = bar.levels()
        assert new_hi == hi
        assert new_lo < new_hi and new_hi - new_lo >= 0.005  # a small gap stays

        _settle_layout(widget, bar)
        _drag_color_bar(widget, bar, new_hi, 5.0)  # the upper one far above one
        assert bar.levels()[1] <= 1.0 + 1e-9
        _settle_layout(widget, bar)
        _drag_color_bar(widget, bar, bar.levels()[0], -5.0)
        assert bar.levels()[0] >= -1e-9
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", KINDS)
def test_fix_range_still_decides_what_auto_is_and_reset_goes_back_to_it(kind):
    view, widget, bar, control = _shown(kind)
    try:
        checkbox = view._fixed_range_checkbox
        assert checkbox.isChecked() and bar.levels() == pytest.approx((0.0, 1.0))
        assert control.is_auto()
        _drag_color_bar(widget, bar, 1.0, 0.7)
        assert not control.is_auto() and bar.levels()[1] < 0.8

        control.reset_to_auto()  # the context menu entry and the double-click
        assert bar.levels() == pytest.approx((0.0, 1.0)) and control.is_auto()
        assert (view._last_result.lo, view._last_result.hi) == pytest.approx((0.0, 1.0))

        _drag_color_bar(widget, bar, 1.0, 0.7)
        checkbox.setChecked(False)  # a new default: the data's own range, the dragged bound dropped
        assert bar.levels() == pytest.approx((0.25, 0.75)) and control.is_auto()
        assert "minimum and maximum" in control.describe()["color range set"]
        checkbox.setChecked(True)
        assert bar.levels() == pytest.approx((0.0, 1.0))
        assert "0 to 1" in control.describe()["color range set"]
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", KINDS)
def test_the_color_fields_show_auto_set_the_bounds_and_are_limited_to_zero_to_one(kind):
    view, _widget, bar, control = _shown(kind)
    try:
        assert not control.min_spin.isVisible()  # in a settings group, closed by default (issue #113)
        for group in view.settings_groups():
            group.set_expanded(True, remember=False)
        assert control.min_spin.isVisible() and control.max_spin.isVisible()
        assert not control.half_width_spin.isVisible()
        assert control.min_spin.text() == control.max_spin.text() == "auto"
        control.max_spin.setValue(0.6)
        assert bar.levels() == pytest.approx((0.0, 0.6))
        assert view._last_result.hi == pytest.approx(0.6) and view._last_result.lo == pytest.approx(0.0)
        control.min_spin.setValue(0.2)
        assert bar.levels() == pytest.approx((0.2, 0.6))
        control.max_spin.setValue(7.0)  # beyond the limit: the bound stops at 1
        assert bar.levels()[1] == pytest.approx(1.0) and control.max_spin.value() == pytest.approx(1.0)
        control.min_spin.setValue(control.min_spin.minimum())  # back to auto
        assert control.min_spin.text() == "auto"
        assert bar.levels()[0] == pytest.approx(0.0)
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", KINDS)
def test_the_export_records_the_color_range_in_data_units_and_what_auto_means(kind):
    from lime_apt.app._plot_export import _plot_section, exportable_plots

    view, _widget, _bar, control = _shown(kind)
    try:
        entry = next(e for e in exportable_plots(view) if e.title == "3D image")
        section = _plot_section(entry)
        assert section["color scale"] == "linear"
        assert section["color range"] == pytest.approx([0.0, 1.0])
        assert section["color range set"] == 'auto (0 to 1, "Fix range to 0-1")'
        control.max_spin.setValue(0.6)
        section = _plot_section(entry)
        assert section["color range"] == pytest.approx([0.0, 0.6])
        assert section["color range set"] == "by hand"
    finally:
        _close_widget(view)


@pytest.mark.parametrize("kind", KINDS)
def test_a_remembered_fix_range_is_kept_but_the_color_range_is_not(kind):
    """#55: "Fix range to 0-1" is a setting of the view and is remembered; the color bounds depend on
    the dataset and are not, and the reset button of the view brings the checkbox back."""
    from lime_apt.app._settings_common import make_settings

    _app()
    view = (_pme_view() if kind == "pme" else _interface_view())[0]
    try:
        view._fixed_range_checkbox.setChecked(False)
        view._view_settings.reset_button().click()
        assert view._fixed_range_checkbox.isChecked()
        view._color_levels.max_spin.setValue(0.6)
        stored = make_settings().allKeys()
        assert not [key for key in stored if "color" in key.lower() or "levels" in key.lower()], stored
    finally:
        _close_widget(view)


def test_a_centered_scale_keeps_moving_both_handles_and_other_scales_do_not():
    """Symmetric is a property of the scale: the field view (centered on zero) has it, the 3D views
    and the count scales do not; a drag of one handle of a symmetric bar sets the other mirrored."""
    from test_color_bar_ticks import _bar_in_a_plot, _close_color_levels_control

    from lime_apt.app._color_levels_common import LINEAR, LOG_COUNTS, SYMMETRIC
    from lime_apt.app.field_view import FieldView

    _app()
    field = FieldView()
    try:
        assert field._color_levels.scale()[0] == SYMMETRIC and field._color_levels.symmetric
    finally:
        _close_widget(field)

    widget, bar, control = _bar_in_a_plot(300, 0.0, 1.0)
    try:
        control.set_auto_levels(-1.0, 1.0)
        control.set_scale(SYMMETRIC, center=0.0)
        control.set_auto_levels(-1.0, 1.0)
        assert control.symmetric
        bar.handle_moved.emit(1, 0.5)
        assert bar.levels() == pytest.approx((-0.5, 0.5))  # the other handle mirrors
        bar.handle_released.emit(1, 0.5)
        assert control.levels() == pytest.approx((-0.5, 0.5))
        for scale in (LINEAR, LOG_COUNTS):
            control.set_scale(scale)
            control.set_auto_levels(0.0, 4.0)
            assert not control.symmetric
            bar.handle_moved.emit(1, 3.0)
            assert bar.levels() == pytest.approx((0.0, 3.0))  # only the upper bound moved
            bar.handle_released.emit(1, 3.0)
            bar.handle_released.emit(0, 1.0)
            assert control.levels() == pytest.approx((1.0, 3.0))
    finally:
        _close_color_levels_control(control)
        _close_widget(widget)
