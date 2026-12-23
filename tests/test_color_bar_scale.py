"""The scale of a color bar follows its limits (issue #121).

After a change of the limits -- a marker released, a value typed, "auto", a click on the bar -- the
bar's scale runs exactly from the lower to the upper limit, the markers sitting at the bar's frame
margin from its ends (about 4 % and 96 %), as they always did with "Fix range 0-1"; while a marker is
dragged the scale stays fixed, so the marker does not run away under the cursor. It holds on every
scale (log counts, centered, linear, linear with hard limits), in `ColorLevelsControl` itself and in
every view that has a color bar.
"""

from __future__ import annotations

import pytest
from test_app import _close_color_levels_control, _close_widget
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

TOLERANCE = 0.002  # the markers' fractions of the bar against the margin's formula


def _fractions(bar):
    """Where the two markers sit on the bar, as a fraction of its length (0 the bottom end)."""
    view_lo, view_hi = bar.getViewBox().viewRange()[1]
    lo, hi = bar.levels()
    return (lo - view_lo) / (view_hi - view_lo), (hi - view_lo) / (view_hi - view_lo)


def _expected(bar):
    """The fractions the markers have when the bar's scale is exactly the limits: the frame margin only
    (`RangeColorBarItem.margin_for_span`), the same as with "Fix range 0-1"."""
    lo, hi = bar.levels()
    margin = bar.margin_for_span(hi - lo)
    fraction = margin / (hi - lo + 2 * margin)
    return fraction, 1 - fraction


def _assert_scale_is_the_limits(bar, tolerance=TOLERANCE):
    lo, hi = _fractions(bar)
    want_lo, want_hi = _expected(bar)
    assert lo == pytest.approx(want_lo, abs=tolerance) and hi == pytest.approx(want_hi, abs=tolerance), (lo, hi)
    assert 0.0 < lo < 0.1 and 0.9 < hi < 1.0, (lo, hi)  # near the ends, not at 5 %/95 % of a wider scale
    assert bar.display_range() == pytest.approx(bar.levels(), rel=1e-9, abs=1e-9)  # the scale is the limits


def _bare(scale, **kwargs):
    from lime_apt.app._color_levels_common import ColorLevelsControl, RangeColorBarItem

    _app()
    bar = RangeColorBarItem(colorMapMenu=False)
    control = ColorLevelsControl(bar)
    control.set_scale(scale, **kwargs)
    return bar, control


SCALES = ["log_counts", "symmetric", "linear", "linear_limited"]


def _make(kind):
    from lime_apt.app._color_levels_common import LINEAR, LOG_COUNTS, SYMMETRIC

    if kind == "log_counts":
        bar, control = _bare(LOG_COUNTS)
        control.set_auto_levels(0.0, 3.0)
    elif kind == "symmetric":
        bar, control = _bare(SYMMETRIC, center=1.0)
        control.set_auto_levels(-4.0, 6.0)
    elif kind == "linear":
        bar, control = _bare(LINEAR, decimals=3)
        control.set_auto_levels(-0.8, 1.7)
    else:
        bar, control = _bare(LINEAR, decimals=3)
        control.set_limits(0.0, 1.0)
        control.set_auto_levels(0.2, 0.7)
    return bar, control


def _drag_to(control, index, value):
    """A drag of handle `index` to `value` as the bar reports it: moved a few times, then released."""
    lo, hi = control.levels()
    for step in range(1, 4):
        control._on_handle_moved(index, (lo if index == 0 else hi) + (value - (lo if index == 0 else hi)) * step / 3)
    control._on_handle_released(index, value)


@pytest.mark.parametrize("kind", SCALES)
def test_the_scale_follows_the_automatic_range(kind):
    bar, control = _make(kind)
    try:
        _assert_scale_is_the_limits(bar)
    finally:
        _close_color_levels_control(control)


@pytest.mark.parametrize("kind", SCALES)
def test_the_scale_follows_a_value_typed_in_a_field_and_auto_sets_it_back(kind):
    bar, control = _make(kind)
    try:
        if kind == "symmetric":
            control.half_width_spin.setValue(1.5)
        elif kind == "log_counts":
            control.max_spin.setValue(20.0)
        elif kind == "linear":
            control.max_spin.setValue(0.5)
        else:
            control.max_spin.setValue(0.4)
        _assert_scale_is_the_limits(bar)
        control.reset_to_auto()
        _assert_scale_is_the_limits(bar)
        # the markers are at the levels in effect
        if kind == "linear_limited":
            assert bar.levels() == pytest.approx((0.2, 0.7))
    finally:
        _close_color_levels_control(control)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("kind", SCALES)
def test_the_scale_follows_a_marker_released(kind, index):
    bar, control = _make(kind)
    try:
        lo, hi = control.levels()
        span = hi - lo
        # inwards: the range gets narrower, the bar's scale with it
        value = lo + 0.30 * span if index == 0 else hi - 0.30 * span
        if kind == "symmetric":
            value = control._center + (hi - control._center) * 0.6 * (1 if index == 1 else -1)
        _drag_to(control, index, value)
        new_lo, new_hi = control.levels()
        assert (new_hi - new_lo) < span
        _assert_scale_is_the_limits(bar)
    finally:
        _close_color_levels_control(control)


@pytest.mark.parametrize("kind", SCALES)
def test_the_scale_does_not_change_while_a_marker_is_dragged(kind):
    bar, control = _make(kind)
    try:
        before_range = bar.getViewBox().viewRange()[1]
        before_display = bar.display_range()
        lo, hi = control.levels()
        for fraction in (0.9, 0.7, 0.5, 0.3):  # the upper marker moves down, step by step
            control._on_handle_moved(1, lo + (hi - lo) * fraction)
            assert bar.getViewBox().viewRange()[1] == before_range, fraction
            assert bar.display_range() == before_display, fraction
    finally:
        _close_color_levels_control(control)


@pytest.mark.parametrize("kind", ["log_counts", "linear"])
def test_a_marker_can_be_dragged_a_little_beyond_the_current_range_and_the_bar_then_widens(kind):
    """The room beyond the markers is the frame margin of the bar only (about 4 %), so one drag widens the
    range by a little at most; the next scale is exactly the new limits again, and another drag goes on."""
    bar, control = _make(kind)
    try:
        spans = []
        for _ in range(3):
            lo, hi = control.levels()
            spans.append(hi - lo)
            _drag_to(control, 1, hi + 0.01 * (hi - lo))
            assert control.levels()[1] > hi
            _assert_scale_is_the_limits(bar)
        assert spans[0] < spans[1] < spans[2]
    finally:
        _close_color_levels_control(control)


def test_any_range_has_its_markers_where_fix_range_0_1_has_them():
    """A quantity limited to 0..1 (the 3D views) cannot show room beyond its limits: with the markers at the
    limits (what "Fix range 0-1" sets) the bar ends there, the markers within its frame margin of the ends;
    every other range sits at the same place, the scale being exactly the limits."""
    bar, control = _make("linear_limited")
    try:
        control.reset_to_auto()
        control.set_auto_levels(0.0, 1.0)
        fixed = _fractions(bar)
        assert 0.0 <= fixed[0] <= 0.06 and 0.94 <= fixed[1] <= 1.0, fixed
        assert bar.levels() == pytest.approx((0.0, 1.0))
        control.set_auto_levels(0.25, 0.5)
        _assert_scale_is_the_limits(bar)
        assert _fractions(bar) == pytest.approx(fixed, abs=1e-9)
    finally:
        _close_color_levels_control(control)


def test_the_handles_can_still_be_moved_to_the_ends_of_the_bar_they_are_bounded_by():
    """The handles' bounds are the bar's: a handle never leaves the bar (the frame margin)."""
    bar, control = _make("linear")
    try:
        view_lo, view_hi = bar.getViewBox().viewRange()[1]
        for line in bar.handles:
            lower, upper = line.bounds()
            assert view_lo - 1e-9 <= lower <= upper <= view_hi + 1e-9
        _, hi = control.levels()
        upper_bounds = bar.handles[1].bounds()
        assert upper_bounds[1] > hi  # some room to widen
    finally:
        _close_color_levels_control(control)


# --- every view with a color bar -----------------------------------------------------------------

# (module, class name, attribute of the `ColorLevelsControl`, attribute of its bar)
VIEWS = [
    ("coevaporation_view", "CoevaporationView", "_matrix_color_levels", "_matrix_color_bar"),
    ("correlations_view", "CorrelationsView", "_color_levels", "_color_bar"),
    ("detector_view", "DeadTimeView", "_color_levels", "_color_bar"),
    ("field_view", "FieldView", "_color_levels", "_color_bar"),
    ("interface_view", "InterfaceView", "_color_levels", "_color_bar"),
    ("pme_volume_view", "PmeVolumeView", "_color_levels", "_color_bar"),
    ("pme_volume_view", "PmeVolumeView", "_map_levels", "_map_bar"),
    ("saxey_view", "SaxeyView", "_color_levels", "_color_bar"),
    ("succession_view", "SuccessionView", "_color_levels", "_color_bar"),
]


def _view(tmp_path, module, name):
    import importlib

    app = _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    view.resize(1400, 1000)
    view.show()
    view.set_dataset(_dataset(tmp_path))
    _pump_until_idle(app)
    return view


@pytest.mark.parametrize("module, name, levels_attr, bar_attr", VIEWS, ids=[f"{n}.{a}" for _, n, a, _b in VIEWS])
def test_every_color_bar_of_every_view_follows_its_limits_and_holds_while_dragging(
    tmp_path, module, name, levels_attr, bar_attr
):
    view = _view(tmp_path, module, name)
    try:
        control, bar = getattr(view, levels_attr), getattr(view, bar_attr)
        if control._auto is None:  # this view has no result on the synthetic data: give it an "auto" range
            from lime_apt.app._color_levels_common import LOG_COUNTS, SYMMETRIC

            scale = control.scale()[0]
            control.set_auto_levels(*((0.0, 3.0) if scale == LOG_COUNTS else (-4.0, 4.0) if scale == SYMMETRIC else (0.1, 0.9)))
        assert control.levels() is not None
        # a release moves the upper marker inwards: the scale follows (exactly the limits)
        lo, hi = control.levels()
        if control.symmetric:
            value = control._center + 0.5 * (hi - control._center)
        else:
            value = hi - 0.35 * (hi - lo)
        view_range = bar.getViewBox().viewRange()[1]
        control._on_handle_moved(1, value)
        assert bar.getViewBox().viewRange()[1] == view_range  # fixed while dragging
        control._on_handle_released(1, value)
        _assert_scale_is_the_limits(bar)
        # "auto" sets it back
        control.reset_to_auto()
        _assert_scale_is_the_limits(bar)
    finally:
        _pump_until_idle(_app())
        _close_widget(view)


def test_fixing_the_range_to_0_1_keeps_the_markers_in_the_bar(tmp_path):
    """"Fix range 0-1" makes "auto" the full 0..1; the limits of the 3D views stop the scale there."""
    view = _view(tmp_path, "pme_volume_view", "PmeVolumeView")
    try:
        view._fixed_range_checkbox.setChecked(True)
        _pump_until_idle(_app())
        bar = view._color_bar
        assert bar.levels() == pytest.approx((0.0, 1.0))
        f_lo, f_hi = _fractions(bar)
        assert 0.0 <= f_lo <= 0.06 and 0.94 <= f_hi <= 1.0, (f_lo, f_hi)
        view._fixed_range_checkbox.setChecked(False)
        _pump_until_idle(_app())
        f_lo, f_hi = _fractions(bar)
        assert 0.0 <= f_lo < f_hi <= 1.0
    finally:
        _pump_until_idle(_app())
        _close_widget(view)


def test_every_view_with_a_color_bar_is_in_the_list():
    """A new `ColorLevelsControl` in a view is added to `VIEWS` above."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "src" / "lime_apt" / "app"
    found = set()
    for path in root.glob("*.py"):
        for match in re.finditer(r"self\.(\w+) = ColorLevelsControl\(", path.read_text(encoding="utf-8")):
            found.add((path.stem, match.group(1)))
    listed = {(module, attr) for module, _n, attr, _b in VIEWS}
    assert found == listed
