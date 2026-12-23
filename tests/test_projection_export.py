"""Export of the maps of a projection (issues #72, #76): equal scales on the page, and metadata
that name the projection.

The exported plot area (the ViewBox) of a 2D PME map and of the field's top or side map has the
aspect of the range it is to show, so a nanometre across is as long as a nanometre up *and* the
range shown is the range asked for. Equal scales alone would not tell: the ViewBox is aspect
locked, so a square plot area keeps them too, by widening the range -- a side view then stands in
a square of empty margins (checked by forcing a square area: the side views fail the range check).
The field's detector map stays square. Measured while the plot is laid out for the export
(`describe` is called then).
"""

from __future__ import annotations

import pytest
from test_pme_map_view import _choose, _settle, _view
from test_volume_view_cancel import _app

pytest.importorskip("PySide6")


def _exported_view_box(entry, settings):
    """(width, height, x range, y range) of the entry's ViewBox as laid out for the export."""
    from lime_apt.app._plot_export import _plot_items_of, render_plot

    seen = {}
    view_box = _plot_items_of(entry.item)[0].getViewBox()

    def describe(*_args):
        (x0, x1), (y0, y1) = view_box.viewRange()
        (tx0, tx1), (ty0, ty1) = view_box.state["targetRange"]
        seen.update(
            width=view_box.width(), height=view_box.height(), dx=x1 - x0, dy=y1 - y0, target_dx=tx1 - tx0, target_dy=ty1 - ty0
        )
        return {}

    render_plot(entry, settings, measure_only=True, describe=describe)
    return seen


def _assert_equal_scales_on_the_range_asked_for(seen):
    assert seen["dx"] / seen["width"] == pytest.approx(seen["dy"] / seen["height"], rel=2e-3), seen
    assert seen["dx"] == pytest.approx(seen["target_dx"], rel=2e-3), seen
    assert seen["dy"] == pytest.approx(seen["target_dy"], rel=2e-3), seen


def _entry(view, title):
    from lime_apt.app._plot_export import exportable_plots

    return next(e for e in exportable_plots(view) if e.title == title)


@pytest.mark.parametrize("view_name, theta", [("top", 0.0), ("side", 0.0), ("side", 90.0), ("side", 37.0)])
def test_the_pme_map_is_exported_on_equal_scales(tmp_path, view_name, theta):
    from test_app import _close_widget

    from lime_apt.app._plot_export import ExportSettings, plot_metadata

    app = _app()
    view = _view(tmp_path)
    try:
        _settle(app, view)
        view._projection.theta_spin.setValue(theta)
        _choose(view._projection.view_combo, view_name)
        _choose(view._display_combo, "2d")
        _settle(app, view)
        entry = _entry(view, "2D map")
        assert entry.square and entry.aspect_locked()
        for width_mm, height_mm in ((120.0, 90.0), (60.0, 150.0)):
            _assert_equal_scales_on_the_range_asked_for(
                _exported_view_box(entry, ExportSettings(width_mm=width_mm, height_mm=height_mm))
            )
        parameters = plot_metadata(entry, ExportSettings())["Parameters"]
        assert parameters["Display"] == "2D" and parameters["Pixel size [nm]"] == 10.0
        assert parameters["Ions"] == "All ions" and parameters["Minimum occupancy [ions]"] == 5
        assert parameters["View"] == ("top (x–y)" if view_name == "top" else "side")
        if view_name == "side":
            assert parameters["θ [°]"] == theta
        assert "PME fraction per pixel" in parameters
        # the 3D image's parameters are not the map's: no opacity in it
        assert "Opacity [%]" not in parameters and "Opacity" not in parameters
    finally:
        _close_widget(view)


def test_the_field_map_is_square_on_the_detector_and_on_equal_scales_for_a_projection(tmp_path):
    from test_app import _close_widget, _wait_until_idle
    from test_field_projection_view import _setup, _side, _start

    from lime_apt.app._plot_export import ExportSettings, plot_metadata

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        # one plot for the detector map and the maps of a projection: its name says neither (issue #118)
        entry = _entry(view, "Field map")
        assert entry.square and not entry.aspect_locked() and entry.view_box_aspect() == 1.0
        seen = _exported_view_box(entry, ExportSettings(width_mm=120.0, height_mm=90.0))
        assert seen["width"] == pytest.approx(seen["height"], abs=0.05)
        _side(view, 37.0)
        _wait_until_idle(app, view)
        assert entry.aspect_locked()
        seen = _exported_view_box(entry, ExportSettings(width_mm=120.0, height_mm=90.0))
        _assert_equal_scales_on_the_range_asked_for(seen)
        assert abs(seen["width"] / seen["height"] - 1.0) > 0.05  # this side view is not square
        parameters = plot_metadata(entry, ExportSettings())["Parameters"]
        assert parameters["Map view"] == "side, θ = 37°" and parameters["θ [°]"] == 37.0
        assert "Detector" not in plot_metadata(entry, ExportSettings())["Plot"]["plot"]
        assert parameters["Pixel size [nm]"] == 5.0 and parameters["Pair"]
    finally:
        _close_widget(view)
