"""The grid of the two 3D views (issue #65): an option "Grid", off by default and remembered; gray
lines on the three back faces of the bounding box, which follow the camera; spaced by a round
length, the scale bar's; depth-tested, so the sample hides them, and in the export."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_export_gl import (
    _app,
    _capture_layout,
    _gl_entry,
    _pme_view,
    _rgb,
    _sphere_view,
)

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

KINDS = {"pme": ("pme_volume_view", "PmeVolumeView"), "interface": ("interface_view", "InterfaceView")}


def _pump(seconds: float = 0.3) -> None:
    app = _app()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


@pytest.mark.parametrize("kind", list(KINDS))
def test_both_3d_views_have_a_grid_option_that_is_off_by_default(kind):
    import importlib

    module, name = KINDS[kind]
    _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    try:
        checkbox = view._grid_checkbox
        assert checkbox.text() == "Grid"
        assert not checkbox.isChecked()
        assert "back" in checkbox.toolTip() and "scale bar" in checkbox.toolTip()
        assert view.plot_parameters()["Grid"] is False
        assert not view._scene.grid_rod.visible()
    finally:
        _close_widget(view)


def _planes(segments: np.ndarray, bounds) -> set[tuple[str, str]]:
    """The faces of the box `bounds` the segments lie on: ("x", "lo") for x = x_lo, ..."""
    lo = np.array(bounds[0::2])
    hi = np.array(bounds[1::2])
    faces = set()
    for start, end in segments:
        on = [(axis, side) for k, axis in enumerate("xyz") for side, value in (("lo", lo[k]), ("hi", hi[k]))
              if abs(start[k] - value) < 1e-3 and abs(end[k] - value) < 1e-3]  # fmt: skip
        assert on, f"segment {start} -> {end} lies on no face of the box"
        faces.update(on)
    return faces


def test_the_grid_lies_on_the_three_back_faces_and_follows_the_camera(tmp_path):
    """Seen from +x, +y and +z the back faces are x = x_lo, y = y_lo, z = z_lo; turned to the
    opposite side, x_hi, y_hi and z_hi. The grid moves with the camera, without any action of
    the user's besides turning it."""
    view = _pme_view(tmp_path)
    try:
        scene = view._scene
        view._grid_checkbox.setChecked(True)
        bounds = view._bounds
        view._gl_view.setCameraPosition(elevation=30, azimuth=30)
        _pump()
        assert scene.grid_rod.visible()
        faces = _planes(scene.grid_segments, bounds)
        assert {f for f in faces if f[1] == "lo"} == {("x", "lo"), ("y", "lo"), ("z", "lo")}, faces
        view._gl_view.setCameraPosition(elevation=-30, azimuth=210)
        _pump()
        faces = _planes(scene.grid_segments, bounds)
        assert {f for f in faces if f[1] == "hi"} == {("x", "hi"), ("y", "hi"), ("z", "hi")}, faces
    finally:
        _close_widget(view)


def test_the_grid_spacing_is_a_round_length_and_the_scale_bars(tmp_path):
    """The lines stand at multiples of one round length (1, 2 or 5 x 10^n nm), the one the scale
    bar shows; a face's lines are spaced by it."""
    view = _pme_view(tmp_path)
    try:
        scene = view._scene
        view._grid_checkbox.setChecked(True)
        view._show_axes_checkbox.setChecked(False)
        _pump()
        spacing = scene.grid_spacing_nm
        mantissa = spacing / 10 ** math.floor(math.log10(spacing))
        assert min(abs(mantissa - m) for m in (1, 2, 5)) < 1e-9, spacing
        assert scene.scale_bar_label.text() == f"{spacing:g} nm"
        # Every coordinate a line is fixed at (not the face's own) is a multiple of the spacing.
        for start, end in scene.grid_segments:
            fixed = [k for k in range(3) if abs(start[k] - end[k]) < 1e-6]
            for k in fixed:
                bound = view._bounds[2 * k : 2 * k + 2]
                if min(abs(start[k] - b) for b in bound) < 1e-3:
                    continue  # the face's own plane
                assert abs(start[k] / spacing - round(start[k] / spacing)) < 1e-6, (start, end, spacing)
        extent = max(view._bounds[1] - view._bounds[0], view._bounds[3] - view._bounds[2], view._bounds[5] - view._bounds[4])
        assert 2 <= extent / spacing <= 10
    finally:
        _close_widget(view)


def test_the_grid_lines_are_a_fraction_of_the_line_width(tmp_path):
    from lime_apt.app._gl_volume_common import GRID_LINE_FRACTION

    view = _pme_view(tmp_path)
    try:
        view._grid_checkbox.setChecked(True)
        _pump()
        scene = view._scene
        assert 0 < GRID_LINE_FRACTION < 1
        assert scene.grid_radius == pytest.approx(GRID_LINE_FRACTION * scene.rod_radius, rel=0.02)
    finally:
        _close_widget(view)


def test_the_grid_is_in_the_export_and_hidden_behind_the_sample(tmp_path, monkeypatch):
    """Exported with the grid: grid-gray pixels around the ball, none inside its outline (the ball,
    opaque, lies in front of the back faces). Without the grid: no grid-gray pixels at all."""
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    from lime_apt.app._gl_volume_common import pixels_per_nm, project_to_widget
    from lime_apt.app._plot_export import ExportSettings, render_plot

    captured = _capture_layout(monkeypatch)
    view = _sphere_view(tmp_path)
    try:
        view._show_axes_checkbox.setChecked(False)
        view._gl_view.setCameraPosition(elevation=25, azimuth=35)
        _pump()
        dpi = 150
        px_per_pt = dpi / 72.0
        counts = {}
        for grid in (False, True):
            view._grid_checkbox.setChecked(grid)
            _pump()
            center = QPointF(*project_to_widget(view._gl_view, (0.0, 0.0, 0.0)))
            radius = 50.0 * pixels_per_nm(view._gl_view)
            radius_before = view._scene.grid_radius
            rendered = render_plot(_gl_entry(view), ExportSettings(width_mm=120, height_mm=90, dpi=dpi, style="light"))
            assert view._scene.grid_radius == pytest.approx(radius_before), "the grid kept the export's thickness"
            layout = captured[-1]
            captured.clear()
            rgb = _rgb(QImage.fromData(rendered.data, "PNG")).astype(int)
            gray = (rgb.max(axis=2) - rgb.min(axis=2) < 12) & (rgb.max(axis=2) < 240) & (rgb.min(axis=2) > 120)
            page_center = layout._to_page(center)
            r_px = radius * layout.scale * px_per_pt
            ys, xs = np.mgrid[0 : rgb.shape[0], 0 : rgb.shape[1]]
            distance = np.hypot(xs - page_center.x() * px_per_pt, ys - page_center.y() * px_per_pt)
            image = np.zeros_like(gray)
            g = layout.gl_rect
            image[round(g.top() * px_per_pt) : round(g.bottom() * px_per_pt), round(g.left() * px_per_pt) : round(g.right() * px_per_pt)] = True
            counts[grid] = (int((gray & image & (distance < 0.85 * r_px)).sum()), int((gray & image & (distance > 1.15 * r_px)).sum()))
        inside, outside = counts[True]
        assert outside > 200, f"no grid in the export: {counts}"
        assert inside <= 0.02 * outside, f"the grid shows through the ball: {counts}"
        assert counts[False][1] < 0.1 * outside, f"grid-gray pixels without the grid: {counts}"
    finally:
        _close_widget(view)
