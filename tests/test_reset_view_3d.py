""""Reset view" gives the 3D PME and the interface view the same camera (issue #75).

Both views set it through `GLVolumeScene.reset_camera`: the direction and the pivot (the middle of
the bounding box) are fixed, the distance is fitted to the aspect ratio of the view so that the whole
sample, the axis labels (or the scale bar) lie inside with a small margin. For views of the same size
the camera is identical; for views of another size, direction and pivot still are, and the fill is
the same.
"""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_plot_export_gl import _app, _pme_view, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _camera(view):
    opts = view._gl_view.opts
    return (*opts["center"], opts["distance"], opts["elevation"], opts["azimuth"], opts["fov"])


def _fill(view):
    """(fill of the limiting dimension, smallest free margin in px) of the box's corners; every
    axis label (axes on) or the scale bar (axes off) must lie inside the view."""
    from lime_apt.app._gl_volume_common import box_corners, project_to_widget

    gl_view = view._gl_view
    pixels = [project_to_widget(gl_view, c) for c in box_corners(view._bounds)]
    xs, ys = [p[0] for p in pixels], [p[1] for p in pixels]
    width, height = gl_view.width(), gl_view.height()
    fill = max((max(xs) - min(xs)) / width, (max(ys) - min(ys)) / height)
    free = min(min(xs), width - max(xs), min(ys), height - max(ys))
    scene = view._scene
    if scene._show_axes:
        parts = [scene.x_label, scene.y_label, scene.z_label]
    else:
        parts = [scene.scale_bar_bar, scene.scale_bar_label]
    for part in parts:
        rect = part.geometry()
        assert 0 <= rect.left() and rect.right() <= width and 0 <= rect.top() and rect.bottom() <= height, (part.text() if hasattr(part, "text") else "bar", rect, (width, height))
    return fill, free


def _views(tmp_path, sizes):
    from lime_apt.app.interface_view import InterfaceView

    pme = _pme_view(tmp_path)
    interface = InterfaceView()
    interface.resize(1000, 800)
    interface.show()
    interface.set_dataset(pme._dataset)
    _pump_until_idle(_app())
    for view, size in zip((pme, interface), sizes, strict=True):
        view._gl_view.setMinimumSize(1, 1)
        view._gl_view.setMaximumSize(*size)
        view._gl_view.setMinimumSize(*size)
    for _ in range(20):
        _app().processEvents()
    for view in (pme, interface):
        view._gl_view.setCameraPosition(distance=10.0, elevation=5, azimuth=77)  # turned and zoomed by hand
        view._reset_camera_view()
    return pme, interface


@pytest.mark.parametrize("axes", [True, False])
def test_reset_view_gives_both_3d_views_the_same_camera_for_a_view_of_the_same_size(tmp_path, axes):
    pme, interface = _views(tmp_path, [(600, 350), (600, 350)])
    try:
        for view in (pme, interface):
            view._scene.set_show_axes(axes)
            view._reset_camera_view()
        assert _camera(pme) == pytest.approx(_camera(interface))
    finally:
        _close_widget(interface)
        _close_widget(pme)


@pytest.mark.parametrize("axes", [True, False])
@pytest.mark.parametrize("sizes", [[(724, 399), (724, 303)], [(500, 600), (900, 250)], [(300, 300), (1000, 700)]])
def test_reset_view_fits_the_whole_sample_into_views_of_any_shape(tmp_path, sizes, axes):
    pme, interface = _views(tmp_path, sizes)
    try:
        for view in (pme, interface):
            view._scene.set_show_axes(axes)
            view._reset_camera_view()
            for _ in range(5):
                _app().processEvents()
        a, b = _camera(pme), _camera(interface)
        assert a[:3] == pytest.approx(b[:3]) and a[4:] == pytest.approx(b[4:])  # pivot, direction, fov
        for view in (pme, interface):
            fill, free = _fill(view)
            assert free >= 0.0, (view, free)  # nothing outside
            assert 0.45 <= fill <= 0.96, fill  # as large as the labels / bar allow
    finally:
        _close_widget(interface)
        _close_widget(pme)


def test_a_view_that_changes_its_size_keeps_the_sample_in_view_until_the_camera_is_moved(tmp_path):
    pme, interface = _views(tmp_path, [(600, 350), (600, 350)])
    try:
        gl_view = pme._gl_view
        gl_view.setMinimumSize(1, 1)
        gl_view.setMaximumSize(400, 500)
        gl_view.setMinimumSize(400, 500)
        for _ in range(20):
            _app().processEvents()
        pme._scene._refit_if_default()
        assert _fill(pme)[1] >= 0.0
        # once the user zoomed, the camera stays
        gl_view.setCameraPosition(distance=gl_view.opts["distance"] * 0.5)
        before = _camera(pme)
        gl_view.setMinimumSize(1, 1)
        gl_view.setMaximumSize(700, 300)
        gl_view.setMinimumSize(700, 300)
        for _ in range(20):
            _app().processEvents()
        pme._scene._refit_if_default()
        assert _camera(pme) == pytest.approx(before)
    finally:
        _close_widget(interface)
        _close_widget(pme)
