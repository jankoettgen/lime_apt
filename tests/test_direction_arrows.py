"""Direction arrows in the interface view's 3D image (issue #117).

The proxigram's positive side is shown by small arrows: in the isosurface mode on the surfaces of the
selected features, pointing inside; in the plane mode one arrow along the plane's normal at its centroid,
towards the higher field. "Show direction" (Display group, remembered, on by default) switches them; the
export of the 3D image shows them as the screen does. Data: `synthetic_isosurface` (a sphere of higher PME,
a layer boundary with a known higher side).
"""

from __future__ import annotations

import numpy as np
import pytest
import synthetic_isosurface as synth
from test_app import _close_widget
from test_interface_isosurface import (
    _app,
    _dataset,
    _iso_idle,
    _iso_view,
    _two_spheres,
    _wait,
)

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# --- the geometry ----------------------------------------------------------------------------------


def test_an_arrow_mesh_points_along_its_direction_and_has_its_length():
    from lime_apt.app._direction_arrows import arrow_mesh, arrow_tips

    positions = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [0.0, 1.0, 0.0]])
    directions = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, -1.0], [1.0, 1.0, 1.0], [0.0, 3.0, 0.0]])
    vertices, faces = arrow_mesh(positions, directions, 3.0)
    assert vertices.dtype == np.float32 and faces.dtype == np.int32
    per = vertices.shape[0] // 4
    assert faces.max() == vertices.shape[0] - 1 and faces.min() == 0
    unit = _unit(directions)
    for k in range(4):
        v = vertices[k * per : (k + 1) * per].astype(float) - positions[k]
        along = v @ unit[k]
        assert along.min() == pytest.approx(0.0, abs=1e-5) and along.max() == pytest.approx(3.0, abs=1e-5)
        across = np.linalg.norm(v - np.outer(along, unit[k]), axis=1)
        assert across.max() < 0.3 * 3.0  # a thin arrow, not a ball
    assert np.allclose(arrow_tips(positions, directions, 3.0), positions + unit * 3.0)


def test_no_arrows_make_an_empty_mesh():
    from lime_apt.app._direction_arrows import arrow_mesh

    vertices, faces = arrow_mesh(np.zeros((0, 3)), np.zeros((0, 3)), 1.0)
    assert vertices.shape == (0, 3) and faces.shape == (0, 3)


# --- the analysis: where the arrows are and which way they point ---------------------------------------


def _sphere_field(side, n=24, radius=7.0, centre=(12.1, 11.7, 12.3)):
    from lime_apt.analysis.isosurface import Grid

    edges = np.arange(n + 1, dtype=float)
    grid = Grid((edges, edges, edges))
    c = (edges[:-1] + edges[1:]) / 2
    x, y, z = np.meshgrid(c, c, c, indexing="ij")
    distance = np.sqrt((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2)
    depth = (radius - distance) / radius  # positive inside the sphere
    # 0.5 on the sphere's surface; higher inside ("above") or lower inside ("below")
    field = 0.5 + 0.3 * depth if side == "above" else 0.5 - 0.3 * depth
    return field, grid, np.array(centre), radius


@pytest.mark.parametrize("side", ["above", "below"])
def test_the_arrows_of_a_sphere_point_inside_and_are_spread_over_its_surface(side):
    from lime_apt.analysis.isosurface import direction_arrows, find_features
    from lime_apt.app._direction_arrows import ARROWS_PER_FEATURE
    from lime_apt.app._isosurface_mesh import isosurface_mesh

    field, grid, centre, radius = _sphere_field(side)
    valid = np.ones(field.shape, dtype=bool)
    counts = np.full(field.shape, 20)
    labels, features = find_features(field, valid, 0.5, grid, counts, side, 5)
    assert [f.label for f in features] == [1]
    mesh, filled = isosurface_mesh(field, valid, 0.5, grid, labels=labels, return_filled=True)
    arrows = direction_arrows(mesh, filled, grid, side, features)
    assert 1 <= arrows.labels.size <= ARROWS_PER_FEATURE
    assert set(arrows.labels.tolist()) == {1}
    assert np.allclose(np.linalg.norm(arrows.directions, axis=1), 1.0)
    to_centre = centre - arrows.positions
    cosine = (_unit(to_centre) * arrows.directions).sum(axis=1)
    assert cosine.min() > 0.85, cosine  # inwards: to the sphere's centre, within the facets' own tilt
    assert np.abs(np.linalg.norm(to_centre, axis=1) - radius).max() < 1.0  # on the surface
    # spread: no two arrows next to each other (a quarter of the sphere's circumference apart at least)
    gaps = [np.linalg.norm(a - b) for i, a in enumerate(arrows.positions) for b in arrows.positions[i + 1 :]]
    assert min(gaps) > 0.5 * radius, gaps


def test_the_number_of_arrows_per_feature_is_limited():
    from lime_apt.analysis.isosurface import direction_arrows, find_features
    from lime_apt.app._isosurface_mesh import isosurface_mesh

    field, grid, _, _ = _sphere_field("above")
    valid = np.ones(field.shape, dtype=bool)
    labels, features = find_features(field, valid, 0.5, grid, np.full(field.shape, 20), "above", 5)
    mesh, filled = isosurface_mesh(field, valid, 0.5, grid, labels=labels, return_filled=True)
    for per in (1, 2, 7):
        assert direction_arrows(mesh, filled, grid, "above", features, per_feature=per).labels.size == per


def test_the_arrows_do_not_depend_on_the_orientation_of_the_triangles():
    """The inside is read from the field, not from the winding of the mesh: flipping every triangle gives the same arrows."""
    from lime_apt.analysis.isosurface import IsoMesh, direction_arrows, find_features
    from lime_apt.app._isosurface_mesh import isosurface_mesh

    field, grid, _, _ = _sphere_field("above")
    valid = np.ones(field.shape, dtype=bool)
    labels, features = find_features(field, valid, 0.5, grid, np.full(field.shape, 20), "above", 5)
    mesh, filled = isosurface_mesh(field, valid, 0.5, grid, labels=labels, return_filled=True)
    flipped = IsoMesh(mesh.vertices, mesh.faces[:, ::-1].copy(), mesh.face_label)
    a = direction_arrows(mesh, filled, grid, "above", features)
    b = direction_arrows(flipped, filled, grid, "above", features)
    assert np.allclose(a.positions, b.positions) and np.allclose(a.directions, b.directions)


# --- in the view: the isosurface mode -----------------------------------------------------------------


def _iso_ready(tmp_path, data=None):
    app = _app()
    view = _iso_view()
    view.set_dataset(_dataset(tmp_path, data if data is not None else _two_spheres()))
    _wait(app, lambda: _iso_idle(view), what="the features")
    return app, view


def test_arrows_on_the_selected_features_point_to_the_inside_of_the_spheres(tmp_path):
    _, view = _iso_ready(tmp_path)
    try:
        assert view._show_direction_checkbox.isChecked()  # on by default
        from lime_apt.app._direction_arrows import ARROW_LENGTH_VOXELS

        positions, directions, length = view._arrow_item.arrows()
        assert view._arrow_item.visible() and positions.shape[0] >= 2
        centres = np.array([[16.3, 24.2, 24.6], [35.1, 23.8, 24.3]])
        radii = np.array([9.0, 6.0])
        for base, d in zip(positions, directions, strict=True):
            tip = base + d * length  # the tip is on the surface, the arrow outside it, pointing in
            k = int(np.argmin(np.linalg.norm(centres - tip, axis=1)))  # the sphere it is on
            assert abs(np.linalg.norm(tip - centres[k]) - radii[k]) < 2.0
            assert np.linalg.norm(base - centres[k]) > radii[k]  # not hidden inside the opaque surface
            assert _unit((centres[k] - tip)[None])[0] @ d > 0.7
        assert length == pytest.approx(ARROW_LENGTH_VOXELS * 2.0)
    finally:
        _close_widget(view)


def test_only_the_selected_features_have_arrows(tmp_path):
    app, view = _iso_ready(tmp_path)
    try:
        def tips():
            p, d, n = view._arrow_item.arrows()
            return p + d * n

        both = tips()
        view._feature_table.selectRow(view._row_of(2))
        _wait(app, lambda: _iso_idle(view), what="the proxigram of the selection")
        only_small = tips()
        assert 0 < only_small.shape[0] < both.shape[0]
        assert np.linalg.norm(only_small - np.array([35.1, 23.8, 24.3]), axis=1).max() < 8.0  # all on the small sphere
        view._feature_table.clearSelection()
        app.processEvents()
        assert view._arrow_item.arrows()[0].shape[0] == 0 and not view._arrow_item.visible()
    finally:
        _close_widget(view)


def test_the_switch_hides_the_arrows_in_both_modes_and_is_remembered(tmp_path):
    from lime_apt.app.interface_view import InterfaceView

    _, view = _iso_ready(tmp_path)
    second = None
    try:
        view._show_direction_checkbox.setChecked(False)
        assert not view._arrow_item.visible()
        view._show_direction_checkbox.setChecked(True)
        assert view._arrow_item.visible()
        view._show_direction_checkbox.setChecked(False)
        _close_widget(view)
        view = None
        second = InterfaceView()
        assert not second._show_direction_checkbox.isChecked()  # remembered
        second._view_settings.reset()
        assert second._show_direction_checkbox.isChecked()  # and reset
    finally:
        if second is not None:
            _close_widget(second)
        if view is not None:
            _close_widget(view)


def test_the_switch_is_in_the_display_group_and_its_summary(tmp_path):
    _app()
    view = _iso_view()
    try:
        group = view._settings_panel.group("display")
        assert group.body.isAncestorOf(view._show_direction_checkbox)
        assert "Show direction" == view._show_direction_checkbox.text()
        assert view._show_direction_checkbox.toolTip()
        assert group.changed_parts() == [] and any("direction" in part.text for part in group.parts())
        view._show_direction_checkbox.setChecked(False)
        assert any("direction" in text for text in group.changed_parts())
    finally:
        _close_widget(view)


def test_the_axis_labels_state_the_positive_side(tmp_path):
    from lime_apt.app.interface_view import PLANE_AXIS_LABEL

    app, view = _iso_ready(tmp_path)
    try:
        label = view._proxigram_plot.getAxis("bottom").labelText
        assert label == "distance to surface (positive inside)"
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        label = view._proxigram_plot.getAxis("bottom").labelText
        assert label == PLANE_AXIS_LABEL and "higher field" in label and "+" in label
    finally:
        _wait(app, lambda: view._running_method is None, what="the plane computation")
        _close_widget(view)


def test_the_arrows_are_drawn_in_the_3d_image_and_in_its_export(tmp_path):
    """Switching the arrows off changes the picture on screen and in the exported PNG."""
    from PySide6.QtGui import QImage
    from test_plot_export_gl import _gl_entry, _rgb

    from lime_apt.app._plot_export import ExportSettings, render_plot

    app, view = _iso_ready(tmp_path)
    try:
        view.resize(1000, 700)
        app.processEvents()

        def screen():
            return _rgb(view._gl_view.grabFramebuffer()).astype(int)

        def exported():
            rendered = render_plot(_gl_entry(view), ExportSettings(width_mm=120, height_mm=90, dpi=150, style="light"))
            return _rgb(QImage.fromData(rendered.data, "PNG")).astype(int)

        on_screen, on_export = screen(), exported()
        view._show_direction_checkbox.setChecked(False)
        off_screen, off_export = screen(), exported()
        assert (np.abs(on_screen - off_screen).sum(axis=2) > 60).mean() > 0.0005
        if on_export.shape == off_export.shape:
            assert (np.abs(on_export - off_export).sum(axis=2) > 60).mean() > 0.0005
        else:  # the export is cropped to its content: with the arrows it may be a little larger
            assert on_export.shape != off_export.shape
    finally:
        _close_widget(view)


def test_the_arrows_are_seen_through_the_volume_like_the_surfaces(tmp_path):
    from lime_apt.app.interface_view import FEATURE_DEPTH_VALUE

    _, view = _iso_ready(tmp_path)
    try:
        assert view._arrow_item.depthValue() == FEATURE_DEPTH_VALUE
    finally:
        _close_widget(view)


# --- the plane mode ------------------------------------------------------------------------------------


@pytest.mark.parametrize("mirror", [False, True])
def test_the_plane_modes_arrow_runs_along_the_normal_towards_the_higher_pme(tmp_path, mirror):
    from test_interface_plane_mode import _plane_view_with

    from lime_apt.app._direction_arrows import PLANE_ARROW_LENGTH_VOXELS

    _, view = _plane_view_with(tmp_path, synth.layered(seed=5, mirror=mirror))
    try:
        positions, directions, length = view._arrow_item.arrows()
        assert positions.shape == (1, 3) and view._arrow_item.visible()
        plane = view._last_result.plane
        np.testing.assert_allclose(positions[0], plane.centroid)
        np.testing.assert_allclose(directions[0], plane.normal)
        assert length == pytest.approx(PLANE_ARROW_LENGTH_VOXELS * 2.0)
        # higher PME where it points: the layer above z0 = 24 is the high one, unless mirrored
        assert (directions[0][2] > 0) == (not mirror)
        assert abs(directions[0][2]) > 0.9
        # and the field there agrees: higher at the tip than at the other side of the plane
        result = view._last_result
        centres = [(e[:-1] + e[1:]) / 2 for e in (result.x_edges, result.y_edges, result.z_edges)]

        def field_at(point):
            index = [int(np.argmin(np.abs(c - v))) for c, v in zip(centres, point, strict=True)]
            return result.field[tuple(index)]

        ahead = field_at(positions[0] + 6.0 * directions[0])
        behind = field_at(positions[0] - 6.0 * directions[0])
        assert ahead > behind
    finally:
        _close_widget(view)


def test_the_plane_modes_arrow_follows_the_switch_and_the_mode(tmp_path):
    from test_interface_plane_mode import _plane_view_with

    app, view = _plane_view_with(tmp_path, synth.layered(seed=6))
    try:
        assert view._arrow_item.visible()
        view._show_direction_checkbox.setChecked(False)
        assert not view._arrow_item.visible()
        view._show_direction_checkbox.setChecked(True)
        assert view._arrow_item.visible()
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        assert not view._arrow_item.visible() or view._arrow_item.arrows()[0].shape[0] != 1  # not the plane's arrow
    finally:
        _wait(app, lambda: view._running_method is None, what="the isosurface computation")
        _close_widget(view)
