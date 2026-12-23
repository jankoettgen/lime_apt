"""The cylinder ROI of the interface view (issue #127), in the view: the switch, the fields and their start
values, the profile (the analysis' own, bit for bit), the interface markers in the profile and the 3D
image, the mouse (select, move, tilt, the camera beside it, one computation per drag), "Axis along view",
the export's header and the remembered settings.

The data are synthetic: two layers of PME 0.4 and 0.8 with a flat boundary oblique to every axis
(`synthetic_isosurface._events`), written as an .epos file like `test_interface_isosurface._dataset`.
Mouse events are sent synchronously to the 3D image (issue #102: `QTest.mouseMove` moves the real cursor on Windows).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import synthetic_isosurface as synth
from test_interface_isosurface import _app, _dataset, _spy_starts, _wait

from lime_apt.analysis.cylinder import (
    axis_from_angles,
    multiplicity_cylinder_profile,
)

BOX = 32.0
NORMAL = axis_from_angles(35.0, 20.0)  # of the boundary, towards the higher PME
BOUNDARY = np.full(3, BOX / 2)
D = 3.0  # the cylinder's center lies this far below the boundary


def _two_layers(seed=5, density=4.0):
    ions, mult, event, _ = synth._events((BOX,) * 3, lambda p: (p - BOUNDARY) @ NORMAL > 0, 0.8, 0.4, density, seed, 0.3)
    return SimpleNamespace(x=ions[:, 0], y=ions[:, 1], z=ions[:, 2], mult=mult, event=event)


@pytest.fixture(scope="module")
def layers():
    return _two_layers()


@pytest.fixture
def dataset(tmp_path, layers):
    return _dataset(tmp_path, layers, name="layers")


def _idle(view):
    return view._running_method is None and view._last_result is not None and not view._cylinder_timer.isActive()


def _view(dataset, *, profile="cylinder", mode="plane"):
    """The interface view, shown at a fixed size, with settings for the synthetic data, the dataset loaded
    and its first computation done."""
    from gui_helpers import show_at

    from lime_apt.app.interface_view import InterfaceView

    app = _app()
    view = InterfaceView()
    view._bin_size_spin.setValue(2.0)
    view._min_counts_spin.setValue(10)
    view._sigma_spin.setValue(2.0)
    view._threshold_spin.setValue(0.6)
    view._proxigram_min_ions_spin.setValue(10)
    view._mode_combo.setCurrentIndex(view._mode_combo.findData(mode))
    view._profile_combo.setCurrentIndex(view._profile_combo.findData(profile))
    show_at(view, 1400, 1000)
    view.set_dataset(dataset)
    _wait(app, lambda: _idle(view), what="the first computation")
    return view


def _set_cylinder(view, center, axis, radius=4.0, length=24.0):
    """Set the cylinder by its fields, as typed (the profile follows after the pause)."""
    from lime_apt.analysis.cylinder import angles_from_axis

    theta, phi = angles_from_axis(axis)
    for spin, value in zip(view._cylinder_spins(), (*center, radius, length, theta, phi), strict=True):
        spin.setValue(float(value))


def _settled(view):
    _wait(_app(), lambda: _idle(view), what="the profile after the pause")


def _close(view):
    from test_app import _close_widget
    from test_plot_export_views import _pump_until_idle

    if view is not None:
        _pump_until_idle(_app())
    _close_widget(view)


# -- the switch, the start, the profile -------------------------------------------------------------


def test_the_proxigram_stays_the_default_and_the_cylinder_starts_inside_the_dataset(dataset):
    view = _view(dataset, profile="proxigram")
    try:
        assert view._profile_combo.currentData() == "proxigram" and view.cylinder() is None
        assert not view._cylinder_group.is_available() and not view._cylinder_items.is_shown()
        assert view._last_result.proxigram is not None and view._last_result.cylinder_profile is None
        view._profile_combo.setCurrentIndex(view._profile_combo.findData("cylinder"))
        _settled(view)
        cylinder = view.cylinder()
        x_lo, x_hi, y_lo, y_hi, z_lo, z_hi = view._bounds
        assert cylinder.axis == (0.0, 0.0, 1.0)  # along z
        np.testing.assert_allclose(cylinder.center, [(x_lo + x_hi) / 2, (y_lo + y_hi) / 2, (z_lo + z_hi) / 2], atol=0.01)
        corners = [cylinder.center[2] - cylinder.length / 2, cylinder.center[2] + cylinder.length / 2]
        assert z_lo <= corners[0] and corners[1] <= z_hi
        assert cylinder.center[0] - cylinder.radius >= x_lo and cylinder.center[0] + cylinder.radius <= x_hi
        assert view._cylinder_group.is_available() and view._cylinder_items.is_shown()
        assert view._proxigram_plot.getAxis("bottom").labelText.startswith("position along cylinder axis")
        assert not view._proxigram_max_distance_spin.isVisibleTo(view)
        # the fields are limited to the dataset's box
        view._cylinder_center_spins[0].setValue(x_hi + 50.0)
        assert view._cylinder_center_spins[0].value() <= x_hi + 0.01
    finally:
        _close(view)


def test_the_views_profile_is_the_analysis_profile_of_its_cylinder_bit_for_bit(dataset, layers):
    """One code path: what the view shows is `multiplicity_cylinder_profile` of the cylinder in its fields."""
    view = _view(dataset)
    try:
        _set_cylinder(view, BOUNDARY - D * NORMAL, NORMAL)
        _settled(view)
        shown = view._last_proxigram_result
        cylinder = view._current_cylinder()
        epos = dataset.epos
        expected = multiplicity_cylinder_profile(epos.x, epos.y, epos.z, epos.mult, cylinder, 0.5, event=epos.event)
        for name in ("edges", "fraction", "n_ions", "fraction_err"):
            np.testing.assert_array_equal(getattr(shown, name), getattr(expected, name), err_msg=name)
        assert shown.edges[0] == -12.0 and shown.edges[-1] == 12.0  # from -L/2 to +L/2, 0 the center
    finally:
        _close(view)


@pytest.mark.parametrize("mode", ["plane", "isosurface"])
def test_a_cylinder_normal_to_the_boundary_has_its_marker_at_the_distance_and_both_move_with_it(dataset, mode):
    view = _view(dataset, mode=mode)
    try:
        for shift in (0.0, 2.0):
            _set_cylinder(view, BOUNDARY - (D - shift) * NORMAL, NORMAL)
            # the markers follow the fields at once, before the profile is computed
            markers = view.interface_markers()
            assert markers.size == 1 and abs(markers[0] - (D - shift)) <= 1.0, (shift, markers)
            _settled(view)
            profile = view._last_proxigram_result
            centers = (profile.edges[:-1] + profile.edges[1:]) / 2
            below = profile.fraction[(centers < D - shift - 2) & np.isfinite(profile.fraction)]
            above = profile.fraction[(centers > D - shift + 2) & np.isfinite(profile.fraction)]
            assert abs(below.mean() - 0.4) < 0.05 and abs(above.mean() - 0.8) < 0.05, (below.mean(), above.mean())
            # in the profile: one dashed line, labelled with its position; in the 3D image: one ring
            (line,) = view._marker_lines
            assert line.value() == pytest.approx(markers[0])
            assert line.label.toPlainText() == f"{markers[0]:.1f} nm"
            assert view._cylinder_items._markers.visible()
    finally:
        _close(view)


def test_the_tube_is_drawn_after_what_lies_inside_it(dataset):
    """The translucent tube writes the depth buffer: drawn first, it hid the axis, the center point and
    the marker rings inside it (seen in the screenshot of the report). pyqtgraph draws in the order of the
    depth values, so everything inside comes before the tube, and all of it before the volume (0)."""
    view = _view(dataset)
    try:
        items = view._cylinder_items
        inside = (items._lines, items._markers, items._center, items._arrow)
        assert all(item.depthValue() < items._tube.depthValue() < 0 for item in inside)
        drawn = [item for item in view._gl_view.items if item in (*inside, items._tube)]
        order = sorted(drawn, key=lambda item: item.depthValue())
        assert order[-1] is items._tube
    finally:
        _close(view)


def test_no_isosurface_or_no_crossing_gives_no_marker_and_no_error(dataset):
    view = _view(dataset)
    try:
        _set_cylinder(view, BOUNDARY - 9.0 * NORMAL, NORMAL, length=6.0)  # ends 6 nm before the boundary
        _settled(view)
        assert view.interface_markers().size == 0 and view._marker_lines == []
        view._threshold_spin.setValue(0.97)  # no voxel reaches it: no isosurface at all
        _settled(view)
        assert view._last_result.plane is None and view._last_result.cylinder_profile is not None
        _set_cylinder(view, BOUNDARY - D * NORMAL, NORMAL)
        _settled(view)
        assert view.interface_markers().size == 0 and not view._cylinder_items._markers.visible()
        assert not view._error_banner.isVisibleTo(view)
    finally:
        _close(view)


def test_the_marker_switch_hides_the_markers_also_in_the_export(dataset):
    view = _view(dataset)
    try:
        _set_cylinder(view, BOUNDARY - D * NORMAL, NORMAL)
        _settled(view)
        parameters = view.plot_parameters()
        assert parameters["Profile"] == "Cylinder ROI (manual)"
        assert parameters["Cylinder center x [nm]"] == view._cylinder_center_spins[0].value()
        assert parameters["Cylinder radius [nm]"] == 4.0 and parameters["Cylinder length [nm]"] == 24.0
        assert "Axis polar angle θ [°]" in parameters and "Axis azimuth φ [°]" in parameters
        np.testing.assert_allclose(parameters["Axis unit vector"], NORMAL, atol=2e-3)
        assert parameters["Position"] == "measured from the cylinder center, positive along the axis"
        assert len(parameters["Interface crossings [nm]"]) == 1
        assert "Max distance [nm]" not in parameters
        view._show_markers_checkbox.setChecked(False)
        assert view._marker_lines == [] and view.interface_markers().size == 0
        assert not view._cylinder_items._markers.visible()
        assert "Interface crossings [nm]" not in view.plot_parameters()
        view._show_markers_checkbox.setChecked(True)
        assert len(view._marker_lines) == 1
    finally:
        _close(view)


def test_a_field_change_computes_once_after_the_pause(dataset):
    from test_plot_export_views import _pump_until_idle

    view = _view(dataset)
    try:
        starts = _spy_starts(view)
        for radius in (3.0, 3.5, 4.0, 4.5):  # typed one after the other
            view._cylinder_radius_spin.setValue(radius)
        assert starts == [] and view._cylinder_timer.isActive()
        _settled(view)
        _pump_until_idle(_app())
        assert starts == ["CylinderProfileWorker"]
        assert view._last_proxigram_result is not None
    finally:
        _close(view)


# -- the buttons -------------------------------------------------------------------------------------


def test_axis_along_view_gives_the_cameras_viewing_direction_and_along_z_the_pole(dataset):
    from lime_apt.app import _cylinder_roi

    view = _view(dataset)
    try:
        view._gl_view.setCameraPosition(elevation=25.0, azimuth=-130.0)
        view._axis_view_button.click()
        forward = _cylinder_roi.camera_forward(view._gl_view)
        position = view._gl_view.cameraPosition()
        center = view._gl_view.opts["center"]
        by_hand = np.array([center.x() - position.x(), center.y() - position.y(), center.z() - position.z()])
        np.testing.assert_allclose(forward, by_hand / np.linalg.norm(by_hand), atol=1e-12)
        np.testing.assert_allclose(view._current_cylinder().axis, forward, atol=2e-3)  # fields to 0.1 degree
        phi = view._cylinder_phi_spin.value()
        view._axis_z_button.click()
        assert view._current_cylinder().axis == (0.0, 0.0, 1.0)
        assert view._cylinder_theta_spin.value() == 0.0 and view._cylinder_phi_spin.value() == phi  # kept at the pole
    finally:
        _close(view)


def test_axis_along_plane_normal_takes_the_fitted_normal_and_computes_one_profile(dataset):
    """Issue #135: θ and φ from the plane's normal as shown under the plot (towards the higher field), the
    center stays, one profile computation."""
    from test_plot_export_views import _pump_until_idle

    view = _view(dataset)
    try:
        button = view._axis_normal_button
        assert button.text() == "Axis along plane normal" and button.isEnabled()
        center = view._current_cylinder().center
        starts = _spy_starts(view)
        button.click()
        _settled(view)
        _pump_until_idle(_app())
        normal = view._last_result.plane.normal
        np.testing.assert_allclose(view._current_cylinder().axis, normal, atol=2e-3)  # fields to 0.1 degree
        assert float(np.dot(normal, NORMAL)) > 0.9  # the synthetic boundary's, towards the higher PME
        assert view._current_cylinder().center == center
        assert starts == ["CylinderProfileWorker"]
    finally:
        _close(view)


def test_axis_along_plane_normal_is_disabled_without_a_plane_and_says_why(dataset):
    from lime_apt.app.interface_view import InterfaceView

    app = _app()
    fresh = InterfaceView()
    try:
        assert not fresh._axis_normal_button.isEnabled()
        assert "not been computed" in fresh._axis_normal_button.toolTip()
    finally:
        _close(fresh)

    view = _view(dataset)
    try:
        button = view._axis_normal_button
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        assert not button.isEnabled() and "isosurface mode" in button.toolTip()
        _settled(view)
        assert not button.isEnabled() and "isosurface mode" in button.toolTip()
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        _settled(view)
        assert button.isEnabled() and "normal" in button.toolTip()
        view._threshold_spin.setValue(0.97)  # no voxel reaches it: no plane to fit
        _settled(view)
        assert view._last_result.plane is None
        assert not button.isEnabled() and "no plane" in button.toolTip()
        view._threshold_spin.setValue(0.6)
        _settled(view)
        assert button.isEnabled()
        view.set_dataset(dataset)  # loaded anew: the plane on display is the previous load's
        assert not button.isEnabled()
        _wait(app, lambda: _idle(view) and button.isEnabled(), what="the new dataset's plane")
    finally:
        _close(view)


# -- the mouse ---------------------------------------------------------------------------------------


def _send_mouse(view, kind, pos, *, button=None, buttons=None, ctrl=False):
    from PySide6.QtCore import QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    left = Qt.MouseButton.LeftButton
    kinds = {"press": QEvent.Type.MouseButtonPress, "move": QEvent.Type.MouseMove, "release": QEvent.Type.MouseButtonRelease}
    button = (Qt.MouseButton.NoButton if kind == "move" else left) if button is None else button
    buttons = (Qt.MouseButton.NoButton if kind == "release" else left) if buttons is None else buttons
    modifiers = Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier
    gl_view = view._gl_view
    local = QPointF(*pos)
    event = QMouseEvent(kinds[kind], local, QPointF(gl_view.mapToGlobal(local)), button, buttons, modifiers)
    QApplication.sendEvent(gl_view, event)


def _click(view, pos):
    _send_mouse(view, "press", pos)
    _send_mouse(view, "release", pos)


def _drag(view, start, end, *, ctrl=False, steps=6):
    _send_mouse(view, "press", start, ctrl=ctrl)
    for k in range(1, steps + 1):
        f = k / steps
        _send_mouse(view, "move", (start[0] + f * (end[0] - start[0]), start[1] + f * (end[1] - start[1])), ctrl=ctrl)
    _send_mouse(view, "release", end, ctrl=ctrl)


def _center_px(view):
    from lime_apt.app import _cylinder_roi

    x, y, _ = _cylinder_roi.project(view._gl_view, view._current_cylinder().center)
    return x, y


def _beside_px(view):
    """A pixel of the 3D image that does not show the cylinder (a corner)."""
    from lime_apt.app import _cylinder_roi

    for pos in ((12.0, 12.0), (view._gl_view.width() - 12.0, 12.0), (12.0, view._gl_view.height() - 12.0)):
        if not _cylinder_roi.hits(view._gl_view, *pos, view._current_cylinder()):
            return pos
    raise AssertionError("every corner shows the cylinder")


def _escape(view):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication

    QApplication.sendEvent(view._gl_view, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))


def test_a_click_on_the_cylinder_selects_it_and_a_click_beside_it_or_esc_deselects_it(dataset):
    view = _view(dataset)
    try:
        assert not view.cylinder_selected()
        _click(view, _center_px(view))
        assert view.cylinder_selected()
        assert view._cylinder_items._lines.width == pytest.approx(3.5)  # highlighted
        _click(view, _beside_px(view))
        assert not view.cylinder_selected()
        _click(view, _center_px(view))
        assert view.cylinder_selected()
        _escape(view)
        assert not view.cylinder_selected()
    finally:
        _close(view)


def test_dragging_the_selected_cylinder_moves_its_center_in_the_screen_plane_with_one_computation(dataset):
    from test_plot_export_views import _pump_until_idle

    from lime_apt.app import _cylinder_roi
    from lime_apt.app._gl_volume_common import pixels_per_nm

    view = _view(dataset)
    try:
        _click(view, _center_px(view))
        assert view.cylinder_selected()
        before = view._current_cylinder()
        camera = (view._gl_view.opts["azimuth"], view._gl_view.opts["elevation"])
        starts = _spy_starts(view)
        start = _center_px(view)
        _drag(view, start, (start[0] + 40.0, start[1] - 25.0))
        after = view._current_cylinder()
        assert starts == ["CylinderProfileWorker"]  # on release, not on a move
        right, up = _cylinder_roi.camera_right_up(view._gl_view)
        moved = np.asarray(after.center) - np.asarray(before.center)
        per_px = 1.0 / pixels_per_nm(view._gl_view)
        np.testing.assert_allclose(moved, right * 40.0 * per_px + up * 25.0 * per_px, atol=0.02)
        assert abs(moved @ _cylinder_roi.camera_forward(view._gl_view)) < 0.02  # in the plane of the screen
        assert after.axis == before.axis and after.radius == before.radius
        assert (view._gl_view.opts["azimuth"], view._gl_view.opts["elevation"]) == camera  # the camera stayed
        _pump_until_idle(_app())
        assert starts == ["CylinderProfileWorker"]  # and only that one
        assert view._last_result.cylinder_profile.cylinder == after
    finally:
        _close(view)


def test_ctrl_dragging_the_selected_cylinder_tilts_only_its_axis(dataset):
    from test_plot_export_views import _pump_until_idle

    from lime_apt.app import _cylinder_roi

    view = _view(dataset)
    try:
        _click(view, _center_px(view))
        before = view._current_cylinder()
        starts = _spy_starts(view)
        start = _center_px(view)
        tip_before = _cylinder_roi.project(view._gl_view, before.points_at([before.length / 2])[0])
        _drag(view, start, (start[0] + 30.0, start[1]), ctrl=True)
        after = view._current_cylinder()
        assert after.center == before.center and after.radius == before.radius and after.length == before.length
        # turned about the screen's vertical by 30 px x 0.4 degrees (Rodrigues by hand)
        _, up = _cylinder_roi.camera_right_up(view._gl_view)
        a, k, angle = np.asarray(before.axis), up, np.radians(30.0 * _cylinder_roi.TILT_DEGREES_PER_PIXEL)
        expected = a * np.cos(angle) + np.cross(k, a) * np.sin(angle) + k * (k @ a) * (1 - np.cos(angle))
        np.testing.assert_allclose(after.axis, expected, atol=3e-3)  # the fields keep 0.1 degree
        # the end of the axis went right on the screen, as the mouse did
        tip_after = _cylinder_roi.project(view._gl_view, after.points_at([after.length / 2])[0])
        assert tip_after[0] > tip_before[0] + 5.0 and abs(tip_after[1] - tip_before[1]) < 0.5 * (tip_after[0] - tip_before[0])
        _pump_until_idle(_app())
        assert starts == ["CylinderProfileWorker"]
    finally:
        _close(view)


def test_a_drag_beside_the_cylinder_turns_the_camera_and_leaves_the_cylinder(dataset):
    from test_plot_export_views import _pump_until_idle

    view = _view(dataset)
    try:
        _click(view, _center_px(view))  # selected: still, a drag beside it is the camera's
        before = view._current_cylinder()
        camera = (view._gl_view.opts["azimuth"], view._gl_view.opts["elevation"])
        starts = _spy_starts(view)
        start = _beside_px(view)
        _drag(view, start, (start[0] + 60.0, start[1] + 30.0))
        assert (view._gl_view.opts["azimuth"], view._gl_view.opts["elevation"]) != camera
        assert view._current_cylinder() == before
        assert view.cylinder_selected()  # a drag is not a click: the selection stays
        _pump_until_idle(_app())
        assert starts == []
    finally:
        _close(view)


def test_a_drag_on_the_cylinder_not_selected_turns_the_camera(dataset):
    view = _view(dataset)
    try:
        before = view._current_cylinder()
        camera = (view._gl_view.opts["azimuth"], view._gl_view.opts["elevation"])
        start = _center_px(view)
        _drag(view, start, (start[0] + 60.0, start[1]))
        assert (view._gl_view.opts["azimuth"], view._gl_view.opts["elevation"]) != camera
        assert view._current_cylinder() == before and not view.cylinder_selected()
    finally:
        _close(view)


# -- remembered --------------------------------------------------------------------------------------


def _stored():
    from test_view_settings import _stored as stored

    return stored("view_settings/v1/InterfaceView")


def test_the_cylinder_is_remembered_and_a_center_outside_the_next_dataset_falls_back(dataset, tmp_path):
    view = _view(dataset)
    try:
        start = view._current_cylinder()
        view._cylinder_center_spins[0].setValue(start.center[0] + 3.0)
        view._cylinder_radius_spin.setValue(3.5)
        view._cylinder_theta_spin.setValue(40.0)
        view._cylinder_phi_spin.setValue(-30.0)
        view._show_markers_checkbox.setChecked(False)
        stored = {key: json.loads(value) for key, value in _stored().items()}
        assert stored["profile"] == "cylinder" and stored["show_markers"] is False
        assert stored["cylinder_radius"] == 3.5 and stored["cylinder_theta"] == 40.0 and stored["cylinder_phi"] == -30.0
        assert stored["cylinder_x"] == pytest.approx(start.center[0] + 3.0)
        assert "cylinder_y" not in stored and "cylinder_length" not in stored  # at their start values
    finally:
        _close(view)
    view = _view(dataset)
    try:
        again = view._current_cylinder()
        assert again.center[0] == pytest.approx(start.center[0] + 3.0) and again.center[1:] == start.center[1:]
        assert again.radius == 3.5 and again.length == start.length
        assert (view._cylinder_theta_spin.value(), view._cylinder_phi_spin.value()) == (40.0, -30.0)
        assert not view._show_markers_checkbox.isChecked() and view._profile_combo.currentData() == "cylinder"
        assert view._settings_panel.group("cylinder").changed_parts()
    finally:
        _close(view)
    # a dataset whose box does not hold the remembered center: the start, and the center stays remembered
    other = _two_layers(seed=6)
    other.x = other.x - 40.0  # the same box, 40 nm towards -x: the remembered x lies beyond it
    view = _view(_dataset(tmp_path, other, name="shifted"))
    try:
        x_lo, x_hi = view._bounds[:2]
        assert start.center[0] + 3.0 > x_hi
        assert view._current_cylinder().center[0] == pytest.approx(round((x_lo + x_hi) / 2, 2))
        assert json.loads(_stored()["cylinder_x"]) == pytest.approx(start.center[0] + 3.0)
    finally:
        _close(view)


def test_a_state_stored_before_the_cylinder_loads_with_its_defaults(dataset):
    from lime_apt.app._settings_common import make_settings

    settings = make_settings()
    settings.setValue("view_settings/v1/InterfaceView/threshold", json.dumps(0.6))
    settings.setValue("view_settings/v1/InterfaceView/mode", json.dumps("plane"))
    settings.sync()
    from gui_helpers import show_at

    from lime_apt.app.interface_view import InterfaceView

    app = _app()
    view = InterfaceView()
    try:
        show_at(view, 1400, 1000)
        view.set_dataset(dataset)
        _wait(app, lambda: _idle(view), what="the first computation")
        assert view._threshold_spin.value() == 0.6
        assert view._profile_combo.currentData() == "proxigram" and view._show_markers_checkbox.isChecked()
        view._profile_combo.setCurrentIndex(view._profile_combo.findData("cylinder"))
        assert view._current_cylinder().axis == (0.0, 0.0, 1.0)
        assert all(not g.changed_parts() for g in view.settings_groups() if g.key == "cylinder")
        assert set(_stored()) == {"threshold", "mode", "profile"}
    finally:
        _close(view)
