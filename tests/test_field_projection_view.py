"""The field view's map on a projection of the reconstruction (issue #72).

"View: Detector | Top (x–y) | Side" (`_projection_control.ProjectionControl`, shared with the 3D PME
view): Detector is the default and computes what the view computed before, bit for bit; Top and
Side compute `field_projection_map` on pixels in nm. Another map of the same settings computes
only the map -- the whole measurement and the course come from the cached result
(`FieldParts`) -- and a running computation of only a map is cancelled by the next angle.

The data are those of `test_field_view.py`, with reconstructed x and y set to the detector
position halved (nm), so the Al3+ ions lie at x > 0 there too.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from test_app import _close_widget, _wait_until_idle
from test_field_view import RRNG, _count_maps, _set_combo, _write_epos

pytest.importorskip("PySide6")


def _setup(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.field_view import FieldView
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import EPOS_DTYPE, read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    path = tmp_path / "field.epos"
    _write_epos(path)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    records["x"], records["y"] = records["det_x"] / 2, records["det_y"] / 2
    records.tofile(path)
    (tmp_path / "field.rrng").write_text(RRNG)
    dataset = Dataset(name="field.epos", epos=read_epos(path), ranges=read_rrng(tmp_path / "field.rrng"))
    return app, dataset, FieldView()


def _start(app, dataset, view):
    view.show()
    view.set_dataset(dataset)
    _wait_until_idle(app, view)


def _side(view, theta):
    view._projection.theta_spin.setValue(theta)
    _set_combo(view._projection.view_combo, "side")


def test_detector_is_the_default_and_its_result_is_that_of_field_map(tmp_path):
    from lime_apt.analysis.field import field_map
    from lime_apt.app._projection_control import DETECTOR

    app, dataset, view = _setup(tmp_path)
    try:
        assert view._projection.view() == DETECTOR and view._projection.projection() is None
        assert not view._pixel_spin.isEnabled() and view._bin_spin.isEnabled()
        assert not view._projection.theta_spin.isEnabled()
        _start(app, dataset, view)
        request = view._result.request
        assert request.map_view == DETECTOR and request.key[-1] == (DETECTOR,)
        pf = view._result.pairs[0]
        assert pf.projection is None and pf.detector is not None
        epos = dataset.epos
        expected = field_map(epos.m_n, epos.event, epos.det_x, epos.det_y, dataset.effective_ranges, pf.pair, 8.0)
        for name in ("high", "low", "valid", "bound", "csr", "csr_err", "field", "field_err"):
            assert np.array_equal(getattr(pf.detector.result, name), getattr(expected.result, name), equal_nan=True), name
        assert view._map_plot.getAxis("bottom").labelText == "detector x (mm)"
        assert view._result.map_depth is not None
    finally:
        _close_widget(view)


@pytest.mark.parametrize("view_name, theta", [("top", 0.0), ("side", 0.0), ("side", 37.0)])
def test_a_projection_shows_field_projection_map_in_nm(tmp_path, view_name, theta):
    from lime_apt.analysis.field import field_projection_map
    from lime_apt.core.projection import Projection

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._projection.theta_spin.setValue(theta)
        _set_combo(view._projection.view_combo, view_name)
        _wait_until_idle(app, view)
        assert view._pixel_spin.isEnabled() and not view._bin_spin.isEnabled() and not view._map_sections_spin.isEnabled()
        pf = view._current_pair_field()
        assert pf.detector is None and pf.projection is not None and view._result.map_depth is None
        epos = dataset.epos
        projection = Projection(view_name, theta)
        expected = field_projection_map(
            epos.m_n, epos.event, epos.x, epos.y, epos.z, dataset.effective_ranges, pf.pair, projection, 5.0
        )
        assert np.array_equal(pf.projection.h_edges, expected.h_edges)
        for name in ("high", "low", "valid", "bound", "csr", "field"):
            assert np.array_equal(getattr(pf.projection.result, name), getattr(expected.result, name), equal_nan=True), name
        horizontal, vertical = projection.axis_labels()
        assert view._map_plot.getAxis("bottom").labelText == horizontal
        assert view._map_plot.getAxis("left").labelText == vertical
        assert view._section_label.text() == f"Whole measurement, {projection.describe()}"
        assert not view._section_slider.isEnabled()
        # the image is the map: the field where valid, NaN elsewhere (also where a valid ratio lies
        # outside the field model's range: at 5 nm in the top view every valid one does)
        shown = np.asarray(view._map_image.image)
        r = pf.projection.result
        assert shown.shape == pf.projection.shape
        assert np.array_equal(shown, pf.projection.grid(np.where(r.valid, r.field, np.nan)), equal_nan=True)
        assert (view.map_hint() == "") == bool(r.valid.any() or r.bound.any())
        # the hover text names the axes and nm
        cell = tuple(np.argwhere(pf.projection.grid(pf.projection.result.high + pf.projection.result.low) > 0)[0])
        names = projection.axis_names()
        assert view.bin_text(*cell).startswith(f"{names[0]} ") and " nm, " in view.bin_text(*cell)
        h, v = pf.projection.h_edges, pf.projection.v_edges
        assert view.bin_at((h[cell[0]] + h[cell[0] + 1]) / 2, (v[cell[1]] + v[cell[1] + 1]) / 2) == cell
        parameters = view.plot_parameters()
        assert parameters["Map view"] == projection.describe() and parameters["Pixel size [nm]"] == 5.0
        assert ("θ [°]" in parameters) == (view_name == "side")
        assert "Map bin [mm]" not in parameters
    finally:
        _close_widget(view)


def test_the_pixel_size_is_5_nm_by_default_and_after_a_reset(tmp_path):
    """5 nm, not 2: on a measured dataset not one pixel of 2 nm had the 100 ions of a pair."""
    from lime_apt.app._field_compute import DEFAULT_PIXEL_SIZE, FieldRequest

    app, dataset, view = _setup(tmp_path)
    try:
        assert DEFAULT_PIXEL_SIZE == 5.0 and FieldRequest.__dataclass_fields__["pixel_size"].default == 5.0
        assert view._pixel_spin.value() == 5.0
        _start(app, dataset, view)
        _side(view, 37.0)
        view._pixel_spin.setValue(3.0)
        _wait_until_idle(app, view)
        view._view_settings.reset()
        _wait_until_idle(app, view)
        assert view._pixel_spin.value() == 5.0 and view._result.request.pixel_size == 5.0
    finally:
        _close_widget(view)


def test_a_map_without_a_single_pixel_with_a_value_says_so(tmp_path):
    """Top or side map in which no pixel reaches `MIN_COUNTS` ions: the hint on the map, in its
    middle; with pixels that do, none. At 5 nm the Al pair has such pixels and the Sb pair not one;
    at 0.1 nm neither. The detector map has no hint either."""
    from lime_apt.analysis.field import MIN_COUNTS

    hint = f"No pixel reaches {MIN_COUNTS} ions.\nTry a larger pixel size."
    app, dataset, view = _setup(tmp_path)

    def show_pair(element):
        view._pair_combo.setCurrentIndex(next(i for i, pf in enumerate(view._result.pairs) if pf.pair.element == element))
        r = view._current_pair_field().projection.result
        return bool(r.valid.any() or r.bound.any())

    try:
        _start(app, dataset, view)
        assert view.map_hint() == ""  # the detector map
        _set_combo(view._projection.view_combo, "top")
        _wait_until_idle(app, view)
        assert show_pair("Al") and view.map_hint() == ""
        assert not show_pair("Sb") and view.map_hint() == hint
        view._pixel_spin.setValue(0.1)
        _wait_until_idle(app, view)
        assert not show_pair("Al") and view.map_hint() == hint and view._map_hint.isVisible()
        h, v = view._current_pair_field().projection.h_edges, view._current_pair_field().projection.v_edges
        position = view._map_hint.pos()
        assert position.x() == pytest.approx((h[0] + h[-1]) / 2) and position.y() == pytest.approx((v[0] + v[-1]) / 2)
        view._pixel_spin.setValue(5.0)  # from the cache
        assert show_pair("Al") and view.map_hint() == ""
    finally:
        _close_widget(view)


def test_another_map_computes_only_the_map_and_switching_back_computes_nothing(tmp_path, monkeypatch):
    app, dataset, view = _setup(tmp_path)
    calls = _count_maps(monkeypatch)
    try:
        _start(app, dataset, view)
        assert len(calls["field_map"]) == 6 and not calls["field_projection_map"]  # two pairs: overall, course, map
        assert len(calls["passes"]) == 2  # one pass over the ions per pair (issue #91)
        detector_result = view._result
        _side(view, 37.0)
        _wait_until_idle(app, view)
        assert len(calls["field_map"]) == 6, "the whole measurement or the course was computed again"
        assert len(calls["field_projection_map"]) == 2 and len(calls["passes"]) == 4
        side_result = view._result
        assert side_result.pairs[0].overall is detector_result.pairs[0].overall
        assert side_result.pairs[0].course is detector_result.pairs[0].course

        view._projection.theta_spin.setValue(38.0)  # another angle: the map again, only it
        _wait_until_idle(app, view)
        assert len(calls["field_map"]) == 6 and len(calls["field_projection_map"]) == 4

        _set_combo(view._projection.view_combo, "detector")  # back: from the cache, at once
        assert view._result is detector_result and not view.stale_hint.active
        _side(view, 37.0)
        assert view._result is side_result and not view.stale_hint.active
        _wait_until_idle(app, view)
        assert len(calls["field_map"]) == 6 and len(calls["field_projection_map"]) == 4
    finally:
        _close_widget(view)


def _wait_for(app, condition, what, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        app.processEvents()
        time.sleep(0.005)


def test_theta_changed_while_a_map_is_computed_cancels_it_and_shows_the_last_angle(tmp_path, monkeypatch):
    """The side view at 10 deg is held at a gate (only its map runs: the parts are cached); 11 and
    12 deg follow at once. The map of 10 deg is cancelled, 11 never starts (12 replaced it in the
    queue), and the result on display is that of 12 deg; 10 deg is not cached."""
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        gates = [threading.Event()]
        calls = _count_maps(monkeypatch, gates=gates)
        _side(view, 10.0)
        _wait_for(app, lambda: calls["field_projection_map"], "the map to start")
        assert view._worker.parts is not None
        view._projection.theta_spin.setValue(11.0)
        view._projection.theta_spin.setValue(12.0)
        assert view._worker.cancel_event.is_set(), "the map of 10 deg was not cancelled"
        gates[0].set()
        _wait_until_idle(app, view)
        assert view._result.request.theta == 12.0 and view._projection.theta() == 12.0
        thetas = sorted(k[-1][1] for k in dataset.results.keys() if k[0] == "field" and k[-1][0] == "side")  # noqa: SIM118 - a list
        assert thetas == [12.0], thetas
        # two pairs a map, for 10 (cancelled at its first pair) and 12 deg
        assert len(calls["field_projection_map"]) == 3
    finally:
        _close_widget(view)


def test_cancel_sets_the_projection_controls_back_to_the_map_on_display(tmp_path, monkeypatch):
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pixel_spin.setValue(3.0)
        _set_combo(view._projection.view_combo, "top")
        _wait_until_idle(app, view)
        gates = [threading.Event()]
        calls = _count_maps(monkeypatch, gates=gates)
        _side(view, 50.0)
        _wait_for(app, lambda: calls["field_projection_map"], "the map to start")
        view.cancel_running()  # the status bar's Cancel
        gates[0].set()
        _wait_until_idle(app, view)
        assert view._result.request.map_view == "top"
        assert view._projection.view() == "top" and view._pixel_spin.value() == 3.0
        assert view._pixel_spin.isEnabled() and not view._projection.theta_spin.isEnabled()
    finally:
        _close_widget(view)


def test_the_projection_settings_are_in_the_key_and_the_parts_key_leaves_them_out():
    from lime_apt.app._field_compute import FieldRequest, field_parts_key

    base = {
        "pairs": (("Al", 2, (27,), (1,), (0,)),), "events": "all", "exclude_several": False, "background": None,
        "bin_size": 8.0, "map_sections": 1, "course_sections": 20, "ranges_key": ("a",),
    }  # fmt: skip
    detector = FieldRequest(**base)
    variants = [
        FieldRequest(**base, map_view="top"),
        FieldRequest(**base, map_view="top", pixel_size=1.0),
        FieldRequest(**base, map_view="side", theta=0.0),
        FieldRequest(**base, map_view="side", theta=37.0),
        FieldRequest(**{**base, "bin_size": 4.0}),
    ]
    keys = {detector.key, *(v.key for v in variants)}
    assert len(keys) == 6
    assert {field_parts_key(k) for k in keys} == {field_parts_key(detector.key)}
    assert field_parts_key(FieldRequest(**{**base, "course_sections": 10}).key) != field_parts_key(detector.key)
    # theta means nothing for the top view
    assert FieldRequest(**base, map_view="top", theta=37.0).key == FieldRequest(**base, map_view="top").key
