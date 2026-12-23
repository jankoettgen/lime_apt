"""The 2D map of the 3D PME view, and the projection controls it shares with the field view
(issues #76, #72).

"Display: 3D | 2D": 3D is the default and computes what the view computed before; 2D shows the
pooled local PME along the projection of "View" (`multiplicity_map_counts`), with a pooled
profile. Pixel counts are kept in the dataset's `ResultCache`: switching 3D <-> 2D or Top <-> Side
back to something computed counts nothing; another angle counts again, and an angle changed while
a map is counted cancels it. Both views label, explain and remember the projection alike.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_volume_view_cancel import _app, _plane_dataset, _slow_down, _wait

pytest.importorskip("PySide6")


def _view(tmp_path, dataset=None):
    from test_app import _showing

    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    view = PmeVolumeView()
    view._bin_size_spin.setValue(10.0)
    view._min_counts_spin.setValue(5)
    _showing(view)
    view.set_dataset(_plane_dataset(tmp_path) if dataset is None else dataset)
    return view


def _ranged_dataset(tmp_path):
    """The dataset of `test_pme_selection.py`: 4000 events, Al and Ni ranges and unranged ions."""
    from synthetic import make_epos_file
    from test_pme_selection import RRNG

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    rng = np.random.default_rng(0)
    make_epos_file(tmp_path / "d.epos", rng.choice([1, 2, 3], size=4000, p=[0.6, 0.3, 0.1]), seed=0)
    (tmp_path / "d.rrng").write_text(RRNG)
    return Dataset(name="d.epos", epos=read_epos(tmp_path / "d.epos"), ranges=read_rrng(tmp_path / "d.rrng"))


def _idle(view):
    worker = view._worker
    return worker is not None and not worker.isRunning() and view._running_method is None


def _settle(app, view):
    _wait(app, lambda: _idle(view), timeout=60, what="the computation")


def _choose(combo, data):
    combo.setCurrentIndex(combo.findData(data))


def _count(monkeypatch):
    """Count the calls of the 3D and the 2D counting in the view's module."""
    from lime_apt.app import pme_volume_view as module

    calls = {"3d": 0, "2d": 0}
    volume, the_map = module.compute_pme3d, module.multiplicity_map_counts  # 3D: the 3D PME kernel (issue #147)

    def counting_volume(*args, **kwargs):
        calls["3d"] += 1
        return volume(*args, **kwargs)

    def counting_map(*args, **kwargs):
        calls["2d"] += 1
        return the_map(*args, **kwargs)

    monkeypatch.setattr(module, "compute_pme3d", counting_volume)
    monkeypatch.setattr(module, "multiplicity_map_counts", counting_map)
    return calls


def test_3d_is_the_default_and_the_2d_controls_wait_for_it(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _view(tmp_path)
    try:
        _settle(app, view)
        assert view._display() == "3d" and view._image_stack.currentWidget() is view._gl_holder
        assert not view._projection.view_combo.isEnabled() and view._map_axis_combo.isHidden()
        assert view._color_bar in view._plots_widget.ci.items
        assert view._last_result is not None and view._last_map is None
        assert view.plot_parameters()["Display"] == "3D"
    finally:
        _close_widget(view)


@pytest.mark.parametrize("view_name, theta", [("top", 0.0), ("side", 0.0), ("side", 90.0), ("side", 37.0)])
def test_the_2d_map_is_the_pooled_pme_of_the_projection(tmp_path, view_name, theta):
    from test_app import _close_widget

    from lime_apt.analysis.multiplicity import (
        multiplicity_map_counts,
        multiplicity_map_from_counts,
        multiplicity_map_profile,
    )
    from lime_apt.core.projection import Projection

    app = _app()
    view = _view(tmp_path)
    try:
        _settle(app, view)
        view._projection.theta_spin.setValue(theta)
        _choose(view._projection.view_combo, view_name)
        _choose(view._display_combo, "2d")
        _settle(app, view)
        assert view._image_stack.currentWidget() is view._map_box
        assert view._color_bar not in view._plots_widget.ci.items  # the 3D bar gives way
        assert view._projection.view_combo.isEnabled() and not view._opacity_slider.isEnabled()
        epos = view._dataset.epos
        projection = Projection(view_name, theta)
        counts = multiplicity_map_counts(epos.x, epos.y, epos.z, epos.mult, 10.0, projection)
        expected = multiplicity_map_from_counts(counts, 5)
        shown = view._last_map.the_map
        assert shown.projection == projection
        assert np.array_equal(shown.pme_map, expected.pme_map, equal_nan=True)
        assert np.array_equal(np.asarray(view._map_image.image), expected.pme_map, equal_nan=True)
        axis = view._map_axis_combo.currentData()
        assert axis == 1  # the vertical axis by default
        profile = multiplicity_map_profile(counts, axis, 5)
        if view_name == "side":
            from lime_apt.analysis.depth import profile_over_depth

            assert view._profile_plot.getAxis("bottom").labelText.startswith("Depth")
            direction = view._last_map.depth_direction
            assert direction is not None
            _, over_depth = profile_over_depth(profile.edges, profile.profile, direction=direction)
            assert np.array_equal(view._profile_curve.yData, over_depth, equal_nan=True)
        else:
            assert np.array_equal(view._profile_curve.yData, profile.profile, equal_nan=True)
        horizontal, vertical = projection.axis_labels()
        assert view._map_plot.getAxis("bottom").labelText == horizontal
        assert view._map_plot.getAxis("left").labelText == vertical
        assert view._map_axis_combo.itemText(0) == projection.axis_names()[0]
        parameters = view.plot_parameters()
        assert parameters["Display"] == "2D" and parameters["Pixel size [nm]"] == 10.0
        assert parameters["View"] == ("top (x–y)" if view_name == "top" else "side")
        assert ("θ [°]" in parameters) == (view_name == "side")
    finally:
        _close_widget(view)


def test_a_selection_and_the_minimum_occupancy_reach_the_map(tmp_path):
    from test_app import _close_widget

    from lime_apt.analysis.multiplicity import (
        multiplicity_map_counts,
        multiplicity_map_from_counts,
    )
    from lime_apt.core.projection import Projection
    from lime_apt.io.rrng import assign_species

    app = _app()
    dataset = _ranged_dataset(tmp_path)
    view = _view(tmp_path, dataset)
    try:
        _settle(app, view)
        view._bin_size_spin.setValue(20.0)
        view._min_counts_spin.setValue(3)
        view._projection.theta_spin.setValue(37.0)
        _choose(view._projection.view_combo, "side")
        _choose(view._display_combo, "2d")
        _choose(view._ions_combo, "unranged")
        _settle(app, view)
        epos = dataset.epos
        species_index = assign_species(epos.m_n, dataset.effective_ranges, on_overlap="mark")
        counts = multiplicity_map_counts(
            epos.x, epos.y, epos.z, epos.mult, 20.0, Projection("side", 37.0), species_index=species_index, species=(-1,)
        )
        expected = multiplicity_map_from_counts(counts, 3)
        assert counts.count_map.sum() == np.count_nonzero(species_index == -1)
        assert np.array_equal(view._last_map.the_map.pme_map, expected.pme_map, equal_nan=True)
        assert np.array_equal(view._last_map.the_map.count_map, counts.count_map)
    finally:
        _close_widget(view)


def test_switching_back_to_what_was_counted_counts_nothing_another_angle_counts_again(tmp_path, monkeypatch):
    from test_app import _close_widget

    app = _app()
    calls = _count(monkeypatch)
    view = _view(tmp_path)
    try:
        _settle(app, view)
        assert calls == {"3d": 1, "2d": 0}
        _choose(view._display_combo, "2d")  # top
        _settle(app, view)
        assert calls == {"3d": 1, "2d": 1}
        view._projection.theta_spin.setValue(37.0)
        _choose(view._projection.view_combo, "side")
        _settle(app, view)
        assert calls == {"3d": 1, "2d": 2}
        _choose(view._projection.view_combo, "top")  # counted before
        _settle(app, view)
        _choose(view._display_combo, "3d")  # the 3D counts of the last computation
        _settle(app, view)
        _choose(view._display_combo, "2d")
        _settle(app, view)
        _choose(view._projection.view_combo, "side")
        _settle(app, view)
        view._min_counts_spin.setValue(7)  # the minimum occupancy and the profile axis count nothing
        _settle(app, view)
        _choose(view._map_axis_combo, 0)
        _settle(app, view)
        assert calls == {"3d": 1, "2d": 2}, calls
        assert view._last_map.the_map.min_counts == 7 and view._last_map.axis == 0
        view._projection.theta_spin.setValue(38.0)  # another angle: counted
        _settle(app, view)
        assert calls == {"3d": 1, "2d": 3}
    finally:
        _close_widget(view)


def test_an_angle_changed_while_a_map_is_counted_cancels_it_and_shows_the_last_angle(tmp_path, monkeypatch):
    from test_app import _close_widget

    app = _app()
    view = _view(tmp_path)
    try:
        _settle(app, view)
        view._projection.theta_spin.setValue(10.0)
        _choose(view._projection.view_combo, "side")
        slow = _slow_down(monkeypatch)
        starts = []
        start_run = view._start_run
        view._start_run = lambda method, worker: (starts.append(worker), start_run(method, worker))
        _choose(view._display_combo, "2d")
        _wait(app, lambda: len(slow) >= 3, what="the counting to run")
        slow.gate.close(app)
        for theta in (11.0, 12.0, 13.0):
            view._projection.theta_spin.setValue(theta)
            app.processEvents()
        assert len(starts) == 1 and starts[0].cancel_event.is_set()
        slow.gate.open()
        _settle(app, view)
        assert len(starts) == 2, "the angles in between started computations of their own"
        assert view._last_map.the_map.projection.theta == 13.0
        keys = [k for k in view._dataset.results.keys() if k[0] == "pme-map"]  # noqa: SIM118 - a list
        assert [k[-1] for k in keys] == [("side", 13.0)], keys
    finally:
        _close_widget(view)


def test_the_pixel_text_gives_the_summed_counts_and_the_pooled_pme(tmp_path):
    from test_app import _close_widget

    app = _app()
    view = _view(tmp_path)
    try:
        _settle(app, view)
        _choose(view._display_combo, "2d")
        _settle(app, view)
        the_map = view._last_map.the_map
        filled = tuple(np.argwhere(np.isfinite(the_map.pme_map))[0])
        text = view.map_pixel_text(*filled)
        count, multi = the_map.count_map[filled], the_map.multi_map[filled]
        assert text.startswith("x ") and f"{count:.0f} selected ions along the line of sight" in text
        assert f"Local PME {multi / count:.4f} (pooled)" in text
        h, v = the_map.h_edges, the_map.v_edges
        assert view.map_pixel_at((h[filled[0]] + h[filled[0] + 1]) / 2, (v[filled[1]] + v[filled[1] + 1]) / 2) == filled
        assert view.map_pixel_at(h[-1] + 1, v[0]) is None
    finally:
        _close_widget(view)


# --- the shared controls ---------------------------------------------------------------------


def test_both_views_label_explain_and_bound_the_projection_alike(tmp_path):
    from test_app import _close_widget

    from lime_apt.app import _projection_control as pc
    from lime_apt.app.field_view import FieldView
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    field, pme = FieldView(), PmeVolumeView()
    try:
        a, b = field._projection, pme._projection
        items = [a.view_combo.itemText(i) for i in range(a.view_combo.count())]
        assert items == ["Detector", "Top (x–y)", "Side"]
        assert [b.view_combo.itemText(i) for i in range(b.view_combo.count())] == items[1:]
        assert a.view_combo.toolTip().startswith(b.view_combo.toolTip())
        for spin_a, spin_b in ((a.theta_spin, b.theta_spin),):
            assert (spin_a.minimum(), spin_a.maximum(), spin_a.singleStep(), spin_a.suffix()) == (
                spin_b.minimum(), spin_b.maximum(), spin_b.singleStep(), spin_b.suffix()
            )
            assert spin_a.toolTip() == spin_b.toolTip() == pc.THETA_TOOLTIP
        labels = {w.text() for view in (field, pme) for w in view.findChildren(type(field._bin_label))}
        assert pc.VIEW_LABEL in labels and pc.THETA_LABEL in labels
        for view in (field, pme):
            assert pc.EXPLANATION in view._explanation_label._details
        # the same choice is the same projection in both (the 3D PME view's only in 2D, else disabled)
        assert not b.ninety_button.isEnabled()
        _choose(pme._display_combo, "2d")
        for control in (a, b):
            control.theta_spin.setValue(37.0)
            _choose(control.view_combo, "side")
        assert a.projection() == b.projection()
        assert a.parameters() == b.parameters() == {"View": "side", "θ [°]": 37.0}
        a.ninety_button.click()
        b.ninety_button.click()
        assert a.theta() == b.theta() == 90.0
    finally:
        _close_widget(field)
        _close_widget(pme)


def test_the_projection_is_remembered_per_view_and_reset_to_detector_and_3d(tmp_path):
    from test_app import _close_widget

    from lime_apt.app.field_view import FieldView
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    field, pme = FieldView(), PmeVolumeView()
    try:
        field._projection.theta_spin.setValue(37.0)
        _choose(field._projection.view_combo, "side")
        pme._projection.theta_spin.setValue(12.0)
        _choose(pme._projection.view_combo, "top")
        _choose(pme._display_combo, "2d")
    finally:
        _close_widget(field)
        _close_widget(pme)
    field, pme = FieldView(), PmeVolumeView()
    try:
        assert (field._projection.view(), field._projection.theta()) == ("side", 37.0)
        assert (pme._projection.view(), pme._projection.theta(), pme._display()) == ("top", 12.0, "2d")
        assert pme._image_stack.currentWidget() is pme._map_box  # the restored display is shown
        field._view_settings.reset()
        pme._view_settings.reset()
        assert (field._projection.view(), field._projection.theta()) == ("detector", 0.0)
        assert (pme._projection.view(), pme._projection.theta(), pme._display()) == ("top", 0.0, "3d")
        assert pme._image_stack.currentWidget() is pme._gl_holder
        assert pme._color_bar in pme._plots_widget.ci.items
    finally:
        _close_widget(field)
        _close_widget(pme)


def test_a_2d_map_without_a_single_pixel_at_the_minimum_occupancy_says_so(tmp_path):
    """A minimum occupancy no pixel reaches: the hint on the map, in its middle; a reachable one:
    none (the same counts, from the cache)."""
    from test_app import _close_widget

    app = _app()
    view = _view(tmp_path)
    try:
        _settle(app, view)
        _choose(view._display_combo, "2d")
        _settle(app, view)
        assert np.isfinite(view._last_map.the_map.pme_map).any() and view.map_hint() == ""
        view._min_counts_spin.setValue(1_000_000)
        _settle(app, view)
        the_map = view._last_map.the_map
        assert not np.isfinite(the_map.pme_map).any()
        assert view.map_hint() == (
            "No pixel reaches 1000000 selected ions.\nTry a larger pixel size or a lower minimum occupancy."
        )
        h, v = the_map.h_edges, the_map.v_edges
        position = view._map_hint.pos()
        assert position.x() == pytest.approx((h[0] + h[-1]) / 2) and position.y() == pytest.approx((v[0] + v[-1]) / 2)
        view._min_counts_spin.setValue(5)
        _settle(app, view)
        assert view.map_hint() == ""
    finally:
        _close_widget(view)


def _split_view(app, display=None):
    from gui_helpers import show_at

    from lime_apt.app.pme_volume_view import PmeVolumeView

    view = PmeVolumeView()
    if display is not None:
        _choose(view._display_combo, display)
    show_at(view, 1300, 800)
    for _ in range(5):
        app.processEvents()
    return view


def test_in_2d_map_and_profile_share_the_width_and_each_display_keeps_its_split(tmp_path):
    """3D keeps the split Qt gives (the image about a quarter of the width, as before #76); 2D
    halves the width; a split dragged in one display comes back with it, the other's stays."""
    import json

    from test_app import _close_widget

    app = _app()
    view = _split_view(app)
    try:
        three_d = view.split_sizes()
        total = sum(three_d)
        assert three_d[0] < total / 3, three_d  # Qt's split: the plots take the most
        _choose(view._display_combo, "2d")
        app.processEvents()
        half = view.split_sizes()
        assert sum(half) == total and abs(half[0] - half[1]) <= 1, half
        view._splitter.setSizes([700, total - 700])
        dragged = view.split_sizes()
        _choose(view._display_combo, "3d")
        app.processEvents()
        assert view.split_sizes() == three_d
        _choose(view._display_combo, "2d")
        app.processEvents()
        assert view.split_sizes() == dragged
        assert json.loads(view.display_splits()) == {"2d": dragged, "3d": three_d}
    finally:
        _close_widget(view)


def test_a_view_that_starts_in_2d_halves_the_width_and_restores_saved_splits(tmp_path):
    """Started in 2D (a remembered setting): half and half once laid out, its 3D the default
    proportion. Saved splits come back per display; unusable ones are left out."""
    import json

    from test_app import _close_widget

    app = _app()
    view = _split_view(app, "2d")
    try:
        half = view.split_sizes()
        assert abs(half[0] - half[1]) <= 1, half
        _choose(view._display_combo, "3d")
        app.processEvents()
        first, second = view.split_sizes()
        assert abs(first - (first + second) / 4) <= 1, (first, second)
    finally:
        _close_widget(view)

    view = _split_view(app)
    try:
        total = sum(view.split_sizes())
        default_3d = view.split_sizes()
        for unusable in ("", "not json", "[1, 2]", json.dumps({"3d": [0, total]}), json.dumps({"3d": [1_000_000, 300]})):
            view.restore_display_splits(unusable)
            assert view.split_sizes() == default_3d, unusable
        view.restore_display_splits(json.dumps({"3d": [500, total - 500], "2d": [800, total - 800]}))
        assert view.split_sizes() == [500, total - 500]
        _choose(view._display_combo, "2d")
        app.processEvents()
        assert view.split_sizes() == [800, total - 800]
    finally:
        _close_widget(view)
