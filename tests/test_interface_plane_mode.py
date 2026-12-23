"""The plane mode of the interface view: the orientation of its normal (issue #110) and the margin to
the specimen's surface (issue #111). The worker is run synchronously on synthetic data with a flat
boundary (`synthetic_isosurface.layered`), whose higher-PME side is known."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import synthetic_isosurface as synth


def run_plane_worker(data, *, bin_size=2.0, min_counts=5, sigma=4.0, threshold=0.6, max_distance=20.0, **extra):
    """`InterfaceWorker` (plane mode, PME field and proxigram) on `data`; its `InterfaceResult`."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.interface_view import _FIELD_PME, PME_ONLY, InterfaceWorker

    QApplication.instance() or QApplication([])
    results, failures = [], []
    worker = InterfaceWorker(
        data.x, data.y, data.z, _FIELD_PME, None, None, -1, data.mult, bin_size, min_counts, sigma, threshold, None,
        PME_ONLY, 0.5, max_distance, event=data.event, **extra,
    )  # fmt: skip
    worker.finished_result.connect(results.append)
    worker.failed.connect(failures.append)
    worker.run()
    assert not failures, failures
    (result,) = results
    return result


def _plateau(proxigram, lo, hi):
    """Pooled fraction of the proxigram bins whose centres lie in `[lo, hi]`."""
    centres = (proxigram.edges[:-1] + proxigram.edges[1:]) / 2
    sel = (centres >= lo) & (centres <= hi)
    n = proxigram.n_ions[sel].sum()
    return float((proxigram.fraction[sel] * proxigram.n_ions[sel]).sum() / n)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("seed", [3, 4, 5])
def test_plane_normal_points_to_the_higher_pme_side(mirror, seed):
    """The boundary is at z = 24, the higher PME above it (below it with `mirror`). Whatever sign the
    SVD gives, the normal points to the higher side, and the proxigram is higher at positive distance."""
    data = synth.layered(seed=seed, mirror=mirror)
    result = run_plane_worker(data)
    expected_sign = -1.0 if mirror else 1.0
    assert result.plane.normal[2] * expected_sign > 0.9, result.plane.normal
    p = result.proxigram
    assert _plateau(p, 6, 14) > _plateau(p, -14, -6) + 0.2


# -- margin to the specimen's surface (issue #111) ---------------------------------------------------


def _expected_ions_in_proxigram(data, result, max_distance):
    """Number of ions in valid voxels within `max_distance` of the plane, counted without the
    library's own voxel lookup: the voxel of an ion from the grid's edges."""
    from lime_apt.analysis.interface import signed_distance_to_plane

    index = [
        np.clip(np.searchsorted(edges, v, side="right") - 1, 0, edges.size - 2)
        for v, edges in zip((data.x, data.y, data.z), (result.x_edges, result.y_edges, result.z_edges))
    ]
    in_valid = result.valid[tuple(index)]
    d = signed_distance_to_plane(data.x, data.y, data.z, result.plane)
    return int(np.count_nonzero(in_valid & (d >= -max_distance) & (d <= max_distance)))


def test_margin_zero_is_the_old_behaviour_bit_for_bit():
    """Without a margin the worker gives what it gave before the margin existed: the same arrays as a
    run that does not name the margin at all."""
    data = synth.layered(seed=7, radius=20.0, rim=2.0)
    default = run_plane_worker(data)
    zero = run_plane_worker(data, margin=0.0)
    for name in ("field", "points", "valid"):
        np.testing.assert_array_equal(getattr(zero, name), getattr(default, name), err_msg=name)
    np.testing.assert_array_equal(zero.plane.normal, default.plane.normal)
    for name in ("edges", "fraction", "n_ions", "fraction_err"):
        np.testing.assert_array_equal(getattr(zero.proxigram, name), getattr(default.proxigram, name), err_msg=name)
    assert default.valid_region is None and zero.valid_region is None


def _radial(result):
    """Distance of every voxel centre from the specimen's axis (the middle of the 48 nm box)."""
    cx, cy = ((e[:-1] + e[1:]) / 2 for e in (result.x_edges, result.y_edges))
    return np.hypot(cx[:, None] - 24.0, cy[None, :] - 24.0)[:, :, None] * np.ones(result.valid.shape)


def test_margin_leaves_the_outer_shell_out_of_the_points_and_the_proxigram():
    """A cylindrical specimen of radius 20 nm; its outer 2 nm have a lower PME (0.3) than the inside.
    With a margin of 4 nm the voxels near its surface are invalid, no threshold point lies in them, no
    ion of them is counted, and the plateaus are those of the inside."""
    data = synth.layered(seed=11, radius=20.0, rim=2.0)
    old = run_plane_worker(data, margin=0.0)
    new = run_plane_worker(data, margin=4.0)
    radial = _radial(new)
    assert not new.valid[radial >= 18.5].any()  # the outer shell does not count
    assert new.valid[radial <= 10.0].all()  # the inside does
    # threshold points: only between two valid voxels; without a margin the wall's crossings are points too
    points_radial = np.hypot(new.points[:, 0] - 24.0, new.points[:, 1] - 24.0)
    assert points_radial.max() < 18.5
    assert np.hypot(old.points[:, 0] - 24.0, old.points[:, 1] - 24.0).max() > 18.5
    # proxigram: exactly the ions in valid voxels (counted independently of the library's voxel lookup)
    assert int(new.proxigram.n_ions.sum()) == _expected_ions_in_proxigram(data, new, 20.0)
    assert int(new.proxigram.n_ions.sum()) < int(old.proxigram.n_ions.sum())
    # plateaus of the inside (0.4 below, 0.8 above): no ion of the shell is counted. Without the margin the
    # shell (19 % of the specimen's cross-section at PME 0.3) pulls both down
    assert abs(_plateau(new.proxigram, -20, -12) - 0.4) < 0.01
    assert abs(_plateau(new.proxigram, 12, 20) - 0.8) < 0.02
    assert new.plane.normal[2] > 0.99  # the plane is the boundary, not skewed by the wall's crossings


def test_margin_applies_to_the_field_before_smoothing_like_the_isosurface_mode():
    """The field is the isosurface mode's (`isosurface_field` with the margin): NaN in the margin."""
    from lime_apt.analysis.isosurface import isosurface_field
    from lime_apt.analysis.multiplicity import multiplicity_counts

    data = synth.layered(seed=12, radius=20.0, rim=2.0)
    counts = multiplicity_counts(data.x, data.y, data.z, data.mult, 2.0)
    expected, valid = isosurface_field(counts.multi_volume, counts.count_volume, 5, 2.0, 4.0, 4.0)
    result = run_plane_worker(data, margin=4.0)
    np.testing.assert_array_equal(result.field, expected)
    np.testing.assert_array_equal(result.valid_region, valid)


def test_plane_normal_still_points_to_the_higher_side_with_a_margin():
    for mirror in (False, True):
        result = run_plane_worker(synth.layered(seed=13, mirror=mirror, radius=20.0, rim=2.0), margin=4.0)
        assert result.plane.normal[2] * (-1.0 if mirror else 1.0) > 0.9


# -- the view: one margin for both modes -------------------------------------------------------------


def _plane_view_with(tmp_path, data, margin=None):
    """The interface view (plane mode), shown, with settings for the synthetic data, its dataset set;
    waits for the plane result."""
    from test_app import _showing
    from test_interface_isosurface import _app, _dataset, _wait

    from lime_apt.app.interface_view import InterfaceResult, InterfaceView

    app = _app()
    view = InterfaceView()
    view._bin_size_spin.setValue(2.0)
    view._min_counts_spin.setValue(5)
    view._sigma_spin.setValue(4.0)
    view._threshold_spin.setValue(0.6)
    view._proxigram_max_distance_spin.setValue(20.0)
    view._proxigram_bin_width_spin.setValue(0.5)
    if margin is not None:
        view._margin_spin.setValue(margin)
    _showing(view)
    view.set_dataset(_dataset(tmp_path, data))
    _wait(app, lambda: view._running_method is None and isinstance(view._last_result, InterfaceResult))
    return app, view


def test_margin_control_serves_both_modes_with_one_value(tmp_path):
    from test_app import _close_widget
    from test_interface_isosurface import _spy_starts, _wait

    from lime_apt.app.interface_view import DEFAULT_MARGIN, InterfaceResult, IsoResult

    app, view = _plane_view_with(tmp_path, synth.layered(seed=21, radius=20.0, rim=2.0))
    try:
        assert DEFAULT_MARGIN == 4.0 and view._margin_spin.value() == 4.0
        view._settings_panel.group("region").set_expanded(True, remember=False)  # closed by default (#113)
        assert view._margin_spin.isVisibleTo(view) and view._margin_spin not in view._iso_row_widgets
        # in the plane mode a change of the margin recomputes the plane
        starts = _spy_starts(view)
        view._margin_spin.setValue(6.0)
        _wait(app, lambda: view._running_method is None and view._last_result.valid_region is not None
              and starts == ["InterfaceWorker"], what="the plane with another margin")
        assert isinstance(view._last_result, InterfaceResult)
        # the same control, with the same value, in the isosurface mode
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
        _wait(app, lambda: view._running_method is None and isinstance(view._last_result, IsoResult), what="the features")
        assert view._margin_spin.isVisibleTo(view) and view._margin_spin.value() == 6.0
        starts.clear()
        view._margin_spin.setValue(4.0)
        _wait(app, lambda: view._running_method is None and starts == ["IsoFeatureWorker"], what="features, margin 4")
        assert any(k.startswith("Margin to surface") for k in view.plot_parameters())
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        _wait(app, lambda: view._running_method is None and isinstance(view._last_result, InterfaceResult))
        assert any(k.startswith("Margin to surface") for k in view.plot_parameters())
    finally:
        _close_widget(view)


def test_plane_mode_default_margin_leaves_the_shell_out_also_of_a_proxigram_only_recompute(tmp_path):
    """The default margin (4 nm) counts in the plane mode; changing only the proxigram's bin width
    (`ProxigramWorker`, which reuses the plane) leaves the same ions out; margin 0 counts them all."""
    from test_app import _close_widget
    from test_interface_isosurface import _wait

    data = synth.layered(seed=22, radius=20.0, rim=2.0)
    app, view = _plane_view_with(tmp_path, data)
    try:
        result = view._last_result
        assert result.valid_region is not None and not result.valid_region.all()
        with_margin = int(result.proxigram.n_ions.sum())
        assert with_margin == _expected_ions_in_proxigram(data, result, 20.0)
        # a new proxigram bin width runs the ProxigramWorker, over the same ions in the same range
        view._proxigram_bin_width_spin.setValue(1.0)
        _wait(app, lambda: view._running_method is None and view._last_result.proxigram.edges.size == 41,
              what="the proxigram with 1 nm bins")
        assert int(view._last_result.proxigram.n_ions.sum()) == with_margin
        # margin 0: every ion counts, no valid region is kept
        view._margin_spin.setValue(0.0)
        _wait(app, lambda: view._running_method is None and view._last_result.valid_region is None,
              what="the plane without a margin")
        assert int(view._last_result.proxigram.n_ions.sum()) > with_margin
    finally:
        _close_widget(view)
