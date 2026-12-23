"""The local values of the meta analysis on a side view (issue #126) are the pixels the Field tab and
the 3D volume tab show for the same side view, pixel size and minimum occupancy.

"Side" in the meta analysis is the projection of `lime_apt.core.projection.Projection` that both tabs
use ("View: Side" with the angle θ about z): every ion projected along w = -x sin θ + y cos θ onto
the plane of u = x cos θ + y sin θ (to the right) and z (upward), summed along w. The extraction
counts on that grid with the functions the tabs call; here the tabs themselves are driven and their
maps read back: the Field tab's image (the field where a pixel is valid), the 3D volume tab's 2D map
of the local PME and of the PMI. The data are those of `test_field_projection_view.py`.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget, _wait_until_idle
from test_field_projection_view import _setup, _side, _start

pytest.importorskip("PySide6")

PIXEL = 15.0  # nm: the 12,000 ions of the dataset give pixels with the 100 ions of a local field
MIN_VOXEL = 5


def _meta_result(dataset, theta):
    from lime_apt.analysis import compare
    from lime_apt.core.projection import Projection

    settings = compare.ExtractionSettings(PIXEL, projection=Projection("side", theta))
    return compare.extract(dataset.epos, dataset.effective_ranges, settings)


@pytest.mark.parametrize("theta", [0.0, 37.0])
def test_the_local_field_on_a_side_view_is_the_field_tabs_image(tmp_path, theta):
    from lime_apt.analysis import compare
    from lime_apt.analysis.field import MIN_COUNTS

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pixel_spin.setValue(PIXEL)
        _side(view, theta)
        _wait_until_idle(app, view)
        result = _meta_result(dataset, theta)
        valid = 0
        for index in range(view._pair_combo.count()):  # Al +++/++ and Sb ++/+
            view._pair_combo.setCurrentIndex(index)
            app.processEvents()
            pf = view._current_pair_field()
            key = compare.pair_key(pf.pair.element, pf.pair.n_low)
            shown = np.asarray(view._map_image.image)
            assert np.array_equal(result.maps.h_edges, pf.projection.h_edges)
            assert np.array_equal(result.maps.v_edges, pf.projection.v_edges)
            local = compare.local_values(result, "field", compare.MinCounts(field=MIN_COUNTS), key)
            assert local.dtype == shown.dtype and np.array_equal(local, shown, equal_nan=True), key
            valid += int(np.isfinite(local).sum())
        assert valid > 3  # something to compare (the pixels of Sb have fewer than 100 ions)
    finally:
        _close_widget(view)


@pytest.mark.parametrize("theta", [0.0, 37.0])
def test_the_local_pme_and_pmi_on_a_side_view_are_the_3d_volume_tabs_2d_map(tmp_path, theta):
    from test_pme_map_view import _choose, _settle

    from lime_apt.analysis import compare
    from lime_apt.app.pme_volume_view import QUANTITY_PMI, PmeVolumeView

    app, dataset, field_view = _setup(tmp_path)
    _close_widget(field_view)
    from test_app import _showing

    view = PmeVolumeView()
    try:
        view._bin_size_spin.setValue(PIXEL)
        view._min_counts_spin.setValue(MIN_VOXEL)
        _showing(view)
        view.set_dataset(dataset)
        _settle(app, view)
        view._projection.theta_spin.setValue(theta)
        _choose(view._projection.view_combo, "side")
        _choose(view._display_combo, "2d")
        _settle(app, view)
        result = _meta_result(dataset, theta)
        minimum = compare.MinCounts(pme=MIN_VOXEL, pmi=MIN_VOXEL)
        pme = view._last_map.the_map
        assert np.array_equal(result.maps.h_edges, pme.h_edges) and np.array_equal(result.maps.v_edges, pme.v_edges)
        local = compare.local_values(result, "pme", minimum)
        assert np.isfinite(local).sum() > 3
        assert np.array_equal(local, pme.pme_map, equal_nan=True)
        _choose(view._quantity_combo, QUANTITY_PMI)
        _settle(app, view)
        pmi = view._last_map.the_map
        assert np.array_equal(compare.local_values(result, "pmi", minimum), pmi.pme_map, equal_nan=True)
    finally:
        _close_widget(view)
