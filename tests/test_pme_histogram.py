"""The histogram of the voxel values in the 3D PME view (issue #152).

A collapsible section "PME histogram" under the 3D view, collapsed by default: the histogram of
the local PME of the valid voxels -- those that meet the minimum occupancy --, taken from the
result the 3D view shows (`PmeVolumeView._last_result.volume.pme_volume` and its `valid` mask), not
from a second computation. The synthetic volume below has a known distribution: every voxel is
built from a chosen number of events of two ions and of single ions, so its PME and the histogram
are known beforehand.
"""

from __future__ import annotations

import csv
import io
from itertools import product

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from test_app import _close_widget, _showing
from test_volume_view_cancel import _app, _wait

from lime_apt.analysis.multiplicity import voxel_value_histogram

VOXEL = 10.0
SHAPE = (5, 4, 3)


# --- the analysis function ----------------------------------------------------------------------


def test_histogram_counts_the_valid_values_and_leaves_out_nan():
    values = np.array([0.0, 0.2, 0.2, 0.6, 1.0, np.nan, np.nan])
    h = voxel_value_histogram(values, 0.25)
    assert h.edges.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert h.counts.tolist() == [3, 0, 1, 1]  # 1.0 is in the last bin, 0.0 in the first
    assert h.n_valid == 5 == h.counts.sum()
    assert h.mean == pytest.approx(0.4) and h.median == pytest.approx(0.2)


def test_histogram_uses_the_given_validity_mask():
    values = np.array([0.1, 0.9, 0.9, 0.5])
    valid = np.array([True, False, True, True])
    h = voxel_value_histogram(values, 0.5, valid)
    assert h.counts.tolist() == [1, 2] and h.n_valid == 3


def test_histogram_with_a_width_that_does_not_divide_one_still_ends_at_or_above_one():
    h = voxel_value_histogram(np.array([0.0, 0.5, 1.0]), 0.3)
    assert h.edges[0] == 0.0 and h.edges[-1] >= 1.0
    assert h.counts.sum() == 3 and h.counts[-1] == 1  # 1.0 is counted, in the last bin


def test_histogram_edges_are_exact_fractions_so_values_on_an_edge_are_in_the_bin_to_its_right():
    """A PME of 7/100 and the edge 7/100 are the same float, so the value is in [0.07, 0.08)."""
    h = voxel_value_histogram(np.array([7 / 100, 29 / 100, 60 / 100]), 0.01)
    assert [int(k) for k in np.flatnonzero(h.counts)] == [7, 29, 60]


def test_histogram_without_a_valid_value_is_empty_and_has_no_mean():
    h = voxel_value_histogram(np.full(5, np.nan), 0.1)
    assert h.n_valid == 0 and h.counts.sum() == 0 and np.isnan(h.mean) and np.isnan(h.median)


@pytest.mark.parametrize("width", [0.0, -0.1, float("nan")])
def test_histogram_rejects_a_bin_width_that_is_not_positive(width):
    with pytest.raises(ValueError):
        voxel_value_histogram(np.array([0.5]), width)


# --- a volume with a known distribution ----------------------------------------------------------


def _grid_dataset(tmp_path):
    """A 5 x 4 x 3 grid of 10 nm voxels, the ions of a voxel at one point inside it. Voxel (0, 0, 0) and the last one are full (10 ions) so the grid is the same at
    every minimum occupancy; the others are full with a PME of 0, .2, ... 1 (`e2` events of two
    ions, the rest single ions), thin (3 ions: one event of two and a single, PME 2/3), or empty.

    Returns the dataset and, per voxel, `(ions, PME)` of the voxels with ions."""
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import EPOS_DTYPE, read_epos

    rng = np.random.default_rng(3)
    multiplicities: list[int] = []
    coordinates: list[tuple[float, float, float]] = []
    voxels: dict[tuple[int, int, int], tuple[int, float]] = {}
    for index in product(*(range(n) for n in SHAPE)):
        draw = rng.random()
        # inside its voxel (the grid starts at the smallest coordinate, 2 nm, which voxel (0, 0, 0) holds)
        corner = tuple(2.0 + VOXEL * i + (0.0 if index == (0, 0, 0) else 5.0) for i in index)
        if index in ((0, 0, 0), tuple(n - 1 for n in SHAPE)):
            draw = 0.9
        if draw < 0.15:
            continue  # empty
        if draw < 0.35:  # thin: below the default minimum occupancy of 5
            events = [2, 1]
            voxels[index] = (3, 2 / 3)
        else:
            e2 = int(rng.integers(0, 6))
            events = [2] * e2 + [1] * (10 - 2 * e2)
            voxels[index] = (10, 2 * e2 / 10)
        for multiplicity in events:
            multiplicities.append(multiplicity)
            coordinates.extend([corner] * multiplicity)
    path = tmp_path / "grid.epos"
    make_epos_file(path, multiplicities, seed=0)
    records = np.fromfile(path, dtype=EPOS_DTYPE)
    xyz = np.array(coordinates)
    assert len(records) == len(xyz)
    records["x"], records["y"], records["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    records.tofile(path)
    return Dataset(name="grid", epos=read_epos(path), ranges=None), voxels


def _view(dataset, *, min_counts=5, width=0.1):
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    view = PmeVolumeView()
    view._bin_size_spin.setValue(VOXEL)
    view._min_counts_spin.setValue(min_counts)
    view._histogram_panel._bin_width_spin.setValue(width)
    _showing(view)
    view.set_dataset(dataset)
    _settle(view)
    return view


def _settle(view):
    app = _app()
    _wait(
        app,
        lambda: view._worker is not None and not view._worker.isRunning() and view._running_method is None
        and view._last_result is not None,
        timeout=60,
        what="the 3D volume",
    )


def _expected(voxels, min_counts, width):
    """The expected counts per bin, from the construction of the voxels alone."""
    valid = [pme for ions, pme in voxels.values() if ions >= min_counts]
    n_bins = round(1 / width)
    counts = np.zeros(n_bins, dtype=int)
    for pme in valid:
        counts[min(int(np.floor(pme / width + 1e-9)), n_bins - 1)] += 1
    return counts, len(valid)


def test_the_section_is_collapsed_by_default_and_has_the_default_bin_width(tmp_path):
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    view = PmeVolumeView()
    try:
        panel = view._histogram_panel
        assert not panel.is_expanded()
        assert panel.bin_width() == pytest.approx(0.01)
        assert panel.title() == "PME histogram"
    finally:
        _close_widget(view)


def test_the_histogram_is_that_of_the_known_volume_and_sums_to_the_valid_voxels(tmp_path):
    dataset, voxels = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        counts, n_valid = _expected(voxels, 5, 0.1)
        assert 0 < n_valid < len(voxels)  # there are thin voxels the histogram leaves out
        panel = view._histogram_panel
        assert panel.counts().tolist() == counts.tolist()
        assert panel.counts().sum() == n_valid  # the acceptance criterion: sum = valid voxels
        assert n_valid == int(np.isfinite(view._last_result.volume.pme_volume).sum())
        assert panel.edges()[0] == 0.0 and panel.edges()[-1] == pytest.approx(1.0) and len(panel.edges()) == 11
    finally:
        _close_widget(view)


def test_invalid_voxels_are_not_in_the_histogram(tmp_path):
    """The thin voxels have a PME of 2/3: at the minimum occupancy of 5 no voxel is in the bin that
    holds it (unless a full voxel is); at 2 they are."""
    dataset, voxels = _grid_dataset(tmp_path)
    thin = sum(1 for ions, _ in voxels.values() if ions == 3)
    assert thin >= 3
    view = _view(dataset)
    try:
        panel = view._histogram_panel
        high = panel.counts()[6]  # [0.6, 0.7)
        full_in_bin = sum(1 for ions, pme in voxels.values() if ions == 10 and 0.6 <= pme < 0.7)
        assert high == full_in_bin
        view._min_counts_spin.setValue(2)
        _settle_after_change(view)
        assert panel.counts()[6] == full_in_bin + thin
    finally:
        _close_widget(view)


def _settle_after_change(view):
    app = _app()
    _wait(app, lambda: view._running_method is None and view._worker is not None and not view._worker.isRunning(),
          timeout=60, what="the recomputation")
    app.processEvents()


def test_the_values_are_those_of_the_3d_view_the_same_array_and_no_second_computation(tmp_path, monkeypatch):
    from lime_apt.app import pme_volume_view as module

    dataset, _ = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        result = view._last_result
        panel = view._histogram_panel
        assert panel.values() is result.volume.pme_volume  # the very array, not a copy or a recomputation
        assert panel.valid() is result.valid

        calls = []
        for name in ("compute_pme3d", "multiplicity_volume_from_counts", "pme3d_from_counts", "multiplicity_counts"):
            original = getattr(module, name, None)
            if original is not None:
                monkeypatch.setattr(module, name, lambda *a, _n=name, _o=original, **k: (calls.append(_n), _o(*a, **k))[1])
        before = panel.counts().copy()
        panel._bin_width_spin.setValue(0.05)
        assert calls == []  # another bin width counts nothing again
        assert panel.counts().sum() == before.sum() and len(panel.counts()) == 20
        # exactly np.histogram of the 3D view's own valid values
        reference, _ = np.histogram(result.volume.pme_volume[result.valid], bins=panel.edges())
        assert panel.counts().tolist() == reference.tolist()
        # and what is drawn is these counts
        _, y = panel._curve.getData()
        assert np.asarray(y).tolist() == panel.counts().tolist()
    finally:
        _close_widget(view)


def test_the_line_under_the_plot_gives_the_valid_voxels_the_mean_and_the_median(tmp_path):
    dataset, voxels = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        values = np.array([pme for ions, pme in voxels.values() if ions >= 5])
        text = view._histogram_panel.status_text()
        assert f"{len(values)} valid voxels" in text
        assert f"mean PME {values.mean():.3f}" in text and f"median {np.median(values):.3f}" in text
    finally:
        _close_widget(view)


def test_the_histogram_follows_a_changed_voxel_size_and_another_dataset(tmp_path):
    dataset, _ = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        panel = view._histogram_panel
        n = int(panel.counts().sum())
        view._bin_size_spin.setValue(2 * VOXEL)
        _settle_after_change(view)
        assert 0 < panel.counts().sum() != n  # a different grid
        assert panel.counts().sum() == int(np.isfinite(view._last_result.volume.pme_volume).sum())
        n = int(panel.counts().sum())
        view.set_dataset(dataset)  # another dataset: nothing of the old result stays until the new one is there
        assert panel.counts().sum() == 0 and panel.values() is None and panel.status_text() == ""
        _wait(_app(), lambda: panel.values() is not None, timeout=60, what="the volume of the new dataset")
        _settle_after_change(view)
        assert panel.counts().sum() == n
    finally:
        _close_widget(view)


def test_a_2d_display_shows_no_histogram_of_a_volume_that_is_not_the_one_shown(tmp_path):
    from lime_apt.app.pme_volume_view import DISPLAY_2D

    dataset, _ = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        view._display_combo.setCurrentIndex(view._display_combo.findData(DISPLAY_2D))
        _settle_after_change(view)
        panel = view._histogram_panel
        assert panel.values() is None and panel.counts().sum() == 0
        assert "3D" in panel.empty_text()
    finally:
        _close_widget(view)


# --- remembered settings ------------------------------------------------------------------------


def test_the_collapsed_state_and_the_bin_width_are_remembered(tmp_path):
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    first = PmeVolumeView()
    try:
        first._histogram_panel.set_expanded(True)
        first._histogram_panel._bin_width_spin.setValue(0.025)
    finally:
        _close_widget(first)
    second = PmeVolumeView()
    try:
        assert second._histogram_panel.is_expanded()
        assert second._histogram_panel.bin_width() == pytest.approx(0.025)
        second._histogram_panel.set_expanded(False)
    finally:
        _close_widget(second)
    third = PmeVolumeView()
    try:
        assert not third._histogram_panel.is_expanded()
        assert third._histogram_panel.bin_width() == pytest.approx(0.025)
    finally:
        _close_widget(third)


def test_a_reset_of_the_settings_resets_the_bin_width_and_leaves_the_section_open(tmp_path):
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    view = PmeVolumeView()
    try:
        view._histogram_panel.set_expanded(True)
        view._histogram_panel._bin_width_spin.setValue(0.05)
        view._view_settings.reset()
        assert view._histogram_panel.bin_width() == pytest.approx(0.01)
        assert view._histogram_panel.is_expanded()
    finally:
        _close_widget(view)


# --- export -------------------------------------------------------------------------------------


def _histogram_entry(view):
    from lime_apt.app._plot_export import exportable_plots

    (entry,) = [e for e in exportable_plots(view) if e.title == "Histogram"]
    return entry


def test_the_data_export_has_the_bin_edges_and_the_voxel_counts_with_the_lime_header(tmp_path):
    from lime_apt.app._plot_data import export_data

    dataset, _ = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        view._histogram_panel.set_expanded(True)
        view.resize(1200, 900)
        view.show()
        _app().processEvents()
        entry = _histogram_entry(view)
        text = export_data(entry, tmp_path / "histogram.csv").read_text(encoding="utf-8")
        lines = text.splitlines()
        assert "# [LIME]" in lines  # the metadata header of every data export
        comments = [line for line in lines if line.startswith("#")]
        body = [line for line in lines if not line.startswith("#")]
        rows = list(csv.reader(io.StringIO("\n".join(body))))
        assert rows[0] == ["x_low", "x_high", "voxels"]
        panel = view._histogram_panel
        data = np.array(rows[1:], dtype=float)
        assert data[:, 0].tolist() == panel.edges()[:-1].tolist()
        assert data[:, 1].tolist() == panel.edges()[1:].tolist()
        assert data[:, 2].tolist() == panel.counts().tolist() and data[:, 2].sum() == panel.counts().sum()
        parameters = "\n".join(comments)
        assert "Histogram bin width" in parameters and "Voxel size" in parameters and "Minimum occupancy" in parameters
    finally:
        _close_widget(view)


def test_the_plot_exports_as_png_svg_and_pdf(tmp_path):
    from lime_apt.app._plot_export import PDF, PNG, SVG, ExportSettings, export_plot

    dataset, _ = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        view._histogram_panel.set_expanded(True)
        view.resize(1200, 900)
        view.show()
        _app().processEvents()
        entry = _histogram_entry(view)
        for fmt in (PNG, SVG, PDF):
            files = export_plot(entry, tmp_path / f"histogram.{fmt}", ExportSettings(fmt=fmt, dpi=60, write_metadata_file=False))
            assert files and all(f.stat().st_size > 0 for f in files)
    finally:
        _close_widget(view)


def test_a_collapsed_section_exports_nothing(tmp_path):
    dataset, _ = _grid_dataset(tmp_path)
    view = _view(dataset)
    try:
        assert _histogram_entry(view).busy_reason() == "The plot is not shown."
    finally:
        _close_widget(view)
