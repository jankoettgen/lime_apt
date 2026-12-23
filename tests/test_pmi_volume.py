"""3D volume of the probability of molecular ions, PMI (issue #122).

PMI of a voxel is the Composition tab's PMI restricted to the ions in it: its numerator is the
ranged ions of a molecular species (more than one atom), its denominator all ranged ions
(unranged and ambiguous ions in neither), counted over ions
(`lime_apt.analysis.composition.molecular_ion_fraction`). Summed over all voxels, numerator and
denominator are exactly the whole tip's `n_molecular` and `n_assigned`. The grid is that of all
ions, the same as for the PME.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from lime_apt.analysis.composition import molecular_ion_fraction
from lime_apt.analysis.multiplicity import (
    molecular_ion_counts,
    molecular_ion_map_counts,
    multiplicity_counts,
    multiplicity_map_counts,
    multiplicity_volume_from_counts,
)
from lime_apt.core.projection import SIDE, TOP, Projection

BIN = 0.5
N_ATOMS = np.array([1, 2, 1])  # species 0: atom, 1: molecule, 2: atom


def _ions(n=6000, seed=7):
    """As `test_pme_selection._ions`: events of 1-3 ions in order, species -2..2."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2])
    sizes = sizes[: np.searchsorted(np.cumsum(sizes), n, side="right")]
    event = np.repeat(np.arange(sizes.size), sizes)
    mult = np.repeat(sizes, sizes).astype(np.int64)
    m = event.size
    x, y, z = ((lo + rng.random(m) * span).astype(">f4") for lo, span in ((-6.0, 5.0), (1.0, 4.0), (-20.0, 8.0)))
    species = rng.integers(-2, 3, size=m)
    return x, y, z, mult, event, species


def _equal(a, b):
    return np.array_equal(a, b, equal_nan=True)


# --- the analysis ----------------------------------------------------------------------------------


@pytest.mark.parametrize("n_threads, block_size", [(1, None), (3, 97)])
def test_the_counts_match_a_plain_numpy_reference(n_threads, block_size):
    x, y, z, _, _, species = _ions()
    counts = molecular_ion_counts(x, y, z, species, N_ATOMS, BIN, n_threads=n_threads, block_size=block_size)
    ranged = species >= 0
    molecular = ranged & (N_ATOMS[np.where(ranged, species, 0)] > 1)
    edges = [counts.x_edges, counts.y_edges, counts.z_edges]
    position = np.column_stack([x, y, z])
    assert _equal(counts.count_volume, np.histogramdd(position[ranged], bins=edges)[0])
    assert _equal(counts.multi_volume, np.histogramdd(position[molecular], bins=edges)[0])
    assert molecular.any() and (~ranged).any() and (species == -2).any()


def test_the_grid_is_that_of_all_ions_like_the_pme():
    x, y, z, mult, _, species = _ions()
    pme = multiplicity_counts(x, y, z, mult, BIN)
    pmi = molecular_ion_counts(x, y, z, species, N_ATOMS, BIN)
    for name in ("x_edges", "y_edges", "z_edges"):
        assert _equal(getattr(pmi, name), getattr(pme, name)), name
    assert pmi.count_volume.shape == pme.count_volume.shape


@pytest.mark.parametrize("min_counts", [1, 3])
def test_summed_over_all_voxels_numerator_and_denominator_are_the_whole_tips(min_counts):
    x, y, z, _, event, species = _ions()
    whole = molecular_ion_fraction(species, N_ATOMS, event=event)
    counts = molecular_ion_counts(x, y, z, species, N_ATOMS, BIN)
    assert counts.multi_volume.sum() == whole.n_molecular
    assert counts.count_volume.sum() == whole.n_assigned
    assert counts.multi_volume.sum() / counts.count_volume.sum() == whole.fraction  # bit for bit
    assert whole.n_unranged > 0 and whole.n_ambiguous > 0  # in neither sum
    volume = multiplicity_volume_from_counts(counts, min_counts)
    kept = counts.count_volume >= min_counts
    with np.errstate(divide="ignore", invalid="ignore"):
        share = counts.multi_volume / counts.count_volume
    assert _equal(volume.pme_volume[kept], share[kept])
    assert np.isnan(volume.pme_volume[~kept]).all()


def test_a_roi_restricts_the_ions_before_the_grid_is_chosen():
    x, y, z, _, _, species = _ions()
    roi = ((-5.0, -3.0), (1.0, 5.0), (-20.0, -12.0))
    inside = (x >= -5.0) & (x <= -3.0)
    counts = molecular_ion_counts(x, y, z, species, N_ATOMS, BIN, roi=roi)
    expected = molecular_ion_counts(x[inside], y[inside], z[inside], species[inside], N_ATOMS, BIN, roi=((-5.0, -3.0), (1.0, 5.0), (-20.0, -12.0)))
    assert _equal(counts.count_volume, expected.count_volume) and _equal(counts.multi_volume, expected.multi_volume)


def test_without_any_ranged_ion_every_voxel_is_empty():
    x, y, z, _, _, _ = _ions(500)
    counts = molecular_ion_counts(x, y, z, np.full(x.size, -1), N_ATOMS, BIN)
    assert counts.count_volume.sum() == 0 and counts.multi_volume.sum() == 0
    assert np.isnan(multiplicity_volume_from_counts(counts, 1).pme_volume).all()


@pytest.mark.parametrize(
    "projection, line_of_sight", [(Projection(TOP), 2), (Projection(SIDE, 0.0), 1), (Projection(SIDE, 90.0), 0)]
)
def test_the_map_is_the_volume_summed_along_the_line_of_sight(projection, line_of_sight):
    x, y, z, mult, _, species = _ions()
    pixels = molecular_ion_map_counts(x, y, z, species, N_ATOMS, BIN, projection, block_size=101, n_threads=2)
    voxels = molecular_ion_counts(x, y, z, species, N_ATOMS, BIN)
    assert _equal(pixels.count_map, voxels.count_volume.sum(axis=line_of_sight))
    assert _equal(pixels.multi_map, voxels.multi_volume.sum(axis=line_of_sight))
    pme = multiplicity_map_counts(x, y, z, mult, BIN, projection)
    assert _equal(pixels.h_edges, pme.h_edges) and _equal(pixels.v_edges, pme.v_edges)


# --- the view -----------------------------------------------------------------------------------------

RRNG = """[Ions]
Number=2
Ion1=Al
Ion2=Ni
[Ranges]
Number=3
Range1=5.0000 60.0000 Vol:0.01661 Al:1 Color:FF0000
Range2=60.0000 110.0000 Vol:0.01661 Al:2 Color:0000FF
Range3=100.0000 150.0000 Vol:0.01094 Ni:1 Color:00FF00
"""
VIEW_BIN = 10.0


def _app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def dataset(tmp_path):
    from synthetic import make_epos_file

    from lime_apt.app.load_worker import Dataset, describe_source
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    rng = np.random.default_rng(0)
    make_epos_file(tmp_path / "d.epos", rng.choice([1, 2, 3], size=4000, p=[0.6, 0.3, 0.1]), seed=0)
    (tmp_path / "d.rrng").write_text(RRNG)
    return Dataset(
        name="d.epos", epos=read_epos(tmp_path / "d.epos"), ranges=read_rrng(tmp_path / "d.rrng"),
        source=describe_source(tmp_path / "d.epos", tmp_path / "d.rrng"),
    )  # fmt: skip


def _wait(app, view, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if view._running_method is None and view._worker is not None and not view._worker.isRunning():
            app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("no result")


def _view(app, dataset):
    from test_app import _showing

    from lime_apt.app.pme_volume_view import PmeVolumeView

    view = PmeVolumeView()
    _showing(view)
    view._bin_size_spin.setValue(VIEW_BIN)
    view.set_dataset(dataset)
    _wait(app, view)
    return view


def _choose_quantity(app, view, data):
    index = view._quantity_combo.findData(data)
    assert index >= 0
    view._quantity_combo.setCurrentIndex(index)
    _wait(app, view)


def _tip(dataset):
    from lime_apt.io.rrng import assign_species

    species = assign_species(dataset.epos.m_n, dataset.effective_ranges, on_overlap="mark")
    return molecular_ion_fraction(species, dataset.effective_ranges.n_atoms, event=dataset.epos.event)


def test_the_quantity_is_pme_by_default_and_both_are_offered(dataset):
    app = _app()
    from test_app import _close_widget

    view = _view(app, dataset)
    try:
        combo = view._quantity_combo
        assert [combo.itemText(i) for i in range(combo.count())] == ["PME", "PMI"]
        assert combo.currentData() == "pme" and combo.isEnabled()
        assert "PMI" in combo.toolTip() and "PME" in combo.toolTip()
    finally:
        _close_widget(view)


def test_the_view_in_pmi_sums_to_the_composition_tabs_whole_tip(dataset):
    app = _app()
    from test_app import _close_widget

    whole = _tip(dataset)
    assert whole.n_molecular > 0 and whole.n_unranged > 0 and whole.n_ambiguous > 0
    view = _view(app, dataset)
    try:
        _choose_quantity(app, view, "pmi")
        counts = view._volume_cache.get(view._volume_key())
        assert counts.multi_volume.sum() == whole.n_molecular
        assert counts.count_volume.sum() == whole.n_assigned
        assert counts.multi_volume.sum() / counts.count_volume.sum() == whole.fraction
        volume = view._last_result.volume
        kept = counts.count_volume >= view._min_counts_spin.value()
        with np.errstate(divide="ignore", invalid="ignore"):
            share = counts.multi_volume / counts.count_volume
        assert _equal(volume.pme_volume[kept], share[kept])
        assert view.plot_parameters()["Quantity"] == "PMI"
        assert "PMI" in view._color_bar.getAxis("left").labelText
        assert "PMI" in view._profile_plot.getAxis("left").labelText
    finally:
        _close_widget(view)


def test_the_2d_map_in_pmi_sums_to_the_composition_tabs_whole_tip(dataset):
    app = _app()
    from test_app import _close_widget

    whole = _tip(dataset)
    view = _view(app, dataset)
    try:
        _choose_quantity(app, view, "pmi")
        view._display_combo.setCurrentIndex(view._display_combo.findData("2d"))
        _wait(app, view)
        the_map = view._last_map.the_map
        assert the_map.multi_map.sum() == whole.n_molecular and the_map.count_map.sum() == whole.n_assigned
    finally:
        _close_widget(view)


def test_the_exported_plots_are_not_named_after_a_quantity_they_may_not_show(dataset):
    """The profile and the 2D map show the PME or the PMI: their names in an export (the file name,
    the dialog, `plot` in the parameters) name neither, the parameters say which ("Quantity")."""
    app = _app()
    from test_app import _close_widget

    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        plot_metadata,
    )

    view = _view(app, dataset)
    try:
        for quantity, display in (("pmi", "2d"), ("pmi", "3d"), ("pme", "2d"), ("pme", "3d")):
            _choose_quantity(app, view, quantity)
            view._display_combo.setCurrentIndex(view._display_combo.findData(display))
            _wait(app, view)
            for entry in exportable_plots(view):
                assert "PME" not in entry.title and "PMI" not in entry.title, entry.title
                if entry.busy_reason() is None and not entry.is_gl:
                    meta = plot_metadata(entry, ExportSettings(), (120.0, 90.0), None, None)
                    assert meta["Parameters"]["Quantity"] == quantity.upper()
                    assert quantity.upper() not in meta["Plot"]["plot"] and "PME" not in meta["Plot"]["plot"]
    finally:
        _close_widget(view)


def test_switching_back_to_pme_gives_the_bit_identical_pme_volume(dataset):
    app = _app()
    from test_app import _close_widget

    epos = dataset.epos
    expected = multiplicity_volume_from_counts(multiplicity_counts(epos.x, epos.y, epos.z, epos.mult, VIEW_BIN), 3)
    view = _view(app, dataset)
    try:
        _choose_quantity(app, view, "pmi")
        _choose_quantity(app, view, "pme")
        assert _equal(view._last_result.volume.pme_volume, expected.pme_volume)
    finally:
        _close_widget(view)


def test_without_a_range_file_pmi_cannot_be_chosen_and_the_view_shows_the_pme(tmp_path):
    app = _app()
    from synthetic import make_epos_file
    from test_app import _close_widget

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    make_epos_file(tmp_path / "n.epos", np.random.default_rng(1).choice([1, 2], size=500), seed=1)
    view = _view(app, Dataset(name="n", epos=read_epos(tmp_path / "n.epos"), ranges=None))
    try:
        combo = view._quantity_combo
        assert not combo.isEnabled() and "range file" in combo.toolTip()
        assert view._last_result is not None and view._error_banner.isHidden()
        assert view.plot_parameters()["Quantity"] == "PME"
    finally:
        _close_widget(view)


def test_a_remembered_pmi_without_a_range_file_shows_the_pme_and_is_kept_for_the_next_dataset(dataset, tmp_path):
    app = _app()
    from synthetic import make_epos_file
    from test_app import _close_widget

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    make_epos_file(tmp_path / "n.epos", np.random.default_rng(1).choice([1, 2], size=500), seed=1)
    bare = Dataset(name="n", epos=read_epos(tmp_path / "n.epos"), ranges=None)
    view = _view(app, dataset)
    try:
        _choose_quantity(app, view, "pmi")
        view.set_dataset(bare)
        _wait(app, view)
        assert view._quantity() == "pme" and view._quantity_combo.currentData() == "pmi"
        view.set_dataset(dataset)
        _wait(app, view)
        assert view._quantity() == "pmi"
    finally:
        _close_widget(view)


def test_the_ion_selection_does_not_apply_to_the_pmi(dataset):
    app = _app()
    from test_app import _close_widget

    view = _view(app, dataset)
    try:
        _choose_quantity(app, view, "pmi")
        assert not view._ions_combo.isEnabled() and "PMI" in view._ions_combo.toolTip()
        _choose_quantity(app, view, "pme")
        assert view._ions_combo.isEnabled()
    finally:
        _close_widget(view)


def test_the_stored_settings_of_the_old_tab_stay_valid_and_the_quantity_is_remembered(dataset):
    """The view's class and the keys of its settings are those of the 3D PME tab: nothing to migrate."""
    _app()
    from test_app import _close_widget

    from lime_apt.app._settings_common import view_settings_group
    from lime_apt.app.pme_volume_view import PmeVolumeView

    view = PmeVolumeView()
    try:
        names = view._view_settings.names()
        for key in ("voxel_size", "min_occupancy", "profile_axis", "opacity", "colormap", "fix_range",
                    "interpolation", "show_axes", "grid", "display", "profile_axis_2d"):  # fmt: skip
            assert key in names, key
        assert "quantity" in names and view._view_settings.default("quantity") == "pme"
        assert view._view_settings.group == view_settings_group("PmeVolumeView")
    finally:
        _close_widget(view)


# --- the color range is fixed to 0-1 per quantity (follow-up of issue #122) -------------------------


def _finite_range(volume):
    finite = volume.pme_volume[np.isfinite(volume.pme_volume)]
    return float(finite.min()), float(finite.max())


def test_the_range_is_fixed_to_0_1_for_the_pme_and_automatic_for_the_pmi(dataset):
    app = _app()
    from test_app import _close_widget

    view = _view(app, dataset)
    try:
        assert view._fixed_range_checkbox.isChecked() and view._default_range() == (0.0, 1.0)
        assert (view._last_result.lo, view._last_result.hi) == (0.0, 1.0)
        _choose_quantity(app, view, "pmi")
        assert not view._fixed_range_checkbox.isChecked() and view._default_range() == (None, None)
        lo, hi = _finite_range(view._last_result.volume)
        assert (view._last_result.lo, view._last_result.hi) == (lo, hi)  # the data's own range
        _choose_quantity(app, view, "pme")
        assert view._fixed_range_checkbox.isChecked()
        assert (view._last_result.lo, view._last_result.hi) == (0.0, 1.0)
    finally:
        _close_widget(view)


def test_the_choice_is_kept_per_quantity_and_stored_under_its_own_key(dataset):
    app = _app()
    from test_app import _close_widget

    view = _view(app, dataset)
    try:
        assert view._view_settings.default("fix_range") is True and view._view_settings.default("fix_range_pmi") is False
        _choose_quantity(app, view, "pmi")
        view._fixed_range_checkbox.setChecked(True)  # PMI to 0-1
        _wait(app, view)
        assert view._view_settings.value("fix_range_pmi") is True and view._view_settings.value("fix_range") is True
        _choose_quantity(app, view, "pme")
        view._fixed_range_checkbox.setChecked(False)
        _wait(app, view)
        assert view._view_settings.value("fix_range") is False and view._view_settings.value("fix_range_pmi") is True
        _choose_quantity(app, view, "pmi")
        assert view._fixed_range_checkbox.isChecked()
        _choose_quantity(app, view, "pme")
        assert not view._fixed_range_checkbox.isChecked()
    finally:
        _close_widget(view)


def test_a_stored_pme_choice_stays_valid_and_the_pmi_has_its_own(dataset):
    """The key of the PME is the one the 3D PME tab stored; a second view starts from what the first stored."""
    app = _app()
    from test_app import _close_widget

    from lime_apt.app.pme_volume_view import PmeVolumeView

    first = _view(app, dataset)
    try:
        first._fixed_range_checkbox.setChecked(False)  # PME: not fixed
        _wait(app, first)
    finally:
        _close_widget(first)
    second = PmeVolumeView()
    try:
        assert second._view_settings.value("fix_range") is False
        assert second._view_settings.value("fix_range_pmi") is False
        assert not second._fixed_range_checkbox.isChecked()
    finally:
        _close_widget(second)
