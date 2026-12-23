"""3D PME for a selection of ions: one species, or the unranged ions (issue #82).

The local PME of a selection is the fraction of the *selected* ions of a voxel that lie in a
multiple event, each ion keeping the multiplicity of its whole event (docs/user_guide.md#volume-3d-local-pme). Ambiguous ions (in
ranges of several species) belong to no species and are not unranged: only "All ions" has them.
The minimum occupancy applies to the selected ions of a voxel. The grid is that of all ions, so
the voxels of every selection coincide.
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from lime_apt.analysis.multiplicity import (
    multiplicity_counts,
    multiplicity_volume,
    multiplicity_volume_from_counts,
)
from lime_apt.reference import pme_volume as reference
from lime_apt.reference.pme_volume import cube_edges

BIN = 0.5


def _ions(n=6000, seed=5):
    """Coordinates as `read_epos` gives them (big-endian float32), events of 1-3 ions in order,
    per-ion multiplicity, species -2..3 (-1 unranged, -2 ambiguous)."""
    rng = np.random.default_rng(seed)
    sizes = rng.choice([1, 2, 3], size=n, p=[0.5, 0.3, 0.2])
    sizes = sizes[: np.searchsorted(np.cumsum(sizes), n, side="right")]
    event = np.repeat(np.arange(sizes.size), sizes)
    mult = np.repeat(sizes, sizes).astype(np.int64)
    m = event.size
    x, y, z = ((lo + rng.random(m) * span).astype(">f4") for lo, span in ((-6.0, 5.0), (1.0, 4.0), (-20.0, 8.0)))
    species = rng.integers(-2, 4, size=m)
    return x, y, z, mult, event, species


def _reference(x, y, z, mult, event, selected, min_counts):
    """In plain NumPy (`lime_apt.reference.pme_volume`): the grid of all ions, the counts of the
    selected ions, PME and its error over events restricted to them."""
    volume = reference.multiplicity_volume(x, y, z, mult, event, BIN, min_counts, selected=selected)
    edges = [volume["x_edges"], volume["y_edges"], volume["z_edges"]]
    position = np.column_stack([x, y, z])
    multi = np.histogramdd(position[selected & (mult > 1)], bins=edges)[0]
    return edges, volume["count_volume"], multi, volume["pme_volume"], volume["pme_err_volume"]


def test_the_reference_without_a_selection_is_that_of_all_ions():
    x, y, z, mult, event, _ = _ions()
    every = reference.multiplicity_volume(x, y, z, mult, event, BIN, 3, selected=np.ones(x.size, dtype=bool))
    plain = reference.multiplicity_volume(x, y, z, mult, event, BIN, 3)
    assert all(_equal(every[key], plain[key]) for key in plain)


def _equal(a, b):
    return np.array_equal(a, b, equal_nan=True)


# --- the analysis ----------------------------------------------------------------------------------


@pytest.mark.parametrize("n_threads, block_size", [(1, None), (3, 97)])
def test_without_a_selection_the_counts_are_bit_identical_to_all_ions(n_threads, block_size):
    x, y, z, mult, _, species = _ions()
    before = multiplicity_counts(x, y, z, mult, BIN, n_threads=n_threads, block_size=block_size)
    for selection in ({}, {"species_index": species}, {"species_index": species, "species": None}):
        after = multiplicity_counts(x, y, z, mult, BIN, n_threads=n_threads, block_size=block_size, **selection)
        for name in ("x_edges", "y_edges", "z_edges", "count_volume", "multi_volume"):
            new, old = getattr(after, name), getattr(before, name)
            assert new.dtype == old.dtype and _equal(new, old), name


@pytest.mark.parametrize("species", [(0,), (2,), (-1,), (0, 3)])
@pytest.mark.parametrize("min_counts", [1, 3])
def test_a_selection_matches_a_plain_numpy_reference(species, min_counts):
    x, y, z, mult, event, species_index = _ions()
    selected = np.isin(species_index, species)
    edges, count, multi, pme, error = _reference(x, y, z, mult, event, selected, min_counts)
    counts = multiplicity_counts(x, y, z, mult, BIN, species_index=species_index, species=species, block_size=101, n_threads=2)
    for new, old in zip((counts.x_edges, counts.y_edges, counts.z_edges), edges, strict=True):
        assert _equal(new, old)
    assert _equal(counts.count_volume, count) and _equal(counts.multi_volume, multi)
    assert _equal(multiplicity_volume_from_counts(counts, min_counts).pme_volume, pme)
    volume = multiplicity_volume(x, y, z, mult, BIN, min_counts=min_counts, event=event, species_index=species_index, species=species)
    assert _equal(volume.pme_volume, pme) and _equal(volume.count_volume, count)
    np.testing.assert_allclose(volume.pme_err_volume, error, rtol=1e-12, equal_nan=True)


def test_the_minimum_occupancy_counts_the_selected_ions_of_a_voxel():
    # One voxel with 3 ions, of which one is of species 0: at min_counts 2 it is empty for species 0.
    x = np.array([0.1, 0.2, 0.3, 5.0], dtype=">f4")
    y = z = np.zeros(4, dtype=">f4")
    mult = np.array([2, 2, 1, 1])
    species_index = np.array([0, 1, 1, 0])
    counts = multiplicity_counts(x, y, z, mult, 1.0, species_index=species_index, species=(0,))
    assert counts.count_volume.sum() == 2
    assert np.isnan(multiplicity_volume_from_counts(counts, 2).pme_volume).all()
    assert multiplicity_volume_from_counts(counts, 1).pme_volume[0, 0, 0] == 1.0


def test_unranged_counts_exactly_the_ions_without_a_range_and_no_ambiguous_one():
    x, y, z, mult, _, species_index = _ions()
    unranged = multiplicity_counts(x, y, z, mult, BIN, species_index=species_index, species=(-1,))
    assert unranged.count_volume.sum() == np.count_nonzero(species_index == -1)
    assert unranged.multi_volume.sum() == np.count_nonzero((species_index == -1) & (mult > 1))
    ambiguous = np.count_nonzero(species_index == -2)
    assert ambiguous > 0
    every_species = multiplicity_counts(x, y, z, mult, BIN, species_index=species_index, species=(-1, 0, 1, 2, 3))
    assert every_species.count_volume.sum() == x.size - ambiguous


def test_a_selection_without_ions_gives_empty_counts_on_the_grid_of_all_ions():
    x, y, z, mult, _, species_index = _ions()
    every = multiplicity_counts(x, y, z, mult, BIN)
    none = multiplicity_counts(x, y, z, mult, BIN, species_index=species_index, species=(7,))
    assert none.count_volume.shape == every.count_volume.shape and none.count_volume.sum() == 0


def test_species_without_species_index_is_refused():
    x, y, z, mult, _, _ = _ions(100)
    with pytest.raises(ValueError, match="species_index"):
        multiplicity_counts(x, y, z, mult, BIN, species=(0,))


# --- the view -----------------------------------------------------------------------------------------

RRNG = """[Ions]
Number=2
Ion1=Al
Ion2=Ni
[Ranges]
Number=3
Range1=5.0000 35.0000 Vol:0.01661 Al:1 Color:FF0000
Range2=45.0000 75.0000 Vol:0.01094 Ni:1 Color:00FF00
Range3=30.0000 40.0000 Vol:0.01094 Ni:1 Color:00FF00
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


def _species_index(dataset):
    from lime_apt.io.rrng import assign_species

    return assign_species(dataset.epos.m_n, dataset.effective_ranges, on_overlap="mark")


def _wait(app, view, timeout=30.0):
    """Until no computation runs any more and its result (or notice) is handled."""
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


def _choose(app, view, data):
    combo = view._ions_combo
    index = combo.findData(data)
    assert index >= 0, [combo.itemData(i) for i in range(combo.count())]
    combo.setCurrentIndex(index)
    _wait(app, view)


def test_the_list_holds_all_ions_every_species_and_unranged_and_starts_at_all_ions(dataset):
    app = _app()
    from test_app import _close_widget

    view = _view(app, dataset)
    try:
        combo = view._ions_combo
        assert [combo.itemText(i) for i in range(combo.count())] == ["All ions", "Al", "Ni", "Unranged"]
        assert combo.currentData() == "all" and combo.isEnabled()
    finally:
        _close_widget(view)


def test_without_a_range_file_only_all_ions_is_offered(tmp_path):
    app = _app()
    from synthetic import make_epos_file
    from test_app import _close_widget

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    make_epos_file(tmp_path / "n.epos", np.random.default_rng(1).choice([1, 2], size=500), seed=1)
    view = _view(app, Dataset(name="n", epos=read_epos(tmp_path / "n.epos"), ranges=None))
    try:
        assert view._ions_combo.count() == 1 and not view._ions_combo.isEnabled()
        assert view._last_result is not None
    finally:
        _close_widget(view)


def test_all_ions_in_the_view_is_bit_identical_to_the_computation_without_a_selection(dataset):
    app = _app()
    from test_app import _close_widget

    epos = dataset.epos
    expected = multiplicity_volume_from_counts(multiplicity_counts(epos.x, epos.y, epos.z, epos.mult, VIEW_BIN), 3)
    view = _view(app, dataset)
    try:
        volume = view._last_result.volume
        assert _equal(volume.pme_volume, expected.pme_volume) and _equal(volume.count_volume, expected.count_volume)
        assert "Ions" in view.plot_parameters() and view.plot_parameters()["Ions"] == "All ions"
    finally:
        _close_widget(view)


@pytest.mark.parametrize("data, codes", [("species:Al", (0,)), ("species:Ni", (1,)), ("unranged", (-1,))])
def test_a_selection_in_the_view_matches_the_numpy_reference(dataset, data, codes):
    app = _app()
    from test_app import _close_widget

    epos = dataset.epos
    species_index = _species_index(dataset)
    assert np.count_nonzero(species_index == -2) > 0  # the overlap 30-35 Da: ambiguous ions exist
    selected = np.isin(species_index, codes)
    view = _view(app, dataset)
    try:
        _choose(app, view, data)
        volume = view._last_result.volume
        position = np.column_stack([epos.x, epos.y, epos.z])
        edges = [cube_edges(np.asarray(v), VIEW_BIN) for v in (epos.x, epos.y, epos.z)]
        count = np.histogramdd(position[selected], bins=edges)[0]
        multi = np.histogramdd(position[selected & (epos.mult > 1)], bins=edges)[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            pme = np.where(count >= view._min_counts_spin.value(), multi / count, np.nan)
        assert _equal(volume.count_volume, count) and _equal(volume.pme_volume, pme)
        assert volume.count_volume.sum() == np.count_nonzero(species_index == codes[0])
        name = view._ions_combo.currentText()
        assert view.plot_parameters()["Ions"] == name
        assert name in view._color_bar.getAxis("left").labelText
        assert name in view._profile_plot.getAxis("left").labelText
    finally:
        _close_widget(view)


def test_the_counts_are_kept_for_the_same_selection_and_counted_again_for_another(dataset, monkeypatch):
    app = _app()
    from test_app import _close_widget

    from lime_apt.app import pme_volume_view as pv

    calls = []
    original = pv.compute_pme3d  # the 3D PME kernel (issue #147); unranged is ion type 255

    def counting(positions, multiplicity, ion_type, species_mask, params, **kwargs):
        calls.append(None if species_mask is None else tuple(int(i) for i in np.flatnonzero(species_mask)))
        return original(positions, multiplicity, ion_type, species_mask, params, **kwargs)

    monkeypatch.setattr(pv, "compute_pme3d", counting)
    view = _view(app, dataset)
    try:
        assert calls == [None]
        _choose(app, view, "species:Al")
        assert calls == [None, (0,)]
        key = view._volume_key()
        view._min_counts_spin.setValue(view._min_counts_spin.value() + 1)  # same selection: from the cache
        _wait(app, view)
        assert calls == [None, (0,)] and view._volume_key() == key
        _choose(app, view, "unranged")  # another selection: the cache is not used
        assert calls == [None, (0,), (255,)] and view._volume_key() != key
        _choose(app, view, "unranged")
        assert len(calls) == 3
    finally:
        _close_widget(view)


def test_the_species_assignment_is_kept_across_selections(dataset, monkeypatch):
    app = _app()
    from test_app import _close_widget

    from lime_apt.app import pme_volume_view as pv

    assigned = []
    assign = pv.assign_species
    monkeypatch.setattr(pv, "assign_species", lambda *a, **k: assigned.append(1) or assign(*a, **k))
    view = _view(app, dataset)
    try:
        assert assigned == []  # all ions need no species
        _choose(app, view, "species:Al")
        _choose(app, view, "species:Ni")
        _choose(app, view, "unranged")
        assert assigned == [1]
    finally:
        _close_widget(view)


def test_a_selection_without_ions_shows_a_notice_not_an_error(dataset):
    app = _app()
    from test_app import _close_widget

    dataset.disabled_species = {"Al"}  # deselected in the species list: Al has no ions any more
    view = _view(app, dataset)
    try:
        _choose(app, view, "species:Al")
        assert not view._error_banner.isVisibleTo(view)
        assert view._notice_label.isVisibleTo(view)
        assert "Al" in view._notice_label.text()
        assert view._last_result is None and not view._volume_item.visible()
        _choose(app, view, "all")
        assert not view._notice_label.isVisibleTo(view) and view._last_result is not None
        assert view._volume_item.visible()
    finally:
        _close_widget(view)


def test_a_deselected_species_counts_as_unranged(dataset):
    app = _app()
    from test_app import _close_widget

    view = _view(app, dataset)
    try:
        _choose(app, view, "unranged")
        before = view._last_result.volume.count_volume.sum()
        dataset.disabled_species = {"Al"}
        view.refresh_species_selection()
        _wait(app, view)
        after = view._last_result.volume.count_volume.sum()
        assert after == np.count_nonzero(_species_index(dataset) == -1) and after > before
    finally:
        _close_widget(view)


def test_the_main_window_passes_a_species_list_change_on_to_the_view(dataset, monkeypatch):
    _app()
    from test_app import _close_widget

    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.pme_volume_view import PmeVolumeView

    refreshed = []
    monkeypatch.setattr(PmeVolumeView, "refresh_species_selection", lambda self: refreshed.append(self))
    window = MainWindow()
    try:
        window._on_dataset_loaded(dataset)
        window._dataset_list.setCurrentRow(0)
        [view] = [v for v in window._species_aware_views[0] if isinstance(v, PmeVolumeView)]
        refreshed.clear()  # loading and selecting the dataset refresh too
        dataset.disabled_species = {"Al"}
        window._on_species_selection_changed()
        assert refreshed == [view]
    finally:
        _close_widget(window)


def test_the_export_metadata_records_the_selection(dataset):
    app = _app()
    from test_app import _close_widget

    from lime_apt.app._plot_export import (
        ExportSettings,
        exportable_plots,
        plot_metadata,
    )

    view = _view(app, dataset)
    try:
        _choose(app, view, "unranged")
        entries = exportable_plots(view)
        assert len(entries) == 4  # the 3D image, the 2D map (issue #76), the profile and the histogram (issue #152)
        for entry in entries:
            assert plot_metadata(entry, ExportSettings())["Parameters"]["Ions"] == "Unranged"
    finally:
        _close_widget(view)


def test_the_selection_is_not_remembered_a_new_view_starts_with_all_ions(dataset):
    """The selection depends on the dataset (its range file), so like every species choice it is
    not remembered (issue #55): a new view starts with "All ions"."""
    app = _app()
    from test_app import _close_widget

    view = _view(app, dataset)
    try:
        _choose(app, view, "species:Ni")
    finally:
        _close_widget(view)
    view = _view(app, dataset)
    try:
        assert view._ions_combo.currentData() == "all"
        assert view._last_result.volume.count_volume.sum() == dataset.epos.x.size
    finally:
        _close_widget(view)
