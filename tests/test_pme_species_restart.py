"""A species (de)selected while the 3D volume tab computes (issue #156).

The species list changes `Dataset.disabled_species` and calls `refresh_species_selection` of the
dataset's views, also while they compute. A change that a computation in flight depends on cancels it
and starts one with the new values (`_restart_run`); one the restart logic takes for the computation
running is dropped. Whether they are the same is decided by `PmeVolumeView._settings_snapshot`.

The PMI counts every ranged ion, so it always depends on the species assignment; its snapshot took
the assignment only through the ion selection, which leaves it out for "All ions". A species
deselected while the PMI was computed was therefore dropped as "already running", and the volume,
profile and histogram of the previous selection were shown as current (since 0.22.0). The snapshot
now takes what the counts depend on, `_selection_key()` -- the key the volume and map caches use.

Each computation here is held at a gate (`gui_helpers.WorkerGate`) while the selection changes, so
the order is fixed and not left to timing.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")


def _app():
    from test_plot_export_views import _app

    return _app()


def _settle(app, view):
    """Until no worker runs and no timer of the view is pending (`_pump_until_settled`)."""
    from test_epos_dtypes import _pump_until_settled

    _pump_until_settled(app, view)
    assert view._running_method is None


def _view(app, dataset, quantity, disabled=()):
    """The 3D volume tab on `dataset` with `disabled` species deselected from the start, computed."""
    from test_app import _showing

    from lime_apt.app._settings_common import make_settings
    from lime_apt.app.pme_volume_view import PmeVolumeView

    make_settings().clear()  # every view of a test starts from the defaults
    dataset.disabled_species |= set(disabled)
    view = PmeVolumeView()
    view._bin_size_spin.setValue(10.0)
    view._min_counts_spin.setValue(5)
    view._quantity_combo.setCurrentIndex(view._quantity_combo.findData(quantity))
    _showing(view)
    view.set_dataset(dataset)
    _settle(app, view)
    return view


def _set_species(view, name, selected):
    """What the species list does on a click (`species_selector_view`, `main_window`)."""
    if selected:
        view._dataset.disabled_species.discard(name)
    else:
        view._dataset.disabled_species.add(name)
    view.refresh_species_selection()


def _dataset(folder):
    """4000 events with the ranges of `test_pmi_volume.py`: Al, the molecular Al2 and Ni, so the PMI
    has values that a deselected Ni changes (its ions leave the ranged ions)."""
    import numpy as np
    from synthetic import make_epos_file
    from test_pmi_volume import RRNG

    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    folder.mkdir()
    rng = np.random.default_rng(0)
    make_epos_file(folder / "d.epos", rng.choice([1, 2, 3], size=4000, p=[0.6, 0.3, 0.1]), seed=0)
    (folder / "d.rrng").write_text(RRNG)
    # no `source`: the two copies compared must not differ by their folder in the export header
    return Dataset(name="d.epos", epos=read_epos(folder / "d.epos"), ranges=read_rrng(folder / "d.rrng"))


def _datasets(tmp_path):
    """The same data twice: one for the view under test, one for the view it is compared with."""
    return _dataset(tmp_path / "a"), _dataset(tmp_path / "b")


def _close(app, *views):
    from test_app import _close_widget

    for view in views:
        if view is not None:
            _settle(app, view)
            _close_widget(view)


@pytest.mark.parametrize("change", ["deselected", "selected again"])
def test_the_pmi_follows_a_species_changed_while_it_is_computed(tmp_path, monkeypatch, change):
    """The PMI with "All ions": Ni (de)selected while the computation (a new voxel size) is held.
    Volume, profile and histogram -- the result, and what the tab shows and exports -- are those of
    a view that had the new selection from the start, bit for bit."""
    import numpy as np
    from gui_helpers import WorkerGate
    from test_epos_dtypes import _same, _shown

    from lime_apt.app import pme_volume_view as pv
    from lime_apt.app._shown_result import shows_result_of_its_dataset

    app = _app()
    gated, fresh = _datasets(tmp_path)
    before = () if change == "deselected" else ("Ni",)
    after = ("Ni",) if change == "deselected" else ()
    gate = WorkerGate(monkeypatch, pv.PmeVolumeWorker)
    view = reference = None
    try:
        view = _view(app, gated, pv.QUANTITY_PMI, disabled=before)
        assert view._selection() == pv.ALL_IONS
        gate.closed = True
        view._bin_size_spin.setValue(8.0)
        gate.wait_held(app, 1)
        _set_species(view, "Ni", selected=change == "selected again")
        gate.open()
        _settle(app, view)
        assert view._dataset.disabled_species == set(after)
        assert shows_result_of_its_dataset(view)
        assert np.isfinite(view._last_result.profile.profile).any(), "a PMI profile with values"

        reference = _view(app, fresh, pv.QUANTITY_PMI, disabled=after)
        reference._bin_size_spin.setValue(8.0)
        _settle(app, reference)
        _same(view._last_result, reference._last_result, "result")
        _same(_shown(view), _shown(reference), "shown")
        assert view._shown_settings == view._settings_snapshot()
    finally:
        gate.open()
        _close(app, view, reference)


def _count_starts(monkeypatch):
    from lime_apt.app import _busy

    started = []
    start = _busy.BusyThread.start

    def counting(self, *args, **kwargs):
        started.append(type(self).__name__)
        start(self, *args, **kwargs)

    monkeypatch.setattr(_busy.BusyThread, "start", counting)
    return started


def test_the_pme_of_all_ions_is_not_recomputed_when_the_species_selection_changes(tmp_path, monkeypatch):
    """The PME of all ions does not depend on the species assignment: a (de)selection starts
    nothing, at rest or while it is computed, and leaves the result as it is."""
    from gui_helpers import WorkerGate

    from lime_apt.app import pme_volume_view as pv

    app = _app()
    dataset, _ = _datasets(tmp_path)
    gate = WorkerGate(monkeypatch, pv.PmeVolumeWorker)
    view = None
    try:
        view = _view(app, dataset, pv.QUANTITY_PME)
        assert view._selection() == pv.ALL_IONS
        started = _count_starts(monkeypatch)
        shown = view._last_result
        _set_species(view, "Ni", selected=False)
        _settle(app, view)
        assert started == [] and view._last_result is shown

        gate.closed = True
        view._bin_size_spin.setValue(8.0)
        gate.wait_held(app, 1)
        worker = view._running_worker
        _set_species(view, "Ni", selected=True)
        assert not worker.cancel_event.is_set(), "the computation running was canceled"
        gate.open()
        _settle(app, view)
        assert started == ["PmeVolumeWorker"]
        assert view._last_result is not shown and view._shown_settings == view._settings_snapshot()
    finally:
        gate.open()
        _close(app, view)


def test_cancel_sets_the_ion_selection_back_to_that_of_the_pmi_on_display(tmp_path, monkeypatch):
    """The PMI of all ions on display; the PME is chosen (its computation held) and then "Al", which
    waits for the first to stop; Cancel, and Cancel again of the second: the tab goes back to the
    result on display -- the PMI, and "All ions" in the (then grayed out) ion selection, as before
    the snapshot took the selection key (whose PMI part has no ion selection)."""
    from gui_helpers import WorkerGate

    from lime_apt.app import pme_volume_view as pv

    app = _app()
    dataset, _ = _datasets(tmp_path)
    gate = WorkerGate(monkeypatch, pv.PmeVolumeWorker)
    view = None
    try:
        view = _view(app, dataset, pv.QUANTITY_PMI)
        shown = view._last_result
        gate.closed = True
        view._quantity_combo.setCurrentIndex(view._quantity_combo.findData(pv.QUANTITY_PME))
        gate.wait_held(app, 1)
        al = view._ions_combo.findData(pv._SPECIES_PREFIX + "Al")
        assert al >= 0 and view._ions_combo.isEnabled()
        view._ions_combo.setCurrentIndex(al)  # waits for the first computation to stop
        view.cancel_running()
        gate.release()
        gate.wait_held(app, 2)  # the second, with "Al", started once the first had stopped
        assert view._selection() == pv._SPECIES_PREFIX + "Al"
        view.cancel_running()
        gate.open()
        _settle(app, view)
        assert view._quantity() == pv.QUANTITY_PMI
        assert view._selection() == pv.ALL_IONS
        assert not view._ions_combo.isEnabled()
        assert view._last_result is shown
        assert view._settings_snapshot() == view._shown_settings
    finally:
        gate.open()
        _close(app, view)
