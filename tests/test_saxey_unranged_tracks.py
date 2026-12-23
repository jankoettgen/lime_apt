"""Stage B in the Saxey view's "Decay channels" (issue #94): the button searches tracks with an
unranged fragment -- after stage A, which it runs first or waits for --, lists the structures with
all their formulas (row, tooltip, child rows), draws the first formula's track dashed as B1, B2, ...
only for hits above the threshold, counts a formula exactly on request only, and calls nothing
"assigned" or "identified"."""

import threading
import time

import numpy as np
import synthetic_unranged as su
from test_app import _close_widget, _showing
from test_saxey_decay_channels import _wait_saxey, _write_epos

CO, NB, AL, Y, CS = (("Co", 1),), (("Nb", 1),), (("Al", 1),), (("Y", 1),), (("Cs", 1),)
F = 4e-3
MASS_RANGE = (20.0, 140.0)
PEAKS = [(AL, 1), (CO, 1), (NB, 1), (NB, 2), (su.CONB, 2), (Y, 1), (CS, 2), (CS, 1), ((("Cs", 1), ("Y", 1)), 3)]
WEIGHTS = [0.2, 0.3, 0.2, 0.04, 0.1, 0.1, 0.03, 0.03, 0.03]
RANGED = [(AL, 1), (CO, 1), (NB, 2), (Y, 1), (CS, 1)]  # Nb+ has a peak and no range
FORBIDDEN = ("assigned", "identified", "identification")


def _view(app, tmp_path, decays):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    channels = [((CO, 1), (NB, 1), decays)] if decays else []
    m_n, mult, event = su.dataset(100_000, PEAKS, WEIGHTS, channels, 3, F=F, bg_range=MASS_RANGE)
    path = tmp_path / f"unranged_{decays}.epos"
    _write_epos(path, m_n, mult, event)
    dataset = Dataset(name=path.name, epos=read_epos(path), ranges=su.ranges_of(RANGED, F))
    dataset.peak_width.set_manual(F)
    view = _showing(SaxeyView())
    view._view_settings.reset()
    view._mass_hi_spin.setValue(150.0)
    view.set_dataset(dataset)
    _wait_saxey(app, view)
    view._decay_panel.set_expanded(True)
    section = view.unranged_section()
    _until(app, section.defaults_ready)
    # the defaults: every element makes up more than 1 % of the ranged atoms; the m/n range of the doubles
    assert section.element_choices() == ("Al", "Co", "Cs", "Nb", "Y") == section.elements()
    from lime_apt.analysis.unranged_tracks import doubles_mass_range

    assert section.mass_range() == doubles_mass_range(dataset.epos.m_n, dataset.epos.mult)
    section.set_elements({"Co", "Nb"})  # two elements keep the search short
    section.set_mass_range(*MASS_RANGE)
    return dataset, view, section


def _until(app, condition, timeout=120.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            app.processEvents()
            return
        time.sleep(0.02)
    raise AssertionError("condition not reached")


def _search(app, view, section):
    section.search_requested.emit()
    _until(app, lambda: section.search() is not None and not view._unranged_worker.isRunning())


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_the_button_searches_lists_the_structure_and_draws_it_dashed(tmp_path):
    from PySide6.QtCore import Qt

    from lime_apt.app import unranged_tracks_section as uts

    app = _app()
    dataset, view, section = _view(app, tmp_path, decays=400)
    try:
        assert section._button.text() == "Search tracks with an unranged fragment (slow)"
        assert not section.is_listed() and view.drawn_structures() == set()
        assert (section._lower_spin.value(), section._upper_spin.value()) == MASS_RANGE
        _search(app, view, section)
        search = section.search()
        # stage A ran first, into the same result store, and is listed as if its button was pressed
        stage_a = dataset.results.get(view._candidate_key(F))
        assert stage_a is not None and view._decay_panel.search() is stage_a
        assert search.n_masked_channels == len(view._decay_channels.channels) + len(stage_a.found)
        assert dataset.results.get(uts.unranged_key(dataset, F, ("Co", "Nb"), MASS_RANGE)) is search
        assert dataset.results.get(uts.maps_key(dataset, F, MASS_RANGE)) is not None
        # one structure: CoNb 2+ -> Co+ + Nb+, the parent's apparent m/n within half a FWHM
        assert [h.channel.label for h in search.hits] == ["CoNb 2+ -> Co+ + Nb+"]
        (hit,) = search.hits
        true_mn = (su.mass("Co") + su.mass("Nb")) / 2
        assert abs(np.log(hit.parent_mn / true_mn)) <= 0.5 * F
        (row,) = section.rows()
        assert row[uts.COL_SHOW] == "B1" and row[uts.COL_PARENT] == f"{hit.parent_mn:.2f}"
        assert row[uts.COL_MU] == f"{hit.mu:.3f}" and row[uts.COL_Z] == f"{hit.z:.1f}σ"
        assert row[uts.COL_PAIRS] == f"{hit.pairs:.0f}" and row[uts.COL_COUNT] == str(len(hit.formulas))
        assert row[uts.COL_FORMULA] == hit.channel.equation
        assert hit.mirror is not None and "σ" in row[uts.COL_MIRROR]  # the mirror test of stage A's list
        assert row[uts.COL_RANGED] == "parent CoNb 2+: no; Co+: yes; Nb+: no"
        assert row[uts.COL_PEAK].startswith("+") and row[uts.COL_EXACT] == ""  # a peak at the parent; no exact count yet
        # every formula: in the tooltip and as a row of its own, with range file and parent peak
        tip = section.cell_tooltip(1, uts.COL_FORMULA)
        formulas = section.formula_rows(1)
        assert len(formulas) == len(hit.formulas) >= 1
        for k, formula in enumerate(hit.formulas):
            assert f"{k + 1}. {formula.channel.equation}" in tip
            assert formulas[k][uts.COL_FORMULA] == formula.channel.equation and formulas[k][uts.COL_SHOW] == f"B1.{k + 1}"
            assert formulas[k][uts.COL_RANGED].startswith("parent ")
        assert "In range file: parent CoNb 2+: no; Co+: yes; Nb+: no" in tip and "Peak at parent m/n" in tip
        assert "not specific" in tip and "confirms a structure, not a formula" in section._button.toolTip()
        assert "Structures" in section._title.text() and "suggestions" in section._title.text()
        assert f"1 structure above the threshold of {search.threshold:.2f}σ" in section.status_text()
        assert search.mass_range == MASS_RANGE and "(20–140 Da," in section.status_text()  # the range asked for
        # drawn: dashed, numbered B1, with a hover text
        assert view.drawn_structures() == {1} == section.shown_structures()
        (item,) = [i for i in view._candidate_items if hasattr(i, "_lime_structure")]
        assert item.opts["pen"].style() == Qt.PenStyle.DashLine
        assert view._structure_labels[1].toPlainText() == "B1"
        x, y = hit.channel.mean_track(0.5)
        hover = view.decay_track_text_at(float(x), float(y))
        assert "Structure B1" in hover and "suggestions" in hover
        section.set_structure_shown(1, False)
        assert view.drawn_structures() == set() and not section._show_checkbox.isChecked()
        section._show_checkbox.setChecked(True)
        assert view.drawn_structures() == {1}
        # the second press shows the stored result, without a search
        worker = view._unranged_worker
        section.search_requested.emit()
        assert view._unranged_worker is worker and section.search() is search
        # the exact count: on request only, in the row
        assert view._exact_worker is None
        section.request_exact(1, 0)
        assert section.rows()[0][uts.COL_EXACT] == "counting…"
        _until(app, lambda: not view._exact_worker.isRunning() and "σ" in section.rows()[0][uts.COL_EXACT])
        counted = dataset.results.get(uts.exact_key(dataset, F, hit.channel))[0]
        text = f"{counted.excess.track.value:+.0f} ± {counted.excess.track.error:.0f} ({counted.excess.track.z:+.1f}σ), {counted.excess.rating}"
        assert section.rows()[0][uts.COL_EXACT] == text == section.formula_rows(1)[0][uts.COL_EXACT]
        assert counted.excess.track.z > 5 and abs(counted.excess.track.value - 400) < 5 * counted.excess.track.error + 120
        assert "confirms a structure, not a formula" in section.cell_tooltip(1, uts.COL_EXACT)
        # nothing calls a stage-B hit assigned or identified
        for text in [*section.all_texts(), hover]:
            lowered = text.lower()
            for word in FORBIDDEN:
                assert word not in lowered, (word, text)
        # a new species selection clears the list and checks the default elements again, the m/n range stays
        view.refresh_species_selection()
        assert section.search() is None and not section.is_listed() and view.drawn_structures() == set()
        assert section.defaults_ready() and section.elements() == ("Al", "Co", "Cs", "Nb", "Y")
        assert section.mass_range() == MASS_RANGE
    finally:
        _close_widget(view)


def test_without_a_hit_above_the_threshold_nothing_is_listed_or_drawn(tmp_path):
    app = _app()
    _dataset, view, section = _view(app, tmp_path, decays=0)
    try:
        _search(app, view, section)
        search = section.search()
        assert search.hits == () and search.real_max < search.threshold
        assert not section.is_listed() and view.drawn_structures() == set()
        assert not section._show_checkbox.isEnabled() and not section._exact_button.isEnabled()
        assert "0 structures above the threshold" in section.status_text()
        section.set_elements(())
        section.search_requested.emit()
        assert section.status_text() == "Check at least one element to build formulas from."
    finally:
        _close_widget(view)


def test_stage_b_waits_for_a_stage_a_search_still_running(tmp_path, monkeypatch):
    """Stage A started with its own button and held; stage B pressed meanwhile waits for it instead
    of searching a second time, and both lists appear."""
    from lime_apt.app import decay_channels_panel as panel_module
    from lime_apt.core.pairs import Cancelled

    calls, release, original = [], threading.Event(), panel_module.candidate_track_search

    def held(*args, **kwargs):
        calls.append(1)
        while not release.wait(0.01):
            if kwargs["cancel"].is_set():
                raise Cancelled
        return original(*args, **kwargs)

    monkeypatch.setattr(panel_module, "candidate_track_search", held)
    app = _app()
    dataset, view, section = _view(app, tmp_path, decays=400)
    try:
        panel = view._decay_panel
        panel.search_requested.emit()
        _until(app, lambda: len(calls) == 1)
        section.search_requested.emit()
        _until(app, lambda: "Waiting for the search" in section.status_text())
        assert "running in the Saxey view" in section.status_text()
        assert len(calls) == 1 and section.search() is None
        assert panel._cancel_button.isVisibleTo(panel)
        release.set()
        _until(app, lambda: section.search() is not None and not view._unranged_worker.isRunning())
        _until(app, lambda: not view._candidate_worker.isRunning() and panel.search() is not None)
        assert len(calls) == 1  # stage A ran once, for both
        assert panel.search() is dataset.results.get(view._candidate_key(F))
        assert len(section.search().hits) == 1
    finally:
        release.set()
        _close_widget(view)


def test_cancel_stops_the_search(tmp_path, monkeypatch):
    from lime_apt.app import decay_channels_panel as panel_module
    from lime_apt.core.pairs import Cancelled

    def never(*args, **kwargs):
        while not kwargs["cancel"].wait(0.01):
            pass
        raise Cancelled

    monkeypatch.setattr(panel_module, "candidate_track_search", never)
    app = _app()
    _dataset, view, section = _view(app, tmp_path, decays=0)
    try:
        section.search_requested.emit()
        _until(app, lambda: "First the tracks" in section.status_text())
        view._decay_panel.cancel_requested.emit()
        _until(app, lambda: not view._unranged_worker.isRunning() and section.status_text() == "Cancelled.")
        assert section.search() is None and section._button.isEnabled()
    finally:
        _close_widget(view)


def test_the_defaults_check_only_elements_with_one_percent_of_the_ranged_atoms(tmp_path):
    """A range file with a trace element (Ti, a range of its own with few ions in it): Ti is in the
    list, not checked, with the tooltip saying why; the defaults are read again for a new dataset."""
    from lime_apt.app import unranged_tracks_section as uts
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = _app()
    ti = (("Ti", 1),)
    peaks = [(CO, 1), (NB, 1), (ti, 1)]
    m_n, mult, event = su.dataset(40_000, peaks, [0.6, 0.395, 0.005], [], 2, F=F, bg_range=MASS_RANGE)
    path = tmp_path / "trace.epos"
    _write_epos(path, m_n, mult, event)
    dataset = Dataset(name=path.name, epos=read_epos(path), ranges=su.ranges_of([(CO, 1), (NB, 1), (ti, 1)], F))
    dataset.peak_width.set_manual(F)
    view = _showing(SaxeyView())
    try:
        view.set_dataset(dataset)
        section = view.unranged_section()
        assert not section.defaults_ready() and not section._button.isEnabled()  # held while they are read
        assert not section._lower_spin.isEnabled()
        _until(app, section.defaults_ready)
        _wait_saxey(app, view)
        assert section.element_choices() == ("Co", "Nb", "Ti") and section.elements() == ("Co", "Nb")
        tip = section._element_boxes["Ti"].toolTip()
        assert tip.startswith(uts.FEW_ATOMS_TIP) and "% of the ranged atoms" in tip
        assert uts.FEW_ATOMS_TIP == "few atoms in the ranges; adds ambiguity (e.g. Ti2O2 ≈ Te)"
        assert not section._element_boxes["Co"].toolTip().startswith(uts.FEW_ATOMS_TIP)
        assert section._button.isEnabled()
        shares = dataset.results.peek(uts.defaults_key())[1]
        assert 0 < shares["Ti"] < 0.01 < shares["Co"]
        # a new dataset: the m/n range is read again
        section.set_mass_range(5.0, 6.0)
        other = Dataset(name="other.epos", epos=read_epos(path), ranges=dataset.ranges)
        other.peak_width.set_manual(F)
        view.set_dataset(other)
        _until(app, section.defaults_ready)
        _wait_saxey(app, view)
        assert section.mass_range() == dataset.results.peek(uts.defaults_key())[0] != (5.0, 6.0)
    finally:
        _close_widget(view)


def test_the_exact_count_tooltip_names_no_timing_of_one_machine():
    """The cost of an exact count is stated in general terms: a time measured on one computer for one
    dataset is not a statement users of other machines and data can rely on."""
    from lime_apt.app import unranged_tracks_section as uts

    tip = " ".join(uts._EXACT_TIP.split())
    assert "can take several minutes per formula on large datasets" in tip
    assert "about ten minutes" not in tip and "17 million" not in tip
