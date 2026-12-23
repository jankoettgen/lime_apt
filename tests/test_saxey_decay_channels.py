"""The "Decay channels" section of the Saxey view (issue #26, part 3): computes only while expanded,
shows the excess of the synthetic channel, highlights the track of a selected row, cancels and
restarts, keeps the result per peak width, exports the bar chart's data with every column."""

import time

import numpy as np
import synthetic_dissociation as sd
from synthetic import EPOS_DTYPE
from test_app import _close_widget, _showing

F = 4e-3


def _write_epos(path, m_n, mult, event):
    records = np.zeros(m_n.size, dtype=EPOS_DTYPE)
    records["m_n"] = m_n
    first = np.flatnonzero(np.r_[True, event[1:] != event[:-1]])
    records["ipp"][first] = mult[first]
    records["pslep"][first] = 1
    records.tofile(path)


def _dataset(tmp_path, decays=1200, seed=0):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    m_n, mult, event = sd.dataset(40_000, decays=decays, seed=seed, rel_fwhm=F)
    path = tmp_path / "decays.epos"
    _write_epos(path, m_n, mult, event)
    return Dataset(name=path.name, epos=read_epos(path), ranges=sd.ranges(F))


def _wait_decay(app, view, timeout=60.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        worker = view._decay_worker
        if worker is not None and not worker.isRunning() and view._decay_panel.result() is not None:
            app.processEvents()
            return
        time.sleep(0.02)
    raise AssertionError("decay channel worker did not finish")


def _wait_saxey(app, view, timeout=30.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and (view._last_edges is None or (view._worker is not None and view._worker.isRunning())):
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()


def test_section_computes_when_expanded_and_shows_the_channel(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app._plot_data import plot_data
    from lime_apt.app._plot_export import exportable_plots
    from lime_apt.app.saxey_view import SaxeyView

    app = QApplication.instance() or QApplication([])
    view = _showing(SaxeyView())
    try:
        view._mass_hi_spin.setValue(200.0)
        view.set_dataset(_dataset(tmp_path))
        _wait_saxey(app, view)
        assert view._decay_worker is None  # collapsed: nothing computed
        view._decay_panel.set_manual_width(F)
        assert view._decay_worker is None
        view._decay_panel.set_expanded(True)
        assert view._decay_worker is None  # opening counts nothing (issue #96): "Compute" does
        assert view._decay_panel.result() is None and "press Compute" in view._decay_panel._status.text()
        assert view._decay_panel._compute_button.isEnabled()
        view._decay_panel._compute_button.click()
        assert not view._decay_panel._compute_button.isEnabled()  # while it runs
        _wait_decay(app, view)
        result = view._decay_panel.result()
        (row,) = result.of(2).channels
        assert row.channel.label == "CoNb 2+ -> Co+ + Nb+"
        assert row.track.z > 10 and row.rating == "track-like"
        table = view._decay_panel.table_text()
        assert table[0][0] == "1" and table[0][6] == "track-like"
        assert table[0][2].startswith(f"{row.track.value:+.0f} (")
        # the bar chart is a registered plot whose data carry the table's columns
        entry = next(e for e in exportable_plots(view) if e.title == "Excess per decay channel")
        data = plot_data(entry)
        assert {"channel", "rating", "node [pairs]", "parent end [pairs]"} <= set(data.columns)
        assert entry.parameters()["FWHM/m"] == F
        # the track's tooltip gives the excess; a selected row highlights the track
        x, y = row.channel.mean_track(0.5)
        view._tracks_checkbox.setChecked(True)
        assert "Track excess: doubles" in view.decay_track_text_at(float(x), float(y))
        view._decay_panel.select_channel(1)
        (_, item, _, _), = view._track_items
        assert item.opts["pen"].widthF() > 3
        # the same settings again: shown from the cache at once when the section opens, no new worker
        worker = view._decay_worker
        view._decay_panel.set_expanded(False)
        view._decay_panel.clear()
        view._decay_panel.set_expanded(True)
        assert view._decay_worker is worker and view._decay_panel.result() is result
        assert view._decay_panel.table_text()[0][6] == "track-like"
    finally:
        _close_widget(view)


def test_a_new_width_while_computing_cancels_and_restarts(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.saxey_view import SaxeyView

    app = QApplication.instance() or QApplication([])
    view = _showing(SaxeyView())
    try:
        view.set_dataset(_dataset(tmp_path, seed=1))
        _wait_saxey(app, view)
        view._decay_panel.set_manual_width(3e-3)
        view._decay_panel.set_expanded(True)
        view._decay_panel._compute_button.click()
        first = view._decay_worker
        assert first is not None and first.isRunning()
        view._decay_panel.set_manual_width(F)  # while it runs
        _wait_decay(app, view)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and view._decay_panel.result().rel_fwhm != F:
            app.processEvents()
            time.sleep(0.02)
        assert view._decay_panel.result().rel_fwhm == F
    finally:
        _close_widget(view)


def test_the_width_is_estimated_when_none_is_entered(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.saxey_view import SaxeyView

    app = QApplication.instance() or QApplication([])
    view = _showing(SaxeyView())
    try:
        view.set_dataset(_dataset(tmp_path, seed=2))
        _wait_saxey(app, view)
        view._decay_panel.set_expanded(True)
        view._decay_panel._compute_button.click()
        _wait_decay(app, view)
        estimate = view._decay_panel.width_estimate()
        assert estimate is not None and estimate.value is not None
        assert abs(estimate.value - F) < 0.15 * F  # Gaussian peaks of FWHM/m = 4e-3
        assert view._decay_panel.result().rel_fwhm == estimate.value
        tip = view._decay_panel._width_label.toolTip()
        assert f"Used ({len(estimate.peaks)})" in tip and "59Co+" in tip
    finally:
        _close_widget(view)


def test_search_finds_a_track_whose_parent_is_not_ranged_and_draws_it_dashed(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = QApplication.instance() or QApplication([])
    m_n, mult, event = sd.dataset(40_000, decays=1500, seed=4, rel_fwhm=F)
    path = tmp_path / "no_parent.epos"
    _write_epos(path, m_n, mult, event)
    dataset = Dataset(name=path.name, epos=read_epos(path), ranges=sd.ranges(F, with_parent=False))
    view = _showing(SaxeyView())
    try:
        view._mass_hi_spin.setValue(200.0)
        view.set_dataset(dataset)
        _wait_saxey(app, view)
        assert view.decay_channels().channels == ()
        view._decay_panel.set_expanded(True)
        view._decay_panel.set_manual_width(F)
        view._decay_panel._search_button.click()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and view._decay_panel.search() is None:
            app.processEvents()
            time.sleep(0.02)
        search = view._decay_panel.search()
        assert [c.channel.label for c in search.found] == ["CoNb 2+ -> Co+ + Nb+"]
        assert "A proposal, not an identification" in view._decay_panel._search_status.text()
        assert view._decay_panel._show_candidates_checkbox.isEnabled()
        view._decay_panel._show_candidates_checkbox.setChecked(True)
        curves = [item for item in view._candidate_items if hasattr(item, "_lime_candidate")]
        assert len(curves) == 1
        assert curves[0].opts["pen"].style() == Qt.PenStyle.DashLine
        (hit,) = search.found
        x, y = hit.channel.mean_track(0.5)
        text = view.decay_track_text_at(float(x), float(y))
        assert text.startswith(f"Candidate ?{hit.channel.number}: CoNb²⁺") and "not an identification" in text
        # the mass spectrum at the parent's m/n: the synthetic data hold CoNb 2+ ions there
        header = [view._decay_panel._candidates_table.horizontalHeaderItem(c).text() for c in range(view._decay_panel._candidates_table.columnCount())]
        column = header.index("Peak at parent m/n")
        row = next(r for r in range(view._decay_panel._candidates_table.rowCount())
                   if view._decay_panel._candidates_table.item(r, 2).text().startswith("CoNb²⁺"))  # fmt: skip
        assert "σ" in view._decay_panel._candidates_table.item(row, column).text()
        assert hit.parent_peak is not None and hit.parent_peak.z > 10
        # its number only while hovered or selected
        assert view.shown_candidate_labels() == set()
        view.hover_at(float(x), float(y))
        assert view.shown_candidate_labels() == {hit.channel.number}
        view.hover_at(10.0, 190.0)
        assert view.shown_candidate_labels() == set()
        view._decay_panel.select_candidate(hit.channel.number)
        assert view.shown_candidate_labels() == {hit.channel.number}
        view._decay_panel.select_candidate(None)
        assert view.shown_candidate_labels() == set()
    finally:
        _close_widget(view)
