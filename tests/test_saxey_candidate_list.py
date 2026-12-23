"""Issue #101: the candidate list of "Decay channels" with many candidates. After a search only the
candidates found and rated track-like are drawn (the others listed, their mark off); the list sorts by excess
and by significance; rows below "borderline" are grey; the column "Mirror test" shows the exact track
against its mirror image."""

import dataclasses

import synthetic_dissociation as sd
from test_app import _close_widget, _showing
from test_saxey_decay_channels import _wait_saxey, _write_epos

from lime_apt.analysis.decay_tracks import decay_channels
from lime_apt.analysis.dissociation import (
    BORDERLINE,
    NO_SIGNAL,
    TRACK_LIKE,
    candidate_channels,
    candidate_track_search,
)
from lime_apt.core.pairs import event_pairs

SHOW = 0


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _search_and_view(app, tmp_path):
    """A Saxey view of the many-channel dataset and its search, with three candidates re-rated as
    borderline and two as no signal (the panel only displays what it is given)."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    ranges = sd.many_ranges()
    m_n, mult, event = sd.many_dataset(60_000, 800, 1)
    path = tmp_path / "many.epos"
    _write_epos(path, m_n, mult, event)
    known = decay_channels(ranges).channels
    i, j = event_pairs(mult, event)
    search = candidate_track_search(m_n, event, mult, i, j, known, candidate_channels(ranges, known), ranges, sd.MANY_FWHM)
    rows = list(search.candidates)
    for k, rating in ((2, BORDERLINE), (5, BORDERLINE), (8, BORDERLINE), (11, NO_SIGNAL), (14, NO_SIGNAL)):
        rows[k] = dataclasses.replace(rows[k], excess=dataclasses.replace(rows[k].excess, rating=rating))
    search = dataclasses.replace(search, candidates=tuple(rows))
    view = _showing(SaxeyView())
    view._view_settings.reset()
    view._mass_hi_spin.setValue(300.0)
    view.set_dataset(Dataset(name=path.name, epos=read_epos(path), ranges=ranges))
    _wait_saxey(app, view)
    return search, view


def _column(table, name):
    return next(c for c in range(table.columnCount()) if table.horizontalHeaderItem(c).text() == name)


def _numbers(table):
    from PySide6.QtCore import Qt

    return [table.item(r, SHOW).data(Qt.ItemDataRole.UserRole) for r in range(table.rowCount())]


def _drawn(view):
    return {i._lime_candidate.channel.number for i in view._candidate_items if hasattr(i, "_lime_candidate")}


def test_after_the_search_only_candidates_found_and_track_like_are_drawn(tmp_path):
    """A candidate rated track-like that is not found (below the threshold of the null samples, or too
    few pairs) is listed with its mark off, like every candidate of another rating."""
    from PySide6.QtCore import Qt

    app = _app()
    search, view = _search_and_view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_expanded(True)
        rows = list(search.candidates)
        k = next(k for k, c in enumerate(rows) if c.found and c.excess.rating == TRACK_LIKE)
        rows[k] = dataclasses.replace(rows[k], found=False)  # track-like, but not found
        search = dataclasses.replace(search, candidates=tuple(rows))
        view._show_candidates(search)
        assert len(search.candidates) > 15
        rated = {c.channel.number for c in search.candidates if c.excess.rating == TRACK_LIKE}
        track_like = {c.channel.number for c in search.candidates if c.found and c.excess.rating == TRACK_LIKE}
        assert 0 < len(track_like) < len(rated) < len(search.candidates)
        assert _drawn(view) == track_like == panel.shown_candidates()
        assert f"{len(rated)} track-like, {len(track_like)} of them found and drawn" in panel._search_status.text()
        table = panel._candidates_table
        assert table.rowCount() == len(search.candidates)
        for r in range(table.rowCount()):
            mark = table.item(r, SHOW)
            assert mark.flags() & Qt.ItemFlag.ItemIsUserCheckable  # the others are listed and can be switched on
            assert (mark.checkState() == Qt.CheckState.Checked) == (mark.data(Qt.ItemDataRole.UserRole) in track_like)
        assert not panel._show_candidates_checkbox.isChecked()  # not all on
        other = next(c.channel.number for c in search.candidates if c.channel.number not in track_like)
        table.item(panel.row_of_candidate(other), SHOW).setCheckState(Qt.CheckState.Checked)
        assert _drawn(view) == track_like | {other}
    finally:
        _close_widget(view)


def test_the_list_sorts_by_excess_and_significance_and_greys_rows_without_signal(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    search, view = _search_and_view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_expanded(True)
        view._show_candidates(search)
        table = panel._candidates_table
        by_number = {c.channel.number: c for c in search.candidates}
        # most significant first to begin with
        z = [by_number[n].excess.track.z for n in _numbers(table)]
        assert z == sorted(z, reverse=True)
        track, significance = _column(table, "Track"), _column(table, "Significance")
        table.sortItems(track, Qt.SortOrder.AscendingOrder)
        values = [by_number[n].excess.track.value for n in _numbers(table)]
        assert values == sorted(values)
        table.sortItems(significance, Qt.SortOrder.AscendingOrder)
        z = [by_number[n].excess.track.z for n in _numbers(table)]
        assert z == sorted(z)
        # the marks and the lookups go with their rows
        on = {n for n in by_number if table.item(panel.row_of_candidate(n), SHOW).checkState() == Qt.CheckState.Checked}
        assert on == {n for n, c in by_number.items() if c.excess.rating == TRACK_LIKE}
        assert all(table.item(panel.row_of_candidate(n), 2).text() == by_number[n].channel.equation for n in by_number)
        # grey: below borderline only
        assert panel.candidate_rows_dimmed() == {n for n, c in by_number.items() if c.excess.rating == NO_SIGNAL}
        assert len(panel.candidate_rows_dimmed()) == 2
        # a new search keeps the order the user chose
        view._show_candidates(search)
        z = [by_number[n].excess.track.z for n in _numbers(table)]
        assert z == sorted(z)
    finally:
        _close_widget(view)


def test_the_mirror_column_shows_the_difference_and_says_it_is_a_hint(tmp_path):
    from lime_apt.app.decay_channels_panel import mirror_cell

    app = _app()
    search, view = _search_and_view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_expanded(True)
        view._show_candidates(search)
        table = panel._candidates_table
        column = _column(table, "Mirror test")
        tip = table.horizontalHeaderItem(column).toolTip()
        assert "a hint, not a criterion" in tip.lower() and "dense map" in tip and "other tracks" in tip
        for c in search.candidates:
            cell = table.item(panel.row_of_candidate(c.channel.number), column)
            assert (cell.text(), cell.toolTip()) == mirror_cell(c.mirror)
            assert c.mirror is not None and cell.text().endswith("σ)")
        # every synthetic track that decays is on its exact curve, not on the mirror image
        assert all(c.mirror.difference.z > 5 for c in search.found)
        assert mirror_cell(None)[0] == "too short"
    finally:
        _close_widget(view)
