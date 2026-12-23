"""Issue #96: which decay tracks are drawn is chosen in the table of "Decay channels" (a "Show"
column, a header row per parent ion, All / None, "Only channels with signal"), not in a drop-down
of the Saxey view. The candidate list has the same column."""

import dataclasses
import time

import numpy as np
import synthetic_dissociation as sd
from test_app import _close_widget, _showing
from test_saxey_decay_channels import F, _wait_decay, _wait_saxey, _write_epos

SHOW = 0  # column of the check boxes
NUMBER = 1


def _ranges():
    """The synthetic CoNb ranges plus AlNb 2+ (a channel without any signal) and Co2 2+, which sits
    on the range of Co+: its channel Co2 2+ -> Co+ + Co+ has a fragment at the parent's m/n, so it
    is degenerate."""
    base = sd.ranges(F)
    m = sd.masses()
    extra = [("AlNb", (("Al", 1), ("Nb", 1)), (m["Al"] + m["Nb"]) / 2), ("Co2", (("Co", 2),), m["Co"])]
    names = list(base.species_names) + [e[0] for e in extra]
    lower = np.r_[base.range_lower, [e[2] * 0.996 for e in extra]]
    upper = np.r_[base.range_upper, [e[2] * 1.004 for e in extra]]
    n = len(base.species_names)
    return dataclasses.replace(
        base,
        species_names=names,
        species_colors=[None] * len(names),
        species_composition=list(base.species_composition) + [e[1] for e in extra],
        n_atoms=np.r_[base.n_atoms, [sum(c for _, c in e[1]) for e in extra]].astype(np.int64),
        range_lower=lower,
        range_upper=upper,
        range_species=np.arange(len(names), dtype=np.int64),
        overlaps=[],
    ), n


def _dataset(tmp_path, seed=0):
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    m_n, mult, event = sd.dataset(40_000, decays=1200, seed=seed, rel_fwhm=F)
    path = tmp_path / f"table{seed}.epos"
    _write_epos(path, m_n, mult, event)
    ranges, _ = _ranges()
    return Dataset(name=path.name, epos=read_epos(path), ranges=ranges)


def _view(app, tmp_path, seed=0):
    from lime_apt.app.saxey_view import SaxeyView

    view = _showing(SaxeyView())
    view._view_settings.reset()
    view._mass_hi_spin.setValue(200.0)
    view.set_dataset(_dataset(tmp_path, seed))
    _wait_saxey(app, view)
    return view


def _state(panel, number):
    return panel._table.item(panel.row_of_channel(number), SHOW).checkState()


def _shown_numbers(view):
    return sorted(c.number for c, *_ in view._track_items)


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_the_drop_down_is_gone_and_the_table_lists_the_channels_with_a_show_column(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        assert not hasattr(view, "_channels_button") and not hasattr(view, "_channels_menu")
        panel = view._decay_panel
        channels = view.decay_channels().channels
        assert len(channels) == 3  # AlNb, CoNb and the degenerate Co2
        header = panel._table.horizontalHeaderItem(SHOW)
        assert header.text() == "Show" and header.toolTip()
        # tracks off, nothing counted: the table has nothing to list yet
        assert panel.table_text() == []
        view._tracks_checkbox.setChecked(True)
        assert panel.table_text()  # listed now, the section need not be open
        assert not panel.is_expanded()
        assert [int(row[0]) for row in panel.table_text()] == sorted(c.number for c in channels)
        for c in channels:
            expected = Qt.CheckState.Unchecked if c.degenerate else Qt.CheckState.Checked
            assert _state(panel, c.number) == expected
    finally:
        _close_widget(view)


def test_a_check_mark_hides_and_shows_the_track(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        panel = view._decay_panel
        drawable = sorted(c.number for c in view.decay_channels().channels if not c.degenerate)
        assert _shown_numbers(view) == drawable
        number = drawable[0]
        panel._table.item(panel.row_of_channel(number), SHOW).setCheckState(Qt.CheckState.Unchecked)
        assert _shown_numbers(view) == drawable[1:]
        assert view.plot_parameters()["decay tracks shown (channel numbers)"] == ", ".join(map(str, drawable[1:]))
        panel._table.item(panel.row_of_channel(number), SHOW).setCheckState(Qt.CheckState.Checked)
        assert _shown_numbers(view) == drawable
        assert view.plot_parameters()["decay tracks shown (channel numbers)"] == ", ".join(map(str, drawable))
        # the view's own API goes through the same table
        view.set_channel_shown(number, False)
        assert _state(panel, number) == Qt.CheckState.Unchecked and _shown_numbers(view) == drawable[1:]
    finally:
        _close_widget(view)


def test_a_click_on_the_check_mark_does_not_select_the_row_and_a_click_on_the_row_does(tmp_path):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        panel = view._decay_panel
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        for _ in range(10):
            app.processEvents()
        table = panel._table
        number = min(view._channels_with_signal())  # drawn after the count (issue #101)
        assert number not in panel.hidden_channels()
        row = panel.row_of_channel(number)
        table.scrollToItem(table.item(row, SHOW))
        viewport = table.viewport()
        show_cell = table.visualItemRect(table.item(row, SHOW)).center()
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(show_cell.x(), show_cell.y()))
        assert number in view._decay_panel.hidden_channels()  # toggled by the click
        assert view._highlighted_channel is None and not table.selectedItems()
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(show_cell.x(), show_cell.y()))
        assert number not in view._decay_panel.hidden_channels()
        name_cell = table.visualItemRect(table.item(row, NUMBER)).center()
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(name_cell.x(), name_cell.y()))
        assert view._highlighted_channel == number
        assert number not in view._decay_panel.hidden_channels()  # highlighting changes no check mark
    finally:
        _close_widget(view)


def test_a_header_row_per_parent_switches_all_its_channels_with_three_states(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        panel = view._decay_panel
        channels = view.decay_channels()
        parents = channels.parents
        assert len(parents) == 3
        # one header row per parent, with the parent's label and m/n
        for parent in parents:
            row = panel.row_of_group(parent)
            assert parent.display_label in panel._table.item(row, NUMBER).text()
            assert f"{parent.mass_to_charge:.1f}" in panel._table.item(row, NUMBER).text()
        # a header over one channel: switching it switches that channel
        co_nb = next(p for p in parents if p.label.startswith("CoNb"))
        number = next(c.number for c in channels.channels if c.parent == co_nb)
        header = panel._table.item(panel.row_of_group(co_nb), SHOW)
        assert header.checkState() == Qt.CheckState.Checked
        header.setCheckState(Qt.CheckState.Unchecked)
        assert number not in _shown_numbers(view) and _state(panel, number) == Qt.CheckState.Unchecked
        header.setCheckState(Qt.CheckState.Checked)
        assert number in _shown_numbers(view)

        # a parent with several channels: partially checked when only some are on
        from lime_apt.analysis.decay_tracks import DecayChannels, ion, make_channel

        parent = ion("Sb2Te3", 2)
        frag = [(ion("Sb", 1), ion("SbTe3", 1)), (ion("SbTe", 1), ion("SbTe2", 1)), (ion("Te", 1), ion("Sb2Te2", 1))]
        many = DecayChannels(tuple(make_channel(k, parent, a, b) for k, (a, b) in enumerate(frag, start=1)), {})
        panel.set_channels(many, True)
        group = panel._table.item(panel.row_of_group(parent), SHOW)
        assert group.checkState() == Qt.CheckState.Checked
        panel._table.item(panel.row_of_channel(2), SHOW).setCheckState(Qt.CheckState.Unchecked)
        assert group.checkState() == Qt.CheckState.PartiallyChecked
        group.setCheckState(Qt.CheckState.Checked)  # a click on the partial state switches all on
        assert {_state(panel, k) for k in (1, 2, 3)} == {Qt.CheckState.Checked}
        group.setCheckState(Qt.CheckState.Unchecked)
        assert {_state(panel, k) for k in (1, 2, 3)} == {Qt.CheckState.Unchecked}
        panel._table.item(panel.row_of_channel(3), SHOW).setCheckState(Qt.CheckState.Checked)
        assert group.checkState() == Qt.CheckState.PartiallyChecked
    finally:
        _close_widget(view)


def test_all_and_none_above_the_table(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        panel = view._decay_panel
        drawable = sorted(c.number for c in view.decay_channels().channels if not c.degenerate)
        assert panel._all_button.text() == "All" and panel._none_button.text() == "None"
        panel._none_button.click()
        assert _shown_numbers(view) == []
        assert all(_state(panel, n) == Qt.CheckState.Unchecked for n in drawable)
        panel._all_button.click()
        assert _shown_numbers(view) == drawable
        degenerate = next(c.number for c in view.decay_channels().channels if c.degenerate)
        assert _state(panel, degenerate) == Qt.CheckState.Unchecked  # "All" leaves the locked one alone
    finally:
        _close_widget(view)


def test_a_degenerate_channel_is_listed_with_a_locked_check_mark_and_the_reason(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        view._tracks_checkbox.setChecked(True)
        panel = view._decay_panel
        (degenerate,) = [c for c in view.decay_channels().channels if c.degenerate]
        item = panel._table.item(panel.row_of_channel(degenerate.number), SHOW)
        assert item.checkState() == Qt.CheckState.Unchecked
        assert not item.flags() & Qt.ItemFlag.ItemIsUserCheckable and not item.flags() & Qt.ItemFlag.ItemIsEnabled
        assert "fragment" in item.toolTip() and "parent" in item.toolTip() and "no track" in item.toolTip()
        item.setCheckState(Qt.CheckState.Checked)  # even set from code it draws nothing
        assert degenerate.number not in _shown_numbers(view)
        assert panel.table_text()[[int(r[0]) for r in panel.table_text()].index(degenerate.number)][2].startswith("not resolvable")
        panel._all_button.click()
        assert degenerate.number not in _shown_numbers(view)
    finally:
        _close_widget(view)


def test_the_table_has_the_channels_before_the_count_and_the_values_after_it(tmp_path):
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        view._tracks_checkbox.setChecked(True)
        assert not panel.is_expanded() and view._decay_worker is None  # ticking the tracks counts nothing
        before = panel.table_text()
        degenerate = {c.number for c in view.decay_channels().channels if c.degenerate}
        assert len(before) == 3
        for row in before:
            if int(row[0]) in degenerate:
                continue
            assert row[2:] == ["–"] * 7  # no result yet
        panel.set_expanded(True)
        assert view._decay_worker is None  # opening counts nothing
        assert len(panel.table_text()) == 3 and panel.table_text()[0][2:] != []
        panel._compute_button.click()
        # counting started, the rows are still there with the placeholders until the result is in
        assert len(panel.table_text()) == 3
        _wait_decay(app, view)
        after = {int(r[0]): r for r in panel.table_text()}
        conb = next(c.number for c in view.decay_channels().channels if c.label.startswith("CoNb"))
        assert after[conb][6] == "track-like" and after[conb][2].startswith("+")
        assert all("–" not in after[n][2] for n in after if n not in degenerate)
        # the count shows only the channels with signal (issue #101): no mark was set by hand
        assert panel.shown_channels() == view._channels_with_signal() == {conb}
    finally:
        _close_widget(view)


def test_tracks_off_and_no_result_lists_nothing_and_a_result_lists_the_channels_again(tmp_path):
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        assert len(panel.table_text()) == 3  # counted: listed, whether or not the tracks are drawn
        assert not view._tracks_checkbox.isChecked()
        view._tracks_checkbox.setChecked(True)
        view._tracks_checkbox.setChecked(False)
        assert len(panel.table_text()) == 3
        panel.clear()  # e.g. after a species change: no result, tracks off
        assert panel.table_text() == []
    finally:
        _close_widget(view)


def test_only_channels_with_signal_sets_the_check_marks_and_turns_the_tracks_on(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        view._tracks_checkbox.setChecked(True)
        assert not panel._only_signal_button.isEnabled()  # needs the count
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        assert panel._only_signal_button.isEnabled()
        view._tracks_checkbox.setChecked(False)
        panel._only_signal_button.click()
        assert view._tracks_checkbox.isChecked()
        with_signal = view._channels_with_signal()
        conb = next(c.number for c in view.decay_channels().channels if c.label.startswith("CoNb"))
        assert conb in with_signal and len(with_signal) < 2
        assert set(_shown_numbers(view)) == with_signal
        for c in view.decay_channels().channels:
            if not c.degenerate:
                expected = Qt.CheckState.Checked if c.number in with_signal else Qt.CheckState.Unchecked
                assert _state(panel, c.number) == expected
        # by hand afterwards: the click changes nothing else
        panel.set_channel_shown(conb, False)
        assert conb not in _shown_numbers(view)
    finally:
        _close_widget(view)


def test_hiding_a_track_changes_neither_the_result_nor_its_cache_key_nor_starts_a_count(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        result, key, worker = panel.result(), view._decay_key(), view._decay_worker
        view._tracks_checkbox.setChecked(True)
        for number in sorted(panel.shown_channels()):
            panel._table.item(panel.row_of_channel(number), SHOW).setCheckState(Qt.CheckState.Unchecked)
        assert _shown_numbers(view) == []
        for _ in range(5):
            app.processEvents()
        assert panel.result() is result and view._decay_key() == key and view._decay_worker is worker
        assert view._dataset.results.get(key) is result
    finally:
        _close_widget(view)


def test_a_new_dataset_forgets_the_choice_but_tracks_on_stays(tmp_path):
    from PySide6.QtCore import Qt

    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        view._tracks_checkbox.setChecked(True)
        number = min(panel.shown_channels())
        panel.set_channel_shown(number, False)
        view.set_dataset(_dataset(tmp_path, seed=1))
        _wait_saxey(app, view)
        assert view._tracks_checkbox.isChecked()
        assert _state(panel, number) == Qt.CheckState.Checked  # not remembered: all on again
    finally:
        view._view_settings.reset()
        _close_widget(view)


def test_candidates_have_a_show_column_and_the_global_check_mark_is_all_on_off(tmp_path):
    from PySide6.QtCore import Qt

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.saxey_view import SaxeyView
    from lime_apt.io.epos import read_epos

    app = _app()
    m_n, mult, event = sd.dataset(40_000, decays=1500, seed=4, rel_fwhm=F)
    path = tmp_path / "no_parent.epos"
    _write_epos(path, m_n, mult, event)
    dataset = Dataset(name=path.name, epos=read_epos(path), ranges=sd.ranges(F, with_parent=False))
    view = _showing(SaxeyView())
    try:
        view._mass_hi_spin.setValue(200.0)
        view.set_dataset(dataset)
        _wait_saxey(app, view)
        panel = view._decay_panel
        panel.set_expanded(True)
        panel.set_manual_width(F)
        panel._search_button.click()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline and panel.search() is None:
            app.processEvents()
            time.sleep(0.02)
        search = panel.search()
        (hit,) = search.found
        table = panel._candidates_table
        assert table.horizontalHeaderItem(SHOW).text() == "Show" and table.horizontalHeaderItem(SHOW).toolTip()
        row = panel.row_of_candidate(hit.channel.number)
        item = table.item(row, SHOW)
        curves = lambda: [i for i in view._candidate_items if hasattr(i, "_lime_candidate")]
        # after the search the ones found and track-like are on (issue #101): here the one found
        assert hit.excess.rating == "track-like"
        assert item.checkState() == Qt.CheckState.Checked and len(curves()) == 1
        assert panel._show_candidates_checkbox.isChecked() == all(c.found for c in search.candidates)
        item.setCheckState(Qt.CheckState.Unchecked)  # one candidate off
        assert curves() == [] and not panel._show_candidates_checkbox.isChecked()
        panel._show_candidates_checkbox.setChecked(True)  # all on
        assert item.checkState() == Qt.CheckState.Checked and len(curves()) == len(search.candidates)
        panel._show_candidates_checkbox.setChecked(False)  # all off
        assert item.checkState() == Qt.CheckState.Unchecked and curves() == []
        # every candidate listed has a track and a mark that can be switched
        for r in range(table.rowCount()):
            assert table.item(r, SHOW).flags() & Qt.ItemFlag.ItemIsUserCheckable
        # a click on a row still highlights (its number is drawn), and the mark is untouched
        panel.select_candidate(hit.channel.number)
        assert view.shown_candidate_labels() == set() or view.shown_candidate_labels() == {hit.channel.number}
    finally:
        _close_widget(view)


def _pens(view):
    """(channel number, pen color as RGB, pen width in logical pixels) of every drawn channel track (the
    pens are cosmetic, their width set in device pixels, issue #103)."""
    out = {}
    dpr = view._plot.devicePixelRatioF()
    for channel, item, _, _ in view._track_items:
        pen = item.opts["pen"]
        out[channel.number] = (pen.color().getRgb()[:3], round(pen.widthF() / dpr, 6))
    return out


def _faded(color, ground, share=0.6):
    return tuple(round(share * c + (1 - share) * g) for c, g in zip(color, ground))


def test_before_compute_the_tracks_are_thin_and_faint_and_after_it_only_those_with_signal(tmp_path):
    """Issue #101: until "Decay channels" has counted, every channel is only possible: drawn thin and
    faint -- in its parent's color as at 60 % opacity (issue #103; grey before). After "Compute" only
    the channels with signal are drawn, in their colors, as "Only channels with signal" would set them."""
    from lime_apt.app.saxey_view import TRACK_POSSIBLE_WIDTH, TRACK_WIDTH

    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        view._tracks_checkbox.setChecked(True)
        drawable = {c.number for c in view.decay_channels().channels if not c.degenerate}
        styles, ground = view.track_styles(), view.map_ground()
        faint = {c.number: (_faded(styles[c.parent].color, ground), TRACK_POSSIBLE_WIDTH) for c in view.decay_channels().channels if c.number in drawable}
        assert len(drawable) == 2
        assert _pens(view) == faint
        panel.set_expanded(True)
        assert _pens(view) == faint  # opening counts nothing
        panel._compute_button.click()
        _wait_decay(app, view)
        with_signal = view._channels_with_signal()
        assert with_signal and with_signal < drawable
        pens = _pens(view)
        assert set(pens) == with_signal
        for channel in view.decay_channels().channels:
            if channel.number in with_signal:
                color = view.track_styles()[channel.parent].color
                assert pens[channel.number] == (color, TRACK_WIDTH)
        assert panel.shown_channels() == with_signal
    finally:
        _close_widget(view)


def test_marks_set_by_hand_are_kept_by_the_count(tmp_path):
    """Issue #101: a mark changed by hand -- before or after a count -- stays as it was set; only
    untouched marks follow the count."""
    from lime_apt.app.saxey_view import TRACK_WIDTH

    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        view._tracks_checkbox.setChecked(True)
        channels = view.decay_channels().channels
        conb = next(c.number for c in channels if c.label.startswith("CoNb"))
        alnb = next(c.number for c in channels if c.label.startswith("AlNb"))
        panel.set_channel_shown(conb, False)  # by hand, before the count
        assert panel.marks_set_by_hand()
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        assert view._channels_with_signal() == {conb}
        assert panel.shown_channels() == {alnb}  # as left by hand, not the default
        assert set(_pens(view)) == {alnb} and _pens(view)[alnb][1] == TRACK_WIDTH  # counted: in color
        # by hand after a count, then a count at another width: kept as well
        panel.set_channel_shown(conb, True)
        panel.set_manual_width(F * 1.05)  # counts again by itself
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and (panel.result() is None or panel.result().rel_fwhm != F * 1.05):
            app.processEvents()
            time.sleep(0.02)
        assert panel.result().rel_fwhm == F * 1.05
        assert panel.shown_channels() == {alnb, conb}
    finally:
        _close_widget(view)


def test_a_new_dataset_shows_only_channels_with_signal_after_its_count_again(tmp_path):
    """The marks set by hand belong to the dataset: on a new one the count sets the default again."""
    app = _app()
    view = _view(app, tmp_path)
    try:
        panel = view._decay_panel
        panel.set_manual_width(F)
        view._tracks_checkbox.setChecked(True)
        panel.set_all_shown(True)
        assert panel.marks_set_by_hand()
        view.set_dataset(_dataset(tmp_path, seed=1))
        _wait_saxey(app, view)
        assert not panel.marks_set_by_hand()
        panel.set_manual_width(F)
        panel.set_expanded(True)
        panel._compute_button.click()
        _wait_decay(app, view)
        assert panel.shown_channels() == view._channels_with_signal()
    finally:
        _close_widget(view)


def test_a_small_excess_in_a_cell_keeps_one_decimal_instead_of_reading_minus_zero():
    """Issue: "-0 (-2.0σ)" for an excess of -0.4 pairs. Below an absolute value of 1 one decimal,
    from 1 up whole pairs as before; the error and the significance are unchanged."""
    from lime_apt.analysis.dissociation import ExcessValue
    from lime_apt.app.decay_channels_panel import _value

    assert _value(ExcessValue(-0.4, 0.2)) == "-0.4 (-2.0σ)"
    assert _value(ExcessValue(0.4, 0.2)) == "+0.4 (+2.0σ)"
    assert _value(ExcessValue(-1.4, 0.7)) == "-1 (-2.0σ)"
    assert _value(ExcessValue(25.2, 5.0)) == "+25 (+5.0σ)"
