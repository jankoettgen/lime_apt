"""Tests for what the successor matrix view computes, caches and cancels (`lime_apt.app.succession_view`,
issue #50): a computed setting is computed once and comes from the cache when chosen again, a
display setting computes nothing, another species assignment is another result, and Cancel stops
a computation without caching it. The data and helpers are those of `test_succession_view.py`."""

from __future__ import annotations

import numpy as np
import pytest
from test_app import (
    _click_cancel,
    _close_widget,
    _count_calls,
    _wait_until,
    _wait_until_idle,
    _with_theme,
)
from test_succession_view import (
    RRNG,
    RRNG_OTHER,
    _open_gate,
    _set_combo,
    _setup,
    _shown,
    _start,
)

pytest.importorskip("PySide6")


def test_display_settings_compute_nothing(tmp_path, monkeypatch):
    """Quantity, Excess/z, the direction difference, color scale and limits and the theme only
    redraw: no computation starts and nothing is added to the cache."""
    from lime_apt.app import succession_view
    from lime_apt.app._plot_common import LIGHT

    app, dataset, view = _setup(tmp_path)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    try:
        _start(app, dataset, view)
        assert len(calls["successor_matrix"]) == 1
        cached = dataset.results.keys()
        # Not even a request: a request for a computed setting would be answered from the cache
        # without a call, which this test could not tell from a display change.
        requests = []
        request = view._request
        view._request = lambda key, make_worker: (requests.append(key), request(key, make_worker))

        for quantity in ("gap", "next", "d_lt5", "count", "d_lt2"):
            _set_combo(view._quantity_combo, quantity)
        _set_combo(view._show_combo, "z")
        view._direction_check.setChecked(True)
        _set_combo(view._show_combo, "excess")
        view._color_levels.half_width_spin.setValue(0.05)
        view._color_levels.reset_to_auto()
        _with_theme(LIGHT, lambda: app.processEvents())
        app.processEvents()

        assert requests == []
        assert view._running is None and view._queued is None
        assert len(calls["successor_matrix"]) == 1
        assert dataset.results.keys() == cached
    finally:
        _close_widget(view)


def test_a_computed_setting_is_computed_once_and_comes_from_the_cache_when_chosen_again(tmp_path, monkeypatch):
    """Min. single events, Permutations and All events are computed settings: a change computes
    once, going back to a setting computed before computes nothing."""
    from lime_apt.app import succession_view

    app, dataset, view = _setup(tmp_path)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    try:
        _start(app, dataset, view)
        assert len(calls["successor_matrix"]) == 1
        first = dict(calls["successor_matrix"][0])
        assert first.pop("cancel") is not None  # the worker's cancel flag, not a setting
        assert first == {
            "min_singles": 100, "all_events": False, "window": 500, "block": 1000, "n_controls": 3,
            "partner_window": 500, "n_bootstrap": 200, "seed": 0,
        }

        view._min_singles_spin.setValue(4000)  # a new setting: computed once
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 2
        classes_4000 = list(view._result.class_names)
        assert classes_4000 == ["Fe", "O", "Al"] or len(classes_4000) == 3

        view._min_singles_spin.setValue(100)  # back: from the cache, nothing started
        assert view._running is None
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 2

        view._permutations_spin.setValue(4)
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 3
        assert calls["successor_matrix"][2]["n_controls"] == 4
        view._permutations_spin.setValue(3)
        view._all_events_check.setChecked(True)
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 4
        assert calls["successor_matrix"][3]["all_events"] is True
        view._all_events_check.setChecked(False)
        view._permutations_spin.setValue(4)
        view._permutations_spin.setValue(3)
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 4
        assert len(dataset.results) == 4
    finally:
        _close_widget(view)


def test_permutations_cannot_go_below_two(tmp_path):
    from lime_apt.app.succession_view import MIN_PERMUTATIONS

    _app, _dataset, view = _setup(tmp_path)
    try:
        assert MIN_PERMUTATIONS == 2
        assert view._permutations_spin.minimum() == 2
        assert view._permutations_spin.value() == 3  # the default
        view._permutations_spin.setValue(1)
        assert view._permutations_spin.value() == 2
    finally:
        _close_widget(view)


def test_changed_species_assignment_computes_again_and_the_same_one_does_not(tmp_path, monkeypatch):
    """Another range file is another result; the same ranges read again (another object, the same
    bounds and species) are the same, and so is going back to the first."""
    from lime_apt.app import succession_view
    from lime_apt.io.rrng import read_rrng

    app, dataset, view = _setup(tmp_path)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    try:
        _start(app, dataset, view)
        assert len(calls["successor_matrix"]) == 1
        first_ranges = dataset.ranges

        same = tmp_path / "same.rrng"
        same.write_text(RRNG)
        dataset.ranges = read_rrng(same)
        assert dataset.ranges is not first_ranges
        view._recompute()
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 1  # identical ranges: from the cache

        other = tmp_path / "other.rrng"
        other.write_text(RRNG_OTHER)  # no Al range: Al ions are unranged now
        dataset.ranges = read_rrng(other)
        view._recompute()
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 2
        assert "unranged" in view._result.class_names and "Al" not in view._result.class_names

        # the same bounds under other species names are another assignment too
        renamed = tmp_path / "renamed.rrng"
        renamed.write_text(RRNG_OTHER.replace("Fe", "Ni"))
        dataset.ranges = read_rrng(renamed)
        view._recompute()
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 3

        dataset.ranges = first_ranges
        view._recompute()
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 3
        assert len(dataset.results) == 3
    finally:
        _close_widget(view)


def test_cancel_stops_the_running_computation_caches_nothing_and_returns_to_the_shown_result(
    tmp_path, monkeypatch
):
    """Cancel in the status-bar hint: the computation stops, nothing of it is cached, the matrix on
    display stays and the controls go back to its settings."""
    import threading

    from lime_apt.app import succession_view

    app, dataset, view = _setup(tmp_path)
    gate = threading.Event()
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix", gates=[_open_gate(), gate])
    try:
        _start(app, dataset, view)
        shown = _shown(view)
        shown_key = view._shown[1]

        view._min_singles_spin.setValue(4000)  # held inside the second call
        _wait_until(app, lambda: len(calls["successor_matrix"]) == 2)
        assert view._running is not None and view._stale_hint.active
        assert view._stale_hint.text() == "Computing… showing previous result"
        _click_cancel(view)
        assert view._stale_hint.text() == "Canceling…"
        gate.set()
        _wait_until_idle(app, view)

        assert len(dataset.results) == 1 and shown_key in dataset.results  # nothing cached
        assert not view._stale_hint.active
        assert view._min_singles_spin.value() == 100  # back to the shown result's setting
        assert np.array_equal(_shown(view), shown, equal_nan=True)
        assert view._running is None and view._queued is None
        assert view._error_banner.isHidden()  # a cancelled computation is not an error
    finally:
        gate.set()
        _close_widget(view)


def test_cancel_asked_after_the_last_chunk_still_caches_nothing(tmp_path, monkeypatch):
    """The analysis only looks at the cancel flag between chunks; a flag set once it is past the
    last one is honored by the worker, which then discards the finished result."""
    import threading

    from lime_apt.app import succession_view

    real = succession_view.successor_matrix
    done, release = threading.Event(), threading.Event()
    calls = []

    def computes_then_waits(*args, **kwargs):
        result = real(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            done.set()
            assert release.wait(30.0)
        return result

    monkeypatch.setattr(succession_view, "successor_matrix", computes_then_waits)
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        shown = _shown(view)
        view._permutations_spin.setValue(4)
        _wait_until(app, done.is_set)  # the second computation is finished, held before it returns
        _click_cancel(view)
        release.set()
        _wait_until_idle(app, view)
        assert len(dataset.results) == 1 and not view._stale_hint.active
        assert view._permutations_spin.value() == 3
        assert np.array_equal(_shown(view), shown, equal_nan=True)
    finally:
        release.set()
        _close_widget(view)


def test_cancelling_the_first_computation_leaves_an_empty_matrix_and_no_notice(tmp_path, monkeypatch):
    import threading

    from lime_apt.app import succession_view

    app, dataset, view = _setup(tmp_path)
    gate = threading.Event()
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix", gates=[gate])
    try:
        view.show()
        view.set_dataset(dataset)
        _wait_until(app, lambda: len(calls["successor_matrix"]) == 1)
        _click_cancel(view)
        gate.set()
        _wait_until_idle(app, view)
        assert not view._stale_hint.active and len(dataset.results) == 0
        assert view._result is None and view._matrix_image.image is None
        assert view._min_singles_spin.value() == 100
    finally:
        gate.set()
        _close_widget(view)


def test_the_stale_hint_shows_while_a_setting_computes(tmp_path, monkeypatch):
    import threading

    from lime_apt.app import succession_view

    app, dataset, view = _setup(tmp_path)
    gate = threading.Event()
    _count_calls(monkeypatch, succession_view, "successor_matrix", gates=[_open_gate(), gate])
    try:
        _start(app, dataset, view)
        assert not view._stale_hint.active
        view._all_events_check.setChecked(True)
        _wait_until(app, lambda: view._stale_hint.active)
        assert view._stale_hint.text() == "Computing… showing previous result"
        gate.set()
        _wait_until_idle(app, view)
        assert not view._stale_hint.active
    finally:
        gate.set()
        _close_widget(view)


def test_a_species_deselected_in_the_list_is_another_result_and_selecting_it_again_is_the_first(
    tmp_path, monkeypatch
):
    """`refresh_species_selection` (called when the species list changes): the ions of a
    deselected species are unranged for the classes, the result is computed once for that
    selection, and going back to the full selection, or to this one again, is a cache hit."""
    from lime_apt.app import succession_view

    app, dataset, view = _setup(tmp_path)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    try:
        _start(app, dataset, view)
        full = list(view._result.class_names)
        assert sorted(full) == ["Al", "Fe", "O"] and len(calls["successor_matrix"]) == 1

        dataset.disabled_species = {"Fe"}
        view.refresh_species_selection()
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 2
        assert "Fe" not in view._result.class_names and "unranged" in view._result.class_names

        dataset.disabled_species = set()
        view.refresh_species_selection()
        assert view._running is None  # from the cache
        _wait_until_idle(app, view)
        assert list(view._result.class_names) == full and len(calls["successor_matrix"]) == 2
        dataset.disabled_species = {"Fe"}
        view.refresh_species_selection()
        _wait_until_idle(app, view)
        assert len(calls["successor_matrix"]) == 2 and len(dataset.results) == 2
    finally:
        _close_widget(view)


def test_the_main_window_reaches_the_succession_view_when_the_species_selection_changes(tmp_path):
    """The view is among the species-aware views of its dataset, so `_on_species_selection_changed`
    (what the species list calls) reaches it. The window is not shown, so the view is not either:
    the change only makes it want a result, which it computes at its next showing -- for the
    selection then in force (a show event is sent by hand; showing the full MainWindow in a test is
    avoided)."""
    import time

    from PySide6.QtGui import QShowEvent
    from PySide6.QtWidgets import QApplication
    from test_succession_view import _write_epos

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.succession_view import SuccessionView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    epos_path, rrng_path = tmp_path / "w.epos", tmp_path / "w.rrng"
    _write_epos(epos_path, n_events=20000)  # every species above the default 5000 single events
    rrng_path.write_text(RRNG)
    dataset = Dataset(name="w", epos=read_epos(epos_path), ranges=read_rrng(rrng_path))
    window = MainWindow()
    try:
        window._on_dataset_loaded(dataset)
        [view] = [v for v in window._species_aware_views[0] if isinstance(v, SuccessionView)]
        window._dataset_list.setCurrentRow(0)
        requests = _count_requests(view)
        dataset.disabled_species = {"O"}
        window._on_species_selection_changed()
        assert view._has_deferred_computation() and requests == [] and view._result is None  # wanted, not requested

        QApplication.sendEvent(view, QShowEvent())  # the tab is shown
        deadline = time.monotonic() + 60
        while view._running is not None or view._result is None:
            assert time.monotonic() < deadline, "the matrix never came"
            app.processEvents()
            time.sleep(0.01)
        assert len(requests) == 1 and not view._has_deferred_computation()
        assert "O" not in view._result.class_names and "unranged" in view._result.class_names
    finally:
        _close_widget(window)


def _tabs_with_view(view):
    """A bare tab widget: a first page, and `view` as the second (the one nobody has opened)."""
    from PySide6.QtWidgets import QTabWidget, QWidget

    tabs = QTabWidget()
    tabs.addTab(QWidget(), "first")
    tabs.addTab(view, "Succession")
    return tabs


def _count_requests(view):
    """Count the requests the view makes (a request for a computed setting is answered from the
    cache without a call, which a call counter would not see)."""
    requests = []
    request = view._request
    view._request = lambda key, make_worker: (requests.append(key), request(key, make_worker))
    return requests


def test_nothing_is_computed_before_the_tab_is_first_shown_and_then_once(tmp_path, monkeypatch):
    """Loading a dataset without opening the tab: zero requests. The first showing: one. Leaving the
    tab and coming back: no further request (the result stays, nothing is dirty)."""
    from lime_apt.app import succession_view

    app, dataset, view = _setup(tmp_path)
    tabs = _tabs_with_view(view)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    requests = _count_requests(view)
    try:
        tabs.show()  # on the first page: the view is not visible
        assert not view.isVisible()
        view.set_dataset(dataset)
        for _ in range(30):
            app.processEvents()
        assert requests == [] and calls["successor_matrix"] == [] and view._worker is None
        assert view._has_deferred_computation() and view._result is None and len(dataset.results) == 0

        tabs.setCurrentIndex(1)  # shown for the first time
        _wait_until(app, lambda: len(requests) == 1)
        _wait_until_idle(app, view)
        assert len(requests) == 1 and len(calls["successor_matrix"]) == 1 and view._result is not None
        assert not view._has_deferred_computation()

        tabs.setCurrentIndex(0)
        tabs.setCurrentIndex(1)
        tabs.setCurrentIndex(0)
        tabs.setCurrentIndex(1)
        _wait_until_idle(app, view)
        assert len(requests) == 1 and len(calls["successor_matrix"]) == 1
    finally:
        _close_widget(tabs)


def test_a_change_while_the_tab_is_hidden_is_computed_at_the_next_showing_and_one_while_shown_at_once(
    tmp_path, monkeypatch
):
    """The species selection (or another range file) changed while another tab is open: no request
    then, one when the tab is next shown, for the setting in force by then -- however many changes
    came in between. While the tab is shown, a change is requested at once."""
    from lime_apt.app import succession_view
    from lime_apt.io.rrng import read_rrng

    app, dataset, view = _setup(tmp_path)
    tabs = _tabs_with_view(view)
    calls = _count_calls(monkeypatch, succession_view, "successor_matrix")
    requests = _count_requests(view)
    try:
        tabs.show()
        tabs.setCurrentIndex(1)
        view.set_dataset(dataset)
        _wait_until_idle(app, view)
        assert len(requests) == 1 and sorted(view._result.class_names) == ["Al", "Fe", "O"]

        dataset.disabled_species = {"Fe"}  # shown: requested at once
        view.refresh_species_selection()
        assert len(requests) == 2
        _wait_until_idle(app, view)
        assert "Fe" not in view._result.class_names

        tabs.setCurrentIndex(0)  # another tab is open
        dataset.disabled_species = {"Fe", "O"}
        view.refresh_species_selection()
        dataset.disabled_species = {"O"}
        view.refresh_species_selection()
        other = tmp_path / "other.rrng"
        other.write_text(RRNG_OTHER)  # another range file, too
        dataset.ranges = read_rrng(other)
        view.refresh_species_selection()
        for _ in range(30):
            app.processEvents()
        assert len(requests) == 2 and len(calls["successor_matrix"]) == 2 and view._has_deferred_computation()
        assert "Fe" not in view._result.class_names  # still the shown, now outdated, result

        tabs.setCurrentIndex(1)  # one request for the state now in force
        _wait_until(app, lambda: len(requests) == 3)
        _wait_until_idle(app, view)
        assert len(requests) == 3 and len(calls["successor_matrix"]) == 3 and not view._has_deferred_computation()
        assert "Al" not in view._result.class_names  # no Al range in the other file
    finally:
        _close_widget(tabs)


def test_loading_a_dataset_in_the_main_window_computes_no_successor_matrix(tmp_path):
    """The window builds every view of a new dataset; the succession view only notes that it wants
    a result (its tab is not shown), so no computation starts and nothing is cached."""
    import time

    from PySide6.QtWidgets import QApplication
    from test_succession_view import _write_epos

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.succession_view import SuccessionView
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    epos_path, rrng_path = tmp_path / "w.epos", tmp_path / "w.rrng"
    _write_epos(epos_path, n_events=20000)
    rrng_path.write_text(RRNG)
    dataset = Dataset(name="w", epos=read_epos(epos_path), ranges=read_rrng(rrng_path))
    window = MainWindow()
    try:
        window._on_dataset_loaded(dataset)
        [view] = [v for v in window._species_aware_views[0] if isinstance(v, SuccessionView)]
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:  # long enough for any started worker to have finished
            app.processEvents()
            time.sleep(0.01)
        assert view._has_deferred_computation() and view._worker is None and view._result is None
        assert not any(key[0] == "succession" for key in dataset.results.keys())  # noqa: SIM118 -- ResultCache.keys() is a list, it has no iteration
    finally:
        _close_widget(window)
