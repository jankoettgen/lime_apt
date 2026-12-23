"""The "Correlation histogram" view became "Correlations" (issue #92): what the old class name
stored under `view_settings/v1/<class>/...` and `window/view_splitters/<class>/...` moves to the
new name once, the old entries go, and the move is logged once. Each test has a counter-probe:
the same store without the migration leaves the new view on its defaults.
"""

from __future__ import annotations

import json
import logging

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QByteArray
from test_app import _close_widget

from lime_apt.app import _settings_common
from lime_apt.app._settings_common import (
    ACTIVE_VIEW,
    RENAMED_VIEWS,
    make_settings,
    migrate_renamed_views,
)


@pytest.fixture(autouse=True)
def _application():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


OLD, NEW = "CorrelationHistogramView", "CorrelationsView"
OLD_SETTINGS, NEW_SETTINGS = f"view_settings/v1/{OLD}", f"view_settings/v1/{NEW}"
OLD_SPLITTER, NEW_SPLITTER = f"window/view_splitters/{OLD}/0", f"window/view_splitters/{NEW}/0"


def _store_old_entries():
    settings = make_settings()
    settings.setValue(f"{OLD_SETTINGS}/x_bins", json.dumps(37))
    settings.setValue(f"{OLD_SETTINGS}/y_bins", json.dumps(41))
    settings.setValue(OLD_SPLITTER, QByteArray(b"splitter state"))
    settings.setValue("view_settings/v1/SaxeyView/mode", json.dumps("raw"))  # another view's
    settings.sync()


def _keys_under(prefix: str) -> list[str]:
    return [key for key in make_settings().allKeys() if key.startswith(prefix)]


def _build_view():
    from lime_apt.app.correlations_view import CorrelationsView

    return CorrelationsView()


def test_the_renamed_views_are_the_one_this_test_file_knows():
    assert RENAMED_VIEWS == {OLD: NEW}
    from lime_apt.app.correlations_view import CorrelationsView

    assert CorrelationsView.__name__ == NEW


def test_a_new_view_takes_over_what_the_old_name_stored_and_the_old_entries_go(caplog):
    _store_old_entries()
    caplog.set_level(logging.INFO)
    view = _build_view()
    try:
        assert (view._bins_a_spin.value(), view._bins_b_spin.value()) == (37, 41)
        assert make_settings().value(f"{NEW_SETTINGS}/x_bins") == json.dumps(37)
        assert make_settings().value(NEW_SPLITTER) == QByteArray(b"splitter state")
        assert _keys_under(OLD_SETTINGS) == [] and _keys_under(f"window/view_splitters/{OLD}") == []
        assert make_settings().value("view_settings/v1/SaxeyView/mode") == json.dumps("raw")  # untouched
        moved = [r.getMessage() for r in caplog.records if "was renamed" in r.getMessage()]
        assert len(moved) == 2  # one line for the settings, one for the splitters
        assert any(OLD_SETTINGS in m and NEW_SETTINGS in m and "2 keys" in m for m in moved)
    finally:
        _close_widget(view)


def test_the_move_happens_once_and_is_logged_once(caplog):
    _store_old_entries()
    first = _build_view()
    caplog.set_level(logging.INFO)
    caplog.clear()
    second = _build_view()
    try:
        assert second._bins_a_spin.value() == 37  # still what was taken over
        assert [r for r in caplog.records if "was renamed" in r.getMessage()] == []
        assert migrate_renamed_views() == 0
    finally:
        _close_widget(second)
        _close_widget(first)


def test_without_the_migration_the_new_view_would_not_see_the_old_settings(monkeypatch):
    """Counter-probe: the same store, the renaming not known: defaults, old entries left."""
    monkeypatch.delitem(RENAMED_VIEWS, OLD)
    _store_old_entries()
    view = _build_view()
    try:
        assert (view._bins_a_spin.value(), view._bins_b_spin.value()) != (37, 41)
        assert len(_keys_under(OLD_SETTINGS)) == 2
        assert _keys_under(NEW_SETTINGS) == []
    finally:
        _close_widget(view)


def test_a_value_the_new_name_already_has_wins(caplog):
    _store_old_entries()
    make_settings().setValue(f"{NEW_SETTINGS}/x_bins", json.dumps(50))
    view = _build_view()
    try:
        assert (view._bins_a_spin.value(), view._bins_b_spin.value()) == (50, 41)
        assert _keys_under(OLD_SETTINGS) == []
    finally:
        _close_widget(view)


def test_the_main_window_moves_the_splitter_states_and_the_open_view(tmp_path):
    from test_app_settings import _load_synthetic_dataset

    from lime_apt.app.main_window import MainWindow

    _store_old_entries()
    make_settings().setValue(ACTIVE_VIEW, OLD)
    window = MainWindow()
    try:
        _load_synthetic_dataset(window, tmp_path)
        assert make_settings().value(NEW_SPLITTER) == QByteArray(b"splitter state")
        assert _keys_under(f"window/view_splitters/{OLD}") == []
        assert make_settings().value(ACTIVE_VIEW) == NEW
        tabs = window._view_area.currentWidget()
        assert type(tabs.currentWidget()).__name__ == NEW
    finally:
        _close_widget(window)


def test_a_store_without_old_entries_is_left_alone():
    settings = make_settings()
    settings.setValue(f"{NEW_SETTINGS}/x_bins", json.dumps(50))
    before = sorted(settings.allKeys())
    assert migrate_renamed_views() == 0
    assert sorted(make_settings().allKeys()) == before


def test_the_module_does_not_name_the_old_class_anywhere_but_the_rename_table():
    import inspect

    source = inspect.getsource(_settings_common)
    assert source.count(OLD) == 1
