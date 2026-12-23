"""Tests for the settings the main window persists: last-used folders, the recent-files list,
window geometry and layout. Every test runs inside `conftest.py`'s `_isolate_qsettings` fixture
(autouse), so all of this reads and writes a throwaway ini file under the test's own tmp_path,
never the real per-user settings store."""

import pytest
from synthetic import make_epos_file
from test_app import _close_widget

pytest.importorskip("PySide6")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait_until_idle(timeout=30.0):
    """Process events until no `BusyThread` is running. Must be called while the window whose
    views started them is still alive: once it is garbage collected, its workers' `finished`
    signals are never delivered and the process-global busy count stays raised for good."""
    import time

    from lime_apt.app import _busy

    app = _app()
    deadline = time.monotonic() + timeout
    while _busy._count > 0 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert _busy._count == 0, "background work did not finish"


@pytest.fixture(autouse=True)
def _no_background_work_left_behind():
    """Fail the test that leaves `BusyThread`s running, instead of a later one: the spinner
    tests in test_app.py failed exactly that way when this file ran first, with the busy
    count left raised by a dataset loaded here and never waited for."""
    yield
    from lime_apt.app import _busy

    app = _app()
    for _ in range(5):
        app.processEvents()
    assert _busy._count == 0, "a test left background work running"


def _mark_laid_out(splitter):
    """Mark a splitter as laid out, as showing it at a real size would. The window only saves
    splitters that were laid out at least once (a never-shown splitter still holds its
    placeholder sizes); these tests exercise the saving logic without showing a MainWindow,
    which is avoided in tests."""
    from lime_apt.app._splitter_common import LAID_OUT_PROPERTY

    splitter.setProperty(LAID_OUT_PROPERTY, True)


def _splitter_state(sizes):
    """A QSplitter.saveState() byte array holding exactly `sizes` (two-pane splitter)."""
    from PySide6.QtCore import QByteArray, QDataStream, QIODevice
    from PySide6.QtWidgets import QSplitter, QWidget

    splitter = QSplitter()
    splitter.addWidget(QWidget())
    splitter.addWidget(QWidget())
    state = QByteArray(splitter.saveState())
    patch = QByteArray()
    stream = QDataStream(patch, QIODevice.OpenModeFlag.WriteOnly)
    for size in sizes:
        stream.writeInt32(size)
    # layout: int32 marker, int32 version, int32 count, then the sizes
    state.replace(12, 4 * len(sizes), patch)
    return state


def _load_synthetic_dataset(window, tmp_path, name="a.epos"):
    """Add a small synthetic dataset to `window` the way a finished load does."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.io.epos import read_epos

    epos_path = tmp_path / name
    make_epos_file(epos_path, [1, 2, 1, 3], seed=0)
    window._on_dataset_loaded(Dataset(name=name, epos=read_epos(epos_path), ranges=None))
    _wait_until_idle()
    return epos_path


# -- recent files: storage ------------------------------------------------------------------


def test_updated_recent_files_moves_a_reopened_file_to_the_front_and_keeps_eight():
    from lime_apt.app._settings_common import MAX_RECENT_FILES, updated_recent_files

    entries = [(f"f{i}.epos", "") for i in range(MAX_RECENT_FILES)]
    entries = updated_recent_files(entries, "f3.epos", "r.rrng")
    assert entries[0] == ("f3.epos", "r.rrng")
    assert [e for e, _ in entries].count("f3.epos") == 1  # the old entry is replaced, not kept
    assert len(entries) == MAX_RECENT_FILES

    entries = updated_recent_files(entries, "new.epos", "")
    assert entries[0] == ("new.epos", "")
    assert len(entries) == MAX_RECENT_FILES
    assert "f7.epos" not in [e for e, _ in entries]  # the oldest dropped off the end


def test_recent_files_round_trip_through_settings():
    from lime_apt.app._settings_common import (
        make_settings,
        read_recent_files,
        write_recent_files,
    )

    _app()
    entries = [("C:/data/a.epos", "C:/data/a.rrng"), ("C:/data/b.epos", "")]
    write_recent_files(make_settings(), entries)
    assert read_recent_files(make_settings()) == entries

    write_recent_files(make_settings(), entries[:1])  # a shorter list replaces, not merges
    assert read_recent_files(make_settings()) == entries[:1]


# -- recent files: menu and reopening ---------------------------------------------------------


def _recent_actions(window):
    return [a for a in window._recent_menu.actions() if not a.isSeparator()]


def _wait_for_recent_checks(window, timeout=10.0):
    """Pump events until no background check is running any more and every entry in the recent
    menu has a result -- a result alone is not enough, since it may be a stale one from an
    earlier check while a re-check of the same entry is still running."""
    import time

    app = _app()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if all(
            key in window._recent_state and not window._recent_checker.is_checking(*key)
            for key in window._recent_actions
        ):
            return
        time.sleep(0.01)
    raise AssertionError("recent-file checks did not finish")


def test_recent_menu_grays_out_missing_files_and_removes_them_on_request(tmp_path):
    from lime_apt.app._settings_common import (
        make_settings,
        read_recent_files,
        write_recent_files,
    )
    from lime_apt.app.main_window import MainWindow

    _app()
    present = tmp_path / "present.epos"
    present.write_bytes(b"")
    missing = tmp_path / "missing.epos"
    write_recent_files(make_settings(), [(str(missing), ""), (str(present), "")])

    window = MainWindow()
    try:
        window._rebuild_recent_menu()
        _wait_for_recent_checks(window)
        by_text = {a.text(): a for a in _recent_actions(window)}
        assert by_text["missing.epos (missing)"].isEnabled() is False
        assert by_text["present.epos"].isEnabled() is True
        remove = by_text["Remove missing entries"]
        assert remove.isEnabled()

        remove.trigger()
        assert read_recent_files(make_settings()) == [(str(present), "")]
        _wait_for_recent_checks(window)
        by_text = {a.text(): a for a in _recent_actions(window)}
        assert "missing.epos (missing)" not in by_text
        assert "present.epos" in by_text
        assert not by_text["Remove missing entries"].isEnabled()
    finally:
        _close_widget(window)


def test_recent_menu_is_empty_placeholder_without_entries():
    from lime_apt.app.main_window import MainWindow

    _app()
    window = MainWindow()
    try:
        actions = _recent_actions(window)
        assert [a.text() for a in actions] == ["No recent files"]
        assert not actions[0].isEnabled()
    finally:
        _close_widget(window)


def test_reopening_a_recent_file_reloads_its_range_file_or_asks_if_it_is_gone(tmp_path, monkeypatch):
    from pathlib import Path

    from lime_apt.app._settings_common import make_settings, write_recent_files
    from lime_apt.app.main_window import MainWindow

    _app()
    epos = tmp_path / "a.epos"
    epos.write_bytes(b"")
    rrng = tmp_path / "a.rrng"
    rrng.write_text("")
    other = tmp_path / "b.epos"
    other.write_bytes(b"")
    write_recent_files(make_settings(), [(str(epos), str(rrng)), (str(other), "")])

    window = MainWindow()
    try:
        loads, asked = [], []
        monkeypatch.setattr(window, "_start_load", lambda e, r: loads.append((e, r)))
        monkeypatch.setattr(window, "_ask_rrng_path", lambda: asked.append(True) or Path("asked.rrng"))
        _wait_for_recent_checks(window)

        window._open_recent(str(epos), str(rrng))
        assert loads == [(epos, rrng)]
        assert asked == []

        window._open_recent(str(other), "")  # last loaded without a range file: ask, as before
        assert asked == [True]
        assert loads[-1] == (other, Path("asked.rrng"))

        rrng.unlink()
        window._rebuild_recent_menu()  # what opening the menu does: re-check in the background
        _wait_for_recent_checks(window)
        window._open_recent(str(epos), str(rrng))
        assert asked == [True, True]
        assert loads[-1] == (epos, Path("asked.rrng"))
    finally:
        _close_widget(window)


def test_recent_menu_never_blocks_on_a_hanging_existence_check(tmp_path, monkeypatch):
    """Regression: the existence check used to run on the GUI thread, once per entry, and on
    an unreachable network path (measured: 2.7 s for an unresolvable UNC server name, 21 s for
    an unanswering IP) froze the window every time the menu opened. With a check that hangs
    until released, the menu must still be built at once with every entry shown and enabled;
    a click must only put a message in the status bar, not load or raise; and once the check
    returns "missing", the entry is grayed out and a click again only gives a message."""
    import threading
    import time

    from lime_apt.app import main_window
    from lime_apt.app._settings_common import make_settings, write_recent_files
    from lime_apt.app.main_window import MainWindow

    _app()
    release = threading.Event()

    def hanging_is_file(path):
        release.wait(timeout=30)
        return False

    monkeypatch.setattr(main_window, "_path_is_file", hanging_is_file)
    # A path of this machine (not a Windows UNC path: `Path("\\\\lab-server\\share\\run.epos").name`
    # is the whole string on Linux, so the entry would not be called "run.epos" there).
    unreachable = str(tmp_path / "lab-server" / "share" / "run.epos")
    write_recent_files(make_settings(), [(unreachable, "")])

    window = MainWindow()
    loads = []
    monkeypatch.setattr(window, "_start_load", lambda e, r: loads.append((e, r)))
    try:
        started = time.monotonic()
        window._rebuild_recent_menu()
        assert time.monotonic() - started < 0.5

        entry = next(a for a in _recent_actions(window) if a.text() == "run.epos")
        assert entry.isEnabled()
        entry.trigger()
        assert loads == []
        assert "Still checking" in window.statusBar().currentMessage()
    finally:
        release.set()

    _wait_for_recent_checks(window)
    entry = next(a for a in _recent_actions(window) if a.text().startswith("run.epos"))
    assert entry.text() == "run.epos (missing)"
    assert not entry.isEnabled()
    try:
        window._open_recent(unreachable, "")  # e.g. a click that raced the graying out
        assert loads == []
        assert "not found" in window.statusBar().currentMessage()
    finally:
        _close_widget(window)


def test_a_successful_load_is_recorded_and_a_failed_one_is_not(tmp_path):
    from lime_apt.app._settings_common import make_settings, read_recent_files
    from lime_apt.app.main_window import MainWindow

    _app()
    window = MainWindow()
    try:
        window._pending_load = (tmp_path / "broken.epos", None)
        window._on_load_failed("boom")
        assert read_recent_files(make_settings()) == []

        rrng = tmp_path / "a.rrng"
        window._pending_load = (tmp_path / "a.epos", rrng)
        _load_synthetic_dataset(window, tmp_path)
        assert read_recent_files(make_settings()) == [(str(tmp_path / "a.epos"), str(rrng))]
    finally:
        _close_widget(window)


def test_open_dialogs_remember_the_last_folder_separately_for_epos_and_rrng(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from lime_apt.app.main_window import MainWindow

    _app()
    epos_dir = tmp_path / "epos_dir"
    rrng_dir = tmp_path / "rrng_dir"
    start_dirs = []

    def fake_dialog(parent, caption, directory, file_filter):
        start_dirs.append(directory)
        folder = epos_dir if "epos" in caption else rrng_dir
        return str(folder / ("x.epos" if "epos" in caption else "x.rrng")), ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(fake_dialog))
    window = MainWindow()
    try:
        monkeypatch.setattr(window, "_start_load", lambda e, r: None)

        window._open_dataset()
        assert start_dirs == ["", ""]  # nothing remembered yet

        window._open_dataset()
        assert start_dirs[2:] == [str(epos_dir), str(rrng_dir)]
    finally:
        _close_widget(window)


# -- window and layout ------------------------------------------------------------------------


def test_window_geometry_and_left_column_width_are_restored(tmp_path):
    """The window lies 120 px below the top of the work area, clear of its title bar: the restore
    moves a window whose title bar would stick out above the work area down below it
    (`fit_window_rect`), and the title bar's height is whatever Windows reports at that moment. At
    30 px below the top the window came back at 31 in phases where new windows got 96 dpi
    (issue #87): there the title bar is 31 px (23 + 4 + 4), on the 192 dpi screen 29."""
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QCloseEvent, QGuiApplication

    from lime_apt.app.main_window import MainWindow

    _app()
    available = QGuiApplication.primaryScreen().availableGeometry()
    rect = QRect(available.x() + 40, available.y() + 120, 900, 600)

    first = MainWindow()
    second = None
    try:
        first.setGeometry(rect)
        first._main_splitter.setSizes([230, 1_000_000])
        _mark_laid_out(first._main_splitter)  # never shown here; see _mark_laid_out
        saved_width = first._main_splitter.sizes()[0]
        first.closeEvent(QCloseEvent())  # what closing the window runs

        second = MainWindow()
        assert second.geometry() == rect, f"frame {second._frame_size().toTuple()}, work area {available.getRect()}"
        assert second._main_splitter.sizes()[0] == saved_width
        assert not second.isMaximized()
    finally:
        _close_widget(first)
        _close_widget(second)


def test_left_column_split_between_dataset_list_and_species_selector_is_restored():
    from PySide6.QtGui import QCloseEvent

    from lime_apt.app.main_window import MainWindow

    _app()
    windows = []
    try:
        untouched = MainWindow()  # nothing saved yet
        windows.append(untouched)
        default = untouched._left_splitter.sizes()
        first = MainWindow()
        windows.append(first)
        minimum = first._left_splitter.widget(1).minimumSizeHint().height()
        first._left_splitter.setSizes([250, minimum + 40])  # both panes above their minimum
        _mark_laid_out(first._left_splitter)
        saved = first._left_splitter.sizes()
        assert saved != default  # otherwise the check below would pass without any restoring
        first.closeEvent(QCloseEvent())

        second = MainWindow()
        windows.append(second)
        assert second._left_splitter.sizes() == saved
    finally:
        for window in windows:
            _close_widget(window)


def test_maximized_state_is_restored():
    from PySide6.QtCore import Qt

    from lime_apt.app._settings_common import WINDOW_MAXIMIZED, make_settings
    from lime_apt.app.main_window import MainWindow

    _app()
    make_settings().setValue(WINDOW_MAXIMIZED, True)
    window = MainWindow()
    try:
        assert window.windowState() & Qt.WindowState.WindowMaximized
    finally:
        _close_widget(window)


def test_a_window_saved_off_every_screen_is_centered_on_the_primary_screen():
    from PySide6.QtCore import QRect
    from PySide6.QtGui import QGuiApplication

    from lime_apt.app._settings_common import WINDOW_GEOMETRY, make_settings
    from lime_apt.app.main_window import MainWindow

    _app()
    screens = [s.availableGeometry() for s in QGuiApplication.screens()]
    far_right = max(s.right() for s in screens) + 5000
    make_settings().setValue(WINDOW_GEOMETRY, QRect(far_right, 100, 800, 500))

    window = MainWindow()
    try:
        primary = QGuiApplication.primaryScreen().availableGeometry()
        assert window.geometry().size().width() == min(800, primary.width())
        assert abs(window.geometry().center().x() - primary.center().x()) <= 1
        assert abs(window.geometry().center().y() - primary.center().y()) <= 1
    finally:
        _close_widget(window)


@pytest.mark.parametrize(
    ("rect", "reachable"),
    [
        ((10, 10, 800, 600), True),  # fully on the screen
        ((1800, 10, 800, 600), True),  # 120 x 600 px on it: enough to grab
        ((1850, 10, 800, 600), False),  # 70 px wide strip: too narrow
        ((1800, 1050, 800, 600), False),  # 120 x 30 px corner: too short
        ((1920, 10, 800, 600), False),  # just right of the screen, touching nothing
        ((5000, 5000, 800, 600), False),  # nowhere near
        ((1860, 10, 50, 40), True),  # a window smaller than 100 x 50, fully on the screen
        ((1900, 10, 50, 40), False),  # the same window, only 20 px of it on the screen
    ],
)
def test_window_is_reachable_needs_a_grabbable_piece_on_one_screen(rect, reachable):
    """At least 100 x 50 px of the window (or all of it, if smaller) must lie on one screen."""
    from PySide6.QtCore import QRect

    from lime_apt.app.main_window import window_is_reachable

    assert window_is_reachable(QRect(*rect), [QRect(0, 0, 1920, 1080)]) is reachable


def test_active_tab_and_view_splitters_are_restored_for_a_newly_loaded_dataset(tmp_path):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QSplitter

    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.multiplicity_view import MultiplicityView

    _app()
    first = second = None
    try:
        first = MainWindow()
        _load_synthetic_dataset(first, tmp_path)
        tabs = first._view_area.currentWidget()
        titles = [tabs.tabText(i) for i in range(tabs.count())]
        tabs.setCurrentIndex(titles.index("Composition"))
        view = next(tabs.widget(i) for i in range(tabs.count()) if isinstance(tabs.widget(i), MultiplicityView))
        splitter = view.findChildren(QSplitter)[0]
        _drag(splitter, [100, 700])  # only a split the user moved is saved (issue #149)
        _mark_laid_out(splitter)
        saved_sizes = splitter.sizes()
        first.closeEvent(QCloseEvent())

        second = MainWindow()
        _load_synthetic_dataset(second, tmp_path, name="b.epos")
        tabs = second._view_area.currentWidget()
        assert tabs.tabText(tabs.currentIndex()) == "Composition"
        view = next(tabs.widget(i) for i in range(tabs.count()) if isinstance(tabs.widget(i), MultiplicityView))
        assert view.findChildren(QSplitter)[0].sizes() == saved_sizes
    finally:
        _close_widget(second)
        _close_widget(first)


def test_a_check_returning_after_the_window_was_deleted_is_silently_dropped(monkeypatch, capfd):
    """Closing the window while a check still waits on an unanswering server, and deleting it
    (C++ object included), must leave the check's later return harmless: no crash, and no
    traceback -- neither from the check thread, nor as an unraisable exception, nor as text on
    stderr -- once it finishes and the event loop runs again."""
    import gc
    import sys
    import threading

    import shiboken6

    from lime_apt.app import main_window
    from lime_apt.app._settings_common import make_settings, write_recent_files
    from lime_apt.app.main_window import MainWindow

    app = _app()
    release = threading.Event()
    returned = threading.Event()

    def hanging_is_file(path):
        release.wait(timeout=30)
        returned.set()
        return False

    monkeypatch.setattr(main_window, "_path_is_file", hanging_is_file)
    thread_errors, unraisable = [], []
    monkeypatch.setattr(threading, "excepthook", thread_errors.append)
    monkeypatch.setattr(sys, "unraisablehook", unraisable.append)
    write_recent_files(make_settings(), [(r"\\lab-server\share\run.epos", "")])

    before = {t for t in threading.enumerate() if t.name == main_window._RECENT_CHECK_THREAD_NAME}
    window = MainWindow()  # starts the (hanging) check for the one recent entry
    checks = [
        t
        for t in threading.enumerate()
        if t.name == main_window._RECENT_CHECK_THREAD_NAME and t not in before
    ]
    assert checks, "no background check was started"

    window.close()
    shiboken6.delete(window)  # the C++ side is gone now, not just scheduled for deletion
    del window
    gc.collect()
    # Let anything still queued from before (e.g. an earlier test's deferred calls) run now,
    # so that what is measured below is only what the returning check itself causes.
    for _ in range(10):
        app.processEvents()
    capfd.readouterr()

    release.set()
    assert returned.wait(timeout=10)
    for thread in checks:
        thread.join(timeout=10)
        assert not thread.is_alive()
    for _ in range(10):
        app.processEvents()

    assert thread_errors == []
    assert unraisable == []
    err = capfd.readouterr().err
    assert "Traceback" not in err
    assert "RuntimeError" not in err


def test_the_3d_pme_view_keeps_a_split_per_display_across_sessions(tmp_path):
    """3D and 2D each come back with the split they were left at (issue #76): the shown one through
    the splitter's state, both through `display_splits`."""
    from PySide6.QtGui import QCloseEvent

    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.pme_volume_view import PmeVolumeView

    def pme_view(window):
        tabs = window._view_area.currentWidget()
        return next(tabs.widget(i) for i in range(tabs.count()) if isinstance(tabs.widget(i), PmeVolumeView))

    _app()
    first = second = None
    try:
        first = MainWindow()
        _load_synthetic_dataset(first, tmp_path)
        view = pme_view(first)
        view._splitter.setSizes([300, 900])
        _mark_laid_out(view._splitter)
        three_d = view.split_sizes()
        view._display_combo.setCurrentIndex(view._display_combo.findData("2d"))
        view._splitter.setSizes([700, 500])
        two_d = view.split_sizes()
        assert two_d != three_d
        first.closeEvent(QCloseEvent())

        second = MainWindow()
        _load_synthetic_dataset(second, tmp_path, name="b.epos")
        view = pme_view(second)
        assert view._display() == "2d" and view.split_sizes() == two_d
        view._display_combo.setCurrentIndex(view._display_combo.findData("3d"))
        assert view.split_sizes() == three_d
    finally:
        _close(second)
        _close(first)


# -- splitter states: validated on restore, saved only once laid out -----------------------------


def _view_splitter_sizes(window, cls):
    from PySide6.QtWidgets import QSplitter

    tabs = window._view_area.currentWidget()
    view = next(tabs.widget(i) for i in range(tabs.count()) if isinstance(tabs.widget(i), cls))
    return view.findChildren(QSplitter)[0].sizes()


def test_saved_splitter_states_with_a_too_narrow_or_placeholder_pane_are_discarded(tmp_path):
    """A saved state in which a pane is narrower than its minimum (the 3D view: 150 px) or holds
    a never-laid-out placeholder size (1,000,000 from setSizes, as found in a real settings
    store) must not be restored; the default split applies instead -- the same sizes a window
    without any saved state gets."""
    from lime_apt.app._settings_common import (
        LEFT_COLUMN_SPLIT,
        make_settings,
        view_splitter_key,
    )
    from lime_apt.app.interface_view import InterfaceView
    from lime_apt.app.main_window import MainWindow
    from lime_apt.app.mass_spectrum_view import MassSpectrumView
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    reference = MainWindow()  # nothing saved yet: default splits
    try:
        _load_synthetic_dataset(reference, tmp_path, name="ref.epos")
        default = {cls: _view_splitter_sizes(reference, cls) for cls in (InterfaceView, PmeVolumeView, MassSpectrumView)}
        default_left = reference._left_splitter.sizes()
    finally:
        _close(reference)

    settings = make_settings()
    settings.setValue(view_splitter_key("InterfaceView", 0), _splitter_state([5, 1200]))
    settings.setValue(view_splitter_key("PmeVolumeView", 0), _splitter_state([0, 1300]))
    settings.setValue(view_splitter_key("MassSpectrumView", 0), _splitter_state([1_000_000, 284]))
    settings.setValue(LEFT_COLUMN_SPLIT, _splitter_state([200, 1_000_000]))

    window = MainWindow()
    try:
        _load_synthetic_dataset(window, tmp_path, name="b.epos")
        for cls, sizes in default.items():
            assert _view_splitter_sizes(window, cls) == sizes, cls.__name__
        assert window._left_splitter.sizes() == default_left
    finally:
        _close(window)


def test_splitters_holding_a_3d_view_cannot_collapse_it():
    """The 3D view can no longer be dragged to zero width (which also ended in a
    ZeroDivisionError in its projection): its splitter's children are not collapsible, and the
    GL view has a minimum width of 150 px."""
    from PySide6.QtWidgets import QSplitter

    from lime_apt.app.interface_view import InterfaceView
    from lime_apt.app.pme_volume_view import PmeVolumeView

    _app()
    for cls in (InterfaceView, PmeVolumeView):
        view = cls()
        try:
            splitter = view.findChildren(QSplitter)[0]
            assert not splitter.childrenCollapsible(), cls.__name__
            assert view._gl_view.minimumWidth() >= 150, cls.__name__
        finally:
            _close(view)


def test_splitters_never_laid_out_are_not_saved(tmp_path):
    """Closing a window whose splitters were never shown at a real size writes no splitter
    state -- neither the view splitters nor the left column -- so placeholder sizes from
    setSizes never reach the settings store."""
    from PySide6.QtGui import QCloseEvent

    from lime_apt.app._settings_common import (
        LEFT_COLUMN_SPLIT,
        LEFT_COLUMN_WIDTH,
        make_settings,
    )
    from lime_apt.app.main_window import MainWindow

    _app()
    window = MainWindow()
    try:
        _load_synthetic_dataset(window, tmp_path)
        window.closeEvent(QCloseEvent())
        keys = make_settings().allKeys()
        assert not [k for k in keys if k.startswith("window/view_splitters")], keys
        assert LEFT_COLUMN_SPLIT not in keys
        assert LEFT_COLUMN_WIDTH not in keys
    finally:
        _close(window)


def _all_view_splitters(window):
    """(view class name, index, splitter) of every splitter of every view of the window's tabs."""
    from PySide6.QtWidgets import QSplitter

    tabs = window._view_area.currentWidget()
    for i in range(tabs.count()):
        view = tabs.widget(i)
        for index, splitter in enumerate(view.findChildren(QSplitter)):
            yield type(view).__name__, index, splitter


def _drag(splitter, sizes):
    """Move the divider as a drag of the handle does: new sizes, and the signal only a user's move sends."""
    splitter.setSizes(sizes)
    splitter.splitterMoved.emit(sizes[0], 1)


def test_a_view_splitter_nobody_moved_is_not_saved(tmp_path):
    """Issue #149 (follow-up): a split the program sized itself (by a table's columns, or from the
    stretch factors) is not saved, so a later start sizes it again; a laid-out splitter alone no longer
    counts, only one the user moved or a restored one (`limeUserSplit`)."""
    from PySide6.QtGui import QCloseEvent

    from lime_apt.app._settings_common import make_settings

    _app()
    from lime_apt.app.main_window import MainWindow

    window = MainWindow()
    try:
        _load_synthetic_dataset(window, tmp_path)
        splitters = list(_all_view_splitters(window))
        assert {"InterfaceView", "SaxeyView"} <= {name for name, _, _ in splitters}
        for _, _, splitter in splitters:
            _mark_laid_out(splitter)
        window.closeEvent(QCloseEvent())
        keys = make_settings().allKeys()
        # (the 3D PME view's split per display is another matter and was not changed)
        assert not [k for k in keys if k.startswith("window/view_splitters") and not k.endswith("/displays")], keys
    finally:
        _close(window)


def test_a_dragged_view_splitter_is_saved_and_restored_as_the_users(tmp_path):
    from PySide6.QtGui import QCloseEvent

    from lime_apt.app._settings_common import make_settings
    from lime_apt.app._splitter_common import is_user_split
    from lime_apt.app.main_window import MainWindow

    _app()
    first = second = None
    try:
        first = MainWindow()
        _load_synthetic_dataset(first, tmp_path)
        by_name = {(name, index): splitter for name, index, splitter in _all_view_splitters(first)}
        moved = by_name[("InterfaceView", 0)]
        quiet = by_name[("MassSpectrumView", 0)]
        total = sum(moved.sizes())
        _drag(moved, [total - 420, 420])
        _mark_laid_out(moved)
        _mark_laid_out(quiet)  # laid out, not moved
        saved = moved.sizes()
        assert is_user_split(moved) and not is_user_split(quiet)
        first.closeEvent(QCloseEvent())
        keys = [k for k in make_settings().allKeys() if k.startswith("window/view_splitters") and not k.endswith("/displays")]
        assert keys == ["window/view_splitters/InterfaceView/0"], keys

        second = MainWindow()
        _load_synthetic_dataset(second, tmp_path, name="b.epos")
        restored = {(name, index): splitter for name, index, splitter in _all_view_splitters(second)}[("InterfaceView", 0)]
        assert restored.sizes() == saved and is_user_split(restored)
    finally:
        _close(second)
        _close(first)


def _old_state_settings():
    """What a store from before issue #149 holds: a state for the Interface and the Saxey view (and the
    Saxey section's split), one of the mass spectrum."""
    from lime_apt.app._settings_common import (
        make_settings,
        view_display_splits_key,
        view_splitter_key,
    )

    settings = make_settings()
    settings.setValue(view_splitter_key("InterfaceView", 0), _splitter_state([700, 330]))
    settings.setValue(view_splitter_key("SaxeyView", 0), _splitter_state([600, 400]))
    settings.setValue(view_display_splits_key("SaxeyView"), '{"expanded_widths": [600, 400]}')
    settings.setValue(view_splitter_key("MassSpectrumView", 0), _splitter_state([700, 330]))
    settings.sync()
    return settings


def test_the_interface_and_saxey_splits_saved_before_issue_149_are_discarded_once(tmp_path):
    from PySide6.QtGui import QCloseEvent

    from lime_apt.app._settings_common import make_settings
    from lime_apt.app._splitter_common import is_user_split
    from lime_apt.app.main_window import MainWindow

    _app()
    _old_state_settings()
    first = second = None
    try:
        first = MainWindow()
        _load_synthetic_dataset(first, tmp_path)
        by_name = {(name, index): splitter for name, index, splitter in _all_view_splitters(first)}
        assert not is_user_split(by_name[("InterfaceView", 0)]) and not is_user_split(by_name[("SaxeyView", 0)])
        assert is_user_split(by_name[("MassSpectrumView", 0)])  # the other views keep theirs
        keys = make_settings().allKeys()
        assert not [k for k in keys if "view_splitters/InterfaceView" in k or "view_splitters/SaxeyView" in k], keys
        assert "window/view_splitters/MassSpectrumView/0" in keys

        # once: a state the Interface view saves from now on is kept
        interface = by_name[("InterfaceView", 0)]
        _drag(interface, [sum(interface.sizes()) - 420, 420])
        _mark_laid_out(interface)
        saved = interface.sizes()
        first.closeEvent(QCloseEvent())
        second = MainWindow()
        _load_synthetic_dataset(second, tmp_path, name="b.epos")
        again = {(name, index): splitter for name, index, splitter in _all_view_splitters(second)}[("InterfaceView", 0)]
        assert again.sizes() == saved and is_user_split(again)
    finally:
        _close(second)
        _close(first)


def test_a_splitter_counts_as_laid_out_once_shown_at_a_real_size():
    from PySide6.QtWidgets import QMainWindow, QSplitter, QWidget

    from lime_apt.app._splitter_common import track_layout, was_laid_out

    app = _app()
    host = QMainWindow()
    try:
        splitter = QSplitter()
        splitter.addWidget(QWidget())
        splitter.addWidget(QWidget())
        track_layout(splitter)
        host.setCentralWidget(splitter)
        assert not was_laid_out(splitter)
        host.resize(400, 300)
        host.show()
        for _ in range(10):
            app.processEvents()
        assert was_laid_out(splitter)
    finally:
        _close(host)


def _close(widget):
    """Delete a widget through Qt once its workers are done, and collect its garbage in the main
    thread (`_close_widget` in tests/test_app.py)."""
    _close_widget(widget)
