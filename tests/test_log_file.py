"""LIME's log file (`lime_apt.app._log_file`): a rotating file in the app's data folder, unhandled
exceptions included, "Open log folder" in the Help menu. `conftest._isolate_log_file` redirects
the folder to each test's own `tmp_path`, so no test touches the user's real log."""

from __future__ import annotations

import logging
import sys

import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def configured(monkeypatch):
    """`configure_logging()` for one test; the root logger and `sys.excepthook` are set back."""
    from lime_apt.app import _log_file

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    path = _log_file.configure_logging()
    yield path
    for handler in root.handlers:
        if handler not in handlers:
            root.removeHandler(handler)
            handler.close()
    root.setLevel(level)


def test_the_log_folder_is_this_tests_own_not_the_users(tmp_path):
    from PySide6.QtCore import QStandardPaths

    from lime_apt.app import _log_file

    assert _log_file.log_directory() == tmp_path / "logs"
    real = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    assert not str(_log_file.log_directory()).startswith(real)


def test_warnings_go_to_the_log_file(configured):
    logging.getLogger("lime_apt.app._view_settings").warning("view settings: ignored something")
    text = configured.read_text(encoding="utf-8")
    assert "WARNING lime_apt.app._view_settings: view settings: ignored something" in text


def test_the_log_rotates_with_five_generations_of_bounded_size(configured, monkeypatch):
    from lime_apt.app import _log_file

    monkeypatch.setattr(_log_file, "MAX_BYTES", 2000)
    path = _log_file.configure_logging()  # again, with small files
    for i in range(500):
        logging.getLogger("lime_apt").info("line %d %s", i, "x" * 40)
    files = sorted(p.name for p in path.parent.iterdir())
    assert files == ["lime-apt.log", "lime-apt.log.1", "lime-apt.log.2", "lime-apt.log.3", "lime-apt.log.4"]
    assert all((path.parent / name).stat().st_size <= 2000 for name in files)
    assert "line 499" in path.read_text(encoding="utf-8")
    # a second configuration replaces the file handler, it does not add one
    assert sum(isinstance(h, _log_file._LimeHandler) for h in logging.getLogger().handlers) == 1


def test_an_unhandled_exception_is_logged_with_its_traceback(configured):
    try:
        raise RuntimeError("boom in the main thread")
    except RuntimeError:
        sys.excepthook(*sys.exc_info())
    text = configured.read_text(encoding="utf-8")
    assert "CRITICAL lime_apt: Unhandled exception" in text
    assert "RuntimeError: boom in the main thread" in text and "Traceback" in text


def test_an_exception_in_a_qt_slot_is_logged(configured):
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])

    class Sender(QObject):
        fired = Signal()

    class Receiver(QObject):
        def slot(self):
            raise ValueError("boom in a slot")

    sender, receiver = Sender(), Receiver()
    sender.fired.connect(receiver.slot)
    sender.fired.emit()
    assert "ValueError: boom in a slot" in configured.read_text(encoding="utf-8")


def test_open_log_folder_in_the_help_menu_opens_the_log_folder(tmp_path, monkeypatch):
    from PySide6.QtGui import QDesktopServices
    from test_app import _close_widget

    from lime_apt.app.main_window import MainWindow

    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", staticmethod(lambda url: opened.append(url.toLocalFile()) or True))
    window = MainWindow()
    try:
        help_menu = next(a.menu() for a in window.menuBar().actions() if a.text() == "&Help")
        action = next(a for a in help_menu.actions() if a.text() == "Open &log folder")
        assert action.toolTip()
        action.trigger()
        assert [p.replace("\\", "/") for p in opened] == [str(tmp_path / "logs").replace("\\", "/")]
        assert (tmp_path / "logs").is_dir()
    finally:
        _close_widget(window)


def test_the_level_can_be_set_from_the_environment(monkeypatch):
    from lime_apt.app import _log_file

    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    try:
        monkeypatch.setenv(_log_file.LEVEL_VARIABLE, "debug")
        _log_file.configure_logging()
        assert root.level == logging.DEBUG
        monkeypatch.setenv(_log_file.LEVEL_VARIABLE, "nonsense")
        _log_file.configure_logging()
        assert root.level == logging.INFO  # an unknown name leaves the default
    finally:
        for handler in root.handlers:
            if handler not in handlers:
                root.removeHandler(handler)
                handler.close()
        root.setLevel(level)
