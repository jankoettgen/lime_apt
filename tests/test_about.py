"""The version in the app (issue #59): the window title and Help -> "About LIME".

The expected values are taken here from the same sources the issue names, not from the code under
test's own helpers where avoidable: the package version from `importlib.metadata`, the versions of
Python, Qt, PySide6, pyqtgraph and numpy from the libraries, the log file from the log folder the
tests redirect (`conftest._isolate_log_file`).

The clipboard test needs the Windows clipboard, which another process can hold open for minutes
(seen on 2026-10-20: every `OpenClipboard` failed, also PowerShell's `Set-Clipboard`). The fixture
`windows_clipboard` checks that first, without Qt (`OpenClipboard`/`CloseClipboard` through ctypes,
several attempts over 2 s), and skips the test if the clipboard stays locked. If it is accessible, the test
runs and a failure stays a failure.
"""

from __future__ import annotations

import sys
import time

import pytest
from test_app import _close_widget

pytest.importorskip("PySide6")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


CLIPBOARD_LOCKED = "Windows clipboard is locked by another process"


def _try_open_clipboard() -> bool:
    """One attempt to open the Windows clipboard (and close it again at once), not through Qt."""
    import ctypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    if not user32.OpenClipboard(None):
        return False
    user32.CloseClipboard()
    return True


def _clipboard_accessible(attempts: int = 21, pause_s: float = 0.1) -> bool:
    """Whether the clipboard can be opened, in a few attempts (another process may hold it for a
    moment: 21 attempts with 0.1 s between them, 2 s in all, then give up).
    Always true off Windows, where this lock does not occur."""
    if sys.platform != "win32":
        return True
    for attempt in range(attempts):
        if _try_open_clipboard():
            return True
        if attempt < attempts - 1:
            time.sleep(pause_s)
    return False


def _require_clipboard(**kwargs) -> None:
    if not _clipboard_accessible(**kwargs):
        pytest.skip(CLIPBOARD_LOCKED)


@pytest.fixture
def windows_clipboard():
    """Skips the test if another process keeps the Windows clipboard locked."""
    _require_clipboard()


def _expected_items() -> dict[str, str]:
    import platform
    from importlib import metadata

    import numpy
    import pyqtgraph
    import PySide6
    from PySide6.QtCore import qVersion

    from lime_apt.app import _log_file
    from lime_apt.app._plot_export import lime_commit

    return {
        "LIME": metadata.version("lime-apt"),
        "Commit": lime_commit(),
        "Python": platform.python_version(),
        "Qt": qVersion(),
        "PySide6": PySide6.__version__,
        "pyqtgraph": pyqtgraph.__version__,
        "numpy": numpy.__version__,
        "Log file": str(_log_file.log_directory() / _log_file.LOG_FILE_NAME),
    }


def _about_action(window):
    help_menu = next(a.menu() for a in window.menuBar().actions() if a.text().replace("&", "") == "Help")
    return next(a for a in help_menu.actions() if a.text().replace("&", "") == "About LIME")


def _open_about(window):
    """Trigger Help -> About LIME and return the dialog it shows (without blocking)."""
    from PySide6.QtWidgets import QApplication, QDialog

    app = QApplication.instance()
    _about_action(window).trigger()
    app.processEvents()
    dialogs = [w for w in app.topLevelWidgets() if isinstance(w, QDialog) and w.isVisible()]
    assert len(dialogs) == 1, dialogs
    return dialogs[0]


def test_the_window_title_has_the_package_version():
    from importlib import metadata

    from lime_apt.app.main_window import MainWindow

    _app()
    window = MainWindow()
    try:
        assert window.windowTitle() == f"LIME {metadata.version('lime-apt')}"
    finally:
        _close_widget(window)


def test_about_shows_every_item_and_copies_them_to_the_clipboard(windows_clipboard):
    _check_about_copies_to_clipboard()


def _check_about_copies_to_clipboard() -> None:
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton

    from lime_apt.app.main_window import MainWindow

    app = _app()
    window = MainWindow()
    try:
        dialog = _open_about(window)
        shown = "\n".join(label.text() for label in dialog.findChildren(QLabel))
        expected = _expected_items()
        for name, value in expected.items():
            assert name in shown and value in shown, f"{name}: {value!r} not shown"
        assert "AtomProbeLab" in shown and "EPOSA" in shown and "GPL-3.0-or-later" in shown
        for part in ("RWTH Aachen University, I. Institute of Physics (IA)", "Jan Köttgen", "Jens Keutgen", "Andrew J. London"):
            assert part in shown, part

        app.clipboard().clear()
        copy = next(b for b in dialog.findChildren(QPushButton) if b.text().replace("&", "") == "Copy to clipboard")
        copy.click()
        copied = app.clipboard().text()
        for name, value in expected.items():
            assert f"{name}: {value}" in copied, f"{name} not in the clipboard"
        assert "AtomProbeLab" in copied and "EPOSA" in copied
        assert QApplication.instance() is app
    finally:
        _close_widget(window)


def test_about_shows_the_logo_large_and_sharp_with_its_attribution_and_a_clickable_license_link():
    """Issue #144: the logo is shown larger than an icon, from the 500 px source (at least two device
    pixels per logical one on a HiDPI screen), with "Logo: Elias Hildebrand, CC BY 4.0"
    below it and "CC BY 4.0" a link to the license. Scaling the logo is no adaptation under CC BY 4.0,
    so it is not called "adapted"."""
    from PySide6.QtWidgets import QLabel

    from lime_apt.app._about import LOGO_CREDIT, LOGO_LICENSE_URL, about_text
    from lime_apt.app.main_window import MainWindow

    assert LOGO_LICENSE_URL == "https://creativecommons.org/licenses/by/4.0/"
    assert LOGO_CREDIT == "Logo: Elias Hildebrand, CC BY 4.0"
    _app()
    window = MainWindow()
    try:
        dialog = _open_about(window)
        logo = dialog.findChild(QLabel, "about_logo")
        assert logo is not None
        assert logo.width() >= 128 and logo.height() >= 128, logo.size()
        assert logo.source.width() >= 2 * logo.width(), (logo.source.width(), logo.width())
        image = logo.grab().toImage()
        assert any(image.pixelColor(x, y).alpha() for x in range(0, image.width(), 8) for y in range(0, image.height(), 8))

        credit = dialog.findChild(QLabel, "about_logo_credit")
        assert credit is not None and credit.isVisible()
        assert credit.openExternalLinks()
        assert f'<a href="{LOGO_LICENSE_URL}">CC BY 4.0</a>' in credit.text()
        plain = credit.text().replace(f'<a href="{LOGO_LICENSE_URL}">CC BY 4.0</a>', "CC BY 4.0")
        assert plain.startswith(LOGO_CREDIT), plain
        assert "GPL" in plain  # the logo is licensed separately from the GPL code
        # below the logo, not beside it or above
        assert credit.mapTo(dialog, credit.rect().topLeft()).y() >= logo.mapTo(dialog, logo.rect().bottomLeft()).y()
        assert LOGO_CREDIT in about_text()
        assert "adapted" not in plain and "adapted" not in about_text()
    finally:
        _close_widget(window)


def test_about_closes_cleanly_and_can_be_opened_again():
    """Closed with its button the dialog is deleted (the leftover guard in conftest.py would
    report a hidden dialog left behind); opened again it is a new one, not a second window."""
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox

    from lime_apt.app.main_window import MainWindow

    app = _app()
    window = MainWindow()
    try:
        for _ in range(2):
            dialog = _open_about(window)
            box = dialog.findChild(QDialogButtonBox)
            box.button(QDialogButtonBox.StandardButton.Close).click()
            QCoreApplication.sendPostedEvents(dialog, QEvent.Type.DeferredDelete)
            app.processEvents()
            assert not [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog)]
    finally:
        _close_widget(window)


def test_a_locked_clipboard_skips_the_clipboard_test(monkeypatch):
    """Counter-check of the fixture: with the clipboard simulated as locked (every attempt to
    open it fails) the test is skipped, with the reason, after all attempts."""
    import test_about

    attempts = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(test_about, "_try_open_clipboard", lambda: attempts.append(1) or False)
    with pytest.raises(pytest.skip.Exception, match=CLIPBOARD_LOCKED):
        _require_clipboard(attempts=3, pause_s=0.0)
    assert len(attempts) == 3


def test_a_clipboard_free_after_a_failed_attempt_is_accessible(monkeypatch):
    import test_about

    results = iter([False, True])
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(test_about, "_try_open_clipboard", lambda: next(results))
    assert _clipboard_accessible(attempts=3, pause_s=0.0)


def test_with_a_free_clipboard_broken_copying_still_fails(windows_clipboard, monkeypatch):
    """Counter-check: the fixture only skips for a locked clipboard. With the clipboard free and
    "Copy to clipboard" copying nothing, the check fails."""
    from lime_apt.app import _about

    monkeypatch.setattr(_about, "about_text", lambda: "")
    with pytest.raises(AssertionError, match="not in the clipboard"):
        _check_about_copies_to_clipboard()


def test_a_clipboard_that_stays_locked_is_tried_for_two_seconds_and_not_longer(monkeypatch):
    """The default budget: a locked clipboard is tried for 2 s in all (pauses summed), once per
    attempt, and then given up -- no endless retry."""
    import test_about

    sleeps, attempts = [], []
    monkeypatch.setattr(test_about, "_try_open_clipboard", lambda: attempts.append(1) or False)
    monkeypatch.setattr(test_about.time, "sleep", sleeps.append)
    monkeypatch.setattr(test_about.sys, "platform", "win32")
    assert not _clipboard_accessible()
    assert sum(sleeps) == pytest.approx(2.0)
    assert len(attempts) == 21
