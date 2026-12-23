"""The trigger and the window of the small game in the About dialog (logic: `test_about_extras.py`).

Clicks are sent to the dialog's `QWindow` at the widget's position, so Qt picks the receiver as for the
user's mouse (`childAt` says what lies there, not `QApplication.widgetAt`: `QApplication.widgetAt` asks the window system first and can answer `None`).
"""

from __future__ import annotations

import numpy as np
import pytest
from test_about import _open_about
from test_app import _close_widget

pytest.importorskip("PySide6")

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from lime_apt.app import _about
from lime_apt.app import _about_extras as game
from lime_apt.app._about_extras_window import CELL, ExtrasWindow


def _app():
    return QApplication.instance() or QApplication([])


def _click(top: QWidget, widget: QWidget, button=Qt.MouseButton.LeftButton, local=None) -> None:
    """Press and release on `widget` (at `local`, default its centre) through `top`'s QWindow."""
    point = widget.mapTo(top, widget.rect().center() if local is None else local)
    assert top.childAt(point) is widget, (type(top.childAt(point)).__name__, type(widget).__name__)
    QTest.mouseClick(top.windowHandle(), button, Qt.KeyboardModifier.NoModifier, point)
    QApplication.processEvents()


def _games() -> list[ExtrasWindow]:
    return [w for w in QApplication.topLevelWidgets() if isinstance(w, ExtrasWindow)]


def _close_game(window: ExtrasWindow) -> None:
    window.close()
    QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
    QApplication.processEvents()


def _logo(dialog) -> QLabel:
    return dialog.findChild(QLabel, "about_logo")


def test_seven_quick_clicks_on_the_logo_open_a_window_of_its_own_and_it_closes_cleanly():
    from lime_apt.app.main_window import MainWindow

    _app()
    main = MainWindow()
    try:
        dialog = _open_about(main)
        assert not _games()
        for _ in range(6):
            _click(dialog, _logo(dialog))
        assert not _games()  # six are not enough
        _click(dialog, _logo(dialog))
        (game_window,) = _games()
        assert game_window.isWindow() and game_window.isVisible()
        assert game_window is not dialog and not game_window.isModal()
        assert dialog.isVisible()  # the dialog stays; the game does not block it
        _close_game(game_window)
        assert not _games()
        _close_widget(dialog)
    finally:
        _close_widget(main)


def test_a_pause_over_two_seconds_starts_the_count_again(monkeypatch):
    from lime_apt.app.main_window import MainWindow

    now = [100.0]
    monkeypatch.setattr(_about, "_clock", lambda: now[0])
    _app()
    main = MainWindow()
    try:
        dialog = _open_about(main)
        for _ in range(6):
            now[0] += 0.4
            _click(dialog, _logo(dialog))
        now[0] += 2.5
        _click(dialog, _logo(dialog))  # the seventh, but too late: the first of a new run
        assert not _games()
        for _ in range(5):
            now[0] += 0.4
            _click(dialog, _logo(dialog))
        assert not _games()
        now[0] += 0.4
        _click(dialog, _logo(dialog))
        (game_window,) = _games()
        _close_game(game_window)
        _close_widget(dialog)
    finally:
        _close_widget(main)


def test_a_second_run_of_clicks_raises_the_open_window_instead_of_opening_another():
    from lime_apt.app.main_window import MainWindow

    _app()
    main = MainWindow()
    try:
        dialog = _open_about(main)
        for _ in range(14):
            _click(dialog, _logo(dialog))
        assert len(_games()) == 1
        _close_game(_games()[0])
        _close_widget(dialog)
    finally:
        _close_widget(main)


def test_closing_the_main_window_closes_the_game_window():
    from lime_apt.app.main_window import MainWindow

    _app()
    main = MainWindow()
    try:
        dialog = _open_about(main)
        for _ in range(7):
            _click(dialog, _logo(dialog))
        assert len(_games()) == 1
        _close_widget(dialog)
        assert len(_games()) == 1  # closing the About dialog leaves the game
    finally:
        _close_widget(main)
    assert not _games()


def _fixed_board() -> game.Board:
    mask = np.zeros((game.DEFAULT_ROWS, game.DEFAULT_COLUMNS), dtype=bool)
    mask[0, 0] = mask[0, 2] = True
    return game.Board.from_mines(mask)


def test_the_key_e_switches_between_numbers_and_elements():
    _app()
    window = ExtrasWindow(rng=np.random.default_rng(0))
    try:
        window.show()
        window.board = _fixed_board()
        window.board.reveal(8, 8)  # flood fill: opens everything but the cells beside the limes
        window.board_changed()
        assert window.elements is False  # numbers are the default
        numbers = window._field.grab().toImage()
        QTest.keyClick(window, Qt.Key.Key_E)
        assert window.elements is True
        elements = window._field.grab().toImage()
        assert numbers != elements  # the numbers 1 and 2 are drawn as H and He
        QTest.keyClick(window, Qt.Key.Key_E)
        assert window.elements is False
        assert window._field.grab().toImage() == numbers
    finally:
        _close_widget(window)


def test_the_pme_shows_only_when_the_game_is_over():
    _app()
    window = ExtrasWindow(rng=np.random.default_rng(0))
    try:
        window.show()
        window.board = _fixed_board()
        window.board_changed()
        result = window.findChild(QLabel, "about_extras_result")
        field = window._field

        def cell(r, c):
            return QPoint(c * CELL + CELL // 2, r * CELL + CELL // 2)

        _click(window, field, local=cell(8, 8))  # flood fill, game goes on
        assert window.board.state == game.PLAYING and result.text() == ""
        _click(window, field, Qt.MouseButton.RightButton, cell(0, 0))  # a flag
        assert window.board.flags[0, 0] and result.text() == ""
        assert "PME" not in "".join(label.text() for label in window.findChildren(QLabel))
        _click(window, field, local=cell(0, 2))  # a lime
        assert window.board.state == game.LOST
        assert "PME" in result.text() and f"{window.board.pme_percent():.1f} %" in result.text()
    finally:
        _close_widget(window)


def test_the_game_changes_no_settings():
    _app()
    before = QSettings().allKeys()
    window = ExtrasWindow(rng=np.random.default_rng(1))
    try:
        window.show()
        _click(window, window._field, local=window._field.rect().center())
        QTest.keyClick(window, Qt.Key.Key_E)
    finally:
        _close_widget(window)
    assert QSettings().allKeys() == before
