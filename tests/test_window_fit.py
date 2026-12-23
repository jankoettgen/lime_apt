"""The restored window geometry is cut to the screen (issue #50 follow-up).

Qt cannot set a window geometry larger than the screen's available area and warns
("QWindowsWindow::setGeometry: Unable to set geometry ...") at every start.
"""

from __future__ import annotations

import pytest
from test_app import _close_widget

pytest.importorskip("PySide6")


@pytest.mark.parametrize(
    ("saved", "screens", "expected"),
    [
        # reachable but taller than the screen: height bounded, moved up into it
        ((100, 40, 1100, 1000), [(0, 0, 1472, 850)], (100, 0, 1100, 850)),
        # wider and taller than the screen
        ((0, 0, 2000, 1200), [(0, 0, 1472, 850)], (0, 0, 1472, 850)),
        # fits: untouched
        ((100, 40, 1100, 700), [(0, 0, 1472, 850)], (100, 40, 1100, 700)),
        # on the second screen, bounded by that screen and not by the first
        (
            (1500, 10, 1000, 900),
            [(0, 0, 1472, 850), (1472, 0, 1920, 1080)],
            (1500, 10, 1000, 900),
        ),
        # off every screen: bounded and centered on the primary screen
        ((9000, 100, 1100, 1000), [(0, 0, 1472, 850)], (186, 0, 1100, 850)),
    ],
)
def test_fit_window_rect_keeps_the_window_on_its_screen(saved, screens, expected):
    from PySide6.QtCore import QRect

    from lime_apt.app.main_window import fit_window_rect

    rects = [QRect(*s) for s in screens]
    fitted = fit_window_rect(QRect(*saved), rects, rects[0])
    assert fitted.getRect() == expected


def test_a_saved_window_taller_than_the_screen_is_cut_to_the_screen(monkeypatch):
    """Through the real restore, on a simulated 1472 x 850 screen: the saved 1100 x 1000 window
    comes back no taller than the screen (the existing off-screen test only looked at the width)."""
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import main_window
    from lime_apt.app._settings_common import WINDOW_GEOMETRY, make_settings
    from lime_apt.app.main_window import MainWindow

    QApplication.instance() or QApplication([])
    small = QRect(0, 0, 1472, 850)
    monkeypatch.setattr(main_window, "_screen_rects", lambda: ([small], small))
    make_settings().setValue(WINDOW_GEOMETRY, QRect(100, 40, 1100, 1000))
    window = MainWindow()
    try:
        assert window.geometry().height() <= small.height()
        assert window.geometry().width() <= small.width()
        assert small.contains(window.geometry().topLeft())
    finally:
        _close_widget(window)


def test_the_default_size_is_cut_to_a_small_screen(monkeypatch):
    from PySide6.QtCore import QRect
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import main_window
    from lime_apt.app.main_window import MainWindow

    QApplication.instance() or QApplication([])
    small = QRect(0, 0, 900, 600)
    monkeypatch.setattr(main_window, "_screen_rects", lambda: ([small], small))
    window = MainWindow()
    try:
        assert window.geometry().width() <= 900
        assert window.geometry().height() <= 600
    finally:
        _close_widget(window)


def test_fit_window_rect_leaves_room_for_the_frame():
    """The rectangle is the client area: the title bar and borders (13 x 35 here) come out of the
    available area, and the client is moved down below the screen's top edge."""
    from PySide6.QtCore import QRect, QSize

    from lime_apt.app.main_window import fit_window_rect

    screen = QRect(0, 0, 1472, 850)
    fitted = fit_window_rect(QRect(0, 0, 2000, 1200), [screen], screen, QSize(13, 35))
    assert fitted.size() == QSize(1472 - 13, 850 - 35)
    assert fitted.top() == 35 and fitted.left() == 6  # 13 // 2 on the left
    assert fitted.bottom() <= screen.bottom() and fitted.right() <= screen.right()
