"""The plot theme follows the color scheme of the application, i.e. of Windows (issue #128).

Before, the plots were dark at every start, whatever the scheme of the windows around them, until
"View → Light plot background" was checked. Now the program starts with the plot theme of the scheme
(`MainWindow.follow_color_scheme`, called by `main()`), and switches with it while it runs; the menu
entry stays and overrides the scheme until the scheme changes the next time.
"""

from __future__ import annotations

import inspect
import os
import sys

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import Qt
from test_app import _close_widget
from test_plot_export_views import _app

from lime_apt.app import _plot_common
from lime_apt.app._plot_common import DARK, LIGHT


def _pump(app):
    for _ in range(4):
        app.processEvents()


def _scheme(app, scheme) -> None:
    """Ask for `scheme` as the system's; skipped where the platform does not switch it from a
    program (issue #129: Linux without a platform theme, or with the desktop portal's, keeps the
    desktop's). Never on Windows."""
    app.styleHints().setColorScheme(scheme)
    _pump(app)
    if app.styleHints().colorScheme() != scheme and sys.platform != "win32":
        theme = os.environ.get("QT_QPA_PLATFORMTHEME") or "none"
        pytest.skip(f"the platform ({app.platformName()}, theme {theme}) does not switch to {scheme.name} from a program")


def _check(body, *args) -> None:
    """Run `body(app, window, *args)` with a main window, and set everything back afterwards: the
    window deleted in the test itself (a fixture's value outlives the leftover guard's look), the
    scheme the system's again, the plot theme the one before."""
    from lime_apt.app.main_window import MainWindow

    app = _app()
    before = _plot_common.get_theme()
    window = MainWindow()
    try:
        body(app, window, *args)
    finally:
        _close_widget(window)
        del window
        app.styleHints().unsetColorScheme()
        _pump(app)
        _plot_common.set_theme(before)


@pytest.mark.parametrize(("scheme", "theme"), [(Qt.ColorScheme.Light, LIGHT), (Qt.ColorScheme.Dark, DARK)])
def test_at_start_the_plot_theme_is_that_of_the_scheme(scheme, theme):
    _check(_at_start, scheme, theme)


def _at_start(app, main_window, scheme, theme):
    _scheme(app, scheme)
    _plot_common.set_theme(DARK if theme == LIGHT else LIGHT)  # the other one before: no accident
    main_window.follow_color_scheme()
    assert _plot_common.get_theme() == theme
    assert main_window._light_theme_action.isChecked() == (theme == LIGHT)


def test_the_plot_theme_follows_a_change_of_the_scheme_while_the_program_runs():
    _check(_follows)


def _follows(app, main_window):
    _scheme(app, Qt.ColorScheme.Dark)
    main_window.follow_color_scheme()
    assert _plot_common.get_theme() == DARK
    _scheme(app, Qt.ColorScheme.Light)
    assert _plot_common.get_theme() == LIGHT and main_window._light_theme_action.isChecked()
    _scheme(app, Qt.ColorScheme.Dark)
    assert _plot_common.get_theme() == DARK and not main_window._light_theme_action.isChecked()


def test_the_menu_entry_overrides_the_scheme_until_the_scheme_changes():
    _check(_overrides)


def _overrides(app, main_window):
    _scheme(app, Qt.ColorScheme.Dark)
    main_window.follow_color_scheme()
    main_window._light_theme_action.trigger()  # the user: light plots on a dark scheme
    assert _plot_common.get_theme() == LIGHT
    _pump(app)
    assert _plot_common.get_theme() == LIGHT  # nothing sets it back by itself
    _scheme(app, Qt.ColorScheme.Light)
    _scheme(app, Qt.ColorScheme.Dark)
    assert _plot_common.get_theme() == DARK  # the next change of the scheme counts again


def test_main_lets_the_window_follow_the_scheme():
    from lime_apt.app import main

    source = inspect.getsource(main.main)
    assert "window.follow_color_scheme()" in source
    assert source.index("gui.MainWindow()") < source.index("window.follow_color_scheme()") < source.index("window.show()")
