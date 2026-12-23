"""LIME's selection and accent colour is the brand green, not the accent colour of Windows (issue #92):
set once in the application palette (`_palette.BrandPalette`), light and dark, following the system's
switch between the two, with text that reads on it.

Each measurement of a widget has its counter-probe in the same test: with a foreign accent colour in
the palette and LIME's palette not installed, the widget shows that foreign colour -- so a measurement
that finds none of it with the palette installed is not just blind.
"""

from __future__ import annotations

import os
import sys

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QListWidget,
    QSlider,
    QTextEdit,
)
from test_app import _close_widget

from lime_apt.app import _brand, _palette

FOREIGN = QColor(230, 120, 20)  # an accent colour the user could have chosen in Windows
H, A, HT = QPalette.ColorRole.Highlight, QPalette.ColorRole.Accent, QPalette.ColorRole.HighlightedText


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _foreign_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(H, FOREIGN)
    palette.setColor(A, FOREIGN)
    return palette


def _pump():
    for _ in range(4):
        _app().processEvents()


def _scheme(scheme: Qt.ColorScheme) -> None:
    """Ask for `scheme` as the system's. Where the platform does not switch it from a program, the
    test is skipped -- seen at the window colour, not only at the hint (issue #129: Linux without a
    platform theme, and with the desktop portal's, keeps the desktop's scheme). Never on Windows,
    where it switches and the tests ran from the start."""
    app = _app()
    app.styleHints().setColorScheme(scheme)
    _pump()
    dark = app.palette().color(QPalette.ColorRole.Window).lightness() < 128
    if dark != (scheme == Qt.ColorScheme.Dark) and sys.platform != "win32":
        theme = os.environ.get("QT_QPA_PLATFORMTHEME") or "none"
        pytest.skip(f"the platform ({app.platformName()}, theme {theme}) does not switch to {scheme.name} from a program")


@pytest.fixture
def system():
    """The application as the system leaves it, with a foreign accent colour chosen; everything set
    back (palette and colour scheme) afterwards."""
    app = _app()
    installed = []
    app.setPalette(_foreign_palette())
    _pump()

    class Handle:
        def install(self):
            installed.append(_palette.install_brand_palette(app))
            _pump()
            return installed[-1]

    try:
        yield Handle()
    finally:
        for brand in installed:
            brand.close()
        app.setPalette(QPalette())
        app.styleHints().unsetColorScheme()
        _pump()


SCHEMES = [(Qt.ColorScheme.Light, True), (Qt.ColorScheme.Dark, False)]
IDS = ["light", "dark"]


def _rgb(color: QColor) -> tuple[int, int, int]:
    return color.red(), color.green(), color.blue()


def _count_near(widget, color: QColor, tolerance: int = 24) -> int:
    """How many pixels of the picture of `widget` are close to `color`."""
    image = widget.grab().toImage()
    want = _rgb(color)
    count = 0
    for x in range(image.width()):
        for y in range(image.height()):
            got = _rgb(image.pixelColor(x, y))
            if sum(abs(a - b) for a, b in zip(got, want, strict=True)) <= tolerance:
                count += 1
    return count


# --- the palette ---------------------------------------------------------------------------------


@pytest.mark.parametrize(("scheme", "light"), SCHEMES, ids=IDS)
def test_the_selection_and_accent_colour_is_the_brand_green_whatever_accent_the_system_has(system, scheme, light):
    _scheme(scheme)
    assert _app().palette().color(H) == FOREIGN  # counter-probe: before, the foreign accent is what shows
    system.install()
    palette = _app().palette()
    green = QColor(*_brand.brand_green(light_background=light))
    assert palette.color(H) == green and palette.color(A) == green
    assert palette.color(H) != FOREIGN and palette.color(A) != FOREIGN
    assert _rgb(green) == (_brand.LOGO_GREEN_DARK if light else _brand.LOGO_GREEN)


def test_only_these_roles_are_set_so_the_rest_still_follows_the_system(system):
    system.install()
    _scheme(Qt.ColorScheme.Light)
    window_light = _app().palette().color(QPalette.ColorRole.Window).lightness()
    _scheme(Qt.ColorScheme.Dark)
    window_dark = _app().palette().color(QPalette.ColorRole.Window).lightness()
    assert window_light > 200 and window_dark < 60  # the window colour changed with the scheme


def test_the_green_follows_the_switch_between_light_and_dark_while_running(system):
    system.install()
    seen = []
    for scheme in (Qt.ColorScheme.Dark, Qt.ColorScheme.Light, Qt.ColorScheme.Dark, Qt.ColorScheme.Light):
        _scheme(scheme)
        seen.append(_rgb(_app().palette().color(H)))
    assert seen == [_brand.LOGO_GREEN, _brand.LOGO_GREEN_DARK, _brand.LOGO_GREEN, _brand.LOGO_GREEN_DARK]


@pytest.mark.parametrize(("scheme", "light"), SCHEMES, ids=IDS)
def test_the_text_on_a_selection_reads_with_at_least_4_5_to_1(system, scheme, light):
    _scheme(scheme)
    system.install()
    palette = _app().palette()
    green, text = _rgb(palette.color(H)), _rgb(palette.color(HT))
    assert _brand.contrast_ratio(text, green) >= 4.5, (green, text)
    other = (255, 255, 255) if text == (0, 0, 0) else (0, 0, 0)
    assert _brand.contrast_ratio(text, green) >= _brand.contrast_ratio(other, green)  # the better of the two


def test_closing_gives_the_systems_colours_back(system):
    brand = system.install()
    brand.close()
    _pump()
    assert _app().palette().color(H) != QColor(*_brand.LOGO_GREEN)
    assert _app().palette().color(H) != QColor(*_brand.LOGO_GREEN_DARK)
    brand.close()  # a second close does nothing


def _contrast_theme(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(_palette, "high_contrast_active", lambda: on)


def _palette_change() -> None:
    """What Qt sends the application when the system's palette changes (a contrast theme switched)."""
    _app().sendEvent(_app(), QEvent(QEvent.Type.ApplicationPaletteChange))
    _pump()


@pytest.mark.parametrize(("scheme", "light"), SCHEMES, ids=IDS)
def test_in_a_contrast_theme_the_palette_keeps_the_systems_colours(system, monkeypatch, scheme, light):
    _scheme(scheme)
    _contrast_theme(monkeypatch, False)  # counter-probe: the same set-up without the theme turns green
    first = system.install()
    assert _app().palette().color(H) == QColor(*_brand.brand_green(light_background=light))
    first.close()
    app = _app()
    app.setPalette(_foreign_palette())
    _contrast_theme(monkeypatch, True)
    system.install()
    assert app.palette().color(H) == FOREIGN and app.palette().color(A) == FOREIGN


def test_switching_a_contrast_theme_on_and_off_while_running_is_followed(system, monkeypatch):
    _contrast_theme(monkeypatch, False)
    system.install()
    green = _app().palette().color(H)
    assert green != FOREIGN
    _contrast_theme(monkeypatch, True)
    _palette_change()
    assert _app().palette().color(H) not in (green, QColor(*_brand.LOGO_GREEN), QColor(*_brand.LOGO_GREEN_DARK))
    _contrast_theme(monkeypatch, False)
    _palette_change()
    assert _app().palette().color(H) == green
    _palette_change()  # a change that changes nothing leaves the green
    assert _app().palette().color(H) == green


def test_the_detection_is_false_where_the_system_has_no_contrast_theme_and_is_logged_once(system, caplog):
    import logging

    assert _palette.high_contrast_active() in (True, False)
    with caplog.at_level(logging.INFO, logger=_palette.log.name):
        system.install()
    assert sum("contrast" in r.getMessage().lower() for r in caplog.records) == 1


def test_the_program_installs_the_palette_when_it_starts():
    from lime_apt.app import main

    assert "install_brand_palette" in main.main.__code__.co_names


# --- the widgets ---------------------------------------------------------------------------------


def _checked_box() -> QCheckBox:
    box = QCheckBox("Logarithmic y-axis")
    box.setChecked(True)
    box.resize(220, 40)
    return box


def _slider() -> QSlider:
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 100)
    slider.setValue(70)
    slider.resize(300, 40)
    return slider


def _dataset_list() -> QListWidget:
    widget = QListWidget()
    widget.addItems(["a.epos", "b_tip.epos", "c_series.epos"])
    widget.setCurrentRow(1)
    widget.resize(260, 130)
    return widget


@pytest.mark.parametrize("make", [_checked_box, _slider, _dataset_list], ids=["check box", "slider", "dataset list"])
@pytest.mark.parametrize(("scheme", "light"), SCHEMES, ids=IDS)
def test_the_widgets_of_the_style_draw_the_brand_green_not_the_systems_accent(system, make, scheme, light):
    _scheme(scheme)
    green = QColor(*_brand.brand_green(light_background=light))
    widget = make()
    try:
        if _count_near(widget, FOREIGN) < 20 and sys.platform != "win32":
            # Linux's Fusion draws a check box and a slider without the accent colour (issue #129):
            # nothing to measure there. Windows' style draws it, and the counter-probe holds.
            pytest.skip(f"the style {QApplication.style().name()} draws no accent colour in a {make.__name__[1:]}")
        assert _count_near(widget, FOREIGN) >= 20  # counter-probe: the foreign accent is seen when it is there
        assert _count_near(widget, green) == 0
        system.install()
        widget.setPalette(QApplication.palette())  # a widget made before the palette was set takes it too
        _pump()
        assert _count_near(widget, green) >= 20, make.__name__
        assert _count_near(widget, FOREIGN) == 0, make.__name__
    finally:
        _close_widget(widget)


@pytest.mark.parametrize(("scheme", "light"), SCHEMES, ids=IDS)
def test_selected_text_is_green_with_readable_text_on_it(system, scheme, light):
    _scheme(scheme)
    green = QColor(*_brand.brand_green(light_background=light))
    edit = QTextEdit()
    edit.setPlainText("selected text in a field")
    edit.resize(300, 60)
    edit.selectAll()
    try:
        assert _count_near(edit, FOREIGN) >= 50  # counter-probe
        system.install()
        edit.setPalette(QApplication.palette())
        _pump()
        assert _count_near(edit, FOREIGN) == 0
        assert _count_near(edit, green, tolerance=12) >= 200  # the selection's background
        # the glyphs on it: the pixel that differs most from the green reads with at least 4.5:1
        image = edit.grab().toImage()
        best = max(
            _brand.contrast_ratio(_rgb(image.pixelColor(x, y)), _rgb(green))
            for x in range(0, image.width(), 1)
            for y in range(30)
        )
        assert best >= 4.5, best
    finally:
        _close_widget(edit)
