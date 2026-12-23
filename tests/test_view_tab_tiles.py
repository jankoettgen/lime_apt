"""The view tabs as tiles (issue #92): the icon above the name, like the tiles of a ribbon bar, in
three levels -- large (24 px icon, the name in the bar's own font, a wider margin), medium (20 px icon,
the name at 0.85 times the font) and icons only -- chosen from the bar's width; tiles as wide as their
content, at the left, not stretched; one height for every level; the current tile in the brand green
(`_brand`), whatever accent colour the system has.

The bar is tried on a bare `_DatasetTabs` with empty pages, shown as a window of its own
(not the full `MainWindow`).
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from gui_helpers import show_at
from PySide6.QtCore import QRect, QSize
from PySide6.QtGui import QColor, QFontMetrics, QPalette
from PySide6.QtWidgets import QApplication, QWidget
from test_app import _close_widget

from lime_apt.app import _brand, _view_tabs
from lime_apt.app._tab_bar import ICONS, LARGE, MEDIUM

LAPTOP_BAR_WIDTH = 1312  # logical pixels the tab bar gets on a 1472 px wide screen at 200 %


def _app():
    return QApplication.instance() or QApplication([])


def _bare_tabs():
    from lime_apt.app.main_window import _DatasetTabs

    _app()
    tabs = _DatasetTabs()
    for spec in _view_tabs.VIEW_TABS:
        tabs.add_view(QWidget(), spec)
    return tabs


def _pump():
    app = _app()
    for _ in range(4):
        app.processEvents()


def _show(tabs, width):
    show_at(tabs, width, 200)
    _pump()


def _differs(a: QColor, b: QColor, by: int = 60) -> bool:
    return abs(a.red() - b.red()) + abs(a.green() - b.green()) + abs(a.blue() - b.blue()) > by


def _ink(image, rect: QRect, background: QColor) -> int:
    """How many pixels of `rect` (logical coordinates) differ clearly from `background`."""
    ratio = image.devicePixelRatio()
    count = 0
    for x in range(int(rect.left() * ratio), int((rect.right() + 1) * ratio)):
        for y in range(int(rect.top() * ratio), int((rect.bottom() + 1) * ratio)):
            if _differs(image.pixelColor(x, y), background):
                count += 1
    return count


def _luminance(color) -> float:
    def channel(value):
        value = value / 255
        return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4

    r, g, b = (color.red(), color.green(), color.blue()) if isinstance(color, QColor) else color
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast(a, b) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# --- the three levels ------------------------------------------------------------------------


def test_the_levels_are_chosen_from_the_width_with_their_limits():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        large, medium, icons = bar.large_width(), bar.full_width(), bar.icons_only_width()
        assert icons < medium < large
        assert bar.minimumSizeHint().width() == icons and bar.sizeHint().width() == large
        for width, level in [
            (large + 200, LARGE),
            (large, LARGE),
            (large - 1, MEDIUM),
            (medium, MEDIUM),
            (medium - 1, ICONS),
            (icons, ICONS),
        ]:
            assert bar._level_for(width) is level, width
        # and in a shown bar, up and down: the level follows the width, nothing in between
        seen = []
        for width in (large + 60, medium + 40, icons + 4, medium + 40, large + 60):
            _show(tabs, width)
            assert bar.level() is bar._level_for(bar.width()), width
            seen.append(bar.level())
        assert seen == [LARGE, MEDIUM, ICONS, MEDIUM, LARGE]
    finally:
        _close_widget(tabs)


def test_the_large_tiles_have_a_24_px_icon_and_the_name_in_the_bars_own_font():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        _show(tabs, bar.large_width() + 60)
        assert bar.level() is LARGE
        assert bar.name_font() == bar.font()
        metrics = QFontMetrics(bar.name_font())
        for index in range(bar.count()):
            tile = bar.content_rect(index)
            icon, text = bar.tile_parts(index)
            assert (icon.width(), icon.height()) == (24, 24)
            assert text.top() > icon.bottom() and text.height() == metrics.height()
            assert tile.width() == max(24, metrics.horizontalAdvance(bar.tabText(index))) + 2 * LARGE.padding
        assert LARGE.padding > MEDIUM.padding  # a little more margin than the smaller tiles
    finally:
        _close_widget(tabs)


def test_the_medium_tiles_are_those_of_before_a_20_px_icon_and_the_smaller_name():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        _show(tabs, bar.full_width() + 40)
        assert bar.level() is MEDIUM
        base, name = bar.font(), bar.name_font()
        assert name.pointSizeF() < base.pointSizeF()
        assert name.pointSizeF() == pytest.approx(max(base.pointSizeF() * 0.85, 7.5), abs=0.06)
        metrics = QFontMetrics(name)
        for index in range(bar.count()):
            tile = bar.content_rect(index)
            icon, text = bar.tile_parts(index)
            assert (icon.width(), icon.height()) == (20, 20)
            assert text.top() > icon.bottom() and text.height() == metrics.height()  # one line, below
            assert abs(icon.center().x() - tile.center().x()) <= 1 and abs(text.center().x() - tile.center().x()) <= 1
            assert metrics.horizontalAdvance(bar.tabText(index)) <= text.width()  # nothing cut off
            assert tile.width() == max(20, metrics.horizontalAdvance(bar.tabText(index))) + 2 * bar.tile_padding()
    finally:
        _close_widget(tabs)


def test_the_tiles_keep_the_width_of_their_content_at_the_left_and_are_not_stretched():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        _show(tabs, bar.large_width() + 600)  # far more room than the large tiles need
        assert bar.level() is LARGE
        assert bar.tabRect(0).left() <= 2
        for index in range(bar.count()):
            assert bar.tabRect(index).width() == bar._tile_width(index, LARGE) + bar._gap(index), index
        assert bar.tabRect(bar.count() - 1).right() < bar.large_width() + 2
    finally:
        _close_widget(tabs)


def test_the_bar_is_equally_high_at_every_level_so_nothing_jumps():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        heights = {}
        for width in (bar.large_width() + 60, bar.full_width() + 40, bar.icons_only_width() + 4):
            _show(tabs, width)
            heights[bar.level().name] = ({bar.tabRect(i).height() for i in range(bar.count())}, bar.height())
        assert set(heights) == {"large", "medium", "icons"}
        assert len({(tuple(h), total) for h, total in heights.values()}) == 1, heights
        assert bar.sizeHint().height() == bar.minimumSizeHint().height() == bar.height()
        assert bar.height() >= LARGE.icon + QFontMetrics(bar.font()).height()  # room for both lines at the large level
    finally:
        _close_widget(tabs)


def test_a_very_narrow_window_shows_the_icons_alone_and_the_names_come_back():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        large, medium, minimum = bar.large_width(), bar.full_width(), bar.minimumSizeHint().width()
        _show(tabs, minimum + 4)
        assert bar.icons_only() and bar.width() < medium
        assert all(bar.tile_parts(i)[1].isNull() for i in range(bar.count()))  # no name on any tile
        assert all(bar._tab_option(i).text == "" for i in range(bar.count()))
        assert max(bar.tabRect(i).right() for i in range(bar.count())) <= bar.width()
        assert not bar.usesScrollButtons()
        assert all(not tabs.tabIcon(i).isNull() and tabs.tabToolTip(i) for i in range(tabs.count()))
        _show(tabs, medium + 4)
        assert bar.level() is MEDIUM and all(bar.tile_parts(i)[1].isValid() for i in range(bar.count()))
        _show(tabs, large + 4)
        assert bar.level() is LARGE
    finally:
        _close_widget(tabs)


@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_a_bar_of_1312_logical_pixels_at_pixel_density_2_shows_the_large_tiles_with_all_names(ratio, monkeypatch):
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        monkeypatch.setattr(bar, "devicePixelRatioF", lambda: ratio)
        bar.refresh_icons(force=True)
        _show(tabs, LAPTOP_BAR_WIDTH)
        assert bar.width() <= LAPTOP_BAR_WIDTH
        assert bar.large_width() < LAPTOP_BAR_WIDTH - 100  # room to spare, not just fitting
        assert bar.level() is LARGE  # the large level, not the one below
        image = bar.grab().toImage()
        background = QColor(bar.palette().color(QPalette.ColorRole.Window))
        for index in range(bar.count()):
            icon, text = bar.tile_parts(index)
            assert bar.tabText(index) and text.isValid() and icon.width() == 24, index
            assert _ink(image, text, background) >= 8, bar.tabText(index)  # the name is on the screen
    finally:
        _close_widget(tabs)


@pytest.mark.parametrize("ratio", [1.0, 2.0])
def test_the_icon_holds_a_drawing_for_each_size_so_that_neither_size_is_scaled(ratio, monkeypatch):
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        monkeypatch.setattr(bar, "devicePixelRatioF", lambda: ratio)
        bar.refresh_icons(force=True)
        icon = tabs.tabIcon(3)
        assert icon.actualSize(QSize(24, 24)) == QSize(24, 24)  # not the 20 px drawing, enlarged
        assert icon.actualSize(QSize(20, 20)) == QSize(20, 20)
        assert icon.pixmap(QSize(24, 24), ratio).width() == round(24 * ratio)
    finally:
        _close_widget(tabs)


def test_every_tab_keeps_its_tooltip_with_the_long_name_and_a_sentence():
    tabs = _bare_tabs()
    try:
        for index, spec in enumerate(_view_tabs.VIEW_TABS):
            assert tabs.tabToolTip(index) == spec.tooltip
            assert tabs.tabToolTip(index).startswith(spec.name) and len(spec.tooltip) > len(spec.name) + 20
    finally:
        _close_widget(tabs)


# --- the brand green ----------------------------------------------------------------------------

LIGHT = (QColor(245, 245, 245), QColor(30, 30, 30))
DARK = (QColor(32, 32, 32), QColor(235, 235, 235))


def _palette(window: QColor, text: QColor, highlight: QColor):
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, window)
    palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.WindowText, text)
    palette.setColor(QPalette.ColorRole.Highlight, highlight)
    return palette


def _active_tile(tabs, palette, width=None):
    """A bar with `palette`, tab 2 current and tab 4 another, shown: the bar, its picture, the colours
    of the two tiles' backgrounds and of the line under the current one."""
    bar = tabs.tabBar()
    bar.setPalette(palette)
    tabs.setCurrentIndex(2)
    _show(tabs, width or bar.large_width() + 40)
    image = bar.grab().toImage()
    ratio = image.devicePixelRatio()

    def pixel(x, y):
        return image.pixelColor(int(x * ratio), int(y * ratio))

    active, other = bar.content_rect(2), bar.content_rect(4)
    background_active = pixel(active.left() + 3, active.center().y())
    background_other = pixel(other.left() + 3, other.center().y())
    line = pixel(active.center().x(), active.bottom() - 2)  # the 2 px line, inside the tile's bottom edge
    return bar, image, background_active, background_other, line


def _alpha() -> float:
    from lime_apt.app._tab_bar import CURRENT_ALPHA

    return CURRENT_ALPHA / 255


@pytest.mark.parametrize(("window", "text"), [LIGHT, DARK], ids=["light", "dark"])
@pytest.mark.parametrize("accent", [QColor(130, 60, 200), QColor(230, 120, 20)], ids=["violet", "orange"])
def test_the_current_tile_is_green_whatever_accent_colour_the_system_has(window, text, accent):
    tabs = _bare_tabs()
    try:
        bar, _image, background_active, background_other, line = _active_tile(tabs, _palette(window, text, accent))
        green = QColor(*_brand.brand_green(window.lightness() > 127))
        assert bar.accent_color().getRgb()[:3] == green.getRgb()[:3]
        # the line: the full green
        assert line.getRgb()[:3] == pytest.approx(green.getRgb()[:3], abs=4), (line, green)
        # the fill: the same green at low opacity over the bar's colour
        alpha = _alpha()
        assert 0.1 < alpha < 0.3  # faint
        expected = [round(o * (1 - alpha) + g * alpha) for o, g in zip(background_other.getRgb()[:3], green.getRgb()[:3], strict=True)]  # fmt: skip
        assert background_active.getRgb()[:3] == pytest.approx(expected, abs=5), (background_active, expected)
        # and nothing of the system's accent colour in it
        assert _differs(background_active, accent, by=30)
    finally:
        _close_widget(tabs)


@pytest.mark.parametrize(("window", "text"), [LIGHT, DARK], ids=["light", "dark"])
def test_in_a_contrast_theme_the_current_tile_takes_the_highlight_colour_of_the_system(window, text, monkeypatch):
    from lime_apt.app import _palette as brand_palette

    system = QColor(0, 30, 220)  # the highlight colour a contrast theme prescribes
    tabs = _bare_tabs()
    try:
        monkeypatch.setattr(brand_palette, "high_contrast_active", lambda: False)
        _bar, _image, _fill, _other, line_off = _active_tile(tabs, _palette(window, text, system))
        assert _differs(line_off, system, by=30)  # counter-probe: without a contrast theme it is green
        monkeypatch.setattr(brand_palette, "high_contrast_active", lambda: True)
        bar, _image, fill, other, line = _active_tile(tabs, _palette(window, text, system))
        assert bar.accent_color().getRgb()[:3] == system.getRgb()[:3]
        assert line.getRgb()[:3] == pytest.approx(system.getRgb()[:3], abs=4), line
        alpha = _alpha()
        expected = [round(o * (1 - alpha) + g * alpha) for o, g in zip(other.getRgb()[:3], system.getRgb()[:3], strict=True)]  # fmt: skip
        assert fill.getRgb()[:3] == pytest.approx(expected, abs=5), (fill, expected)
    finally:
        _close_widget(tabs)


@pytest.mark.parametrize(("window", "text"), [LIGHT, DARK], ids=["light", "dark"])
def test_text_and_icon_keep_their_contrast_on_the_green_fill_and_the_line_stands_out(window, text):
    tabs = _bare_tabs()
    try:
        _bar, _image, background_active, background_other, line = _active_tile(
            tabs, _palette(window, text, QColor(130, 60, 200))
        )
        assert _contrast(text, background_active) >= 7, (text, background_active)  # AAA for text
        assert _contrast(line, background_other) >= 3  # a graphical element: 3:1
    finally:
        _close_widget(tabs)


def test_a_light_bar_needs_the_darker_green():
    """Why `brand_green` has two: the logo's green on a light bar would be under 3:1, the darker one is not."""
    white = QColor(255, 255, 255)
    assert _contrast(_brand.LOGO_GREEN, white) < 3
    assert _contrast(_brand.LOGO_GREEN_DARK, white) >= 4.4
    assert _contrast(_brand.LOGO_GREEN, QColor(0, 0, 0)) >= 8  # on black the logo's own green does
    assert _brand.brand_green(True) == _brand.LOGO_GREEN_DARK and _brand.brand_green(False) == _brand.LOGO_GREEN


def test_the_brand_green_is_defined_once_and_the_plots_accent_is_the_same():
    from lime_apt.app._plot_common import _THEME_COLORS
    from lime_apt.app._plot_common import DARK as DARK_THEME
    from lime_apt.app._plot_common import LIGHT as LIGHT_THEME

    assert _THEME_COLORS[DARK_THEME]["accent"] is _brand.LOGO_GREEN
    assert _THEME_COLORS[LIGHT_THEME]["accent"] is _brand.LOGO_GREEN_DARK
    assert _brand.LOGO_GREEN == (0x8F, 0xB7, 0x46) and _brand.LOGO_GREEN_DARK == (0x64, 0x7F, 0x3E)


@pytest.mark.parametrize(("window", "text"), [LIGHT, DARK], ids=["light", "dark"])
def test_the_name_has_the_text_colour_and_the_current_tile_stands_out(window, text):
    tabs = _bare_tabs()
    try:
        bar, image, background_active, background_other, _line = _active_tile(
            tabs, _palette(window, text, QColor(130, 60, 200))
        )
        assert _differs(background_active, background_other, by=15)
        ratio = image.devicePixelRatio()
        _icon, name = bar.tile_parts(4)
        near = sum(
            1
            for x in range(int(name.left() * ratio), int(name.right() * ratio))
            for y in range(int(name.top() * ratio), int(name.bottom() * ratio))
            if not _differs(image.pixelColor(x, y), text, by=60)
        )
        assert near >= 6
    finally:
        _close_widget(tabs)
