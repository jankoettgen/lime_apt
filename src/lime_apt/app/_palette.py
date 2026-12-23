"""LIME's selection and accent color: the brand green in the palette of the application (issue #92).

Windows lets every program take the accent color the user chose (the check mark of a check box, the
selected row of a list or table, the filled part of a slider, the focus line of an input field,
selected text). LIME does not: `BrandPalette` sets `Highlight`, `HighlightedText` and `Accent` of
the application palette once, and every widget -- those of the style and those LIME draws itself --
takes them from there; no widget sets a color of its own for this.

The green is `_brand.brand_green`: the logo's green on a dark scheme, the darker green of the logo on
a light one (the plain logo green would reach only 2.3:1 against white). The text on a selection is
black or white, whichever has more contrast with the green (`selection_text`). The scheme is that of
Windows (`QStyleHints.colorScheme`), not the plot theme's; when the user switches between light and
dark while LIME is running, the palette is set again with the other green. Only these three roles are
set, so everything else keeps following the system. In a contrast theme nothing is set (issue #93).

In the light scheme the push buttons also take the gray and the border of LIME's own frames (the
explanation cards, the headers of the settings groups) instead of the near-white of the Windows 11
style, which made them look lighter than everything framed around them (issue #128): a style sheet
(`button_style_sheet`) on each button, with a lighter gray under the mouse, a darker one while
pressed, and the window's gray when disabled. Its padding and minimum width give every button the
size the style gives it, so no layout changes. It is set on the buttons themselves, when Qt polishes
them, not on the application: *any* application style sheet, even one that names only buttons, makes
Qt draw the spin boxes through its style-sheet style, 130 x 22 instead of 114 x 26 (measured with
Qt 6.11, windows11 style), and a row of the 3D volume tab wrapped. Input fields (combo and spin boxes)
therefore keep their white and their size, and the flat tool buttons (the export button of a plot,
the headers of folding sections) stay flat. The dark scheme keeps the style's buttons, and a contrast
theme the system's. Only under the Windows 11 style (issue #131): the sheet's box is measured for it,
and under another style (Fusion on Linux) it made the buttons 1-2 px larger.
"""

from __future__ import annotations

import ctypes
import logging
import sys

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QPushButton, QToolButton, QWidget

from lime_apt.app._brand import brand_green, contrast_ratio

log = logging.getLogger(__name__)

_SPI_GETHIGHCONTRAST = 0x0042
_HCF_HIGHCONTRASTON = 0x00000001

_BLACK = (0, 0, 0)
_WHITE = (255, 255, 255)


class _HighContrast(ctypes.Structure):
    _fields_ = (("cbSize", ctypes.c_uint), ("dwFlags", ctypes.c_uint), ("lpszDefaultScheme", ctypes.c_void_p))


def high_contrast_active() -> bool:
    """Whether the system is in a contrast theme (Windows: "Contrast themes", `SPI_GETHIGHCONTRAST`).
    Qt has no query for it; where the system has no such setting (Linux, macOS) it is "not active"."""
    if sys.platform != "win32":
        return False
    info = _HighContrast(ctypes.sizeof(_HighContrast), 0, None)
    try:
        ok = ctypes.windll.user32.SystemParametersInfoW(_SPI_GETHIGHCONTRAST, info.cbSize, ctypes.byref(info), 0)
    except (AttributeError, OSError):
        return False
    return bool(ok) and bool(info.dwFlags & _HCF_HIGHCONTRASTON)


def selection_text(green: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white, whichever reads better on `green`."""
    return max((_BLACK, _WHITE), key=lambda text: contrast_ratio(text, green))


def is_dark_scheme(app: QApplication) -> bool:
    """Whether the application is in the dark scheme: that of the system, or (where the platform
    does not say) that of the window color."""
    scheme = app.styleHints().colorScheme()
    if scheme == Qt.ColorScheme.Dark:
        return True
    if scheme == Qt.ColorScheme.Light:
        return False
    return app.palette().color(QPalette.ColorRole.Window).lightness() < 128


def _blend(a: QColor, b: QColor, t: float) -> QColor:
    """From `a` (`t=0`) to `b` (`t=1`), as `_explanation_common` mixes the colors of its cards."""
    return QColor(*(round(x + (y - x) * t) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True)))


def _css(color: QColor) -> str:
    return f"rgb({color.red()}, {color.green()}, {color.blue()})"


# The fill and border of an explanation card (`CollapsibleExplanation._apply_colors`) and of a settings
# group's header (`_settings_group`): the window's gray mixed with white, and with the text.
CARD_FILL_TOWARDS_WHITE = 0.05
CARD_BORDER_TOWARDS_TEXT = 0.18

# Margin, padding and minimum content width that give a styled push button the size the Windows 11 style
# gives it (measured: 81 x 26 for a short text, the text's width plus 16 for a long one, with or without
# icon); the margin draws the box 1 px inside the widget, where the style draws its own.
_BUTTON_BOX = "border-radius: 4px; margin: 1px; padding: 3px 6px; min-width: 65px;"


def button_style_sheet(palette: QPalette) -> str:
    """The light scheme's push buttons in the gray and border of LIME's frames, with the states graded
    from it: lighter under the mouse, darker while pressed or checked, a darker border with the keyboard
    focus, the window's own gray when disabled."""
    window = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.Window)
    text = palette.color(QPalette.ColorGroup.Active, QPalette.ColorRole.WindowText)
    white = QColor(255, 255, 255)
    fill = _blend(window, white, CARD_FILL_TOWARDS_WHITE)
    border = _blend(window, text, CARD_BORDER_TOWARDS_TEXT)
    hover = _blend(window, white, 0.5)
    pressed = _blend(window, text, 0.07)
    pressed_border = _blend(window, text, 0.28)
    focus_border = _blend(window, text, 0.45)
    disabled_border = _blend(window, text, 0.10)
    disabled_text = palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText)

    def rule(state: str, body: str) -> str:
        return f"QPushButton{state}, QToolButton{state} {{ {body} }}"

    return "\n".join((
        rule("", f"background-color: {_css(fill)}; border: 1px solid {_css(border)}; {_BUTTON_BOX}"),
        "QToolButton { margin: 0px; padding: 0px 2px; min-width: 0px; }",
        rule(":hover", f"background-color: {_css(hover)};"),
        rule(":focus", f"border-color: {_css(focus_border)};"),
        rule(":pressed", f"background-color: {_css(pressed)}; border-color: {_css(pressed_border)};"),
        rule(":checked", f"background-color: {_css(pressed)}; border-color: {_css(pressed_border)};"),
        rule(":disabled", f"background-color: {_css(window)}; border-color: {_css(disabled_border)};"
             f" color: {_css(disabled_text)};"),
    ))


def is_windows11_style(app: QApplication) -> bool:
    """Whether the application draws with the Windows 11 style, the only one the button sheet is for."""
    return "windows11" in app.style().name().lower()


def takes_button_style(widget: QWidget) -> bool:
    """A push button, or a tool button that is not flat (the program's tool buttons are all flat,
    `autoRaise`, and stay so)."""
    if isinstance(widget, QPushButton):
        return True
    return isinstance(widget, QToolButton) and not widget.autoRaise()


def brand_palette(dark: bool) -> QPalette:
    """A palette with only the three roles set: the green, and the text that reads on it."""
    green = brand_green(light_background=not dark)
    palette = QPalette()
    for role in (QPalette.ColorRole.Highlight, QPalette.ColorRole.Accent):
        palette.setColor(role, QColor(*green))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(*selection_text(green)))
    return palette


class BrandPalette(QObject):
    """Keeps the application palette's selection and accent color the brand green, for the scheme
    the system is in -- except in a contrast theme, whose colors the system prescribes for
    accessibility: then nothing is set (and what was set is taken back). `close()` gives the
    system's colors back.

    Qt has no signal for a contrast theme, but it sends the application a palette change when the
    theme is switched; an event filter on the application looks again then (a change of the
    scheme comes through `colorSchemeChanged`)."""

    def __init__(self, app: QApplication) -> None:
        super().__init__(app)
        self._app = app
        self._closed = False
        self._branded = False
        self._button_sheet = ""  # the style sheet the buttons get now; empty: none
        self._contrast = high_contrast_active()
        log.info("contrast theme of the system: %s", "active, system colors kept" if self._contrast else "not active")
        app.styleHints().colorSchemeChanged.connect(self._on_scheme_changed)
        app.installEventFilter(self)
        self.apply()

    def apply(self) -> None:
        if self._contrast:
            if self._branded:
                self._app.setPalette(QPalette())
                self._branded = False
            self._set_button_style(False)
            return
        dark = is_dark_scheme(self._app)
        self._app.setPalette(brand_palette(dark))
        self._branded = True
        self._set_button_style(not dark and is_windows11_style(self._app))

    def _set_button_style(self, on: bool) -> None:
        """The light scheme's buttons (see the module docstring) on every button there is; new ones get
        it when they are polished (`eventFilter`). Taken back in the dark scheme, in a contrast theme
        and by `close()`, from the buttons that have it from here and no other."""
        previous = self._button_sheet
        self._button_sheet = button_style_sheet(self._app.palette()) if on else ""
        if self._button_sheet == previous:
            return
        for widget in self._app.allWidgets():
            if takes_button_style(widget):
                self._style_button(widget, previous)

    def _style_button(self, widget: QWidget, previous: str) -> None:
        if widget.styleSheet() in ("", previous):  # a sheet of the widget's own stays
            widget.setStyleSheet(self._button_sheet)

    def eventFilter(self, watched, event) -> bool:
        kind = event.type()
        if kind == QEvent.Type.Polish:
            if self._button_sheet and takes_button_style(watched):
                self._style_button(watched, self._button_sheet)
        elif watched is self._app and not self._closed and kind in (
            QEvent.Type.ApplicationPaletteChange,
            QEvent.Type.ThemeChange,
        ):
            contrast = high_contrast_active()
            if contrast != self._contrast:  # our own setPalette sends the event too: nothing changed then
                self._contrast = contrast
                log.info("contrast theme of the system: %s", "now active" if contrast else "now off")
                self.apply()
        return False

    def _on_scheme_changed(self, _scheme) -> None:
        # A bound method, not a lambda capturing `self` on the signal (see "Code conventions" in CONTRIBUTING.md).
        if not self._closed:
            self.apply()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._app.styleHints().colorSchemeChanged.disconnect(self._on_scheme_changed)
        self._app.removeEventFilter(self)
        self._set_button_style(False)
        self._app.setPalette(QPalette())


def install_brand_palette(app: QApplication) -> BrandPalette:
    """Set the brand green as the application's selection and accent color (called by `main`),
    unless the system is in a contrast theme."""
    return BrandPalette(app)
