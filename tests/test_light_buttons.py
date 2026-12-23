"""In the light scheme the push buttons take the grey and border of LIME's frames (issue #128).

The Windows 11 style fills a push button almost white, lighter than the explanation cards and the
headers of the settings groups around it. `_palette.BrandPalette` now sets a style sheet on every
button in the light scheme (`button_style_sheet`): the card's fill and border, lighter under the mouse,
darker while pressed, the window's grey when disabled. Input fields keep their white, the flat tool
buttons stay flat; nothing changes size. The dark scheme and
a contrast theme keep the style's buttons.

Every measurement has its counter-probe: the same widget without the style sheet shows the style's
near-white fill.
"""

from __future__ import annotations

import sys

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QStyle,
    QStyleOptionButton,
    QToolButton,
    QWidget,
)
from test_app import _close_widget
from test_palette import (  # noqa: F401  (`system`: a fixture)
    _app,
    _contrast_theme,
    _pump,
    _scheme,
    system,
)

from lime_apt.app import _palette

TEXTS = ["OK", "Auto", "Reset to defaults", "Export fit parameters…", "Range file for all"]


def _skip_without_the_windows_style() -> None:
    """The sheet's box (margin, padding, minimum width) and the measured fills and borders are those of
    the Windows 11 style. Linux draws with Fusion (issue #129): a button 81 x 27 instead of 80 x 25 with
    the sheet, a border 203 instead of 196, a combo box filled grey, not white. Not measured there;
    never skipped on Windows."""
    style = _app().style().name()
    if sys.platform != "win32" and style != "windows11":
        pytest.skip(f"measured against the Windows 11 style, here {style}")


def _rgb(color: QColor) -> tuple[int, int, int]:
    return color.red(), color.green(), color.blue()


def _near(a, b, tolerance: int = 1) -> bool:
    return all(abs(x - y) <= tolerance for x, y in zip(a, b, strict=True))


class _Row:
    """A window with one widget in it, deleted afterwards."""

    def __init__(self, widget):
        widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the first button of a shown window gets the focus
        self.window = QWidget()
        layout = QHBoxLayout(self.window)
        layout.addWidget(widget)
        self.widget = widget
        # not on the screen: the mouse pointer cannot hover over it (a real hover changed the fill)
        self.window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        self.window.show()
        _pump()

    def fill(self, widget=None) -> tuple[int, int, int]:
        """The color inside the border, left of the text, at half height."""
        image = (widget or self.widget).grab().toImage()
        return _rgb(image.pixelColor(round(4 * image.devicePixelRatio()), image.height() // 2))

    def edge(self) -> tuple[int, int, int]:
        image = self.widget.grab().toImage()  # in device pixels: the logical 1 px is 2 at 200 %
        return _rgb(image.pixelColor(round(1 * image.devicePixelRatio()), image.height() // 2))  # 1: the box stands 1 px inside, as the style's

    def close(self):
        _close_widget(self.window)


def _drawn(button: QPushButton, state, x: int = 4) -> tuple[int, int, int]:
    """The color at `x` (4: the fill, 1: the border), half height, of `button` as the style draws it
    with `state` added to its own (a window that is not active, as in a test run, gets no real hover
    or focus)."""
    option = QStyleOptionButton()
    button.initStyleOption(option)
    option.state |= state
    image = QImage(button.size(), QImage.Format.Format_ARGB32)
    image.fill(0)
    painter = QPainter(image)
    try:
        button.style().drawControl(QStyle.ControlElement.CE_PushButton, option, painter, button)
    finally:
        painter.end()
    return _rgb(image.pixelColor(x, image.height() // 2))


def _card_colors():
    """Fill and border of an explanation card, as the card computes them."""
    from lime_apt.app._explanation_common import CollapsibleExplanation

    card = CollapsibleExplanation("summary", "details")
    try:
        return _rgb(card._card_bg), _rgb(card._border)
    finally:
        _close_widget(card)


def test_a_push_button_has_the_fill_and_border_of_an_explanation_card(system):  # noqa: F811
    _skip_without_the_windows_style()
    _scheme(Qt.ColorScheme.Light)
    row = _Row(QPushButton("Reset to defaults"))
    try:
        native = row.fill()
        fill, border = _card_colors()
        assert not _near(native, fill), "counter-probe: the style's own fill is the card's already"
        system.install()
        assert _near(row.fill(), fill), (row.fill(), fill)
        assert _near(row.edge(), border), (row.edge(), border)
    finally:
        row.close()


def test_the_states_are_graded_lighter_under_the_mouse_darker_pressed_window_grey_disabled(system):  # noqa: F811
    _skip_without_the_windows_style()
    _scheme(Qt.ColorScheme.Light)
    brand = system.install()
    del brand
    row = _Row(QPushButton("Reset to defaults"))
    try:
        rest = sum(row.fill())
        # under the mouse: drawn by the style with the state a real hover gives
        hover = sum(_drawn(row.widget, QStyle.StateFlag.State_MouseOver))
        assert sum(_drawn(row.widget, QStyle.StateFlag.State_None)) == rest
        row.widget.setDown(True)
        pressed = sum(row.fill())
        row.widget.setDown(False)
        row.widget.setEnabled(False)
        disabled = row.fill()
        window = _rgb(_app().palette().color(_app().palette().ColorRole.Window))
        assert hover > rest > pressed, (hover, rest, pressed)
        assert _near(disabled, window), (disabled, window)
        row.widget.setEnabled(True)
        _fill, border = _card_colors()
        assert sum(_drawn(row.widget, QStyle.StateFlag.State_HasFocus, x=1)) < sum(border)  # focus: darker border
    finally:
        row.close()


def _button_sheet() -> str:
    """The style sheet a new push button gets now (it is polished when its size is asked for)."""
    button = QPushButton("probe")
    button.ensurePolished()
    return button.styleSheet()


def test_nothing_changes_size_neither_the_buttons_nor_the_input_fields(system):  # noqa: F811
    """The input fields too: any *application* style sheet made Qt draw the spin boxes through its
    style-sheet style, 130 x 22 instead of 114 x 26, and a control row of the 3D volume tab wrapped
    (the first version of this change). The sheet is on the buttons only."""
    _skip_without_the_windows_style()
    _scheme(Qt.ColorScheme.Light)
    pixmap = QPixmap(16, 16)
    pixmap.fill(Qt.GlobalColor.red)

    def sizes():
        buttons = [QPushButton(text) for text in TEXTS] + [QPushButton(QIcon(pixmap), "Save")]
        spin = QDoubleSpinBox()
        spin.setSuffix(" nm")
        combo = QComboBox()
        combo.addItems(["All ions (true multiplicity)"])
        return [w.sizeHint().toTuple() for w in [*buttons, spin, QSpinBox(), combo]]

    before = sizes()
    system.install()
    assert _button_sheet()  # counter-probe: the buttons have the sheet, and still nothing changes size
    assert _app().styleSheet() == ""
    assert sizes() == before


@pytest.mark.parametrize("make", [QComboBox, QDoubleSpinBox], ids=["combo", "spin"])
def test_input_fields_keep_their_white(system, make):  # noqa: F811
    _skip_without_the_windows_style()
    _scheme(Qt.ColorScheme.Light)
    field = make()
    if isinstance(field, QComboBox):
        field.addItems(["All ions (true multiplicity)"])
    row = _Row(field)
    try:
        before = row.fill()
        system.install()
        assert _button_sheet()
        assert row.fill() == before
        assert sum(before) > 3 * 248  # white, not the card's grey
    finally:
        row.close()


def test_the_flat_tool_buttons_stay_flat(system):  # noqa: F811
    _skip_without_the_windows_style()
    _scheme(Qt.ColorScheme.Light)
    system.install()
    flat = QToolButton()
    flat.setAutoRaise(True)
    flat.setText("Events split across pulses")
    row = _Row(flat)
    try:
        window = _rgb(_app().palette().color(_app().palette().ColorRole.Window))
        assert _near(row.fill(), window)  # flat: the window shows through
        assert flat.styleSheet() == ""
        raised = QToolButton()
        raised.setText("Raised")
        other = _Row(raised)  # counter-probe: a tool button that is not flat takes the grey
        try:
            assert _near(other.fill(), _card_colors()[0])
        finally:
            other.close()
    finally:
        row.close()


def test_the_dark_scheme_and_a_contrast_theme_keep_the_styles_buttons(system, monkeypatch):  # noqa: F811
    _skip_without_the_windows_style()
    _scheme(Qt.ColorScheme.Dark)
    row = _Row(QPushButton("Reset to defaults"))  # a button that exists all along
    try:
        system.install()
        assert _button_sheet() == "" and row.widget.styleSheet() == ""
        _scheme(Qt.ColorScheme.Light)  # switched while running: the sheet comes
        assert _button_sheet() and row.widget.styleSheet() == _button_sheet()
        _scheme(Qt.ColorScheme.Dark)  # and goes
        assert _button_sheet() == "" and row.widget.styleSheet() == ""
        _scheme(Qt.ColorScheme.Light)
        _contrast_theme(monkeypatch, True)
        from test_palette import _palette_change

        _palette_change()
        assert _button_sheet() == "" and row.widget.styleSheet() == ""
    finally:
        row.close()


def test_closing_takes_the_style_sheet_back_and_leaves_a_buttons_own(system):  # noqa: F811
    _skip_without_the_windows_style()
    _scheme(Qt.ColorScheme.Light)
    own = QPushButton("own")
    own.setStyleSheet("QPushButton { color: red; }")
    row = _Row(own)
    plain = _Row(QPushButton("plain"))
    try:
        brand = system.install()
        assert plain.widget.styleSheet() and own.styleSheet() == "QPushButton { color: red; }"
        brand.close()
        assert plain.widget.styleSheet() == "" and own.styleSheet() == "QPushButton { color: red; }"
        assert _button_sheet() == ""
    finally:
        row.close()
        plain.close()


@pytest.fixture
def fusion():
    """The Fusion style (that of Linux) for one test, then the style of before."""
    app = _app()
    before = app.style().name()
    app.setStyle("Fusion")
    try:
        yield
    finally:
        app.setStyle(before)


def test_under_another_style_the_buttons_keep_their_native_size(system, fusion):  # noqa: F811
    """Issue #131: the sheet's box is measured for the Windows 11 style; under Fusion it made the
    buttons 1-2 px larger. There the buttons get no sheet."""
    _scheme(Qt.ColorScheme.Light)
    assert _app().style().name().lower() == "fusion"

    def sizes():
        raised = QToolButton()
        raised.setText("Raised")
        return [w.sizeHint().toTuple() for w in [*(QPushButton(text) for text in TEXTS), raised]]

    row = _Row(QPushButton("Reset to defaults"))  # a button that exists already
    try:
        before = sizes()
        system.install()
        assert _button_sheet() == "" and row.widget.styleSheet() == ""
        assert sizes() == before
    finally:
        row.close()


def test_the_style_sheet_names_the_cards_mixing_factors():
    from lime_apt.app import _explanation_common

    source = _explanation_common.CollapsibleExplanation._apply_colors.__code__.co_consts
    assert _palette.CARD_FILL_TOWARDS_WHITE in source and _palette.CARD_BORDER_TOWARDS_TEXT in source
