"""Typing into the app's number fields (`app/_number_fields.py`): intermediate texts are allowed, the
value is taken -- and limited to the field's range -- only when the entry is finished (Enter, or
the field losing focus).

What a field did before, measured with a field of range 0.01..1 (the detection efficiency):

* typing "0.75" gave 0.75, but a field with keyboard tracking (the Qt default, the nine fields of
  the app that did not switch it off, the efficiency among them) sent `valueChanged` for every
  valid intermediate text ("0.7": 0.7) and once more at Enter, so a recomputation started with a
  value the user was still typing;
* a text below the minimum ("0", "0.001") was not limited at the end of the entry: the field went
  back to the *previous* value, without a word.

Both are changed together: no field of the app tracks the keyboard, and a finished entry outside
the range is limited to the nearest end of it.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _fields():
    """Both kinds of the app's number fields, with the range of the detection efficiency."""
    from lime_apt.app._number_fields import DoubleSpinBox, SpinBox

    decimal = DoubleSpinBox()
    decimal.setRange(0.01, 1.0)
    decimal.setDecimals(2)
    decimal.setSingleStep(0.01)
    decimal.setValue(0.8)
    whole = SpinBox()
    whole.setRange(2, 500)
    whole.setValue(30)
    return decimal, whole


def _type(spin, text, record):
    """Type `text` key by key over the selected text; returns the values `record` saw so far."""
    from PySide6.QtTest import QTest

    spin.setFocus()
    spin.lineEdit().selectAll()
    for character in text:
        QTest.keyClicks(spin.lineEdit(), character)
    return list(record)


def _finish(spin, how):
    """End the entry: Enter, or the focus going to the next field of the window (a real focus change:
    the window is activated first, a window that is not the active one does not move focus)."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    if how == "enter":
        QTest.keyClick(spin.lineEdit(), Qt.Key.Key_Return)
        return
    window = spin.window()
    other = window.findChild(type(spin.lineEdit()), "other_field")
    window.activateWindow()
    _app().processEvents()
    if not window.isActiveWindow():
        pytest.skip("this platform does not activate the test window")
    other.setFocus()
    _app().processEvents()
    assert not spin.lineEdit().hasFocus()


@pytest.fixture
def shown():
    """A bare window with a decimal and a whole-number field, and what each sent."""
    from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget
    from test_app import _close_widget

    _app()
    window = QWidget()
    layout = QVBoxLayout(window)
    decimal, whole = _fields()
    other = QLineEdit()
    other.setObjectName("other_field")  # where the focus goes to end an entry
    for widget in (decimal, whole, other):
        layout.addWidget(widget)
    seen = {"decimal": [], "whole": []}
    decimal.valueChanged.connect(seen["decimal"].append)
    whole.valueChanged.connect(seen["whole"].append)
    window.show()
    try:
        yield decimal, whole, seen
    finally:
        _close_widget(window)


@pytest.mark.parametrize("how", ["enter", "focus"])
def test_typing_a_decimal_gives_that_value_and_sends_it_once(shown, how):
    decimal, _whole, seen = shown
    while_typing = _type(decimal, "0.75", seen["decimal"])
    assert while_typing == [], f"a value was sent while typing: {while_typing}"
    assert decimal.value() == 0.8  # the field keeps its value until the entry is finished
    _finish(decimal, how)
    assert decimal.value() == 0.75
    assert seen["decimal"] == [0.75]  # once, not 0.7, 0.75 and 0.75 again


@pytest.mark.parametrize("how", ["enter", "focus"])
def test_typing_a_comma_decimal_works_the_same(shown, how):
    decimal, _whole, seen = shown
    assert _type(decimal, "0,75", seen["decimal"]) == []
    _finish(decimal, how)
    assert decimal.value() == 0.75
    assert seen["decimal"] == [0.75]


@pytest.mark.parametrize("how", ["enter", "focus"])
@pytest.mark.parametrize(
    ("text", "expected"),
    [("0", 0.01), ("0.", 0.01), ("0.001", 0.01), ("0.005", 0.01)],
)
def test_a_finished_entry_below_the_minimum_is_limited_to_it(shown, how, text, expected):
    decimal, _whole, seen = shown
    assert _type(decimal, text, seen["decimal"]) == []  # a "0" on the way to "0.75" is not corrected
    assert decimal.value() == 0.8
    _finish(decimal, how)
    assert decimal.value() == pytest.approx(expected)
    assert seen["decimal"] == [pytest.approx(expected)]
    assert decimal.lineEdit().text() == "0.01"


def test_the_leading_zero_does_not_block_the_next_digits(shown):
    """The case of the report: "0" in a field whose minimum is above 0, then ".75"."""
    from PySide6.QtTest import QTest

    decimal, _whole, seen = shown
    decimal.setFocus()
    decimal.lineEdit().selectAll()
    QTest.keyClicks(decimal.lineEdit(), "0")
    assert decimal.lineEdit().text() == "0"  # no jump to 0.01 on the first key
    QTest.keyClicks(decimal.lineEdit(), ".75")
    assert decimal.lineEdit().text() == "0.75"
    _finish(decimal, "enter")
    assert decimal.value() == 0.75
    assert seen["decimal"] == [0.75]


def test_a_finished_entry_that_changes_nothing_sends_nothing(shown):
    decimal, _whole, seen = shown
    _type(decimal, "0.8", seen["decimal"])
    _finish(decimal, "enter")
    assert decimal.value() == 0.8
    assert seen["decimal"] == []


def test_a_whole_number_is_taken_at_the_end_too(shown):
    _decimal, whole, seen = shown
    assert _type(whole, "125", seen["whole"]) == []
    assert whole.value() == 30
    _finish(whole, "enter")
    assert whole.value() == 125
    assert seen["whole"] == [125]


@pytest.mark.parametrize("how", ["enter", "focus"])
def test_a_whole_number_below_the_minimum_is_limited_to_it(shown, how):
    _decimal, whole, seen = shown
    assert _type(whole, "1", seen["whole"]) == []
    _finish(whole, how)
    assert whole.value() == 2
    assert seen["whole"] == [2]


def test_the_arrows_and_the_wheel_still_send_at_once(shown):
    """Keyboard tracking concerns typed text only: a step is a finished entry."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    decimal, _whole, seen = shown
    decimal.setFocus()
    QTest.keyClick(decimal, Qt.Key.Key_Up)
    assert seen["decimal"] == [0.81]
    QTest.keyClick(decimal, Qt.Key.Key_Down)
    assert seen["decimal"] == [0.81, 0.8]


def test_no_number_field_of_the_app_tracks_the_keyboard():
    """Every field is one of the two classes (`test_decimal_point` scans for that), so the default
    of the classes is the rule: the nine fields that used to keep Qt's default among them."""
    from lime_apt.app._number_fields import DoubleSpinBox, SpinBox

    _app()
    assert DoubleSpinBox().keyboardTracking() is False
    assert SpinBox().keyboardTracking() is False


def test_the_efficiency_of_the_multiplicity_view_sends_once_for_a_typed_value():
    """The field of the report, in its view: one recomputation of the correction for "0.75"."""
    from test_app import _close_widget

    from lime_apt.app.multiplicity_view import MultiplicityView

    _app()
    view = MultiplicityView()
    try:
        view._correction_checkbox.setChecked(True)  # the field is disabled without the correction
        spin = view._efficiency_spin
        assert (spin.minimum(), spin.maximum()) == (0.01, 1.0)
        seen = []
        spin.valueChanged.connect(seen.append)
        view.show()
        assert _type(spin, "0.75", seen) == []
        _finish(spin, "enter")
        assert spin.value() == 0.75
        assert seen == [0.75]
    finally:
        _close_widget(view)


@pytest.mark.parametrize(("keys", "expected"), [("0.8", 0.8), ("012", 12.0), ("0", 0.5)])
def test_the_pixel_size_of_the_meta_analysis_keeps_a_leading_zero(keys, expected):
    """Issue #131: the field of the app with a suffix and a minimum above 0 (0.5..100 nm). Key by key,
    the typed "0" stays; only the finished entry is limited to the range."""
    from PySide6.QtTest import QTest
    from test_app import _close_widget

    from lime_apt.app.meta_analysis_view import MetaAnalysisView

    _app()
    view = MetaAnalysisView()
    try:
        view.show()
        spin = view._pixel_spin
        assert spin.minimum() == 0.5 and spin.suffix() == " nm"
        spin.setFocus()
        spin.selectAll()
        typed = ""
        for character in keys:
            QTest.keyClicks(spin.lineEdit(), character)
            typed += character
            assert spin.lineEdit().text() == f"{typed} nm"  # no jump to the minimum
        _finish(spin, "enter")
        assert spin.value() == pytest.approx(expected)
    finally:
        _close_widget(view)


def test_a_field_with_a_two_digit_minimum_keeps_a_leading_zero(shown):
    from PySide6.QtTest import QTest

    from lime_apt.app._number_fields import SpinBox

    decimal, _whole, _seen = shown
    spin = SpinBox(decimal.window())
    spin.setRange(72, 2400)  # the export dialog's resolution
    spin.setValue(300)
    spin.show()
    spin.setFocus()
    spin.selectAll()
    for character, text in zip("0150", ("0", "01", "015", "0150"), strict=True):
        QTest.keyClicks(spin.lineEdit(), character)
        assert spin.lineEdit().text() == text
    _finish(spin, "enter")
    assert spin.value() == 150
