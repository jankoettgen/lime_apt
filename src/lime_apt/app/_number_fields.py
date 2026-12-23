"""The app's number language, in one place (issue #112): a decimal point whatever the system language.

Qt's `QSpinBox` / `QDoubleSpinBox` show and read numbers in the *system* locale: on a German
Windows "0,75" and a decimal comma, a point read as a thousands separator ("1.5" is invalid,
"1.000" is 1000). Data, papers and other tools in the field use the point, and a value copied
from LIME would have to be converted. So:

* `install_number_locale()` makes the process's default locale English (UK): a point as the
  decimal separator, no group separator written. `main()` calls it once, before the first widget.
  Nothing else of the system settings is touched (window language, fonts, dialogs of the
  system); the only other thing the default locale reaches is Qt's own text sorting, which
  follows English instead of German rules (irrelevant for ion names and numbers).
* `DoubleSpinBox` and `SpinBox` are the only number fields of the app (a test scans the source
  for a direct `QDoubleSpinBox(` / `QSpinBox(`). Each sets the number locale itself, so it shows
  the point also where `install_number_locale` was not called (a widget built in a test).
  `DoubleSpinBox` reads a comma, typed or pasted, as the decimal point; `SpinBox` (whole
  numbers) rejects a comma and a point, so neither is ever read as a thousands separator: "1,000"
  pasted is refused, not 1000 and not 1.

Typing (follow-up to #112: a leading "0" in a field whose minimum is above 0). Both classes let the user type any
intermediate text and take the value only when the entry is finished (Enter, or the field losing
focus):

* **No keyboard tracking.** Qt's default sends `valueChanged` for every valid intermediate text, so
  typing "0.75" into the detection efficiency (0.01..1) sent 0.7 -- and started a recomputation with
  it -- before 0.75, and sent 0.75 again at Enter. 35 of the app's 44 fields already switched
  tracking off one by one; the classes now do it once for all, so a field that forgets cannot start a
  computation per key. The arrows, the wheel and Page keys are finished entries and send at once.
* **A finished entry outside the range is limited to it.** Qt lets "0" be typed into a field with a
  minimum of 0.01 (otherwise "0.75" could not be typed) but then, at the end, went back to the
  *previous* value without a word. The field now takes the nearest end of its range: the value the
  user asked for as far as the field allows it. Above the maximum Qt does not accept the key at all.

Thousands in texts follow one rule, `lime_apt.core.number_format`.
"""

from __future__ import annotations

from PySide6.QtCore import QLocale
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox


def number_locale() -> QLocale:
    """The locale of every number the GUI shows or reads: a point as the decimal separator, group
    separators neither written nor accepted."""
    locale = QLocale(QLocale.Language.English, QLocale.Country.UnitedKingdom)
    locale.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator | QLocale.NumberOption.RejectGroupSeparator)
    return locale


def install_number_locale() -> None:
    """Make the number locale the default of the process (before the first widget is built)."""
    QLocale.setDefault(number_locale())


def _limited_to_range(spin, text: str) -> str:
    """`text` of `spin` with its number moved to the nearest end of the range if it lies outside it
    (prefix and suffix kept); anything that is not a plain number is returned as it is. Called from
    `fixup`, i.e. when an entry is finished with a text Qt does not accept as it stands."""
    number = text.removeprefix(spin.prefix()).removesuffix(spin.suffix()).strip()
    try:
        value = float(number)
    except ValueError:
        return text
    limited = min(max(value, spin.minimum()), spin.maximum())
    if limited == value:
        return text
    return spin.prefix() + spin.textFromValue(type(spin.minimum())(limited)) + spin.suffix()


class DoubleSpinBox(QDoubleSpinBox):
    """A decimal field with a decimal point; a comma typed or pasted is read as the point."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setLocale(number_locale())
        self.setKeyboardTracking(False)

    def validate(self, text: str, pos: int):
        return super().validate(text.replace(",", "."), pos)

    def valueFromText(self, text: str) -> float:
        return super().valueFromText(text.replace(",", "."))

    def fixup(self, text: str) -> str:
        return _limited_to_range(self, super().fixup(text.replace(",", ".")))


class SpinBox(QSpinBox):
    """A whole-number field that reads neither a comma nor a point as a thousands separator."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setLocale(number_locale())
        self.setKeyboardTracking(False)

    def validate(self, text: str, pos: int):
        if "," in text or "." in text:
            return QValidator.State.Invalid, text, pos
        return super().validate(text, pos)

    def fixup(self, text: str) -> str:
        return _limited_to_range(self, super().fixup(text))
