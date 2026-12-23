"""A headline-number tile ("PME", value +- error) and the rounding it uses.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md): `format_value_with_error` only
rounds numbers a view already has for display.
"""

from __future__ import annotations

import math

from PySide6.QtGui import QFont, QPalette
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from lime_apt.app._layout_metrics import set_padding

# Size of a tile's value relative to the application's base font, and of its caption/detail
# lines (the base font is used as is for both, so the value reads as about twice as large).
VALUE_FONT_SCALE = 2.0
EMPTY_VALUE_TEXT = "–"


def format_value_with_error(value: float, error: float, unit: str = "") -> str:
    """`value` and `error` as "value ± error unit", rounded so the error has 1-2 significant digits.

    The error keeps two significant digits if its leading digit is 1 (rounding 1.4 to 1
    would change it by 30 %), else one; the value is rounded to the same decimal place. A zero
    error carries no digit to round to and gets two decimals; a non-finite value gives
    `EMPTY_VALUE_TEXT`, a non-finite error is left out.
    """
    suffix = f" {unit}" if unit else ""
    if not math.isfinite(value):
        return EMPTY_VALUE_TEXT
    if not math.isfinite(error) or error < 0:
        return f"{value:.2f}{suffix}"
    if error == 0:
        return f"{value:.2f} ± 0.00{suffix}"
    exponent = math.floor(math.log10(error))
    decimals = -exponent + (1 if int(error / 10**exponent) == 1 else 0)
    if round(error, decimals) >= 10 ** (exponent + 1):  # 9.6 -> 10.: one digit fewer is needed
        decimals = max(decimals - 1, -exponent - 1)
    decimals = max(decimals, 0)
    return f"{value:.{decimals}f} ± {error:.{decimals}f}{suffix}"


class ValueTile(QFrame):
    """Caption (small), value (large) and an optional small detail line, in a framed tile.

    Uses only palette colors, so it fits the light and the dark window theme.
    """

    def __init__(self, caption: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)

        self.caption_label = QLabel(caption)
        self.caption_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)

        self.value_label = QLabel(EMPTY_VALUE_TEXT)
        font = QFont(self.value_label.font())
        font.setPointSizeF(font.pointSizeF() * VALUE_FONT_SCALE)
        font.setBold(True)
        self.value_label.setFont(font)

        self.detail_label = QLabel()
        self.detail_label.setForegroundRole(QPalette.ColorRole.PlaceholderText)
        self.detail_label.setVisible(False)

        layout = QVBoxLayout(self)
        set_padding(layout)
        layout.setSpacing(0)
        layout.addWidget(self.caption_label)
        layout.addWidget(self.value_label)
        layout.addWidget(self.detail_label)

    def set_value(self, text: str, detail: str = "") -> None:
        self.value_label.setText(text)
        self.detail_label.setText(detail)
        self.detail_label.setVisible(bool(detail))

    def clear(self) -> None:
        self.set_value(EMPTY_VALUE_TEXT)
