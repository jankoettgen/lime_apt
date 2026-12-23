"""How LIME writes a number as text: one rule for decimal and thousands separators (issue #112).

* The decimal separator is always the point. Python's own formatting is independent of the
  system language, and the number fields of the GUI are set to the point as well
  (`lime_apt.app._number_fields`), so a value copied from LIME is read the same by other tools.
* Thousands are **never** separated by a comma or a point: either of the two beside a decimal
  point is ambiguous ("1,234" is 1234 to an English reader and 1.234 to a German one, and
  "1.234" the other way round). Two places, two rules:

  - *Running text* (status lines, messages, tooltips, explanations): groups of three digits
    separated by a narrow no-break space (U+202F, the SI/ISO 80000 style), from 1000 up. It
    never breaks a line inside a number, and cannot be mistaken for either separator.
  - *Tables, matrices and number fields*: no separator at all, so that a cell copied from the
    table is a plain number that a spreadsheet, `float()` or `pandas` reads without cleaning.

`format_number` takes `grouped` as a required keyword, so that every call site says which of the
two it is.
"""

from __future__ import annotations

import numbers

NARROW_NO_BREAK_SPACE = " "


def format_number(value, decimals: int = 0, *, grouped: bool) -> str:
    """`value` as text with `decimals` decimals, a point as the decimal separator.

    `grouped=True` (running text): digit groups of three separated by `NARROW_NO_BREAK_SPACE`.
    `grouped=False` (tables, fields): no separator. An integer (also a NumPy one) with
    `decimals=0` is formatted as an integer, not squeezed through a float, so that every digit of
    a large count is kept. A float with `decimals=0` is rounded as `format(x, ".0f")` does.
    """
    if decimals == 0 and isinstance(value, numbers.Integral):
        text = format(int(value), ",d" if grouped else "d")
    else:
        text = format(float(value), f",.{decimals}f" if grouped else f".{decimals}f")
    return text.replace(",", NARROW_NO_BREAK_SPACE) if grouped else text
