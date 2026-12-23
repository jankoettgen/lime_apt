"""Sorting a table by clicking a column header: the cells and the header arrows, shared by the
isosurface feature table (`interface_view`) and the co-evaporation table (issue #119).

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).

A cell is a `NumberItem`: shown as its text, sorted by a number (a text sort would put "10" before
"9"). The sorted column's header carries an arrow in its text (`SORT_ARROWS`, "▲" ascending, "▼"
descending), not Qt's own sort indicator, which reserves room in every header (about 25 px each,
225 px for the nine columns of the feature table) and made that table scroll sideways.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

SORT_ARROWS = {Qt.SortOrder.AscendingOrder: " ▲", Qt.SortOrder.DescendingOrder: " ▼"}


class NumberItem(QTableWidgetItem):
    """A table cell shown as `text` and sorted by `value` (a number).

    A value that is not finite (NaN: no number to show) sorts first in the ascending order and
    last in the descending one, as the lowest number would -- or, with `missing_last`, last in
    both orders, so a click on a header never puts the empty cells on top."""

    def __init__(self, text: str, value, *, missing_last: bool = False) -> None:
        super().__init__(text)
        self._missing = not bool(np.isfinite(value))
        self._value = -np.inf if self._missing else float(value)
        self._missing_last = missing_last

    def __lt__(self, other) -> bool:
        if not isinstance(other, NumberItem):
            return super().__lt__(other)
        if self._missing_last and (self._missing or other._missing):
            if self._missing == other._missing:
                return False
            # Qt sorts "less than" first in the ascending order and last in the descending one: a
            # missing value must be the greatest in the one and the least in the other.
            table = self.tableWidget()
            descending = table is not None and table.horizontalHeader().sortIndicatorOrder() == Qt.SortOrder.DescendingOrder
            return self._missing if descending else other._missing
        return self._value < other._value


def sort_arrow_text(table: QTableWidget, column: int, text: str) -> str:
    """`text` with the arrow of the table's sort order if `column` is the sorted one."""
    header = table.horizontalHeader()
    if column == header.sortIndicatorSection():
        return text + SORT_ARROWS.get(header.sortIndicatorOrder(), "")
    return text


def set_sorted_headers(table: QTableWidget, texts: Sequence[str], tips: Sequence[str] | None = None) -> None:
    """Set the horizontal header items of `table` to `texts`, the sorted column's with its arrow."""
    for column, text in enumerate(texts):
        item = table.horizontalHeaderItem(column)
        if item is None:
            item = QTableWidgetItem()
            table.setHorizontalHeaderItem(column, item)
        item.setText(sort_arrow_text(table, column, text))
        if tips is not None:
            item.setToolTip(tips[column])
