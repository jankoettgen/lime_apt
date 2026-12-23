"""Copying a table of a view as text, for Excel, Origin or a text editor (issue #118).

`install_table_copy(view)` gives a table (`QTableWidget`, `QTreeWidget` or any item view) the same
behaviour everywhere in the program:

- **Ctrl+C** copies the selected cells; with nothing selected, the whole table. **Ctrl+A** selects
  every cell where the table lets several rows be selected (Qt's own); in a table that selects one
  row at a time -- a click there highlights a track or zooms to a range -- the context menu's
  **Copy whole table** does the same.
- A right click opens a menu with **Copy**, **Copy for Excel (German)** and **Copy whole table**
  (after the table's own entries, if it has any). *Copy for Excel (German)* is *Copy* with a decimal
  comma in the numbers of the cells, as "CSV for Excel (German locale)" writes them
  (`_plot_data.with_decimal_comma`), so that Excel set to German reads them as numbers.
- The text: one line per row, the cells separated by a tab, the column headers as the first line;
  the cells as shown -- numbers with a decimal point, units and "±" where the cell shows them --
  without thousands separators (a narrow space between digit groups, which no table writes today,
  would be dropped), a check mark as `true`/`false`. Only rows and columns that are shown, in the
  order shown (a sorted table in its sorted order, a tree's opened rows under their parent). Several
  selected cells give the rectangle of their rows and columns, the cells not selected empty.

Qt's own Ctrl+C copied only the current cell, without its header. No analysis logic here (see
"Code conventions" in CONTRIBUTING.md).
"""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QModelIndex, QObject, Qt
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence
from PySide6.QtWidgets import QAbstractItemView, QTableView, QTreeView

from lime_apt.app._plot_data import with_decimal_comma
from lime_apt.app._table_sort import SORT_ARROWS

COPY_TEXT = "Copy"
COPY_GERMAN_TEXT = "Copy for Excel (German)"
COPY_ALL_TEXT = "Copy whole table"
# A thousands separator between digit groups: a narrow or thin space or a no-break space.
_GROUP_SPACE = re.compile(r"(?<=\d)[   ](?=\d{3}(?!\d))")


def _clean(text: str) -> str:
    """A cell as one field: no tab or line break inside it, no thousands separator."""
    text = text.replace("\t", " ").replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    previous = None
    while previous != text:  # "1 234 567": each pass drops the separators it can see
        previous, text = text, _GROUP_SPACE.sub("", text)
    return text.strip()


def _header_text(text: str) -> str:
    """A header without the arrow of the sorted column (`_table_sort`)."""
    for arrow in SORT_ARROWS.values():
        text = text.removesuffix(arrow)
    return _clean(text)


def _cell_text(index: QModelIndex) -> str:
    text = index.data(Qt.ItemDataRole.DisplayRole)
    if text not in (None, ""):
        return _clean(str(text))
    check = index.data(Qt.ItemDataRole.CheckStateRole)
    if check is None:
        return ""
    state = Qt.CheckState(check) if isinstance(check, int) else check
    return "false" if state == Qt.CheckState.Unchecked else "true"


def _columns(view: QAbstractItemView) -> list[int]:
    """The logical columns shown, in the order shown."""
    model = view.model()
    if isinstance(view, QTableView):
        header = view.horizontalHeader()
    elif isinstance(view, QTreeView):
        header = view.header()
    else:
        return list(range(model.columnCount()))
    columns = [header.logicalIndex(visual) for visual in range(header.count())]
    return [c for c in columns if not header.isSectionHidden(c)]


def _rows(view: QAbstractItemView) -> list[QModelIndex]:
    """An index in column 0 of every row shown, in the order shown."""
    model = view.model()
    if isinstance(view, QTreeView):
        rows = []
        index = model.index(0, 0)
        while index.isValid():
            rows.append(index)
            index = view.indexBelow(index)  # the opened rows below their parent; closed ones not
        return rows
    if isinstance(view, QTableView):
        header = view.verticalHeader()
        logical = [header.logicalIndex(visual) for visual in range(model.rowCount())]
        return [model.index(r, 0) for r in logical if not view.isRowHidden(r)]
    return [model.index(r, 0) for r in range(model.rowCount())]


def table_text(view: QAbstractItemView, *, whole: bool = False, decimal_comma: bool = False) -> str:
    """The text Copy puts on the clipboard: the selected cells of `view` (all of them if `whole` or
    if nothing is selected) with the column headers, tab-separated, one line per row; with
    `decimal_comma` the numbers of the cells with a decimal comma (Copy for Excel (German))."""
    model = view.model()
    if model is None:
        return ""
    columns = _columns(view)
    rows = _rows(view)
    selected: set[tuple[tuple, int]] = set()
    selection = view.selectionModel()
    if not whole and selection is not None:
        for index in selection.selectedIndexes():
            selected.add((_row_key(index), index.column()))
    if selected:
        chosen_rows = {key for key, _ in selected}
        chosen_columns = {column for _, column in selected}
        rows = [row for row in rows if _row_key(row) in chosen_rows]
        columns = [column for column in columns if column in chosen_columns]
    lines = ["\t".join(_header_text(str(model.headerData(c, Qt.Orientation.Horizontal) or "")) for c in columns)]
    for row in rows:
        key = _row_key(row)
        cells = []
        for column in columns:
            if selected and (key, column) not in selected:
                cells.append("")
            else:
                text = _cell_text(row.siblingAtColumn(column))
                cells.append(with_decimal_comma(text) if decimal_comma else text)
        lines.append("\t".join(cells))
    return "\n".join(lines) + "\n"


def _row_key(index: QModelIndex) -> tuple:
    """A row, identified also in a tree: the rows from the top level down to it."""
    path = []
    index = index.siblingAtColumn(0)
    while index.isValid():
        path.append(index.row())
        index = index.parent()
    return tuple(reversed(path))


class _TableCopy(QObject):
    """The copy behaviour of one table (`install_table_copy`); a child of the table, so it goes with it."""

    def __init__(self, view: QAbstractItemView) -> None:
        super().__init__(view)
        self._view = view
        self.copy_action = QAction(COPY_TEXT, view)
        self.copy_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Copy))
        self.copy_action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        self.copy_action.setToolTip("Copy the selected cells with their column headers (the whole table if nothing is selected), tab-separated.")
        self.copy_action.triggered.connect(self.copy)
        self.copy_german_action = QAction(COPY_GERMAN_TEXT, view)
        self.copy_german_action.setToolTip(
            "As Copy, with a decimal comma in the numbers, as \"CSV for Excel (German locale)\" writes them."
        )
        self.copy_german_action.triggered.connect(self.copy_german)
        self.copy_all_action = QAction(COPY_ALL_TEXT, view)
        self.copy_all_action.setToolTip("Copy every row and column shown, with the column headers, tab-separated.")
        self.copy_all_action.triggered.connect(self.copy_all)
        if view.contextMenuPolicy() == Qt.ContextMenuPolicy.ActionsContextMenu and view.actions():
            separator = QAction(view)
            separator.setSeparator(True)
            view.addAction(separator)
        view.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        view.addAction(self.copy_action)
        view.addAction(self.copy_german_action)
        view.addAction(self.copy_all_action)
        view.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        # Ctrl+C reaches the table as a key press, which Qt's item view answers by copying the current
        # cell alone; it is taken here first. Accepting the override keeps a shortcut of the window from
        # taking the key away from the table.
        key_event = event.type() in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress)
        if watched is self._view and key_event and event.matches(QKeySequence.StandardKey.Copy):
            event.accept()
            if event.type() == QEvent.Type.ShortcutOverride:
                return False  # accepted: the key press comes to the table, below
            self.copy()
            return True
        return super().eventFilter(watched, event)

    def copy(self) -> None:
        QGuiApplication.clipboard().setText(table_text(self._view))

    def copy_german(self) -> None:
        QGuiApplication.clipboard().setText(table_text(self._view, decimal_comma=True))

    def copy_all(self) -> None:
        QGuiApplication.clipboard().setText(table_text(self._view, whole=True))


def install_table_copy(view: QAbstractItemView) -> _TableCopy:
    """Give `view` Copy (Ctrl+C, context menu), Copy for Excel (German) and Copy whole table; see the
    module docstring."""
    existing = getattr(view, "_lime_table_copy", None)
    if existing is None:
        existing = view._lime_table_copy = _TableCopy(view)
    return existing
