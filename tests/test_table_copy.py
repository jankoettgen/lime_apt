"""Copying a table as text (`app/_table_copy.py`, issue #118): Ctrl+C and the context menu's Copy put the
selected cells with their headers on the clipboard, tab-separated, as shown, without thousands
separators; Copy whole table every row and column shown. Every table of every view has it.

Before, Qt's own Ctrl+C copied the current cell alone, without its header, and no table had a
context menu with Copy.
"""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_plot_export_views import VIEWS, _app

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
)

from lime_apt.app._table_copy import (
    COPY_ALL_TEXT,
    COPY_GERMAN_TEXT,
    COPY_TEXT,
    install_table_copy,
    table_text,
)


def _table() -> QTableWidget:
    """Three columns, four rows: a sorted header with its arrow, numbers as shown with "±" and a
    unit, a thousands separator (narrow space), a tab inside a cell, a check mark."""
    _app()
    table = QTableWidget(4, 3)
    for column, text in enumerate(["Species", "Fraction ▼", "Show"]):
        table.setHorizontalHeaderItem(column, QTableWidgetItem(text))
    rows = [("Al", "12.34 % ± 0.05 %"), ("Co", "1 234 567"), ("Nb\tx", "0.5"), ("CoNb", "n/a")]
    for row, (name, value) in enumerate(rows):
        table.setItem(row, 0, QTableWidgetItem(name))
        table.setItem(row, 1, QTableWidgetItem(value))
        check = QTableWidgetItem()
        check.setFlags(check.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        check.setCheckState(Qt.CheckState.Checked if row % 2 == 0 else Qt.CheckState.Unchecked)
        table.setItem(row, 2, check)
    return table


def test_the_whole_table_as_tab_separated_text_with_its_headers():
    table = _table()
    try:
        assert table_text(table) == (  # nothing selected: the whole table
            "Species\tFraction\tShow\n"
            "Al\t12.34 % ± 0.05 %\ttrue\n"
            "Co\t1234567\tfalse\n"
            "Nb x\t0.5\ttrue\n"
            "CoNb\tn/a\tfalse\n"
        )
        table.setRowHidden(3, True)
        table.setColumnHidden(2, True)
        assert table_text(table, whole=True) == "Species\tFraction\nAl\t12.34 % ± 0.05 %\nCo\t1234567\nNb x\t0.5\n"
    finally:
        _close_widget(table)


def test_the_selected_cells_are_the_rectangle_of_their_rows_and_columns():
    table = _table()
    try:
        table.setRangeSelected(_range(1, 0, 1, 0), True)  # Co, Species
        table.setRangeSelected(_range(2, 1, 2, 1), True)  # 0.5, Fraction
        assert table_text(table) == "Species\tFraction\nCo\t\n\t0.5\n"  # a cell not selected is empty
        assert table_text(table, whole=True).count("\n") == 5
        table.selectRow(0)
        assert table_text(table) == "Species\tFraction\tShow\nAl\t12.34 % ± 0.05 %\ttrue\n"
    finally:
        _close_widget(table)


def _range(top, left, bottom, right):
    from PySide6.QtWidgets import QTableWidgetSelectionRange

    return QTableWidgetSelectionRange(top, left, bottom, right)


def test_a_sorted_table_is_copied_in_the_order_shown():
    table = _table()
    try:
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.DescendingOrder)
        lines = table_text(table).splitlines()
        assert [line.split("\t")[0] for line in lines[1:]] == ["Nb x", "CoNb", "Co", "Al"]
    finally:
        _close_widget(table)


def test_a_tree_is_copied_with_its_opened_rows_below_their_parent():
    _app()
    tree = QTreeWidget()
    try:
        tree.setColumnCount(2)
        tree.setHeaderLabels(["Structure", "Pairs"])
        first = QTreeWidgetItem(["B1", "120"])
        QTreeWidgetItem(first, ["formula a", "100"])
        second = QTreeWidgetItem(["B2", "80"])
        QTreeWidgetItem(second, ["formula b", "70"])
        tree.addTopLevelItems([first, second])
        first.setExpanded(True)
        assert table_text(tree) == "Structure\tPairs\nB1\t120\nformula a\t100\nB2\t80\n"
        tree.setCurrentItem(second)
        assert table_text(tree) == "Structure\tPairs\nB2\t80\n"
    finally:
        _close_widget(tree)


def test_ctrl_c_and_the_context_menu_copy_to_the_clipboard():
    from test_about import _require_clipboard

    _require_clipboard()
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtTest import QTest

    table = _table()
    try:
        copy = install_table_copy(table)
        assert install_table_copy(table) is copy  # once per table
        assert table.contextMenuPolicy() == Qt.ContextMenuPolicy.ActionsContextMenu
        assert [a.text() for a in table.actions()] == [COPY_TEXT, COPY_GERMAN_TEXT, COPY_ALL_TEXT]
        table.show()
        table.setFocus()
        table.selectRow(1)
        QTest.keyClick(table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        assert QGuiApplication.clipboard().text() == "Species\tFraction\tShow\nCo\t1234567\tfalse\n"
        copy.copy_all_action.trigger()
        assert QGuiApplication.clipboard().text().count("\n") == 5
    finally:
        _close_widget(table)


def test_ctrl_c_copies_the_selection_once_without_the_windows_clipboard(monkeypatch):
    """The key path alone, with a stand-in for the clipboard (the Windows one can be locked by another
    process, which skips the test above): Ctrl+C copies the selected row once, not Qt's current cell."""
    from PySide6.QtTest import QTest

    from lime_apt.app import _table_copy

    copied = []

    class _Clipboard:
        def setText(self, text):
            copied.append(text)

    class _Application:
        @staticmethod
        def clipboard():
            return _Clipboard()

    monkeypatch.setattr(_table_copy, "QGuiApplication", _Application)
    table = _table()
    try:
        install_table_copy(table)
        table.show()
        table.setFocus()
        table.selectRow(2)
        QTest.keyClick(table, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
        assert copied == ["Species\tFraction\tShow\nNb x\t0.5\ttrue\n"]
    finally:
        _close_widget(table)


def test_a_table_with_actions_of_its_own_keeps_them_first():
    from PySide6.QtGui import QAction

    _app()
    tree = QTreeWidget()
    try:
        tree.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
        tree.addAction(QAction("Count this formula exactly", tree))
        install_table_copy(tree)
        actions = tree.actions()
        assert [a.text() for a in actions] == ["Count this formula exactly", "", COPY_TEXT, COPY_GERMAN_TEXT, COPY_ALL_TEXT]
        assert actions[1].isSeparator()
    finally:
        _close_widget(tree)


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_every_table_of_every_view_can_be_copied(module, name):
    import importlib

    from PySide6.QtWidgets import QTableView, QTreeView

    _app()
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    try:
        tables = view.findChildren(QTableView) + view.findChildren(QTreeView)
        missing = [t.objectName() or type(t).__name__ for t in tables if getattr(t, "_lime_table_copy", None) is None]
        assert not missing, f"{name}: tables without Copy: {missing}"
    finally:
        _close_widget(view)


def test_copy_for_excel_german_writes_the_numbers_with_a_decimal_comma(monkeypatch):
    """As Copy, the numbers of the cells with a decimal comma, by the helper "CSV for Excel (German
    locale)" uses; a point that is not between two digits, and the headers' text, stay."""
    from lime_apt.app import _table_copy
    from lime_apt.app._plot_data import with_decimal_comma

    assert with_decimal_comma("12.34 % ± 0.05 %") == "12,34 % ± 0,05 %"
    assert with_decimal_comma("1.5e-07, m/n. 3.") == "1,5e-07, m/n. 3."
    copied = []

    class _Clipboard:
        def setText(self, text):
            copied.append(text)

    class _Application:
        @staticmethod
        def clipboard():
            return _Clipboard()

    monkeypatch.setattr(_table_copy, "QGuiApplication", _Application)
    table = _table()
    try:
        install_table_copy(table).copy_german_action.trigger()
        assert copied == [
            (
                "Species\tFraction\tShow\n"
                "Al\t12,34 % ± 0,05 %\ttrue\n"
                "Co\t1234567\tfalse\n"
                "Nb x\t0,5\ttrue\n"
                "CoNb\tn/a\tfalse\n"
            )
        ]
        assert table_text(table, decimal_comma=True) == copied[0]
    finally:
        _close_widget(table)
