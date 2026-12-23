"""Sorting the co-evaporation table by a click on a column header (issue #119).

Numbers sort as numbers (not as text), empty and NaN cells come last in either order, a second click
reverses the order, the sorted column's header carries ▲/▼ like the isosurface feature table's. The
shared cell class is tested on its own as well. Nothing that is exported depends on the table's order
(the table has no export of its own; the matrix export is built from the result).
"""

from __future__ import annotations

import numpy as np
import pytest
from test_app import _close_widget
from test_plot_data import _built
from test_plot_export_views import _app, _dataset, _pump_until_idle

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

HEADERS = ["Species combination", "Observed", "Expected", "Residual", "Enrichment"]


def _open(tmp_path):
    return _built("coevaporation_view", "CoevaporationView", _dataset(tmp_path))


def _shut(view):
    _pump_until_idle(_app())
    _close_widget(view)


def _column(view, column):
    table = view._table
    return [table.item(row, column).text() for row in range(table.rowCount())]


def _number(text):
    text = text.replace("×", "").strip()
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _click(view, column):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    header = view._table.horizontalHeader()
    x = header.sectionViewportPosition(column) + header.sectionSize(column) // 2
    QTest.mouseClick(header.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, QPoint(x, header.height() // 2))
    _app().processEvents()


def test_the_table_starts_as_before_by_descending_absolute_residual(tmp_path):
    view = _open(tmp_path)
    try:
        residual = [abs(_number(text)) for text in _column(view, 3)]
        assert len(residual) > 2
        finite = [value for value in residual if np.isfinite(value)]
        assert finite == sorted(finite, reverse=True)
        assert [view._table.horizontalHeaderItem(c).text() for c in range(5)] == HEADERS  # no arrow yet
    finally:
        _shut(view)


@pytest.mark.parametrize("column", [1, 2, 3, 4])
def test_a_click_sorts_numbers_numerically_and_a_second_click_reverses(tmp_path, column):
    view = _open(tmp_path)
    try:
        _click(view, column)
        first = [_number(text) for text in _column(view, column)]
        finite = [value for value in first if np.isfinite(value)]
        assert len(finite) >= 3
        assert finite == sorted(finite), (column, first)
        assert view._table.horizontalHeaderItem(column).text() == HEADERS[column] + " ▲"
        _click(view, column)
        second = [_number(text) for text in _column(view, column)]
        finite = [value for value in second if np.isfinite(value)]
        assert finite == sorted(finite, reverse=True), (column, second)
        assert view._table.horizontalHeaderItem(column).text() == HEADERS[column] + " ▼"
        # only the sorted column carries an arrow
        others = [view._table.horizontalHeaderItem(c).text() for c in range(5) if c != column]
        assert all("▲" not in text and "▼" not in text for text in others)
    finally:
        _shut(view)


def test_numbers_sort_as_numbers_not_as_text():
    """"9" comes before "10" numerically: a text sort would reverse them."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

    from lime_apt.app._table_sort import NumberItem

    _app()
    for cell in (lambda t, v: NumberItem(t, v), lambda t, v: QTableWidgetItem(t)):
        table = QTableWidget(3, 1)
        try:
            for row, value in enumerate([10, 9, 100]):
                table.setItem(row, 0, cell(str(value), value))
            table.setSortingEnabled(True)
            table.sortItems(0, Qt.SortOrder.AscendingOrder)
            order = [table.item(r, 0).text() for r in range(3)]
            numeric = isinstance(table.item(0, 0), NumberItem)
            assert order == (["9", "10", "100"] if numeric else ["10", "100", "9"])  # text sort: the wrong one
        finally:
            table.setSortingEnabled(False)
            del table


def test_the_species_combination_sorts_as_text(tmp_path):
    view = _open(tmp_path)
    try:
        _click(view, 0)
        texts = _column(view, 0)
        assert texts == sorted(texts)
        assert view._table.horizontalHeaderItem(0).text() == HEADERS[0] + " ▲"
    finally:
        _shut(view)


def test_the_sort_stays_when_the_table_is_filled_again(tmp_path):
    view = _open(tmp_path)
    try:
        _click(view, 2)
        _click(view, 2)  # descending by Expected
        view._on_result(view._last_result)
        values = [_number(text) for text in _column(view, 2)]
        assert values == sorted(values, reverse=True)
        assert view._table.horizontalHeaderItem(2).text() == HEADERS[2] + " ▼"
        assert all(view._table.item(r, 0) is not None for r in range(view._table.rowCount()))
    finally:
        _shut(view)


def test_the_rows_stay_together_when_sorted(tmp_path):
    """A row's cells belong together after a sort: the combination's own observed count is still next to it."""
    view = _open(tmp_path)
    try:
        result = view._last_result
        names = view._last_species_names
        _click(view, 1)
        for row in range(view._table.rowCount()):
            text = view._table.item(row, 0).text()
            observed = int(view._table.item(row, 1).text())
            matches = [
                k for k in range(result.combinations.shape[0])
                if " + ".join(_display(names[s]) for s in result.combinations[k]) == text
            ]
            assert matches and int(result.observed[matches[0]]) == observed
    finally:
        _shut(view)


def _display(name):
    from lime_apt.core.ion_names import species_name

    return species_name(name)


def test_nan_and_empty_cells_come_last_in_either_order():
    from lime_apt.app._table_sort import NumberItem

    _app()
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTableWidget

    table = QTableWidget(5, 1)
    try:
        values = [3.0, float("nan"), 1.0, float("nan"), 2.0]
        for row, value in enumerate(values):
            table.setItem(row, 0, NumberItem("" if np.isnan(value) else f"{value:g}", value, missing_last=True))
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        assert [table.item(r, 0).text() for r in range(5)] == ["1", "2", "3", "", ""]
        table.sortItems(0, Qt.SortOrder.DescendingOrder)
        assert [table.item(r, 0).text() for r in range(5)] == ["3", "2", "1", "", ""]
    finally:
        table.setSortingEnabled(False)
        del table


def test_without_missing_last_nan_sorts_as_the_lowest_number():
    """The feature table's behavior, unchanged: NaN first ascending, last descending."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTableWidget

    from lime_apt.app._table_sort import NumberItem

    _app()
    table = QTableWidget(3, 1)
    try:
        for row, value in enumerate([2.0, float("nan"), 1.0]):
            table.setItem(row, 0, NumberItem("" if np.isnan(value) else f"{value:g}", value))
        table.setSortingEnabled(True)
        table.sortItems(0, Qt.SortOrder.AscendingOrder)
        assert [table.item(r, 0).text() for r in range(3)] == ["", "1", "2"]
        table.sortItems(0, Qt.SortOrder.DescendingOrder)
        assert [table.item(r, 0).text() for r in range(3)] == ["2", "1", ""]
    finally:
        table.setSortingEnabled(False)
        del table


def test_the_feature_table_and_the_co_evaporation_table_share_the_cell_class():
    from lime_apt.app import _table_sort, interface_view

    assert interface_view._NumberItem is _table_sort.NumberItem
    assert interface_view._SORT_ARROWS is _table_sort.SORT_ARROWS


def test_sorting_the_table_changes_nothing_that_is_exported(tmp_path):
    """The table has no export of its own; the exported matrix data come from the result, whatever order
    the table is in (decision of issue #119: unchanged)."""
    view = _open(tmp_path)
    try:
        from lime_apt.app._plot_data import CSV, format_csv, plot_data
        from lime_apt.app._plot_export import exportable_plots

        entry = next(e for e in exportable_plots(view) if e.title == "Co-evaporation matrix")

        def snapshot():
            text = format_csv(entry, plot_data(entry), CSV)
            return [line for line in text.splitlines() if not line.startswith("#")]  # the metadata has the time

        before = snapshot()
        assert len(before) > 3
        _click(view, 1)
        _click(view, 3)
        assert snapshot() == before
    finally:
        _shut(view)


def test_the_header_text_with_its_arrow_is_not_cut_off(tmp_path):
    from PySide6.QtGui import QFontMetrics

    view = _open(tmp_path)
    try:
        for column in (3, 3, 0):
            _click(view, column)
            header = view._table.horizontalHeader()
            text = view._table.horizontalHeaderItem(column).text()
            assert header.sectionSize(column) >= QFontMetrics(header.font()).horizontalAdvance(text), text
    finally:
        _shut(view)
