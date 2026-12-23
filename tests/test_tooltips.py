"""Tests for `lime_apt.app._tooltips`: one duration for every tooltip of the application."""

from __future__ import annotations

from typing import ClassVar

import pytest
from test_app import _close_widget

pytest.importorskip("PySide6")


class _FakeToolTip:
    """Stands in for `QToolTip` and records what the filter shows."""

    shown: ClassVar[list] = []

    @classmethod
    def showText(cls, pos, text, widget=None, rect=None, msec=-1):
        # The widget's type, not the widget: a class attribute holding the widget kept a view's plot
        # -- and its parentless pyqtgraph menus -- alive after the test (issue #48).
        cls.shown.append({"text": text, "widget": type(widget).__name__, "rect": rect, "msec": msec})


@pytest.fixture
def recorder(monkeypatch):
    """The tooltip filter installed on the application, `QToolTip` replaced by a recorder; the
    filter is removed again afterwards."""
    from PySide6.QtWidgets import QApplication

    from lime_apt.app import _tooltips

    app = QApplication.instance() or QApplication([])
    _FakeToolTip.shown = []
    monkeypatch.setattr(_tooltips, "QToolTip", _FakeToolTip)
    tooltip_filter = _tooltips.install_tooltip_duration(app)
    try:
        yield _FakeToolTip.shown
    finally:
        app.removeEventFilter(tooltip_filter)
        tooltip_filter.deleteLater()


def _ask(widget, x=5, y=5):
    """Send the event Qt sends when the mouse rests at (x, y) of `widget`."""
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtGui import QHelpEvent
    from PySide6.QtWidgets import QApplication

    pos = QPoint(x, y)
    QApplication.sendEvent(widget, QHelpEvent(QEvent.Type.ToolTip, pos, widget.mapToGlobal(pos)))


def test_the_duration_is_ten_seconds_and_a_long_text_gets_forty_ms_per_character_beyond_the_hundredth():
    from lime_apt.app._tooltips import TOOLTIP_MS, tooltip_duration_ms

    assert TOOLTIP_MS == 10_000
    assert tooltip_duration_ms("") == tooltip_duration_ms("x" * 100) == 10_000
    assert tooltip_duration_ms("x" * 101) == 10_040
    assert tooltip_duration_ms("x" * 600) == 10_000 + 40 * 500


def test_a_widgets_tooltip_is_shown_for_the_duration_and_one_without_is_left_to_its_parent(recorder):
    from PySide6.QtWidgets import QPushButton, QWidget

    parent = QWidget()
    parent.setToolTip("of the parent")
    child = QPushButton("child", parent)
    other = QPushButton("other", parent)
    other.setToolTip("of the other")
    parent.resize(200, 100)
    other.move(100, 0)
    try:
        parent.show()
        _ask(other)
        assert [(t["text"], t["msec"]) for t in recorder] == [("of the other", 10_000)]
        recorder.clear()
        _ask(child)  # no tooltip of its own: the parent's, as in Qt
        assert [(t["text"], t["msec"]) for t in recorder] == [("of the parent", 10_000)]
    finally:
        _close_widget(parent)


def test_a_widget_with_no_tooltip_anywhere_shows_nothing(recorder):
    from PySide6.QtWidgets import QPushButton

    button = QPushButton("none")
    try:
        button.show()
        _ask(button)
        assert recorder == []
    finally:
        _close_widget(button)


def test_cells_and_header_sections_of_a_table_show_theirs_for_the_cell_only(recorder):
    from PySide6.QtWidgets import QTableWidget, QTableWidgetItem

    table = QTableWidget(2, 2)
    item = QTableWidgetItem("a")
    item.setToolTip("cell 0,1")
    table.setItem(0, 1, item)
    table.setHorizontalHeaderItem(1, QTableWidgetItem("h"))
    table.horizontalHeaderItem(1).setToolTip("header 1")
    try:
        table.show()
        point = table.visualRect(table.model().index(0, 1)).center()
        _ask(table.viewport(), point.x(), point.y())
        assert len(recorder) == 1 and recorder[0]["text"] == "cell 0,1" and recorder[0]["msec"] == 10_000
        assert recorder[0]["rect"] == table.visualRect(table.model().index(0, 1))  # gone once the mouse leaves the cell
        recorder.clear()
        header = table.horizontalHeader()
        x = header.sectionViewportPosition(1) + 3
        _ask(header.viewport(), x, 3)
        assert [(t["text"], t["msec"]) for t in recorder] == [("header 1", 10_000)]
        recorder.clear()
        empty = table.visualRect(table.model().index(1, 0)).center()
        _ask(table.viewport(), empty.x(), empty.y())  # a cell with no tooltip
        assert recorder == []
    finally:
        _close_widget(table)


def test_the_tooltip_of_a_plot_a_tab_and_a_graphics_item_is_shown_for_the_duration(recorder):
    import pyqtgraph as pg
    from PySide6.QtWidgets import QTabBar

    plot = pg.PlotWidget()
    plot.setToolTip("of the plot")
    tabs = QTabBar()
    tabs.addTab("one")
    tabs.addTab("two")
    tabs.setTabToolTip(1, "of tab two")
    try:
        plot.resize(300, 200)
        plot.show()
        _ask(plot.viewport(), 100, 100)
        assert [(t["text"], t["msec"]) for t in recorder] == [("of the plot", 10_000)]
        recorder.clear()
        tabs.show()
        _ask(tabs, tabs.tabRect(1).center().x(), tabs.tabRect(1).center().y())
        assert [(t["text"], t["rect"], t["msec"]) for t in recorder] == [("of tab two", tabs.tabRect(1), 10_000)]
        recorder.clear()
        _ask(tabs, tabs.tabRect(0).center().x(), tabs.tabRect(0).center().y())
        assert recorder == []
    finally:
        _close_widget(plot)
        _close_widget(tabs)


def test_a_tooltip_shown_from_code_has_the_same_duration(monkeypatch):
    from PySide6.QtCore import QPoint

    from lime_apt.app import _tooltips

    _FakeToolTip.shown = []
    monkeypatch.setattr(_tooltips, "QToolTip", _FakeToolTip)
    _tooltips.show_tooltip(QPoint(1, 2), "short")
    _tooltips.show_tooltip(QPoint(1, 2), "x" * 300)
    assert [t["msec"] for t in _FakeToolTip.shown] == [10_000, 10_000 + 40 * 200]


def test_the_detector_map_of_the_field_view_shows_its_tooltip_for_the_duration(monkeypatch, tmp_path):
    """The one tooltip the application shows from code (a bin of the field map) goes through
    `show_tooltip`, not a `QToolTip.showText` with Qt's own time."""
    from test_field_view import _setup, _start

    from lime_apt.app import _tooltips

    _FakeToolTip.shown = []
    monkeypatch.setattr(_tooltips, "QToolTip", _FakeToolTip)
    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view._pair_combo.setCurrentIndex(0)
        cell = next((ix, iy) for ix in range(view._result.pairs[0].detector.shape[0]) for iy in range(view._result.pairs[0].detector.shape[1]))
        view._set_hover(cell)
        assert len(_FakeToolTip.shown) == 1 and _FakeToolTip.shown[0]["msec"] >= 10_000
        assert _FakeToolTip.shown[0]["text"] == view.bin_text(*cell)
    finally:
        _close_widget(view)


def test_with_the_real_tooltip_the_filter_shows_the_text_and_the_widget_keeps_it():
    """No recorder: Qt's own `QToolTip` shows what the filter hands it. (That it stays for the
    duration is Qt's `showText` with `msecShowTime`; measured in a script, see the report of issue
    #47 -- a test would have to wait 10 s.)"""
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QPushButton, QToolTip

    from lime_apt.app._tooltips import install_tooltip_duration

    app = QApplication.instance() or QApplication([])
    button = QPushButton("real")
    button.setToolTip("shown for real")
    tooltip_filter = install_tooltip_duration(app)
    try:
        button.show()
        QTest.qWait(300)
        _ask(button)
        QTest.qWait(300)
        assert QToolTip.isVisible() and QToolTip.text() == "shown for real"
    finally:
        QToolTip.hideText()
        QTest.qWait(400)  # Qt hides a tip 300 ms after hideText; the leftover guard sees it before
        app.removeEventFilter(tooltip_filter)
        tooltip_filter.deleteLater()
        _close_widget(button)
