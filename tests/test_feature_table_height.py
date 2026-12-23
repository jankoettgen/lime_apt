"""Isosurface mode: the feature table is as high as its rows need, the proxigram has the rest, and
at least 200 px where the panel has the room for it (issue #146).

The panel is the side of the splitter beside the 3D image; 350 px is its height in a main window of
1100 x 700. No dataset is needed: the table is filled with made-up features.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from gui_helpers import show_at
from test_app import _close_widget

PANEL = 350  # the side panel's height at 1100 x 700
TARGET = 200
FONTS = [None, ("Verdana", 11)]
FONT_IDS = ["app-font", "fusion-verdana-11"]


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def font(request):
    from PySide6.QtGui import QFont, QFontInfo

    app = _app()
    style, app_font = app.style().name(), app.font()
    if request.param is not None:
        if QFontInfo(QFont(*request.param)).family() != request.param[0]:
            pytest.skip(f"no {request.param[0]} here")
        app.setStyle("fusion")
        app.setFont(QFont(*request.param))
    yield request.param
    app.setStyle(style)
    app.setFont(app_font)


def _feature(label: int):
    return SimpleNamespace(
        label=label, n_voxels=1000 - label, volume_nm3=8000.0 - label, n_ions=50000 - label,
        centroid=(22.0, 30.0, 58.0), touches_edge=True, mean_inside=0.591,
    )  # fmt: skip


def _settle(app) -> None:
    from PySide6.QtTest import QTest

    for _ in range(4):
        QTest.qWait(20)
        app.processEvents()


def _fill(view, n: int) -> None:
    view._populate_feature_table(SimpleNamespace(features=[_feature(i + 1) for i in range(n)]))
    view._iso_info_label.setText(f"Features: {n} of at least 10 voxels, {n} touching the edge (\"cut\"). Voxels that count: 25 644 of the specimen's 44 207 (58%).")
    _settle(_app())


def _view_with_panel(height: int):
    """An isosurface view, shown so that its side panel is `height` px high."""
    from lime_apt.app.interface_view import InterfaceView

    app = _app()
    view = InterfaceView()
    view._mode_combo.setCurrentIndex(view._mode_combo.findData("isosurface"))
    show_at(view, 922, 700)
    _fill(view, 2)
    panel = view._feature_panel.parentWidget()
    show_at(view, 922, view.height() + height - panel.height())
    _settle(app)
    return view, panel


def _rows_visible(table) -> int:
    height = table.viewport().height()
    return sum(1 for r in range(table.rowCount()) if 0 <= table.rowViewportPosition(r) and table.rowViewportPosition(r) + table.rowHeight(r) <= height)


@pytest.mark.parametrize("font", FONTS, ids=FONT_IDS, indirect=True)
@pytest.mark.parametrize("n", [2, 10, 50])
def test_one_plot_has_200_px_at_the_start_size_and_the_table_two_rows(n, font):
    view, panel = _view_with_panel(PANEL)
    try:
        _fill(view, n)
        table = view._feature_table
        assert panel.height() == PANEL
        # a wider and taller font takes a few px more for the label, the buttons and the rows
        assert view._side_widget.height() >= (TARGET if font is None else TARGET - 12), view._side_widget.height()
        assert _rows_visible(table) >= (2 if font is None else 1), table.viewport().height()
        assert table.horizontalScrollBar().maximum() == 0, "a horizontal scroll bar"
        if n == 2 and font is None:
            assert table.verticalScrollBar().maximum() == 0
    finally:
        _close_widget(view)


@pytest.fixture
def small_fusion(request):
    """The application's font as it is, or Fusion with it at 7 pt: there the rows need less than the
    table's minimum size hint (70 px in Fusion)."""
    app = _app()
    style, app_font = app.style().name(), app.font()
    if request.param:
        small = app.font()
        small.setPointSize(7)
        app.setStyle("fusion")
        app.setFont(small)
    yield
    app.setStyle(style)
    app.setFont(app_font)


@pytest.mark.parametrize("small_fusion", [False, True], ids=["app-font", "fusion-7pt"], indirect=True)
def test_with_room_the_table_is_as_high_as_its_rows_and_the_plot_has_the_rest(small_fusion):
    view, _panel = _view_with_panel(600)
    try:
        table = view._feature_table
        for n in (1, 2, 5):
            _fill(view, n)
            need = table.horizontalHeader().height() + n * table.rowHeight(0) + 2 * table.frameWidth()
            assert table.height() == need, (n, table.height(), need)
            assert view._side_widget.height() > TARGET
        _fill(view, 50)
        assert view._side_widget.height() == TARGET and _rows_visible(table) >= 3
    finally:
        _close_widget(view)


def test_in_a_low_window_both_give_way_and_the_minimum_size_does_not_change():
    view, _panel = _view_with_panel(230)
    try:
        table = view._feature_table
        _fill(view, 50)
        header = table.horizontalHeader().height()
        assert header < table.height() and view._side_widget.height() < TARGET
        assert view._side_widget.height() > table.height()
        with_many = view.minimumSizeHint()
        _fill(view, 0)
        assert view.minimumSizeHint().height() == with_many.height()
    finally:
        _close_widget(view)


def test_clicking_rows_does_not_move_the_table():
    view, _panel = _view_with_panel(PANEL)
    try:
        _fill(view, 10)
        heights = (view._side_widget.height(), view._feature_table.height())
        for row in (0, 1):
            view._feature_table.selectRow(row)
            _settle(_app())
            assert (view._side_widget.height(), view._feature_table.height()) == heights
    finally:
        _close_widget(view)


@pytest.mark.parametrize("font", FONTS, ids=FONT_IDS, indirect=True)
def test_two_stacked_plots_take_what_there_is_and_their_y_numbers_do_not_overlap(font):
    from PySide6.QtGui import QPainter, QPicture

    view, _panel = _view_with_panel(PANEL)
    try:
        _fill(view, 10)
        view._set_plots_shown(True, True)
        view._proxigram_plot.setYRange(0.0, 0.65, padding=0)
        view._concentration_plot.setYRange(0.0, 55.0, padding=0)
        _settle(_app())
        assert view._side_widget.height() >= TARGET - (0 if font is None else 12)
        for plot in (view._proxigram_plot, view._concentration_plot):
            axis = plot.getAxis("left")
            picture = QPicture()
            painter = QPainter(picture)
            try:
                if axis.style["tickFont"] is not None:
                    painter.setFont(axis.style["tickFont"])
                texts = axis.generateDrawSpecs(painter)[2]
                line = painter.fontMetrics().height()
            finally:
                painter.end()
            centers = sorted(rect.center().y() for rect, _flags, _text in texts)
            assert len(centers) >= 2, (axis.size().height(), centers)
            assert min(b - a for a, b in itertools.pairwise(centers)) >= 0.9 * line, (axis.size().height(), centers, line)
    finally:
        _close_widget(view)


def test_plane_mode_keeps_its_split():
    view, panel = _view_with_panel(PANEL)
    try:
        view._mode_combo.setCurrentIndex(view._mode_combo.findData("plane"))
        _settle(_app())
        assert view._side_widget.height() > 0.6 * panel.height()
        assert view._feature_panel.isHidden()
    finally:
        _close_widget(view)
