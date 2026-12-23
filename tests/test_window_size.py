"""The main window must fit on a small screen (issue #50 follow-up).

The successor matrix view once pinned the main window's minimum height at 926 points, above the
850 points of a 1472 x 850 screen: Qt could not set the geometry and warned at every start. These
tests keep every tab's contribution to the window's minimum size below a fixed limit, and keep the
restored geometry on the screen.
"""

from __future__ import annotations

import pytest
from test_app import _close_widget, _pump_events
from test_succession_view import RRNG, _write_epos

pytest.importorskip("PySide6")

from lime_apt.app._layout_metrics import GAP, OUTER_MARGIN

# What the window's minimum size was before the successor matrix view (largest over all tabs, shown
# at 1200 x 800: 803 wide for the Saxey plot, 344 high for the composition table) plus a little room.
# Far below an ordinary laptop screen; the limit may be raised to at most 1000 x 650.
MAX_MIN_WIDTH = 850
# 450, not 400, since issue #153: a minimum height counts the lines a wrapping control row takes at the
# width it has (before, Qt gave the row one line and the others were cut off). The Succession view on
# its own at 420 px wide asks for 378 px, the window's surround added 423.
MAX_MIN_HEIGHT = 450
# What the window adds to a tab's own minimum size: left column and tab bar (measured natively:
# 118 x 33 until issue #134, the column 113 px and its splitter handle 5). Since #134 the column is
# 95 px at least, the handle `GAP` and the content `OUTER_MARGIN` from the window's edges.
_WINDOW_SURROUND = (95 + GAP + 2 * OUTER_MARGIN, 33 + 2 * OUTER_MARGIN)


def _window_with_dataset(tmp_path):
    from PySide6.QtWidgets import QApplication

    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    _write_epos(tmp_path / "m.epos", n_events=3000)
    (tmp_path / "m.rrng").write_text(RRNG)
    window = MainWindow()
    try:
        window._on_dataset_loaded(
            Dataset(
                name="m",
                epos=read_epos(tmp_path / "m.epos"),
                ranges=read_rrng(tmp_path / "m.rrng"),
            )
        )
        # the views start background workers in `set_dataset`; deliver their queued `finished`
        # signals, or the shared busy count stays raised for the next test (see test_app.py)
        _pump_events(app, seconds=2.0)
    except BaseException:
        _close_widget(window)
        raise
    return app, window


def test_no_tab_raises_the_main_windows_minimum_size_above_the_limit(tmp_path):
    """Every tab of a dataset with ranges: what it asks of the main window (its `minimumSizeHint`,
    which `_CurrentPageSizeMixin` passes up) stays within the limit minus the window's own
    surroundings (the left column and the tab bar, measured with the window shown, `_WINDOW_SURROUND`). The
    window itself is not shown: that is avoided in tests. The
    message names the tabs that break the limit."""
    _app, window = _window_with_dataset(tmp_path)
    try:
        tabs = window._view_area.widget(0)
        assert tabs.count() >= 12  # all of them, the successor matrix view among them
        too_big = []
        for index in range(tabs.count()):
            hint = tabs.widget(index).minimumSizeHint()
            width, height = (
                hint.width() + _WINDOW_SURROUND[0],
                hint.height() + _WINDOW_SURROUND[1],
            )
            if width > MAX_MIN_WIDTH or height > MAX_MIN_HEIGHT:
                too_big.append(f"{tabs.tabText(index)!r}: {width} x {height}")
        assert not too_big, (
            f"the window's minimum size must stay within {MAX_MIN_WIDTH} x {MAX_MIN_HEIGHT}; "
            "these tabs raise it above: " + "; ".join(too_big)
        )
    finally:
        _close_widget(window)


def test_no_tab_raises_the_minimum_above_the_limit_with_the_explanation_expanded(tmp_path, monkeypatch):
    """The same with every view's explanation band expanded (the band is a fixed middle height, nine
    lines, whatever the text; `_explanation_common.BODY_LINES`): the band adds to a tab's minimum
    height, and the limit still has to hold. The message names the tabs that break it."""
    import lime_apt.app._explanation_common as explanation_common

    monkeypatch.setattr(explanation_common, "_expanded", True)
    _app, window = _window_with_dataset(tmp_path)
    try:
        tabs = window._view_area.widget(0)
        too_big, sizes = [], []
        for index in range(tabs.count()):
            hint = tabs.widget(index).minimumSizeHint()
            width, height = hint.width() + _WINDOW_SURROUND[0], hint.height() + _WINDOW_SURROUND[1]
            sizes.append(f"{tabs.tabText(index)!r}: {width} x {height}")
            if width > MAX_MIN_WIDTH or height > MAX_MIN_HEIGHT:
                too_big.append(f"{tabs.tabText(index)!r}: {width} x {height}")
        print("\n".join(sizes))
        assert not too_big, (
            f"the window's minimum size must stay within {MAX_MIN_WIDTH} x {MAX_MIN_HEIGHT} "
            "with the explanation expanded; these tabs raise it above: " + "; ".join(too_big)
        )
    finally:
        _close_widget(window)


def test_the_dataset_tabs_report_the_tab_bar_and_frame_with_the_current_page():
    """`_DatasetTabs` reports the current page's minimum size *and* what the tab widget adds to it:
    the tab bar and the frame. Without them (issue #54) a window at its smallest size gave the page
    about 30 px less than its own minimum. The same as Qt's `QTabWidget.minimumSizeHint`, which
    takes the largest page, for a widget whose only page is the current one."""
    from PySide6.QtWidgets import QApplication, QTabWidget, QVBoxLayout, QWidget

    from lime_apt.app._tab_bar import GroupedTabBar
    from lime_apt.app.main_window import _DatasetTabs

    QApplication.instance() or QApplication([])

    def page(width, height):
        # a page with a layout, like every view: its minimum size hint comes from the content
        widget = QWidget()
        content = QWidget()
        content.setMinimumSize(width, height)
        QVBoxLayout(widget).addWidget(content)
        return widget

    tabs = _DatasetTabs()
    plain = QTabWidget()
    plain.setTabBar(GroupedTabBar())  # the same bar: what is compared is page + bar + frame, not the bar's height
    plain.setUsesScrollButtons(False)
    try:
        tabs.addTab(page(300, 200), "small")
        tabs.addTab(page(500, 400), "large")
        plain.addTab(page(300, 200), "small")
        # the one page, the same hint as a tab widget made the Qt way
        assert tabs.minimumSizeHint() == plain.minimumSizeHint()
        assert tabs.sizeHint() == plain.sizeHint()
        # more than the page's own, by the tab bar (and the frame)
        assert tabs.minimumSizeHint().height() >= 200 + tabs.tabBar().minimumSizeHint().height()
        # and it still follows the current page, not the largest one
        tabs.setCurrentIndex(1)
        assert tabs.minimumSizeHint().height() >= 400 + tabs.tabBar().minimumSizeHint().height()
        tabs.setCurrentIndex(0)
        assert tabs.minimumSizeHint().height() < 400
    finally:
        _close_widget(tabs)
        _close_widget(plain)


def test_every_page_gets_at_least_its_own_minimum_in_the_smallest_window(tmp_path):
    """The smallest window the layout allows gives every view at least its own `minimumSizeHint`
    (issue #54: the page got 6 px less in width and 30 px less in height -- the frame and the tab
    bar --, so the field view's caveat line was cut off and its expanded explanation band was 13 px
    high, not two lines), also with every explanation band expanded. The dataset's tab widget is
    put into a bare main window and shown there: the full main window is not shown in tests."""
    from PySide6.QtWidgets import QMainWindow

    import lime_apt.app._explanation_common as explanation_common

    app, window = _window_with_dataset(tmp_path)
    explanation_common._expanded = True  # restored in the finally block
    host = QMainWindow()
    tabs = window._view_area.widget(0)
    try:
        host.setCentralWidget(tabs)
        tabs.show()  # a widget that changed its parent stays hidden
        host.show()
        _pump_events(app, seconds=0.5)
        too_small = []
        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            for card in tabs.currentWidget().findChildren(explanation_common.CollapsibleExplanation):
                card._apply_state(True)
            _pump_events(app, seconds=0.3)  # the window's minimum follows the page now shown
            host.resize(1, 1)  # the layout raises it to the smallest size it allows
            _pump_events(app, seconds=0.4)
            page = tabs.currentWidget()
            minimum = page.minimumSizeHint()
            if page.width() < minimum.width() or page.height() < minimum.height():
                too_small.append(
                    f"{tabs.tabText(index)!r}: page {page.width()} x {page.height()}, "
                    f"minimum {minimum.width()} x {minimum.height()}"
                )
        assert not too_small, "pages that get less than their own minimum: " + "; ".join(too_small)
    finally:
        explanation_common._expanded = False
        host.hide()
        window._view_area.addWidget(host.takeCentralWidget())  # back where it was: deleted with the window
        _close_widget(host)
        _close_widget(window)


@pytest.mark.parametrize(
    "size", [(1500, 800), (900, 500), (560, 1200), (420, 300), (700, 260)]
)
def test_the_successor_view_keeps_its_minimum_size_small_at_every_window_size(
    tmp_path, size
):
    """Shown on its own and resized, wide, narrow, tall or small, the view asks for no more than the
    limit allows (the matrix and the field scroll), and the matrix keeps a usable side."""
    from test_succession_view import _settle_square, _setup, _start

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view.resize(*size)
        _settle_square(view, app)
        hint = view.minimumSizeHint()
        assert hint.width() <= MAX_MIN_WIDTH - _WINDOW_SURROUND[0], hint
        assert hint.height() <= MAX_MIN_HEIGHT - _WINDOW_SURROUND[1], hint
        # whatever the room: the plot is not squeezed below a usable side
        assert view._matrix_plot.getViewBox().geometry().height() >= 150
    finally:
        _close_widget(view)


def test_the_successor_view_scrolls_when_the_field_does_not_fit(tmp_path):
    """In a window too short for the matrix and the field the area is taller than its viewport
    (a vertical scroll bar), not the view taller than the window."""
    from test_succession_view import _settle_square, _setup, _start

    app, dataset, view = _setup(tmp_path)
    try:
        _start(app, dataset, view)
        view.resize(560, 420)
        _settle_square(view, app)
        scroll = view._matrix_scroll
        assert view.height() <= 420 + 1
        assert view._matrix_area.height() > scroll.viewport().height()
        assert scroll.verticalScrollBar().maximum() > 0
        # scrolled to the end, the whole field is reachable
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        bottom = view._detail_panel.mapTo(
            scroll.viewport(), view._detail_panel.rect().bottomLeft()
        ).y()
        assert bottom <= scroll.viewport().height() + 1
    finally:
        _close_widget(view)
