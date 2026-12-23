"""The tabs of a dataset's views (issue #92): order and groups, icon and name or the icon alone,
tooltips, icons in the colours of the palette, and the remembered active view.

The bar and its widths are tried on a bare `_DatasetTabs` with empty pages, shown as a window of its
own (not the full `MainWindow`); the order, the tooltips and what is remembered
on a window with a dataset.
"""

from __future__ import annotations

import logging

import pytest

pytest.importorskip("PySide6")

from gui_helpers import show_at
from PySide6.QtCore import QPropertyAnimation, QSize, QTimer
from PySide6.QtGui import QColor, QIcon, QPalette
from PySide6.QtWidgets import QApplication, QWidget
from test_app import _close_widget

from lime_apt.app import _view_tabs
from lime_apt.app._tab_icons import TAB_ICONS

# The tabs in the order and groups the issue asks for: (view class, tab title).
EXPECTED = [
    ("MassSpectrumView", "Mass spectrum"),
    ("CompositionView", "Composition"),
    ("MultiplicityView", "Multiplicity"),
    ("PulseStatisticsView", "Pulse statistics"),
    ("DeadTimeView", "Dead time"),
    ("SaxeyView", "Saxey"),
    ("CorrelationsView", "Correlations"),
    ("PairCorrelationView", "Pair correlation"),
    ("CoevaporationView", "Co-evaporation"),
    ("SuccessionView", "Succession"),
    ("FieldView", "Field"),
    ("InterfaceView", "Interface"),
    ("PmeVolumeView", "3D volume"),
]
GROUP_SIZES = [5, 5, 3]  # Spectrum & events, Correlations, Spatial


def _app():
    return QApplication.instance() or QApplication([])


def _bare_tabs():
    from lime_apt.app.main_window import _DatasetTabs

    tabs = _DatasetTabs()
    for spec in _view_tabs.VIEW_TABS:
        tabs.add_view(QWidget(), spec)
    return tabs


def _pump():
    app = _app()
    for _ in range(4):
        app.processEvents()


def _with_bar_width(tabs, width):
    show_at(tabs, width, 200)
    _pump()


def test_the_tabs_are_in_the_order_and_groups_of_the_issue():
    assert [(t.view, t.title) for t in _view_tabs.VIEW_TABS] == EXPECTED
    assert [t.group for t in _view_tabs.VIEW_TABS] == [
        g for g, size in zip(_view_tabs.GROUPS, GROUP_SIZES, strict=True) for _ in range(size)
    ]
    assert _view_tabs.GROUPS == ("Spectrum & events", "Correlations", "Spatial")
    assert _view_tabs.group_starts() == [5, 10]
    # every tab has an icon; the one more is the meta analysis entry above the dataset list (issue #114)
    assert set(_view_tabs.TAB_BY_VIEW) == set(TAB_ICONS) - {"MetaAnalysisView"}


def test_a_dataset_gets_its_tabs_in_that_order_with_an_icon_and_a_tooltip_each(tmp_path):
    from test_window_size import _window_with_dataset

    _unused, window = _window_with_dataset(tmp_path)
    try:
        tabs = window._view_area.widget(0)
        assert [(type(tabs.widget(i)).__name__, tabs.tabText(i)) for i in range(tabs.count())] == EXPECTED
        for i, (view, _title) in enumerate(EXPECTED):
            assert not tabs.tabIcon(i).isNull(), view
            tip = tabs.tabToolTip(i)
            spec = _view_tabs.TAB_BY_VIEW[view]
            assert tip.startswith(spec.name) and len(tip) > len(spec.name) + 20, tip
        assert tabs.tabBar().group_starts() == [5, 10]
    finally:
        _close_widget(window)


def test_a_wide_bar_shows_icon_and_name_and_a_narrow_one_only_the_icons_and_back():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        full, minimum = bar.full_width(), bar.minimumSizeHint().width()
        assert minimum < full - 250  # the icons alone take far less than icons with names

        _with_bar_width(tabs, full + 40)
        assert not bar.icons_only()
        assert all(bar._tab_option(i).text == _view_tabs.VIEW_TABS[i].title for i in range(bar.count()))

        _with_bar_width(tabs, minimum + 4)  # as narrow as the bar allows
        _pump()
        assert bar.icons_only()
        assert bar.width() >= minimum
        assert all(bar._tab_option(i).text == "" for i in range(bar.count()))  # all of them, none cut off
        assert not bar.usesScrollButtons()  # no scrolling
        assert max(bar.tabRect(i).right() for i in range(bar.count())) <= bar.width()
        assert all(not tabs.tabIcon(i).isNull() for i in range(tabs.count()))
        # the titles are still the tabs' texts and every tab still has its tooltip
        assert [tabs.tabText(i) for i in range(tabs.count())] == [t for _, t in EXPECTED]
        assert all(tabs.tabToolTip(i) for i in range(tabs.count()))

        _with_bar_width(tabs, full + 40)  # wide enough again: the names come back
        assert not bar.icons_only()
        assert all(bar._tab_option(i).text for i in range(bar.count()))
    finally:
        _close_widget(tabs)


def test_the_names_go_in_one_step_for_all_tabs_at_the_width_where_they_stop_fitting():
    """Between "all fit" and "icons only" there is no state in which some tabs have a name."""
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        full = bar.full_width()
        for width in (full + 30, full + 12, full + 3, full - 3, full - 12, full - 40):
            _with_bar_width(tabs, width)
            texts = {bool(bar._tab_option(i).text) for i in range(bar.count())}
            assert len(texts) == 1, width
            assert texts == {bar.width() >= full}, (width, bar.width(), full)
    finally:
        _close_widget(tabs)


def test_the_groups_are_set_apart_by_a_gap_and_a_line():
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        _with_bar_width(tabs, bar.full_width() + 40)
        for start in (5, 10):
            gap = bar.content_rect(start).left() - bar.tabRect(start - 1).right()
            assert gap >= 10, (start, gap)
        inside = [bar.content_rect(i).left() - bar.tabRect(i - 1).right() for i in range(1, 13) if i not in (5, 10)]
        assert max(inside) <= 1  # tabs of one group touch
        assert len(bar.separator_positions()) == 2
        assert all(bar.tabRect(s - 1).right() < x < bar.content_rect(s).left() for s, x in zip((5, 10), bar.separator_positions(), strict=True))  # fmt: skip
    finally:
        _close_widget(tabs)


def _icon_color(icon: QIcon, mode, bar) -> tuple:
    image = icon.pixmap(QSize(20, 20), bar.devicePixelRatioF(), mode, QIcon.State.Off).toImage()
    solid = [image.pixelColor(x, y) for x in range(image.width()) for y in range(image.height()) if image.pixelColor(x, y).alpha() > 200]  # fmt: skip
    assert solid
    c = solid[len(solid) // 2]
    return (c.red(), c.green(), c.blue())


@pytest.mark.parametrize("text", [QColor(30, 30, 30), QColor(235, 235, 235)], ids=["light palette", "dark palette"])
def test_the_icons_take_the_text_colour_of_the_palette_also_when_it_changes_and_for_a_disabled_tab(text):
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        _with_bar_width(tabs, 1500)
        palette = QPalette(bar.palette())
        palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.WindowText, text)
        disabled = QColor(120, 40, 40)
        palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, disabled)
        bar.setPalette(palette)
        _pump()
        for index in (0, 6, 12):
            normal = _icon_color(tabs.tabIcon(index), QIcon.Mode.Normal, bar)
            assert normal == pytest.approx(text.getRgb()[:3], abs=3)
            assert _icon_color(tabs.tabIcon(index), QIcon.Mode.Disabled, bar) == pytest.approx(disabled.getRgb()[:3], abs=3)  # fmt: skip
        tabs.setTabEnabled(3, False)
        assert not tabs.tabIcon(3).isNull()
    finally:
        _close_widget(tabs)


def test_the_icon_is_drawn_in_the_text_colour_on_the_bar_itself():
    """What is on the screen, not only what the icon holds: the pixels of the selected and of
    another tab's icon in a picture of the bar."""
    tabs = _bare_tabs()
    try:
        bar = tabs.tabBar()
        text = QColor(250, 20, 20)
        palette = QPalette(bar.palette())
        palette.setColor(QPalette.ColorGroup.Active, QPalette.ColorRole.WindowText, text)
        bar.setPalette(palette)
        tabs.setCurrentIndex(2)
        _with_bar_width(tabs, bar.full_width() + 40)
        image = bar.grab().toImage()
        for index in (2, 4):  # the current tab and another one
            rect = bar.tabRect(index)
            reddish = sum(
                1
                for x in range(int(rect.left() * image.devicePixelRatio()), int(rect.right() * image.devicePixelRatio()))
                for y in range(image.height())
                if image.pixelColor(x, y).red() > 200 and image.pixelColor(x, y).green() < 90
            )
            assert reddish > 20, index
    finally:
        _close_widget(tabs)


def test_the_tab_bar_has_no_animation():
    tabs = _bare_tabs()
    try:
        assert tabs.tabBar().findChildren(QPropertyAnimation) == []
        assert tabs.tabBar().findChildren(QTimer) == []
    finally:
        _close_widget(tabs)


def _open_and_close_with_view(tmp_path, view_name):
    """A window with a dataset, open on `view_name`, closed (which saves what is remembered)."""
    from PySide6.QtGui import QCloseEvent
    from test_app_settings import _load_synthetic_dataset

    from lime_apt.app.main_window import MainWindow

    window = MainWindow()
    try:
        _load_synthetic_dataset(window, tmp_path)
        tabs = window._view_area.currentWidget()
        tabs.setCurrentIndex(tabs.view_index(view_name))
        window.closeEvent(QCloseEvent())
    finally:
        _close_widget(window)


def _open_current_view(tmp_path, name="b.epos"):
    from test_app_settings import _load_synthetic_dataset

    from lime_apt.app.main_window import MainWindow

    window = MainWindow()
    try:
        _load_synthetic_dataset(window, tmp_path, name=name)
        return type(window._view_area.currentWidget().currentWidget()).__name__
    finally:
        _close_widget(window)


@pytest.mark.parametrize("view", ["DeadTimeView", "SaxeyView", "PmeVolumeView"])
def test_the_view_open_last_is_the_one_open_after_a_restart_though_the_order_changed(tmp_path, view):
    """Remembered by class name, not by position: three views that moved with the new order."""
    from lime_apt.app._settings_common import ACTIVE_TAB, ACTIVE_VIEW, make_settings

    _app()
    _open_and_close_with_view(tmp_path, view)
    assert make_settings().value(ACTIVE_VIEW) == view
    assert make_settings().value(ACTIVE_TAB) is None
    assert _open_current_view(tmp_path) == view


@pytest.mark.parametrize(
    ("stored_title", "view"),
    [
        ("Dead-time histogram", "DeadTimeView"),
        ("Saxey correlation", "SaxeyView"),
        ("Correlation histogram", "CorrelationsView"),
        ("Composition", "CompositionView"),
    ],
)
def test_a_title_stored_by_an_earlier_version_still_finds_its_view(tmp_path, stored_title, view):
    """Up to 0.17.0 the title of the tab was stored: a user's last view is not lost, and the next
    save stores the class instead."""
    from lime_apt.app._settings_common import ACTIVE_TAB, ACTIVE_VIEW, make_settings

    _app()
    make_settings().setValue(ACTIVE_TAB, stored_title)
    assert _open_current_view(tmp_path) == view
    # closing the window (here: through the helper that saves) stores the class and drops the title
    _open_and_close_with_view(tmp_path, view)
    assert make_settings().value(ACTIVE_VIEW) == view
    assert make_settings().value(ACTIVE_TAB) is None


def test_the_stored_class_wins_over_an_old_title(tmp_path):
    from lime_apt.app._settings_common import ACTIVE_TAB, ACTIVE_VIEW, make_settings

    _app()
    make_settings().setValue(ACTIVE_TAB, "Composition")
    make_settings().setValue(ACTIVE_VIEW, "FieldView")
    assert _open_current_view(tmp_path) == "FieldView"


def test_an_unknown_stored_view_leaves_the_first_tab(tmp_path):
    from lime_apt.app._settings_common import ACTIVE_VIEW, make_settings

    _app()
    make_settings().setValue(ACTIVE_VIEW, "NoSuchView")
    assert _open_current_view(tmp_path) == "MassSpectrumView"


def test_the_tab_bar_logs_its_widths_at_debug_level(caplog):
    """Issue #92: the width the titles need, the bar's width, the pixel density and the mode chosen are
    logged at DEBUG at every resize, to find out from a user's log why a bar shows icons only."""
    from lime_apt.app._tab_bar import GroupedTabBar

    _app()
    bar = GroupedTabBar()
    try:
        bar.addTab("Mass spectrum")
        caplog.set_level(logging.DEBUG, logger="lime_apt.app._tab_bar")
        bar.show()
        bar.resize(900, 40)
        text = caplog.text
        assert f"full_width={bar.full_width()}" in text and "bar_width=900" in text
        assert "ratio=" in text and "level=large" in text and "large_width=" in text
    finally:
        _close_widget(bar)
