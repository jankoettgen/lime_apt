"""Every control the user sees takes the mouse (issue #143).

In 0.23.0 the top rows of the Saxey and Correlations tabs (and of Dead time and Succession) did not
respond: the group of a color field that the current scale hides ("Color ±" beside "Color min/max",
or the other way round) is a visible, empty container, and the control row's `FlowLayout` skipped
it without a geometry since #134. It kept the 640 x 480 a widget starts with, at the row's top
left, last in the row's stacking order, and took every click there.

The clicks here go where the user's mouse goes: to the main window's `QWindow` at the control's
position, so that Qt picks the receiver itself (`QWidgetWindow` -> `childAt`). A click sent to the
control (`QTest.mouseClick(control)`, what the other GUI tests do) reaches it whatever lies above it.

Which widget lies under a point is asked of the main window (`QWidget.childAt`), not of
`QApplication.widgetAt`: that first asks Windows which window is topmost there, and a locked screen
or another program's window over the test window answers for it (`None`). After that it is the same
`childAt`.
"""

from __future__ import annotations

import time

import pytest

pytest.importorskip("PySide6")

from gui_helpers import show_at
from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QPushButton,
    QStyle,
    QStyleOptionSpinBox,
    QWidget,
)
from synthetic import make_epos_file
from test_app import _close_widget
from test_panel_alignment import _settle

from lime_apt.app import _busy

RRNG = (
    "[Ions]\nNumber=2\nIon1=Ge\nIon2=Te\n[Ranges]\nNumber=4\n"
    "Range1=69.5000 76.5000 Vol:0.02 Ge:1 Color:DC143C\n"
    "Range2=97.5000 102.0000 Vol:0.05 Ge:1 Te:1 Color:008000\n"
    "Range3=119.5000 130.5000 Vol:0.03 Te:1 Color:32CD32\n"
    "Range4=190.0000 206.0000 Vol:0.05 Ge:1 Te:1 Color:008000\n"
)

CONTROLS = (QAbstractButton, QComboBox, QAbstractSpinBox, QAbstractSlider, QLineEdit)


def _window(tmp_path):
    """A main window with one dataset of multi-hit events (the Saxey tab has pairs to count)."""
    from lime_apt.app.load_worker import Dataset
    from lime_apt.app.main_window import MainWindow
    from lime_apt.io.epos import read_epos
    from lime_apt.io.rrng import read_rrng

    app = QApplication.instance() or QApplication([])
    # Enough single events for the succession tab (with 300 its color range came out NaN), pairs
    # and triples for the Saxey tab.
    make_epos_file(tmp_path / "m.epos", ([1] * 12 + [2, 3]) * 500, seed=0)
    (tmp_path / "m.rrng").write_text(RRNG)
    window = MainWindow()
    try:
        window._on_dataset_loaded(
            Dataset(name="m", epos=read_epos(tmp_path / "m.epos"), ranges=read_rrng(tmp_path / "m.rrng"))
        )
    except BaseException:
        _close_widget(window)
        raise
    return app, window


def _tabs(window):
    return window._view_area.currentWidget()


def _show_tab(app, window, view_class: str):
    tabs = _tabs(window)
    for i in range(tabs.count()):
        if type(tabs.widget(i)).__name__ == view_class:
            tabs.setCurrentIndex(i)
            _settle(app, window)
            return tabs.widget(i)
    raise AssertionError(f"no tab {view_class}")


def _visible_rect(widget: QWidget, window: QWidget) -> QRect:
    """The part of `widget` its parents do not clip (a scroll area's viewport), in `window`'s
    coordinates."""
    rect = QRect(widget.mapTo(window, QPoint(0, 0)), widget.size())
    parent = widget.parentWidget()
    while parent is not None and parent is not window:
        rect &= QRect(parent.mapTo(window, QPoint(0, 0)), parent.size())
        parent = parent.parentWidget()
    return rect & window.rect()


def _covered_controls(window) -> list[str]:
    covered = []
    for control in window.findChildren(QWidget):
        if not isinstance(control, CONTROLS) or not control.isVisible() or not control.isEnabled():
            continue
        if isinstance(control, QLineEdit) and isinstance(control.parentWidget(), (QAbstractSpinBox, QComboBox)):
            continue  # the editor inside a spin or combo box: the box is checked
        rect = _visible_rect(control, window)
        if rect.isEmpty():
            continue  # scrolled out of a scroll area's viewport
        hit = window.childAt(rect.center())
        if hit is control or (hit is not None and control.isAncestorOf(hit)):
            continue
        name = control.text() if isinstance(control, QAbstractButton) else ""
        hit_name = "nothing" if hit is None else f"{type(hit).__name__} at {hit.geometry().getRect()}"
        covered.append(f"{type(control).__name__} {name!r} at {rect.getRect()}: {hit_name}")
    return covered


@pytest.mark.parametrize("size", [None, (1100, 750), (1440, 840)], ids=["minimum", "1100x750", "1440x840"])
def test_every_visible_control_of_every_tab_takes_the_mouse_at_its_centre(tmp_path, size):
    """For every tab, at the window's minimum size and two larger ones: the widget under the centre
    of every visible, enabled control's visible part is that control or a child of it."""
    app, window = _window(tmp_path)
    try:
        if size is None:
            hint = window.minimumSizeHint()
            size = (hint.width(), hint.height())
        show_at(window, *size)
        _settle(app, window)
        tabs = _tabs(window)
        problems = {}
        for i in range(tabs.count()):
            tabs.setCurrentIndex(i)
            view = tabs.widget(i)
            for group in getattr(view, "settings_groups", list)():
                group.set_expanded(True, remember=False)  # their controls are hidden while closed (#113)
            _settle(app, window)
            covered = _covered_controls(window)
            if covered:
                problems[f"{tabs.tabText(i)} ({window.width()} x {window.height()})"] = covered
        assert not problems, problems
    finally:
        _close_widget(window)


def _in_flow_row(control: QWidget, window: QWidget) -> bool:
    """`control` lies in a wrapping control row (`FlowLayout`) that no scroll area holds: a row the
    page shows whole, not one the user scrolls through."""
    from PySide6.QtWidgets import QAbstractScrollArea

    from lime_apt.app._gl_volume_common import FlowLayout

    in_row = False
    parent = control.parentWidget()
    while parent is not None and parent is not window:
        if isinstance(parent, QAbstractScrollArea):
            return False
        in_row = in_row or isinstance(parent.layout(), FlowLayout)
        parent = parent.parentWidget()
    return in_row


def _cut_controls(window) -> list[str]:
    cut = []
    for control in window.findChildren(QWidget):
        if not isinstance(control, CONTROLS) or not control.isVisible():
            continue
        if isinstance(control, QLineEdit) and isinstance(control.parentWidget(), (QAbstractSpinBox, QComboBox)):
            continue
        if not _in_flow_row(control, window):
            continue
        whole = QRect(control.mapTo(window, QPoint(0, 0)), control.size())
        shown = _visible_rect(control, window)
        if shown != whole:
            name = control.text() if isinstance(control, QAbstractButton) else ""
            cut.append(f"{type(control).__name__} {name!r} at {whole.getRect()}, shown {shown.getRect()}")
    return cut


@pytest.mark.parametrize("groups", ["closed", "open"])
def test_every_control_of_a_wrapping_row_is_whole_at_the_minimum_size(tmp_path, groups):
    """Issue #153: at the window's minimum width the last wrapped line of the top control row of
    Multiplicity, Succession and Interface was cut off. For every tab, at the window's minimum size:
    every visible control in a wrapping control row (`FlowLayout`, outside a scroll area) is shown
    whole, not clipped by the row or a container around it. With the settings groups closed (as they
    start) and open. Run under QT_SCALE_FACTOR for 125 and 150 % as well (issue #151)."""
    app, window = _window(tmp_path)
    try:
        hint = window.minimumSizeHint()
        show_at(window, hint.width(), hint.height())
        _settle(app, window)
        tabs = _tabs(window)
        problems = {}
        for i in range(tabs.count()):
            tabs.setCurrentIndex(i)
            view = tabs.widget(i)
            for group in getattr(view, "settings_groups", list)():
                group.set_expanded(groups == "open", remember=False)
            _settle(app, window)
            cut = _cut_controls(window)
            if cut:
                problems[f"{tabs.tabText(i)} ({window.width()} x {window.height()})"] = cut
        assert not problems, problems
    finally:
        _close_widget(window)


# -- real clicks ------------------------------------------------------------------------------------


def _press_release(handle, pos: QPoint) -> None:
    QTest.mouseClick(handle, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos)


def _click(app, widget: QWidget, point: QPoint | None = None) -> None:
    """Press and release at `point` of `widget` (its centre), sent to the main window's `QWindow`:
    Qt delivers it to whatever widget lies there, as for the user's mouse."""
    window = widget.window()
    local = widget.rect().center() if point is None else point
    _press_release(window.windowHandle(), widget.mapTo(window, local))
    app.processEvents()


def _wait_for(app, condition, what, timeout: float = 5.0) -> None:
    """Until `condition()`; `what` (a text, or a function giving it when the wait fails) says what
    did not happen."""
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, what() if callable(what) else what
        app.processEvents()
        time.sleep(0.01)


class _Timeline(QObject):
    """What happened to a main window's activation and to the combo boxes clicked in it, with the time
    since the first `_choose`, for a failure message (issue #146).

    In the Linux workflow (Xvfb, no window manager) the mode list of the Saxey tab opened and closed
    again 7 ms later, the window not active. On xcb a FocusOut does not take the focus away at once:
    it starts a 100 ms timer (`focusInDelay` in `qxcbconnection.cpp`), and only if no FocusIn comes
    first does the focus go to none, the application become inactive and `ApplicationDeactivate`
    close every popup (`closeAllPopups`, Qt 6.11.2). So the line records the window's activation and
    focus (WindowActivate/Deactivate on the window, FocusIn/Out on its `QWindow`), the focus window
    and the application state, beside the presses, shows and hides of the combo box and its list.

    A child of the window: deleted with it, and its signal connections with it."""

    KINDS = (
        QEvent.Type.MouseButtonPress,
        QEvent.Type.MouseButtonDblClick,
        QEvent.Type.Show,
        QEvent.Type.Hide,
        QEvent.Type.WindowActivate,
        QEvent.Type.WindowDeactivate,
        QEvent.Type.FocusIn,
        QEvent.Type.FocusOut,
    )

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self.setObjectName("lime_test_timeline")
        self.start = time.monotonic()
        self.events: list[str] = []
        window.installEventFilter(self)
        window.windowHandle().installEventFilter(self)
        QGuiApplication.instance().applicationStateChanged.connect(self._on_state)
        QGuiApplication.instance().focusWindowChanged.connect(self._on_focus_window)

    @staticmethod
    def of(window: QWidget) -> _Timeline:
        """The window's line, begun at the first call."""
        line = window.findChild(QObject, "lime_test_timeline")
        return line if isinstance(line, _Timeline) else _Timeline(window)

    def add(self, text: str) -> int:
        """Record `text` now; the index of its entry."""
        self.events.append(f"{text} +{time.monotonic() - self.start:.3f} s")
        return len(self.events) - 1

    def eventFilter(self, watched, event) -> bool:
        if event.type() in self.KINDS:
            self.add(f"{type(watched).__name__} {event.type().name}")
        return False

    def _on_state(self, state) -> None:
        self.add(f"ApplicationStateChange {state.name}")

    def _on_focus_window(self, window) -> None:
        self.add(f"focus window {_window_name(window)}")


def _window_name(window) -> str:
    """A `QWindow` by the widget it shows."""
    if window is None:
        return "none"
    for widget in QApplication.topLevelWidgets():
        if widget.windowHandle() is window:
            return type(widget).__name__
    return type(window).__name__


def _activation(window: QWidget) -> str:
    """The window's activation as Qt sees it, for a failure message."""
    return (
        f"active window {window.isActiveWindow()}, focus window {_window_name(QGuiApplication.focusWindow())}, "
        f"application {QGuiApplication.applicationState().name}"
    )


def _activate(app, window: QWidget) -> None:
    """Make `window` the active window and wait until it is (issue #146): without a window manager
    nothing activates it on its own, and a list opened in a window that is not active is closed again
    when the application turns inactive (see `_Timeline`). Under Windows the shown window is active
    already (also on a locked screen, measured 2026-12-18); this changes nothing there."""
    line = _Timeline.of(window)
    line.add("activateWindow")
    window.activateWindow()
    _wait_for(
        app,
        window.isActiveWindow,
        lambda: f"the window did not become active: {_activation(window)}. Timeline: {line.events[-30:]}",
    )


def _row_lines(widget: QWidget) -> int | None:
    """How many lines the wrapping control row holding `widget` has (`FlowLayout`), None if none."""
    from lime_apt.app._gl_volume_common import FlowLayout

    parent = widget.parentWidget()
    while parent is not None:
        layout = parent.layout()
        if isinstance(layout, FlowLayout):
            tops = {
                layout.itemAt(i).geometry().y()
                for i in range(layout.count())
                if not layout.itemAt(i).isEmpty() and not layout.itemAt(i).geometry().isEmpty()
            }
            return len(tops)
        parent = parent.parentWidget()
    return None


def _where(combo: QComboBox) -> str:
    """The combo box on screen (global geometry), its row's lines, and what lies under its centre."""
    window = combo.window()
    point = combo.mapTo(window, combo.rect().center())
    hit = window.childAt(point)
    hit_name = "nothing" if hit is None else type(hit).__name__
    if hit is not None and hit is not combo and not combo.isAncestorOf(hit):
        hit_name += f" at {hit.mapTo(window, QPoint(0, 0)).toTuple()} {hit.size().toTuple()} (not the combo box)"
    top_left = combo.mapToGlobal(QPoint(0, 0))
    return (
        f"combo at {top_left.toTuple()} {combo.size().toTuple()} (global), row lines {_row_lines(combo)}; "
        f"click at {point.toTuple()} in the window, {combo.mapToGlobal(combo.rect().center()).toTuple()} global; "
        f"under it {hit_name}"
    )


def _not_open(combo: QComboBox, line: _Timeline, click: int, before: str) -> str:
    """Why the list of `combo` did not open, as far as the widgets tell (issue #146: in the Linux
    workflow the mode list of the Saxey tab did not open once, after the color scale had been chosen,
    and the message could not tell a click that did not arrive from a list that opened and closed
    again): the combo box and what lay under the click before it and now, whether the combo box got
    the press and the list was shown and hidden (and when), what happened to the window's activation
    before and after the click, whether the row wrapped since the list was last opened, and which
    popup, mouse grabber and focus widget there are."""
    focus = QApplication.focusWidget()
    return (
        f"the list of the combo box did not open ({combo.currentText()!r}). Before the click: {before}. "
        f"Now: {_where(combo)}. Last opened with: {combo.property('lime_test_opened') or 'never'}. "
        f"Events since the click: {line.events[click:]}. Before it: {line.events[max(0, click - 20):click] or 'none'}. "
        f"Enabled {combo.isEnabled()}, {_activation(combo.window())}, "
        f"popup {type(QApplication.activePopupWidget()).__name__}, "
        f"mouse grabber {type(QWidget.mouseGrabber()).__name__}, focus widget "
        f"{'none' if focus is None else type(focus).__name__}{' (the combo box)' if focus is combo else ''}, "
        f"modal {type(QApplication.activeModalWidget()).__name__}, "
        f"double-click interval {QApplication.doubleClickInterval()} ms"
    )


def _choose(app, combo: QComboBox, row: int) -> None:
    """Click the combo box, then entry `row` in the list that opens. The window is made active
    first, as the user's click makes it (`_activate`)."""
    assert 0 <= row < combo.count() and row != combo.currentIndex(), (row, combo.currentIndex())
    popup = combo.view().window()
    line = _Timeline.of(combo.window())
    # The list's own QWindow exists from its first opening on.
    watched = [w for w in (combo, popup, popup.windowHandle()) if w is not None]
    for w in watched:
        w.installEventFilter(line)
    try:
        _activate(app, combo.window())
        before = f"{_where(combo)}; {_activation(combo.window())}"
        click = line.add(f"click on the combo box {combo.currentText()!r}")
        _click(app, combo)
        _wait_for(app, popup.isVisible, lambda: _not_open(combo, line, click, before))
        combo.setProperty("lime_test_opened", before)  # for the message of a later opening that fails
        view = combo.view()
        centre = view.visualRect(view.model().index(row, 0)).center()
        line.add(f"click on entry {row} of the list")
        _press_release(popup.windowHandle(), view.viewport().mapTo(popup, centre))
        _wait_for(app, lambda: not popup.isVisible(), "the list of the combo box did not close")
        assert combo.currentIndex() == row, (combo.currentIndex(), row)
    finally:
        for w in watched:
            w.removeEventFilter(line)


def _up_arrow(spin: QAbstractSpinBox) -> QPoint:
    option = QStyleOptionSpinBox()
    spin.initStyleOption(option)
    return spin.style().subControlRect(
        QStyle.ComplexControl.CC_SpinBox, option, QStyle.SubControl.SC_SpinBoxUp, spin
    ).center()


def _step_up(app, spin: QAbstractSpinBox) -> None:
    before = spin.value()
    _click(app, spin, _up_arrow(spin))
    assert spin.value() > before, (type(spin).__name__, before, spin.value())


def _reset_button(view) -> QPushButton:
    return next(b for b in view.findChildren(QPushButton) if b.text() == "Reset to defaults")


def _idle(app, window):
    _settle(app, window)
    assert _busy._count == 0


def test_the_controls_of_the_saxey_tab_respond_to_clicks(tmp_path):
    """Mode (there and back: the plain Saxey histogram could not be chosen again), color scale,
    decay tracks, "Decay channels" and "Reset to defaults", each clicked where the user clicks."""
    app, window = _window(tmp_path)
    try:
        show_at(window, 1100, 750)
        view = _show_tab(app, window, "SaxeyView")
        view._view_settings.reset()
        _idle(app, window)
        assert view._mode_combo.currentData() == "raw"

        _choose(app, view._mode_combo, view._mode_combo.findData("significance"))
        _idle(app, window)
        assert view._display_mode == "significance"

        colormap = view._colormap_combo
        assert colormap.isVisible()
        other = next(i for i in range(colormap.count()) if i != colormap.currentIndex())
        _choose(app, colormap, other)
        assert view._chosen_colormap() == colormap.itemText(other)
        _idle(app, window)

        _choose(app, view._mode_combo, view._mode_combo.findData("raw"))
        _idle(app, window)
        assert view._display_mode == "raw"

        tracks = view._tracks_checkbox
        shown = tracks.isChecked()
        _click(app, tracks)
        assert tracks.isChecked() is not shown
        _idle(app, window)

        panel = view._decay_panel
        expanded = panel.is_expanded()
        _click(app, panel.header_button())
        assert panel.is_expanded() is not expanded
        _idle(app, window)

        _click(app, _reset_button(view))
        _idle(app, window)
        assert tracks.isChecked() is shown
    finally:
        _close_widget(window)


def test_the_controls_of_the_correlations_tab_respond_to_clicks(tmp_path):
    """Mode, x-axis, bins and the color min and max fields, each clicked where the user clicks."""
    app, window = _window(tmp_path)
    try:
        show_at(window, 1100, 750)
        view = _show_tab(app, window, "CorrelationsView")
        view._view_settings.reset()
        _idle(app, window)

        _choose(app, view._mode_combo, view._mode_combo.findData("pme_profile"))
        _idle(app, window)
        assert view._profile_plot.isVisible() and not view._plot.isVisible()
        _choose(app, view._mode_combo, view._mode_combo.findData("histogram"))
        _idle(app, window)
        assert view._plot.isVisible()

        x_axis = view._field_a_combo
        _choose(app, x_axis, next(i for i in range(x_axis.count()) if i != x_axis.currentIndex()))
        _idle(app, window)

        _step_up(app, view._bins_a_spin)
        _idle(app, window)

        levels = view._color_levels
        for spin in (levels.max_spin, levels.min_spin):
            assert spin.isVisible()
            _step_up(app, spin)
            _idle(app, window)
    finally:
        _close_widget(window)
