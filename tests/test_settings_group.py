"""The collapsible settings groups (`app/_settings_group.py`, issue #113): the component on its own.

The three views that use it (Field, Interface, 3D PME) are tested in `test_settings_groups_views.py`.
"""

from __future__ import annotations

import pytest
from test_app import _close_widget

pytest.importorskip("PySide6")

# The brand's light green on a light header reaches 4.1:1 only, short of 4.5 (4.5 on pure white): the
# component darkens it a little.
LIGHT = {"window": (243, 243, 243), "text": (0, 0, 0), "highlight": (100, 127, 62)}
DARK = {"window": (32, 32, 32), "text": (255, 255, 255), "highlight": (143, 183, 70)}
# A Windows contrast theme: black and white, the selection color cannot be read on the window.
CONTRAST = {"window": (0, 0, 0), "text": (255, 255, 255), "highlight": (0, 0, 128), "contrast_theme": True}


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class _Panel:
    """A panel with one group "Region" (a check box and a spin box) beside a main-row control, the
    summary being computed from them with the spin box's default at 4.0."""

    def __init__(self, view_name="DemoView", available=True):
        from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel

        from lime_apt.app._settings_group import Part, SettingsPanel

        _app()
        self.panel = SettingsPanel(view_name)
        self.main_spin = QDoubleSpinBox(self.panel)
        main = QHBoxLayout()
        main.addWidget(QLabel("Threshold:", self.panel))
        main.addWidget(self.main_spin)
        self.panel.set_main_row(main)
        self.check = QCheckBox("Restrict to region", self.panel)
        self.margin = QDoubleSpinBox(self.panel)
        self.margin.setValue(4.0)
        row = QHBoxLayout()
        row.addWidget(self.check)
        row.addWidget(QLabel("Margin:", self.panel))
        row.addWidget(self.margin)

        def summary():
            return [
                Part("on" if self.check.isChecked() else "off", self.check.isChecked()),
                Part(f"margin {self.margin.value():.1f} nm", self.margin.value() != 4.0),
            ]

        self.group = self.panel.add_group("region", "Region", summary, [row], watch=[self.check, self.margin])
        self.group.set_available(available)

    def close(self):
        _close_widget(self.panel)


def _click(widget):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    QTest.mouseClick(widget, Qt.MouseButton.LeftButton)


def test_a_group_is_closed_by_default_and_its_controls_are_hidden():
    demo = _Panel()
    try:
        demo.panel.show()
        assert not demo.group.is_expanded()
        assert demo.group.header.isVisible()
        assert not demo.group.body.isVisible()
        assert not demo.check.isVisible() and not demo.margin.isVisible()
        assert demo.main_spin.isVisible()  # the main row is always there
    finally:
        demo.close()


def test_a_click_on_the_header_opens_and_closes_the_group():
    demo = _Panel()
    try:
        demo.panel.show()
        _click(demo.group.header)
        assert demo.group.is_expanded() and demo.group.body.isVisible()
        assert demo.check.isVisible() and demo.margin.isVisible()
        _click(demo.group.header)
        assert not demo.group.is_expanded() and not demo.check.isVisible()
    finally:
        demo.close()


@pytest.mark.parametrize("key", ["Key_Space", "Key_Return", "Key_Enter"])
def test_the_keyboard_opens_and_closes_the_group_from_the_header(key):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    demo = _Panel()
    try:
        demo.panel.show()
        header = demo.group.header
        assert header.focusPolicy() == Qt.FocusPolicy.StrongFocus  # reachable with Tab
        header.setFocus()
        QTest.keyClick(header, getattr(Qt.Key, key))
        assert demo.group.is_expanded()
        QTest.keyClick(header, getattr(Qt.Key, key))
        assert not demo.group.is_expanded()
    finally:
        demo.close()


def test_the_arrow_keys_open_and_close_as_well():
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    demo = _Panel()
    try:
        demo.panel.show()
        header = demo.group.header
        QTest.keyClick(header, Qt.Key.Key_Left)  # closed already: nothing
        assert not demo.group.is_expanded()
        QTest.keyClick(header, Qt.Key.Key_Right)
        assert demo.group.is_expanded()
        QTest.keyClick(header, Qt.Key.Key_Left)
        assert not demo.group.is_expanded()
    finally:
        demo.close()


def test_the_header_is_named_for_assistive_technology_with_its_summary_and_state():
    demo = _Panel()
    try:
        assert demo.group.header.accessibleName() == "Region"
        assert "Region: off, margin 4.0 nm" in demo.group.header.accessibleDescription()
        assert "closed" in demo.group.header.accessibleDescription()
        demo.group.set_expanded(True)
        assert "open" in demo.group.header.accessibleDescription()
    finally:
        demo.close()


def test_the_summary_shows_the_current_values_and_marks_what_differs_from_the_default():
    demo = _Panel()
    try:
        assert demo.group.summary_text() == "Region: off, margin 4.0 nm"
        assert demo.group.changed_parts() == []
        demo.margin.setValue(6.5)
        assert demo.group.summary_text() == "Region: off, margin 6.5 nm"
        assert demo.group.changed_parts() == ["margin 6.5 nm"]
        demo.check.setChecked(True)
        assert demo.group.summary_text() == "Region: on, margin 6.5 nm"
        assert demo.group.changed_parts() == ["on", "margin 6.5 nm"]
        demo.margin.setValue(4.0)
        demo.check.setChecked(False)
        assert demo.group.changed_parts() == []  # back at the defaults
        assert "Differs from the default" not in demo.group.header.toolTip()
    finally:
        demo.close()


def test_the_summary_follows_a_change_while_the_group_is_open_or_closed_and_a_tooltip_lists_it():
    demo = _Panel()
    try:
        demo.margin.setValue(7.0)
        assert "Differs from the default: margin 7.0 nm." in demo.group.header.toolTip()
        demo.group.set_expanded(True)
        demo.margin.setValue(8.0)
        assert demo.group.summary_text() == "Region: off, margin 8.0 nm"
    finally:
        demo.close()


def test_a_summary_too_long_for_its_header_drops_unchanged_values_first_never_a_changed_one():
    from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout

    from lime_apt.app._settings_group import Part, SettingsPanel

    _app()
    panel = SettingsPanel("DemoView")
    try:
        spin = QDoubleSpinBox(panel)
        row = QHBoxLayout()
        row.addWidget(spin)

        def summary():
            return [Part("a rather long unchanged value"), Part("another long unchanged value"),
                    Part(f"changed {spin.value():.0f}", spin.value() != 0)]  # fmt: skip

        group = panel.add_group("g", "Group", summary, [row], watch=[spin])
        spin.setValue(3)
        text = group.header._text
        text.resize(260, 20)
        parts, dropped = text.shown(260)
        assert [p.text for p in parts] == ["changed 3"] and dropped
        assert group.shown_text() == "Group: changed 3, …"
        text.resize(900, 20)  # room enough: everything is shown
        assert not text.shown(900)[1] and len(text.shown(900)[0]) == 3
        assert group.summary_text() == (
            "Group: a rather long unchanged value, another long unchanged value, changed 3"
        )  # the tooltip and tests always have the whole summary
    finally:
        _close_widget(panel)


def test_a_header_is_never_wider_than_the_limit_so_a_strip_of_them_wraps():
    from lime_apt.app._settings_group import MAX_HEADER_WIDTH, Part, SettingsPanel

    _app()
    panel = SettingsPanel("DemoView")
    try:
        from PySide6.QtWidgets import QHBoxLayout, QLabel

        row = QHBoxLayout()
        row.addWidget(QLabel("x", panel))
        group = panel.add_group("g", "G", lambda: [Part("value " * 80)], [row])
        assert group.header.sizeHint().width() == MAX_HEADER_WIDTH  # asks for the limit, not for the whole text
        assert group.header.minimumSizeHint().width() < 100  # and can be laid out narrower
    finally:
        _close_widget(panel)


@pytest.mark.parametrize("scheme", [LIGHT, DARK, CONTRAST], ids=["light", "dark", "contrast"])
def test_a_changed_value_is_readable_in_both_schemes_and_in_a_contrast_theme(scheme, monkeypatch):
    """At least 4.5:1 against the header's own background, whatever the palette's selection color
    (a shade of it where it cannot be read as it is); in a contrast theme (the system prescribes
    its colors) the text color, and the bold of the changed value is what marks it."""
    from lime_apt.app import _settings_group

    monkeypatch.setattr(_settings_group, "high_contrast_active", lambda: bool(scheme.get("contrast_theme")))
    from PySide6.QtGui import QColor, QPalette

    from lime_apt.app._brand import contrast_ratio
    from lime_apt.app._settings_group import MIN_CONTRAST

    demo = _Panel()
    try:
        palette = QPalette()
        palette.setColor(QPalette.ColorRole.Window, QColor(*scheme["window"]))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(*scheme["text"]))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(*scheme["highlight"]))
        header = demo.group.header
        header.setPalette(palette)
        window, text = palette.color(QPalette.ColorRole.Window), palette.color(QPalette.ColorRole.WindowText)
        for expanded in (False, True):
            header._expanded = expanded
            color = header.highlight_color()
            background = header._background(window, text)
            ratio = contrast_ratio(
                (color.red(), color.green(), color.blue()),
                (background.red(), background.green(), background.blue()),
            )
            assert ratio >= MIN_CONTRAST, (expanded, ratio)
        if scheme.get("contrast_theme"):
            assert header.highlight_color() == text
    finally:
        demo.close()


def test_open_or_closed_is_remembered_per_group_and_view_not_among_the_analysis_settings():
    from lime_apt.app._settings_common import (
        VIEW_SETTINGS,
        make_settings,
        settings_group_key,
    )

    demo = _Panel("ViewA")
    other = None
    again = None
    try:
        demo.group.set_expanded(True)
        stored = make_settings()
        assert stored.value(settings_group_key("ViewA", "region"), type=bool) is True
        assert not [key for key in stored.allKeys() if key.startswith(VIEW_SETTINGS)]
        demo.close()
        demo = None
        again = _Panel("ViewA")
        assert again.group.is_expanded()  # the next instance of the view finds it open
        other = _Panel("ViewB")
        assert not other.group.is_expanded()  # another view keeps its own
        again.group.set_expanded(False)
        again.close()
        again = None
        fresh = _Panel("ViewA")
        try:
            assert not fresh.group.is_expanded()
        finally:
            fresh.close()
    finally:
        for item in (demo, other, again):
            if item is not None:
                item.close()


def test_an_unavailable_group_shows_neither_header_nor_body_and_keeps_its_state():
    demo = _Panel()
    try:
        demo.panel.show()
        demo.group.set_expanded(True)
        assert demo.panel.strip.isVisible() and demo.group.body.isVisible()
        demo.group.set_available(False)
        assert not demo.group.header.isVisible() and not demo.group.body.isVisible()
        assert not demo.panel.strip.isVisible()  # no strip without a group in it
        demo.group.set_available(True)
        assert demo.group.header.isVisible() and demo.group.body.isVisible()
    finally:
        demo.close()


def test_a_summary_is_refreshed_when_the_panel_is_shown_for_a_value_set_with_signals_blocked():
    demo = _Panel()
    try:
        demo.margin.blockSignals(True)
        demo.margin.setValue(9.0)
        demo.margin.blockSignals(False)
        assert demo.group.summary_text() == "Region: off, margin 4.0 nm"  # nothing told the group
        demo.panel.show()
        assert demo.group.summary_text() == "Region: off, margin 9.0 nm"
    finally:
        demo.close()


def test_the_summaries_follow_a_restore_or_reset_of_the_remembered_settings_that_no_control_signals():
    """A value `ViewSettings` applies without any control sending a signal (here none is a control at all)
    still reaches the summary: the panel follows `ViewSettings.applied`."""
    from lime_apt.app._settings_group import Part
    from lime_apt.app._view_settings import ViewSettings

    demo = _Panel()
    try:
        state = {"v": 0}
        settings = ViewSettings(demo.panel, "DemoView")
        settings.add_value(
            "v", lambda: state["v"], lambda value: state.update(v=value), lambda _v: None, [], controls=[]
        )
        group = demo.panel.add_group(
            "other", "Other", lambda: [Part(f"v = {state['v']}", state["v"] != settings.default("v"))], []
        )
        demo.panel.follow(settings)
        state["v"] = 5
        group.refresh()
        assert group.changed_parts() == ["v = 5"]
        settings.reset()
        assert state["v"] == 0
        assert group.changed_parts() == [] and group.summary_text() == "Other: v = 0"
    finally:
        demo.close()


def test_a_header_grows_for_its_changed_values_beyond_the_usual_limit_but_not_for_unchanged_ones():
    from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout

    from lime_apt.app._settings_group import (
        MAX_CHANGED_WIDTH,
        MAX_HEADER_WIDTH,
        Part,
        SettingsPanel,
    )

    _app()
    panel = SettingsPanel("DemoView")
    try:
        spin = QDoubleSpinBox(panel)
        row = QHBoxLayout()
        row.addWidget(spin)
        long_unchanged = [Part("an unchanged value of some length " * 3), Part("another " * 12)]

        def summary():
            return [*long_unchanged, Part("a changed value that is rather long " * 2, spin.value() != 0)]

        group = panel.add_group("g", "Group", summary, [row], watch=[spin])
        assert group.header.sizeHint().width() == MAX_HEADER_WIDTH  # nothing changed: the usual limit
        spin.setValue(1)
        wide = group.header.sizeHint().width()
        assert MAX_HEADER_WIDTH < wide <= MAX_CHANGED_WIDTH  # the changed value gets its room
        group.header.resize(wide, 24)
        shown, dropped = group.header._text.shown(group.header._text.width())
        assert [p.text for p in shown] == [summary()[2].text] and dropped
    finally:
        _close_widget(panel)
