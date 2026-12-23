"""`FlowLayout` gives a hidden item neither room nor spacing (issue #134).

A hidden control -- the header of a settings group that does not apply in the current mode, or a
group of controls that are all hidden (0 x 0) -- still took the spacing beside it, so its
neighbours stood two gaps apart: 12 px instead of 6 between two settings group headers of the
Interface tab.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QPushButton,
    QWidget,
)
from test_app import _close_widget

from lime_apt.app._gl_volume_common import FlowLayout

SPACING = 6


def _row(hide):
    """A shown window with a FlowLayout of three items: two buttons and, between them, the item
    `hide` builds hidden. Returns (window, first, last)."""
    app = QApplication.instance() or QApplication([])
    window = QWidget()
    layout = FlowLayout(window, h_spacing=SPACING, v_spacing=SPACING)
    first, last = QPushButton("first", window), QPushButton("last", window)
    layout.addWidget(first)
    layout.addWidget(hide(window))
    layout.addWidget(last)
    window.resize(600, 100)
    window.show()
    for _ in range(4):
        app.processEvents()
    return window, first, last


def _hidden_button(parent):
    button = QPushButton("hidden", parent)
    button.setVisible(False)
    return button


def _group_of_hidden_controls(parent):
    """A visible container whose only control is hidden: 0 x 0 (like `wrap_controls_row`'s groups)."""
    group = QWidget(parent)
    row = QHBoxLayout(group)
    row.setContentsMargins(0, 0, 0, 0)
    row.addWidget(_hidden_button(group))
    return group


@pytest.mark.parametrize("hide", [_hidden_button, _group_of_hidden_controls], ids=["hidden", "empty group"])
def test_a_hidden_item_takes_no_spacing(hide):
    window, first, last = _row(hide)
    try:
        assert first.y() == last.y()
        assert last.x() - (first.x() + first.width()) == SPACING
    finally:
        _close_widget(window)


def test_an_empty_group_covers_no_control():
    """A group of hidden controls is a visible container: skipped by the layout without a geometry,
    it kept the 640 x 480 a widget starts with, at the row's top left, above the controls added
    before it, and took their clicks (issue #143: the Saxey and Correlations tabs, where a color
    field of the other scale is hidden)."""
    window, first, last = _row(_group_of_hidden_controls)
    try:
        group = next(w for w in window.children() if type(w) is QWidget)
        assert group.isVisible()
        assert group.geometry().isEmpty(), group.geometry()
        for control in (first, last):
            assert window.childAt(control.geometry().center()) is control
    finally:
        _close_widget(window)
