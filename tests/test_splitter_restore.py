"""A saved splitter state restores the sizes, not the handle width (issue #134).

`QSplitter.restoreState` also sets the handle width stored in the state. A state saved before #134
carries the style's handle (5 px under Windows 11, 4 under Fusion), and restoring it took the
`GAP` wide handle between panels back to that.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QSplitter, QWidget
from test_app import _close_widget

from lime_apt.app._layout_metrics import GAP, panel_splitter
from lime_apt.app._splitter_common import restore_splitter_state


def _splitter(handle: int | None) -> QSplitter:
    splitter = QSplitter()
    splitter.addWidget(QWidget())
    splitter.addWidget(QWidget())
    if handle is None:
        panel_splitter(splitter)
    else:
        splitter.setHandleWidth(handle)
    splitter.resize(400, 100)
    splitter.setSizes([120, 270])
    return splitter


def test_a_restored_state_keeps_the_handle_width():
    QApplication.instance() or QApplication([])
    old = _splitter(GAP - 2)  # saved with another handle
    new = _splitter(None)
    try:
        state = old.saveState()
        assert restore_splitter_state(new, state)
        assert new.handleWidth() == GAP
    finally:
        _close_widget(old)
        _close_widget(new)
