"""`LIME_DEBUG_INPUT=1` (issue #129): the 3D views log each mouse and context menu event and the
way LIME's handling takes; without the variable they log nothing."""

from __future__ import annotations

import logging

import pytest
from test_app import _close_widget


def _right_click_and_left_drag(view, app) -> None:
    from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
    from PySide6.QtGui import QContextMenuEvent, QMouseEvent

    no = Qt.MouseButton.NoButton

    def send(kind, x, y, button, buttons):
        pos = QPointF(x, y)
        app.sendEvent(view, QMouseEvent(kind, pos, QPointF(view.mapToGlobal(pos.toPoint())), button, buttons, Qt.KeyboardModifier.NoModifier))

    right, left = Qt.MouseButton.RightButton, Qt.MouseButton.LeftButton
    send(QEvent.Type.MouseButtonPress, 100, 100, right, right)
    app.sendEvent(view, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(100, 100), view.mapToGlobal(QPoint(100, 100))))
    send(QEvent.Type.MouseButtonRelease, 100, 100, right, no)
    send(QEvent.Type.MouseButtonPress, 100, 100, left, left)
    send(QEvent.Type.MouseMove, 140, 120, no, left)
    send(QEvent.Type.MouseButtonRelease, 140, 120, left, no)


@pytest.mark.parametrize("value", ["1", None])
def test_the_input_log_names_each_event_and_the_way_it_takes_only_when_asked(monkeypatch, caplog, value):
    from PySide6.QtWidgets import QApplication, QWidget

    from lime_apt.app._gl_volume_common import (
        INPUT_DEBUG_VARIABLE,
        OrthographicGLViewWidget,
    )

    app = QApplication.instance() or QApplication([])
    if value is None:
        monkeypatch.delenv(INPUT_DEBUG_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(INPUT_DEBUG_VARIABLE, value)
    parent = QWidget()
    try:
        view = OrthographicGLViewWidget(parent)
        view.resize(400, 300)
        with caplog.at_level(logging.INFO, logger="lime_apt.input"):
            _right_click_and_left_drag(view, app)
        lines = [r.getMessage() for r in caplog.records if r.name == "lime_apt.input"]
        if value is None:
            assert lines == []
            return
        text = "\n".join(lines)
        assert "MouseButtonPress button=RightButton buttons=RightButton modifiers=NoModifier" in lines[0]
        assert "device=" in lines[0]
        assert "-> right press" in lines[1]
        assert "ContextMenu reason=Mouse" in lines[2] and "held back" in lines[3]
        assert "right release after a click: menu sent" in text
        assert "menu passed on to the parent" in text
        assert "MouseMove button=NoButton buttons=LeftButton" in text and "-> left drag: rotate" in text
        assert "-> camera center=(" in lines[-1] and "azimuth=" in lines[-1]
    finally:
        _close_widget(parent)
