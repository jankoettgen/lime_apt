"""The hints in the proxigram's title are whole inside its panel, and the distance axis' label under
them too (issue #146).

The title was one line in a row of fixed height, and its width was the plot's minimum width: a long
hint ("No plane fitted yet ...") made the plot wider than its panel, so title and axis label were cut
off at the right.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from gui_helpers import show_at
from test_app import _close_widget

# The panel: as at the main window's size at first start (plane mode), narrower, and lower.
PANELS = ((300, 281), (260, 250), (420, 200))


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _hints():
    """Every hint the panel can show (`_show_no_plane_proxigram` and the proxigrams' notes)."""
    from lime_apt.app.interface_view import NO_QUANTITY_NOTE

    return [
        NO_QUANTITY_NOTE,
        "No profile along the cylinder yet.",
        "No features yet — see the feature list below.",
        "No plane fitted yet — see the plane fit summary below.",
        "No feature selected: select one or more in the table below.",
        "The selected features have no surface inside the valid region: no distance to measure.",
        "One curve per feature with a single quantity only; showing the selection as one curve per quantity.",
        "One curve per feature for at most 8 selected features; showing the selection as one curve.",
    ]


def _assert_inside(view, where: str) -> None:
    widget = view._side_widget
    width, height = widget.width(), widget.height()
    plot = view._proxigram_plot

    def scene_rect(item):
        return widget.mapFromScene(item.sceneBoundingRect()).boundingRect()

    whole = scene_rect(plot)
    assert whole.right() <= width + 1 and whole.bottom() <= height + 1, f"{where}: plot {whole} in {width} x {height}"
    for name, item in (("title", plot.titleLabel.item), ("axis label", plot.getAxis("bottom").label)):
        rect = scene_rect(item)
        assert rect.left() >= -1 and rect.right() <= width + 1, f"{where}: {name} {rect.left()}..{rect.right()} of {width}"
        assert rect.top() >= -1 and rect.bottom() <= height + 6, f"{where}: {name} {rect.top()}..{rect.bottom()} of {height}"


@pytest.mark.parametrize("font", [None, ("Verdana", 11)], ids=["app-font", "fusion-verdana-11"])
@pytest.mark.parametrize("panel", PANELS, ids=[f"{w}x{h}" for w, h in PANELS])
def test_every_hint_and_the_distance_label_are_whole_in_the_panel(panel, font):
    from PySide6.QtGui import QFont, QFontInfo

    from lime_apt.app.interface_view import InterfaceView

    app = _app()
    style, app_font = app.style().name(), app.font()
    if font is not None:
        if QFontInfo(QFont(*font)).family() != font[0]:
            pytest.skip(f"no {font[0]} here")
        app.setStyle("fusion")
        app.setFont(QFont(*font))
    view = None
    try:
        view = InterfaceView()
        show_at(view, 1200, 900)
        view._side_widget.setFixedSize(*panel)
        for hint in _hints():
            view._show_no_plane_proxigram(hint)
            app.processEvents()
            app.processEvents()
            assert view._proxigram_plot.titleLabel.text == hint
            _assert_inside(view, f"{panel}: {hint[:25]}")
    finally:
        if view is not None:
            _close_widget(view)
        app.setStyle(style)
        app.setFont(app_font)


def test_a_title_set_before_the_panel_narrows_wraps_again_and_widens_again():
    """The wrapped title does not hold the plot at its width, in either direction."""
    from lime_apt.app.interface_view import InterfaceView

    app = _app()
    view = InterfaceView()
    try:
        show_at(view, 1200, 900)
        hint = _hints()[3]
        lines = []
        for width in (600, 260, 600):
            view._side_widget.setFixedSize(width, 281)
            view._show_no_plane_proxigram(hint) if not lines else app.processEvents()
            app.processEvents()
            app.processEvents()
            _assert_inside(view, f"{width} px")
            lines.append(view._proxigram_plot.titleLabel.item.document().firstBlock().layout().lineCount())
        assert lines[1] > lines[0] and lines[2] == lines[0], lines
    finally:
        _close_widget(view)
