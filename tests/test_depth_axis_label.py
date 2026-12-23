"""The depth axis label is whole and in the middle of its axis at every size of the plot (issue #146).

pyqtgraph places an axis label when the axis is resized, with the width the label has then: the depth
label, set on a plot already laid out, started where the short label before it had started and was cut
off at the right. In a plot narrower than the label it was cut off on both sides.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from gui_helpers import show_at
from test_app import _close_widget


def _app():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _plots():
    """(name, view class, the plot with the depth axis, how to make the view show the depth)."""
    from lime_apt.app.correlations_view import CorrelationsView
    from lime_apt.app.field_view import FieldView
    from lime_apt.app.pme_volume_view import PmeVolumeView

    def correlations(view):
        view._field_a_combo.setCurrentIndex(view._field_a_combo.findData("z"))

    def volume(view):
        view._update_profile_axis_label()

    return {
        "field": (FieldView, lambda view: view._course_plot.getPlotItem(), lambda view: None),
        "volume": (PmeVolumeView, lambda view: view._profile_plot, volume),
        "correlations": (CorrelationsView, lambda view: view._profile_plot.getPlotItem(), correlations),
    }


def _assert_whole_and_centered(plot, where: str) -> None:
    axis = plot.getAxis("bottom")
    label = axis.label.mapRectToItem(plot, axis.label.boundingRect())
    strip = axis.mapRectToItem(plot, axis.boundingRect())
    width = plot.size().width()
    assert label.left() >= -0.5 and label.right() <= width + 0.5, f"{where}: {label.left():.0f}..{label.right():.0f} of {width:.0f}"
    assert label.bottom() <= plot.size().height() + 6, f"{where}: below the plot"
    center = axis.mapRectToItem(plot, 0, 0, axis.size().width(), 1).center().x()
    # in the middle of the axis, or pushed in from the plot's edge where the middle would cut it off
    wanted = min(max(center, label.width() / 2), width - label.width() / 2)
    assert abs(label.center().x() - wanted) <= 1.5, f"{where}: center {label.center().x():.0f}, wanted {wanted:.0f} ({strip})"


@pytest.mark.parametrize("font", [None, ("Verdana", 11)], ids=["app-font", "fusion-verdana-11"])
@pytest.mark.parametrize("name", ["field", "volume", "correlations"])
def test_the_depth_label_is_whole_and_centered_at_every_plot_width(name, font):
    """Set after the plot was laid out, at widths from wider than the label to narrower than it; the
    text of the axis, which exports take, stays word for word."""
    from PySide6.QtGui import QFont, QFontInfo

    from lime_apt.app._plot_common import DEPTH_AXIS_LABEL

    app = _app()
    style, app_font = app.style().name(), app.font()
    if font is not None:
        if QFontInfo(QFont(*font)).family() != font[0]:
            pytest.skip(f"no {font[0]} here")
        app.setStyle("fusion")
        app.setFont(QFont(*font))
    view = None
    try:
        view_class, plot_of, show_depth = _plots()[name]
        view = view_class()
        plot = plot_of(view)
        plot.setLabel("bottom", "z", units="nm")  # a short label first, as before a change of axis
        show_at(view, 1100, 700)
        app.processEvents()
        show_depth(view)
        if name == "field":
            from lime_apt.app._plot_common import set_depth_axis_label

            set_depth_axis_label(plot)
        app.processEvents()
        _assert_whole_and_centered(plot, "1100 x 700")
        for width in (700, 560, 480, 400):
            show_at(view, width, 700)
            app.processEvents()
            _assert_whole_and_centered(plot, f"{width} px")
        axis = plot.getAxis("bottom")
        assert axis.labelText == DEPTH_AXIS_LABEL and axis.labelUnits == "nm"
        assert f"{DEPTH_AXIS_LABEL} (nm)" in axis.labelString()
    finally:
        if view is not None:
            _close_widget(view)
        app.setStyle(style)
        app.setFont(app_font)


def _unwrapped_width(label) -> float:
    """The width of the text of `label`, a `QGraphicsTextItem`, on one line."""
    from PySide6.QtWidgets import QGraphicsTextItem

    text = QGraphicsTextItem()
    text.setFont(label.font())
    text.setHtml(label.toHtml())
    text.setTextWidth(-1)
    return text.boundingRect().width()


@pytest.mark.parametrize("font", [None, ("Verdana", 9)], ids=["app-font", "fusion-verdana-9"])
@pytest.mark.parametrize("width", [600, 260, 200, 150])
def test_a_label_wider_than_its_plot_wraps_and_stays_whole(width, font):
    """The mechanism itself, at plot widths the views reach at the window's minimum size (the 3D
    volume's profile beside its map: about 240 px) and below."""
    import pyqtgraph as pg
    from PySide6.QtGui import QFont, QFontInfo

    from lime_apt.app._plot_common import DepthAxisItem, set_depth_axis_label

    app = _app()
    style, app_font = app.style().name(), app.font()
    if font is not None:
        if QFontInfo(QFont(*font)).family() != font[0]:
            pytest.skip(f"no {font[0]} here")
        app.setStyle("fusion")
        app.setFont(QFont(*font))
    widget = pg.PlotWidget(axisItems={"bottom": DepthAxisItem("bottom")})
    try:
        show_at(widget, width, 300)
        set_depth_axis_label(widget.getPlotItem())
        app.processEvents()
        _assert_whole_and_centered(widget.getPlotItem(), f"{width} px")
        label = widget.getAxis("bottom").label
        lines = label.document().firstBlock().layout().lineCount()
        # whether the text fits on one line depends on the font, so it is measured
        needed, available = _unwrapped_width(label), widget.getPlotItem().size().width()
        assert (lines > 1) == (needed > available), f"{lines} lines, {needed:.0f} px of text in {available:.0f} px"
        if width in (600, 150):  # both cases occur, whatever the font
            assert (lines > 1) == (width == 150)
    finally:
        _close_widget(widget)
        app.setStyle(style)
        app.setFont(app_font)
