"""The mouse wheel over a 2D plot scrolls the view around it and never zooms the plot; Ctrl +
wheel zooms it (issue #56).

pyqtgraph zooms on every wheel step over a plot. `install_wheel_scrolling` (installed by `main()`)
hands the wheel to the nearest scroll area around the plot instead, and Ctrl + wheel to the plot;
the 3D views keep the wheel for their camera. Every view is covered, found as in
`test_plot_export_views.py`.
"""

from __future__ import annotations

import pytest
from test_app import _close_widget
from test_plot_export_views import VIEWS, _app

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")


@pytest.fixture
def wheel_scrolling():
    from lime_apt.app._plot_common import install_wheel_scrolling

    app = _app()
    wheel_filter = install_wheel_scrolling(app)
    yield app
    app.removeEventFilter(wheel_filter)


def _wheel(widget, steps: int = -1, *, ctrl: bool = False, at=None) -> None:
    """One notch of a real mouse wheel over `widget` (negative: towards the user), at `at` (a
    QPoint in the widget) or its middle, with Ctrl held if `ctrl`."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    center = at if at is not None else QPoint(widget.width() // 2, widget.height() // 2)
    modifiers = Qt.KeyboardModifier.ControlModifier if ctrl else Qt.KeyboardModifier.NoModifier
    event = QWheelEvent(
        QPointF(center), QPointF(widget.mapToGlobal(center)), QPoint(0, 0), QPoint(0, 120 * steps),
        Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.NoScrollPhase, False,
    )  # fmt: skip
    QApplication.sendEvent(widget, event)


def _ranges(view):
    import pyqtgraph as pg

    return [
        [list(r) for r in item.viewRange()]
        for graphics in view.findChildren(pg.GraphicsView)
        for item in graphics.scene().items()
        if isinstance(item, pg.ViewBox)
    ]


NO_2D_PLOT = {"CompositionView", "SpeciesSelectorView"}


def _settle(app, view, passes: int = 200) -> None:
    """Process events until the plots' ranges stop changing (layouts settle over several passes)."""
    last, quiet = None, 0
    for _ in range(passes):
        app.processEvents()
        now = _ranges(view)
        quiet = quiet + 1 if now == last else 0
        last = now
        if quiet >= 5:
            return


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_the_wheel_over_a_plot_scrolls_the_view_around_it_and_leaves_the_plot(wheel_scrolling, tmp_path, module, name):
    import importlib

    import pyqtgraph as pg
    from PySide6.QtWidgets import QScrollArea
    from test_plot_export_views import _dataset, _pump_until_idle

    app = wheel_scrolling
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    area = QScrollArea()
    try:
        view.setFixedSize(1400, 2400)
        area.setWidget(view)
        area.resize(700, 500)
        area.show()
        if hasattr(view, "set_dataset"):
            view.set_dataset(_dataset(tmp_path))
        _pump_until_idle(app)
        _settle(app, view)
        plots = [g for g in view.findChildren(pg.GraphicsView) if g.isVisibleTo(view) and g.width() > 0]
        if not plots:
            assert name in NO_2D_PLOT, f"{name}: no 2D plot found"
            return
        bar = area.verticalScrollBar()
        assert bar.maximum() > 0
        # A zoom by the wheel is a manual range change in pyqtgraph; scrolling alone can change an
        # empty plot's range through the layout (seen in the field view), which is not a zoom.
        zooms = []
        for graphics in view.findChildren(pg.GraphicsView):
            for item in graphics.scene().items():
                if isinstance(item, pg.ViewBox):
                    item.sigRangeChangedManually.connect(zooms.append)
        for graphics in plots:
            bar.setValue(0)
            area.ensureWidgetVisible(graphics, 0, 0)
            _settle(app, view)
            start = bar.value()
            _wheel(graphics.viewport())
            app.processEvents()
            assert bar.value() > start or bar.value() == bar.maximum(), f"{graphics}: the view did not scroll"
            assert zooms == [], f"{graphics}: the wheel zoomed a plot"
    finally:
        _close_widget(area)


def test_the_wheel_over_the_multiplicity_chart_scrolls_the_views_own_scroll_area(wheel_scrolling, tmp_path):
    """The view with its own scroll area (the section "Events split across pulses" expanded)."""
    from test_plot_export_views import _dataset

    from lime_apt.app.multiplicity_view import MultiplicityView

    app = wheel_scrolling
    view = MultiplicityView()
    try:
        view.set_dataset(_dataset(tmp_path))
        view.resize(1000, 500)
        view.show()
        view._split_panel.set_expanded(True)
        app.processEvents()
        bar = view._content_scroll.verticalScrollBar()
        assert bar.maximum() > 0
        bar.setValue(0)
        before = view._plot.getViewBox().viewRange()
        _wheel(view._plot.viewport())
        app.processEvents()
        assert bar.value() > 0
        assert view._plot.getViewBox().viewRange() == before
    finally:
        _close_widget(view)


def test_the_wheel_still_zooms_the_3d_camera(wheel_scrolling):
    import pyqtgraph.opengl as gl

    from lime_apt.app.pme_volume_view import PmeVolumeView

    app = wheel_scrolling
    view = PmeVolumeView()
    try:
        view.resize(900, 700)
        view.show()
        app.processEvents()
        gl_view = view.findChildren(gl.GLViewWidget)[0]
        distance = gl_view.opts["distance"]
        _wheel(gl_view, steps=1)
        app.processEvents()
        assert gl_view.opts["distance"] != distance
    finally:
        _close_widget(view)


def _zoomable_view_boxes(view):
    """(graphics view, view box) of every plot the user can zoom: a PlotItem's view box with the
    mouse enabled (not a color bar, not the field map or the succession matrix)."""
    import pyqtgraph as pg

    found = []
    for graphics in view.findChildren(pg.GraphicsView):
        if not graphics.isVisibleTo(view) or graphics.width() <= 0:
            continue
        for item in graphics.scene().items():
            if isinstance(item, pg.PlotItem) and not isinstance(item, pg.ColorBarItem) and item.isVisible():
                box = item.getViewBox()
                if any(box.state["mouseEnabled"]):
                    found.append((graphics, box))
    return found


@pytest.mark.parametrize("module, name", VIEWS, ids=[name for _, name in VIEWS])
def test_ctrl_and_the_wheel_zoom_every_zoomable_plot_and_the_wheel_alone_does_not(wheel_scrolling, tmp_path, module, name):
    import importlib

    from test_plot_export_views import _dataset, _pump_until_idle

    app = wheel_scrolling
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    try:
        view.resize(1400, 1000)
        view.show()
        if hasattr(view, "set_dataset"):
            view.set_dataset(_dataset(tmp_path))
        _pump_until_idle(app)
        _settle(app, view)
        boxes = _zoomable_view_boxes(view)
        if not boxes:
            assert name in NO_2D_PLOT | {"SuccessionView"}, f"{name}: no zoomable plot found"
            return
        for graphics, box in boxes:
            at = graphics.mapFromScene(box.sceneBoundingRect().center())
            before = [list(r) for r in box.viewRange()]
            _wheel(graphics.viewport(), at=at)
            app.processEvents()
            assert [list(r) for r in box.viewRange()] == before, f"{graphics}: the wheel alone zoomed"
            # in, then out again (at the full range some plots have limits to zoom out against)
            _wheel(graphics.viewport(), steps=1, ctrl=True, at=at)
            app.processEvents()
            zoomed_in = [list(r) for r in box.viewRange()]
            narrowed = [(hi - lo) < (b_hi - b_lo) for (lo, hi), (b_lo, b_hi) in zip(zoomed_in, before, strict=True)]
            assert any(narrowed), f"{graphics}: Ctrl + wheel away from the user did not zoom in"
            _wheel(graphics.viewport(), steps=-1, ctrl=True, at=at)
            app.processEvents()
            out = [list(r) for r in box.viewRange()]
            widened = [(hi - lo) > (i_hi - i_lo) for (lo, hi), (i_lo, i_hi) in zip(out, zoomed_in, strict=True)]
            assert any(widened), f"{graphics}: Ctrl + wheel towards the user did not zoom out"
    finally:
        _close_widget(view)


@pytest.mark.parametrize(
    "module, name, attribute",
    [
        ("multiplicity_view", "MultiplicityView", "_plot"),
        ("pulse_statistics_view", "PulseStatisticsView", "_plot"),
        ("pme_volume_view", "PmeVolumeView", "_profile_plot"),
    ],
)
def test_the_plots_that_had_only_the_wheel_zoom_again_with_ctrl(wheel_scrolling, tmp_path, module, name, attribute):
    import importlib

    from test_plot_export_views import _dataset, _pump_until_idle

    app = wheel_scrolling
    view = getattr(importlib.import_module(f"lime_apt.app.{module}"), name)()
    try:
        view.resize(1400, 1000)
        view.show()
        view.set_dataset(_dataset(tmp_path))
        _pump_until_idle(app)
        plot = getattr(view, attribute)
        box = plot.getViewBox() if hasattr(plot, "getViewBox") else plot
        graphics = next(g for g in view.findChildren(__import__("pyqtgraph").GraphicsView) if box.scene() is g.scene())
        at = graphics.mapFromScene(box.sceneBoundingRect().center())
        before = box.viewRange()
        _wheel(graphics.viewport(), steps=1, ctrl=True, at=at)  # in
        app.processEvents()
        after = box.viewRange()
        assert after[0][1] - after[0][0] < before[0][1] - before[0][0]
    finally:
        _close_widget(view)
