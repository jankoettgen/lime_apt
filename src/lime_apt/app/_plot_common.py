"""pyqtgraph setup shared by more than one view module in this package.

No analysis logic here (see "Code conventions" in CONTRIBUTING.md) — the
interactive-zoom rubber band styling `mass_spectrum_view` and `saxey_view`
both want to look the same, `SquarePlotWidget`, the plot whose drawing area stays square
(`saxey_view`, `succession_view`), `pan_with_right_drag`'s right-button-pans-
instead-of-stretches mouse behavior every chart in the app wants,
`square_zoom_rect`'s aspect-preserving zoom rectangle `saxey_view` alone
needs, `ZoomAxisItem`'s single-axis drag-to-zoom (`mass_spectrum_view`,
`detector_view`, `interface_view`), the mouse wheel that scrolls the view instead of zooming a
plot, Ctrl + wheel zooming it (`install_wheel_scrolling`), and the light/dark plot theme every
view participates in.
"""

from __future__ import annotations

import itertools
import math
import weakref
from collections.abc import Callable

import pyqtgraph as pg
from PySide6.QtCore import (
    QEvent,
    QObject,
    QPointF,
    QRectF,
    QSize,
    QSizeF,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QPen
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QGraphicsRectItem,
    QGraphicsView,
    QWidget,
)

from lime_apt.app._brand import LOGO_GREEN, LOGO_GREEN_DARK


def _style_zoom_band(item: QGraphicsRectItem, color: tuple[int, int, int]) -> None:
    """Pen/brush/z-value/hidden styling shared by every interactive zoom-preview rectangle, in `color`."""
    item.setPen(pg.mkPen((*color, 255), width=1))
    item.setBrush(pg.mkBrush((*color, 80)))
    item.setZValue(1e9)
    item.hide()


def set_rubber_band_color(view_box: pg.ViewBox, color: tuple[int, int, int]) -> None:
    """Replace a ViewBox's zoom rubber band with one in `color`, instead of pyqtgraph's default yellow."""
    scale_box = QGraphicsRectItem(0, 0, 1, 1)
    _style_zoom_band(scale_box, color)
    view_box.rbScaleBox = scale_box


def reset_on_double_click(view_box: pg.ViewBox, reset: Callable[[], None]) -> None:
    """Call `reset` on a left-button double-click anywhere in `view_box`.

    `reset` is whatever "restore the full view" means for the view
    `view_box` belongs to — pass the same callable its own "Reset zoom"
    button (where it has one) is wired to, so both paths always agree on
    what "full" means: the exact histogram mass range for `saxey_view`,
    `ViewBox.autoRange` everywhere else.

    `ViewBox.mouseClickEvent` has no double-click behavior of its own
    (only a right-click context menu), so this wraps rather than replaces
    it — a right-click still opens that menu.
    """
    handle_click = view_box.mouseClickEvent

    def mouse_click_event(event):
        if event.double() and event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            reset()
        else:
            handle_click(event)

    view_box.mouseClickEvent = mouse_click_event


# The entries of pyqtgraph's "Plot Options" submenu LIME leaves out (crash report of 2026-11-25).
# Their handlers call `setAlpha`, `setFftMode`, `setDownsampling`, `setClipToView` on every item that
# implements "plotData", but only `PlotDataItem` has them: markers (`ScatterPlotItem`), bars
# (`BarGraphItem`) and plain curves raised `AttributeError`. Beyond that they work against what the views
# draw themselves: log axes and transforms ignore error bars drawn in log10 coordinates and the views' own
# log check boxes, downsampling and clip-to-view break step-mode histograms (see "Code conventions" in CONTRIBUTING.md), averaging and
# alpha are for many traces of one kind. "Grid" only draws the axes' grid lines and stays.
UNSUPPORTED_PLOT_OPTIONS = ("Transforms", "Downsample", "Average", "Alpha", "Points")


def limit_plot_options(plot_item: pg.PlotItem) -> None:
    """Hide the entries of `plot_item`'s "Plot Options" that LIME does not support
    (`UNSUPPORTED_PLOT_OPTIONS`), leaving "Grid"."""
    for name in UNSUPPORTED_PLOT_OPTIONS:
        plot_item.setContextMenuActionVisible(name, False)


def pan_with_right_drag(view_box: pg.ViewBox) -> None:
    """Make a right-button drag on `view_box` pan the visible range, instead of pyqtgraph's default axis stretch.

    pyqtgraph's own right-drag ("scaleBy") stretches each axis
    independently around the press point — a reasonable default in
    general, but wrong for a chart whose aspect ratio is itself meaningful
    (see `saxey_view`'s square Saxey plot, whose ViewBox pixel dimensions
    are kept square precisely so a square region of mass space still looks
    square; an unequal per-axis stretch would defeat that). Panning is a
    more useful thing to bind the right button to than a second, redundant
    zoom gesture — the left button (its RectMode zoom rectangle, see
    `square_zoom_rect` below) already zooms, and so does Ctrl + wheel (the wheel
    alone scrolls the view, `install_wheel_scrolling`).

    Left-button dragging is untouched (RectMode's zoom rectangle where a
    view sets that mode, pyqtgraph's own left-drag pan elsewhere), and a
    plain right-click without movement still opens the context menu, since
    that goes through `ViewBox.mouseClickEvent`, a separate method
    `mouseDragEvent` never touches.

    Reimplements the pan math pyqtgraph's own left/middle-button drag
    already uses in `ViewBox.mouseDragEvent`'s non-`RectMode` branch —
    `mapToView` on the current and previous event position, to turn a
    screen-space drag into a data-space one — and finishes with the same
    `ViewBox.translateBy` call (hence the same underlying `setRange`), so
    any pan/zoom limit a view has set with `ViewBox.setLimits` (see
    "Code conventions" in CONTRIBUTING.md) applies here exactly as it already
    does for every other kind of pan or zoom; the drag simply cannot cross
    it.
    """
    handle_drag = view_box.mouseDragEvent

    def mouse_drag_event(ev, axis=None):
        if ev.button() != Qt.MouseButton.RightButton:
            handle_drag(ev, axis)
            return

        ev.accept()
        mouse_enabled = view_box.state["mouseEnabled"]
        x_enabled = bool(mouse_enabled[0]) and axis != 1
        y_enabled = bool(mouse_enabled[1]) and axis != 0

        delta = view_box.mapToView(ev.lastPos()) - view_box.mapToView(ev.pos())
        x = delta.x() if x_enabled else None
        y = delta.y() if y_enabled else None
        view_box._resetTarget()
        if x is not None or y is not None:
            view_box.translateBy(x=x, y=y)
        view_box.sigRangeChangedManually.emit(view_box.state["mouseEnabled"])

    view_box.mouseDragEvent = mouse_drag_event


def square_zoom_rect(view_box: pg.ViewBox) -> None:
    """Expand a `RectMode` zoom rectangle to a square before applying it, so both axes always show the same span.

    `saxey_view` keeps its ViewBox's *pixel* dimensions square
    (`SquarePlotWidget`) so that a square region of mass space reads as
    such, but a left-button rubber-band drag can still be any shape — left
    unchanged, applying an oblong data range to a square drawing area would
    stretch one axis relative to the other regardless, silently distorting
    m1/n vs. m2/n back into looking meaningful. `ViewBox.showAxRect` is the
    single method `mouseDragEvent`'s `RectMode` branch calls with the drawn
    rectangle once the drag finishes, so intercepting it here — rather than
    `mouseDragEvent` itself — only ever sees a finished rectangle, never an
    in-progress one; the rubber band during the drag is still drawn at
    whatever shape the mouse traces, only the applied range is squared, to
    the larger of the two spans, centered on the drawn rectangle's center.
    """
    handle_show_ax_rect = view_box.showAxRect

    def show_ax_rect(ax, **kwargs):
        rect = ax.normalized()
        span = max(rect.width(), rect.height())
        if span > 0:
            center = rect.center()
            rect = QRectF(center.x() - span / 2, center.y() - span / 2, span, span)
        handle_show_ax_rect(rect, **kwargs)

    view_box.showAxRect = show_ax_rect


# Lower bound for the square-drawing-area target width, so a very flat window
# can't drive it negative (see `SquarePlotWidget._square_view_box`).
MIN_SQUARE_WIDTH = 50
_QWIDGETSIZE_MAX = 16777215  # Qt's "no maximum"
_MIN_VIEW_BOX = 40  # a ViewBox smaller than this (px) is a layout that has not run yet
_MAX_STALE_CHECKS = 20  # squaring checks in a row that wait for the layout to show the widget's size


class _WheelScrollsTheView(QObject):
    """Application-wide filter of `install_wheel_scrolling`, see there."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.Wheel or not isinstance(watched, QWidget):
            return False
        graphics_view = watched.parentWidget()
        if not isinstance(graphics_view, pg.GraphicsView) or watched is not graphics_view.viewport():
            return False
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            return False  # Ctrl + wheel: to the plot, which zooms as pyqtgraph does
        target = scroll_area_around(graphics_view)
        if target is not None:
            QApplication.sendEvent(target.viewport(), event)
        return True  # never to the plot: no zoom, whether or not something scrolled


def scroll_area_around(widget: QWidget) -> QAbstractScrollArea | None:
    """The nearest scroll area `widget` lies in that has something to scroll (not a graphics
    view), or None. One with nothing to scroll is passed over: the multiplicity view's own area
    scrolls only while its lower section is expanded, and the view itself may lie in another."""
    parent = widget.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea) and not isinstance(parent, QGraphicsView):
            bars = (parent.verticalScrollBar(), parent.horizontalScrollBar())
            if any(bar.maximum() > bar.minimum() for bar in bars):
                return parent
        parent = parent.parentWidget()
    return None


# The tooltip of a plot without other zoom hints: how it zooms and how it is reset.
ZOOM_TIP = "Ctrl + mouse wheel zooms, also out (the wheel alone scrolls the view). Double-click to reset the view."


def install_wheel_scrolling(app: QApplication) -> QObject:
    """Make the mouse wheel over any 2D plot (a pyqtgraph `GraphicsView`: plots, color bars)
    scroll the view around it instead of zooming the plot; Ctrl + wheel zooms it as pyqtgraph's
    wheel does (in and out, about the mouse position). pyqtgraph zooms on every wheel step over a
    plot, so a view taller than the window could not be scrolled with the plot under the mouse,
    and a plot zoomed by accident on the way down. The zoom rectangle, the zoom fields and
    dragging along an axis zoom as before; a double-click still resets.

    The 3D views (`GLViewWidget`, not a `GraphicsView`) keep the wheel for the camera distance.
    Returns the filter, which `app` owns; remove it with `app.removeEventFilter` (the tests do)."""
    wheel_filter = _WheelScrollsTheView(app)
    app.installEventFilter(wheel_filter)
    return wheel_filter


class SquarePlotWidget(pg.PlotWidget):
    """A `PlotWidget` that keeps its *drawing area* (the ViewBox) square, not the whole widget.

    A `PlotWidget` is the ViewBox plus its chrome: axis ticks and labels,
    an optional title, and the embedded `ColorBarItem`. Pinning the
    widget's width to its height would make that whole rectangle square and
    leave the ViewBox inside it non-square (wider or narrower by exactly
    the difference between the horizontal and vertical chrome). What has to
    come out square is the ViewBox, since that is where a square region of
    mass space is drawn.

    Not a fixed-aspect-ratio *ViewBox* either (see the module docstring for
    why locking the aspect ratio stretches the mass range instead): this
    only constrains the widget's own pixel width. After each resize the
    target width is

        height + (widget_width - viewbox_width) - (widget_height - viewbox_height)

    i.e. the height, plus the horizontal chrome, minus the vertical chrome,
    so that `viewbox_width == viewbox_height`. That target is floored at
    `MIN_SQUARE_WIDTH`: in a very flat window the vertical chrome exceeds
    the available height and the raw target goes negative, which Qt rejects
    when `setFixedWidth` passes it to `setMinimumSize`/`setMaximumSize`.

    The ViewBox size is only known after a layout pass, so `resizeEvent` itself
    changes nothing (issue #104: a width set from inside it is a nested resize,
    after which the viewport kept its old size, and the plot squeezed itself
    on the wrong chrome); it queues a check on the widget's own single-shot
    timer (`_square_timer`), which measures once the layout shows the new size
    (`layout_current`), and re-queues itself after each change it makes until
    nothing is left to change. Each check is a no-op unless it would move the
    width by more than a pixel, so once the ViewBox is square (the chrome
    is essentially independent of the widget's width, so the fixed point is
    stable) the chain stops rather than oscillating — it settles within one
    or two passes.
    """

    # Emitted when a squaring check found nothing to change (width and height limit are right): the
    # widget's size is final for now. A container that places the widget by its size
    # (`succession_view._MatrixArea`) places it again then.
    checked = Signal()

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # The follow-up check runs on a timer of the widget's own, not `QTimer.singleShot(0, self,
        # self._square_view_box)`: when the widget was deleted before such a queued call ran, Qt
        # dropped the call but PySide kept its bound method, and with it this widget's Python
        # wrapper, its PlotItem, ViewBoxes and their 22 parentless context menus, for good
        # (issue #42). A child timer goes with the widget, and nothing outside holds it.
        self._square_timer = QTimer(self)
        self._square_timer.setSingleShot(True)
        self._square_timer.setInterval(0)
        self._square_timer.timeout.connect(self._square_after_layout)
        # A category axis grows to the height its turned names need while it is painted (or the
        # width its names need): the ViewBox shrinks without the widget being resized, and nothing
        # squared the plot again, so it stayed non-square and below the room every name needs
        # (narrow succession matrix under Wayland, issue #57). A bound method, not a lambda capturing `self`.
        for side in ("left", "bottom"):
            axis = self.getPlotItem().getAxis(side)
            if isinstance(axis, CategoryAxisItem):
                axis.room_changed.connect(self._on_axis_room_changed)

    def _on_axis_room_changed(self) -> None:
        self._square_timer.start()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        # Only the check after the layout pass acts, never this event itself: right after a resize the
        # ViewBox still has its old size, so the chrome measured here is wrong by the change, and a
        # width set here is a resize nested in this one, which leaves the viewport (and the PlotItem
        # and ViewBox in it) at the old size until something else resizes the widget. Measured there,
        # the chrome came out 584 px instead of 147, the height limit from it was the 50 px floor, and
        # the Saxey plot stayed squeezed at 588 x 50 (issue #104).
        timer = self.__dict__.get("_square_timer")  # not there yet while PlotWidget.__init__ runs
        if timer is not None:
            timer.start()

    def set_max_width(self, width: int | None) -> None:
        """Limit the widget's width (None: no limit). A square ViewBox in a tall, narrow space would
        need a widget wider than the space (the width follows the height): the height is capped
        instead, so that height + chrome is at most `width`. Done here, in the check that squares
        the widget, because only there is the chrome measured together with the size it belongs to:
        a container that measured it itself, between a resize and the layout pass that follows,
        got a stale chrome and a height that never settled."""
        if width == getattr(self, "_max_width", None):
            return
        self._max_width = width
        self._square_timer.start()  # applied by the check after the layout pass

    def set_min_side(self, side: float) -> None:
        """The smallest side the ViewBox may have, e.g. the room every category name needs
        (`CategoryAxisItem.minimum_length`). A container asks for at least `minimum_plot_size`
        (`succession_view._MatrixArea`), and the width limit of `set_max_width` never goes below it."""
        side = math.ceil(side)
        if side == getattr(self, "_min_side", 0):
            return
        self._min_side = side
        self._square_timer.start()

    def minimum_plot_size(self) -> QSize:
        """The widget size at which the ViewBox has the side `set_min_side` asks for: that side plus
        the chrome; an empty size without such a side or before the first layout pass."""
        side = getattr(self, "_min_side", 0)
        chrome = getattr(self, "_good_chrome", None) or self.chrome()
        if not side or chrome is None:
            return QSize(0, 0)
        return QSize(math.ceil(side + chrome[0]), math.ceil(side + chrome[1]))

    def chrome(self) -> tuple[float, float] | None:
        """(horizontal, vertical) pixels of this widget that are not the ViewBox -- axes, labels,
        the embedded color bar -- or None before the first layout pass."""
        plot_item = self.getPlotItem()
        if plot_item is None:
            return None
        view_box_rect = plot_item.getViewBox().geometry()
        if view_box_rect is None or view_box_rect.width() <= 0 or view_box_rect.height() <= 0:
            return None
        return self.width() - view_box_rect.width(), self.height() - view_box_rect.height()

    def _square_after_layout(self) -> None:
        """The follow-up check, on the widget's own timer: the layout pass has run, so the chrome is
        measured together with the size it belongs to, and the height limit of `set_max_width` is
        applied (a chrome measured between a resize and its layout pass is wrong by the size change)."""
        self._square_view_box(after_layout=True)

    def layout_current(self) -> bool:
        """Whether the plot's layout shows the widget's current size: the viewport has the widget's
        size and the PlotItem the viewport's. Right after the widget was resized it may not (issue
        #104): the viewport, and with it the ViewBox, still has the old size, and a chrome measured
        then is wrong by the size change."""
        plot_item = self.getPlotItem()
        if plot_item is None:
            return False
        viewport, contents = self.viewport().size(), self.contentsRect().size()
        item = plot_item.geometry()
        return (
            viewport == contents
            and abs(item.width() - viewport.width()) < 1
            and abs(item.height() - viewport.height()) < 1
        )

    def _square_view_box(self, after_layout: bool = False) -> None:
        chrome = self.chrome()
        if chrome is None:
            return
        chrome_w, chrome_h = chrome
        limit = getattr(self, "_max_width", None)
        cap_changed = False
        if after_layout:
            if not self.layout_current():
                # The layout still shows an older size (issue #104): measured now, the chrome came out
                # wider by the size change (584 instead of 147 px), the height limit from it was the
                # floor of 50 px, and the plot stayed squeezed. Measure once the layout has caught up;
                # a bounded number of times, so that a layout that never does cannot keep the timer busy.
                self._stale_checks = getattr(self, "_stale_checks", 0) + 1
                if self._stale_checks <= _MAX_STALE_CHECKS:
                    self._square_timer.start()
                    return
            self._stale_checks = 0
            view_box_rect = self.getPlotItem().getViewBox().geometry()
            usable = view_box_rect.width() >= _MIN_VIEW_BOX and view_box_rect.height() >= _MIN_VIEW_BOX
            settled = usable and abs(view_box_rect.width() - view_box_rect.height()) <= 3
            if settled:
                self._good_chrome = chrome
            elif not usable:
                # A squeezed layout (the ViewBox has nearly no room): its chrome says nothing. Use
                # the last settled one, if there is one, to get out of it.
                good = getattr(self, "_good_chrome", None)
                if good is None:
                    # None yet: a height limit is what squeezes it (one set from a chrome measured
                    # wrongly), so lift it and let the plot square itself on its height; the next check
                    # sets the limit again from a measure that is right. Without a limit to lift (the
                    # window itself is too small) wait for the next resize: re-checking on and on, as
                    # this did, kept the timer firing every few milliseconds for good (issue #104).
                    if self.maximumHeight() != _QWIDGETSIZE_MAX:
                        self.setMaximumHeight(_QWIDGETSIZE_MAX)
                        self._square_timer.start()
                    return
                chrome_w, chrome_h = good
            # The widest chrome seen, not the current one: the labels of the color bar depend on its
            # height (pyqtgraph thins or adds ticks), so the chrome depends on the height the limit
            # sets, and a limit taken from the current chrome flipped between two heights for good.
            # Only a settled plot's chrome counts: one measured while the layout shows an older size
            # is wrong by the size change and would stay.
            if settled:
                self._widest_chrome = max(getattr(self, "_widest_chrome", 0.0), chrome_w)
            widest = getattr(self, "_widest_chrome", None)
            if limit is not None and widest is None:
                # Not settled yet (a ViewBox that stays a few pixels off square never is): the chrome
                # measured now is the best there is, and without a cap the plot would stay wider than
                # the room it is given (Saxey view, issue #96).
                widest = chrome_w
            if limit is None or widest is None:
                wanted = _QWIDGETSIZE_MAX  # no limit (yet): the plot squares itself first
            else:
                wanted = max(MIN_SQUARE_WIDTH, int(limit - widest + chrome_h), getattr(self, "_min_side", 0) + int(chrome_h))
            if self.maximumHeight() != wanted:
                self.setMaximumHeight(wanted)
                cap_changed = True
        height = min(self.height(), self.maximumHeight())
        # In a very flat window the vertical chrome can exceed the remaining
        # height, making the raw target negative; Qt then rejects the
        # setMinimumSize/setMaximumSize calls setFixedWidth makes. Clamp to a
        # small sane floor so the widget just stops shrinking instead.
        target = max(MIN_SQUARE_WIDTH, round(height + chrome_w - chrome_h))
        wrong_width = abs(target - self.width()) > 1
        if wrong_width:
            self.setFixedWidth(target)
        if wrong_width or cap_changed:
            timer = getattr(self, "_square_timer", None)  # None while PlotWidget.__init__ runs
            if timer is not None:
                timer.start()  # re-measure once the layout pass has run
        elif after_layout:
            self.checked.emit()


class IntegerTickAxisItem(pg.AxisItem):
    """An `AxisItem` for an integer quantity (multiplicity, pulse counts): ticks on integers only.

    pyqtgraph subdivides any range decimally, so a multiplicity axis from 1 to 15 gets minor
    ticks at every half, and zoomed in to 1-3 even labeled ones at 1.5 and 2.5 -- values the
    quantity cannot take. `tickSpacing` keeps only the levels of whole spacing pyqtgraph
    chooses, or a spacing of 1 if none is left. `integer=False` (or `set_integer(False)`) turns
    it into a plain axis, for a plot whose quantity changes (the fields of the Correlations view).
    Pass it as `pg.PlotWidget(axisItems=...)`'s entry for the axis.

    `minimum`: the smallest value the quantity takes, e.g. 1 for a multiplicity (issue #78): no
    tick below it, whatever the range shown. The multiplicity view shows 0 to n + 1, so that the
    bars centered on the integers have room, and pyqtgraph laid a major tick on 0 -- unlabeled,
    since its text would reach past the axis' end -- a multiplicity that does not exist.
    """

    def __init__(self, orientation: str, *, integer: bool = True, minimum: float | None = None, **kwargs) -> None:
        super().__init__(orientation, **kwargs)
        self.integer = integer
        self.minimum = minimum

    def tickValues(self, minVal: float, maxVal: float, size: float):
        levels = super().tickValues(minVal, maxVal, size)
        if self.minimum is None or self.logMode:
            return levels
        return [(spacing, [v for v in values if v >= self.minimum]) for spacing, values in levels]

    def set_integer(self, integer: bool) -> None:
        if integer != self.integer:
            self.integer = integer
            self.picture = None  # the cached ticks
            self.update()

    def tickSpacing(self, minVal: float, maxVal: float, size: float):
        levels = super().tickSpacing(minVal, maxVal, size)
        if not self.integer or self.logMode:
            return levels
        whole = [(spacing, offset) for spacing, offset in levels if spacing >= 1 and spacing == round(spacing)]
        return whole or [(1.0, 0.0)]


_LABEL_GAP = 2.0  # px of free space between two neighboring category labels


class CategoryAxisItem(pg.AxisItem):
    """An `AxisItem` for names at fixed positions (`setTicks`), e.g. the species of a matrix.

    Below a plot (`orientation='bottom'`) the names stay horizontal while they fit side by side;
    otherwise they are turned by 45 degrees, and by 90 where even that leaves too little room
    between two neighbors (`label_angle`). The axis then reserves the height the turned names
    need, so none is cut off. A turned name ends at its tick and reads upward from there.
    Below 90 degrees' worth of room -- the distance between two ticks less than one line of
    text -- the names overlap; none is left out. A left axis keeps its names horizontal (turning
    them would only make each taller).

    pyqtgraph's own axis leaves out a name whose box runs past either end of the axis, which on a
    crowded category axis are the first and the last; this one draws every name, and widens its
    bounding (and clipping) rectangle by what a turned name sticks out beyond the axis' ends.

    The turn is decided while painting, from the font in effect, as pyqtgraph sizes its axes, so
    an export (`_plot_export`) with its own font and frame decides anew and sets the state back
    with `label_layout`/`set_label_layout`. `label_polygons` holds every drawn name's text
    rectangle, turned as drawn, in the axis' coordinates (for tests).
    """

    # Emitted when painting changed the room the axis takes (its height or width): the ViewBox
    # beside it has changed its size without a resize of the plot widget (`SquarePlotWidget`).
    room_changed = Signal()

    def __init__(self, orientation: str, **kwargs) -> None:
        super().__init__(orientation, **kwargs)
        self.label_angle = 0
        self.label_polygons: list = []
        self._frames: list = []  # (transform, rectangle) per drawn name, for drawPicture
        self._overhang = (0.0, 0.0)  # beyond the axis' start and end, along it
        self._generating = False

    def minimum_length(self, span: float) -> float:
        """The length (px) the axis needs so that its names, one per unit, are at least a line of
        text plus a small gap apart -- the room in which even names turned by 90 degrees do not
        overlap -- when it shows `span` units. In the screen's tick font."""
        from PySide6.QtGui import QFontMetricsF

        font = self.style["tickFont"] or QApplication.font()
        return (QFontMetricsF(font).height() + _LABEL_GAP) * span

    def names_overlap(self) -> bool:
        """Whether neighboring names overlap as drawn: less than a line of text between two ticks,
        with the names turned by 90 degrees or, on a left axis, one above the other (horizontal or
        at 45 degrees they are only drawn where they have room). An export too small for the
        names says so (`_plot_export`, issue #83)."""
        if len(self._frames) < 2 or (self.orientation in ("bottom", "top") and self.label_angle != 90):
            return False
        horizontal = self.orientation in ("bottom", "top")
        centers = sorted(
            polygon.boundingRect().center().x() if horizontal else polygon.boundingRect().center().y()
            for polygon in self.label_polygons
        )
        line = self._frames[0][1].height()
        return any(b - a < line - 0.01 for a, b in itertools.pairwise(centers))

    def length_for_names(self) -> float:
        """The length the axis needs, in the font it was last painted with, so that its names --
        one per unit of the range shown -- are a line of text apart and do not overlap
        (`names_overlap`); 0 with fewer than two names. An export too small for them gives the
        size that would do (`_plot_export`, issue #83)."""
        if len(self._frames) < 2:
            return 0.0
        lo, hi = self.range
        return self._frames[0][1].height() * abs(hi - lo)

    def label_layout(self) -> tuple:
        return (self.label_angle, list(self.label_polygons), list(self._frames), self._overhang)

    def set_label_layout(self, layout: tuple) -> None:
        angle, polygons, frames, overhang = layout
        if overhang != self._overhang:
            self.prepareGeometryChange()
        self.label_angle, self.label_polygons, self._frames, self._overhang = angle, list(polygons), list(frames), overhang
        self.picture = None
        self.update()

    def boundingRect(self) -> QRectF:
        rect = super().boundingRect()
        if self._generating:
            # pyqtgraph drops a name whose box is not inside this rectangle; drop none.
            return rect.adjusted(-1e6, -1e6, 1e6, 1e6)
        before, after = self._overhang
        if before or after:
            own = self.mapRectFromParent(self.geometry())
            if self.orientation in ("bottom", "top"):
                rect = rect.united(own.adjusted(-before, 0, after, 0))
            else:
                rect = rect.united(own.adjusted(0, -before, 0, after))
        return rect

    def _updateMaxTextSize(self, x: int) -> None:
        if not self._generating:  # while generating, `_layout_labels` sizes the axis afterwards
            super()._updateMaxTextSize(x)

    def generateDrawSpecs(self, p):
        self._generating = True
        try:
            specs = super().generateDrawSpecs(p)
        finally:
            self._generating = False
        if specs is not None:
            room = (self.minimumWidth(), self.minimumHeight())
            self._layout_labels(p, specs[2])
            if (self.minimumWidth(), self.minimumHeight()) != room:
                self.room_changed.emit()
        return specs

    def _layout_labels(self, p, text_specs) -> None:
        from PySide6.QtGui import QFontMetricsF, QPolygonF, QTransform

        metrics = QFontMetricsF(p.font())
        height = metrics.height()
        horizontal = self.orientation in ("bottom", "top")
        sizes = [(metrics.horizontalAdvance(text), height) for _rect, _flags, text in text_specs]
        centers = [rect.center().x() if horizontal else rect.center().y() for rect, _flags, _text in text_specs]

        angle = 0
        if self.orientation == "bottom" and len(centers) > 1:
            order = sorted(range(len(centers)), key=centers.__getitem__)
            pairs = list(itertools.pairwise(order))
            gaps = [centers[b] - centers[a] for a, b in pairs]
            if any((sizes[a][0] + sizes[b][0]) / 2 + _LABEL_GAP > gap for (a, b), gap in zip(pairs, gaps, strict=True)):
                # Turned names stand side by side like slanted bars, `gap * sin(angle)` apart.
                angle = 45 if all(height + _LABEL_GAP <= gap * math.sin(math.radians(45)) for gap in gaps) else 90

        frames, polygons = [], []
        for (rect, _flags, _text), (width, h), center in zip(text_specs, sizes, centers, strict=True):
            if angle:
                # The name's upper right corner at the tick, shifted so that its middle line
                # meets the tick; turned about that corner.
                shift = h * math.sin(math.radians(angle)) / 2
                transform = QTransform().translate(center - shift, rect.top()).rotate(-angle)
                local = QRectF(-width, 0, width, h)
            else:
                transform = QTransform()
                if horizontal:
                    local = QRectF(center - width / 2, rect.top(), width, h)
                elif self.orientation == "left":
                    local = QRectF(rect.right() - width, center - h / 2, width, h)
                else:
                    local = QRectF(rect.left(), center - h / 2, width, h)
            frames.append((transform, local))
            polygons.append(transform.map(QPolygonF(local)))

        self.label_angle = angle
        self._frames = frames
        self.label_polygons = polygons

        own = self.mapRectFromParent(self.geometry())
        overhang = (0.0, 0.0)
        if polygons:
            boxes = [polygon.boundingRect() for polygon in polygons]
            if horizontal:
                overhang = (max(0.0, own.left() - min(b.left() for b in boxes)), max(0.0, max(b.right() for b in boxes) - own.right()))
            else:
                overhang = (max(0.0, own.top() - min(b.top() for b in boxes)), max(0.0, max(b.bottom() for b in boxes) - own.bottom()))
        if overhang != self._overhang:
            self.prepareGeometryChange()
            self._overhang = overhang

        # The room for the names across the axis: pyqtgraph's own measure while they are
        # horizontal (so a horizontal category axis is as high as before), else what the turned
        # names reach below the axis -- exact, not only grown, so the axis shrinks back too.
        if angle and polygons:
            reach = max(b.bottom() for b in (polygon.boundingRect() for polygon in polygons)) - text_specs[0][0].top()
            if abs(reach - self.textHeight) > 0.5:
                self.textHeight = reach
                self._updateHeight()
        elif text_specs:
            trimmed = [rect.width() if self.orientation in ("left", "right") else rect.height() for rect, _flags, _text in text_specs]
            super()._updateMaxTextSize(max(trimmed))

    def drawPicture(self, p, axisSpec, tickSpecs, textSpecs) -> None:
        if not self.label_angle or len(self._frames) != len(textSpecs):
            super().drawPicture(p, axisSpec, tickSpecs, textSpecs)
            return
        super().drawPicture(p, axisSpec, tickSpecs, [])  # line and ticks; sets font, pen and clip
        flags = int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextDontClip)
        for (_rect, _flags, text), (transform, local) in zip(textSpecs, self._frames, strict=True):
            p.save()
            p.setTransform(transform, True)
            p.drawText(local, flags, text)
            p.restore()


class ZoomAxisItem(pg.AxisItem):
    """An `AxisItem` that turns a left-button drag along the axis strip into a zoom of that one axis alone.

    Dragging below (`orientation='bottom'`/`'top'`) or beside
    (`'left'`/`'right'`) an axis draws an accent-colored band the same way
    the ViewBox's own rubber band previews a `RectMode` zoom
    (`set_rubber_band_color`), and on release sets that one axis's visible
    range to the span the band covers — `setXRange`/`setYRange`, leaving
    the other axis exactly as it was. Double-clicking the axis resets that
    one axis to its full data range (`ViewBox.childrenBoundingRect`, the
    same bounds a plain `ViewBox.autoRange()` — a whole-plot reset — would
    use), again without touching the other axis.

    pyqtgraph's base `AxisItem` does not do this out of the box: its own
    `mouseDragEvent`/`mouseClickEvent` exist only to forward the event to
    the linked ViewBox restricted to this axis (`axis=0`/`1`), which for a
    left-button drag in `RectMode` (the mode every plot using this class
    sets) takes the *non*-rectangle branch of `ViewBox.mouseDragEvent` —
    since that branch requires `axis is None` — i.e. it silently pans just
    this one axis, with no visual feedback and no way to *set* a range
    rather than nudge it. This class replaces that forwarding for the left
    button; every other button (a right-button drag, see
    `pan_with_right_drag`) is still forwarded exactly as the base class
    would, so panning by dragging an axis still works.

    A finished drag emits the linked ViewBox's `sigRangeChangedManually`
    with only this axis set in the mask, exactly as pyqtgraph's own wheel
    and rectangle zoom do for theirs, so a view that tracks user zooms
    (`detector_view.PairCorrelationView`) sees this one too. `on_reset`,
    if given, replaces the double-click reset above — for a view whose
    "full range" is not simply the children's bounding rect.

    Pass a dict of these as `pg.PlotWidget(axisItems=...)`'s
    `'bottom'`/`'left'` entries; nothing about it is specific to any one
    view.
    """

    def __init__(
        self,
        orientation: str,
        *,
        color: tuple[int, int, int] | None = None,
        on_reset: Callable[[], None] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(orientation, **kwargs)
        self._on_reset = on_reset
        self._is_x_axis = orientation in ("top", "bottom")
        self._band = QGraphicsRectItem(0, 0, 1, 1, self)
        # `color=None` (every call site at the time of writing) resolves to
        # the current theme's accent lazily, at construction time, rather
        # than a fixed default evaluated once at class-definition time —
        # which would freeze in whichever theme happened to be active when
        # this module was first imported. `set_color` keeps it in sync with
        # later theme switches.
        _style_zoom_band(self._band, color if color is not None else theme_color("accent"))

    def set_on_reset(self, on_reset: Callable[[], None] | None) -> None:
        """Replace what a double-click on this axis does (see `on_reset` of the constructor), for a
        plot that is built before the callable it needs exists."""
        self._on_reset = on_reset

    def set_color(self, color: tuple[int, int, int]) -> None:
        """Re-style the drag-to-zoom band's color — e.g. when the plot theme changes."""
        _style_zoom_band(self._band, color)

    def _strip_rect(self) -> QRectF:
        """This axis's own drawing strip, in its local coordinates — `boundingRect()` before tick-length adjustment.

        `boundingRect()` itself is intentionally not used for the band: it
        is padded out on the side facing the plot to cover ticks drawn in
        the negative (inward) direction, which would let the band creep
        into the ViewBox's own area. This is the same unpadded rect
        `AxisItem.boundingRect()` starts from before doing that.
        """
        return self.mapRectFromParent(self.geometry())

    def _value_at(self, local_pos: QPointF, view: pg.ViewBox) -> float:
        """This axis's data value under `local_pos` (in this item's own local coordinates)."""
        data_pos = view.mapSceneToView(self.mapToScene(local_pos))
        return data_pos.x() if self._is_x_axis else data_pos.y()

    def _show_band(self, start_pos: QPointF, current_pos: QPointF) -> None:
        strip = self._strip_rect()
        if self._is_x_axis:
            lo, hi = sorted((start_pos.x(), current_pos.x()))
            self._band.setRect(lo, strip.top(), hi - lo, strip.height())
        else:
            lo, hi = sorted((start_pos.y(), current_pos.y()))
            self._band.setRect(strip.left(), lo, strip.width(), hi - lo)
        self._band.show()

    def _apply_zoom(self, start_pos: QPointF, end_pos: QPointF, view: pg.ViewBox) -> None:
        lo, hi = sorted((self._value_at(start_pos, view), self._value_at(end_pos, view)))
        if hi <= lo:  # a click, or a drag too small to register a span
            return
        if self._is_x_axis:
            view.setXRange(lo, hi, padding=0)
        else:
            view.setYRange(lo, hi, padding=0)
        view.sigRangeChangedManually.emit([self._is_x_axis, not self._is_x_axis])

    def _reset_axis(self, view: pg.ViewBox) -> None:
        if self._on_reset is not None:
            self._on_reset()
            return
        bounds = view.childrenBoundingRect()
        if bounds is None:
            return
        if self._is_x_axis:
            view.setXRange(bounds.left(), bounds.right())
        else:
            view.setYRange(bounds.top(), bounds.bottom())

    def mouseDragEvent(self, event) -> None:
        view = self.linkedView()
        if view is None:
            return
        # Same gate the base class uses: a drag that started inside the
        # linked ViewBox itself (possible near the axis, where ticks drawn
        # in the negative/inward direction make this item's boundingRect
        # overlap the ViewBox's own) is left to the ViewBox, not claimed
        # here just because it later crossed into the axis strip.
        if view.sceneBoundingRect().contains(event.buttonDownScenePos()):
            event.ignore()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            # Base-class behavior for every other button — a right-button
            # drag pans (see pan_with_right_drag), restricted to this axis.
            view.mouseDragEvent(event, axis=0 if self._is_x_axis else 1)
            return

        event.accept()
        if event.isFinish():
            self._band.hide()
            self._apply_zoom(event.buttonDownPos(), event.pos(), view)
        else:
            self._show_band(event.buttonDownPos(), event.pos())

    def mouseClickEvent(self, event) -> None:
        view = self.linkedView()
        if view is None:
            return
        if event.double() and event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self._reset_axis(view)
            return
        view.mouseClickEvent(event)


# --- Light/dark plot theme ----------------------------------------------
#
# One global theme (see `set_theme`) applies to every open view and every
# dataset loaded afterwards. pyqtgraph's own `setConfigOption` only sets
# the *default* new items are created with, so switching an already-open
# view also needs its existing widgets re-styled directly; `restyle_view`/
# `restyle_axes` do that generic part (background, axis lines and labels),
# called once per view at construction and again whenever a view has
# subscribed with `on_theme_changed`. Colors specific to one view (the mass
# spectrum curve) are looked up here by name via
# `theme_color` and re-applied by that view itself.
#
# Colormaps (viridis, the diverging Saxey significance scale) are
# deliberately not part of this: they read fine on both backgrounds, so
# swapping them would only add risk without a reason. `accent` (below) *is*
# part of the theme: the logo's green reads well on black but is too close
# to white's luminance to stay visible there (measured contrast ratio
# ~2.3:1 against white, under the 3:1 usually recommended for a graphical
# UI element — see the darker `LIGHT` variant's own comment), so it needs
# the same per-theme treatment as `guide_line`.

DARK = "dark"
LIGHT = "light"

# background/foreground match pyqtgraph's own un-configured defaults ('k'
# and 'd'), so the default (dark) theme looks exactly like it always has.
_THEME_COLORS = {
    DARK: {
        "background": (0, 0, 0),
        "foreground": (150, 150, 150),
        "neutral_curve": (150, 150, 150),
        "guide_line": (255, 255, 255, 150),
        # The logo's own green, #8FB746 — ~9:1 contrast against this
        # theme's black background, plenty visible unchanged.
        "accent": LOGO_GREEN,
        # Status-bar notice "Computing... showing previous result" (_stale_hint.py): amber,
        # a dark pill with light text here, a light pill with dark text on the other theme.
        "hint_background": (120, 53, 15),
        "hint_text": (253, 230, 138),
        # A matrix cell with too few pairs to show a value (succession_view.py): a neutral
        # gray set apart from the diverging scale's center (near-black here).
        "empty_cell": (72, 72, 72),
        # A detector bin of the field map with ions, but fewer than the minimum (field_view.py): a
        # gray fainter than `empty_cell`, so that bins without any ion (drawn in the background
        # color) and bins that lack statistics are told apart without drawing the eye.
        "few_ions_cell": (52, 52, 52),
        # A bin of the field map with a ratio, but no field: the ratio lies outside the range of the
        # field model (or the pair has no coefficients). A mid gray, well apart from `few_ions_cell`
        # and the background, crossed by a dash in `outside_model_mark` (field_view.py, issue #91).
        "outside_model_cell": (118, 118, 118),
        "outside_model_mark": (0, 0, 0),
        # Lines between the cells of a matrix and its frame (succession_view.py): light enough to
        # stand out from the near-black center of the dark theme's diverging scale.
        "matrix_grid": (140, 140, 140),
        # The two curves of "multiples vs. successive singles" (detector_view.py): the accent's lime
        # and its complementary violet, both light enough for black. The second curve is also
        # dashed, so color is not the only cue.
        "curve_multiple": (170, 215, 85),
        "curve_successive": (178, 140, 255),
    },
    LIGHT: {
        "background": (255, 255, 255),
        "foreground": (40, 40, 40),
        "neutral_curve": (70, 70, 70),
        "guide_line": (30, 30, 30, 170),
        # #647F3E, a darker green also present in the logo (not an
        # arbitrarily tinted version of #8FB746): ~4.5:1 contrast against
        # this theme's white background, comfortably past the 3:1 minimum
        # where the plain logo green above only reaches ~2.3:1.
        "accent": LOGO_GREEN_DARK,
        "hint_background": (253, 230, 138),
        "hint_text": (120, 53, 15),
        "empty_cell": (200, 200, 200),
        "few_ions_cell": (226, 226, 226),
        "outside_model_cell": (150, 150, 150),
        "outside_model_mark": (40, 40, 40),
        # and dark enough to stand out from the white center of the light theme's scale
        "matrix_grid": (90, 90, 90),
        # Deeper lime (~4.5:1 against white; the accent's own light variant is too dull next to
        # the violet) and deep violet (~10:1); clearly different in hue and lightness.
        "curve_multiple": (92, 140, 18),
        "curve_successive": (91, 45, 160),
    },
}


class IntegerZoomAxisItem(IntegerTickAxisItem, ZoomAxisItem):
    """A `ZoomAxisItem` whose ticks are on integers only (`IntegerTickAxisItem`): the pulse statistics
    view's x axis, zoomed like the mass spectrum's (issue #120)."""


# The key under which `_plot_export.limit_export_marker_width` stores, on a ScatterPlotItem, the
# width on the x axis its markers may take up in an export.
MARKER_LIMIT_KEY = "_lime_export_marker_width"

_SAMPLE_SCREEN_SIZE = (20.0, 16.0)  # the room of a legend symbol on screen, in pixels
_SAMPLE_PER_FONT = (1.6, 1.2)  # and in an export, in font sizes


class LegendSample(pg.GraphicsWidget):
    """The symbol of one legend entry, drawn from the plot item it stands for (a `BarGraphItem`: a
    rectangle with the bars' fill and edge; a `ScatterPlotItem`: its marker), so that colors, edge
    and marker size are those of the plot -- also after the theme or an export has restyled the
    item. Use as `LegendItem(sampleType=LegendSample)`.

    In an export (`set_export`, called by `_plot_export._Restyle`) the marker is the width the
    plot's markers are given there (`marker_body_px`, device pixels, edge not included, at most
    as wide as the x axis range the item stands for, `limit_export_marker_width`) and its edge
    as thick as the export's line width; the symbol's box follows the font size.
    """

    sigClicked = Signal(object)

    def __init__(self, item) -> None:
        super().__init__()
        self.item = item
        self._export: tuple[float, float, float] | None = None
        self._set_box(*_SAMPLE_SCREEN_SIZE)

    def _set_box(self, width: float, height: float) -> None:
        size = QSizeF(width, height)
        self.setMinimumSize(size)
        self.setPreferredSize(size)
        self.setMaximumSize(size)
        self.resize(size)

    def set_export(self, font_pt: float, marker_body_px: float, marker_edge_px: float, resolution_scale: float) -> None:
        """Draw for an export at a font size of `font_pt`, with markers `marker_body_px` wide and
        edges `marker_edge_px` thick (device pixels); `resolution_scale` as the plot's markers."""
        self._export = (marker_body_px, marker_edge_px, resolution_scale)
        self._set_box(_SAMPLE_PER_FONT[0] * font_pt, _SAMPLE_PER_FONT[1] * font_pt)
        self.update()

    def clear_export(self) -> None:
        self._export = None
        self._set_box(*_SAMPLE_SCREEN_SIZE)
        self.update()

    def marker_width_px(self, device_px_per_unit: float = 1.0) -> float | None:
        """The width in device pixels (edge not included) the marker is drawn at, None for a
        symbol that is no marker. `device_px_per_unit`: device pixels per unit of this item's
        coordinates (the scene's scale in an export)."""
        item = self.item
        if not isinstance(item, pg.ScatterPlotItem):
            return None
        if self._export is None:
            return float(item.opts["size"])
        body, edge, _scale = self._export
        data_width = item.__dict__.get(MARKER_LIMIT_KEY)
        view_box = item.getViewBox()
        if data_width is None or view_box is None:
            return body
        x_lo, x_hi = view_box.viewRange()[0]
        per_data_unit = view_box.width() / (x_hi - x_lo) * device_px_per_unit
        return max(min(body, data_width * per_data_unit - edge), 1.0)

    def mouseClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            event.accept()
            self.sigClicked.emit(self.item)

    def paint(self, painter, *_args) -> None:
        item = self.item
        rect = self.rect()
        painter.setRenderHint(painter.RenderHint.Antialiasing, True)
        if isinstance(item, pg.BarGraphItem):
            painter.setPen(pg.mkPen(item.opts.get("pen")))
            painter.setBrush(pg.mkBrush(item.opts.get("brush")))
            painter.drawRect(rect.adjusted(2, 2, -2, -2))
        elif isinstance(item, pg.ScatterPlotItem):
            transform = painter.transform()
            scale = math.hypot(transform.m11(), transform.m12()) or 1.0
            pen = QPen(pg.mkPen(item.opts.get("pen")))
            if self._export is not None:
                pen.setWidthF(self._export[1])
            width = self.marker_width_px(scale)
            painter.setPen(pen)
            painter.setBrush(pg.mkBrush(item.opts.get("brush")))
            painter.translate(rect.center())
            painter.scale(width / scale, width / scale)  # cosmetic pen: its width stays in device pixels
            painter.drawPath(pg.graphicsItems.ScatterPlotItem.Symbols[item.opts["symbol"]])


class _ThemeNotifier(QObject):
    changed = Signal(str)


_notifier = _ThemeNotifier()
_current_theme = DARK


# Default diverging colormap per theme, for scales symmetric about a center (Saxey
# significance, coevaporation matrix). "berlin" (Crameri; matplotlib >= 3.10) runs light blue
# - near-black - light red: its dark center blends with the dark theme's black background,
# where RdBu_r's white center would glare. On a white background RdBu_r's white center is the
# calm one, so the light theme keeps it.
DIVERGING_DARK_CENTER = "berlin"
_DEFAULT_DIVERGING_COLORMAP = {DARK: DIVERGING_DARK_CENTER, LIGHT: "RdBu_r"}


# The diverging colormaps offered where a scale is symmetric about a center (Saxey significance,
# field map): each has a neutral center, so the sign of a deviation stays legible. "berlin" has a
# dark center (blue - black - red), RdBu_r a white one. A scale the user picks stays, whatever the theme.
DIVERGING_COLORMAPS = ["RdBu_r", DIVERGING_DARK_CENTER, "PiYG", "PRGn", "seismic", "coolwarm"]


def default_diverging_colormap() -> str:
    """The current theme's default diverging colormap name (matplotlib)."""
    return _DEFAULT_DIVERGING_COLORMAP[_current_theme]


def get_theme() -> str:
    """The current global plot theme, `DARK` or `LIGHT`."""
    return _current_theme


def theme_color(name: str) -> tuple:
    """One of the current theme's colors, by name — see `_THEME_COLORS` for the available names."""
    return _THEME_COLORS[_current_theme][name]


def set_theme(theme: str) -> None:
    """Switch the global plot theme and notify every view subscribed with `on_theme_changed`.

    Also updates pyqtgraph's own `background`/`foreground` config options,
    so anything created after this call (a newly loaded dataset's views)
    picks up the new theme without further action. A no-op if `theme` is
    already the current one.
    """
    global _current_theme
    if theme not in _THEME_COLORS:
        raise ValueError(f"unknown theme {theme!r}")
    if theme == _current_theme:
        return
    _current_theme = theme
    pg.setConfigOption("background", theme_color("background"))
    pg.setConfigOption("foreground", theme_color("foreground"))
    _notifier.changed.emit(theme)


def override_theme(theme: str) -> tuple:
    """Make `theme_color` (and pyqtgraph's default colors) answer for `theme`, without notifying
    any view; returns what was in effect before, for `restore_theme`.

    For the plot export (`_plot_export.py`), which restyles only the one view whose plot it
    renders (its `_apply_theme`), not every open view the way `set_theme` does, and restores the
    previous state in the same synchronous call.
    """
    global _current_theme
    if theme not in _THEME_COLORS:
        raise ValueError(f"unknown theme {theme!r}")
    previous = (_current_theme, pg.getConfigOption("background"), pg.getConfigOption("foreground"))
    _current_theme = theme
    pg.setConfigOption("background", theme_color("background"))
    pg.setConfigOption("foreground", theme_color("foreground"))
    return previous


def restore_theme(previous: tuple) -> None:
    """Undo `override_theme`: the theme and pyqtgraph's default colors exactly as they were."""
    global _current_theme
    _current_theme, background, foreground = previous
    pg.setConfigOption("background", background)
    pg.setConfigOption("foreground", foreground)


def on_theme_changed(slot: Callable[[str], None]) -> None:
    """Subscribe `slot` to future `set_theme` calls.

    Not called for the theme already in effect when a view subscribes —
    apply that once yourself (views do this by calling their own
    `_apply_theme` once at the end of `__init__`).
    """
    _notifier.changed.connect(slot)


TICK_LENGTH = 5  # px on screen (pt in an export), outward from the axis line


def axis_line_width(axis: pg.AxisItem) -> float:
    """The width of `axis`' line in the axis' own units: what an export sets
    (`axis.tick_style["width"]`, pt), else 1 (a cosmetic 1 px line on screen)."""
    return float((getattr(axis, "tick_style", None) or {}).get("width", 1.0))


class _OutwardTickSpecs:
    """`generateDrawSpecs` of an axis drawn as in MATLAB (issue #78), installed per axis by
    `style_axis`: what pyqtgraph lays out, with

    - the axis line just outside the plot area: its inner edge on the ViewBox's edge (pyqtgraph
      puts its center 1 unit outside, which at 1 pt left a gap and at 2 pt reached in);
    - at a corner where the perpendicular axis is drawn too, both lines' centers meeting in one
      point, with square caps: the corner square is covered by both, nothing sticks out beyond
      either line's outer edge, whatever the width. A free end stops at the plot area's edge;
    - every tick starting at the axis line and pointing away from the plot area, with flat ends
      (pyqtgraph starts them at the ViewBox's edge, its square cap reaching half a line into the
      plot, and by default points them into it), and kept inside the plot area's extent along the
      axis;
    - no tick at a corner, where the perpendicular axis stands, major or minor (within a line
      width of it): it would only lengthen the other axis' line, a stroke beside it. The label
      there stays (e.g. the "0" of a count axis);
    - no tick of a labeled level without its label: pyqtgraph leaves out a label whose text would
      reach past either end of the axis and kept the tick (multiplicity 16, the field's 120).
      A level without labels of its own keeps every tick (`_unlabeled_major_ticks`);
    - in an export (`tick_style["export"]`), a full tick where it carries a label and half of one
      where it does not; pyqtgraph draws its finer levels shorter (2/3, 1/2) whether labeled or not,
      and on an integer axis such as the multiplicity every other labeled tick came out short.

    The text stays where pyqtgraph puts it, beyond the ticks (`tickLength` positive, so the axis
    keeps room for them). A grid axis is left as pyqtgraph draws it. A weak reference: the axis
    holds this object, not the other way round."""

    def __init__(self, axis: pg.AxisItem) -> None:
        self._axis = weakref.ref(axis)

    def __call__(self, painter):
        axis = self._axis()
        # The tick levels pyqtgraph lays the ticks out from, to tell a tick's level afterwards.
        seen = []
        had = "tickValues" in axis.__dict__
        original = axis.tickValues

        def recording(*args):
            levels = original(*args)
            seen.append(levels)
            return levels

        axis.tickValues = recording
        try:
            specs = type(axis).generateDrawSpecs(axis, painter)
        finally:
            if had:
                axis.tickValues = original
            else:
                del axis.tickValues
        view = axis.linkedView()
        if specs is None or axis.grid is not False or view is None:
            return specs
        if axis._tickLevels is not None:
            levels = [(None, [v for v, _text in level]) for level in axis._tickLevels]
        else:
            levels = seen[-1] if seen else []
        (line_pen, _start, _end), tick_specs, text_specs = specs
        style = getattr(axis, "tick_style", None) or {}
        width = axis_line_width(axis)
        bounds = axis.mapRectFromParent(axis.geometry())
        # The plot area exactly: `rect()`, not the ViewBox's `boundingRect()` (half a unit larger,
        # which put the line half a unit off the edge).
        inner = view.mapRectToItem(axis, view.rect())
        orientation = axis.orientation
        vertical = orientation in ("left", "right")
        across = 0 if vertical else 1  # the coordinate across the axis
        out = -1.0 if orientation in ("left", "top") else 1.0
        edge = {"left": inner.left(), "right": inner.right(), "top": inner.top(), "bottom": inner.bottom()}[orientation]
        stop = {"left": bounds.right(), "right": bounds.left(), "top": bounds.bottom(), "bottom": bounds.top()}[orientation]
        line = edge + out * width / 2
        lo, hi = (inner.top(), inner.bottom()) if vertical else (inner.left(), inner.right())
        plot = axis.parentItem()
        first, last = ("top", "bottom") if vertical else ("left", "right")

        def drawn(side: str) -> bool:
            other = plot.axes.get(side, {}).get("item") if isinstance(plot, pg.PlotItem) else None
            return other is not None and other.isVisible()

        # At a corner the centers meet in the other line's center, `width / 2` beyond the edge;
        # a free end stops half a width short, so that its square cap ends on the edge.
        start = lo - width / 2 if drawn(first) else lo + width / 2
        end = hi + width / 2 if drawn(last) else hi - width / 2
        pen = QPen(line_pen)
        pen.setCapStyle(Qt.PenCapStyle.SquareCap)
        if vertical:
            axis_spec = (pen, pg.Point(line, start), pg.Point(line, end))
        else:
            axis_spec = (pen, pg.Point(start, line), pg.Point(end, line))

        along = 1 - across
        labeled = [rect.center().y() if vertical else rect.center().x() for rect, _flags, _text in text_specs]
        full = abs(axis.style["tickLength"])
        # Where the perpendicular axis stands, no tick (issue #78): it would only lengthen that
        # axis' line. Within a line width of the corner, major or minor; the label stays.
        corners = [edge_value for side, edge_value in ((first, lo), (last, hi)) if drawn(side)]
        unlabeled = self._unlabeled_major_ticks(axis, bounds, levels, len(tick_specs), labeled)
        ticks = []
        for index, (tick_pen, p1, p2) in enumerate(tick_specs if hi - lo > width else ()):  # none on a collapsed plot
            position = p1[along]
            if any(abs(position - corner) < width for corner in corners) or index in unlabeled:
                continue
            if style.get("export"):
                length = full if any(abs(position - c) <= 0.5 for c in labeled) else full / 2
            else:
                length = abs(p2[across] - stop)  # pyqtgraph's length for the tick's level
            position = min(max(position, lo + width / 2), hi - width / 2)
            tick_pen = QPen(tick_pen)
            tick_pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            p_start, p_end = pg.Point(0, 0), pg.Point(0, 0)
            p_start[along] = p_end[along] = position
            p_start[across] = line
            p_end[across] = line + out * length
            ticks.append((tick_pen, p_start, p_end))
        return axis_spec, ticks, text_specs

    @staticmethod
    def _unlabeled_major_ticks(axis, bounds, levels, count: int, labeled: list) -> set[int]:
        """The indices of the ticks that belong to a level carrying labels but have none: pyqtgraph
        leaves out a label whose text would reach past either end of the axis and kept its tick
        (issue #78). A level without labels -- minor ticks, a log axis' steps between decades --
        keeps them. pyqtgraph lays the ticks out level by level, value by value, leaving out those
        beyond the axis (`AxisItem.generateDrawSpecs`); the same walk gives each tick its level.
        Empty where the walk does not give the same number of ticks (nothing is left out then)."""
        r0, r1 = axis.range
        dif = r1 - r0
        if dif == 0:
            return set()
        if axis.orientation in ("left", "right"):
            scale = -bounds.height() / dif
            offset = r0 * scale - bounds.height()
        else:
            scale = bounds.width() / dif
            offset = r0 * scale
        ends = sorted(x * scale - offset for x in axis.range)
        walk = [
            (i, value * scale - offset)
            for i, (_spacing, values) in enumerate(levels)
            for value in values
            if ends[0] <= value * scale - offset <= ends[1]
        ]
        if len(walk) != count:
            return set()

        def has_label(x: float) -> bool:
            return any(abs(x - c) <= 0.5 for c in labeled)

        # A label belongs to the first level with a tick there: a log axis' minor level repeats the
        # decades, whose labels are the major level's, and is not a labeled level for that.
        def first_level(x: float) -> int:
            return min(i for i, other in walk if abs(other - x) <= 0.5)

        labeled_levels = {first_level(x) for i, x in walk if has_label(x)}
        return {index for index, (i, x) in enumerate(walk) if i in labeled_levels and not has_label(x)}


def style_axis(axis: pg.AxisItem) -> None:
    """Draw `axis` as LIME draws every axis (issue #78): ticks outward, the line flush with the
    plot area, a closed corner (`_OutwardTickSpecs`), on screen and, through `tick_style`, in an
    export. Called for every axis by `restyle_axes`; a second call changes nothing."""
    if not isinstance(axis.__dict__.get("generateDrawSpecs"), _OutwardTickSpecs):
        axis.generateDrawSpecs = _OutwardTickSpecs(axis)
    # A frame line -- no ticks, no values: a color bar's other three sides -- keeps its length, so
    # that it reserves no room for ticks it does not have (pyqtgraph adds a positive length).
    frame = axis._tickLevels == [] and not axis.style["showValues"]
    if axis.style["tickLength"] <= 0 and not frame:
        axis.setStyle(tickLength=abs(axis.style["tickLength"]) or TICK_LENGTH)
    axis.picture = None
    axis.update()


def restyle_axes(plot_item: pg.PlotItem) -> None:
    """Re-apply the current theme's foreground color to `plot_item`'s axis lines and labels, and
    draw its axes as every axis in LIME is drawn (`style_axis`: ticks outward, closed corner).

    `pg.ColorBarItem` is a `PlotItem` subclass too (it has its own numeric
    scale), so this also covers an embedded color bar — its gradient itself
    is untouched, only the axis it's drawn against.
    """
    pen = pg.mkPen(theme_color("foreground"))
    for name in ("left", "right", "top", "bottom"):
        axis = plot_item.getAxis(name)
        if axis is not None:
            axis.setPen(pen)
            axis.setTextPen(pen)
            style_axis(axis)


def restyle_view(view: pg.GraphicsView) -> None:
    """Re-apply the current theme's background to `view`, and its axes if it has one `PlotItem` (a `pg.PlotWidget`).

    A `pg.GraphicsLayoutWidget` holding more than one item (or none) has no
    single `getPlotItem`; restyle an item added to it (e.g. a
    `ColorBarItem`) directly with `restyle_axes` instead.
    """
    view.setBackground(theme_color("background"))
    plot_item = view.getPlotItem() if hasattr(view, "getPlotItem") else None
    if plot_item is not None:
        restyle_axes(plot_item)


def adapt_species_color(color: QColor) -> QColor:
    """Adapt a range file species color (chosen for a dark background) to the current theme.

    Unchanged in `DARK` mode. In `LIGHT` mode, darkened by fixing its HSV
    value to about 70% and slightly boosting saturation: range file colors
    are typically light and saturated so they pop against black, which
    washes them out against white without this.
    """
    if get_theme() == DARK:
        return QColor(color)
    hue, saturation, _value, alpha = color.getHsvF()
    if hue < 0:  # achromatic (gray); QColor.fromHsvF/setHsvF rejects a negative hue
        hue = 0.0
    adapted = QColor()
    adapted.setHsvF(hue, min(saturation * 1.15, 1.0), 0.70, alpha)
    return adapted


# The label of every axis that shows the depth below the top of the reconstruction (the field view's
# course, the PME profiles along z): the same words, the same unit, everywhere.
DEPTH_AXIS_LABEL = "Depth below the top of the reconstruction"
DEPTH_AXIS_UNITS = "nm"


class FittedLabelMixin:
    """A bottom axis whose label stays whole and in the middle (issue #146); mix in before an `AxisItem`.

    pyqtgraph places an axis label only when the axis is resized, with the width the text has then,
    so a longer text set on an axis already laid out started where the shorter one had started. Here
    the label is placed after every change of text too: in the middle of the axis, pushed inward
    where that would reach past the plot, and wrapped where it is wider than the whole plot. The
    text (`labelText`, what exports record) is not changed."""

    def resizeEvent(self, ev=None) -> None:
        super().resizeEvent(ev)
        self._fit_label()

    def _updateLabel(self) -> None:
        super()._updateLabel()
        self._fit_label()

    def _fit_label(self) -> None:
        label, plot = self.label, self.parentItem()
        if label is None or plot is None:  # closed, or not yet in its plot
            return
        width = plot.size().width()
        height_before = label.boundingRect().height()
        label.setTextWidth(-1)
        if label.boundingRect().width() > width > 0:
            option = label.document().defaultTextOption()
            option.setAlignment(Qt.AlignmentFlag.AlignHCenter)
            label.document().setDefaultTextOption(option)
            label.setTextWidth(width)
        box = label.boundingRect()
        left = max((self.size().width() - box.width()) / 2, -self.x())
        left = min(left, width - self.x() - box.width())
        label.setPos(left, self.size().height() - box.height() + 5)  # 5: AxisItem.resizeEvent's nudge
        self.picture = None
        if box.height() != height_before:
            self._updateHeight()  # room for the lines the label now has


class DepthAxisItem(FittedLabelMixin, pg.AxisItem):
    """The bottom axis of a plot that can show the depth (`set_depth_axis_label`), whose label is
    long; pass it as `axisItems={"bottom": DepthAxisItem("bottom")}`."""


class _ShrinkingLabelItem(pg.LabelItem):
    """A `LabelItem` that asks for no size of its own: its owner sets its height, and its text is
    wrapped to the width there is (`WrappingTitlePlotItem`)."""

    def setText(self, text, **args) -> None:
        super().setText(text, **args)
        plot = self.parentItem()  # an export sets the text again in its own font, and sets it back
        if isinstance(plot, WrappingTitlePlotItem):
            plot._fit_title()

    def updateMin(self) -> None:
        self.setMinimumWidth(0)
        self.setMinimumHeight(0)
        self._sizeHint = {Qt.SizeHint.MaximumSize: (-1, -1)}  # every other hint 0; any size allowed
        self.updateGeometry()


class WrappingTitlePlotItem(pg.PlotItem):
    """A `PlotItem` whose title is wrapped to the plot's width, over as many lines as it needs
    (issue #146). pyqtgraph's title is one line in a row of fixed height, and its width is the
    plot's minimum width: a long hint made the plot wider than its panel, cut off at the right."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.layout.removeItem(self.titleLabel)
        self.titleLabel.setParentItem(None)
        self.titleLabel = _ShrinkingLabelItem("", size="11pt", parent=self)
        self.layout.addItem(self.titleLabel, 0, 0, 1, 3)  # over the y axis too: fewer lines
        self.setTitle(None)

    def setTitle(self, title=None, **args) -> None:
        super().setTitle(title, **args)
        self._fit_title()

    def resizeEvent(self, ev) -> None:
        super().resizeEvent(ev)
        self._fit_title()

    def _fit_title(self) -> None:
        label = getattr(self, "titleLabel", None)
        width = self.size().width()
        if not isinstance(label, _ShrinkingLabelItem) or not label.isVisibleTo(self) or width <= 0:
            return
        option = label.item.document().defaultTextOption()
        option.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        label.item.document().setDefaultTextOption(option)
        label.item.setTextWidth(width)
        height = label.item.boundingRect().height()
        if height != label.maximumHeight():
            label.setMaximumHeight(height)
            self.layout.setRowFixedHeight(0, height)
        label.resizeEvent(None)  # center the text in its row


def set_depth_axis_label(plot) -> None:
    """Label the bottom axis of `plot` as the depth, `DEPTH_AXIS_LABEL` (nm). Without an SI prefix:
    below 1000 nm or above, the unit stays nm."""
    plot.setLabel("bottom", DEPTH_AXIS_LABEL, units=DEPTH_AXIS_UNITS)
    plot.getAxis("bottom").enableAutoSIPrefix(False)


def add_map_hint(plot: pg.PlotWidget) -> pg.TextItem:
    """A line of text in the middle of a map, hidden until `set_map_hint` gives it one: for a map
    in which not a single pixel has a value, which would otherwise be a plain gray area without
    a word why. Not data (the data export reads no text item); it does not count for the range."""
    item = pg.TextItem(anchor=(0.5, 0.5))
    item.setZValue(10)
    item.setVisible(False)
    plot.addItem(item, ignoreBounds=True)
    return item


def set_map_hint(item: pg.TextItem, text: str | None, rect: QRectF | None = None) -> None:
    """Show `text` in the middle of `rect` (the map's area, plot coordinates), or hide the hint
    for None. In the theme's text color: call again after a change of theme."""
    if not text or rect is None:
        item.setVisible(False)
        return
    item.setText(text, color=theme_color("foreground"))
    item.setPos(rect.center())
    item.setVisible(True)


def map_hint_text(item: pg.TextItem) -> str:
    """The hint shown, empty while it is hidden (for tests and scripts)."""
    return item.toPlainText() if item.isVisible() else ""


# Color of a range whose file entry has no color (`RrngData.species_colors[i] is None`).
NO_COLOR_FALLBACK = (150, 150, 150)


def species_color(color_hex: str | None) -> QColor:
    """The theme-adapted display color of a species, from its range file color (hex without '#').

    The one mapping every view uses for a species (range table, species selector, mass
    spectrum fills, Saxey bands), so a species looks the same everywhere. A species without
    a color in the file gets the fixed `NO_COLOR_FALLBACK` gray.
    """
    return adapt_species_color(QColor(f"#{color_hex}") if color_hex else QColor(*NO_COLOR_FALLBACK))


class DecadeLabelZoomAxisItem(ZoomAxisItem):
    """A `ZoomAxisItem` that, on a logarithmic scale, writes a number at the powers of ten only.

    pyqtgraph adds a level of ticks at 2, 3, ... 9 times each power of ten when the axis spans fewer than
    about four decades, and labels it like the others, so the same plot is labelled with powers of ten
    only at one zoom and crowded with "2·10³", "3·10³", ... at another -- the time-of-flight spectrum,
    which spans about three decades of counts, against the mass spectrum, which spans five. The ticks stay,
    unnumbered: the same labels at every range (issue #123)."""

    def tickStrings(self, values, scale, spacing):
        strings = super().tickStrings(values, scale, spacing)
        if not self.logMode:
            return strings
        return [
            text if abs(float(v) - round(float(v))) < 1e-9 else ""
            for v, text in zip(values, strings, strict=True)
        ]
