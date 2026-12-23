"""The layout constants of every panel in the main window and its tabs (issue #134).

One set of numbers, so panels line up and the gaps between them match. Before this, the left
column had no margins at all (dataset list) next to the style's 9 px (species selection), the
dataset list was 2 px below "Meta analysis" but 5 px (Windows 11) or 4 px (Fusion) above the
species selection, the settings groups stood 4 px apart and the other panels of a tab 6 px, and
the panels LIME draws itself had padding of 8, 9 or 12 px and corners of 4, 6 or 8 px.

- `OUTER_MARGIN`: from the window's edge (and the menu and status bar) to the content.
- `GAP`: between neighbouring panels -- the spacing of the layouts that stack panels, the
  handles of the splitters between them, and the strips of settings group headers.
- `PADDING`: inside a panel, from its edge to its content -- a tab page, an explanation card, an
  open settings group, a value tile, an error banner.
- `radius()`: the corners of every area -- the radius the style draws a list's frame with,
  measured at the pixel ratio being painted at (`radius`), not a figure per style: about 4.6 px under
  Windows 11 (at ratio 2) and 0.8 under Fusion, whose lists are square but for half a pixel's bevel.
  Lists, tables and other frames the style draws keep the style's corners; the panels LIME draws
  itself (tiles, cards, banners, notices, settings group headers) and the tab page's frame are
  painted with that radius (`paint_panel`, `PanelBackground`, `main_window._DatasetTabs`). Painted,
  not set in a style sheet: a style sheet takes whole pixels (4.5 px drew 5).

These are logical pixels; Qt scales them with the screen. Controls inside a panel (a row of
labels and spin boxes) keep the style's spacing between them.

Where gaps are meant between what is *drawn*, a style that draws a widget inside its rectangle
counts: the Windows 11 style draws a list's frame 1 px inside the widget, the frame of a tab page
not. `drawn_frame_insets` measures that, so the layout can take it off (the gaps in the main window's
top left corner, `main_window.corner_geometry`).
"""

from __future__ import annotations

import math
from typing import NamedTuple

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QBoxLayout,
    QFrame,
    QLabel,
    QLayout,
    QLayoutItem,
    QListView,
    QSizePolicy,
    QSplitter,
    QStyle,
    QStyleOption,
    QStyleOptionFrame,
    QVBoxLayout,
    QWidget,
)

OUTER_MARGIN = 6
GAP = 6
PADDING = 8


def _first_drawn(image: QImage) -> tuple[float, float, float, float]:
    """(left, top, right, bottom): the distance from each side of `image` to its first pixel that is
    not transparent, on the middle row and the middle column, in logical pixels of the image."""
    ratio = image.devicePixelRatio()
    width, height = image.width(), image.height()
    row = [image.pixelColor(x, height // 2).alpha() for x in range(width)]
    column = [image.pixelColor(width // 2, y).alpha() for y in range(height)]

    def first(values) -> int:
        return next((index for index, value in enumerate(values) if value), len(values))

    return first(row) / ratio, first(column) / ratio, first(row[::-1]) / ratio, first(column[::-1]) / ratio


def _transparent_image(size: QSize, ratio: float) -> QImage:
    image = QImage(round(size.width() * ratio), round(size.height() * ratio), QImage.Format.Format_ARGB32_Premultiplied)
    image.setDevicePixelRatio(ratio)
    image.fill(Qt.GlobalColor.transparent)
    return image


def _drawn(widget: QWidget, option: QStyleOption, draw) -> tuple[float, float, float, float]:
    widget.ensurePolished()
    image = _transparent_image(option.rect.size(), widget.devicePixelRatioF())
    painter = QPainter(image)
    draw(painter)
    painter.end()
    return _first_drawn(image)


def drawn_frame_insets(frame: QFrame) -> tuple[float, float, float, float]:
    """How far inside its rectangle the style draws the frame of `frame` (a list, for one): (left,
    top, right, bottom) in logical pixels, a multiple of a device pixel. The frame is drawn as
    `QFrame` draws it (`CE_ShapedFrame`) into a transparent image at the widget's pixel density; the
    first drawn pixel from each side on the middle row and column, so rounded corners do not count.
    Drawn, not rendered: rendering a widget of a window that is not shown makes the splitters above it
    count as laid out (`_splitter_common.was_laid_out`). `frame` is a Python subclass (for
    `initStyleOption`)."""
    option = QStyleOptionFrame()
    frame.initStyleOption(option)
    option.rect = QRect(0, 0, 120, 80)
    return _drawn(frame, option, lambda p: frame.style().drawControl(QStyle.ControlElement.CE_ShapedFrame, option, p, frame))


def drawn_primitive_insets(widget: QWidget, element: QStyle.PrimitiveElement, option: QStyleOption):
    """`drawn_frame_insets` for a primitive the style draws for `widget` into `option.rect` (which
    starts at 0, 0), e.g. the frame of a tab widget's page."""
    return _drawn(widget, option, lambda p: widget.style().drawPrimitive(element, option, p, widget))


_NOISE = 3  # an alpha (of 255) up to which a pixel counts as not drawn


def drawn_corner_radii(image: QImage) -> list[float]:
    """The radius of the four corners (top left, top right, bottom right, bottom left) of what is
    drawn on the transparent `image`, in logical pixels of the image.

    Per corner, how much of each pixel is covered: its alpha over that of the outline (the first
    pixel drawn on the middle row, seen from that side), at most 1. The outside of the corner is filled
    from the corner pixel over the pixels covered less than half, in a square reaching to the middle;
    its area is the sum of the uncovered parts of those pixels and of the ones bordering them, less
    the strips along the two straight edges (their widths summed the same way along the middle row
    and column). A quarter circle of radius R leaves (1 - pi / 4) R^2 uncovered in its corner.
    Summing coverage, not counting pixels, keeps an antialiased arc and a faint outer ring at their
    weight and makes the result the same at every pixel ratio for a shape that does not change with
    it (a corner cut off by half a pixel's bevel: 0.76)."""
    width, height = image.width(), image.height()
    n = min(width, height) // 2
    corners = ((0, 0, 1, 1), (width - 1, 0, -1, 1), (width - 1, height - 1, -1, -1), (0, height - 1, 1, -1))
    return [_corner_radius(image, x0, y0, sx, sy, n) / image.devicePixelRatio() for x0, y0, sx, sy in corners]


def _corner_radius(image: QImage, x0: int, y0: int, sx: int, sy: int, n: int) -> float:
    """`drawn_corner_radii` for the corner at the pixel `x0, y0`, inward along `sx, sy`, over an
    `n` x `n` square; in device pixels."""

    def alpha(i: int, j: int) -> int:
        return image.pixelColor(x0 + sx * i, y0 + sy * j).alpha()

    edge = next((value for value in (alpha(i, n) for i in range(n)) if value > _NOISE), 0)
    if not edge:
        return 0.0

    def cover(i: int, j: int) -> float:
        return min(alpha(i, j) / edge, 1.0)

    def strip(values) -> float:  # the uncovered width up to the first pixel covered at least half
        total = 0.0
        for value in values:
            total += 1.0 - value
            if value >= 0.5:
                break
        return total

    width_x = strip(cover(i, n) for i in range(n))
    width_y = strip(cover(n, j) for j in range(n))
    seen: set[tuple[int, int]] = set()
    stack, area = [(0, 0)], 0.0
    while stack:
        i, j = stack.pop()
        if (i, j) in seen or not (0 <= i < n and 0 <= j < n):
            continue
        seen.add((i, j))
        c = cover(i, j)
        area += 1.0 - c
        if c < 0.5:
            stack += [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
    corner = area - (width_x * n + width_y * n - width_x * width_y)
    return math.sqrt(max(corner, 0.0) / (1 - math.pi / 4))


class _ListProbe(QListView):
    """A list, for `initStyleOption` (protected, so a Python subclass)."""


_radius_cache: dict[tuple[str, float], float] = {}


def radius(ratio: float = 1.0) -> float:
    """The radius of every area's corners, in logical pixels, when painted at the pixel ratio
    `ratio`: the radius the application's style draws a list's frame with (`CE_ShapedFrame`, into a
    transparent image at `ratio`; `drawn_corner_radii`, the mean of the four). Measured once per
    style and ratio. Per ratio because a style snaps its outline to the device pixels: the Windows 11
    list's corner measures 5.4 at ratio 1 and 4.6 at ratio 2, Fusion's 1.1 and 0.76."""
    style = QApplication.style()
    key = (style.name(), round(ratio, 3))
    if key not in _radius_cache:
        probe = _ListProbe()
        try:
            probe.ensurePolished()
            option = QStyleOptionFrame()
            probe.initStyleOption(option)
            option.rect = QRect(0, 0, 32, 32)
            image = _transparent_image(option.rect.size(), ratio)
            painter = QPainter(image)
            style.drawControl(QStyle.ControlElement.CE_ShapedFrame, option, painter, probe)
            painter.end()
        finally:
            probe.deleteLater()
        radii = drawn_corner_radii(image)
        _radius_cache[key] = sum(radii) / len(radii)
    return _radius_cache[key]


def paint_ratio(painter: QPainter) -> float:
    """The pixel ratio `painter` paints at: that of the device it paints on, also when a widget is
    rendered into an image (`QWidget.render`), whose ratio may not be the screen's."""
    engine = painter.paintEngine()
    device = engine.paintDevice() if engine is not None else None
    return (device or painter.device()).devicePixelRatioF()


def paint_panel(
    painter: QPainter, rect: QRectF, fill: QColor, border: QColor | None = None, border_width: float = 1.0
) -> None:
    """Paint a panel filling `rect`: `fill`, inside a `border` `border_width` wide along its edge if
    one is given, with the corners of `radius()` at the painter's pixel ratio. Both as filled shapes
    (the border as the ring between two rounded rectangles), so the outline lies on `rect` and its
    corners have that radius exactly; a pen would draw half its width outside the path."""
    r = radius(paint_ratio(painter))
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    inner = rect
    if border is not None and border_width > 0:
        painter.setBrush(border)
        painter.drawRoundedRect(rect, r, r)
        inner = rect.adjusted(border_width, border_width, -border_width, -border_width)
        r = max(r - border_width, 0.0)
    painter.setBrush(fill)
    painter.drawRoundedRect(inner, r, r)
    painter.restore()


class PanelBackground(QObject):
    """The background of a panel LIME draws itself (a card, a banner, a notice): painted as
    `paint_panel` paints it, before the widget paints its content (a filter on its paint events). The
    widget's style sheet keeps the text color and padding, and a border of the same width but
    transparent where the panel has one, so the content stays where it was. `fill` is a color or a
    role of the widget's palette, None for no panel (a notice shown as plain text). Lives as long as the
    widget (its child)."""

    def __init__(
        self,
        widget: QWidget,
        fill: QColor | QPalette.ColorRole | None,
        border: QColor | None = None,
        border_width: float = 1.0,
    ) -> None:
        super().__init__(widget)
        self._widget = widget
        self._fill, self._border, self._border_width = fill, border, border_width
        widget.installEventFilter(self)

    def set_colors(self, fill: QColor | QPalette.ColorRole | None, border: QColor | None = None) -> None:
        self._fill, self._border = fill, border
        self._widget.update()

    def colors(self) -> tuple[QColor | None, QColor | None]:
        """(fill, border) as painted now; (None, None) for no panel."""
        if self._fill is None:
            return None, None
        fill = self._fill if isinstance(self._fill, QColor) else self._widget.palette().color(self._fill)
        return fill, self._border

    def eventFilter(self, watched, event) -> bool:
        if watched is self._widget and event.type() == QEvent.Type.Paint:
            fill, border = self.colors()
            if fill is None:
                return False
            painter = QPainter(self._widget)
            paint_panel(painter, QRectF(self._widget.rect()), fill, border, self._border_width)
            painter.end()
        return False


class FrameParts(NamedTuple):
    """A frame as the style draws it, measured (`drawn_frame_parts`): where its border lies inside
    the frame's rectangle on each side, how wide the border is and its color, and the fill inside.
    Logical pixels."""

    left: float
    top: float
    right: float
    bottom: float
    border: QColor
    width: float
    fill: QColor


_parts_cache: dict[tuple, FrameParts] = {}


def drawn_frame_parts(widget: QWidget, element: QStyle.PrimitiveElement, option: QStyleOption, ratio: float) -> FrameParts:
    """The parts of the frame the style draws as `element` for `widget` (e.g. the frame of a tab
    widget's page), drawn into a transparent 48 x 48 image at the pixel ratio `ratio`: the border is the
    color of the first pixel drawn on the middle row from the left, its width the run of that color,
    the fill the color in the middle; on each side the border starts at the first pixel of the
    border's color, so a shadow outside it (Fusion draws one below a page's frame) is passed over.
    Measured once per style, palette and ratio."""
    key = (widget.style().name(), widget.palette().cacheKey(), round(ratio, 3), int(element))
    if key not in _parts_cache:
        option.rect = QRect(0, 0, 48, 48)
        image = _transparent_image(option.rect.size(), ratio)
        painter = QPainter(image)
        widget.style().drawPrimitive(element, option, painter, widget)
        painter.end()
        size = image.width()
        middle = size // 2

        def color(x: int, y: int) -> QColor:
            return image.pixelColor(x, y)

        def same(a: QColor, b: QColor) -> bool:
            return sum(abs(p - q) for p, q in zip(a.getRgb(), b.getRgb(), strict=True)) <= _NOISE

        row = [color(x, middle) for x in range(size)]
        start = next((x for x, c in enumerate(row) if c.alpha() > _NOISE), 0)
        border = row[start]
        width = next((x for x in range(start, size) if not same(row[x], border)), size) - start

        def inset(points) -> float:
            return next((index for index, (x, y) in enumerate(points) if same(color(x, y), border)), 0) / ratio

        _parts_cache[key] = FrameParts(
            left=start / ratio,
            top=inset([(middle, y) for y in range(size)]),
            right=inset([(x, middle) for x in range(size - 1, -1, -1)]),
            bottom=inset([(middle, y) for y in range(size - 1, -1, -1)]),
            border=border,
            width=width / ratio,
            fill=color(middle, middle),
        )
    return _parts_cache[key]


def set_padding(layout: QLayout) -> None:
    """`PADDING` on all four sides of `layout`, the layout of a panel."""
    layout.setContentsMargins(PADDING, PADDING, PADDING, PADDING)


def relayout_upwards(widget: QWidget | None) -> None:
    """Have every layout from `widget` up to its window ask again for the minimum sizes below it: each
    widget on the way is told (`updateGeometry`) and gets a layout request of its own. Called from a
    layout's `setGeometry`, i.e. inside a layout pass, where `updateGeometry()` invalidates only up to
    the first layout that is itself being laid out, without asking for another pass; a changed
    minimum then reached the window only with the next unrelated change (issue #153)."""
    while widget is not None:
        widget.updateGeometry()
        QCoreApplication.postEvent(widget, QEvent(QEvent.Type.LayoutRequest))
        if widget.isWindow():
            break
        widget = widget.parentWidget()


class HeightForWidthVBoxLayout(QVBoxLayout):
    """A `QVBoxLayout` whose minimum height is what its items need at the width it has.

    A `QBoxLayout` lays items whose height depends on their width out at their `heightForWidth`, but
    counts only their `minimumSize` in its own minimum: one line of a wrapping text. At the window's
    minimum size it then had less height than its items took, and the items above the stretchable
    one were squeezed (issue #153: the Field view's disclaimer, wrapped onto three lines at the
    minimum width, took 32 px from the settings groups above it). Here a wrapping text (a `QLabel`
    with a height for its width) counts with its `heightForWidth` at the width last laid out, as the
    box gives it; a change is passed up to the window (`relayout_upwards`). Only a text: a container's
    `heightForWidth` is the height it would like (the Succession view's scrolled matrix and field,
    684 px), not the one it needs, and a `FlowLayout` row has its lines in its minimum already."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._needed = 0  # the minimum height at the width laid out last (0: not laid out yet)

    def _needed_at(self, width: int) -> int:
        left, top, right, bottom = self.getContentsMargins()
        inner = width - left - right
        total, shown = 0, 0
        for index in range(self.count()):
            item = self.itemAt(index)
            if item.isEmpty():  # a hidden widget (0) or a spacer: no spacing beside it
                total += item.minimumSize().height()
                continue
            shown += 1
            if isinstance(item.widget(), QLabel) and item.hasHeightForWidth():
                width = min(max(item.minimumSize().width(), inner), item.maximumSize().width())
                total += max(item.heightForWidth(width), item.minimumSize().height())
            else:
                total += item.minimumSize().height()
        return total + max(shown - 1, 0) * max(self.spacing(), 0) + top + bottom

    def minimumSize(self) -> QSize:
        size = super().minimumSize()
        if self._needed > size.height():
            size.setHeight(self._needed)
        return size

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        if rect.width() < super().minimumSize().width():
            return  # not laid out yet (0 wide, or the size a widget starts with)
        needed = self._needed_at(rect.width())
        if needed != self._needed:
            self._needed = needed
            self.invalidate()
            relayout_upwards(self.parentWidget())


def page_layout(widget: QWidget) -> QVBoxLayout:
    """The vertical layout of a tab page: `PADDING` to the page's edges, `GAP` between panels; its
    minimum height counts wrapped lines (`HeightForWidthVBoxLayout`)."""
    layout = HeightForWidthVBoxLayout(widget)
    set_padding(layout)
    layout.setSpacing(GAP)
    return layout


def stack(layout: QBoxLayout) -> QBoxLayout:
    """`layout` as a stack of panels inside another panel's area: no margins of its own, `GAP`
    between its items. Returns `layout`."""
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(GAP)
    return layout


def panel_splitter(splitter: QSplitter) -> QSplitter:
    """`splitter`, with a handle `GAP` wide: the gap between the panels it divides. Returns it."""
    splitter.setHandleWidth(GAP)
    return splitter


class EqualButtonsLayout(QLayout):
    """Buttons of equal width that span the layout: side by side, each an equal share of the width,
    where every button fits at its preferred width; otherwise one below the other, each the full
    width. `GAP` between them (side by side, a remainder of the division goes into the gaps, so the
    buttons stay equally wide and the row still ends on the right edge).

    The minimum height is that of the stack, whatever the width: a parent that sizes itself from the
    minimum (a splitter pane) must not give the buttons less than they need one below the other. A
    `FlowLayout` added with `addLayout` did, and the list below covered "Remove all" at the window's
    minimum size."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self.setContentsMargins(0, 0, 0, 0)
        if parent is not None:
            policy = QSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            policy.setHeightForWidth(True)
            parent.setSizePolicy(policy)

    def addItem(self, item: QLayoutItem) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def _shown(self) -> list[QLayoutItem]:
        return [item for item in self._items if not item.isEmpty()]

    def _row_height(self, items) -> int:
        return max((item.sizeHint().height() for item in items), default=0)

    def _side_by_side(self, items, width: int) -> bool:
        wanted = max((item.sizeHint().width() for item in items), default=0)
        return len(items) > 1 and width >= len(items) * wanted + (len(items) - 1) * GAP

    def _stack_height(self, items) -> int:
        return len(items) * self._row_height(items) + max(len(items) - 1, 0) * GAP

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        items = self._shown()
        return self._row_height(items) if self._side_by_side(items, width) else self._stack_height(items)

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation.Horizontal

    def sizeHint(self) -> QSize:
        items = self._shown()
        wanted = max((item.sizeHint().width() for item in items), default=0)
        return QSize(len(items) * wanted + max(len(items) - 1, 0) * GAP, self._row_height(items))

    def minimumSize(self) -> QSize:
        items = self._shown()
        return QSize(max((item.minimumSize().width() for item in items), default=0), self._stack_height(items))

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        items = self._shown()
        if not items:
            return
        height = self._row_height(items)
        if self._side_by_side(items, rect.width()):
            gaps = len(items) - 1
            each = (rect.width() - gaps * GAP) // len(items)
            extra = rect.width() - len(items) * each - gaps * GAP  # less than the number of buttons
            x = rect.x()
            for index, item in enumerate(items):
                item.setGeometry(QRect(x, rect.y(), each, height))
                x += each + GAP + (1 if index < extra else 0)
        else:
            for index, item in enumerate(items):
                item.setGeometry(QRect(rect.x(), rect.y() + index * (height + GAP), rect.width(), height))
