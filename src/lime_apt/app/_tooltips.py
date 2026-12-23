"""How long a tooltip stays: one place for the whole application.

Qt hides a tooltip after 10 s plus 40 ms for every character beyond the 100th (`QTipLabel`,
measured here with Qt 6 and the windows11 style: a short tip was still there at 9 s and gone at
10 s). That already is the wanted minimum, but it is a default of Qt that the application neither
states nor controls, and any code that calls `QToolTip.showText` with its own time would differ.
`install_tooltip_duration` makes it the application's: a filter on the `QApplication` takes every
`QEvent.ToolTip`, finds the text the widget would show and shows it with `tooltip_duration_ms`.
`show_tooltip` is the same for a tooltip shown from code (the detector map of the field view).

Covered: the tooltip of any widget, also that of a plot (its viewport hands the event to the
scroll area), of a table, list or tree cell (`Qt.ToolTipRole`), of a header section, of a tab, of
an item in a graphics scene. Not covered, so Qt's own 10 s apply there: the tooltip of a menu
entry or tool button action (`QMenu` and `QToolBar` show those themselves), and a cell whose text
Qt shows as a tooltip because it is cut off (it has no tooltip of its own).
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QGraphicsView,
    QHeaderView,
    QTabBar,
    QToolTip,
    QWidget,
)

# How long a tooltip stays at least, and the time for each character beyond the 100th that Qt adds.
TOOLTIP_MS = 10_000
_MS_PER_EXTRA_CHARACTER = 40
_FREE_CHARACTERS = 100


def tooltip_duration_ms(text: str) -> int:
    """How long `text` stays: `TOOLTIP_MS`, and 40 ms for every character beyond the 100th, as Qt
    gives a long text more time to be read."""
    return TOOLTIP_MS + _MS_PER_EXTRA_CHARACTER * max(0, len(text) - _FREE_CHARACTERS)


def show_tooltip(
    global_pos: QPoint, text: str, widget: QWidget | None = None, rect: QRect | None = None, duration_text: str | None = None
) -> None:
    """`QToolTip.showText` with the application's duration. `rect` (in `widget`'s coordinates):
    the tooltip goes when the mouse leaves it. `duration_text`: the plain text the duration is
    measured on when `text` is rich text (its markup is not read)."""
    duration = tooltip_duration_ms(text if duration_text is None else duration_text)
    QToolTip.showText(global_pos, text, widget, QRect() if rect is None else rect, duration)


def _item_view_tip(view: QAbstractItemView, pos: QPoint) -> tuple[str, QRect] | None:
    if isinstance(view, QHeaderView):
        section = view.logicalIndexAt(pos)
        model = view.model()
        if section < 0 or model is None:
            return None
        text = model.headerData(section, view.orientation(), Qt.ItemDataRole.ToolTipRole)
        if not text:
            return None
        if view.orientation() == Qt.Orientation.Horizontal:
            rect = QRect(view.sectionViewportPosition(section), 0, view.sectionSize(section), view.height())
        else:
            rect = QRect(0, view.sectionViewportPosition(section), view.width(), view.sectionSize(section))
        return str(text), rect
    index = view.indexAt(pos)
    if not index.isValid():
        return None
    text = index.data(Qt.ItemDataRole.ToolTipRole)
    return (str(text), view.visualRect(index)) if text else None


def _graphics_tip(view: QGraphicsView, pos: QPoint) -> str | None:
    item = view.itemAt(pos)
    while item is not None:
        if item.toolTip():
            return item.toolTip()
        item = item.parentItem()
    return None


def tooltip_at(widget: QWidget, pos: QPoint) -> tuple[str, QRect | None] | None:
    """(text, rect where it holds) the tooltip event at `pos` of `widget` shows, or None for none.
    The rect is None where the tooltip belongs to the whole widget."""
    owner = widget.parentWidget()
    if isinstance(owner, QAbstractScrollArea) and owner.viewport() is widget:
        # The viewport of a table, list or plot: the event is the scroll area's.
        if isinstance(owner, QAbstractItemView):
            found = _item_view_tip(owner, pos)
            if found is not None:
                return found
        elif isinstance(owner, QGraphicsView):
            text = _graphics_tip(owner, pos)
            if text:
                return text, None
        return (owner.toolTip(), None) if owner.toolTip() else None
    if isinstance(widget, QTabBar):
        tab = widget.tabAt(pos)
        if tab >= 0 and widget.tabToolTip(tab):
            return widget.tabToolTip(tab), widget.tabRect(tab)
    return (widget.toolTip(), None) if widget.toolTip() else None


class _TooltipDuration(QObject):
    """The application-wide filter of `install_tooltip_duration`."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() != QEvent.Type.ToolTip or not isinstance(watched, QWidget):
            return False
        found = tooltip_at(watched, event.pos())
        if found is None:
            return False  # no tooltip here: Qt tries the parent widget, and the default for the rest
        text, rect = found
        show_tooltip(event.globalPos(), text, watched, rect)
        return True


def install_tooltip_duration(app: QApplication) -> QObject:
    """Show every tooltip of `app` for `tooltip_duration_ms`. Returns the filter, which `app`
    owns; remove it with `app.removeEventFilter` (the tests do)."""
    tooltip_filter = _TooltipDuration(app)
    app.installEventFilter(tooltip_filter)
    return tooltip_filter
