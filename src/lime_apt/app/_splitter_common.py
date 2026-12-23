"""Safe saving and restoring of `QSplitter` states across sessions.

Two things went wrong with plain `saveState`/`restoreState`:

- A splitter that was never laid out (its tab never shown during the session) still holds the
  placeholder sizes from `setSizes([width, 1_000_000])`, and saving it stores them. Restored,
  `restoreState` scales them to the space actually available, so a pane with `200` next to
  `1_000_000` ends up with a fraction of a pixel -- found in a real settings store for the left
  column's dataset list (`[200, 1000000]`) and the mass spectrum's range table
  (`[1000000, 284]`).
- A state in which a pane was dragged down to (almost) nothing is restored as such; for a 3D
  view that means a GL widget of width 0, whose projection divided by that width.

`track_layout` marks a splitter once it has been shown at a real size, so the window only saves
splitters that were actually laid out; `restore_splitter_state` checks a saved state before
applying it and keeps the default split otherwise.

`TableRoom` (issue #149) sizes a splitter's pane by the columns of a table in it, as long as the
split is the program's own: the columns follow the font, a share of the width does not.
"""

from __future__ import annotations

from PySide6.QtCore import (
    QByteArray,
    QDataStream,
    QEvent,
    QIODevice,
    QObject,
    Qt,
    QTimer,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QBoxLayout,
    QSplitter,
    QTableView,
    QWidget,
)

# Dynamic property set on a splitter once it has been shown at a real size (`track_layout`).
LAID_OUT_PROPERTY = "limeLaidOut"

# Dynamic property set on a splitter whose split the user chose: a divider dragged, or a saved state
# restored (`mark_user_split`). From then on the program does not change the split by itself.
USER_SPLIT_PROPERTY = "limeUserSplit"

# No pane of a laid-out splitter is this large; a saved size at or above it is a placeholder
# from `setSizes` that was never replaced by a real layout.
PLACEHOLDER_SIZE = 100_000

# QSplitter.saveState() starts with this marker (Qt's SplitterMagic).
_SPLITTER_MAGIC = 0xFF


class _LayoutTracker(QObject):
    """Event filter marking its splitter as laid out once it is visible at a real size.

    Checks on Show as well as on Resize: when a widget is first shown, Qt delivers its pending
    resize *before* the widget counts as visible, so a Resize alone would miss that first
    layout."""

    def on_moved(self, *_args) -> None:
        """A divider dragged (`QSplitter.splitterMoved`, which `setSizes` does not send): the user's split."""
        mark_user_split(self.parent())

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() in (QEvent.Type.Resize, QEvent.Type.Show)
            and isinstance(watched, QWidget)
            and watched.isVisible()
            and watched.width() > 0
            and watched.height() > 0
        ):
            watched.setProperty(LAID_OUT_PROPERTY, True)
        return False


def track_layout(splitter: QSplitter) -> None:
    """Start tracking whether `splitter` gets laid out (see `was_laid_out`) and whether the user drags
    its divider (see `is_user_split`). The tracker is parented to the splitter, so it goes with it."""
    tracker = _LayoutTracker(splitter)
    splitter.installEventFilter(tracker)
    splitter.splitterMoved.connect(tracker.on_moved)


def was_laid_out(splitter: QSplitter) -> bool:
    """Whether `splitter` has been shown at a real size since `track_layout` -- only then do its
    sizes mean anything worth saving."""
    return bool(splitter.property(LAID_OUT_PROPERTY))


def splitter_state_sizes(state) -> list[int] | None:
    """The pane sizes stored in a `QSplitter.saveState()` byte array, or `None` if `state` is
    not one."""
    if not isinstance(state, QByteArray) or state.size() < 12:
        return None
    stream = QDataStream(state, QIODevice.OpenModeFlag.ReadOnly)
    if stream.readInt32() != _SPLITTER_MAGIC:
        return None
    stream.readInt32()  # version
    count = stream.readInt32()
    if count < 0 or state.size() < 12 + 4 * count:
        return None
    return [stream.readInt32() for _ in range(count)]


def minimum_extent(widget: QWidget, orientation: Qt.Orientation) -> int:
    """The smallest size `widget` accepts along `orientation` (its minimum size or minimum size
    hint, whichever is larger; 0 if neither is set)."""
    if orientation == Qt.Orientation.Horizontal:
        return max(widget.minimumWidth(), widget.minimumSizeHint().width(), 0)
    return max(widget.minimumHeight(), widget.minimumSizeHint().height(), 0)


def restore_splitter_state(splitter: QSplitter, state) -> bool:
    """Apply a saved state to `splitter` if it is usable; otherwise leave the default split.

    Usable means: a real splitter state with one size per pane, no placeholder size (see
    `PLACEHOLDER_SIZE`), and every pane at least its minimum extent (`minimum_extent`, which
    for a 3D view includes its 150 px minimum width). Returns whether it was applied.
    """
    sizes = splitter_state_sizes(state)
    if sizes is None or len(sizes) != splitter.count():
        return False
    orientation = splitter.orientation()
    for index, size in enumerate(sizes):
        if size >= PLACEHOLDER_SIZE:
            return False
        if size < max(minimum_extent(splitter.widget(index), orientation), 1):
            return False
    # `restoreState` also sets the handle width stored in the state: one saved before issue #134 had
    # the style's (5 or 4 px) and took the handle that is `GAP` wide between panels back to it.
    handle = splitter.handleWidth()
    restored = splitter.restoreState(state)
    splitter.setHandleWidth(handle)
    if restored:
        mark_user_split(splitter)
    return restored


def mark_user_split(splitter: QSplitter) -> None:
    """Record that the user chose `splitter`'s split (a drag, a restored state): `TableRoom` leaves
    it alone from then on."""
    splitter.setProperty(USER_SPLIT_PROPERTY, True)


def is_user_split(splitter: QSplitter) -> bool:
    return bool(splitter.property(USER_SPLIT_PROPERTY))


def table_need(table: QAbstractItemView) -> int:
    """The width `table` needs to show every column without horizontal scrolling: the header's length,
    the frame on both sides and a vertical scroll bar (counted whether shown or not, so that the
    columns still fit once more rows bring one)."""
    bar = 0
    if table.verticalScrollBarPolicy() != Qt.ScrollBarPolicy.ScrollBarAlwaysOff:
        bar = table.verticalScrollBar().sizeHint().width()
    return table.horizontalHeader().length() + 2 * table.frameWidth() + bar


class TableRoom(QObject):
    """Keeps pane `index` of a two-pane `splitter` wide enough for the columns of `table` (issue #149),
    as long as the split is the program's own (`is_user_split`).

    The columns' widths follow the font (Segoe UI 9 pt under Windows, DejaVu Sans under Linux, a
    larger system font), the pane's width did not: a fixed share of the splitter, or what is left
    beside a square plot. So the table scrolled where its columns would have fitted had the other
    pane given way a little.

    With `share` (other pane : this pane, the splitter's stretch factors) the pane is that share of the
    splitter, or what the columns need if that is more: the split the stretch factors gave before
    wherever the columns fit. Without `share` the pane is only widened where the columns need it, the
    split being the view's own otherwise. Either way the other pane keeps its minimum width (the
    splitter's own rule in `setSizes`: an explicit minimum width, else the minimum size hint); below
    that the table scrolls. A hidden or empty table needs nothing (the columns of an empty "Decay
    channels" table keep Qt's default width until channels are listed and the columns fitted).

    The pane's width goes to the table 1:1 (a column of panels); what lies between them is measured on
    the laid-out widgets, so a scroll bar that comes or goes with the new width is followed by the
    next check. A check runs on a timer of its own, after a resize of the splitter, a change of the
    columns, or the table being shown or hidden (`schedule`), never from inside a resize."""

    _MAX_FOLLOW_UPS = 4

    def __init__(self, splitter: QSplitter, index: int, table: QAbstractItemView, share: tuple[int, int] | None = None) -> None:
        super().__init__(splitter)
        self._splitter = splitter
        self._index = index
        self._table = table
        self._share = share
        self._follow_ups = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._apply)
        splitter.installEventFilter(self)
        table.installEventFilter(self)
        table.horizontalHeader().sectionResized.connect(self.schedule)
        splitter.splitterMoved.connect(self._on_moved)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if (kind == QEvent.Type.Resize and watched is self._splitter) or (
            kind in (QEvent.Type.Show, QEvent.Type.Hide) and watched is self._table
        ):
            self.schedule()
        return False

    def schedule(self, *_args) -> None:
        """Check the split once the event loop is back (a change from outside: the follow-ups start
        again)."""
        self._follow_ups = 0
        self._timer.start()

    def _on_moved(self, *_args) -> None:
        mark_user_split(self._splitter)

    def pane_target(self) -> int | None:
        """The width the pane should have now, or None to leave the split as it is."""
        splitter, i = self._splitter, self._index
        pane = splitter.widget(i)
        sizes = splitter.sizes()
        total = sum(sizes)
        if total <= 0 or pane.isHidden():
            return None
        need = 0
        if self._table.isVisible() and self._table.model() is not None and self._table.model().rowCount() > 0:
            need = sizes[i] + table_need(self._table) - self._table.width()
        if self._share is not None:
            other_share, own_share = self._share
            target = max(total - round(total * other_share / (other_share + own_share)), need)
        elif need > sizes[i]:
            target = need
        else:
            return None
        return max(0, min(target, total))  # `setSizes` keeps the other pane at the splitter's minimum

    def _apply(self) -> None:
        splitter = self._splitter
        if is_user_split(splitter) or not splitter.isVisible() or splitter.count() != 2:
            return
        target = self.pane_target()
        before = splitter.sizes()
        if target is None or target == before[self._index]:
            return
        sizes = [0, 0]
        sizes[self._index] = target
        sizes[1 - self._index] = sum(before) - target
        splitter.setSizes(sizes)
        if splitter.sizes() != before and self._follow_ups < self._MAX_FOLLOW_UPS:
            # What lies between pane and table (a scroll bar) may change with the new width.
            self._follow_ups += 1
            self._timer.start()


class TableBelowPlot(QObject):
    """A column of a plot widget above a panel holding a table (issue #146): the table is as high as
    its rows need and the plot has the rest. Where that would leave a plot less than `plot_height`
    (per plot shown), the table is lower and scrolls, down to the header and two rows; in a column
    lower still, both give way in the proportion of those two.

    The panel's maximum height is set (and its stretch above the plot's), never a minimum of the
    panel. The table's minimum height is set to the header and one row where its minimum size hint is
    more (Fusion: 70 px), which would otherwise make a table of few rows higher than they need. The rows are as high as the font needs, so that a low
    column shows more of them. The height depends on the number of rows, never on the selection."""

    ROWS_KEPT = 2
    _ROW_PADDING = 6

    def __init__(self, column: QBoxLayout, plot: QWidget, panel: QWidget, table: QTableView, plot_height: int) -> None:
        super().__init__(column.parentWidget())
        self._column, self._plot, self._panel, self._table = column, plot, panel, table
        self._plot_height = plot_height
        self._plots = 1
        self._normal = (column.stretch(column.indexOf(plot)), column.stretch(column.indexOf(panel)))
        self._active = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._apply)
        column.parentWidget().installEventFilter(self)
        panel.installEventFilter(self)
        model = table.model()
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset):
            signal.connect(self.schedule)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.LayoutRequest, QEvent.Type.FontChange):
            self.schedule()
        return False

    def schedule(self, *_args) -> None:
        self._timer.start()

    def set_active(self, active: bool) -> None:
        """Whether the panel with the table is the one shown; otherwise the column's own stretches."""
        self._active = active
        plot, panel = self._column.indexOf(self._plot), self._column.indexOf(self._panel)
        self._column.setStretch(plot, 1 if active else self._normal[0])
        self._column.setStretch(panel, 1000 if active else self._normal[1])
        self.schedule()

    def set_plot_count(self, plots: int) -> None:
        self._plots = max(plots, 1)
        self.schedule()

    def _apply(self) -> None:
        if not self._active or self._panel.isHidden():
            return
        table, layout = self._table, self._panel.layout()
        row = table.fontMetrics().height() + self._ROW_PADDING
        rows_header = table.verticalHeader()
        if rows_header.defaultSectionSize() != row:
            rows_header.setMinimumSectionSize(row)
            rows_header.setDefaultSectionSize(row)
        rows = table.model().rowCount()
        head = table.horizontalHeader().sizeHint().height() + 2 * table.frameWidth()
        need = head + rows * row
        kept = head + min(rows, self.ROWS_KEPT) * row
        # what the panel holds besides the table, with the spacing around it
        other = layout.spacing() * (layout.count() - 1)
        for i in range(layout.count()):
            item = layout.itemAt(i)
            if item.widget() is table:
                continue
            width = self._panel.width()
            other += item.heightForWidth(width) if item.hasHeightForWidth() else item.sizeHint().height()
        available = self._column.parentWidget().height() - self._column.spacing() - other
        if available - kept >= self._plot_height:
            height = min(need, max(kept, available - self._plot_height * self._plots))
        else:
            height = available * kept // (self._plot_height + kept)
        hint = table.minimumSizeHint().height()
        least = min(hint, head + row)
        if table.minimumHeight() != least:
            table.setMinimumHeight(least)  # instead of the hint, for the layout
        total = other + max(height, min(hint, head + max(rows, 1) * row))
        if self._panel.maximumHeight() != total:
            self._panel.setMaximumHeight(total)
