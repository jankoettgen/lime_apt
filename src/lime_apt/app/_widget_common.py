"""Small `QListWidget` helpers shared across `app/`, for views with narrow columns whose item
text can end up wider than the widget — not specific to a pyqtgraph plot (see `_plot_common.py`)
or the OpenGL volume scene (see `_gl_volume_common.py`), so kept separately from both.
"""

from __future__ import annotations

from PySide6.QtWidgets import QListWidget


def update_truncated_item_tooltips(list_widget: QListWidget, *, reserved_width: int = 0) -> None:
    """Set each row's tooltip to its own full text if that text doesn't currently fit, clear it otherwise.

    "Fit" is judged the same simple way the task that motivated this
    function described it: the item's text, measured with the list's own
    `fontMetrics()`, against the list's current `viewport().width()` — not
    `visualItemRect(item)`, which for a plain `QListWidget` reports the
    item's own *natural* size (wide enough for its full text) rather than
    anything clamped to the viewport, since by default such a widget grows
    a horizontal scrollbar instead of eliding; comparing against that rect
    would make every item look like it "fits" regardless of the widget's
    actual width. `reserved_width` narrows the comparison for a list whose
    items carry a leading icon (e.g. `species_selector_view.py`'s color
    swatches) — an approximation of the delegate's icon-plus-spacing
    reservation, not a pixel-exact one (that depends on the current style),
    deliberately on the small side: undershooting it makes a tooltip appear
    on rare borderline items that would in fact just barely fit, which is a
    minor nuisance, while overshooting it would leave some genuinely
    truncated items without one, the actual readability problem this exists
    to fix.

    Every row is revisited on every call, tooltip cleared if the text now
    fits (e.g. after the list was widened) rather than only ever added —
    otherwise a once-truncated item would keep an outdated tooltip forever.
    Callers must call this again themselves whenever the list's *items*
    change (added, removed, or the widget repopulated) — Qt has no single
    signal that would cover all of those — in addition to whatever calls it
    on a resize (see `TruncationAwareListWidget` below, which does that
    part automatically).
    """
    metrics = list_widget.fontMetrics()
    available = list_widget.viewport().width() - reserved_width
    for row in range(list_widget.count()):
        item = list_widget.item(row)
        text = item.text()
        if metrics.horizontalAdvance(text) > available:
            item.setToolTip(text)
        else:
            item.setToolTip("")


class TruncationAwareListWidget(QListWidget):
    """A `QListWidget` that re-runs `update_truncated_item_tooltips` on itself whenever it is resized.

    Covers the "the list's width changed" half of keeping tooltips
    accurate (a `QSplitter` drag, or the window itself being resized); the
    "the list's *items* changed" half is still the caller's job — see
    `update_truncated_item_tooltips`'s docstring for why a single override
    here cannot also cover that.
    """

    def __init__(self, parent=None, *, reserved_width: int = 0) -> None:
        super().__init__(parent)
        self._reserved_width = reserved_width

    def update_item_tooltips(self) -> None:
        update_truncated_item_tooltips(self, reserved_width=self._reserved_width)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.update_item_tooltips()
