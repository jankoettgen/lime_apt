"""Succession view: which species follows which, how fast and how close on the detector (issue #50).

Runs `lime_apt.io.rrng.assign_species` and `lime_apt.analysis.succession.successor_matrix` on a
`QThread` (see "Code conventions" in CONTRIBUTING.md); this module only calls those functions and
displays their result, no analysis logic of its own. Definitions, controls and what the matrix
does not say: docs/user_guide.md#succession-method; the explanation in the view says the same in
short.

The matrix: row = predecessor A (the species of the event before), column = successor B. Classes
are what the function returns: species with at least "Minimum single events" single events, "other",
"unranged" (outside every range), "ambiguous" (in the ranges of several species; issue #85). Species assignment needs a range file, as in `coevaporation_view`: without one
`set_dataset` shows only a hint, no controls, and starts nothing. The labels are the plain class
names, like the co-evaporation matrix's (that matrix draws no species colors).

What a cell shows (the quantity, Show, and the direction toggle):

- *Quantity*: pulse gap, P(next pulse), P(< 2 mm), P(< 5 mm) or count.
- *Excess*: the cell's value minus its control (the events in random order for gap, P(next
  pulse) and count; a partner of the same class from nearby in time for the distances), or *z*,
  that excess over its error. The color scale is diverging and symmetric about the *baseline* of
  the quantity -- the excess of all successive events pooled, what every cell carries
  regardless of species -- not about zero: a cell stands out against the baseline. The baseline is
  written above the matrix. For z and for the direction difference the center is 0.
- *Direction difference* (A -> B) - (B -> A): the only display that shows an order. Not offered
  for count (every class is entered as often as it is left, so counts carry no direction; the
  toggle is disabled with that explanation). A cell needs both orders to have enough pairs.

Cells with fewer than `MIN_PAIRS` pairs are left empty (neutral gray) and the detail field says why.

Thin lines between the cells and a frame around the matrix (the theme's "matrix_grid" color, which
stands out from the scale's center color in both themes) keep the cells apart where they are close
to the baseline and so close to the background. The displayed value is written in each cell, rounded
as in the detail field (z with one decimal), in black or white, whichever contrasts more with the color the
scale gives that cell (`_recolor_cell_texts`). While the cells are too small for the text (measured
in pixels, `_update_cell_text_visibility`) it is dropped, not shrunk until unreadable; the detail
field has the numbers either way. Gray cells stay empty.
The detail field -- a fixed field right of the matrix and its color bar, below the matrix in a narrow
window, in place of a tooltip, which vanishes while one reads it -- shows the numbers of the cell under
the mouse: the pairs, a table of all five quantities (value, control, excess +- error, z) with the
quantity chosen marked, the same for the reverse order and the direction difference +- error. A click
on a cell holds it (its box in the matrix gets a double frame), a click on it again, or beside the
matrix, releases it; without the mouse and a held cell the field shows a short hint. The field has
one size whatever it shows, so the matrix does not move (`_DetailPanel`). A gray cell says why.

Computing starts when the tab is first shown, not when the dataset is loaded (issue #50, follow-up):
the computation takes seconds on a few million events and tens of seconds and over a gigabyte on a
large dataset, which a view nobody opens should not cost (`ComputeWhenShownMixin`, shared with the
other views since issue #51): `set_dataset` only notes that a result is wanted, the showing makes
the request; a setting that changes while the tab is hidden (the species selection, another range
file) waits for the next showing. Once shown, the view behaves as
before: cache, recomputation on a changed setting.

Computed settings (`SuccessionRequest`): "Minimum single events", the number of permutations
("Permutations", at least 2 -- the error needs the spread of the control), "All events (slow)",
and the fixed constants below. Display only, computing nothing: quantity, Excess/z, direction
toggle, color scale and limits, theme. The cache key also holds the species assignment
(`_result_cache.species_assignment_key` of `dataset.effective_ranges`): another range file, or a
species deselected in the species list, is another key (the deselected species' ions then count as
unranged, as in the other species-aware views).

Another number of permutations shares everything but the permutations with the results of the
same other settings (issue #68): the computation starts from the `SuccessionParts` of the cached
result with the most permutations (`CachedRunMixin._shared_parts`, `_parts_key`) and computes only
the permutations missing -- none for fewer --, bit-identical to a computation from scratch. The
species assignment of the last computation is kept (`_species_cache`, int16), so only another
range assignment assigns the species again.

The drawing area is square, as in the Saxey plot: the plot is a `_plot_common.SquarePlotWidget`
(its ViewBox is kept square, the follow-up check runs on a timer of the widget's own), the view range
is exactly the matrix's box, so the matrix fills it and no black bands are left beside it, and the
color bar, embedded in the plot, stays directly right of it. `_MatrixArea` places the plot and the
detail field: side by side, the pair centered, while the window is wide enough, else the field below
the plot. The square's side is what the width or the height allows, whichever is less (the plot only
sets its width from its height, which in a tall, narrow window would be wider than the window).

The matrix image is passed to pyqtgraph transposed: `ImageItem` takes `image[x, y]`, and x is the
successor (columns) here, y the predecessor (rows); the co-evaporation matrix is symmetric and
never had to care.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from lime_apt.analysis.succession import (
    SuccessionParts,
    SuccessorMatrix,
    successor_matrix,
    successor_matrix_from_parts,
)
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._color_levels_common import (
    SYMMETRIC,
    ColorLevelsControl,
    RangeColorBarItem,
    auto_half_width,
)
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._gl_volume_common import wrap_controls_row
from lime_apt.app._layout_metrics import page_layout
from lime_apt.app._number_fields import SpinBox
from lime_apt.app._plot_common import (
    CategoryAxisItem,
    SquarePlotWidget,
    default_diverging_colormap,
    on_theme_changed,
    restyle_axes,
    restyle_view,
    theme_color,
)
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._result_cache import (
    CachedRunMixin,
    IdentityKey,
    LastResult,
    compact_species,
    result_cache_of,
    species_assignment_key,
)
from lime_apt.app._stale_hint import StaleResultHint
from lime_apt.app._view_settings import ViewSettings
from lime_apt.core.ion_names import species_name as display_species_name
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import Cancelled
from lime_apt.io.rrng import RrngData, assign_species

# A cell with fewer pairs than this is left empty: its means and probabilities would rest on a
# handful of events (study #37 left cells below 200 out as well).
MIN_PAIRS = 200

DEFAULT_MIN_SINGLES = 5000
DEFAULT_PERMUTATIONS = 3
MIN_PERMUTATIONS = 2

# Not settings of the view: passed to `successor_matrix` explicitly and part of every cache key.
BLOCK = 1000
WINDOW = 500
PARTNER_WINDOW = 500
BOOTSTRAP = 200
SEED = 0
FIXED_PARAMETERS = (BLOCK, WINDOW, PARTNER_WINDOW, BOOTSTRAP, SEED)

# quantity key -> (name in the combo and in texts, format of a value, format of a difference,
# decimals of the color scale's field for an excess, what the control is)
_QUANTITIES = {
    "gap": ("Pulse gap", ".3f", "+.3f", 3, "events in a random order"),
    "next": ("P(next pulse)", ".4f", "+.4f", 4, "events in a random order"),
    "d_lt2": ("P(< 2 mm)", ".4f", "+.4f", 3, "a partner of the class from nearby in time"),
    "d_lt5": ("P(< 5 mm)", ".4f", "+.4f", 3, "a partner of the class from nearby in time"),
    "count": ("Count", ".0f", "+.0f", 0, "events in a random order"),
}
_Z_DECIMALS = 1
# The entries of "Show" (data "excess" and "z"), for a cell's value and for the direction difference.
_SHOW_PLAIN = ("Excess over control", "z (excess / error)")
_SHOW_DIRECTION = ("Difference", "z (difference / error)")
_Z_FORMAT = "+.1f"
# Free pixels around a cell's text, horizontally and vertically, for it to be shown.
_TEXT_PAD_X = 4
_TEXT_PAD_Y = 2

_EXPLANATION_SUMMARY = (
    "Which species follows which in the next event, how soon and how close on the detector, each "
    "against a control. Read against the baseline, not against zero."
)
_EXPLANATION_DETAILS = (
    "Rows are the species of an event (the predecessor), columns the species of the next event "
    "(the successor). Pairs: consecutive single events (\"All events\": every ion of one event "
    "with every ion of the next, each pair of events weighing 1). Pairs with an event of m ≥ 8 "
    "are left out and not interpreted; their number is given above the matrix. A pulse gap of 1 "
    "is read as the next pulse. After a large event that is partly wrong: the acquisition can "
    "write one burst as two events, and the second part then appears as an event in the next "
    "pulse (also after events of 5 to 7 hits on some runs). How much of that this dataset has "
    "is shown in Multiplicity statistics, \"Events split across pulses\".\n\n"
    "Pulse gap: the pulses between the two events, divided by the local mean over ±500 events. "
    "P(next pulse): the share of pairs in consecutive pulses. P(< 2 mm), P(< 5 mm): the share of "
    "pairs whose two ions land that close on the detector. Excess is the value minus its "
    "control: the events permuted at random within blocks of 1000 (gap, P(next pulse), count), "
    "or a partner of the same class from nearby in time (distances). z is the excess over its "
    "error (block bootstrap).\n\n"
    "The color scale is centered on the baseline: the excess of all successive events pooled. "
    "Consecutive events land close together regardless of species, so almost every cell sits "
    "above zero in P(< 2 mm); a cell stands out against that baseline and its row, column and "
    "reverse order, not against zero. For z and for the direction difference the center is 0. "
    "The value is written in each cell while the cells are large enough for it; the field beside "
    "the matrix has all the numbers of the cell under the mouse, and of a cell held by a click "
    "(click it again, or beside the matrix, to release it). Gray cells have too few pairs.\n\n"
    "Direction difference (A → B) − (B → A) is the only display that shows an order. Counts "
    "show none: every class is entered as often as it is left, so N(A → B) − N(B → A) can only "
    "reflect a cycle over three or more classes. Not offered for count.\n\n"
    "What this does not say: the pulse gap is the time to the next registered event, not an "
    "energy or a cost of evaporation. \"Same place\" means the detector, not the lattice site "
    "(2 mm is no atomic distance). Whether A triggers B or both are steps of one local sequence "
    "is not separated. Observed multiplicity, and so which events are single events, depends on "
    "the detection efficiency: matrices of different instruments are not directly comparable. "
    "Species deselected in the species list count as unranged. Cells with fewer than "
    f"{MIN_PAIRS} pairs are left empty."
)


# The matrix area's own minimum: the plot is not made smaller than this. The area sits in a scroll
# area (`SuccessionView._matrix_scroll`), so what the area needs never becomes the minimum size of the
# view or of the main window (issue #16): when the window is smaller, the area scrolls.
_AREA_MIN_WIDTH = 330
_AREA_MIN_PLOT_HEIGHT = 240
_AREA_SIZE_HINT = QSize(760, 520)
_PLOT_MIN_SIDE = 220
# What the scroll area asks of the layout (the view's minimum size): enough for a sliver of the plot.
_SCROLL_MIN_SIZE = QSize(120, 120)
# The field beside the matrix: its width, the gap, and the width the plot needs beside it, below
# which the field goes under the plot.
_PANEL_WIDTH = 420
_PANEL_GAP = 12
_PANEL_PAD_X, _PANEL_PAD_Y = 10, 8
_MIN_PLOT_WIDTH_BESIDE = 400


class _DetailPanel(QFrame):
    """The detail field: a framed label with rich text, one size for every content.

    `fit_height` measures a text with every section (a held cell with both orders, the direction
    difference and a note) at the field's width and fixes the height to it, so that nothing the field
    shows can change its size -- and with it the matrix beside or above it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setFrameShadow(QFrame.Shadow.Plain)
        self.label = QLabel(self)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.label.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(_PANEL_PAD_X, _PANEL_PAD_Y, _PANEL_PAD_X, _PANEL_PAD_Y)
        layout.addWidget(self.label)
        self.setFixedWidth(_PANEL_WIDTH)

    def fit_height(self, sample_html: str) -> None:
        inner = _PANEL_WIDTH - 2 * _PANEL_PAD_X - 2 * self.frameWidth()
        self.label.setText(sample_html)
        height = self.label.heightForWidth(inner)
        self.setFixedHeight(height + 2 * _PANEL_PAD_Y + 2 * self.frameWidth() + 2)


class _MatrixArea(QWidget):
    """Places the square matrix plot and the detail field, without layouts.

    Wide enough (the plot gets `_MIN_PLOT_WIDTH_BESIDE` px beside the field): the plot and the field
    side by side, the pair centered, the field top-aligned with the plot. Else the field is centered
    below the plot. The plot is asked for the height the room has and given the room's width as its
    limit (`SquarePlotWidget.set_max_width`): it squares itself and takes the smaller side that the
    width and the height allow. The area places the plot and the field by the size the plot ended up
    with, again whenever the plot says it has settled (`SquarePlotWidget.checked`); it does not
    measure the plot's chrome itself (a measurement taken between a resize and the layout pass that
    follows is wrong by the size change, which fed back into the height and never settled)."""

    def __init__(self, plot: SquarePlotWidget, panel: _DetailPanel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._plot = plot
        self._panel = panel
        plot.setParent(self)
        panel.setParent(self)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        plot.checked.connect(self.place)
        self._beside = False
        self._room: QSize | None = None
        self._plot_minimum = QSize(0, 0)

    def is_beside(self, width: int | None = None) -> bool:
        """Whether the field sits beside the plot at this width (default: the room's width, see
        `set_room`, or the area's own)."""
        if width is None:
            width = self.width() if self._room is None else self._room.width()
        return width >= _MIN_PLOT_WIDTH_BESIDE + _PANEL_GAP + _PANEL_WIDTH

    def set_room(self, size: QSize) -> None:
        """The size of the scroll area's viewport, the room the area is looked at in. Its width
        decides the arrangement, not the area's own width -- that is never less than the minimum of
        the arrangement it is in, so a decision taken from it could never go back from beside to
        below. Its height is what the plot is given: the area itself may be taller (the field needs
        its height), and the plot is not made larger than what can be looked at at once."""
        self._room = QSize(size)
        beside = self.is_beside()
        if beside != self._beside:
            self._beside = beside
            self.updateGeometry()  # the minimum size depends on it: the scroll area asks again
        self.place()

    def minimumSizeHint(self) -> QSize:
        """What the plot and the field need at the current width: beside each other the field's
        height, below each other the plot's minimum plus the field. The scroll area around the area
        scrolls when its viewport is smaller."""
        plot = self._plot.minimum_plot_size()  # room for every class name (issue #58)
        if self.is_beside():
            return QSize(max(_MIN_PLOT_WIDTH_BESIDE, plot.width()) + _PANEL_GAP + _PANEL_WIDTH,
                         max(_AREA_MIN_PLOT_HEIGHT, plot.height(), self._panel.height()))
        return QSize(max(_AREA_MIN_WIDTH, _PANEL_WIDTH, plot.width()),
                     max(_AREA_MIN_PLOT_HEIGHT, plot.height()) + self._panel.height() + _PANEL_GAP)

    def sizeHint(self) -> QSize:
        return _AREA_SIZE_HINT

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.place()

    def place(self) -> None:
        width, height = self.width(), self.height()
        if width <= 0 or height <= 0:
            return
        panel_w, panel_h = self._panel.width(), self._panel.height()
        beside = self.is_beside()
        seen_h = height if self._room is None else min(height, self._room.height())
        room_w = width - (panel_w + _PANEL_GAP if beside else 0)
        room_h = seen_h if beside else seen_h - panel_h - _PANEL_GAP
        plot = self._plot
        # Never below the size at which every class name has room (issue #58): the scroll area
        # around scrolls instead (`minimumSizeHint`, asked again when that size changes).
        minimum = plot.minimum_plot_size()
        if minimum != self._plot_minimum:
            self._plot_minimum = minimum
            self.updateGeometry()
        # The plot squares itself and limits its own side to the room it is given; this only asks.
        plot.set_max_width(max(int(room_w), minimum.width()))
        asked_h = int(max(_PLOT_MIN_SIDE, room_h, minimum.height()))
        if plot.height() != asked_h:
            plot.resize(plot.width(), asked_h)
        # and is placed by the size it has (it may have taken less than asked)
        plot_w, plot_h = plot.width(), plot.height()
        if beside:
            x = max(0, (width - (plot_w + _PANEL_GAP + panel_w)) // 2)
            y = max(0, (seen_h - plot_h) // 2)
            plot.move(x, y)
            self._panel.move(x + plot_w + _PANEL_GAP, max(0, min(y, height - panel_h)))
        else:
            y = max(0, (height - (plot_h + _PANEL_GAP + panel_h)) // 2)
            plot.move(max(0, (width - plot_w) // 2), y)
            self._panel.move(max(0, (width - panel_w) // 2), y + plot_h + _PANEL_GAP)


class _MatrixScroll(QScrollArea):
    """The scroll area around `_MatrixArea`: no frame, the area as large as the viewport allows, and a
    small minimum size of its own, whatever the area needs."""

    def __init__(self, area: _MatrixArea, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(True)
        self.setWidget(area)
        self._area = area
        self.viewport().setAutoFillBackground(False)
        self.viewport().installEventFilter(self)  # its width (the scroll bars change it) sets the arrangement
        area.setAutoFillBackground(False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.viewport() and event.type() == QEvent.Type.Resize:
            self._area.set_room(self.viewport().size())
        return super().eventFilter(watched, event)

    def minimumSizeHint(self) -> QSize:
        return _SCROLL_MIN_SIZE

    def sizeHint(self) -> QSize:
        return _AREA_SIZE_HINT


def detail_title_html(a: str, b: str) -> str:
    """The heading of the detail field for the cell a -> b (the start of its text)."""
    return f'<p style="margin:0 0 4px 0;"><span style="font-size:larger;font-weight:bold;">{html.escape(a)} → {html.escape(b)}</span>'


class _StableHeightLabel(QLabel):
    """A word-wrapped label that is as high as the longest of the texts it may show.

    The succession view's baseline line gets another sentence in some displays; where the longer
    one wraps onto a second line the matrix below, which the layout keeps centered in what is left,
    moved up by half a line. With `set_variants` the label asks for the height of the tallest
    variant at whatever width it has, at every width, so switching the display moves nothing; the
    text stays at the top of the label."""

    def __init__(self) -> None:
        super().__init__()
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._variants: list[str] = []

    def set_variants(self, texts: list[str]) -> None:
        self._variants = list(texts)
        self.updateGeometry()

    def _wrapped_height(self, text: str, width: int) -> int:
        rect = self.fontMetrics().boundingRect(QRect(0, 0, max(width, 1), 100_000), int(Qt.TextFlag.TextWordWrap), text)
        return rect.height()

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        texts = [self.text(), *self._variants]
        return max(self._wrapped_height(text, width) for text in texts)


def _text_color(background: tuple[int, int, int]) -> tuple[int, int, int]:
    """Black or white, whichever contrasts more with `background` (WCAG contrast ratio)."""
    linear = [c / 255.0 for c in background]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in linear]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    # white's contrast 1.05 / (L + 0.05) against black's (L + 0.05) / 0.05
    return (255, 255, 255) if 1.05 / (luminance + 0.05) >= (luminance + 0.05) / 0.05 else (0, 0, 0)


_TABLE_ORDER = ("gap", "next", "d_lt2", "d_lt5", "count")
_DIRECTION_ORDER = ("gap", "next", "d_lt2", "d_lt5")  # the count has no direction
_DETAIL_HINT_HTML = (
    '<p style="margin:0;"><i>Move the mouse over a cell for its numbers. Click a cell to hold it; click '
    "it again, or beside the matrix, to release it.</i></p>"
)
# What the field shows at most, for its height: the widest strings of every section and a note.
_SAMPLE_ROW = {"key": "d_lt2", "label": "P(next pulse)", "value": "888888", "control": "888888",
               "excess": "+88888", "err": "0.0008", "z": "+888.8"}
_SAMPLE_DETAIL = {
    "a": "Sb2Te2", "b": "unranged", "pairs": 888888.0, "reverse_pairs": 888888.0, "selected": "d_lt2",
    "control_name": "x", "reason": "Left empty in the direction display: the reverse order has only 12 pairs, "
    "fewer than 200; no direction difference.",
    "forward": [dict(_SAMPLE_ROW, key=k) for k in _TABLE_ORDER],
    "reverse": [dict(_SAMPLE_ROW, key=k) for k in _TABLE_ORDER],
    "direction": [{"key": k, "label": "P(next pulse)", "diff": "+0.1591", "err": "0.0009", "z": "+174.3"}
                  for k in _DIRECTION_ORDER],
}


def _detail_html(d: dict, highlight: str, muted: str) -> str:
    """The rich text of the detail field for the numbers `d` of `SuccessionView.detail`: the heading,
    the table for A -> B (value, control, excess ± error, z), the table for B -> A (without the
    control), and the direction difference; the row of the quantity chosen carries `highlight`."""
    esc = html.escape

    def table(head: list[str], body: list[dict], fields: list[str], selected: str) -> str:
        out = ['<table cellspacing="0" cellpadding="2" width="100%">']
        out.append("<tr><th></th>" + "".join(f'<th align="right">{esc(h)}</th>' for h in head) + "</tr>")
        for row in body:
            mark = f' bgcolor="{highlight}"' if row["key"] == selected else ""
            cells = []
            for field in fields:
                if field == "excess_err":
                    text = f"{row['excess']} ± {row['err']}"
                elif field == "diff_err":
                    text = f"{row['diff']} ± {row['err']}"
                else:
                    text = row[field]
                cells.append(f'<td align="right">{esc(text)}</td>')
            label = esc(row["label"])
            label = f"<b>{label}</b>" if row["key"] == selected else label
            out.append(f"<tr{mark}><td>{label}</td>" + "".join(cells) + "</tr>")
        out.append("</table>")
        return "".join(out)

    parts = [detail_title_html(d["a"], d["b"]) + f' &mdash; {format_number(d["pairs"], 0, grouped=True)} pairs</p>']
    if d["reason"]:
        parts.append(f'<p style="margin:4px 0;">{esc(d["reason"])}</p>')
    if d["forward"]:
        parts.append(table(["Value", "Control", "Excess ± error", "z"], d["forward"],
                           ["value", "control", "excess_err", "z"], d["selected"]))
        parts.append(f'<p style="margin:2px 0 6px 0;color:{muted};font-size:small;">Control: {esc(d["control_name"])}.</p>')
    elif d["reverse_pairs"] is not None and d["reason"] is None:
        parts.append("<p>No values: too few pairs.</p>")
    if d["a"] != d["b"]:
        reverse_title = f'{esc(d["b"])} → {esc(d["a"])}'
        parts.append(f'<p style="margin:6px 0 2px 0;"><b>{reverse_title}</b> &mdash; {format_number(d["reverse_pairs"], 0, grouped=True)} pairs</p>')
        if d["reverse"]:
            parts.append(table(["Value", "Excess ± error", "z"], d["reverse"], ["value", "excess_err", "z"], d["selected"]))
        else:
            parts.append(f'<p style="margin:0;color:{muted};">Fewer than {MIN_PAIRS} pairs: no values.</p>')
    if d["direction"]:
        parts.append(f'<p style="margin:6px 0 2px 0;"><b>Direction difference</b> ({esc(d["a"])} → {esc(d["b"])}) − '
                     f'({esc(d["b"])} → {esc(d["a"])})</p>')
        parts.append(table(["Difference ± error", "z"], d["direction"], ["diff_err", "z"], d["selected"]))
    return "".join(parts)


def _detail_text(d: dict) -> str:
    """`_detail_html`'s content as plain text, fields separated by tabs."""
    lines = [f'{d["a"]} → {d["b"]} — {format_number(d["pairs"], 0, grouped=True)} pairs']
    if d["reason"]:
        lines.append(d["reason"])
    if d["forward"]:
        lines += [f'{r["label"]}\t{r["value"]}\t{r["control"]}\t{r["excess"]} ± {r["err"]}\tz {r["z"]}' for r in d["forward"]]
        lines.append(f'Control: {d["control_name"]}.')
    if d["a"] != d["b"]:
        lines.append(f'{d["b"]} → {d["a"]} — {format_number(d["reverse_pairs"], 0, grouped=True)} pairs')
        if d["reverse"]:
            lines += [f'{r["label"]}\t{r["value"]}\t{r["excess"]} ± {r["err"]}\tz {r["z"]}' for r in d["reverse"]]
        else:
            lines.append(f"Fewer than {MIN_PAIRS} pairs: no values.")
    if d["direction"]:
        lines.append(f'Direction difference ({d["a"]} → {d["b"]}) − ({d["b"]} → {d["a"]})')
        lines += [f'{r["label"]}\t{r["diff"]} ± {r["err"]}\tz {r["z"]}' for r in d["direction"]]
    return "\n".join(lines)


@dataclass(frozen=True)
class SuccessionRequest:
    """Everything that determines one successor matrix; `key` is its cache key (`_result_cache`).

    `ranges_key` is `species_assignment_key(dataset.effective_ranges)`: the classes depend on
    which species an ion is assigned to. Display settings (quantity, Excess/z, the direction
    toggle, color scale and limits, theme) are not in it.
    """

    min_singles: int
    permutations: int
    all_events: bool
    ranges_key: tuple | None

    @property
    def key(self) -> tuple:
        return ("succession", self.min_singles, self.permutations, self.all_events, self.ranges_key, FIXED_PARAMETERS)


def _parts_key(key: tuple) -> tuple | None:
    """`SuccessionRequest.key` without the number of permutations: what the matrices of every
    number share (`SuccessionParts`: the data pass and the permutations computed so far; issue
    #68). None for a key of another kind."""
    if not (isinstance(key, tuple) and len(key) == 6 and key[0] == "succession"):
        return None
    _, min_singles, _permutations, all_events, ranges_key, fixed = key
    return ("succession parts", min_singles, all_events, ranges_key, fixed)


_compact_species = compact_species  # its earlier home; the performance studies import it from here


class SuccessionWorker(CancellableBusyThread):
    """Assigns species and runs `successor_matrix` off the GUI thread.

    With `parts` (`SuccessionParts` of the same settings but another number of permutations)
    only the permutations they do not hold are computed, and none if they hold enough -- then no
    ion is looked at (issue #68). The species assignment comes from `species_cache` (the view's
    `LastResult`) under `species_key` when it holds it, and is stored there otherwise.
    """

    # The signature the cache mixin expects of a worker (`CachedRunMixin`): the result and the
    # within-event pairs, which this computation has none of.
    finished_result = Signal(object, object, object)
    failed = Signal(str)

    def __init__(
        self,
        epos,
        ranges: RrngData,
        request: SuccessionRequest,
        parent=None,
        *,
        parts: SuccessionParts | None = None,
        species_cache: LastResult | None = None,
        species_key=None,
    ) -> None:
        super().__init__(parent)
        self._epos = epos
        self._ranges = ranges
        self._request = request
        self._parts = parts
        self._species_cache = species_cache
        self._species_key = species_key

    def _species(self) -> np.ndarray:
        cache = self._species_cache
        species = cache.get(self._species_key) if cache is not None else None
        if species is None:
            species = _compact_species(
                assign_species(self._epos.m_n, self._ranges, on_overlap="mark", cancel=self.cancel_event),
                len(self._ranges.species_names),
            )
            if cache is not None:
                cache.put(self._species_key, species)
        return species

    def run(self) -> None:
        request = self._request
        epos = self._epos
        try:
            parts = self._parts
            if parts is not None and len(parts.runs) >= request.permutations:
                self.finished_result.emit(successor_matrix_from_parts(parts, request.permutations), None, None)
                return
            species = self._species()
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            result = successor_matrix(
                species,
                self._ranges.species_names,
                epos.event,
                epos.pslep,
                epos.det_x,
                epos.det_y,
                min_singles=request.min_singles,
                all_events=request.all_events,
                window=WINDOW,
                block=BLOCK,
                n_controls=request.permutations,
                partner_window=PARTNER_WINDOW,
                n_bootstrap=BOOTSTRAP,
                seed=SEED,
                cancel=self.cancel_event,
                **({} if parts is None else {"parts": parts}),
            )
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():  # asked to stop after its last chunk: nothing is kept
            self.cancelled.emit()
            return
        self.finished_result.emit(result, None, None)


class SuccessionView(ComputeWhenShownMixin, CachedRunMixin, QWidget):
    """Successor matrix of one dataset: which species follows which, how fast and how close."""

    EXPORT_VIEW_TITLE = "Succession"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._init_cached_run()
        # The species assignment of the last computation (issue #68): another number of
        # permutations or minimum of single events does not assign the species again.
        self._species_cache = LastResult()
        self._pairs = None  # the within-event pairs (a mixin attribute); this view needs none
        self._result: SuccessorMatrix | None = None
        # What the color scale was last set up for: (quantity, z, direction, decimals), and its center.
        self._scale_shown: tuple | None = None
        self._scale_center = 0.0
        self._direction_wanted = False  # the toggle's state to come back to after "Count"

        self._no_ranges_label = QLabel(
            "No range file loaded. The successor matrix assigns ions to species from a range "
            "file — load one to see it."
        )
        self._no_ranges_label.setWordWrap(True)
        self._no_ranges_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # --- display settings (compute nothing) ---
        self._quantity_combo = QComboBox()
        for key, (label, *_rest) in _QUANTITIES.items():
            self._quantity_combo.addItem(label, userData=key)
        self._quantity_combo.setCurrentIndex(self._quantity_combo.findData("d_lt2"))
        self._quantity_combo.setToolTip(
            "The quantity per pair of species. Pulse gap: pulses between the two events, "
            "normalized to the local mean (1 = average). P(next pulse): share of pairs in "
            "consecutive pulses. P(< 2 mm), P(< 5 mm): share of pairs whose two ions land that "
            "close on the detector. Count: number of pairs."
        )
        self._quantity_combo.currentIndexChanged.connect(self._on_quantity_changed)

        self._show_combo = QComboBox()
        self._show_combo.addItem(_SHOW_PLAIN[0], userData="excess")
        self._show_combo.addItem(_SHOW_PLAIN[1], userData="z")
        self._show_combo.setToolTip(
            "Excess: the cell's value minus its control (events in a random order, or a partner "
            "from nearby in time for the distances). z: that excess divided by its error. "
            "Neither is relative to the baseline of successive events, which every cell carries; "
            "only the color scale is centered on it (Excess). With the direction difference on, "
            "the entries read Difference, (A → B) − (B → A), and z, that difference divided by "
            "its error; the choice stays."
        )
        self._show_combo.currentIndexChanged.connect(self._render)

        self._direction_check = QCheckBox("Direction difference (A → B) − (B → A)")
        self._direction_check.setToolTip(
            "Show (A → B) − (B → A) instead of A → B: positive where B follows A more than A "
            "follows B. The only display that shows an order. Needs both orders to have at "
            f"least {MIN_PAIRS} pairs; zero on the diagonal."
        )
        self._direction_check.toggled.connect(self._on_direction_toggled)

        # --- computed settings (each combination is computed once and cached) ---
        self._min_singles_spin = SpinBox()
        self._min_singles_spin.setRange(1, 10_000_000)
        self._min_singles_spin.setSingleStep(500)
        self._min_singles_spin.setValue(DEFAULT_MIN_SINGLES)
        self._min_singles_spin.setKeyboardTracking(False)
        self._min_singles_spin.setToolTip(
            "A species with at least this many single events (events of one ion) gets a class "
            "of its own; rarer ranged species are pooled as 'other', ions outside every range "
            "as 'unranged', ions in the ranges of several species as 'ambiguous'. Fewer classes read better and compute the same; a class with few "
            f"events has cells below {MIN_PAIRS} pairs, which are left empty."
        )
        self._min_singles_spin.valueChanged.connect(self._recompute)

        self._permutations_spin = SpinBox()
        self._permutations_spin.setRange(MIN_PERMUTATIONS, 50)
        self._permutations_spin.setValue(DEFAULT_PERMUTATIONS)
        self._permutations_spin.setKeyboardTracking(False)
        self._permutations_spin.setToolTip(
            "How often the events are permuted at random for the control (gap, P(next pulse), "
            "count). The error contains the spread of the control over these permutations, "
            f"so at least {MIN_PERMUTATIONS}: one would leave the error too small; three or more "
            "give a stable error. Each costs less time than the data's own pass. A larger "
            "number adds only the permutations not computed yet, a smaller one takes the first of "
            "those already computed: the same result as computing it from scratch."
        )
        self._permutations_spin.valueChanged.connect(self._recompute)

        self._all_events_check = QCheckBox("All events (slow)")
        self._all_events_check.setToolTip(
            "Not only pairs of two single events: every ion of one event with every ion of the "
            "next, weighted so that each pair of events counts once. Several times slower than "
            "the default: minutes on a dataset of more than 10 million events (65 million ions: "
            "about 6 minutes), seconds on a few million. Pairs with an event of m ≥ 8 are left "
            "out either way."
        )
        self._all_events_check.toggled.connect(self._recompute)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Quantity:"))
        controls.addWidget(self._quantity_combo)
        controls.addWidget(QLabel("Show:"))
        controls.addWidget(self._show_combo)
        controls.addWidget(self._direction_check)
        controls.addWidget(QLabel("Minimum single events:"))
        controls.addWidget(self._min_singles_spin)
        controls.addWidget(QLabel("Permutations:"))
        controls.addWidget(self._permutations_spin)
        controls.addWidget(self._all_events_check)

        # Remembered across sessions (`_view_settings`): every setting of the row. Not the held
        # cell or the color range.
        self._view_settings = ViewSettings(self)
        for key, widget in (
            ("quantity", self._quantity_combo), ("show", self._show_combo),
            ("direction_difference", self._direction_check), ("min_single_events", self._min_singles_spin),
            ("permutations", self._permutations_spin), ("all_events", self._all_events_check),
        ):  # fmt: skip
            self._view_settings.add_control(key, widget)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        self._explanation_label = CollapsibleExplanation(_EXPLANATION_SUMMARY, _EXPLANATION_DETAILS)
        self._explanation_label.set_code_reference("Succession")
        self._error_banner = ErrorBanner()
        self._stale_hint = StaleResultHint(self)
        self._stale_hint.cancel_requested.connect(self.cancel_running)

        self._baseline_label = _StableHeightLabel()
        self._baseline_label.setToolTip(
            "The same quantity over all successive events pooled, against the same control: what "
            "consecutive events show regardless of their species. Every cell carries it. Read a "
            "cell against it and against its row, column and reverse order."
        )
        self._exclusion_label = QLabel()
        self._exclusion_label.setWordWrap(True)
        self._exclusion_label.setToolTip(
            "Pairs with an event of m ≥ 8 are not in any cell: above about m = 8 the "
            "multiplicity distribution of a LEAP 5000 XS run shows a step that points to a "
            "per-pulse acquisition limit, so these events are neither counted nor interpreted."
        )

        # Category axes: the class names turn where they no longer fit side by side (issue #58).
        self._matrix_plot = SquarePlotWidget(axisItems={"bottom": CategoryAxisItem("bottom"), "left": CategoryAxisItem("left")})
        self._matrix_plot.setLabel("bottom", "successor")
        self._matrix_plot.setLabel("left", "predecessor")
        view_box = self._matrix_plot.getViewBox()
        # The plot keeps its ViewBox square and the view range is the matrix's box (`_fit_view`),
        # so the cells are square without a locked aspect ratio, which would leave bands beside
        # the matrix.
        view_box.invertY(True)
        # No auto-range button ("A", shown while the mouse is over the plot): the view is fixed to the
        # matrix, there is nothing to zoom back from.
        self._matrix_plot.hideButtons()
        view_box.setMouseEnabled(x=False, y=False)
        view_box.setMenuEnabled(False)

        # Under the values: a neutral gray where a cell is left empty. The values' own image
        # leaves such a cell NaN, which it draws transparent.
        self._empty_image = pg.ImageItem()
        self._empty_image.setZValue(-1)
        self._matrix_plot.addItem(self._empty_image)
        self._matrix_image = pg.ImageItem()
        self._matrix_plot.addItem(self._matrix_image)
        # Over the images: thin lines between the cells, the frame, the values in the cells.
        self._grid_item = pg.PlotCurveItem(connect="pairs")
        self._grid_item.setZValue(2)
        self._matrix_plot.addItem(self._grid_item)
        self._frame_item = pg.PlotCurveItem()
        self._frame_item.setZValue(3)
        self._matrix_plot.addItem(self._frame_item)
        self._cell_texts: list[tuple[pg.TextItem, float, int, int]] = []  # item, value, row, column
        # The marker of the held cell: a dark line under a light one, visible on any cell color.
        self._marker_outer = pg.PlotCurveItem(pen=pg.mkPen((0, 0, 0), width=6))
        self._marker_outer.setZValue(5)
        self._matrix_plot.addItem(self._marker_outer)
        self._marker_inner = pg.PlotCurveItem(pen=pg.mkPen((255, 255, 255), width=3))
        self._marker_inner.setZValue(6)
        self._matrix_plot.addItem(self._marker_inner)
        self._marker_outer.setVisible(False)
        self._marker_inner.setVisible(False)
        self._hover_cell: tuple[int, int] | None = None  # the cell under the mouse
        self._pinned: tuple[str, str] | None = None  # the held cell, as (predecessor, successor) names
        self._detail_cell: tuple[int, int] | None = None  # the cell the field shows
        view_box.sigResized.connect(self._update_cell_text_visibility)
        view_box.sigRangeChanged.connect(self._update_cell_text_visibility)

        self._color_bar = RangeColorBarItem(
            colorMap=pg.colormap.get(default_diverging_colormap(), source="matplotlib"),
            colorMapMenu=False,
        )
        self._color_bar.setImageItem(self._matrix_image, insert_in=self._matrix_plot.getPlotItem())
        # Symmetric about the quantity's baseline ("Color ±", click, drag, double-click: #32).
        self._color_levels = ColorLevelsControl(self._color_bar, self)
        self._color_levels.add_to(controls)
        self._color_levels.set_scale(SYMMETRIC, center=0.0)
        self._color_levels.levels_changed.connect(self._recolor_cell_texts)
        self._fix_control_widths()

        self._detail_panel = _DetailPanel()
        self._detail_label = self._detail_panel.label
        self._detail_panel.fit_height(_detail_html(_SAMPLE_DETAIL, "#808080", "#808080"))
        self._matrix_area = _MatrixArea(self._matrix_plot, self._detail_panel)
        # The area needs more height than a small window has (the field alone is 474 px): it scrolls,
        # and does not raise the minimum size of the view and with it of the main window (issue #16).
        self._matrix_scroll = _MatrixScroll(self._matrix_area)
        self._message_label = QLabel()
        self._message_label.setWordWrap(True)
        self._message_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._message_label.setVisible(False)

        self._content = QWidget()
        content_layout = QVBoxLayout(self._content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(wrap_controls_row(controls))
        content_layout.addWidget(self._error_banner)
        content_layout.addWidget(self._baseline_label)
        content_layout.addWidget(self._exclusion_label)
        content_layout.addWidget(self._explanation_label)
        content_layout.addWidget(self._matrix_scroll, 1)
        content_layout.addWidget(self._message_label)

        layout = page_layout(self)
        layout.addWidget(self._no_ranges_label)
        layout.addWidget(self._content, 1)
        self._no_ranges_label.setVisible(False)
        self._content.setVisible(False)

        self._matrix_plot.scene().sigMouseMoved.connect(self._on_mouse_moved)
        self._matrix_plot.scene().sigMouseClicked.connect(self._on_mouse_clicked)
        self._matrix_plot.viewport().installEventFilter(self)  # the mouse leaving the plot

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        self._render()
        # Square cells, as on screen; the marker of the held or hovered cell is a control.
        register_plot(self, self._matrix_plot, "Successor matrix", square=True, hidden_items=self._export_hidden_items)
        self._view_settings.restore()

    def plot_parameters(self) -> dict:
        """The settings that determine the plot (issue #27, `_plot_export`)."""
        parameters = control_parameters([
            ("Quantity", self._quantity_combo),
            ("Show", self._show_combo),
            ("Direction difference (A → B) − (B → A)", self._direction_check),
            ("Minimum single events", self._min_singles_spin),
            ("Permutations", self._permutations_spin),
            ("All events (slow)", self._all_events_check),
        ])
        parameters.update({
            "minimum pairs per cell": MIN_PAIRS,
            "window [events]": WINDOW,
            "block [events]": BLOCK,
            "partner window [events]": PARTNER_WINDOW,
            "bootstrap samples": BOOTSTRAP,
            "seed": SEED,
        })
        return parameters

    def _export_hidden_items(self) -> list:
        return [self._marker_outer, self._marker_inner]

    # --- dataset, requests ------------------------------------------------------------------

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._species_cache.clear()
        self._forget_requests()
        has_ranges = dataset.ranges is not None
        self._no_ranges_label.setVisible(not has_ranges)
        self._content.setVisible(has_ranges)
        # Back to the state of a view without a result: nothing of another dataset stays on show.
        self._result = None
        self._forget_deferred_computations()
        self._pinned = None
        self._hover_cell = None
        self._color_levels.reset_to_auto()
        self._render()
        if not has_ranges:
            return
        self._recompute()

    def _current_request(self) -> SuccessionRequest:
        ranges = self._dataset.effective_ranges
        return SuccessionRequest(
            self._min_singles_spin.value(),
            self._permutations_spin.value(),
            self._all_events_check.isChecked(),
            species_assignment_key(ranges),
        )

    def _recompute(self, *_args) -> None:
        """A result for the current settings is wanted: request it now if the tab is shown, else
        at the next showing (`ComputeWhenShownMixin`)."""
        if self._dataset is None or self._dataset.ranges is None:
            return
        if self._shown_or_deferred("_recompute"):
            self._request_now()

    def _request_now(self) -> None:
        """Show the result for the current settings: from the cache, from the computation already
        running for them, or from a new one (`CachedRunMixin._request`). The controls stay usable
        while a computation runs."""
        request = self._current_request()
        dataset = self._dataset
        ranges = dataset.effective_ranges
        epos = dataset.epos
        species_cache = self._species_cache
        species_key = (IdentityKey(dataset), IdentityKey(dataset.ranges), request.ranges_key)
        self._error_banner.clear()
        self._request(
            request.key,
            # the parts are looked up when the computation starts: one queued behind another may
            # find what that one computed
            lambda: SuccessionWorker(
                epos, ranges, request, self, species_cache=species_cache, species_key=species_key,
                parts=self._shared_parts(result_cache_of(dataset), request.key, more=lambda parts: len(parts.runs)),
            ),
        )

    def _parts_key(self, key: tuple) -> tuple | None:
        return _parts_key(key)

    def refresh_species_selection(self) -> None:
        """Show the result for the species now selected in the species list (called by
        `main_window.py` when the selection changes).

        Like `coevaporation_view`, the species assignment is read anew from
        `dataset.effective_ranges` at every request; unlike it, the result is cached, under a
        key that holds that assignment (`SuccessionRequest.ranges_key`): deselecting a species
        and selecting it again shows the first result at once. The ions of a deselected species
        are unranged for the classes, as if its ranges were not in the file.
        """
        self._recompute()

    def _restore_controls(self, key: tuple) -> None:
        """Set the computed settings back to those of `key` (the result on display), without
        recomputing."""
        _, min_singles, permutations, all_events, *_rest = key
        widgets = (self._min_singles_spin, self._permutations_spin, self._all_events_check)
        for widget in widgets:
            widget.blockSignals(True)
        self._min_singles_spin.setValue(min_singles)
        self._permutations_spin.setValue(permutations)
        self._all_events_check.setChecked(all_events)
        for widget in widgets:
            widget.blockSignals(False)
        self._view_settings.save()  # remember what is shown again, not the cancelled choice
        self._error_banner.clear()

    def _cache_form(self, key: tuple, result):
        return result

    def _show_result(self, key: tuple, result) -> None:
        self._result = result
        self._render()

    def _clear_result(self, _key: tuple | None = None) -> None:
        """Remove the matrix on display before a failure is reported (`CachedRunMixin`, issue #137);
        as for a new dataset (`set_dataset`)."""
        self._result = None
        self._pinned = None
        self._hover_cell = None
        self._render()

    def _on_failed(self, message: str) -> None:
        self._error_banner.show_error("Failed to compute the successor matrix", message)

    # --- display ----------------------------------------------------------------------------

    def _quantity(self) -> str:
        return self._quantity_combo.currentData() or "d_lt2"

    def _show_z(self) -> bool:
        return self._show_combo.currentData() == "z"

    def _show_direction(self) -> bool:
        return self._direction_check.isChecked() and self._direction_check.isEnabled()

    def _fix_control_widths(self) -> None:
        """Give the controls whose width follows the display the width of their widest variant.

        The row of controls wraps (`wrap_controls_row`); a control that is wider in one display
        than in another ("Show" with the direction difference, the field "Color ±" with the
        decimals of the quantity) moves where the row breaks, and with one more line the matrix
        below jumped by ~32 px (issue #74). With these widths the row breaks at the same places
        for every quantity and display at a given width."""
        combo = self._show_combo
        overhead = combo.sizeHint().width() - max(combo.fontMetrics().horizontalAdvance(combo.itemText(i)) for i in range(combo.count()))
        widest = max(combo.fontMetrics().horizontalAdvance(name) for name in (*_SHOW_PLAIN, *_SHOW_DIRECTION))
        combo.setMinimumWidth(overhead + widest)
        spin = self._color_levels.half_width_spin
        decimals = spin.decimals()
        spin.blockSignals(True)
        widths = []
        for count in {_Z_DECIMALS, *(entry[3] for entry in _QUANTITIES.values())}:
            spin.setDecimals(count)
            widths.append(spin.sizeHint().width())
        spin.setDecimals(decimals)
        spin.blockSignals(False)
        spin.setMinimumWidth(max(widths))

    def _update_show_entries(self) -> None:
        """Name the entries of "Show" for what is shown: an excess over a control, or, with the
        direction difference, a difference. Only the texts change, not the choice."""
        names = _SHOW_DIRECTION if self._show_direction() else _SHOW_PLAIN
        for index, name in enumerate(names):
            if self._show_combo.itemText(index) != name:
                self._show_combo.setItemText(index, name)

    def _on_quantity_changed(self) -> None:
        is_count = self._quantity() == "count"
        if is_count and self._direction_check.isEnabled():
            self._direction_wanted = self._direction_check.isChecked()
            self._direction_check.blockSignals(True)
            self._direction_check.setChecked(False)
            self._direction_check.blockSignals(False)
            self._direction_check.setEnabled(False)
            self._direction_check.setToolTip(
                "Not offered for the count: every class is entered as often as it is left, so "
                "the numbers of pairs carry no direction (N(A → B) − N(B → A) can only reflect "
                "a cycle over three or more classes). Choose a quantity of the pair itself: "
                "pulse gap, P(next pulse) or a distance."
            )
        elif not is_count and not self._direction_check.isEnabled():
            self._direction_check.setEnabled(True)
            self._direction_check.setToolTip(
                "Show (A → B) − (B → A) instead of A → B: positive where B follows A more than A "
                "follows B. The only display that shows an order. Needs both orders to have at "
                f"least {MIN_PAIRS} pairs; zero on the diagonal."
            )
            self._direction_check.blockSignals(True)
            self._direction_check.setChecked(self._direction_wanted)
            self._direction_check.blockSignals(False)
        self._render()

    def _on_direction_toggled(self, checked: bool) -> None:
        self._direction_wanted = checked
        self._render()

    def _matrix_data(self, result: SuccessorMatrix, quantity: str):
        """(values with NaN in empty cells, empty mask, color center, decimals, label, number
        format of the text in the cell and the detail field) for the quantity shown and the display
        settings."""
        cell = getattr(result, quantity)
        z_mode = self._show_z()
        empty = result.count.value < MIN_PAIRS
        label = _QUANTITIES[quantity][0]
        if self._show_direction() and quantity != "count":
            difference = result.direction[quantity]
            values = difference.z if z_mode else difference.diff
            empty = empty | empty.T | np.eye(empty.shape[0], dtype=bool)
            center = 0.0
            label = f"{label}: (A → B) − (B → A)" + (" [z]" if z_mode else "")
        elif z_mode:
            values, center = cell.z, 0.0
            label = f"{label}: z"
        else:
            values, center = cell.excess, float(result.baseline[quantity].excess)
            label = f"{label}: excess" + (" (pairs)" if quantity == "count" else "")
        decimals = _Z_DECIMALS if z_mode else _QUANTITIES[quantity][3]
        text_format = _Z_FORMAT if z_mode else _QUANTITIES[quantity][2]
        values = np.where(empty | ~np.isfinite(values), np.nan, values)
        return values, empty, center, decimals, label, text_format

    def _clear_matrix(self, message: str = "") -> None:
        self._matrix_image.clear()
        self._empty_image.clear()
        self._grid_item.clear()
        self._frame_item.clear()
        self._set_cell_texts(None, "")
        self._pinned = None
        self._hover_cell = None
        self._update_marker()
        self._update_detail()
        for name in ("bottom", "left"):
            self._matrix_plot.getAxis(name).setTicks([[]])
        self._matrix_plot.set_min_side(0)
        self._baseline_label.setText("")
        self._baseline_label.setVisible(False)
        self._exclusion_label.setText("")
        self._exclusion_label.setVisible(False)
        self._message_label.setText(message)
        self._message_label.setVisible(bool(message))

    def _render(self, *_args) -> None:
        """Draw the result on display with the display settings; computes nothing."""
        self._update_show_entries()
        result = self._result
        if result is None:
            self._clear_matrix()
            return
        classes = result.class_names
        n = len(classes)
        if n == 0:
            self._clear_matrix(
                "No class to show: the dataset has no single events of a ranged species, and no "
                "unranged or ambiguous ones."
            )
            return
        quantity = self._quantity()
        values, empty, center, decimals, label, text_format = self._matrix_data(result, quantity)
        # With too few pairs for the baseline over all of them, its NaN as the center of the color
        # scale raised "Cannot set range [nan, nan]" (issue #153): the matrix is drawn with every
        # cell empty, the scale left as it is, and a hint says why.
        no_baseline = not np.isfinite(center)

        scale_state = (quantity, self._show_z(), self._show_direction(), decimals)
        if no_baseline:
            pass
        elif scale_state != self._scale_shown or abs(center - self._scale_center) > 1e-9 * max(1.0, abs(center)):
            self._color_levels.set_scale(SYMMETRIC, center=center, unit="", decimals=decimals)
            self._scale_shown = scale_state
            self._scale_center = center

        # image[x, y]: x is the successor (the matrix's columns), y the predecessor (its rows).
        self._matrix_image.setImage(values.T, autoLevels=False)
        self._matrix_image.setRect(-0.5, -0.5, n, n)
        gray = np.zeros((n, n, 4), dtype=np.uint8)
        gray[empty.T] = (*theme_color("empty_cell")[:3], 255)
        self._empty_image.setImage(gray, autoLevels=False)
        self._empty_image.setRect(-0.5, -0.5, n, n)

        ticks = [(i, display_species_name(name)) for i, name in enumerate(classes)]
        self._matrix_plot.getAxis("bottom").setTicks([ticks])
        self._matrix_plot.getAxis("left").setTicks([ticks])
        # The matrix never gets so small that two class names overlap even when turned (#58).
        self._matrix_plot.set_min_side(self._matrix_plot.getAxis("bottom").minimum_length(n))
        self._draw_grid(n)
        self._set_cell_texts(values, text_format)
        if not no_baseline:
            limit = auto_half_width(values, center)
            self._color_levels.set_auto_levels(center - limit, center + limit)
        # pyqtgraph axis labels are HTML: the "<" of "P(< 2 mm)" would open a tag.
        self._color_bar.setLabel("left", html.escape(label, quote=False))
        self._fit_view(n)
        self._matrix_area.place()
        self._update_marker()
        self._update_detail()

        self._baseline_label.set_variants(self._baseline_variants(result))
        self._baseline_label.setText(self._baseline_text(result, quantity))
        self._baseline_label.setVisible(not no_baseline)
        self._exclusion_label.setText(self._exclusion_text(result))
        self._exclusion_label.setVisible(True)
        too_few = no_baseline or bool((result.count.value < MIN_PAIRS).all())
        if too_few:
            singles = format_number(result.n_single_events, 0, grouped=True)
            self._message_label.setText(
                f"Too few single events for values: no pair of classes has the {MIN_PAIRS} successive "
                f"pairs a cell needs ({singles} single events in the dataset)."
            )
        self._message_label.setVisible(too_few)

    def _fit_view(self, n: int) -> None:
        """The view range is the matrix's box plus a hair for the frame's outer half: the matrix
        fills the (square) drawing area."""
        margin = 0.012 * n
        lo, hi = -0.5 - margin, n - 0.5 + margin
        self._matrix_plot.getViewBox().setRange(xRange=(lo, hi), yRange=(lo, hi), padding=0)

    def _draw_grid(self, n: int) -> None:
        """Thin lines between the n x n cells (cell k is centered on k, so its edges are at
        k ± 0.5) and the frame around the matrix."""
        edges = np.arange(n + 1) - 0.5
        lo, hi = edges[0], edges[-1]
        x = np.empty(4 * (n + 1))
        y = np.empty(4 * (n + 1))
        x[0:2 * (n + 1):2] = x[1:2 * (n + 1):2] = edges  # vertical lines
        y[0:2 * (n + 1):2], y[1:2 * (n + 1):2] = lo, hi
        x[2 * (n + 1)::2], x[2 * (n + 1) + 1::2] = lo, hi  # horizontal lines
        y[2 * (n + 1)::2] = y[2 * (n + 1) + 1::2] = edges
        self._grid_item.setData(x, y)
        self._frame_item.setData([lo, hi, hi, lo, lo], [lo, lo, hi, hi, lo])

    def _set_cell_texts(self, values: np.ndarray | None, text_format: str) -> None:
        """Replace the values written in the cells: one text per non-empty cell of `values`
        (None: none)."""
        for item, *_rest in self._cell_texts:
            self._matrix_plot.removeItem(item)
        self._cell_texts = []
        if values is not None:
            for row in range(values.shape[0]):
                for column in range(values.shape[1]):
                    value = values[row, column]
                    if not np.isfinite(value):
                        continue
                    item = pg.TextItem(format(float(value), text_format), anchor=(0.5, 0.5))
                    item.setZValue(4)
                    item.setPos(column, row)  # x is the successor
                    self._matrix_plot.addItem(item)
                    self._cell_texts.append((item, float(value), row, column))
        self._recolor_cell_texts()
        self._update_cell_text_visibility()

    def _recolor_cell_texts(self, *_args) -> None:
        """Black or white text per cell, whichever contrasts more with the color the scale gives
        the cell's value (at least 4.5 : 1 whatever the cell color)."""
        if not self._cell_texts:
            return
        cmap = self._color_bar.colorMap()
        lo, hi = self._color_bar.levels()
        span = hi - lo
        for item, value, _row, _column in self._cell_texts:
            fraction = float(np.clip((value - lo) / span, 0.0, 1.0)) if span > 0 else 0.5
            red, green, blue = (cmap.map(fraction, mode="byte")[:3])
            item.setColor(QColor(*_text_color((red, green, blue))))

    def _update_cell_text_visibility(self, *_args) -> None:
        """Show the cell texts while a cell has room for the widest of them, else hide them all
        (a text shrunk to fit would be unreadable)."""
        if not self._cell_texts:
            return
        pixel_x, pixel_y = self._matrix_plot.getViewBox().viewPixelSize()
        if pixel_x <= 0 or pixel_y <= 0:
            return
        widest = max(item.textItem.boundingRect().width() for item, *_rest in self._cell_texts)
        highest = max(item.textItem.boundingRect().height() for item, *_rest in self._cell_texts)
        fits = 1.0 / pixel_x >= widest + 2 * _TEXT_PAD_X and 1.0 / pixel_y >= highest + 2 * _TEXT_PAD_Y
        for item, *_rest in self._cell_texts:
            item.setVisible(fits)

    def _baseline_text(self, result: SuccessorMatrix, quantity: str, display: str | None = None) -> str:
        """The line for `quantity`; `display` ("direction", "z" or "excess") defaults to the one
        the controls show."""
        name, value_format, difference_format, _decimals, control_name = _QUANTITIES[quantity]
        base = result.baseline[quantity]
        text = (
            f"Baseline of successive events, {name}: {format(base.value, value_format)} against "
            f"{format(base.control, value_format)} for {control_name} — excess "
            f"{format(base.excess, difference_format)} ± {format(base.err, value_format)} "
            f"(z {base.z:+.1f})."
        )
        if display is None:
            display = "direction" if self._show_direction() else "z" if self._show_z() else "excess"
        if display == "direction" and quantity != "count":
            return text + " Showing the direction difference; the color scale is centered on 0."
        if display == "z":
            return text + " z is against the control, not the baseline; the color scale is centered on 0."
        return text + " The color scale is centered on this excess."

    def _baseline_variants(self, result: SuccessorMatrix) -> list[str]:
        """Every line the baseline label can show for this result, whatever the controls say."""
        return [
            self._baseline_text(result, quantity, display)
            for quantity in result.baseline
            for display in ("direction", "z", "excess")
        ]

    def _exclusion_text(self, result: SuccessorMatrix) -> str:
        total = result.n_events - 1
        used = float(result.count.value.sum())
        share = f" ({used / total:.0%})" if total > 0 else ""
        if result.all_events:
            body = (
                f"Pairs of consecutive events: {format_number(total, grouped=True)}; in the matrix: {format_number(used, 0, grouped=True)}{share}, every ion "
                f"pair weighted so that each pair of events counts once."
            )
        else:
            body = (
                f"Pairs of consecutive events: {format_number(total, grouped=True)}; in the matrix: {format_number(used, 0, grouped=True)}{share}, the pairs of "
                f"two single events."
            )
        return (
            f"{body} {format_number(result.n_pairs_excluded_big, grouped=True)} pairs involve an event of m ≥ 8 and are left out, "
            f"not interpreted. Cells with fewer than {MIN_PAIRS} pairs are left empty."
        )

    # --- detail field -----------------------------------------------------------------------

    def detail(self, row: int, column: int) -> dict | None:
        """The numbers of the cell of predecessor `row` and successor `column` for the field: the
        names and pairs of both orders, a reason when the cell is left empty (gray) in the current
        display, and the rows -- value, control, excess, error and z of each quantity for A -> B,
        value, excess, error and z for B -> A, difference, error and z of the direction -- or None
        where the cell has too few pairs for them."""
        result = self._result
        if result is None:
            return None
        names = result.class_names
        if not (0 <= row < len(names) and 0 <= column < len(names)):
            return None
        a, b = display_species_name(names[row]), display_species_name(names[column])  # for display; `names` are the keys
        quantity = self._quantity()
        n_ab = float(result.count.value[row, column])
        n_ba = float(result.count.value[column, row])
        direction_display = self._show_direction()
        reason = None
        if direction_display and row == column:
            reason = f"No direction on the diagonal: ({a} → {a}) − ({a} → {a}) is 0 by definition."
        elif n_ab < MIN_PAIRS:
            reason = (
                f"Left empty: only {format_number(n_ab, 0, grouped=True)} pairs, fewer than {MIN_PAIRS}. A mean or a probability "
                "from so few events says little."
            )
        elif direction_display and n_ba < MIN_PAIRS:
            reason = (
                f"Left empty in the direction display: the reverse order {b} → {a} has only "
                f"{format_number(n_ba, 0, grouped=True)} pairs, fewer than {MIN_PAIRS}; no direction difference."
            )

        def rows(r: int, c: int) -> list[dict]:
            out = []
            for key in _TABLE_ORDER:
                label, value_format, difference_format, _decimals, _control = _QUANTITIES[key]
                cell = getattr(result, key)
                out.append({
                    "key": key, "label": label,
                    "value": format(cell.value[r, c], value_format),
                    "control": format(cell.control[r, c], value_format),
                    "excess": format(cell.excess[r, c], difference_format),
                    "err": format(cell.err[r, c], value_format),
                    "z": format(cell.z[r, c], _Z_FORMAT),
                })
            return out

        direction = None
        if row != column and n_ab >= MIN_PAIRS and n_ba >= MIN_PAIRS:
            direction = []
            for key in _DIRECTION_ORDER:
                label, value_format, difference_format, _decimals, _control = _QUANTITIES[key]
                d = result.direction[key]
                direction.append({
                    "key": key, "label": label, "diff": format(d.diff[row, column], difference_format),
                    "err": format(d.err[row, column], value_format), "z": format(d.z[row, column], _Z_FORMAT),
                })
        return {
            "a": a, "b": b, "pairs": n_ab, "reverse_pairs": n_ba, "selected": quantity, "reason": reason,
            "control_name": _QUANTITIES[quantity][4],
            "forward": rows(row, column) if n_ab >= MIN_PAIRS else None,
            "reverse": rows(column, row) if row != column and n_ba >= MIN_PAIRS else None,
            "direction": direction,
        }

    def detail_text(self, row: int, column: int) -> str:
        """The same numbers as plain text (the field itself is rich text): a heading with the pairs,
        a line per quantity -- label, value, control, excess ± error, z -- the reverse order with
        label, value, excess ± error, z, and the direction difference, fields separated by tabs."""
        d = self.detail(row, column)
        return "" if d is None else _detail_text(d)

    def cell_at(self, scene_pos) -> tuple[int, int] | None:
        """(row, column) of the matrix cell under `scene_pos` (a scene position), or None."""
        result = self._result
        if result is None:
            return None
        point = self._matrix_plot.getViewBox().mapSceneToView(scene_pos)
        column, row = int(np.floor(point.x() + 0.5)), int(np.floor(point.y() + 0.5))
        n = len(result.class_names)
        if 0 <= row < n and 0 <= column < n:
            return row, column
        return None

    def _pinned_cell(self) -> tuple[int, int] | None:
        """(row, column) of the held cell in the matrix on display, or None when no cell is held or
        its classes are not in this matrix."""
        result = self._result
        if self._pinned is None or result is None:
            return None
        names = list(result.class_names)
        a, b = self._pinned
        return (names.index(a), names.index(b)) if a in names and b in names else None

    def _update_marker(self) -> None:
        cell = self._pinned_cell()
        if self._pinned is not None and cell is None:
            self._pinned = None  # the held cell's classes are not in the new matrix
        for line in (self._marker_outer, self._marker_inner):
            if cell is None:
                line.setVisible(False)
                continue
            row, column = cell
            lo_x, hi_x, lo_y, hi_y = column - 0.47, column + 0.47, row - 0.47, row + 0.47
            line.setData([lo_x, hi_x, hi_x, lo_x, lo_x], [lo_y, lo_y, hi_y, hi_y, lo_y])
            line.setVisible(True)

    def _update_detail(self) -> None:
        """Show the held cell's numbers, else those of the cell under the mouse, else the hint."""
        cell = self._pinned_cell() or self._hover_cell
        result = self._result
        if cell is not None and (result is None or not (cell[0] < len(result.class_names) and cell[1] < len(result.class_names))):
            cell = None
        d = self.detail(*cell) if cell is not None else None
        self._detail_cell = cell if d is not None else None
        if d is None:
            self._detail_label.setText(_DETAIL_HINT_HTML)
            return
        background = self._detail_panel.palette().window().color()
        accent = theme_color("accent")
        highlight = QColor(
            *(round(0.68 * background.getRgb()[k] + 0.32 * accent[k]) for k in range(3))
        ).name()
        muted = self._detail_panel.palette().placeholderText().color().name()
        self._detail_label.setText(_detail_html(d, highlight, muted))

    def _on_mouse_moved(self, scene_pos) -> None:
        self._hover_cell = self.cell_at(scene_pos)
        self._update_detail()

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.Leave and watched is self._matrix_plot.viewport():
            self._hover_cell = None
            self._update_detail()
        return False

    def _on_mouse_clicked(self, event) -> None:
        """A click on a cell holds it; on the held cell, or beside the matrix, releases it. Clicks
        on the color bar are the bar's own."""
        if event.button() != Qt.MouseButton.LeftButton or self._result is None:
            return
        pos = event.scenePos()
        if self._color_bar.sceneBoundingRect().contains(pos):
            return
        cell = self.cell_at(pos)
        if cell is None:
            self._pinned = None
        else:
            names = self._result.class_names
            pair = (names[cell[0]], names[cell[1]])
            self._pinned = None if self._pinned == pair else pair
        self._update_marker()
        self._update_detail()

    # --- theme ------------------------------------------------------------------------------

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._matrix_plot)
        restyle_axes(self._color_bar)
        self._color_bar.setColorMap(pg.colormap.get(default_diverging_colormap(), source="matplotlib"))
        grid = tuple(theme_color("matrix_grid")[:3])
        self._grid_item.setPen(pg.mkPen(grid, width=1))
        self._frame_item.setPen(pg.mkPen(grid, width=2))
        if self._result is not None:
            self._render()  # the empty cells' gray is the theme's, and the highlight in the field
