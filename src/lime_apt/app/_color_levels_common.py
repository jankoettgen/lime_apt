"""Color bar with absolute handles and its range control, shared by every 2D image view (#32).

No analysis logic here (see "Code conventions" in CONTRIBUTING.md).

`RangeColorBarItem` replaces `pg.ColorBarItem`'s interaction. pyqtgraph's own bar always
shows exactly the current range, and its two handles are relative controls parked at 25 % and
75 % of the bar: dragging one moves its bound by an amount that grows with the square of the
drag, and on release the handles jump back (pyqtgraph's own `ColorBarItem`). Here the bar
shows a *display range* wider than the current bounds, the color gradient runs between the
bounds with the end colors outside them, and the handles sit exactly at the bounds: dragging
one moves that bound to the value under the cursor.

`ColorLevelsControl` sets the scale of the bar after every change of the levels -- a handle released, a
value typed, "auto", a click on the bar, a new "auto" range after a recompute -- to exactly the range
between the lower and the upper level (`display_range`; issue #121): the bar then shows what is
colored and nothing else, the handles sitting at the frame margin from its ends (about 4 % and 96 %), as
they always did with "Fix range 0-1". The scale used to follow the data and change only when a handle
fell below half of it, so a bar could be half red or half blue. While a handle is being dragged the
scale stays fixed, so the handle does not run away under the cursor; it reaches as far as the bar does
(its frame margin beyond the scale): to go further, release and drag again, click on the bar or type
the value. On a log-count scale all of this is in log10, on a symmetric scale about its center. A
small margin keeps handles at the display range's ends off the bar's frame.

A quantity with hard limits (`set_limits`, the 3D views' 0..1) keeps its scale within them, which
changes nothing for levels inside them.

The control further offers:

- a click on the bar sets the nearer bound to the value clicked (also beyond the current
  range, as far as the bar reaches);
- a double-click (or the context menu's "Reset color range to auto") sets both bounds back to
  "auto": the range the views compute with `auto_range` / `auto_half_width`, the 0.5 % and
  99.5 % points of the data (99.5 % of the absolute deviation on a symmetric scale), not its
  extremes (issue #45);
- number fields in data units -- "Color min"/"max" for a log-count scale, in whole counts
  (the bar itself works in log10, its ticks are labeled in counts), the same two fields for a
  linear scale (`LINEAR`: the bar in the quantity itself, from a low to a high value, bounds that
  may be negative), or one "Color ±" field
  for a scale symmetric about a center, whose two bounds are always coupled. A field shows
  "auto" while its bound follows the data, otherwise the value in effect; clicking or
  dragging updates it, typing in it sets the bar. Every user-set value is rounded to what its
  field can show, so field and bar agree.

The labels of a symmetric bar's automatic ticks are thinned to their text (`_uncrowded_tick_values`):
pyqtgraph picks the ticks from the bar's length alone, so on a short bar or with a large font they
overlapped, and one at the end of the bar was cut off by the edge of the plot. The count bar sets its
own ticks and is not touched.

The axis of the bar is as wide as its widest label needs (`_fit_axis_width`): pyqtgraph fixes it at
45 px and then leaves out every label that does not fit, so with a larger font or a longer number
("0.5002" at 10 pt) the bar was left without any label. The width is worked out again when the
font, the tick length, the range or the bar's height changes, and so also for an export's font.

Whether the handles move together is a property of the scale, not of the view (`ColorLevelsControl.symmetric`,
true only for `SYMMETRIC`: a scale centered on a value, where one handle sets the half-width and the other
follows). On every other scale -- log counts, `LINEAR` -- each handle moves its own bound only, and the
lower one never goes above the upper (a small gap stays between them). The 3D views (`pme_volume_view`,
`interface_view`) use `LINEAR` with `set_limits(0, 1)`: the quantity cannot leave 0..1.

A user-set bound survives a recompute (`set_auto_levels` only replaces the "auto" values);
`set_scale` (a mode switch) and `reset_to_auto` (a new dataset) clear it.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
import pyqtgraph.functions as fn
from PySide6.QtCore import QEvent, QObject, Qt, Signal
from PySide6.QtGui import QFontMetrics, QFontMetricsF, QImage, QPixmap, QTransform
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from lime_apt.app._number_fields import DoubleSpinBox

LOG_COUNTS = "log_counts"
SYMMETRIC = "symmetric"
LINEAR = "linear"  # a sequential scale from a low to a high value, in the data's own units

# The "auto" color range covers this percentage of the bins that hold data: symmetric scales
# reach the AUTO_PERCENTILE point of the absolute deviation from the center, count scales the
# (100 - AUTO_PERCENTILE) and AUTO_PERCENTILE points of the values. A few extreme bins -- a
# self-mass node at +-1000 sigma on a large Saxey image -- must not set the scale for structures
# a few tens of sigma high. The maximum itself is kept while fewer than 200 bins exist
# (a small matrix): only with at least 0.5 % of the bins beyond it is anything clipped.
AUTO_PERCENTILE = 99.5


def _finite_values(values) -> np.ndarray:
    """The finite entries of `values` as a flat float array: NaN (a bin without data, a log of
    a zero count) and infinities do not take part."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    return flat[np.isfinite(flat)]


def auto_half_width(values, center: float = 0.0) -> float:
    """"Auto" half-width of a symmetric color scale: the AUTO_PERCENTILE point of
    |value - center| over the finite values; 1.0 for no data or no deviation."""
    finite = _finite_values(values)
    if not finite.size:
        return 1.0
    half = float(np.percentile(np.abs(finite - center), AUTO_PERCENTILE, method="higher"))
    return half or 1.0


def auto_range(values) -> tuple[float, float]:
    """"Auto" range of a color scale: the (100 - AUTO_PERCENTILE) and AUTO_PERCENTILE points of
    the finite values; (0, 1) for no data, one unit wide for flat data."""
    finite = _finite_values(values)
    if not finite.size:
        return 0.0, 1.0
    lo = float(np.percentile(finite, 100.0 - AUTO_PERCENTILE, method="lower"))
    hi = float(np.percentile(finite, AUTO_PERCENTILE, method="higher"))
    if lo == hi:
        hi = lo + 1.0
    return lo, hi

# The fields' own minimum, shown as "auto". No real bound is 0 counts on a log scale, or a
# symmetric half-width of 0.
_AUTO = 0.0
_MAX_VALUE = 1e12
# Counts are whole numbers; a symmetric half-width (sigma, a residual, an enrichment) is not.
_DECIMALS = {"log_counts": 0, "symmetric": 2, "linear": 2}
# Margin around the display range, as a fraction of it, so handles at its ends stay grabbable.
DISPLAY_MARGIN = 0.04
# Samples of the drawn gradient over the displayed range.
_GRADIENT_SAMPLES = 512


def _count_label(value: float) -> str:
    """1, 2, 5, 10, ..., 1k, 2k, ..., 1M: short enough for the color bar's narrow axis."""
    for factor, suffix in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if value >= factor:
            return f"{value / factor:g}{suffix}"
    return f"{value:g}"


def count_ticks() -> list[list[tuple[float, str]]]:
    """Tick positions (log10) and labels (counts) for a log-count color bar: decades as major
    ticks, 2x and 5x as minor ones -- pyqtgraph drops the minor labels when they would crowd."""
    decades = range(-2, 13)
    major = [(float(k), _count_label(10.0**k)) for k in decades]
    minor = [(float(k + np.log10(m)), _count_label(m * 10.0**k)) for k in decades for m in (2, 5)]
    return [major, minor]


def display_range(levels: tuple[float, float]) -> tuple[float, float]:
    """The display range of a bar for `levels`: exactly `levels`; the bar's view adds its frame margin
    (`RangeColorBarItem._margin`). Levels with no span (a degenerate range) get 0.5 either side."""
    lo, hi = levels
    if not hi > lo:
        return lo - 0.5, hi + 0.5
    return lo, hi


# Free pixels between the rectangles of two tick labels, and between a label and the end of the bar.
_TICK_LABEL_GAP = 4
_TICK_LABEL_EDGE = 2
_LIMITED_MIN_GAP = 0.01  # of the span between hard limits: the least the two bounds are apart
_AXIS_MIN_WIDTH = 45  # pyqtgraph's own fixed width of a color bar's axis: never narrower than that
_AXIS_TEXT_SLACK = 2  # pixels: its text rectangle is a little wider than the advance of the text


def _fit_axis_width(axis: pg.AxisItem, levels) -> None:
    """Set the width of a vertical color bar `axis` to what the widest of its labels needs.

    `levels` are the tick levels the axis is about to draw (`axis.tickValues`' result); where the
    axis has ticks of its own (`setTicks`, the count scale) those are the labels instead. The
    width is the widest text, the room pyqtgraph leaves between the ticks and the text, the tick
    length and a little slack, and at least `_AXIS_MIN_WIDTH`, so a bar whose labels fit keeps its
    width as before."""
    manual = axis._tickLevels
    strings: list[str] = []
    if manual is not None:
        strings = [text for level in manual for _value, text in level]
    else:
        for spacing, values in levels:
            strings += axis.tickStrings(values, axis.autoSIPrefixScale * axis.scale, spacing)
    texts = [text for text in strings if text]
    if not texts:
        return
    metrics = QFontMetricsF(axis.style.get("tickFont") or axis.font())
    widest = max(math.ceil(metrics.boundingRect(text).width()) for text in texts)
    width = widest + axis.style["tickTextOffset"][0] + max(0, axis.style["tickLength"]) + _AXIS_TEXT_SLACK
    width = max(_AXIS_MIN_WIDTH, width)
    if axis.fixedWidth != width:
        axis.setWidth(width)


def _uncrowded_tick_values(axis: pg.AxisItem):
    """`axis.tickValues` with the major ticks thinned to the text they carry.

    pyqtgraph picks the ticks of an axis from its length only (about `log(length)` of them), not
    from the size of the label font: on a short bar or with a large font the labels overlap, and a
    label at the very end of the bar reaches past the axis and is cut off. Here the spacing of the
    major ticks is raised to the next 1, 2 or 5 times a power of ten at which two labels' rectangles
    (the font height plus `_TICK_LABEL_GAP`) no longer touch, and ticks whose label would reach
    past either end of the axis (half the font height plus `_TICK_LABEL_EDGE`) are left out. Only
    the major level is returned: the minor ticks carry no labels worth keeping and would be
    crowded the same way. Round values of the spacing are kept (multiples of it from zero).
    """
    original = axis.tickValues

    def tick_values(min_val: float, max_val: float, size: float):
        levels = thinned(min_val, max_val, size)
        _fit_axis_width(axis, levels)
        return levels

    def thinned(min_val: float, max_val: float, size: float):
        levels = original(min_val, max_val, size)
        span = abs(max_val - min_val)
        if not levels or span <= 0 or size <= 0:
            return levels
        spacing = levels[0][0]
        if not spacing or spacing <= 0:
            return levels
        lo = min(min_val, max_val)
        font = axis.style.get("tickFont") or axis.font()
        text_height = QFontMetrics(font).height()
        need = text_height + _TICK_LABEL_GAP  # pixels from one label's center to the next's
        edge = text_height / 2 + _TICK_LABEL_EDGE
        pixels_per_unit = size / span
        # the smallest 1, 2 or 5 times a power of ten, not below the spacing, that leaves room
        decade = math.floor(math.log10(spacing))
        candidates = [
            m * 10.0 ** (decade + e) for e in range(12) for m in (1, 2, 5) if m * 10.0 ** (decade + e) >= spacing * (1 - 1e-9)
        ]
        step = next((c for c in candidates if c * pixels_per_unit >= need), candidates[-1])
        first = np.ceil(lo / step - 1e-9)
        last = np.floor((lo + span) / step + 1e-9)
        ticks = np.arange(first, last + 1) * step + 0.0  # + 0.0: no negative zero ("-0")
        # The required ticks (a fixed range's ends) are always labelled; the others give way
        required = [float(v) + 0.0 for v in (getattr(axis, "required_ticks", None) or ()) if lo <= v <= lo + span]
        inside = [
            float(v)
            for v in ticks
            if edge <= (v - lo) * pixels_per_unit <= size - edge
            and all(abs(v - r) * pixels_per_unit >= need for r in required)
        ]
        return [(step, sorted(set(inside) | set(required)))]

    original_set_style = axis.setStyle

    def set_style(**kwds):
        original_set_style(**kwds)
        # A new font or tick length changes what the labels need; the labels are known from the range
        axis.tickValues(*axis.range, axis.height())

    axis.setStyle = set_style
    return tick_values


_TOOLTIP = (
    "Drag a handle to move that end of the color scale to the value under the cursor; click "
    "on the bar to move the nearer end there; double-click to set both back to auto, the "
    "range that holds 99 % of the data (the few most extreme bins are left out). The bar shows at most three times the current range: to go further, "
    "release and drag again. The fields beside the plot show and set the same ends."
)


class RangeColorBarItem(pg.ColorBarItem):
    """A vertical `pg.ColorBarItem` over a display range, with handles exactly at its levels.

    `setImageItem`, `setColorMap`, `setLevels`, `levels` work as in the base class. The view box
    works in value units over `set_display_range`'s range (plus a small margin).
    `handle_moved(index, value)` fires while handle 0 (lower) or 1 (upper) is dragged,
    `handle_released(index, value)` once on release; the item itself does not change its
    levels in response -- its owner does.
    """

    handle_moved = Signal(int, float)
    handle_released = Signal(int, float)

    def __init__(self, colorMap=None, label=None, **kwargs) -> None:
        super().__init__(colorMap=colorMap, label=label, interactive=False, **kwargs)
        # The view box works in value units, so pyqtgraph's axes would put an SI prefix on a small
        # or large range -- and, for a label without units, append "(x0.001)" to it. That is
        # wrong here: the tick texts are never rescaled (the log-count bar draws its own, in
        # counts, over log10 positions), so the suffix would claim a scaling that is not there.
        for side in ("left", "right", "top", "bottom"):
            self.getAxis(side).enableAutoSIPrefix(False)
        # Labels that neither overlap nor reach past the bar (see `_uncrowded_tick_values`); only
        # the automatic ticks of a symmetric scale go through it, the count scale sets its own.
        self.axis.tickValues = _uncrowded_tick_values(self.axis)
        self.axis.required_ticks = None
        # With required ticks all labels carry the same number of decimals: "0.0" beside "1.0"
        axis = self.axis
        original_strings = axis.tickStrings

        def tick_strings(values, scale, spacing):
            if getattr(axis, "required_ticks", None) and len(values):
                scaled = [v * scale for v in values]
                decimals = next((d for d in range(1, 7) if all(abs(v - round(v, d)) < 1e-9 for v in scaled)), 6)
                return [f"{v:.{decimals}f}" for v in scaled]
            return original_strings(values, scale, spacing)

        axis.tickStrings = tick_strings
        self._display: tuple[float, float] | None = None
        self._syncing = False
        self.axis.linkToView(self.getViewBox())
        self.getViewBox().sigResized.connect(self._on_resized)
        self.handles: list[pg.InfiniteLine] = []
        for _ in range(2):
            line = pg.InfiniteLine(
                angle=0, movable=True, pen=pg.mkPen("w", width=2), hoverPen=pg.mkPen("r", width=3)
            )
            line.addMarker("<|>", size=9)
            line.setZValue(1000)
            # Bound methods, not lambdas capturing `self`: a lambda connected to a signal of the bar's
            # own child kept the bar -- and its view box with its parentless pyqtgraph menus -- alive
            # through Qt, out of reach of garbage collection, wherever the bar was not deleted by Qt
            # itself (a bar built on its own; issue #48). PySide drops a bound method's connection
            # with its receiver.
            line.sigPositionChanged.connect(self._on_handle_moved)
            line.sigPositionChangeFinished.connect(self._on_handle_finished)
            self.addItem(line)
            self.handles.append(line)
        self._update_items(update_cmap=True)

    def set_display_range(self, lo: float, hi: float) -> None:
        self._display = (lo, hi)
        self._update_items(update_cmap=True)

    def set_required_ticks(self, values: tuple[float, ...] | None) -> None:
        """Values that are always labelled (those inside the display range), e.g. the ends of a
        fixed range 0-1; the bar then also keeps room beyond its display range for their labels."""
        self.axis.required_ticks = None if values is None else tuple(values)
        self._update_items()
        self.axis.picture = None
        self.axis.update()

    def required_ticks(self) -> tuple[float, ...] | None:
        return self.axis.required_ticks

    def _on_resized(self) -> None:
        if getattr(self.axis, "required_ticks", None):
            self._update_items()

    def _margin(self, span: float) -> float:
        """The room (value units) beyond the display range: `DISPLAY_MARGIN` of it, and, with
        required ticks, what a label centered on either end needs (half a line plus its gap)."""
        margin = DISPLAY_MARGIN * span or 0.5
        height = self.getViewBox().height()
        if getattr(self.axis, "required_ticks", None) and span > 0 and height > 0:
            font = self.axis.style.get("tickFont") or self.axis.font()
            edge = QFontMetrics(font).height() / 2 + _TICK_LABEL_EDGE
            if height > 4 * edge:
                margin = max(margin, edge * span / (height - 2 * edge))
        return margin

    def margin_for_span(self, span: float) -> float:
        """The room the view keeps beyond a display range of `span` (`_margin`): what
        `ColorLevelsControl._apply` needs to bound the handles."""
        return self._margin(span)

    def display_range(self) -> tuple[float, float]:
        display = getattr(self, "_display", None)
        return display if display is not None else tuple(self.values)

    def set_handle_bounds(self, lower: tuple[float, float], upper: tuple[float, float]) -> None:
        self.handles[0].setBounds(lower)
        self.handles[1].setBounds(upper)

    def setLevels(self, values=None, low=None, high=None, update_items=True) -> None:
        if values is not None:
            low, high = values
        lo = self.values[0] if low is None else low
        hi = self.values[1] if high is None else high
        self.values = self.lo_prv, self.hi_prv = (lo, hi)
        self._update_items()

    def _update_items(self, update_cmap: bool = False) -> None:
        lo, hi = self.values
        d_lo, d_hi = self.display_range()
        margin = self._margin(d_hi - d_lo)
        view_lo, view_hi = d_lo - margin, d_hi + margin
        self.getViewBox().setRange(xRange=(0, 1), yRange=(view_lo, view_hi), padding=0)
        if self._colorMap is not None:
            # The gradient between the levels, the end colors beyond them (row 0 at the bottom).
            step = (view_hi - view_lo) / _GRADIENT_SAMPLES
            samples = view_lo + (np.arange(_GRADIENT_SAMPLES) + 0.5) * step
            if hi > lo:
                fraction = np.clip((samples - lo) / (hi - lo), 0.0, 1.0)
            else:
                fraction = np.full(samples.size, 0.5)
            colors = np.ascontiguousarray(self._colorMap.map(fraction, "byte")[:, None, :])
            self.bar.setPixmap(QPixmap.fromImage(fn.ndarray_to_qimage(colors, QImage.Format.Format_RGBA8888)))
            self.bar.setTransform(QTransform.fromScale(1.0, step))
            self.bar.setPos(0.0, view_lo)
        for image_ref in self.img_list:
            image = image_ref()
            if image is None:
                continue
            image.setLevels(self.values)
            if update_cmap and self._colorMap is not None:
                image.setColorMap(self._colorMap)
        if getattr(self, "handles", None):
            self._syncing = True
            try:
                for line, value in zip(self.handles, self.values):
                    if line.value() != value:
                        line.setValue(value)
            finally:
                self._syncing = False

    def _on_handle_moved(self, line: pg.InfiniteLine) -> None:
        self._on_handle(self.handles.index(line), line, False)

    def _on_handle_finished(self, line: pg.InfiniteLine) -> None:
        self._on_handle(self.handles.index(line), line, True)

    def _on_handle(self, index: int, line: pg.InfiniteLine, finished: bool) -> None:
        if self._syncing:
            return
        (self.handle_released if finished else self.handle_moved).emit(index, float(line.value()))


def _auto_spin(tooltip: str, parent: QWidget | None = None) -> QDoubleSpinBox:
    spin = DoubleSpinBox(parent)
    spin.setDecimals(2)
    spin.setRange(_AUTO, _MAX_VALUE)
    spin.setSpecialValueText("auto")
    spin.setValue(_AUTO)
    spin.setKeyboardTracking(False)
    spin.setToolTip(tooltip)
    return spin


_MIN_TOOLTIP = "Lower end of the color scale, in counts. 'auto': the 0.5 % point of the data, so a few extreme bins do not set the scale."
_MAX_TOOLTIP = "Upper end of the color scale, in counts. 'auto': the 99.5 % point of the data, so a few extreme bins do not set the scale."


class ColorLevelsControl(QObject):
    """Handles, click, double-click and fields for one `RangeColorBarItem`; see the module docstring."""

    levels_changed = Signal()

    def __init__(self, color_bar: RangeColorBarItem, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._bar = color_bar
        self._scale = LOG_COUNTS
        self._center = 0.0
        self._decimals = _DECIMALS[LOG_COUNTS]
        self._auto: tuple[float, float] | None = None  # bar units
        # User-set bounds in bar units; None = auto. Symmetric: only _user_hi (half-width).
        self._user_lo: float | None = None
        self._user_hi: float | None = None
        self._fields_visible = True
        self._limits: tuple[float, float] | None = None  # hard limits of both bounds, bar units
        self._auto_text: str | None = None  # what "auto" means, where it is not the 99.5 % points
        # The value of a min/max field that stands for "auto" (its minimum); a linear scale has
        # negative bounds too, so its fields reach down to -_MAX_VALUE.
        self._sentinel = _AUTO

        # The fields belong to the view from the start (the view puts them into a control row
        # with `add_to`): a widget without a parent that is made visible becomes a window of its
        # own, which is what these fields did for a moment while a view was built (issue: extra
        # windows at startup). A control built without a view keeps its fields hidden until they
        # get a parent (`_show_fields`, `eventFilter`).
        owner = parent if isinstance(parent, QWidget) else None
        self.min_label = QLabel("Color min:", owner)
        self.max_label = QLabel("max:", owner)
        self.half_width_label = QLabel("Color ±:", owner)
        self.min_spin = _auto_spin(_MIN_TOOLTIP, owner)
        self.max_spin = _auto_spin(_MAX_TOOLTIP, owner)
        self.half_width_spin = _auto_spin(
            "Half-width of the color scale, symmetric about its center: both ends move together. "
            "'auto': the 99.5 % point of the absolute deviation, so a few extreme bins do not set the scale.",
            owner,
        )
        for widget in self._fields():
            widget.installEventFilter(self)
        # Bound methods, not lambdas capturing `self` (see "Code conventions" in CONTRIBUTING.md).
        self.min_spin.valueChanged.connect(self._on_min_edited)
        self.max_spin.valueChanged.connect(self._on_max_edited)
        self.half_width_spin.valueChanged.connect(self._on_half_width_edited)

        color_bar.handle_moved.connect(self._on_handle_moved)
        color_bar.handle_released.connect(self._on_handle_released)
        # The ViewBox's own menu (with "Reset color range to auto"), without pyqtgraph's "Plot Options":
        # log axes, transforms or downsampling of a color bar make no sense (crash report of 2026-11-25).
        color_bar.setMenuEnabled(False, enableViewBoxMenu=True)
        color_bar.getViewBox().menu.addAction("Reset color range to auto").triggered.connect(self.reset_to_auto)
        color_bar.setToolTip(_TOOLTIP)
        view_box = color_bar.getViewBox()
        handle_click = view_box.mouseClickEvent

        def mouse_click_event(event):
            if event.button() != Qt.MouseButton.LeftButton:
                handle_click(event)
                return
            event.accept()
            if event.double():
                self.reset_to_auto()
            else:
                self.click_at(view_box.mapToView(event.pos()).y())

        view_box.mouseClickEvent = mouse_click_event
        self.set_scale(LOG_COUNTS)

    # --- public -----------------------------------------------------------------------------

    def add_to(self, layout: QHBoxLayout, symmetric_field: bool = True) -> None:
        """Add the fields (only the current scale's are visible) to a control row, before its
        trailing stretch if it has one. A view that never uses a symmetric scale leaves the
        "Color ±" field out with `symmetric_field=False`; it stays hidden in the view."""
        position = layout.count()
        if position and layout.itemAt(position - 1).spacerItem() is not None:
            position -= 1
        fields = self._fields() if symmetric_field else self._fields()[:4]
        for offset, widget in enumerate(fields):
            layout.insertWidget(position + offset, widget)

    def set_scale(self, scale: str, center: float = 0.0, unit: str = "", decimals: int | None = None) -> None:
        """Switch between a log count scale and a symmetric one (a mode switch): back to auto.

        `decimals` is how many decimals the fields show and user-set bounds are rounded to; the
        default is 0 for counts and 2 for a symmetric scale. A view whose quantity changes its
        size by orders of magnitude (the successor matrix: a pulse gap of 0.17, a count of
        8000) passes the decimals that fit the quantity shown."""
        self._scale = scale
        self._center = center
        self._decimals = _DECIMALS[scale] if decimals is None else decimals
        self._sentinel = -_MAX_VALUE if scale == LINEAR else _AUTO
        self.half_width_spin.setSuffix(f" {unit}" if unit else "")
        for spin in (self.min_spin, self.max_spin, self.half_width_spin):
            spin.blockSignals(True)
            spin.setDecimals(self._decimals)
            if spin is not self.half_width_spin:
                spin.setRange(self._sentinel, _MAX_VALUE)
                spin.setSuffix(f" {unit}" if unit and scale == LINEAR else "")
                spin.setValue(self._sentinel)
            spin.blockSignals(False)
        self._unit = unit
        self._set_field_tooltips()
        # Log counts: ticks and labels in counts, not log10 (the bar itself stays log10).
        self._bar.axis.setTicks(count_ticks() if scale == LOG_COUNTS else None)
        self._show_fields()
        self.reset_to_auto()

    def _set_field_tooltips(self) -> None:
        unit_text = f" ({self._unit})" if getattr(self, "_unit", "") else ""
        if self._scale == LINEAR:
            lo_auto = hi_auto = self._auto_text
            lo_auto = lo_auto or "the 0.5 % point of the data, so a few extreme bins do not set the scale"
            hi_auto = hi_auto or "the 99.5 % point of the data, so a few extreme bins do not set the scale"
            self.min_spin.setToolTip(f"Lower end of the color scale{unit_text}. 'auto': {lo_auto}.")
            self.max_spin.setToolTip(f"Upper end of the color scale{unit_text}. 'auto': {hi_auto}.")
        else:
            self.min_spin.setToolTip(_MIN_TOOLTIP)
            self.max_spin.setToolTip(_MAX_TOOLTIP)

    def field_widgets(self, symmetric_field: bool = True) -> tuple[QWidget, ...]:
        """The widgets `add_to` puts into a control row (with the same `symmetric_field`)."""
        return self._fields() if symmetric_field else self._fields()[:4]

    def set_fields_visible(self, visible: bool) -> None:
        """Show or hide the fields, e.g. while the image they belong to is hidden."""
        self._fields_visible = visible
        self._show_fields()

    def scale(self) -> tuple[str, float]:
        return self._scale, self._center

    @property
    def symmetric(self) -> bool:
        """Whether the handles move together (a scale centered on a value); else each moves its own
        bound only. Follows from the scale, so it cannot disagree with the fields shown."""
        return self._scale == SYMMETRIC

    def set_limits(self, lo: float, hi: float) -> None:
        """Hard limits of both bounds (bar units), e.g. 0 and 1 for a fraction: no handle, click or
        field can set a bound outside, and the bar shows nothing beyond them."""
        self._limits = (lo, hi)
        for spin in (self.min_spin, self.max_spin):
            spin.blockSignals(True)
            spin.setRange(self._sentinel, hi)
            spin.blockSignals(False)
        self._apply()

    def set_auto_text(self, text: str | None) -> None:
        """What "auto" means for this view (the export and the fields' tooltips say it); None: the
        99.5 % points of the data, as in the 2D views."""
        self._auto_text = text
        self._set_field_tooltips()
        self._update_fields()

    def color_bar(self) -> RangeColorBarItem:
        return self._bar

    def describe(self) -> dict:
        """The color scale as the plot export records it (issue #27): its kind, its ends in data
        units (counts on a log-count scale, not the bar's log10), and whether they are automatic."""
        lo, hi = self._bar.levels()
        kind = {
            LOG_COUNTS: "logarithmic, in counts",
            SYMMETRIC: f"symmetric about {self._center:g}",
            LINEAR: "linear",
        }[self._scale]
        user_set = self._user_lo is not None or self._user_hi is not None
        return {
            "color scale": kind,
            "color range": [float(f"{self._to_field(lo):.6g}"), float(f"{self._to_field(hi):.6g}")],
            "color range set": "by hand" if user_set else f"auto ({self._auto_text or '0.5 % and 99.5 % points of the data'})",
        }

    def set_auto_levels(self, lo: float, hi: float) -> None:
        """The "auto" range (`auto_range` / `auto_half_width`), in bar units, after a (re)compute;
        user-set bounds are kept."""
        self._auto = (lo, hi)
        self._apply()

    def reset_to_auto(self) -> None:
        self._user_lo = self._user_hi = None
        self._apply()

    def is_auto(self) -> bool:
        return self._user_lo is None and self._user_hi is None

    def levels(self) -> tuple[float, float]:
        return tuple(self._bar.levels())

    def click_at(self, level: float) -> None:
        """A click on the bar at `level` (bar units): the nearer bound goes there."""
        if self._auto is None:
            return
        if self.symmetric:
            self._set_half_width(abs(level - self._center))
            return
        lo, hi = self.levels()
        if abs(level - lo) <= abs(level - hi):
            self._user_lo = self._round_level(level)
        else:
            self._user_hi = self._round_level(level)
        self._apply()

    # --- internals --------------------------------------------------------------------------

    def _fields(self) -> tuple[QWidget, ...]:
        return (
            self.min_label, self.min_spin, self.max_label, self.max_spin,
            self.half_width_label, self.half_width_spin,
        )

    def _show_fields(self) -> None:
        """The current scale's fields visible, the others hidden. A field without a parent is
        never made visible -- it would become a window of its own -- only hidden; it gets its
        visibility when it gets a parent (`eventFilter`)."""
        symmetric = self._scale == SYMMETRIC
        for widget in self._fields():
            is_count_field = widget in (self.min_label, self.min_spin, self.max_label, self.max_spin)
            visible = self._fields_visible and (is_count_field != symmetric)
            if visible and widget.parentWidget() is None:
                continue
            widget.setVisible(visible)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ParentChange and isinstance(watched, QWidget) and watched.parentWidget() is not None:
            self._show_fields()
        return False

    def _to_field(self, level: float) -> float:
        return 10.0**level if self._scale == LOG_COUNTS else level

    def _to_level(self, value: float) -> float:
        return math.log10(value) if self._scale == LOG_COUNTS else value

    def _round_field(self, value: float) -> float:
        """`value` as the field can show it (at least its smallest nonzero step)."""
        decimals = self._decimals
        if self._scale == LINEAR:
            return round(value, decimals)  # a bound may be zero or negative here
        return max(round(value, decimals), 10.0**-decimals)

    def _round_level(self, level: float) -> float:
        """The level whose field value is what the field can show, so field and bar agree."""
        return self._clamped(self._to_level(self._round_field(self._to_field(level))))

    def _clamped(self, level: float) -> float:
        """`level` within the hard limits, if there are any."""
        if self._limits is None:
            return level
        return min(max(level, self._limits[0]), self._limits[1])

    def _set_half_width(self, half_width: float) -> None:
        self._user_hi = self._to_level(self._round_field(half_width))
        self._user_lo = None
        self._apply()

    def _effective(self) -> tuple[float, float] | None:
        if self._auto is None:
            return None
        if self._scale == SYMMETRIC:
            half = self._user_hi
            if half is None:
                half = max(abs(self._auto[0] - self._center), abs(self._auto[1] - self._center)) or 1.0
            return self._center - half, self._center + half
        lo = self._auto[0] if self._user_lo is None else self._user_lo
        hi = self._auto[1] if self._user_hi is None else self._user_hi
        if hi <= lo:  # one bound set past the other: keep the one just set, one decade apart
            if self._user_hi is None:
                hi = lo + 1.0
            else:
                lo = hi - 1.0
        if self._limits is not None:
            gap = _LIMITED_MIN_GAP * (self._limits[1] - self._limits[0])
            lo, hi = self._clamped(lo), self._clamped(hi)
            if hi - lo < gap:  # the bound just set stays, the other gives way (inside the limits)
                if self._user_hi is None:
                    hi = min(lo + gap, self._limits[1])
                    lo = hi - gap
                else:
                    lo = max(hi - gap, self._limits[0])
                    hi = lo + gap
        return lo, hi

    def data_range(self) -> tuple[float, float] | None:
        """The data's own range in bar units; symmetric about the center on a symmetric scale."""
        if self._auto is None:
            return None
        lo, hi = self._auto
        if self._scale == SYMMETRIC:
            half = max(abs(lo - self._center), abs(hi - self._center))
            return self._center - half, self._center + half
        return lo, hi

    def _apply(self) -> None:
        levels = self._effective()
        if levels is not None:
            lo, hi = levels
            d_lo, d_hi = display_range(levels)
            if self._limits is not None:
                d_lo, d_hi = max(d_lo, self._limits[0]), min(d_hi, self._limits[1])
            # The handles reach the ends of the bar, not only of the display range: half the margin
            # beyond it, still off the frame (a handle may go that far out in one drag; the scale
            # stays fixed until it is released).
            reach = self._bar.margin_for_span(d_hi - d_lo) / 2
            b_lo, b_hi = d_lo - reach, d_hi + reach
            if self._limits is not None:
                b_lo, b_hi = max(b_lo, self._limits[0]), min(b_hi, self._limits[1])
            # The handle bounds first: a handle is clamped to its bounds when the levels move
            # it, so bounds still those of the previous range would hold it back at the old
            # end whenever a value beyond the range shown so far is set (issue #45).
            if self.symmetric:
                self._bar.set_handle_bounds((b_lo, self._center), (self._center, b_hi))
            else:
                gap = 0.01 * (d_hi - d_lo)  # the two ends never meet
                self._bar.set_handle_bounds((b_lo, hi - gap), (lo + gap, b_hi))
            self._bar.set_display_range(d_lo, d_hi)
            self._bar.setLevels(levels)
        self._update_fields()
        self.levels_changed.emit()

    def _update_fields(self) -> None:
        def show(spin: QDoubleSpinBox, level: float | None) -> None:
            spin.blockSignals(True)
            spin.setValue(self._sentinel if level is None else self._to_field(level))
            spin.blockSignals(False)

        if self._scale == SYMMETRIC:
            show(self.half_width_spin, self._user_hi)
        else:
            show(self.min_spin, self._user_lo)
            show(self.max_spin, self._user_hi)

    def _on_min_edited(self, _value: float) -> None:
        self._on_field_edited(self.min_spin)

    def _on_max_edited(self, _value: float) -> None:
        self._on_field_edited(self.max_spin)

    def _on_half_width_edited(self, _value: float) -> None:
        self._on_field_edited(self.half_width_spin)

    def _on_field_edited(self, spin: QDoubleSpinBox) -> None:
        value = spin.value()
        level = None if value <= (_AUTO if spin is self.half_width_spin else self._sentinel) else self._clamped(self._to_level(value))
        if spin is self.half_width_spin:
            self._user_hi, self._user_lo = level, None
        elif spin is self.min_spin:
            self._user_lo = level
            if level is not None and self._user_hi is not None and self._user_hi <= level:
                self._user_hi = level + 1.0
        else:
            self._user_hi = level
            if level is not None and self._user_lo is not None and self._user_lo >= level:
                self._user_lo = level - 1.0
        self._apply()

    def _on_handle_moved(self, index: int, value: float) -> None:
        """While dragging: the image and, on a symmetric scale, the other handle follow; the
        display range stays put until release."""
        if self.symmetric:
            half = abs(value - self._center)
            levels = (self._center - half, self._center + half)
        else:
            lo, hi = self.levels()
            levels = (value, hi) if index == 0 else (lo, value)
        if levels[1] > levels[0]:
            self._bar.setLevels(levels)

    def _on_handle_released(self, index: int, value: float) -> None:
        if self.symmetric:
            self._set_half_width(abs(value - self._center))
            return
        if index == 0:
            self._user_lo = self._round_level(value)
        else:
            self._user_hi = self._round_level(value)
        self._apply()
