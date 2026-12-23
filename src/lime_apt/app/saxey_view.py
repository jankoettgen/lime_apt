"""Saxey correlation view: mass-range/bin-width controls, image display, zoomable.

Runs `lime_apt.core.pairs.event_pairs` and
`lime_apt.analysis.correlation.saxey_histogram`/
`saxey_correlation_significance` on a `QThread` (see "Code conventions" in CONTRIBUTING.md); this module only calls those functions and displays their
result with pyqtgraph, no analysis logic of its own.

Two modes, picked with a combo box:

- "Raw counts": the symmetrized pair-mass histogram, logarithmic color
  scale (matching `lime_apt.viz.saxey.plot_saxey_histogram`, but as an
  interactive pyqtgraph image instead of a static matplotlib figure).
- "Significance": `saxey_correlation_significance` against an
  event-mixing control, diverging color scale centered on zero. Slower, since
  it builds a same-sized control histogram first — the mode's label and
  the explanation text both say so.

  The color scale is kept symmetric about zero (issue #2): whichever bound a
  click, drag or the "Color ±" field changes, the other becomes its negative,
  so zero — the scale's center pixel — always stays white. The shared
  `ColorLevelsControl` (`_color_levels_common.py`, issue #32) does this, and
  in "Raw counts" offers "Color min"/"max" in counts instead. The color bar
  is a `RangeColorBarItem`: its handles sit exactly at the bounds and follow
  the cursor (in "Significance" both at once, mirrored about zero). Only a curated set of
  diverging colormaps (`_colormap_combo`,
  shown only in this mode) can be picked for the same reason a sequential
  map would make the sign of a deviation unreadable — the color bar's own
  colormap-picker popup is disabled (`colorMapMenu=False`, see
  `pme_volume_view.py`'s identical issue #10 fix) since it offered every
  colormap pyqtgraph knows, sequential ones included.

If a range file is loaded, its ranges can be toggled on as bands over the
histogram (issue #29; EPOSA, the legacy MATLAB application, drew plain
guide lines at the boundaries, `plot_correlation_histogram_lines`). Each
range is a stripe on
both axes, filled in the species' color from the range file (the same
`species_color` mapping the mass spectrum and the species selector use,
gray for a range without a color) at `BAND_FILL_ALPHA`, with a thin border
in the same color at `BAND_BORDER_ALPHA`, and a tooltip with the species
name and mass range. The fill is deliberately faint: the data beneath it,
in either color scale, has to stay readable, and where two stripes cross
(each range's own diagonal square, and every pair of ranges) the colors
simply overlay, 1 - (1 - 0.2)^2 = 36 % at the crossing. The ranges come from
`dataset.effective_ranges`, not `dataset.ranges` — a species deselected in
`species_selector_view.SpeciesSelectorView` drops its bands exactly
as if its ranges were removed from the file (`refresh_species_selection`,
called by `main_window.py` when the selection changes).

"Show decay tracks" (issue #26) draws the track of every two-body decay channel the range file
allows (`lime_apt.analysis.decay_tracks.decay_channels` on `dataset.effective_ranges`): one curve
per channel from the fragments' mean masses, in the upper triangle only (fragment of lower m/q on
x), so the lower triangle of the symmetric histogram stays uncovered for comparison. The curves
of one parent ion share a color of their own (issue #103, `lime_apt.viz.track_palette`: Okabe-Ito,
none close to a color of the scale on display, recolored when the scale changes, repeated with
another line style when the parents outnumber the colors), every curve and number has a thin rim
in black or white against the map's ground, and the channel number sits near the node. Hovering a curve
(within `TRACK_HOVER_PX` pixels) shows the decay equation; the "Show" column of the table "Decay
channels" (issue #96) switches single channels, a parent's header row all of its channels, All / None every channel.
Degenerate channels (a fragment at the parent's m/n) are listed there (mark locked) but have no track.

Beside the plot, the collapsible section "Decay channels" (`decay_channels_panel.py`) counts the
excess pairs on every channel's track (`lime_apt.analysis.dissociation.decay_channel_excess`) for
double and triple events, on "Compute" (and again by itself after a change, see below), in `DecayChannelWorker` (an attribute of this
view, as every worker). Its result is kept in the dataset's result cache by peak width, species
selection and channels (`decay_result_key`), and `decay_result_ready` announces it: the multiplicity
view's tile "PME without in-flight dissociation" takes its assigned channels from there (issue
#98). Clicking a row highlights that channel's track; once counted, the track's
tooltip gives its excess, and "Only channels with signal" above the table hides the others. The
table lists the channels as soon as "Show decay tracks" is on, before they are counted; opening the
section counts nothing, since the count takes minutes on a large dataset.
The section sits beside the plot, in a horizontal splitter (issue #96). Its header button is in the
control row: closed, the section is not there and the plot has the whole width; open, the divider
can be dragged until the section is `decay_channels_panel.EXPANDED_MIN_WIDTH` wide, the plot
squares itself in what is left and takes the full height. Opening counts nothing: "Compute" does
(a result already counted for the settings is shown at once), and once a count has run, a change
of FWHM/m or of the species selection counts again by itself while the section is open. The
split while open is kept when the section closes and saved by the main window across sessions
(`display_splits`, `restore_display_splits`, as for the 3D PME view).
On request the section also searches tracks whose parent is not in the range file
(`CandidateSearchWorker`, `candidate_track_search`); the candidates are drawn dashed (a "Show" mark each in the
list, "Show candidate tracks" all on or off; after a search only those found and rated track-like are on,
issue #101) in a neutral color and numbered ?1, ?2, ..., their tooltip saying they are proposals.
Below that list, stage B (issue #94, `unranged_tracks_section.py`): the search for tracks with an
unranged fragment (`UnrangedTrackWorker`), which takes stage A from the result cache, waits for it or
runs it first, and whose hits -- structures, their formulas suggestions -- are drawn dashed and numbered
B1, B2, ...; a formula is counted exactly only on request (`ExactCountWorker`). The count of "Decay
channels" and both searches run through `Dataset.shared` (`_shared_computations.py`): at most once at a
time per dataset and settings, whichever view asks.

A square region of mass space needs to always look square (m1/n vs. m2/n
is meaningless if one axis is stretched relative to the other), but that
is deliberately *not* done by locking the ViewBox's aspect ratio: with the
aspect locked, a window wider than tall forces pyqtgraph to stretch the
x-axis's data range past the actual mass range just to fill the extra
horizontal space, rather than leaving it empty — so the visible mass range
on x silently grows with the window. Instead, `SquarePlotWidget` keeps
the *ViewBox* (the drawing area, not the surrounding axis labels, title
and embedded color bar) square by adjusting the widget's width on each
`resizeEvent`, so it sits centered in whatever space is available with
empty margin left/right instead of a stretched axis, and the ViewBox's own
axes can each be framed to the actual mass range independently. Both are
then framed to exactly the histogram's own mass range plus a small margin
(`VIEW_MARGIN_FRACTION`) so tick labels at the top/right edge aren't
clipped, and panning/zooming is limited (`ViewBox.setLimits`) to
`[0, mass range + margin]` on both axes — see `_position_image`. "Reset
zoom" restores that exact framing rather than pyqtgraph's own
content-fitting autoRange.

The same squareness concern applies to how the mouse changes the view, not
just the drawing area's own shape: the left-button `RectMode` zoom
rectangle can be dragged to any aspect ratio, so `square_zoom_rect` expands
whatever is drawn to a square (same center, span of the longer side) before
it is applied — otherwise a non-square drag would stretch one axis
relative to the other despite the square ViewBox. `pan_with_right_drag`
rebinds the right button from pyqtgraph's default independent per-axis
stretch (which would distort the same way) to a plain pan instead; see
both in `_plot_common.py`.
"""

from __future__ import annotations

import dataclasses
import html
import json
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QCursor, QFontMetricsF, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGraphicsPathItem,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QToolTip,
    QWidget,
)

from lime_apt.analysis.correlation import (
    SaxeyCorrelationSignificance,
    SaxeyHistogram,
    saxey_correlation_significance,
    saxey_histogram,
)
from lime_apt.analysis.decay_tracks import DecayChannel, DecayChannels, decay_channels
from lime_apt.analysis.dissociation import BORDERLINE, CONCENTRATED, TRACK_LIKE
from lime_apt.app._busy import CancellableBusyThread
from lime_apt.app._color_levels_common import (
    LOG_COUNTS,
    SYMMETRIC,
    ColorLevelsControl,
    RangeColorBarItem,
    auto_half_width,
    auto_range,
)
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._gl_volume_common import wrap_controls_row
from lime_apt.app._layout_metrics import GAP, page_layout, panel_splitter
from lime_apt.app._number_fields import DoubleSpinBox
from lime_apt.app._plot_common import (
    DIVERGING_COLORMAPS,
    SquarePlotWidget,
    default_diverging_colormap,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_axes,
    restyle_view,
    set_rubber_band_color,
    species_color,
    square_zoom_rect,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._result_cache import CachedRunMixin, species_assignment_key
from lime_apt.app._shown_result import result_shown
from lime_apt.app._splitter_common import (
    PLACEHOLDER_SIZE,
    TableRoom,
    is_user_split,
    mark_user_split,
    track_layout,
    was_laid_out,
)
from lime_apt.app._stale_hint import StaleResultHint
from lime_apt.app._tooltips import show_tooltip
from lime_apt.app._view_settings import ViewSettings
from lime_apt.app.decay_channels_panel import (
    TRACK_PEN_STYLES,
    CandidateSearchWorker,
    DecayChannelsPanel,
    DecayChannelWorker,
    decay_result_key,
)
from lime_apt.app.load_worker import shared_pairs
from lime_apt.app.unranged_tracks_section import (
    ExactCountWorker,
    UnrangedDefaultsWorker,
    UnrangedTracksSection,
    UnrangedTrackWorker,
    defaults_key,
    exact_key,
    maps_key,
    unranged_key,
)
from lime_apt.core.ion_names import species_name as display_species_name
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import CONTROL_MIXES, Cancelled, event_pairs
from lime_apt.viz.track_palette import (
    POSSIBLE_OPACITY,
    TrackStyle,
    blend,
    rim_color,
    track_styles,
)

DEFAULT_BIN_WIDTH = 0.5

# Opacity of a range band's fill and border (0-1). 0.20 tints the histogram beneath
# clearly enough to identify a range by color while the viridis and red/blue scales still
# read through it (checked in both themes, see the screenshots for issue #29); the border
# is a bit stronger so a band's edges stay findable over a dark or busy background.
BAND_FILL_ALPHA = 0.20
BAND_BORDER_ALPHA = 0.55
DEFAULT_MASS_RANGE = (0.0, 500.0)

# Decay tracks (issue #26): points per drawn curve, line width, how close (in screen pixels) the
# mouse must come to a curve for its tooltip, and where along the track (alpha) its number sits.
TRACK_POINTS = 240
TRACK_WIDTH = 1.6
TRACK_HOVER_PX = 6.0
TRACK_LABEL_ALPHA = 0.93
# Where along its track (alpha) a channel number may sit, tried in this order: one that would overlap
# a number placed before is moved to the next spot, and left out if every spot overlaps.
TRACK_LABEL_ALPHAS = (0.93, 0.85, 0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.15)
TRACK_LABEL_GAP_PX = 2.0
# Where the number sits at a spot: left of and below the point (its top right corner on it), else
# right of and above it (its bottom left corner on it) -- the two sides of a falling track.
TRACK_LABEL_ANCHORS = ((1.0, 0.0), (0.0, 1.0))
TRACK_HIGHLIGHT_WIDTH = 3.6
# Before "Decay channels" has counted (issue #101) the channels are only possible: drawn thin, in their
# parent's color at `POSSIBLE_OPACITY` (issue #103; gray is the candidates' and structures' color).
TRACK_POSSIBLE_WIDTH = 0.8
# Issue #103: every track has a rim this wide (px) on each side of its line, beneath it, in black or white,
# whichever reads on the map's ground (`track_palette.rim_color`); every number a halo of this width.
# All track widths are logical pixels: pyqtgraph's pens are cosmetic, i.e. as wide in *device* pixels,
# and on a screen at 200 % a 1.6 px line with a 1 px rim on each side was a single column of color between
# two of white -- the tracks looked white in the dark theme (`_track_item`).
TRACK_RIM_PX = 0.7
TRACK_LABEL_RIM_PX = 0.6
# Colors of the color bar sampled to keep the tracks' colors away from (`track_palette.track_colors`).
SCALE_SAMPLES = 128


# z values of the track items: every rim beneath every line, the numbers above both. One item per
# track with its rim as its own shadow pen drew track by track, and the rim of one track covered the line
# of the track drawn before it -- the tracks of one parent run close together (issue #103).
_RIM_Z, _LINE_Z, _LABEL_Z = 0.1, 0.2, 0.3


def _track_item(
    x, y, color, rim, width: float, style=Qt.PenStyle.SolidLine, dpr: float = 1.0, rim_px: float = TRACK_RIM_PX
) -> pg.PlotDataItem:
    """A track curve `width` logical pixels wide in `color`; its rim, which shows `rim_px` on each
    side, is a second curve beneath it (`item.rim_item`, added with it by `_add_track`). `dpr`: the
    plot's device pixel ratio -- the pens are cosmetic, their width counts in device pixels.

    The rim curve draws only its shadow pen; its own pen is invisible but as wide as the line, because
    the export scales a curve's shadow pen by the ratio of the export's line width to its pen's width,
    which keeps the rim in proportion to the line."""
    item = pg.PlotDataItem(x, y, pen=pg.mkPen(QColor(*color), width=width * dpr, style=style))
    rim_item = pg.PlotDataItem(
        x, y,
        pen=pg.mkPen(QColor(*rim), width=width * dpr, style=Qt.PenStyle.NoPen),
        shadowPen=pg.mkPen(QColor(*rim), width=(width + 2 * rim_px) * dpr),
    )  # fmt: skip
    annotate_export(rim_item, exclude=True)  # a drawing aid, not data
    item.setZValue(_LINE_Z)
    rim_item.setZValue(_RIM_Z)
    item.rim_item = rim_item
    return item


class RimmedTextItem(pg.TextItem):
    """A `TextItem` with a rim of `TRACK_LABEL_RIM_PX` around its glyphs (issue #103), so a number
    reads on any part of the map: the glyphs' outline path behind the text, filled and stroked in the
    rim color. Behind, not an outline of the text itself: an outline is stroked on the glyphs'
    contour, half of it inside, and on a small number it covered most of the color. The halo is a
    path and not a second text item so that an SVG export holds each number once, as one <text>
    element (a text item with an outline format drew nothing there at all). It follows the font (the
    export sets its own) and the anchor."""

    def __init__(self, text: str, color, rim, anchor=(1.0, 0.0)) -> None:
        super().__init__(text, color=QColor(*color), anchor=anchor)
        font = self.textItem.font()
        font.setBold(True)  # more of the digit in its color, against the halo around it
        self.textItem.setFont(font)
        self.halo = QGraphicsPathItem(self)
        self.halo.setZValue(-1)  # beneath `textItem`
        self.halo.export_pen_fixed = True  # a size of the text, not a line: the export keeps it
        pen = QPen(QColor(*rim), 2 * TRACK_LABEL_RIM_PX)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        self.halo.setPen(pen)
        self.halo.setBrush(QBrush(QColor(*rim)))
        self.rim = tuple(rim)
        self.setZValue(_LABEL_Z)
        self.updateTextPos()

    def updateTextPos(self) -> None:
        super().updateTextPos()
        halo = getattr(self, "halo", None)  # None while TextItem.__init__ runs
        if halo is not None:
            # The glyphs where the text item lays them: inside its document margin, on the baseline.
            margin = self.textItem.document().documentMargin()
            font = self.textItem.font()
            path = QPainterPath()
            path.addText(margin, margin + QFontMetricsF(font).ascent(), font, self.textItem.toPlainText())
            halo.setPath(path)
            halo.setPos(self.textItem.pos())


def _track_label(text: str, color, rim) -> RimmedTextItem:
    """A track's number in `color`, with a rim of `rim`."""
    return RimmedTextItem(text, color, rim)


def _color_hex(rgb) -> str:
    return "#{:02x}{:02x}{:02x}".format(*(int(v) for v in rgb[:3]))


def _swatch_html(style: TrackStyle) -> str:
    """A small mark of a track's color on its rim color, for a rich-text tooltip."""
    return (
        f'<span style="background-color:{_color_hex(style.rim)}; color:{_color_hex(style.color)};">'
        "&nbsp;\u25a0\u25a0&nbsp;</span>&nbsp;"
    )
# The divider between the plot and the section "Decay channels" (beside it): the gap between panels
# (issue #134; 7 px before, wide enough to find and grab, as 6 still is).
DECAY_SPLITTER_HANDLE_PX = GAP
# Plot : section (widths) when the section opens for the first time.
DEFAULT_EXPANDED_SPLIT = (5, 6)
# The section is opened this wide when the plot keeps its full height (and smaller windows split 5 : 6).
PREFERRED_DECAY_WIDTH = 520
# The plot area is never narrower than this; the plot gives way to the section down to it.
MIN_PLOT_AREA_WIDTH = 300

# The event-mixing control of the significance mode: window (in multiple events), number of
# mixes and seed. Not settings of the view; passed to `saxey_correlation_significance`
# explicitly and part of a significance result's cache key.
CONTROL_WINDOW = 100
CONTROL_SEED = 0

# Fraction of the mass range added past the upper edge of the visible range
# and the pan/zoom limit on both axes, so a data point or tick label sitting
# right at the mass range's own edge isn't clipped by the ViewBox border.
VIEW_MARGIN_FRACTION = 0.04

_MODES = {
    "raw": "Raw counts (log scale)",
    "significance": "Significance vs. event-mixing control (slower)",
}

# Diverging matplotlib colormaps offered for the significance display
# (issue #2): each has a neutral (white or near-white) center, so the sign
# of a deviation stays legible once the scale is forced symmetric about
# zero (see `ColorLevelsControl`). "berlin" has a dark center (blue - black - red) and is
# the default in the dark theme, RdBu_r (white center) in the light one
# (`default_diverging_colormap`); a scale the user picks here stays, whatever the theme.
_SIGNIFICANCE_COLORMAPS = DIVERGING_COLORMAPS


class _PlotArea(QWidget):
    """Holds the square plot, centered. The plot is as high as the area (its width follows from its
    height); when the area is narrower than that, the plot's height is capped so that it fits
    (`SquarePlotWidget.set_max_width`), so the divider beside it can be dragged without the plot
    pushing back."""

    def __init__(self, plot: SquarePlotWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._plot = plot
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addWidget(plot)
        row.addStretch(1)
        self.setMinimumWidth(MIN_PLOT_AREA_WIDTH)
        plot.checked.connect(self._update_cap)  # the plot's width is final for now

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_cap()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._update_cap()

    def _update_cap(self) -> None:
        """Cap the plot's height only while it would be wider than the area: a cap makes the plot's
        chrome measure a few pixels wider, which leaves it that much off square when it is not needed.
        A capped plot is as wide as the area, so the cap is lifted once the area is clearly wider;
        the plot then squares itself on its height, and is capped again if that is too wide."""
        plot, width = self._plot, self.width()
        if not self.isVisible():
            return  # before the first layout the area has no real size, and a cap now would stay
        if getattr(plot, "_max_width", None) is not None:
            if width > plot.width() + 12:
                plot.set_max_width(None)
            else:
                plot.set_max_width(max(width, MIN_PLOT_AREA_WIDTH))
        elif plot.width() > width:
            plot.set_max_width(max(width, MIN_PLOT_AREA_WIDTH))


@dataclass(frozen=True)
class SaxeyRequest:
    """Everything that determines one Saxey result: the mode, the binning and, for the
    significance, the event-mixing control. `key` is its cache key (`_result_cache`): display
    settings (color scale and limits, range bands, zoom) are not in it, and neither are the
    control's parameters for the raw histogram, which does not use a control."""

    mode: str
    bin_width: float
    mass_range: tuple[float, float]
    window: int = CONTROL_WINDOW
    mixes: int = CONTROL_MIXES
    seed: int = CONTROL_SEED

    @property
    def key(self) -> tuple:
        if self.mode == "significance":
            return ("saxey", self.mode, self.bin_width, self.mass_range, self.window, self.mixes, self.seed)
        return ("saxey", self.mode, self.bin_width, self.mass_range)


class SaxeyWorker(CancellableBusyThread):
    """Computes a `SaxeyHistogram` or `SaxeyCorrelationSignificance` off the GUI thread.

    `pairs`, if given, is a precomputed `(i, j)` from `event_pairs` — passed
    back to the caller either way (unchanged if given, freshly computed
    otherwise) so it can be cached and reused across bin-width/mass-range/
    mode changes without rerunning `event_pairs` on the whole dataset each
    time.
    """

    finished_result = Signal(object, object, object)  # result, i, j
    failed = Signal(str)

    def __init__(
        self,
        epos,
        request: SaxeyRequest,
        pairs: tuple[np.ndarray, np.ndarray] | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._epos = epos
        self._request = request
        self._pairs = pairs

    def run(self) -> None:
        request = self._request
        try:
            if self._pairs is not None:
                i, j = self._pairs
            else:
                i, j = event_pairs(self._epos.mult, self._epos.event)

            if request.mode == "significance":
                result = saxey_correlation_significance(
                    self._epos.m_n,
                    self._epos.event,
                    i,
                    j,
                    bin_width=request.bin_width,
                    mass_range=request.mass_range,
                    window=request.window,
                    mixes=request.mixes,
                    seed=request.seed,
                    cancel=self.cancel_event,
                )
            else:
                result = saxey_histogram(
                    self._epos.m_n,
                    i,
                    j,
                    bin_width=request.bin_width,
                    mass_range=request.mass_range,
                    cancel=self.cancel_event,
                )
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        if self.cancel_event.is_set():  # asked to stop after its last block: nothing is kept
            self.cancelled.emit()
            return
        self.finished_result.emit(result, i, j)


class SaxeyView(ComputeWhenShownMixin, CachedRunMixin, QWidget):
    """Saxey correlation image for one dataset: mass range, bin width, raw/significance toggle."""

    EXPORT_VIEW_TITLE = "Saxey correlation"
    # A result of "Decay channels" went into the dataset's result cache (the multiplicity view's
    # tile takes its assigned channels from there, issue #98).
    decay_result_ready = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._seen_manual_width: float | None = None  # the dataset's entered F last acted on
        self._init_cached_run()
        self._pairs: tuple[np.ndarray, np.ndarray] | None = None
        self._last_edges: np.ndarray | None = None
        self._range_bands: list[pg.LinearRegionItem] = []

        self._mode_combo = QComboBox()
        for key, label in _MODES.items():
            self._mode_combo.addItem(label, userData=key)
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        # The mode of the image on display, which -- not the mode combo, which shows the chosen
        # setting -- decides how the image is presented (color scale, bar label, explanation, the
        # "Color scale" field, exclusion line). It changes with the result of another mode.
        self._display_mode = self._current_mode()

        self._colormap_combo = QComboBox()
        self._colormap_combo.addItems(_SIGNIFICANCE_COLORMAPS)
        self._colormap_combo.setCurrentText(default_diverging_colormap())
        # True once the user picks a scale (`activated` fires only on a user's choice); until
        # then the scale follows the theme's default (_apply_theme).
        self._colormap_chosen = False
        self._colormap_combo.setToolTip(
            "Color scale for the significance display. Restricted to diverging scales, each "
            "with a neutral center — a sequential scale like viridis would make the sign of a "
            "deviation from zero unreadable once the levels are forced symmetric about it. "
            "Default: berlin (blue – black – red) in the dark theme, RdBu_r (blue – white – red) "
            "in the light one; a scale chosen here stays when the theme changes."
        )
        self._colormap_combo.currentTextChanged.connect(self._on_colormap_changed)
        self._colormap_combo.activated.connect(self._on_colormap_chosen)
        self._colormap_label = QLabel("Color scale:")

        self._mass_lo_spin = DoubleSpinBox()
        self._mass_lo_spin.setDecimals(1)
        self._mass_lo_spin.setRange(0.0, 5000.0)
        self._mass_lo_spin.setSingleStep(10.0)
        self._mass_lo_spin.setValue(DEFAULT_MASS_RANGE[0])
        self._mass_lo_spin.setSuffix(" Da")
        self._mass_lo_spin.setKeyboardTracking(False)
        self._mass_lo_spin.valueChanged.connect(self._recompute)

        self._mass_hi_spin = DoubleSpinBox()
        self._mass_hi_spin.setDecimals(1)
        self._mass_hi_spin.setRange(0.1, 5000.0)
        self._mass_hi_spin.setSingleStep(10.0)
        self._mass_hi_spin.setValue(DEFAULT_MASS_RANGE[1])
        self._mass_hi_spin.setSuffix(" Da")
        self._mass_hi_spin.setKeyboardTracking(False)
        self._mass_hi_spin.valueChanged.connect(self._recompute)

        self._bin_width_spin = DoubleSpinBox()
        self._bin_width_spin.setDecimals(3)
        self._bin_width_spin.setRange(0.001, 50.0)
        self._bin_width_spin.setSingleStep(0.01)
        self._bin_width_spin.setValue(DEFAULT_BIN_WIDTH)
        self._bin_width_spin.setSuffix(" Da")
        self._bin_width_spin.setKeyboardTracking(False)
        self._bin_width_spin.valueChanged.connect(self._recompute)

        self._range_bands_checkbox = QCheckBox("Show ranges")
        self._range_bands_checkbox.setToolTip(
            "Overlay every range of the loaded range file as a band on both axes, in the color "
            "of its species. Hover a band for the species name and mass range. Where two bands "
            "cross, the colors overlap. Only ranges of species selected in the species list are shown."
        )
        self._range_bands_checkbox.toggled.connect(self._update_range_bands)

        # Decay tracks (issue #26): the channels of the range file and the drawn curves with their
        # numbers. Which channels are drawn is the "Show" column of the "Decay channels" table
        # (issue #96), kept by `DecayChannelsPanel`.
        self._decay_channels: DecayChannels | None = None
        self._track_items: list[tuple[DecayChannel, pg.PlotDataItem, np.ndarray, np.ndarray]] = []
        self._tracks_dpr: float | None = None  # the plot's device pixel ratio the track pens were made for
        self._watched_window = None  # the QWindow whose screen changes are followed (`showEvent`)
        self._track_labels: list[pg.TextItem] = []
        self._hovering_track = False
        self._tracks_checkbox = QCheckBox("Show decay tracks")
        self._highlighted_channel: int | None = None
        # The "Decay channels" section (issue #26, part 3): its worker, the key of the result it
        # computes, and whether a newer request waits for it to stop.
        self._decay_worker: DecayChannelWorker | None = None
        self._decay_worker_key: tuple | None = None
        self._decay_restart = False
        # Whether "Decay channels" has been counted for this dataset: from then on a change of FWHM/m
        # or of the species selection counts again by itself while the section is open (issue #96).
        self._decay_counted = False
        # Candidate tracks (part 2): the search's worker and the dashed curves drawn.
        self._candidate_worker: CandidateSearchWorker | None = None
        self._candidate_items: list = []
        # candidate numbers are shown only for the candidate hovered or selected in the table
        self._candidate_labels: dict[int, pg.TextItem] = {}
        self._hovered_candidates: frozenset[int] = frozenset()
        self._selected_candidate: int | None = None
        self._tracks_checkbox.setToolTip(
            "Draw the decay track of every two-body decay channel the range file allows: a "
            "molecular ion of the range file (charge 2+ or more) splitting in flight into two "
            "fragments that are ions of the range file with these charges. One curve per channel, "
            "only above the diagonal; hover a curve for its decay equation. The curves of one parent "
            "ion share a color, the same as its mark in the table \"Decay channels\". The colors come "
            "from a palette that stays distinguishable with color vision deficiencies (Okabe-Ito), "
            "leave out every color close to one of the map's color scale and change with the scale; "
            "with more parents than colors a color comes back in another line style. A thin black or "
            "white rim keeps every curve and number visible on light and dark parts of the map. Until the section \"Decay channels\" has counted them (\"Compute\") the channels "
            "are only possible ones: every curve is drawn thin and faint in its color. After the count only the channels "
            "with signal are drawn (as \"Only channels with signal\" there), unless their marks were "
            "changed by hand. Without a range file, or with no molecular ion that can split that way, "
            "there is nothing to draw. Which channels are drawn: open the section \"Decay channels\" "
            "beside the plot (opening it counts nothing), where its "
            "table lists the channels with a \"Show\" mark each."
        )
        self._tracks_checkbox.toggled.connect(self._on_tracks_toggled)

        self._reset_zoom_button = QPushButton("Reset zoom")
        self._reset_zoom_button.setToolTip("Reset the view to the full mass range. Or double-click the plot.")
        self._reset_zoom_button.clicked.connect(self._reset_zoom)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Mode:"))
        controls.addWidget(self._mode_combo)
        controls.addWidget(self._colormap_label)
        controls.addWidget(self._colormap_combo)
        controls.addWidget(QLabel("Mass range:"))
        controls.addWidget(self._mass_lo_spin)
        controls.addWidget(QLabel("to"))
        controls.addWidget(self._mass_hi_spin)
        controls.addWidget(QLabel("Bin width:"))
        controls.addWidget(self._bin_width_spin)
        controls.addWidget(self._reset_zoom_button)
        controls.addWidget(self._range_bands_checkbox)
        controls.addWidget(self._tracks_checkbox)

        # Remembered across sessions (`_view_settings`): mode, color scale (once chosen; until
        # then it follows the theme), bin width and "Show decay tracks". Not the mass range,
        # which depends on the material, "Show ranges" (the range file), the channels shown
        # (the range file), the zoom or the color range.
        self._view_settings = ViewSettings(self)
        self._view_settings.add_control("mode", self._mode_combo)
        self._view_settings.add_value(
            "colormap", self._chosen_colormap, self._apply_chosen_colormap, self._colormap_problem,
            [self._colormap_combo.activated], controls=[self._colormap_combo],
        )  # fmt: skip
        self._view_settings.add_control("bin_width", self._bin_width_spin)
        self._view_settings.add_control("decay_tracks", self._tracks_checkbox)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        # Shown only when the significance control had to leave events out (see
        # _show_significance).
        self._exclusion_label = QLabel()
        self._exclusion_label.setWordWrap(True)
        self._exclusion_label.setVisible(False)

        self._explanation_label = CollapsibleExplanation()
        self._explanation_label.set_code_reference("Saxey correlation")

        self._error_banner = ErrorBanner()
        self._stale_hint = StaleResultHint(self)
        self._stale_hint.cancel_requested.connect(self.cancel_running)

        self._plot = SquarePlotWidget()
        self._plot.setLabel("bottom", "m1/n", units="Da")
        self._plot.setLabel("left", "m2/n", units="Da")
        view_box = self._plot.getViewBox()
        view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(view_box)
        square_zoom_rect(view_box)
        reset_on_double_click(view_box, self._reset_zoom)
        self._plot.scene().sigMouseMoved.connect(self._on_plot_mouse_moved)

        self._image = pg.ImageItem()
        # Its name in the data export where tracks make the file one of several series (issue #118).
        annotate_export(self._image, name="Saxey histogram")
        self._plot.addItem(self._image)

        self._color_bar = RangeColorBarItem(
            colorMap="viridis",
            label="count (pairs)",
            # The color scale is chosen exclusively via self._colormap_combo
            # in "Significance" (issue #2, matching pme_volume_view.py's
            # identical issue #10 fix): ColorBarItem's own colormap-picker
            # popup offers every colormap pyqtgraph knows, sequential ones
            # included, which would make the sign of a deviation unreadable
            # once the levels are forced symmetric about zero. This
            # disables only that popup, not the generic ViewBox menu (see
            # setMenuEnabled below).
            colorMapMenu=False,
        )
        self._color_bar.setImageItem(self._image, insert_in=self._plot.getPlotItem())
        # Click, drag, double-click and the "Color min/max" or "Color ±" fields (issue #32);
        # in "Significance" the scale stays symmetric about zero (issue #2), see
        # _color_levels_common.py.
        self._color_levels = ColorLevelsControl(self._color_bar, self)
        self._color_levels.add_to(controls)
        self._set_color_scale()

        # Centers _plot (kept square-drawing-area by SquarePlotWidget) with
        # empty margin on both sides instead of stretching it — see
        # SquarePlotWidget and the module docstring.
        plot_area = _PlotArea(self._plot, self)

        self._decay_panel = DecayChannelsPanel(self)
        self._decay_panel.expanded_changed.connect(self._on_decay_expanded)
        self._decay_panel.width_edited.connect(self._on_width_edited)
        self._decay_panel.channel_selected.connect(self._highlight_channel)
        self._decay_panel.compute_requested.connect(self._on_compute_requested)
        self._decay_panel.channels_shown_changed.connect(self._update_decay_tracks)
        self._decay_panel.only_signal_requested.connect(self._show_only_signal_channels)
        self._decay_panel.cancel_requested.connect(self._cancel_decay)
        self._decay_panel.search_requested.connect(self._start_candidate_search)
        self._decay_panel.candidates_shown_changed.connect(self._update_decay_tracks)
        self._decay_panel.candidate_selected.connect(self._select_candidate)
        # Stage B (issue #94): tracks with an unranged fragment, below the candidate list.
        self._unranged_worker: UnrangedTrackWorker | None = None
        self._defaults_worker: UnrangedDefaultsWorker | None = None
        self._exact_worker: ExactCountWorker | None = None
        self._exact_queue: list[tuple[int, int]] = []
        self._structure_labels: dict[int, pg.TextItem] = {}
        self._selected_structure: int | None = None
        self._unranged_section = UnrangedTracksSection(self)
        self._decay_panel.add_lower_section(self._unranged_section)
        self._unranged_section.search_requested.connect(self._start_unranged_search)
        self._unranged_section.shown_changed.connect(self._update_decay_tracks)
        self._unranged_section.structure_selected.connect(self._select_structure)
        self._unranged_section.exact_count_requested.connect(self._request_exact_count)
        # The section's header button sits in the control row, so a closed section takes no room
        # beside the plot; open, the section is the right pane of a horizontal splitter.
        controls.insertWidget(controls.indexOf(self._tracks_checkbox) + 1, self._decay_panel.header_button())
        self._splitter = panel_splitter(QSplitter(Qt.Orientation.Horizontal, self))
        self._splitter.addWidget(plot_area)
        self._splitter.addWidget(self._decay_panel)
        self._splitter.setStretchFactor(0, 5)
        self._splitter.setStretchFactor(1, 6)
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setHandleWidth(DECAY_SPLITTER_HANDLE_PX)
        track_layout(self._splitter)
        self._splitter.splitterMoved.connect(self._on_splitter_moved)
        # The plot / section split while the section is expanded: kept when it is collapsed and set
        # again when it opens; saved across sessions by the main window (`display_splits`).
        self._expanded_split: list[int] | None = None
        # Until the user moves the divider (or a saved split is restored), the open section is at
        # least as wide as the columns of "Decay channels" need, the counted ones included; the plot
        # gives way down to MIN_PLOT_AREA_WIDTH (issue #149).
        self._table_room = TableRoom(self._splitter, 1, self._decay_panel.channel_table())

        layout = page_layout(self)
        layout.addWidget(wrap_controls_row(controls))
        layout.addWidget(self._error_banner)
        layout.addWidget(self._exclusion_label)
        layout.addWidget(self._explanation_label)
        layout.addWidget(self._splitter, 1)

        self._apply_display_mode()
        self._update_channel_controls()

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        # Its plot area stays square in the export too, as on screen (`SquarePlotWidget`).
        register_plot(self, self._plot, "Saxey histogram", square=True, after_layout=self._layout_labels_for_export)
        # numbers are placed in screen pixels: placed again when the view is zoomed or resized
        self._plot.getViewBox().sigRangeChanged.connect(self._layout_track_labels)
        self._plot.getViewBox().sigResized.connect(self._layout_track_labels)
        register_plot(
            self, self._decay_panel.plot_widget(), "Excess per decay channel", parameters=self._decay_plot_parameters,
            result_holder=self._decay_panel,  # the count is the panel's result (issue #137, `_shown_result`)
        )  # fmt: skip
        self._view_settings.restore()

    def _chosen_colormap(self) -> str | None:
        """The color scale the user chose, None while it follows the theme."""
        return self._colormap_combo.currentText() if self._colormap_chosen else None

    def _apply_chosen_colormap(self, name: str | None) -> None:
        self._colormap_chosen = name is not None
        self._colormap_combo.setCurrentText(name if name is not None else default_diverging_colormap())

    def _colormap_problem(self, name) -> str | None:
        return None if isinstance(name, str) and name and self._colormap_combo.findText(name) >= 0 else "no such color scale"

    def plot_parameters(self) -> dict:
        """The settings that determine the plot (issue #27, `_plot_export`)."""
        parameters = control_parameters([
            ("Mode", self._mode_combo),
            ("Mass range from", self._mass_lo_spin),
            ("Mass range to", self._mass_hi_spin),
            ("Bin width", self._bin_width_spin),
            ("Show ranges", self._range_bands_checkbox),
            ("Show decay tracks", self._tracks_checkbox),
        ])
        if self._tracks_checkbox.isChecked() and self._track_items:
            parameters["decay tracks shown (channel numbers)"] = ", ".join(str(c.number) for c, *_ in self._track_items)
        parameters["pairs"] = "all pairs of ions within each event"
        if self._current_mode() == "significance":
            parameters["control"] = "event mixing"
            parameters["control window [multiple events]"] = CONTROL_WINDOW
            parameters["control mixes"] = CONTROL_MIXES
            parameters["control seed"] = CONTROL_SEED
        return parameters

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        restyle_axes(self._color_bar)
        if not self._colormap_chosen:
            # Follows the theme until the user picks a scale; recolors via _on_colormap_changed.
            self._colormap_combo.setCurrentText(default_diverging_colormap())
        set_rubber_band_color(self._plot.getViewBox(), theme_color("accent"))
        self._update_range_bands()
        self._update_decay_tracks()

    def set_dataset(self, dataset) -> None:
        if self._dataset is not None:
            self._dataset.peak_width.unsubscribe(self._on_peak_width_changed)
        self._dataset = dataset
        dataset.peak_width.subscribe(self._on_peak_width_changed)
        self._seen_manual_width = dataset.peak_width.manual
        self._forget_requests()
        self._pairs = shared_pairs(dataset)
        # Back to the state of a view without a result: nothing of another dataset stays on show.
        self._last_edges = None
        self._image.clear()
        self._display_mode = self._current_mode()
        self._apply_display_mode()
        has_ranges = dataset.ranges is not None
        self._range_bands_checkbox.setEnabled(has_ranges)
        self._range_bands_checkbox.setChecked(False)
        self._highlighted_channel = None
        self._decay_panel.reset()
        self._decay_panel.show_width(dataset.peak_width.manual, dataset.peak_width.estimate)
        self._decay_panel.clear_candidates()
        self._reset_unranged(new_dataset=True)
        self._decay_counted = False
        self._update_channel_controls()
        self._color_levels.reset_to_auto()
        self._recompute()
        self._show_decay_from_cache()

    def refresh_species_selection(self) -> None:
        """Redraw the range bands after a species was (de)selected elsewhere.

        `_update_range_bands` already re-reads `self._dataset.effective_ranges`
        fresh each call, so this is all that's needed — unlike
        `set_dataset`, it doesn't reset the checkbox, `self._pairs`, or the
        current view, since a species selection change is not a new
        dataset. The decay channels are derived again from the remaining ranges.
        """
        self._update_range_bands()
        self._update_channel_controls()
        self._decay_panel.clear()
        self._decay_panel.clear_candidates()
        self._reset_unranged()
        self._auto_recompute_decay()

    def _current_mode(self) -> str:
        return self._mode_combo.currentData() or "raw"

    def _on_mode_changed(self) -> None:
        # Only the chosen setting changes here. How the image is presented follows the image on
        # display (`_apply_display_mode`), and switches when the result of this mode is shown --
        # unless there is no image on display yet: then the empty plot is the chosen mode's.
        if self._shown is None:
            self._display_mode = self._current_mode()
            self._apply_display_mode()
        self._recompute()

    def _apply_display_mode(self) -> None:
        """Present the image of mode `_display_mode`: explanation, "Color scale" field (a setting
        of the significance image, so shown with it), colormap, scale kind and levels (back to
        auto), and no exclusion line for the raw histogram."""
        self._update_explanation()
        is_significance = self._display_mode == "significance"
        self._colormap_label.setVisible(is_significance)
        self._colormap_combo.setVisible(is_significance)
        if not is_significance:
            self._exclusion_label.setVisible(False)
        else:
            self._on_colormap_changed(self._colormap_combo.currentText())
        self._set_color_scale()

    def _set_color_scale(self) -> None:
        """Log counts in "Raw counts", symmetric about 0 in "Significance"; back to auto."""
        if self._display_mode == "significance":
            self._color_levels.set_scale(SYMMETRIC, center=0.0, unit="σ")
        else:
            self._color_levels.set_scale(LOG_COUNTS)

    def _update_explanation(self) -> None:
        tracks = (
            "\n\n\"Show decay tracks\" draws where the fragments of a molecular ion land when it "
            "splits in flight into two charged fragments: on a curve from the node of the two "
            "fragments' own peaks (decay right on the tip) to the parent ion's m/n on the diagonal "
            "(decay after the full acceleration). The channels come from the range file: every "
            "molecular ion of charge 2+ or more whose atoms and charge can be split into two ions "
            "of the range file. One curve per channel, drawn above the diagonal only, so the "
            "histogram below it stays uncovered for comparison; hover a curve for its decay "
            "equation, and choose channels in the \"Show\" column of the table \"Decay channels\". The curve is that of the fragments' "
            "mean masses; isotopes spread it into a family of nearby tracks. Not drawn: neutral "
            "fragments (only one ion is detected), decays into three or more fragments, and "
            "channels whose fragment lies at the parent's own m/n (no track of any length).\n\n"
            "The curves of one parent ion share a color, which is also its mark in the table: from a "
            "palette made to stay distinguishable with color vision deficiencies (Okabe-Ito), without "
            "the colors close to one of the map's scale -- on the red-white-blue significance scale no "
            "red or blue, on viridis no yellow or green -- so a color can change with the scale. With "
            "more parents than colors a color comes back in another line style (dash-dot, dotted). "
            "Every curve and number has a thin rim, dark on a light map and light on a dark one. "
            "Curves not counted yet are thinner and fainter; the candidate tracks are gray."
        )
        if self._display_mode == "significance":
            self._explanation_label.set_text(
                "Significance of each mass pair over an event-mixing control, in standard "
                "deviations.",
                "Significance of each mass pair over a control, in Poisson-propagated standard "
                "deviations (diverging color scale centered on zero). For the control, a "
                "randomly chosen ion of each multiple event is paired with a randomly chosen "
                "ion of another event of the same multiplicity that occurred shortly before or "
                "after (within 100 multiple events), ten times over; the control is scaled to "
                "the number of real pairs. Events without a partner of the same multiplicity "
                "within that window are excluded from both histograms.\n\n"
                "Positive values mark mass pairs that occur together in one event more often "
                "than in unrelated neighboring events, e.g. from molecular dissociation. Pixels "
                "with few counts are noisy, so isolated values of a few sigma are expected by "
                "chance over a large map. Slower than the raw histogram, since the control "
                "histograms are built first.\n\n"
                "The color scale is set automatically to cover 99 % of the bins that hold "
                "data (the 99.5 % point of the absolute significance): a few extreme bins, "
                "typically at a common species' own mass, show in the end colors instead of "
                "stretching the scale. Set \"Color ±\" or click the bar to see them." + tracks
            )
        else:
            self._explanation_label.set_text(
                "Symmetrized histogram of mass-to-charge pairs within multiple events "
                "(logarithmic color scale). The scale is set automatically to the 0.5 % to "
                "99.5 % range of the occupied bins, so a few very high bins (a peak's own "
                "mass) show in the end color instead of stretching it." + tracks
            )

    def _on_colormap_changed(self, name: str) -> None:
        """Recolor the significance image from `name`, without recomputing anything.

        `ColorBarItem.setImageItem` already keeps `self._image`'s own
        colormap in sync with the color bar's (see `ColorBarItem._update_items`),
        so this is nothing more than `setColorMap` — no re-fetch of the
        image data, unlike `pme_volume_view.py`'s `AdjustableInterpolationVolumeItem`,
        which isn't wired into a `ColorBarItem` that way. Guarded to
        a displayed "Significance" only since `self._colormap_combo` is hidden (and
        should have no effect) outside it.
        """
        if self._display_mode != "significance" or not name:
            return
        self._set_scale_colormap(pg.colormap.get(name, source="matplotlib"))

    def _on_colormap_chosen(self, _index: int) -> None:
        self._colormap_chosen = True

    def _recompute(self) -> None:
        """Show the result for the current settings: from the cache, from the computation
        already running for them, or from a new one (`CachedRunMixin._request`). The controls
        stay usable while a computation runs."""
        if self._dataset is None or not self._shown_or_deferred("_recompute"):
            return

        if self._pairs is None:  # another view may have computed them since the dataset came
            self._pairs = shared_pairs(self._dataset)
        lo = self._mass_lo_spin.value()
        hi = self._mass_hi_spin.value()
        if hi <= lo:
            return
        request = SaxeyRequest(self._current_mode(), self._bin_width_spin.value(), (lo, hi))

        self._error_banner.clear()
        epos = self._dataset.epos
        self._request(request.key, lambda: SaxeyWorker(epos, request, self._pairs, self))

    def _restore_controls(self, key: tuple) -> None:
        """Set mode, mass range and bin width back to those of `key`, without recomputing."""
        _, mode, bin_width, (lo, hi) = key[:4]
        controls = (self._mode_combo, self._mass_lo_spin, self._mass_hi_spin, self._bin_width_spin)
        for widget in controls:
            widget.blockSignals(True)
        self._mode_combo.setCurrentIndex(self._mode_combo.findData(mode))
        self._mass_lo_spin.setValue(lo)
        self._mass_hi_spin.setValue(hi)
        self._bin_width_spin.setValue(bin_width)
        for widget in controls:
            widget.blockSignals(False)
        self._view_settings.save()  # remember what is shown again, not the cancelled choice
        self._error_banner.clear()

    def _cache_form(self, key: tuple, result):
        """What is kept of a result: for the significance only what the view shows -- the
        significance image, the edges and the counts of excluded events and pairs -- not the
        raw and control histograms and the excess, which are three more images of the same size."""
        if isinstance(result, SaxeyCorrelationSignificance):
            empty = np.empty((0, 0))
            return dataclasses.replace(
                result, real_hist=empty.astype(np.float32), control_hist=empty, excess=empty
            )
        return result

    def _show_result(self, key: tuple, result) -> None:
        if key[1] != self._display_mode:
            self._display_mode = key[1]
            self._apply_display_mode()
        self._last_edges = result.edges
        if key[1] == "significance":
            self._show_significance(result)
        else:
            self._show_raw(result)
        self._update_range_bands()
        self._update_decay_tracks()

    def _clear_result(self, _key: tuple | None = None) -> None:
        """Remove the image on display before a failure is reported (`CachedRunMixin`, issue #137);
        as for a new dataset (`set_dataset`)."""
        self._last_edges = None
        self._image.clear()
        self._update_range_bands()
        self._update_decay_tracks()

    def _on_failed(self, message: str) -> None:
        self._error_banner.show_error("Failed to compute Saxey correlation", message)

    def _position_image(self, edges: np.ndarray) -> None:
        """Position `self._image` and frame the view to the mass range plus a small margin.

        `_set_view_range` applies `VIEW_MARGIN_FRACTION` past the upper edge
        on both axes, so a data point or tick label sitting right at the
        mass range's own edge isn't clipped by the ViewBox border — the
        ViewBox being kept square (`SquarePlotWidget`) already keeps a
        square region of mass space looking square, so this no longer needs
        a locked ViewBox aspect ratio to fall back on for that (see the
        module docstring). The pan/zoom limit (`ViewBox.setLimits`) uses
        that same margined upper bound, with a hard lower bound of 0 on
        both axes — mass can't be negative — rather than `edges[0]`, so
        panning stays possible down to zero even when the configured mass
        range's own lower bound isn't.

        `setRange` before `setLimits`: no longer required by the locked-
        aspect-ratio stale-tick-label quirk (see "Code conventions" in CONTRIBUTING.md)
        now that the aspect ratio isn't locked, but
        kept for consistency with the rest of this codebase.
        """
        lo, hi = float(edges[0]), float(edges[-1])
        self._image.setRect(lo, lo, hi - lo, hi - lo)
        self._set_view_range(lo, hi)
        margined_hi = hi + (hi - lo) * VIEW_MARGIN_FRACTION
        self._plot.getViewBox().setLimits(xMin=0.0, xMax=margined_hi, yMin=0.0, yMax=margined_hi)

    def _set_view_range(self, lo: float, hi: float) -> None:
        margined_hi = hi + (hi - lo) * VIEW_MARGIN_FRACTION
        self._plot.getViewBox().setRange(xRange=(lo, margined_hi), yRange=(lo, margined_hi), padding=0)

    def _reset_zoom(self) -> None:
        if self._last_edges is None:
            return
        self._set_view_range(float(self._last_edges[0]), float(self._last_edges[-1]))

    def _show_raw(self, result: SaxeyHistogram) -> None:
        counts = result.counts.astype(np.float64)
        with np.errstate(divide="ignore"):
            log_counts = np.where(counts > 0, np.log10(counts), np.nan)
        self._image.setImage(log_counts, autoLevels=False)
        self._position_image(result.edges)

        lo, hi = auto_range(log_counts)
        self._set_scale_colormap(pg.colormap.get("viridis"))
        self._color_levels.set_auto_levels(lo, hi)
        self._color_bar.setLabel("left", "count (pairs)")
        self._exclusion_label.setVisible(False)

    def _show_significance(self, result: SaxeyCorrelationSignificance) -> None:
        significance = result.significance
        self._image.setImage(significance, autoLevels=False)
        self._position_image(result.edges)

        limit = auto_half_width(significance)
        # self._colormap_combo.currentText(), not the hardcoded default: a
        # colormap the user already picked here must survive a recompute
        # (a bin-width or mass-range change), not silently reset to the
        # theme's default every time.
        colormap_name = self._colormap_combo.currentText() or default_diverging_colormap()
        self._set_scale_colormap(pg.colormap.get(colormap_name, source="matplotlib"))
        self._color_levels.set_auto_levels(-limit, limit)
        self._color_bar.setLabel("left", "significance [sigma]")

        excluded = result.n_events_without_partner
        self._exclusion_label.setVisible(excluded > 0)
        if excluded > 0:
            self._exclusion_label.setText(
                f"{format_number(excluded, grouped=True)} multiple {'event' if excluded == 1 else 'events'} "
                f"({format_number(result.n_pairs_excluded, grouped=True)} ion pairs) had "
                "no partner of the same multiplicity within the window and "
                f"{'is' if excluded == 1 else 'are'} excluded "
                "from both histograms."
            )

    def _update_range_bands(self, *_args) -> None:
        for band in self._range_bands:
            self._plot.removeItem(band)
        self._range_bands.clear()

        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        if not self._range_bands_checkbox.isChecked() or ranges is None or self._last_edges is None:
            return

        lo, hi = self._last_edges[0], self._last_edges[-1]
        for lower, upper, species in zip(ranges.range_lower, ranges.range_upper, ranges.range_species):
            if upper < lo or lower > hi:
                continue
            color = species_color(ranges.species_colors[species])
            fill = QColor(color)
            fill.setAlphaF(BAND_FILL_ALPHA)
            border = QColor(color)
            border.setAlphaF(BAND_BORDER_ALPHA)
            tooltip = f"{display_species_name(ranges.species_names[species])}: {lower:.4f} - {upper:.4f} Da"
            for orientation in ("vertical", "horizontal"):
                band = pg.LinearRegionItem(
                    (float(lower), float(upper)),
                    orientation=orientation,
                    brush=pg.mkBrush(fill),
                    pen=pg.mkPen(border, width=1),
                    movable=False,
                )
                band.setToolTip(tooltip)
                self._plot.addItem(band, ignoreBounds=True)
                self._range_bands.append(band)

    # --- decay tracks (issue #26) ----------------------------------------------------------------

    def decay_channels(self) -> DecayChannels | None:
        """The decay channels of the current ranges (None without a range file)."""
        return self._decay_channels

    def _update_channel_controls(self) -> None:
        """Derive the channels from the current ranges, list them in the "Decay channels" table,
        enable the controls and redraw."""
        ranges = self._dataset.effective_ranges if self._dataset is not None else None
        self._decay_channels = decay_channels(ranges) if ranges is not None else None
        channels = self._decay_channels.channels if self._decay_channels is not None else ()
        drawable = [c for c in channels if not c.degenerate]
        self._tracks_checkbox.setEnabled(bool(drawable))
        self._decay_panel.set_channels(self._decay_channels, self._tracks_checkbox.isChecked())
        self._update_decay_tracks()

    def _on_tracks_toggled(self, checked: bool = False) -> None:
        self._decay_panel.set_tracks_on(checked)
        self._update_decay_tracks()

    def _channels_with_signal(self) -> set[int] | None:
        result = self._decay_panel.result()
        doubles = result.of(2) if result is not None else None
        if doubles is None:
            return None
        return {c.channel.number for c in doubles.channels if c.rating in (TRACK_LIKE, CONCENTRATED, BORDERLINE)}

    def _show_only_signal_channels(self) -> None:
        """"Only channels with signal": set the marks of the table once (the channels rated, in the
        doubles, track-like, concentrated or borderline) and turn the tracks on."""
        with_signal = self._channels_with_signal()
        if with_signal is None:
            return
        self._decay_panel.show_only(with_signal, by_hand=True)
        self._tracks_checkbox.setChecked(True)

    def set_channel_shown(self, number: int, shown: bool) -> None:
        """Show or hide the track of channel `number`, as its "Show" mark in the table does."""
        self._decay_panel.set_channel_shown(number, shown)

    def _scale_colors(self) -> np.ndarray:
        """The colors a track's color keeps away from: the color bar's scale, sampled, and the plot's
        background (empty bins of the raw histogram are transparent)."""
        lut = np.asarray(self._color_bar.colorMap().getLookupTable(nPts=SCALE_SAMPLES, alpha=False), dtype=float)[:, :3]
        return np.vstack([lut, np.asarray(theme_color("background"), dtype=float)[None, :3]])

    def map_ground(self) -> tuple:
        """The color most of the map shows, which a track's rim contrasts with: the center of the
        diverging scale for the significance (zero), the plot's background for the raw histogram
        (its empty bins are transparent, and most of the map is empty)."""
        if self._display_mode == "significance":
            return tuple(int(v) for v in self._color_bar.colorMap().map(0.5, mode="byte")[:3])
        return tuple(int(v) for v in theme_color("background")[:3])

    def track_styles(self) -> dict:
        """Parent ion -> `TrackStyle` of its tracks (issue #103): a color of its own from a palette
        made for color vision deficiencies, none close to a color of the scale on display, given out
        in the parents' order (by m/n) to the parents that have a track; repeated with another line
        style when they run out. Empty without channels."""
        if self._decay_channels is None:
            return {}
        with_track = {c.parent for c in self._decay_channels.channels if not c.degenerate}
        parents = [p for p in self._decay_channels.parents if p in with_track]
        return track_styles(parents, self._scale_colors(), self.map_ground())

    def neutral_track_style(self) -> TrackStyle:
        """The candidate tracks (stages A and B): gray, with the same rim."""
        gray = tuple(int(v) for v in theme_color("neutral_curve")[:3])
        return TrackStyle(color=gray, rim=rim_color(self.map_ground()), style="dash", name="gray")

    def _set_scale_colormap(self, cmap) -> None:
        """Give the color bar (and with it the image) `cmap`; the tracks take colors that suit it."""
        self._color_bar.setColorMap(cmap)
        self._update_decay_tracks()

    def event(self, event) -> bool:
        handled = super().event(event)
        if event.type() in (QEvent.Type.DevicePixelRatioChange, QEvent.Type.ScreenChangeInternal):
            self._on_screen_changed()
        return handled

    def showEvent(self, event) -> None:
        super().showEvent(event)
        window = self.window().windowHandle() if self.window() is not None else None
        if window is not None and window is not self._watched_window:
            self._watched_window = window
            window.screenChanged.connect(self._on_screen_changed)

    def _on_screen_changed(self, *_args) -> None:
        """The window may have moved to a screen of another scale (issue #103): the track pens are
        cosmetic, as wide in device pixels as set, so their widths are made for one pixel ratio and are
        drawn anew when it changes, not at the next redraw for some other reason."""
        if self._tracks_dpr is not None and self._plot.devicePixelRatioF() != self._tracks_dpr:
            self._update_decay_tracks()

    def _update_decay_tracks(self, *_args) -> None:
        self._tracks_dpr = self._plot.devicePixelRatioF()
        for _, item, _, _ in self._track_items:
            self._remove_track(item)
        for label in self._track_labels:
            self._plot.removeItem(label)
        for item in self._candidate_items:
            self._remove_track(item)
        self._track_items.clear()
        self._track_labels.clear()
        self._candidate_items.clear()
        self._candidate_labels.clear()
        self._structure_labels.clear()
        self._draw_candidates()
        self._draw_structures()
        possible = self._decay_panel.result() is None  # not counted yet: thin and faint
        styles = self.track_styles()
        self._decay_panel.set_parent_styles(styles)  # the table's marks: the tracks' colors
        if not self._tracks_checkbox.isChecked() or self._decay_channels is None or self._last_edges is None:
            return
        alpha = np.linspace(0.0, 1.0, TRACK_POINTS)
        hidden = self._decay_panel.hidden_channels()
        ground = self.map_ground()
        dpr = self._plot.devicePixelRatioF()
        for channel in self._decay_channels.channels:
            if channel.degenerate or channel.number in hidden:
                continue
            x, y = channel.mean_track(alpha)
            style = styles[channel.parent]
            if channel.number == self._highlighted_channel:
                width = TRACK_HIGHLIGHT_WIDTH
            else:
                width = TRACK_POSSIBLE_WIDTH if possible else TRACK_WIDTH
            # Not counted yet: line and rim as they look at `POSSIBLE_OPACITY` on the map's ground, drawn
            # opaque -- a translucent line would let the rim beneath it show through its middle -- and the
            # rim as much narrower as the line, or it outweighed the thin line again.
            if possible:
                color, rim = blend(style.color, ground, POSSIBLE_OPACITY), blend(style.rim, ground, POSSIBLE_OPACITY)
                rim_px = TRACK_RIM_PX * TRACK_POSSIBLE_WIDTH / TRACK_WIDTH
            else:
                color, rim, rim_px = style.color, style.rim, TRACK_RIM_PX
            item = _track_item(x, y, color, rim, width, TRACK_PEN_STYLES[style.style], dpr, rim_px)
            item._lime_style = style
            item._lime_color = color
            annotate_export(item, name=f"decay track #{channel.number} {channel.label}")
            self._add_track(item)
            self._track_items.append((channel, item, x, y))
            label = _track_label(str(channel.number), color, rim)
            label._lime_channel = channel
            self._plot.addItem(label, ignoreBounds=True)
            self._track_labels.append(label)
        self._layout_track_labels()

    def _add_track(self, item) -> None:
        """Add a track curve of `_track_item` and its rim curve. Not `ignoreBounds`: that keeps an item
        out of the view box's `addedItems` and with it out of the data export (the rim is excluded there
        by its annotation). The framing is set explicitly (`_position_image`) anyway."""
        self._plot.addItem(item.rim_item)
        self._plot.addItem(item)

    def _remove_track(self, item) -> None:
        """Remove a track curve with its rim curve, or a number."""
        rim_item = getattr(item, "rim_item", None)
        if rim_item is not None:
            self._plot.removeItem(rim_item)
        self._plot.removeItem(item)

    def _layout_track_labels(self, *_args) -> None:
        """Place the channel numbers so that none covers another or a candidate number shown, in
        screen pixels: each tries the spots `TRACK_LABEL_ALPHAS` along its track in turn and is left
        out where all overlap one placed before. Order: the selected channel, then the channels by
        their rating in "Decay channels" (track-like, concentrated, borderline), then the rest, each
        by number."""
        if not self._track_labels and not self._candidate_labels:
            return
        px, py = self._plot.getViewBox().viewPixelSize()
        if not px or not py:
            return
        gap = TRACK_LABEL_GAP_PX
        placed: list[tuple[float, float, float, float]] = []
        rank = {TRACK_LIKE: 0, CONCENTRATED: 1, BORDERLINE: 2}
        ratings = self._channel_ratings()

        def priority(label) -> tuple:
            number = label._lime_channel.number
            return (number != self._highlighted_channel, rank.get(ratings.get(number), 3), number)

        # The selected channel first, then a candidate number shown (asked for: kept even where every
        # spot is taken), then the other channels.
        shown = [label for label in self._candidate_labels.values() if label.isVisible()]
        ordered = sorted(self._track_labels, key=priority)
        if ordered and ordered[0]._lime_channel.number == self._highlighted_channel:
            ordered = ordered[:1] + shown + ordered[1:]
        else:
            ordered = shown + ordered
        for label in ordered:
            rect = label.boundingRect()
            w, h = rect.width(), rect.height()
            spot = None
            for alpha in TRACK_LABEL_ALPHAS:
                x, y = label._lime_channel.mean_track(alpha)
                sx, sy = float(x) / px, -float(y) / py  # screen pixels, y downwards
                for anchor in TRACK_LABEL_ANCHORS:
                    left, top = sx - anchor[0] * w, sy - anchor[1] * h
                    box = (left - gap, top - gap, left + w + gap, top + h + gap)
                    if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in placed):
                        spot = (float(x), float(y), anchor, box)
                        break
                if spot is not None:
                    break
            if spot is None and label in shown:
                x, y = label._lime_channel.mean_track(TRACK_LABEL_ALPHAS[0])
                sx, sy = float(x) / px, -float(y) / py
                spot = (float(x), float(y), TRACK_LABEL_ANCHORS[0], (sx - w - gap, sy - gap, sx + gap, sy + h + gap))
            if spot is None:
                label.setVisible(False)
                continue
            label.setAnchor(spot[2])
            label.setPos(spot[0], spot[1])
            label.setVisible(True)
            placed.append(spot[3])

    def _channel_ratings(self) -> dict[int, str]:
        """Channel number -> rating of its doubles in "Decay channels" (empty before it is counted)."""
        result = self._decay_panel.result()
        doubles = result.of(2) if result is not None else None
        return {c.channel.number: c.rating for c in doubles.channels} if doubles is not None else {}

    def _layout_labels_for_export(self) -> bool:
        """`after_layout` of the export: the numbers placed again at the export's size."""
        self._layout_track_labels()
        return False

    def track_label_positions(self) -> dict[int, tuple[float, float] | None]:
        """Channel number -> where its number is drawn (Da), None if it is left out."""
        return {
            label._lime_channel.number: ((label.pos().x(), label.pos().y()) if label.isVisible() else None)
            for label in self._track_labels
        }

    def decay_track_text_at(self, x: float, y: float) -> str | None:
        """The tooltip of the decay tracks within `TRACK_HOVER_PX` pixels of the point (x, y) in
        Da, nearest first; None if there is none."""
        found = self._tracks_near(x, y)
        if found is None:
            return None
        return "\n\n".join(text for text, _style in self._track_tip_blocks(*found))

    def decay_track_html_at(self, x: float, y: float) -> str | None:
        """`decay_track_text_at` as the rich text the tooltip shows: each track's paragraph begins
        with a mark of the track's color on its rim color (issue #103); None if no track is near."""
        found = self._tracks_near(x, y)
        if found is None:
            return None
        blocks = [
            _swatch_html(style) + html.escape(text).replace("\n", "<br>")
            for text, style in self._track_tip_blocks(*found)
        ]
        return "<p>" + "<br><br>".join(blocks) + "</p>"

    def _tracks_near(self, x: float, y: float):
        """(channels, candidates, structures) drawn within `TRACK_HOVER_PX` of (x, y), or None."""
        if not self._track_items and not self._candidate_items:
            return None
        px, py = self._plot.getViewBox().viewPixelSize()
        if not px or not py:
            return None
        near = []
        for channel, item, tx, ty in self._track_items:
            d = float(np.min(np.hypot((tx - x) / px, (ty - y) / py)))
            if d <= TRACK_HOVER_PX:
                near.append((d, channel.number, channel, item._lime_style))
        candidates = self._candidates_near(x, y, px, py)
        structures = self._structures_near(x, y, px, py)
        if not near and not candidates and not structures:
            return None
        return near, candidates, structures

    def _track_tip_blocks(self, near, candidates, structures) -> list:
        """(text, style) per track of the tooltip: candidates, structures, then the channels."""
        neutral = self.neutral_track_style()
        blocks = [(self._candidate_text(cand), neutral) for _, cand in sorted(candidates, key=lambda item: item[0])]
        blocks += [(self._structure_text(hit), neutral) for _, hit in sorted(structures, key=lambda item: item[0])]
        for _, _, channel, style in sorted(near, key=lambda item: item[:2]):
            a, b = channel.fragment_a, channel.fragment_b
            text = (
                f"#{channel.number}  {channel.equation}\n"
                f"Node {a.mass_to_charge:.1f} / {b.mass_to_charge:.1f} Da: decay on the tip (\u03b1 = 1, "
                f"the fragments' own peaks). Parent end {channel.parent.mass_to_charge:.1f} Da on the "
                "diagonal: decay after the full acceleration (\u03b1 = 0)."
                + self._excess_text(channel.number)
            )
            blocks.append((text, style))
        return blocks

    def _candidates_near(self, x: float, y: float, px: float, py: float) -> list:
        """(pixel distance, candidate) of the candidate tracks drawn within `TRACK_HOVER_PX` of (x, y)."""
        found = []
        for item in self._candidate_items:
            cand = getattr(item, "_lime_candidate", None)
            if cand is None:
                continue
            d = float(np.min(np.hypot((item.xData - x) / px, (item.yData - y) / py)))
            if d <= TRACK_HOVER_PX:
                found.append((d, cand))
        return found

    def hover_at(self, x: float, y: float) -> None:
        """What the mouse at (x, y) Da shows: the numbers of the candidate tracks near it."""
        px, py = self._plot.getViewBox().viewPixelSize()
        hovered = frozenset(c.channel.number for _, c in self._candidates_near(x, y, px, py)) if px and py else frozenset()
        if hovered != self._hovered_candidates:
            self._hovered_candidates = hovered
            self._show_candidate_labels()

    def _on_plot_mouse_moved(self, scene_pos) -> None:
        if not self._track_items and not self._candidate_items:
            return
        view_box = self._plot.getViewBox()
        text = None
        if view_box.sceneBoundingRect().contains(scene_pos):
            point = view_box.mapSceneToView(scene_pos)
            self.hover_at(point.x(), point.y())
            text = self.decay_track_text_at(point.x(), point.y())
        elif self._hovered_candidates:
            self._hovered_candidates = frozenset()
            self._show_candidate_labels()
        if text is None:
            if self._hovering_track:
                QToolTip.hideText()
            self._hovering_track = False
            return
        self._hovering_track = True
        rich = self.decay_track_html_at(point.x(), point.y())
        show_tooltip(QCursor.pos(), rich or text, self._plot, duration_text=text)

    # --- the "Decay channels" section (issue #26, part 3) -----------------------------------------

    def _excess_text(self, number: int) -> str:
        """The counted excess of channel `number` for the tooltip, "" before it is counted."""
        result = self._decay_panel.result()
        if result is None:
            return ""
        parts = []
        for m, name in ((2, "doubles"), (3, "triples")):
            res = result.of(m)
            row = next((c for c in res.channels if c.channel.number == number), None) if res is not None else None
            if row is not None and row.track is not None:
                parts.append(f"{name} {row.track.value:+.0f} \u00b1 {row.track.error:.0f} pairs ({row.track.z:+.1f}\u03c3, {row.rating})")
        return ("\nTrack excess: " + "; ".join(parts) + ".") if parts else ""

    def _decay_plot_parameters(self) -> dict:
        parameters = self._decay_panel.plot_parameters()
        parameters["pairs"] = "pairs of ions within double and within triple events"
        return parameters

    def _decay_key(self) -> tuple | None:
        if self._dataset is None or self._decay_channels is None:
            return None
        return decay_result_key(self._dataset, self._dataset.peak_width.manual, self._decay_channels.channels)

    def _on_width_edited(self, rel_fwhm) -> None:
        """F entered in "Decay channels" (None: "Auto"): it is the dataset's, so it goes there."""
        if self._dataset is not None:
            self._dataset.peak_width.set_manual(rel_fwhm)

    def _on_peak_width_changed(self) -> None:
        """The dataset's F changed, here or in the multiplicity view's tile: show it, and count the
        channels again (now, or at the next showing) if the entered value is another one."""
        setting = self._dataset.peak_width
        self._decay_panel.show_width(setting.manual, setting.estimate)
        if setting.manual != self._seen_manual_width:
            self._seen_manual_width = setting.manual
            self._auto_recompute_decay()

    def _on_compute_requested(self) -> None:
        """The "Compute" button: count now (or show the result already counted for these settings)."""
        self._decay_counted = True
        self._recompute_decay()

    def _auto_recompute_decay(self) -> None:
        """FWHM/m or the species selection changed: count again by itself, but only after a count has
        run for this dataset (else the section waits for "Compute") and while the section is open."""
        if self._decay_counted:
            self._recompute_decay()
        else:
            self._show_decay_from_cache()

    def _show_decay_from_cache(self) -> None:
        """Opening the section (or a new dataset, or a change before any count) counts nothing: show
        the result already counted for the current settings, else say that "Compute" starts the
        count and drop a result that belongs to other settings."""
        if self._dataset is None or not self._decay_panel.is_expanded():
            return
        if self._decay_worker is not None and self._decay_worker.isRunning():
            return  # its own status is on show
        if self._decay_channels is None or not self._decay_channels.channels:
            self._decay_panel.clear()
            self._decay_panel.show_idle("No decay channel: the range file has no molecular ion that can split into two of its ions.")
            return
        cached = self._dataset.results.get(self._decay_key())
        if cached is not None:
            self._show_decay(cached)
            return
        self._decay_panel.clear()
        self._decay_panel.show_idle("Not counted for these settings: press Compute.")

    def refresh_decay_from_cache(self) -> None:
        """The multiplicity view's tile counted "Decay channels" and stored the result (its
        `decay_result_ready`, connected by the main window): an open section waiting for "Compute"
        shows it now; nothing is counted here."""
        self._show_decay_from_cache()

    def _recompute_decay(self, *_args) -> None:
        """Show the decay channels' excess for the current settings while the section is expanded:
        from the cache, from the computation running for them, or from a new one."""
        if self._dataset is None or not self._decay_panel.is_expanded():
            return
        if not self._shown_or_deferred("_recompute_decay"):
            return
        if self._decay_channels is None or not self._decay_channels.channels:
            self._decay_panel.clear()
            self._decay_panel.show_idle("No decay channel: the range file has no molecular ion that can split into two of its ions.")
            return
        key = self._decay_key()
        cached = self._dataset.results.get(key)
        if cached is not None:
            self._show_decay(cached)
            return
        if self._decay_worker is not None and self._decay_worker.isRunning():
            if self._decay_worker_key != key:
                self._decay_restart = True
                self._decay_worker.request_cancel()
            return
        if self._pairs is None:
            self._pairs = shared_pairs(self._dataset)
        estimate = self._dataset.peak_width.estimate
        self._decay_panel.show_computing()
        self._decay_worker_key = key
        self._decay_restart = False
        self._decay_worker = DecayChannelWorker(
            self._dataset, self._pairs, self._decay_channels.channels, self._dataset.peak_width.manual, estimate, key, self
        )
        self._decay_worker.finished_result.connect(self._on_decay_result)
        self._decay_worker.waiting.connect(self._decay_panel.show_waiting)
        self._decay_worker.failed.connect(self._on_decay_failed)
        self._decay_worker.cancelled.connect(self._on_decay_cancelled)
        self._decay_worker.finished.connect(self._on_decay_finished)
        self._decay_worker.start()

    def _on_decay_result(self, payload: tuple) -> None:
        key, estimate, result = payload
        if self._dataset is None:
            return
        # shown here and in the multiplicity tile; a new estimate only redraws, it computes nothing
        self._dataset.peak_width.set_estimate(estimate)
        if result is not None:
            self._dataset.results.put(key, result)
            self.decay_result_ready.emit()
        if key == self._decay_key():
            self._show_decay(result, getattr(self.sender(), "computed_on", self._dataset))

    def _on_decay_failed(self, message: str) -> None:
        # Nothing older stays on display under the error (issue #137).
        self._decay_panel.clear()
        self._decay_panel.show_error(message)

    def _show_decay(self, result, dataset=None) -> None:
        """Show a count (of `dataset`, by default the view's): from now on the tracks are drawn in
        their colors and, unless the marks were set by hand, only the channels with signal (issue #101)."""
        if result is not None:
            self._decay_counted = True
        self._decay_panel.show_result(result)
        result_shown(self._decay_panel, self._dataset if dataset is None else dataset)  # issue #137
        with_signal = self._channels_with_signal()
        if with_signal is not None and not self._decay_panel.marks_set_by_hand():
            self._decay_panel.show_only(with_signal, by_hand=False)
        self._update_decay_tracks()  # full colors instead of faint ones; numbers of channels with signal first

    def _on_decay_cancelled(self) -> None:
        if not self._decay_restart:
            self._decay_panel.show_idle("Cancelled.")

    def _on_decay_finished(self) -> None:
        if self._decay_restart:
            self._decay_restart = False
            self._recompute_decay()

    def _cancel_decay(self) -> None:
        if self._decay_worker is not None and self._decay_worker.isRunning():
            self._decay_restart = False
            self._decay_worker.request_cancel()
        if self._candidate_worker is not None and self._candidate_worker.isRunning():
            self._candidate_worker.request_cancel()
        if self._unranged_worker is not None and self._unranged_worker.isRunning():
            self._unranged_worker.request_cancel()
        self._exact_queue.clear()
        if self._exact_worker is not None and self._exact_worker.isRunning():
            self._exact_worker.request_cancel()

    def _highlight_channel(self, number) -> None:
        """Draw the track of channel `number` thicker (None: none), turning the tracks on."""
        self._highlighted_channel = number
        if number is not None and not self._tracks_checkbox.isChecked() and self._tracks_checkbox.isEnabled():
            self._tracks_checkbox.setChecked(True)  # redraws
            return
        self._update_decay_tracks()

    # --- candidate tracks: parent not in the range file (issue #26, part 2) ------------------------

    def _candidate_key(self, rel_fwhm: float) -> tuple:
        return ("decay_candidates", rel_fwhm, species_assignment_key(self._dataset.effective_ranges))

    def _start_candidate_search(self) -> None:
        """Search on the doubles with the peak width in force: entered, else the one of the channel
        result on display, else the estimate (made by the worker if there is none yet)."""
        if self._dataset is None or self._dataset.ranges is None:
            return
        result = self._decay_panel.result()
        estimate = self._dataset.peak_width.estimate
        rel_fwhm = self._dataset.peak_width.manual
        if rel_fwhm is None and result is not None:
            rel_fwhm = result.rel_fwhm
        if rel_fwhm is None and estimate is not None:
            rel_fwhm = estimate.value
        key = self._candidate_key(rel_fwhm)
        cached = self._dataset.results.get(key)
        if cached is not None:
            self._show_candidates(cached)
            return
        if self._candidate_worker is not None and self._candidate_worker.isRunning():
            return
        known = self._decay_channels.channels if self._decay_channels is not None else ()
        self._decay_panel.show_search_running()
        if self._pairs is None:
            self._pairs = shared_pairs(self._dataset)
        self._candidate_worker = CandidateSearchWorker(self._dataset, self._pairs, known, rel_fwhm, key, self)
        self._candidate_worker.finished_result.connect(self._on_candidates)
        self._candidate_worker.waiting.connect(self._decay_panel.show_search_waiting)
        self._candidate_worker.failed.connect(self._decay_panel.show_error)
        self._candidate_worker.cancelled.connect(self._on_candidates_cancelled)
        self._candidate_worker.start()

    def _on_candidates(self, payload: tuple) -> None:
        key, search = payload
        if self._dataset is None:
            return
        self._dataset.results.put(key, search)
        self._dataset.results.put(self._candidate_key(search.rel_fwhm), search)
        self._show_candidates(search)
        self._decay_panel.show_idle(self._decay_panel._status.text())

    def _show_candidates(self, search) -> None:
        self._decay_panel.show_candidates(search)
        self._update_decay_tracks()

    def _on_candidates_cancelled(self) -> None:
        self._decay_panel.show_search_idle("Cancelled.")
        self._decay_panel.show_idle()

    def _draw_candidates(self) -> None:
        search = self._decay_panel.search()
        shown = self._decay_panel.shown_candidates()
        if search is None or not shown or self._last_edges is None:
            return
        alpha = np.linspace(0.0, 1.0, TRACK_POINTS)
        neutral = self.neutral_track_style()
        for cand in search.candidates:
            if cand.channel.number not in shown:
                continue
            x, y = cand.channel.mean_track(alpha)
            item = _track_item(x, y, neutral.color, neutral.rim, TRACK_WIDTH, Qt.PenStyle.DashLine, self._plot.devicePixelRatioF())
            item._lime_candidate = cand
            annotate_export(item, name=f"candidate track ?{cand.channel.number} {cand.channel.label}")
            self._add_track(item)
            self._candidate_items.append(item)
            lx, ly = cand.channel.mean_track(TRACK_LABEL_ALPHA)
            label = _track_label(f"?{cand.channel.number}", neutral.color, neutral.rim)
            label.setPos(float(lx), float(ly))
            self._plot.addItem(label, ignoreBounds=True)
            label._lime_channel = cand.channel
            self._candidate_items.append(label)
            self._candidate_labels[cand.channel.number] = label
        self._show_candidate_labels()

    def _show_candidate_labels(self) -> None:
        """A candidate's number only while its track is hovered or its row selected."""
        wanted = set(self._hovered_candidates)
        if self._selected_candidate is not None:
            wanted.add(self._selected_candidate)
        for number, label in self._candidate_labels.items():
            label.setVisible(number in wanted)
        self._layout_track_labels()

    def _select_candidate(self, number) -> None:
        self._selected_candidate = number
        self._show_candidate_labels()

    def shown_candidate_labels(self) -> set[int]:
        """Numbers of the candidates whose number is drawn."""
        return {n for n, label in self._candidate_labels.items() if label.isVisible()}

    def _candidate_text(self, cand) -> str:
        search = self._decay_panel.search()
        x = cand.excess.track
        return (
            f"Candidate ?{cand.channel.number}: {cand.channel.equation}?\n"
            f"Parent not in the range file, m/n {cand.channel.parent.mass_to_charge:.1f} Da. Track excess "
            f"{x.value:+.0f} \u00b1 {x.error:.0f} pairs ({x.z:+.1f}\u03c3; null samples up to {search.null_z_max:.1f}\u03c3, "
            f"threshold {search.threshold:.1f}\u03c3), rated {cand.excess.rating}, "
            f"{'found' if cand.found else 'not found'}. A proposal, not an identification."
        )

    # --- stage B: tracks with an unranged fragment (issue #94) -------------------------------------

    def _reset_unranged(self, new_dataset: bool = False) -> None:
        """A new dataset or species selection: no hits on show, the elements of the ranges in use
        with their default checks; for a new dataset also the default m/n range. The defaults are
        read once per dataset, in a worker (`UnrangedDefaultsWorker`) started when the view is shown,
        and kept in its results."""
        self._exact_queue.clear()
        self._selected_structure = None
        section = self._unranged_section
        section.clear()
        dataset = self._dataset
        has_ranges = dataset is not None and dataset.ranges is not None
        section.set_ranges(dataset.effective_ranges if has_ranges else None)
        self._update_decay_tracks()  # the structures' tracks go with their list
        if not has_ranges:
            return
        cached = dataset.results.peek(defaults_key())
        if cached is not None:
            mass_range, shares = cached
            section.set_defaults(mass_range if new_dataset else None, shares)
            return
        section.show_determining()
        self._start_unranged_defaults()

    def _start_unranged_defaults(self) -> None:
        """Read the defaults of the dataset in a worker -- once the view is shown (issue #51)."""
        dataset = self._dataset
        if dataset is None or dataset.ranges is None or dataset.results.peek(defaults_key()) is not None:
            return
        if not self._shown_or_deferred("_start_unranged_defaults"):
            return
        worker = self._defaults_worker
        if worker is not None and worker.isRunning():
            if worker._dataset is dataset:
                return  # its result sets the defaults
            worker.request_cancel()
        worker = UnrangedDefaultsWorker(dataset, self)
        self._defaults_worker = worker
        worker.finished_result.connect(self._on_unranged_defaults)
        worker.failed.connect(self._on_unranged_defaults_failed)
        worker.start()

    def _on_unranged_defaults(self, payload: tuple) -> None:
        if not self._from_own_dataset():
            return
        self._dataset.results.put(defaults_key(), payload)
        mass_range, shares = payload
        self._unranged_section.set_defaults(mass_range, shares)

    def _on_unranged_defaults_failed(self, message: str) -> None:
        if not self._from_own_dataset():
            return
        self._unranged_section.set_defaults(None, {})
        self._unranged_section.show_idle(f"The defaults could not be read: {message}")

    def unranged_section(self) -> UnrangedTracksSection:
        return self._unranged_section

    def _width_in_force(self) -> float | None:
        """FWHM/m entered, else that of the channel result on display, else the estimate (None: the
        worker estimates it)."""
        setting = self._dataset.peak_width
        result = self._decay_panel.result()
        if setting.manual is not None:
            return setting.manual
        if result is not None:
            return result.rel_fwhm
        return setting.estimate.value if setting.estimate is not None else None

    @staticmethod
    def _is_running(worker) -> bool:
        return worker is not None and worker.isRunning()

    def _update_cancel_visible(self) -> None:
        workers = (self._decay_worker, self._candidate_worker, self._unranged_worker, self._exact_worker)
        self._decay_panel.set_cancel_visible(any(self._is_running(w) for w in workers))

    def _start_unranged_search(self) -> None:
        """The button of stage B: show the result already there for these settings, else search --
        after stage A, which the worker takes from the cache, waits for or runs first."""
        section = self._unranged_section
        if self._dataset is None or self._dataset.ranges is None or self._is_running(self._unranged_worker):
            return
        elements = section.elements()
        lower, upper = section.mass_range()
        if not elements:
            section.show_idle("Check at least one element to build formulas from.")
            return
        if not lower < upper:
            section.show_idle("The m/n range is empty: the lower bound must be below the upper one.")
            return
        results = self._dataset.results
        rel_fwhm = self._width_in_force()
        stage_a = maps = None
        if rel_fwhm is not None:
            cached = results.get(unranged_key(self._dataset, rel_fwhm, elements, (lower, upper)))
            if cached is not None:
                self._show_unranged(cached)
                return
            stage_a = results.get(self._candidate_key(float(rel_fwhm)))
            maps = results.get(maps_key(self._dataset, rel_fwhm, (lower, upper)))
        known = self._decay_channels.channels if self._decay_channels is not None else ()
        if self._pairs is None:
            self._pairs = shared_pairs(self._dataset)
        section.show_running("Starting…")
        worker = UnrangedTrackWorker(self._dataset, self._pairs, known, rel_fwhm, elements, (lower, upper), stage_a, maps, self)
        self._unranged_worker = worker
        worker.progress.connect(section.show_running)
        worker.stage_a_ready.connect(self._on_unranged_stage_a)
        worker.maps_ready.connect(self._on_unranged_maps)
        worker.finished_result.connect(self._on_unranged_result)
        worker.failed.connect(self._on_unranged_failed)
        worker.cancelled.connect(self._on_unranged_cancelled)
        worker.finished.connect(self._update_cancel_visible)
        worker.start()
        self._update_cancel_visible()

    def _from_own_dataset(self) -> bool:
        worker = self.sender()
        return self._dataset is not None and getattr(worker, "_dataset", None) is self._dataset

    def _on_unranged_stage_a(self, payload: tuple) -> None:
        """Stage A ran (or was waited for) as the first step of stage B: keep it and list it, as
        its own button would."""
        rel_fwhm, search = payload
        if not self._from_own_dataset():
            return
        self._dataset.results.put(self._candidate_key(rel_fwhm), search)
        if self._decay_panel.search() is not search and not self._is_running(self._candidate_worker):
            self._show_candidates(search)

    def _on_unranged_maps(self, payload: tuple) -> None:
        if self._from_own_dataset():
            self._dataset.results.put(*payload)

    def _on_unranged_result(self, payload: tuple) -> None:
        key, search = payload
        if not self._from_own_dataset():
            return
        self._dataset.results.put(key, search)
        self._show_unranged(search)

    def _show_unranged(self, search) -> None:
        exact = {}
        for hit in search.hits:
            for k, formula in enumerate(hit.formulas):
                counted = self._dataset.results.peek(exact_key(self._dataset, search.rel_fwhm, formula.channel))
                if counted is not None:
                    exact[(hit.number, k)] = counted[0]
        self._selected_structure = None
        self._unranged_section.show_search(search, exact)
        self._update_decay_tracks()

    def _on_unranged_failed(self, message: str) -> None:
        self._unranged_section.show_idle("Failed.")
        self._decay_panel.show_error(message)

    def _on_unranged_cancelled(self) -> None:
        self._unranged_section.show_idle("Cancelled.")

    def _request_exact_count(self, number: int, formula: int) -> None:
        """Count one formula of a structure exactly (on request only): from the cache, else in a
        worker, one at a time; further requests wait in line."""
        search = self._unranged_section.search()
        if search is None or self._dataset is None:
            return
        channel = search.hits[number - 1].formulas[formula].channel
        key = exact_key(self._dataset, search.rel_fwhm, channel)
        cached = self._dataset.results.get(key)
        if cached is not None:
            self._unranged_section.set_exact(number, formula, cached[0])
            return
        if self._is_running(self._exact_worker):
            if (number, formula) not in self._exact_queue and self._exact_worker.where != (number, formula):
                self._exact_queue.append((number, formula))
                self._unranged_section.set_exact_text(number, formula, "waiting…")
            return
        stage_a = self._dataset.results.get(self._candidate_key(float(search.rel_fwhm))) or self._decay_panel.search()
        if stage_a is None:
            self._unranged_section.set_exact_text(number, formula, "search again first")
            return
        known = self._decay_channels.channels if self._decay_channels is not None else ()
        competing = tuple(known) + tuple(c.channel for c in stage_a.found)
        self._unranged_section.set_exact_text(number, formula, "counting…")
        worker = ExactCountWorker(self._dataset, self._pairs, competing, channel, search.rel_fwhm, key, (number, formula), self)
        worker.search = search
        self._exact_worker = worker
        worker.finished_result.connect(self._on_exact_count)
        worker.failed.connect(self._on_exact_failed)
        worker.cancelled.connect(self._on_exact_cancelled)
        worker.finished.connect(self._on_exact_finished)
        worker.start()
        self._update_cancel_visible()

    def _on_exact_count(self, payload: tuple) -> None:
        key, number, formula, counted = payload
        if not self._from_own_dataset():
            return
        self._dataset.results.put(key, (counted,))
        if self._unranged_section.search() is self.sender().search:
            self._unranged_section.set_exact(number, formula, counted)

    def _exact_text_if_shown(self, text: str) -> None:
        worker = self.sender()
        if self._unranged_section.search() is getattr(worker, "search", None):
            self._unranged_section.set_exact_text(*worker.where, text)

    def _on_exact_failed(self, message: str) -> None:
        self._exact_text_if_shown("failed")
        self._decay_panel.show_error(message)

    def _on_exact_cancelled(self) -> None:
        self._exact_text_if_shown("cancelled")

    def _on_exact_finished(self) -> None:
        search = self._unranged_section.search()
        while self._exact_queue:
            number, formula = self._exact_queue.pop(0)
            if search is not None and number <= len(search.hits):
                self._request_exact_count(number, formula)
                break
        self._update_cancel_visible()

    def _draw_structures(self) -> None:
        """The first formula's track of every structure whose mark is on: dashed, numbered B1, B2, ..."""
        search = self._unranged_section.search()
        shown = self._unranged_section.shown_structures()
        if search is None or not shown or self._last_edges is None:
            return
        alpha = np.linspace(0.0, 1.0, TRACK_POINTS)
        neutral = self.neutral_track_style()
        for hit in search.hits:
            if hit.number not in shown:
                continue
            width = TRACK_HIGHLIGHT_WIDTH if hit.number == self._selected_structure else TRACK_WIDTH
            x, y = hit.channel.mean_track(alpha)
            item = _track_item(x, y, neutral.color, neutral.rim, width, Qt.PenStyle.DashLine, self._plot.devicePixelRatioF())
            item._lime_structure = hit
            annotate_export(item, name=f"structure B{hit.number}, first formula suggested: {hit.channel.label}")
            self._add_track(item)
            self._candidate_items.append(item)
            lx, ly = hit.channel.mean_track(TRACK_LABEL_ALPHA)
            label = _track_label(f"B{hit.number}", neutral.color, neutral.rim)
            label.setPos(float(lx), float(ly))
            self._plot.addItem(label, ignoreBounds=True)
            self._candidate_items.append(label)
            self._structure_labels[hit.number] = label

    def drawn_structures(self) -> set[int]:
        """Numbers of the structures whose track is drawn."""
        return set(self._structure_labels)

    def _select_structure(self, number) -> None:
        if number != self._selected_structure:
            self._selected_structure = number
            self._update_decay_tracks()

    def _structures_near(self, x: float, y: float, px: float, py: float) -> list:
        found = []
        for item in self._candidate_items:
            hit = getattr(item, "_lime_structure", None)
            if hit is None:
                continue
            d = float(np.min(np.hypot((item.xData - x) / px, (item.yData - y) / py)))
            if d <= TRACK_HOVER_PX:
                found.append((d, hit))
        return found

    def _structure_text(self, hit) -> str:
        search = self._unranged_section.search()
        n = len(hit.formulas)
        return (
            f"Structure B{hit.number}: apparent parent m/n {hit.parent_mn:.1f} Da, \u03bc = {hit.mu:.3f}, "
            f"{hit.z:.1f}\u03c3 (threshold {search.threshold:.1f}\u03c3), about {hit.pairs:.0f} pairs.\n"
            f"Drawn from the first of {n} formula{'s' if n != 1 else ''} that explain it: {hit.channel.equation}? "
            "A structure; the formulas are suggestions."
        )

    # --- the divider between plot and "Decay channels" -------------------------------------------

    def _on_decay_expanded(self, expanded: bool) -> None:
        if expanded:
            total = sum(self._splitter.sizes()) or 1000
            split = self._expanded_split
            if split is None:
                # First opening: the plot keeps the width it needs for its full height (it is square),
                # the section gets the rest -- unless that is less than it asks for.
                plot = self._plot.width() + DECAY_SPLITTER_HANDLE_PX if total > 1000 else 0
                if plot and total - plot >= PREFERRED_DECAY_WIDTH:
                    split = [plot, total - plot]
                else:
                    split = list(DEFAULT_EXPANDED_SPLIT)
            scale = total / sum(split)
            self._splitter.setSizes([round(split[0] * scale), round(split[1] * scale)])
            self._table_room.schedule()
        self._show_decay_from_cache()

    def _on_splitter_moved(self, *_args) -> None:
        if self._decay_panel.is_expanded():
            self._expanded_split = self._splitter.sizes()
            mark_user_split(self._splitter)

    def splitter_sizes(self) -> list[int]:
        """Heights of the plot and the section "Decay channels" (for tests and scripts)."""
        return self._splitter.sizes()

    def display_splits(self) -> str:
        """The plot / section split while the section is expanded, JSON; saved by the main window
        (`restore_display_splits`), empty until the section has been opened."""
        split = self._expanded_split
        if self._decay_panel.is_expanded() and was_laid_out(self._splitter) and is_user_split(self._splitter):
            split = self._splitter.sizes()
        return json.dumps({"expanded_widths": split}) if split else ""

    def restore_display_splits(self, text) -> None:
        """Take the split `display_splits` saved; two sizes above 0 and below a placeholder's, else
        nothing (see `_splitter_common`)."""
        try:
            stored = json.loads(text) if isinstance(text, str) and text else {}
        except ValueError:
            return
        sizes = stored.get("expanded_widths") if isinstance(stored, dict) else None
        if isinstance(sizes, list) and len(sizes) == 2 and all(isinstance(v, int) and 0 < v < PLACEHOLDER_SIZE for v in sizes):
            self._expanded_split = sizes
            mark_user_split(self._splitter)
            if self._decay_panel.is_expanded():
                self._on_decay_expanded(True)
