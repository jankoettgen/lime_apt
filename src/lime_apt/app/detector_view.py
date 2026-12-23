"""Detector analysis views: dead-time histogram and pair correlation g(r), each its own tab.

Runs `lime_apt.analysis.detector.dead_time_histogram` and `pair_correlation`
on a `QThread` (see "Code conventions" in CONTRIBUTING.md); this module only
calls those functions and `lime_apt.core.pairs.event_pairs`, and displays
the results with pyqtgraph, no analysis logic of its own.

Two independent, separately-tabbed views (`DeadTimeView`, `PairCorrelationView`
— `main_window.py` adds each as its own tab, both against the same dataset);
each holds the dataset's within-event pairs through `self._pairs`, but the
pairs themselves are cached once per dataset (`Dataset.pairs`, shared with the
Saxey view, issue #44) instead of once per view — 8 bytes per pair, not three
times that. Otherwise nothing changed from when each view was one half of a
single "Detector analysis" tab, stacked in a vertical splitter:

- **Dead-time histogram**: detector-plane distance vs. time-of-flight
  difference for same-event ion pairs, as a logarithmic-color-scale image —
  the same raw-counts display style as `saxey_view`'s "Raw counts" mode
  (viridis, logarithmic, labeled in counts; the color range is set by clicking or dragging on
  the color bar or in the "Color min/max" fields, in counts, and reset to
  the data's own range by double-clicking, see `ColorLevelsControl`, issue
  #32). Optionally restricted to a multiplicity range via
  `dead_time_histogram`'s `mult`/`multiplicity_range` arguments, so the
  dead-time signature's dependence on event size can be inspected directly. Both axes have
  `enableAutoSIPrefix(False)`, matching `mass_spectrum_view`/
  `pme_volume_view`, so ns don't get silently rescaled to kns. "Max ToF
  diff" narrows the ToF-difference axis fed into `dead_time_histogram` to
  `[0, limit]` — never `[-limit, limit]`, since the ToF difference is never
  negative (the unrestricted range already starts at 0) and a symmetric
  range would waste half the bins on the always-empty negative side.
  Defaults to `DEFAULT_TOF_LIMIT_NS`, the typical dead-time range, so the
  view opens already showing the range where the signature actually sits
  rather than the full, mostly-empty measurement range; "auto"
  (`TOF_LIMIT_SENTINEL`, same sentinel pattern as `Y_RANGE_SENTINEL` below)
  remains selectable and shows that full range instead — since the
  dead-time signature sits within a few ns while the full range spans
  thousands, narrowing it redistributes the same bin count over the
  narrower range and makes the signature visible. "Bins" sets the number
  of bins per axis
  (`DEFAULT_BINS_PER_AXIS`, shared between the distance and ToF-difference
  axes, as both were before this became adjustable). Both axes' `ViewBox`
  limits are floored at 0 (`xMin=0`, `yMin=0` in `_position_image`'s
  `setLimits` call, called after `setRange` as always), so neither can be
  panned into negative distance or negative ToF difference.

- **Pair correlation g(r)**, two modes (issue #34), picked in one combo box:

  1. *g(r), event mixing* (`pair_correlation`): the distance distribution of ion pairs
     within multiple events divided by an event-mixing control -- randomly chosen ions of
     each event paired with randomly chosen ions of another event of the same multiplicity within "Window". Shown as
     points with error bars (`pg.ErrorBarItem`, Poisson-propagated from both histograms)
     and a dashed guide line at `g == 1`. Events without a partner are excluded from both
     distributions; a line above the explanation reports how many events and pairs that
     was, whenever it is more than zero.
  2. *Multiples vs. successive singles* (`multiples_vs_successive_singles`): the same
     within-event distances next to those between directly successive single events at
     most "Maximum pulse gap N" pulses apart, both as area-1 densities on the same bins, with
     the pair counts in the legend. Needs the *raw* pslep (`EposData.pslep`), which the
     analysis function checks.

  The one parameter spin box is relabeled per mode and keeps each mode's own value, so
  switching back and forth does not reset what was typed.

  The bin edges passed to either analysis are not the dataset's exact
  pairwise distance range (computing that would mean hypot-ing every real
  pair just to find a maximum, duplicating work `pair_correlation` itself
  already does): `2 * max(hypot(det_x, det_y))` is a cheap, safe upper
  bound on any pairwise distance on the detector (triangle inequality via
  the origin), computed once from the whole per-ion array. This can leave a
  handful of empty trailing bins; it never clips real data.

  The multiplicity range ("Multiplicity: from ... to ...", issue #30; both modes)
  restricts the real pairs to events of those multiplicities, 2 up to the
  dataset's largest by default (`MultiplicityRangeControl.current` gives None
  then, so the result is the unrestricted one). The event-mixing window still counts
  all multiple events, the exclusion line refers to the selected events, and in
  mode 2 only the multiples curve is restricted; its legend names the range.
  The dead-time view has the same control (it replaced "Restrict to multiplicity").

  The y-axis (the g(r) values themselves) auto-fits the current data by
  default, same as before; `_y_min_spin`/`_y_max_spin` let either bound be
  pinned to an exact value instead — the field starts at its own `minimum`,
  shown as "auto" via `setSpecialValueText`, and any other value overrides
  that bound until reset. Changing either field only redraws (`_apply_ranges`,
  via each field's `valueChanged`, `setKeyboardTracking(False)` so a
  recompute-style commit-on-enter/blur/arrow-step applies, matching every
  other recompute-triggering spin box in this app even though this one
  doesn't itself trigger a recompute); it never touches the x-axis, so it
  doesn't disturb a zoom/pan the user has made there.

  Zooming follows `mass_spectrum_view` (issue #25), in both modes: rectangle
  zoom, Ctrl + wheel zoom (the wheel alone scrolls the view, `install_wheel_scrolling`), right-button pan, `ZoomAxisItem` on both axes, a
  "Reset zoom" button and double-click to reset. A mouse zoom or pan is
  remembered per axis (`_zoom_x`/`_zoom_y`, via `sigRangeChangedManually`),
  y in data units rather than log10, so it survives a recompute (bin width,
  window, N) and a log/linear switch; on the log axis a bound <= 0 falls
  back to the auto bound. A mouse zoom or pan of the y-axis sets both y fields
  back to "auto" (without a redraw, so the zoom stays), which keeps them from
  showing a value that no longer applies; editing a field afterwards takes y over
  again. A mode switch or a new dataset resets both the zoom and the
  fields to auto, since the y fields hold g in one mode and a density in
  the other. The "Reset zoom" button, the "Reset y-axis range to auto"
  entry in the plot's context menu and double-clicking the plot all do the
  same; double-clicking an axis resets only that axis. The mass spectrum
  itself resets its x-axis on every recompute; this view deliberately does
  not.

Mouse behavior matches the rest of the app throughout: rectangle zoom with
`ViewBox.RectMode` and the shared rubber-band color, a right-button drag
pans instead of pyqtgraph's default per-axis stretch, and a left-button
double-click resets the view — all via `_plot_common.py`, the same helpers
`mass_spectrum_view`/`saxey_view` use. Both plots additionally use
`ZoomAxisItem` on both axes, like `mass_spectrum_view`: dragging below the
x-axis or beside the y-axis zooms that one axis alone, and double-clicking
an axis resets just it — useful here since the interesting range, in both
distance and time-of-flight difference, sits near zero.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from lime_apt.analysis.detector import (
    DeadTimeHistogram,
    MultiplesVsSuccessiveSingles,
    PairCorrelation,
    dead_time_histogram,
    multiples_vs_successive_singles,
    pair_correlation,
)
from lime_apt.app._busy import BusyThread, CancellableBusyThread
from lime_apt.app._color_levels_common import (
    LINEAR,
    LOG_COUNTS,
    ColorLevelsControl,
    RangeColorBarItem,
    auto_range,
)
from lime_apt.app._compute_when_shown import ComputeWhenShownMixin
from lime_apt.app._error_common import ErrorBanner
from lime_apt.app._explanation_common import CollapsibleExplanation
from lime_apt.app._gl_volume_common import wrap_controls_row
from lime_apt.app._layout_metrics import page_layout
from lime_apt.app._multiplicity_range_common import MultiplicityRangeControl
from lime_apt.app._number_fields import DoubleSpinBox, SpinBox
from lime_apt.app._plot_common import (
    DecadeLabelZoomAxisItem,
    ZoomAxisItem,
    on_theme_changed,
    pan_with_right_drag,
    reset_on_double_click,
    restyle_axes,
    restyle_view,
    set_rubber_band_color,
    theme_color,
)
from lime_apt.app._plot_data import annotate_export
from lime_apt.app._plot_export import control_parameters, register_plot
from lime_apt.app._result_cache import CachedRunMixin, IdentityKey, LastResult
from lime_apt.app._shown_result import result_cleared, result_shown
from lime_apt.app._stale_hint import StaleResultHint
from lime_apt.app._view_settings import ViewSettings, spin_check
from lime_apt.app.load_worker import remember_pairs, shared_pairs
from lime_apt.core.number_format import format_number
from lime_apt.core.pairs import CONTROL_MIXES, Cancelled, event_pairs

# Default resolution of the dead-time image (both axes share one "Bins"
# field, since both were fixed at this same value before it became
# adjustable): fine enough to show the dead-time recovery curve's shape,
# coarse enough to stay fast on a dataset with many pairs.
DEFAULT_BINS_PER_AXIS = 150

# The ToF-difference-limit spin box's own `minimum`, doubling as the "auto"
# sentinel via `setSpecialValueText` — restricting to the full range is the
# same as not restricting at all, so this reuses the pattern below
# (`Y_RANGE_SENTINEL`) rather than needing a real numeric default that would
# have to be guessed per dataset. Still selectable, just no longer the
# spin box's own default value (see `DEFAULT_TOF_LIMIT_NS` below).
TOF_LIMIT_SENTINEL = -1.0

# Default upper bound for "Maximum ToF difference", so the view opens already showing
# the range the dead-time signature actually occupies rather than the full,
# mostly-empty measurement range "auto" would show.
DEFAULT_TOF_LIMIT_NS = 11.0

_PAIR_MODES = {
    "event_mixing": "g(r), event mixing",
    "successive_singles": "Multiples vs. successive singles",
}
DEFAULT_PAIR_MODE = "event_mixing"
# Pen width (px) of the two density curves of "multiples vs. successive singles".
_CURVE_WIDTH = 3

# Window for the event-mixing control, counted in multiple events. On a measured dataset of an
# alloy, 100 multiple events span about as many events in total (~860) as the previous
# random control's 1000-event window, and leave 0.16 % of the multiple events without a
# partner of their multiplicity (all of them m >= 4).
DEFAULT_WINDOW_MULTI_HIT = 100
# Only directly consecutive pulses (raw pslep == 1, see
# `lime_apt.analysis.detector.successive_single_pairs`).
DEFAULT_MAX_PULSE_GAP = 1
_PAIR_PARAMETER_LABELS = {
    "event_mixing": "Window:",
    "successive_singles": "Maximum pulse gap N:",
}
# The keys of that parameter in the export's [Parameters] (issue #139): fixed, not read from the label
# shown, so a new wording of the label does not rename the key. The spin box's suffix adds the unit.
_PAIR_PARAMETER_KEYS = {
    "event_mixing": "Window",
    "successive_singles": "Maximum pulse gap N",
}
_PAIR_PARAMETER_SUFFIXES = {
    "event_mixing": " multiple events",
    "successive_singles": " pulses",
}
_PAIR_PARAMETER_TOOLTIPS = {
    "event_mixing": (
        "The control partner of an event is another event of the same multiplicity from "
        "at most this many multiple events before or after it -- close enough in time "
        "that drift of the hit position over the measurement does not enter the control."
    ),
    "successive_singles": (
        "Two successive single events are compared only if the second follows at most "
        "this many pulses after the first; 1 means directly consecutive pulses."
    ),
}
# Fine enough to resolve structure within the first millimeter, where most same-event
# pairs lie (on a measured dataset of an alloy, most of them are closer than 2 mm).
DEFAULT_BIN_WIDTH_MM = 0.2

# Seed of the event-mixing control of g(r); part of its result's cache key.
CONTROL_SEED = 0

# The y-min/y-max spin boxes' own `minimum`, doubling as the "auto" sentinel
# via `setSpecialValueText` — a value no real g(r) bound would need (g(r) is
# never negative), so it can't be confused with a deliberately typed number.
Y_RANGE_SENTINEL = -1000.0


def _format_multiplicity_range(multiplicity_range: tuple[int, int]) -> str:
    low, high = multiplicity_range
    return str(low) if low == high else f"{low}\u2013{high}"


class DeadTimeWorker(BusyThread):
    """Computes a `DeadTimeHistogram` off the GUI thread.

    `pairs`, if given, is a precomputed `(i, j)` from `event_pairs` — passed
    back to the caller either way (unchanged if given, freshly computed
    otherwise) so it can be cached and reused across multiplicity-range
    changes without rerunning `event_pairs` on the whole dataset each time.
    """

    finished_result = Signal(object, object, object)  # result, i, j
    failed = Signal(str)

    def __init__(
        self,
        epos,
        multiplicity_range: tuple[int, int] | None,
        bins: int,
        tof_limit: float | None,
        pairs: tuple[np.ndarray, np.ndarray] | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._epos = epos
        self._multiplicity_range = multiplicity_range
        self._bins = bins
        self._tof_limit = tof_limit
        self._pairs = pairs

    def run(self) -> None:
        try:
            if self._pairs is not None:
                i, j = self._pairs
            else:
                i, j = event_pairs(self._epos.mult, self._epos.event)

            # ToF difference is never negative (the full, unrestricted range
            # already starts at 0). An explicit tof_limit therefore narrows
            # the axis to [0, tof_limit], not [-tof_limit, tof_limit] — a
            # symmetric range would waste half the bins on the always-empty
            # negative side, halving the actual resolution gained. The full
            # bin count is spread over [0, tof_limit] instead, raising
            # resolution around zero — where the dead-time signature
            # actually sits — instead of spanning the full, mostly-empty
            # range np.histogram2d would otherwise infer from the data.
            tof_bins = (
                np.linspace(0.0, self._tof_limit, self._bins + 1)
                if self._tof_limit is not None
                else self._bins
            )

            result = dead_time_histogram(
                self._epos.det_x,
                self._epos.det_y,
                self._epos.tof,
                i,
                j,
                distance_bins=self._bins,
                tof_bins=tof_bins,
                mult=self._epos.mult if self._multiplicity_range is not None else None,
                multiplicity_range=self._multiplicity_range,
            )
        except Exception as exc:  # noqa: BLE001 - reported to the GUI, not swallowed
            self.failed.emit(str(exc))
            return
        self.finished_result.emit(result, i, j)


@dataclass(frozen=True)
class PairCorrelationRequest:
    """Everything that determines one pair correlation result: the mode, its parameter (the
    window of the event-mixing control, or the largest pulse gap of successive singles), the bin
    width, the multiplicity range (`(lowest, highest)` or None for all) and, for the event-mixing
    control, its number of mixes and seed. `key` is its cache key (`_result_cache`): the y
    range, log axis, zoom and theme are not in it."""

    mode: str
    parameter: int
    bin_width: float
    multiplicity_range: tuple[int, int] | None
    mixes: int = CONTROL_MIXES
    seed: int = CONTROL_SEED

    @property
    def key(self) -> tuple:
        shared = ("pair_correlation", self.mode, self.parameter, self.bin_width, self.multiplicity_range)
        if self.mode == "successive_singles":
            return shared
        return shared + (self.mixes, self.seed)


def _max_detector_radius(det_x: np.ndarray, det_y: np.ndarray) -> float:
    """The largest distance of an ion from the detector center: half the largest distance two
    ions can have, the bound of the pair correlation's bin edges (module docstring)."""
    return float(np.max(np.hypot(det_x, det_y))) if det_x.size else 0.0


class PairCorrelationWorker(CancellableBusyThread):
    """Computes either pair-correlation mode off the GUI thread; see the module docstring for
    the bin-edges bound. The `PairCorrelationRequest` carries the mode, its parameter, the bin
    width and the multiplicity range.

    The bound depends on the dataset alone: it comes from `radius_cache`, the view's
    `LastResult`, when that holds it under `radius_key` (dataset and range file), and is
    computed and stored there otherwise (issue #68). Another bin width, mode, window or
    multiplicity range does not compute it again."""

    finished_result = Signal(object, object, object)  # result, i, j
    failed = Signal(str)

    def __init__(
        self,
        epos,
        request: PairCorrelationRequest,
        pairs: tuple[np.ndarray, np.ndarray] | None,
        parent=None,
        *,
        radius_cache: LastResult | None = None,
        radius_key=None,
    ) -> None:
        super().__init__(parent)
        self._epos = epos
        self._request = request
        self._pairs = pairs
        self._radius_cache = radius_cache
        self._radius_key = radius_key

    def run(self) -> None:
        request = self._request
        try:
            if self._pairs is not None:
                i, j = self._pairs
            else:
                i, j = event_pairs(self._epos.mult, self._epos.event)

            det_x = self._epos.det_x
            det_y = self._epos.det_y
            cache = self._radius_cache
            max_radius = cache.get(self._radius_key) if cache is not None else None
            if max_radius is None:
                max_radius = _max_detector_radius(det_x, det_y)
                if cache is not None:
                    cache.put(self._radius_key, max_radius)
            max_distance = max(2.0 * max_radius, request.bin_width)
            edges = np.arange(0.0, max_distance + request.bin_width, request.bin_width)

            if request.mode == "successive_singles":
                result = multiples_vs_successive_singles(
                    det_x, det_y, self._epos.event, self._epos.pslep, i, j, edges,
                    max_pulse_gap=request.parameter,
                    multiplicity_range=request.multiplicity_range,
                )
            else:
                result = pair_correlation(
                    det_x, det_y, self._epos.event, i, j, edges, window=request.parameter,
                    mixes=request.mixes, seed=request.seed,
                    multiplicity_range=request.multiplicity_range, cancel=self.cancel_event,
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


def _multiplicity_text(control: MultiplicityRangeControl) -> str:
    """The multiplicity range a `MultiplicityRangeControl` shows, for the export's parameters."""
    current = control.current()
    if current is None:
        return "all (2 to the largest of the dataset)"
    low, high = current
    return f"{low}" if low == high else f"{low} to {high}"


class DeadTimeView(ComputeWhenShownMixin, QWidget):
    """Dead-time histogram image for one dataset: optional multiplicity range, log color scale."""

    EXPORT_VIEW_TITLE = "Dead-time histogram"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._worker: DeadTimeWorker | None = None
        self._pairs: tuple[np.ndarray, np.ndarray] | None = None
        self._last_distance_edges: np.ndarray | None = None
        self._last_tof_edges: np.ndarray | None = None
        self._counts: np.ndarray | None = None  # the result on display, redrawn on a scale switch

        # Multiplicity range of the events the pairs come from, 2 to the dataset's largest
        # by default (no restriction); one multiplicity is from == to.
        self._multiplicity = MultiplicityRangeControl(self)
        self._multiplicity.changed.connect(self._recompute)

        self._tof_limit_spin = DoubleSpinBox()
        self._tof_limit_spin.setDecimals(2)
        self._tof_limit_spin.setRange(TOF_LIMIT_SENTINEL, 1_000_000.0)
        self._tof_limit_spin.setSingleStep(1.0)
        self._tof_limit_spin.setValue(DEFAULT_TOF_LIMIT_NS)
        self._tof_limit_spin.setSpecialValueText("auto (full range)")
        self._tof_limit_spin.setSuffix(" ns")
        self._tof_limit_spin.setToolTip(
            "Upper bound on the ToF difference entering the calculation (never negative). "
            f"Defaults to {DEFAULT_TOF_LIMIT_NS:g} ns, covering the typical dead-time range; "
            "'auto' shows the full measurement range instead. A smaller value excludes pairs "
            "beyond it and spreads the same number of bins over the remaining, narrower "
            "[0, limit] range — raising resolution around zero, where the dead-time signature "
            "actually sits."
        )
        self._tof_limit_spin.setKeyboardTracking(False)
        self._tof_limit_spin.valueChanged.connect(self._recompute)

        self._bins_spin = SpinBox()
        self._bins_spin.setRange(10, 2000)
        self._bins_spin.setValue(DEFAULT_BINS_PER_AXIS)
        self._bins_spin.setToolTip("Number of bins per axis of the dead-time image.")
        self._bins_spin.setKeyboardTracking(False)
        self._bins_spin.valueChanged.connect(self._recompute)

        self._log_color_checkbox = QCheckBox("Logarithmic color scale")
        self._log_color_checkbox.setChecked(True)
        self._log_color_checkbox.setToolTip(
            "On: colors follow the logarithm of the pair counts (bins without a pair are left "
            "empty). Off: colors are linear in the counts, from 1 to the same automatic upper end, "
            "and bins without a pair are still left empty. Only the display changes; nothing is "
            "recomputed."
        )
        self._log_color_checkbox.toggled.connect(self._on_log_color_toggled)

        self._reset_zoom_button = QPushButton("Reset zoom")
        self._reset_zoom_button.setToolTip("Or double-click the plot.")
        self._reset_zoom_button.clicked.connect(self._reset_zoom)

        # Remembered across sessions (`_view_settings`): the multiplicity range (restored once
        # the dataset has set its bounds), the ToF limit, the bins and the color scale kind. Not
        # the zoom or the color range.
        self._view_settings = ViewSettings(self)
        self._multiplicity.remember_in(self._view_settings)
        self._view_settings.add_control("max_tof_diff", self._tof_limit_spin)
        self._view_settings.add_control("bins", self._bins_spin)
        self._view_settings.add_control("log_color", self._log_color_checkbox)

        controls = QHBoxLayout()
        self._multiplicity.add_to(controls)
        controls.addWidget(QLabel("Maximum ToF difference:"))
        controls.addWidget(self._tof_limit_spin)
        controls.addWidget(QLabel("Bins:"))
        controls.addWidget(self._bins_spin)
        controls.addWidget(self._log_color_checkbox)
        controls.addWidget(self._reset_zoom_button)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        self._explanation_label = CollapsibleExplanation(
            "Same-event pairs by distance and ToF difference; dead time leaves a gap at small ToF "
            "difference.",
            "Pairs close in both distance and time reflect the detector's dead time: ions "
            "striking close together in space and time can be mis-recorded as one, or lost "
            "outright. Restrict the multiplicity range (one multiplicity: from = to) to see how "
            "the effect depends on event size. The color scale is logarithmic by default (bins without a "
            "pair stay empty); without \"Logarithmic color scale\" it is linear from 1 count to the same "
            "automatic upper end, so the many sparsely filled bins stay in the lowest colors; "
            "bins without a pair stay empty on both scales."
        )
        self._explanation_label.set_code_reference("Dead-time histogram")

        self._error_banner = ErrorBanner()

        # bottom/left get ZoomAxisItem instead of the plain default AxisItem
        # so dragging below/beside the plot zooms that one axis alone (see
        # _plot_common.py), matching mass_spectrum_view — particularly
        # useful here since the interesting range in both distance and
        # time-of-flight difference sits near zero.
        self._plot = pg.PlotWidget(axisItems={"bottom": ZoomAxisItem("bottom"), "left": ZoomAxisItem("left")})
        self._plot.setLabel("bottom", "Detector distance", units="mm")
        self._plot.setLabel("left", "ToF difference", units="ns")
        # Without this, pyqtgraph rescales the axes to km/kns on its own.
        self._plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._plot.getAxis("left").enableAutoSIPrefix(False)
        view_box = self._plot.getViewBox()
        view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(view_box)
        reset_on_double_click(view_box, self._reset_zoom)

        self._image = pg.ImageItem()
        self._plot.addItem(self._image)

        self._color_bar = RangeColorBarItem(colorMap="viridis", label="count (pairs)", colorMapMenu=False)
        self._color_bar.setImageItem(self._image, insert_in=self._plot.getPlotItem())
        # Click, drag, double-click and "Color min/max" fields in counts (issue #32).
        self._color_levels = ColorLevelsControl(self._color_bar, self)
        self._color_levels.add_to(controls)

        layout = page_layout(self)
        layout.addWidget(wrap_controls_row(controls))
        layout.addWidget(self._error_banner)
        layout.addWidget(self._explanation_label)
        layout.addWidget(self._plot)

        on_theme_changed(self._apply_theme)
        self._apply_theme()
        register_plot(self, self._plot, "Dead-time histogram")
        self._view_settings.restore()
        self._apply_color_scale()

    def plot_parameters(self) -> dict:
        """The settings that determine the plot (issue #27, `_plot_export`)."""
        parameters = {"Multiplicity": _multiplicity_text(self._multiplicity)}
        parameters.update(
            control_parameters(
                [
                    ("Maximum ToF difference", self._tof_limit_spin),
                    ("Bins", self._bins_spin),
                    ("Logarithmic color scale", self._log_color_checkbox),
                ]
            )
        )
        parameters["pairs"] = "all pairs of ions within each event of the multiplicities chosen"
        parameters["detector coordinates"] = "as recorded (no dithering)"
        return parameters

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        restyle_axes(self._color_bar)
        accent = theme_color("accent")
        set_rubber_band_color(self._plot.getViewBox(), accent)
        self._plot.getAxis("bottom").set_color(accent)
        self._plot.getAxis("left").set_color(accent)

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._pairs = shared_pairs(dataset)
        self._last_distance_edges = None
        self._last_tof_edges = None
        max_mult = int(np.max(dataset.epos.mult)) if dataset.epos.mult.size else 2
        self._multiplicity.set_largest_multiplicity(max_mult)
        self._view_settings.restore_deferred()
        self._color_levels.reset_to_auto()
        self._clear_result()
        self._recompute()

    def _clear_result(self) -> None:
        """Remove the histogram on display: nothing of another dataset, and nothing older under
        the banner of a failed computation (issue #137, `_shown_result`)."""
        result_cleared(self)
        self._counts = None
        self._image.clear()

    def _current_tof_limit(self) -> float | None:
        value = self._tof_limit_spin.value()
        return None if value <= self._tof_limit_spin.minimum() else value

    def _set_controls_enabled(self, enabled: bool) -> None:
        self._multiplicity.set_enabled(enabled)
        self._tof_limit_spin.setEnabled(enabled)
        self._bins_spin.setEnabled(enabled)

    def _on_worker_finished(self) -> None:
        # A bound method, not a lambda capturing `self`: the worker is the view's child, so a
        # lambda held by its signal would keep the view alive through Qt (see "Code conventions" in CONTRIBUTING.md).
        self._set_controls_enabled(True)

    def _recompute(self) -> None:
        if self._dataset is None or not self._shown_or_deferred("_recompute"):
            return
        if self._worker is not None and self._worker.isRunning():
            return

        if self._pairs is None:  # another view may have computed them since the dataset came
            self._pairs = shared_pairs(self._dataset)
        self._error_banner.clear()
        self._set_controls_enabled(False)
        self._worker = DeadTimeWorker(
            self._dataset.epos,
            self._multiplicity.current(),
            self._bins_spin.value(),
            self._current_tof_limit(),
            self._pairs,
            self,
        )
        self._worker.finished_result.connect(self._on_result)
        self._worker.failed.connect(self._on_failed)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.start()

    def _on_result(self, result: DeadTimeHistogram, i: np.ndarray, j: np.ndarray) -> None:
        if self._pairs is None:
            self._pairs = remember_pairs(self._dataset, (i, j))

        result_shown(self)
        self._counts = result.counts.astype(np.float64)
        self._show_counts()
        self._position_image(result.distance_edges, result.tof_edges)

    def _show_counts(self) -> None:
        """Draw the counts on display on the chosen scale (no recomputation)."""
        counts = self._counts
        if counts is None:
            return
        occupied = np.where(counts > 0, counts, np.nan)  # a bin without a pair is not drawn
        if self._log_color_checkbox.isChecked():
            shown = np.log10(occupied)
            lo, hi = auto_range(shown)
        else:
            # The log scale's automatic upper end, in counts; the lower end is the smallest
            # count an occupied bin can have, so a switch changes the scale and not the range.
            shown = occupied
            # Counts are whole numbers, so rounding undoes the log10 and 10**x exactly.
            lo, hi = 1.0, float(round(10.0 ** auto_range(np.log10(occupied))[1]))
        self._image.setImage(shown, autoLevels=False)
        self._color_levels.set_auto_levels(lo, hi)

    def _apply_color_scale(self) -> None:
        if self._log_color_checkbox.isChecked():
            self._color_levels.set_scale(LOG_COUNTS)
        else:
            self._color_levels.set_scale(LINEAR, decimals=0)
        self._show_counts()

    def _on_log_color_toggled(self, _checked: bool) -> None:
        self._apply_color_scale()

    def _on_failed(self, message: str) -> None:
        self._clear_result()
        self._error_banner.show_error("Failed to compute dead-time histogram", message)

    def _position_image(self, distance_edges: np.ndarray, tof_edges: np.ndarray) -> None:
        self._last_distance_edges = distance_edges
        self._last_tof_edges = tof_edges
        x_lo, x_hi = float(distance_edges[0]), float(distance_edges[-1])
        y_lo, y_hi = float(tof_edges[0]), float(tof_edges[-1])
        self._image.setRect(x_lo, y_lo, x_hi - x_lo, y_hi - y_lo)
        self._set_view_range(x_lo, x_hi, y_lo, y_hi)
        # Floored at 0, not x_lo/y_lo, so panning can never reach negative
        # distance or negative ToF difference even if a future data quirk
        # made the edges themselves start below 0. _set_view_range (i.e.
        # setRange) is called above, before setLimits here.
        self._plot.getViewBox().setLimits(xMin=0.0, xMax=x_hi, yMin=0.0, yMax=y_hi)

    def _set_view_range(self, x_lo: float, x_hi: float, y_lo: float, y_hi: float) -> None:
        self._plot.getViewBox().setRange(xRange=(x_lo, x_hi), yRange=(y_lo, y_hi), padding=0.02)

    def _reset_zoom(self) -> None:
        if self._last_distance_edges is None or self._last_tof_edges is None:
            return
        self._set_view_range(
            float(self._last_distance_edges[0]), float(self._last_distance_edges[-1]),
            float(self._last_tof_edges[0]), float(self._last_tof_edges[-1]),
        )


class PairCorrelationView(ComputeWhenShownMixin, CachedRunMixin, QWidget):
    """Pair correlation for one dataset, in two modes (see the module docstring): g(r) against
    an event-mixing control, or multiple-event distances next to successive single-event distances."""

    EXPORT_VIEW_TITLE = "Pair correlation g(r)"

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)

        self._dataset = None
        self._init_cached_run()
        self._pairs: tuple[np.ndarray, np.ndarray] | None = None
        # The detector radius of the dataset (issue #68, `PairCorrelationWorker`): computed once,
        # not for every setting.
        self._radius_cache = LastResult()
        self._last_result: PairCorrelation | MultiplesVsSuccessiveSingles | None = None
        # Each mode keeps its own parameter value across mode switches.
        self._parameter_values = {
            "event_mixing": DEFAULT_WINDOW_MULTI_HIT,
            "successive_singles": DEFAULT_MAX_PULSE_GAP,
        }
        # The range last set by a mouse zoom/pan, per axis, or None for auto. y is kept in
        # data units (g or 1/mm), never log10, so it survives a log/linear switch.
        self._zoom_x: tuple[float, float] | None = None
        self._zoom_y: tuple[float, float] | None = None

        self._mode_combo = QComboBox()
        for key, label in _PAIR_MODES.items():
            self._mode_combo.addItem(label, userData=key)
        self._mode_combo.setToolTip(
            "g(r), event mixing: distances within one multiple event relative to ions of "
            "other, nearby events of the same multiplicity. Multiples vs. successive singles: "
            "the same distances next to those between successive single events."
        )
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        # The mode of the result on display, which -- not the mode field, which shows the chosen
        # setting -- decides how the plot is presented (curves, axis label, legend, explanation,
        # exclusion line). It changes with the result of the other mode.
        self._display_mode = self._current_mode()

        self._parameter_label = QLabel()
        self._parameter_spin = SpinBox()
        self._parameter_spin.setRange(1, 1_000_000)
        self._parameter_spin.setKeyboardTracking(False)
        self._parameter_spin.valueChanged.connect(self._on_parameter_changed)

        # Multiplicity range of the events the real pairs come from. Defaults to the full range
        # of the dataset (2 to its largest multiplicity), which gives exactly the unrestricted
        # result; `set_dataset` sets the bounds. Shared by both modes.
        self._multiplicity = MultiplicityRangeControl(self)
        self._multiplicity.changed.connect(self._recompute)

        self._bin_width_spin = DoubleSpinBox()
        self._bin_width_spin.setDecimals(2)
        self._bin_width_spin.setRange(0.01, 20.0)
        self._bin_width_spin.setSingleStep(0.1)
        self._bin_width_spin.setValue(DEFAULT_BIN_WIDTH_MM)
        self._bin_width_spin.setSuffix(" mm")
        self._bin_width_spin.setKeyboardTracking(False)
        self._bin_width_spin.valueChanged.connect(self._recompute)

        self._y_min_spin = DoubleSpinBox()
        self._y_min_spin.setDecimals(3)
        self._y_min_spin.setRange(Y_RANGE_SENTINEL, 1000.0)
        self._y_min_spin.setSingleStep(0.1)
        self._y_min_spin.setValue(Y_RANGE_SENTINEL)
        self._y_min_spin.setSpecialValueText("auto")
        self._y_min_spin.setToolTip(
            "Lower bound of the visible y range. 'auto' (the default) fits it to the "
            "currently displayed data; any other value pins it exactly. Zooming with the "
            "mouse sets both fields back to 'auto'."
        )
        self._y_min_spin.setKeyboardTracking(False)
        self._y_min_spin.valueChanged.connect(self._on_y_range_changed)

        self._y_max_spin = DoubleSpinBox()
        self._y_max_spin.setDecimals(3)
        self._y_max_spin.setRange(Y_RANGE_SENTINEL, 1000.0)
        self._y_max_spin.setSingleStep(0.1)
        self._y_max_spin.setValue(Y_RANGE_SENTINEL)
        self._y_max_spin.setSpecialValueText("auto")
        self._y_max_spin.setToolTip(
            "Upper bound of the visible y range. 'auto' (the default) fits it to the "
            "currently displayed data; any other value pins it exactly. Zooming with the "
            "mouse sets both fields back to 'auto'."
        )
        self._y_max_spin.setKeyboardTracking(False)
        self._y_max_spin.valueChanged.connect(self._on_y_range_changed)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Mode:"))
        controls.addWidget(self._mode_combo)
        controls.addWidget(self._parameter_label)
        controls.addWidget(self._parameter_spin)
        self._multiplicity.add_to(controls)
        controls.addWidget(QLabel("Bin width:"))
        controls.addWidget(self._bin_width_spin)
        # Both modes, on by default: g(r) spans orders of magnitude between the excess at
        # small r and the values below 1 at large r (both distributions are normalized to
        # their total pair count), and so do the densities of mode 2.
        self._log_checkbox = QCheckBox("Logarithmic y-axis")
        self._log_checkbox.setChecked(True)
        self._log_checkbox.setToolTip(
            "Show the y-axis logarithmically, so values that differ by orders of magnitude -- "
            "the large excess at small distances and the small values at large distances -- "
            "are both visible. Zero values cannot be shown on a logarithmic axis: g = 0 points "
            "and empty density bins are left out, and an error bar reaching 0 or below runs to "
            "the bottom of the axis."
        )
        self._log_checkbox.toggled.connect(self._on_log_toggled)

        controls.addWidget(QLabel("y-axis:"))
        controls.addWidget(self._y_min_spin)
        controls.addWidget(QLabel("to"))
        controls.addWidget(self._y_max_spin)
        controls.addWidget(self._log_checkbox)
        self._reset_zoom_button = QPushButton("Reset zoom")
        self._reset_zoom_button.setToolTip(
            "Or double-click the plot. Also sets both y-axis fields back to auto."
        )
        self._reset_zoom_button.clicked.connect(self._reset_view)
        controls.addWidget(self._reset_zoom_button)

        # Remembered across sessions (`_view_settings`): mode, the parameter of each mode, the
        # multiplicity range (restored once the dataset has set its bounds), bin width and
        # logarithmic axis. Not the y-axis range or the zoom.
        self._view_settings = ViewSettings(self)
        self._view_settings.add_control("mode", self._mode_combo)
        for key, mode in (("window_multiple_events", "event_mixing"), ("max_pulse_gap", "successive_singles")):
            self._remember_parameter(key, mode)
        self._multiplicity.remember_in(self._view_settings)
        self._view_settings.add_control("bin_width", self._bin_width_spin)
        self._view_settings.add_control("log_y", self._log_checkbox)
        controls.addWidget(self._view_settings.reset_button())
        controls.addStretch()

        # Shown only when event mixing had to leave events out (see _on_result).
        self._exclusion_label = QLabel()
        self._exclusion_label.setWordWrap(True)
        self._exclusion_label.setVisible(False)

        self._explanation_label = CollapsibleExplanation()
        self._explanation_label.set_code_reference("Pair correlation g(r)")

        self._error_banner = ErrorBanner()
        self._stale_hint = StaleResultHint(self)
        self._stale_hint.cancel_requested.connect(self.cancel_running)

        # bottom/left get ZoomAxisItem, like mass_spectrum_view: dragging below/beside the plot
        # zooms that one axis alone, double-clicking an axis resets just it.
        self._plot = pg.PlotWidget(
            axisItems={
                "bottom": ZoomAxisItem("bottom", on_reset=self._reset_x),
                # on a log scale numbers at the powers of ten only, like the mass spectrum (issue #128)
                "left": DecadeLabelZoomAxisItem("left", on_reset=self._reset_y),
            }
        )
        self._plot.setLabel("bottom", "Detector distance", units="mm")
        # No SI prefix of pyqtgraph's choosing: the densities of mode 2 (mostly below 1/mm) were drawn
        # a thousand times larger, labeled "m1/mm" (issue #118).
        self._plot.getAxis("bottom").enableAutoSIPrefix(False)
        self._plot.getAxis("left").enableAutoSIPrefix(False)
        self._plot.setToolTip(
            "Drag a rectangle or Ctrl + mouse wheel to zoom (the wheel alone scrolls the view), drag with the right button to pan, drag below "
            "or beside an axis to zoom that axis alone. The zoom is kept when the plot is "
            "recomputed and reset when the mode changes. Double-click to reset the view, "
            "including the y-axis range fields to auto; double-click an axis to reset only it."
        )
        view_box = self._plot.getViewBox()
        view_box.setMouseMode(pg.ViewBox.RectMode)
        pan_with_right_drag(view_box)
        reset_on_double_click(view_box, self._reset_view)
        view_box.sigRangeChangedManually.connect(self._on_range_changed_manually)
        reset_y_action = view_box.menu.addAction("Reset y-axis range to auto")
        reset_y_action.triggered.connect(self._reset_view)
        view_box.setLimits(xMin=0.0)

        # Mode 1: g(r) points, error bars, guide line at 1.
        self._guide_line = pg.InfiniteLine(pos=1.0, angle=0, movable=False)
        self._plot.addItem(self._guide_line)
        self._curve = self._plot.plot([], [], pen=None, symbol="o", symbolSize=6)
        self._error_bars = pg.ErrorBarItem(x=np.array([]), y=np.array([]), beam=0.0)
        self._plot.addItem(self._error_bars)
        # Mode 2: two density curves with a legend. The two legend entries are created once
        # here and only relabeled per result (`_on_result`), rather than cleared and
        # re-added on every recompute.
        self._legend = self._plot.addLegend(offset=(-10, 10))
        # Never hand these step curves a non-finite value, also not after pyqtgraph's own log
        # transform (log10(0) = -inf): see `_draw_result`. Hence placeholder
        # y = 1, not 0.
        self._multiple_curve = self._plot.plot(
            [0.0, 1.0], [1.0], stepMode="center", name="Within multiple events"
        )
        self._single_curve = self._plot.plot(
            [0.0, 1.0], [1.0], stepMode="center", name="Successive single hits"
        )

        layout = page_layout(self)
        layout.addWidget(wrap_controls_row(controls))
        layout.addWidget(self._error_banner)
        layout.addWidget(self._exclusion_label)
        layout.addWidget(self._explanation_label)
        layout.addWidget(self._plot)

        self._update_parameter_control()
        self._apply_display_mode()
        on_theme_changed(self._apply_theme)
        self._apply_theme()
        register_plot(self, self._plot, "Pair correlation")
        self._view_settings.restore()

    def _remember_parameter(self, key: str, mode: str) -> None:
        """Remember the parameter of `mode` (each mode keeps its own value)."""
        check = spin_check(self._parameter_spin)
        self._view_settings.add_value(
            key,
            lambda: self._parameter_values[mode],
            lambda value: self._set_parameter_value(mode, value),
            check,
            [self._parameter_spin.valueChanged],
            controls=[self._parameter_spin],
        )

    def _set_parameter_value(self, mode: str, value: int) -> None:
        self._parameter_values[mode] = value
        if mode == self._current_mode():
            self._update_parameter_control()
            self._recompute()

    def plot_parameters(self) -> dict:
        """The settings that determine the plot (issue #27, `_plot_export`)."""
        mode = self._mode_combo.currentData()
        parameters = control_parameters([
            ("Mode", self._mode_combo),
            (_PAIR_PARAMETER_KEYS[self._current_mode()], self._parameter_spin),
            ("Bin width", self._bin_width_spin),
        ])
        parameters["Multiplicity"] = _multiplicity_text(self._multiplicity)
        unit = " [1/mm]" if mode == "successive_singles" else ""  # g(r) has none, the densities 1/mm
        parameters.update(control_parameters([
            (f"y-axis from{unit}", self._y_min_spin),
            (f"y-axis to{unit}", self._y_max_spin),
            ("Logarithmic y-axis", self._log_checkbox),
        ]))
        if mode == "event_mixing":
            parameters["control"] = "event mixing with events of the same multiplicity"
            parameters["control mixes"] = CONTROL_MIXES
            parameters["control seed"] = CONTROL_SEED
        parameters["detector coordinates"] = "as recorded (no dithering)"
        return parameters

    def _apply_theme(self, *_args) -> None:
        restyle_view(self._plot)
        marker_color = theme_color("accent")
        set_rubber_band_color(self._plot.getViewBox(), marker_color)
        self._plot.getAxis("bottom").set_color(marker_color)
        self._plot.getAxis("left").set_color(marker_color)
        self._curve.setSymbolBrush(marker_color)
        self._curve.setSymbolPen(marker_color)
        self._error_bars.setData(pen=pg.mkPen(marker_color))
        self._guide_line.setPen(pg.mkPen(theme_color("guide_line"), width=1, style=Qt.PenStyle.DashLine))
        self._multiple_curve.setPen(pg.mkPen(theme_color("curve_multiple"), width=_CURVE_WIDTH))
        self._single_curve.setPen(
            pg.mkPen(theme_color("curve_successive"), width=_CURVE_WIDTH, style=Qt.PenStyle.DashLine)
        )
        self._legend.setLabelTextColor(theme_color("foreground"))
        # `setLabelTextColor` only stores the color; a label draws its text in the color it had
        # when the text was last set, so without this the legend keeps the old theme's gray after
        # a switch, until the next result relabels it.
        for _sample, label in self._legend.items:
            label.setText(label.text)

    def set_dataset(self, dataset) -> None:
        self._dataset = dataset
        self._forget_requests()
        self._pairs = shared_pairs(dataset)
        self._radius_cache.clear()
        # Back to the state of a view without a result: nothing of another dataset stays on show.
        self._last_result = None
        self._clear_zoom()
        self._display_mode = self._current_mode()
        self._apply_display_mode()
        max_mult = max(int(np.max(dataset.epos.mult)) if dataset.epos.mult.size else 2, 2)
        self._multiplicity.set_largest_multiplicity(max_mult)
        self._view_settings.restore_deferred()
        self._recompute()

    def _current_mode(self) -> str:
        return self._mode_combo.currentData() or DEFAULT_PAIR_MODE

    def _update_parameter_control(self) -> None:
        """Relabel the parameter and restore its value for the chosen mode."""
        mode = self._current_mode()
        self._parameter_label.setText(_PAIR_PARAMETER_LABELS[mode])
        self._parameter_spin.setToolTip(_PAIR_PARAMETER_TOOLTIPS[mode])
        self._parameter_spin.blockSignals(True)
        self._parameter_spin.setSuffix(_PAIR_PARAMETER_SUFFIXES[mode])
        self._parameter_spin.setValue(self._parameter_values[mode])
        self._parameter_spin.blockSignals(False)

    def _apply_display_mode(self) -> None:
        """Show the plot items, axis label and explanation of the mode on display
        (`_display_mode`), not necessarily the chosen one."""
        is_g = self._display_mode == "event_mixing"
        for item in (self._curve, self._error_bars, self._guide_line):
            item.setVisible(is_g)
        for item in (self._multiple_curve, self._single_curve, self._legend):
            item.setVisible(not is_g)
        self._plot.setLabel("left", "g(r)" if is_g else "Probability density", units=None if is_g else "1/mm")
        if not is_g:
            self._exclusion_label.setVisible(False)
        self._apply_log_mode()
        self._update_explanation()

    def _log_active(self) -> bool:
        return self._log_checkbox.isChecked()

    def _apply_log_mode(self) -> None:
        """Switch the y-axis between linear and logarithmic and redraw the current result.

        `PlotItem.setLogMode` transforms the g(r) points itself, but not the `ErrorBarItem` or
        the guide line: those are placed in view coordinates, so in log mode `_draw_result`
        hands the error bars log10 coordinates and the guide line sits at log10(1) = 0.
        """
        log = self._log_active()
        self._plot.setLogMode(y=log)
        self._guide_line.setValue(0.0 if log else 1.0)
        self._draw_result()

    def _on_log_toggled(self, _checked: bool) -> None:
        self._apply_log_mode()
        self._apply_ranges()

    def _on_mode_changed(self) -> None:
        # Only the chosen setting changes here. The plot keeps the result on display, with its
        # own curves, axis label and legend, until the result of this mode is shown
        # (`_show_result`) -- unless there is none yet: then the empty plot is the chosen mode's.
        self._update_parameter_control()
        if self._shown is None:
            self._switch_display_mode(self._current_mode())
        self._recompute()

    def _switch_display_mode(self, mode: str) -> None:
        # The y fields hold g in one mode and a density in the other, so neither they nor a
        # zoom carry over.
        self._display_mode = mode
        self._last_result = None
        self._clear_zoom()
        self._apply_display_mode()

    def _on_parameter_changed(self, value: int) -> None:
        self._parameter_values[self._current_mode()] = value
        self._recompute()

    def _update_explanation(self) -> None:
        if self._display_mode == "successive_singles":
            self._explanation_label.set_text(
                "Distances within multiple events compared with distances between successive "
                "single events.",
                "The first curve shows the distances between all ion pairs of the same "
                "multiple event. The second shows the distance between a single event and "
                "the next event, if that event is also a single hit and follows at most N "
                "pulses later. Both curves are normalized to area 1, so their shapes can be "
                "compared directly.\n\n"
                "If successive single hits already land close to each other, evaporation "
                "proceeds locally from site to site, and closeness within multiple events "
                "alone is no evidence of correlation. At the smallest distances, pairs within "
                "multiple events can be rarer than successive single hits. That is not "
                "necessarily the detector's dead time: on a metallic alloy dataset the deficit "
                "lies at time-of-flight differences where the dead time does not act, and comes "
                "mostly from the origin of the ions. "
                "The dead-time histogram shows whether close pairs are lost in this dataset.\n\n"
                "The multiplicity range restricts only the first curve to multiple events of "
                "those multiplicities; the successive single hits are not affected. A pulse gap "
                "of 1 is read as the next pulse; where an acquisition writes one burst as two "
                "events, such a pair is one burst (Multiplicity statistics, \"Events split across "
                "pulses\", shows per multiplicity whether this dataset has that).",
            )
        else:
            self._explanation_label.set_text(
                "Pair correlation g(r): distances between ions of the same multiple event, "
                "relative to ions of different multiple events.",
                "g(r) divides the distance distribution of ion pairs within the same multiple "
                "event by a control distribution. For the control, a randomly chosen ion of each "
                "event is paired with a randomly chosen ion of another event of the same "
                "multiplicity that occurred shortly before or after (within the window, counted "
                "in multiple events). Both "
                "distributions are normalized to their number of pairs; distances are measured "
                "on the detector plane. Events without a partner of the same multiplicity "
                "within the window are excluded from both distributions.\n\n"
                "g = 1 (dashed line) means the ions of one event are arranged no differently "
                "from ions of neighboring, unrelated events. A dip of g at the smallest "
                "distances can come from the detector's dead time, which prevents registering "
                "two ions that arrive close together, or from the origin of the ions: ions from "
                "neighboring sites of the specimen arrive a certain distance apart, which leaves "
                "fewer pairs at the very smallest distances without any loss in the detector. On "
                "a metallic alloy dataset the dip at the smallest distances is mostly the latter. "
                "The dead-time histogram tells the two apart: dead "
                "time only removes pairs that also arrive close together in time. g > 1 indicates that ions of the same "
                "event preferentially arrive close to each other, for example through correlated "
                "evaporation or molecular dissociation. A repulsion of the ions in flight, which "
                "would push them apart, was demonstrable only for the two fragments of a molecular "
                "ion that dissociated in flight, not for ions that evaporated together (at most "
                "a small fraction of a millimeter). Because both distributions are "
                "normalized to their total number of pairs, a strong excess at small distances "
                "pushes g below 1 at large distances; the logarithmic scale shows both.\n\n"
                "Error bars show the statistical uncertainty from the counts in both "
                "distributions.\n\n"
                "The multiplicity range restricts the real pairs and their controls to events "
                "of those multiplicities; the window still counts all multiple events.",
            )

    def _recompute(self) -> None:
        """Show the result for the current settings: from the cache, from the computation
        already running for them, or from a new one (`CachedRunMixin._request`). The controls
        stay usable while a computation runs."""
        if self._dataset is None or not self._shown_or_deferred("_recompute"):
            return

        if self._pairs is None:  # another view may have computed them since the dataset came
            self._pairs = shared_pairs(self._dataset)
        request = PairCorrelationRequest(
            self._current_mode(),
            self._parameter_spin.value(),
            self._bin_width_spin.value(),
            self._multiplicity.current(),
        )
        self._error_banner.clear()
        epos = self._dataset.epos
        radius_key = (IdentityKey(self._dataset), IdentityKey(self._dataset.ranges))
        self._request(request.key, lambda: PairCorrelationWorker(
            epos, request, self._pairs, self, radius_cache=self._radius_cache, radius_key=radius_key))  # fmt: skip

    def _restore_controls(self, key: tuple) -> None:
        """Set mode, parameter, bin width and multiplicity range back to those of `key`, without
        recomputing."""
        _, mode, parameter, bin_width, multiplicity_range = key[:5]
        for widget in (self._mode_combo, self._bin_width_spin):
            widget.blockSignals(True)
        self._mode_combo.setCurrentIndex(self._mode_combo.findData(mode))
        self._bin_width_spin.setValue(bin_width)
        for widget in (self._mode_combo, self._bin_width_spin):
            widget.blockSignals(False)
        self._parameter_values[mode] = parameter
        self._update_parameter_control()
        self._multiplicity.set_current(multiplicity_range)
        self._view_settings.save()  # remember what is shown again, not the cancelled choice
        self._error_banner.clear()

    def _cache_form(self, key: tuple, result):
        return result

    def _show_result(self, key: tuple, result) -> None:
        mode = "event_mixing" if isinstance(result, PairCorrelation) else "successive_singles"
        if mode != self._display_mode:
            self._switch_display_mode(mode)
        self._last_result = result
        self._draw_result()
        self._apply_ranges()

    def _clear_result(self, _key: tuple | None = None) -> None:
        """Remove the result on display before a failure is reported (`CachedRunMixin`, issue #137)."""
        self._last_result = None
        self._draw_result()

    @staticmethod
    def _log_floor(result: PairCorrelation) -> float:
        """Lowest value (in g units) the log axis shows: half the smallest positive value among
        the shown points and their lower error-bar ends. Always below every shown point, so no
        point falls under the axis and no error bar gets a negative length."""
        g, err = result.g, result.g_err
        ok = np.isfinite(g) & (g > 0)
        if not np.any(ok):
            return 0.01
        low = g[ok] - np.nan_to_num(err[ok])
        candidates = np.concatenate([g[ok], low[low > 0]])
        return 0.5 * float(np.min(candidates))

    @staticmethod
    def _density_floor(result: MultiplesVsSuccessiveSingles) -> float:
        """Log-axis floor for mode 2: half the smallest positive density of either curve, the
        same for both. Empty bins are drawn at this value instead of 0/NaN (see `_draw_result`)
        and the axis starts here."""
        densities = np.concatenate([result.multiple_density, result.single_density])
        positive = densities[np.isfinite(densities) & (densities > 0)]
        return 0.5 * float(np.min(positive)) if positive.size else 1e-6

    def _reset_plot_items(self) -> None:
        """Safe placeholder data for every plot item: finite, positive, no stale values that a
        later switch to the log axis would turn into -inf."""
        self._curve.setData([], [])
        self._error_bars.setData(x=np.array([]), y=np.array([]), top=np.array([]), bottom=np.array([]))
        self._multiple_curve.setData([0.0, 1.0], [1.0])
        self._single_curve.setData([0.0, 1.0], [1.0])

    def _draw_result(self) -> None:
        """Draw `_last_result` for the current mode and axis.

        No NaN, inf or negative value ever reaches pyqtgraph here: building the path of a
        stepMode curve from non-finite values corrupted the C++ heap (the full test suite then
        crashed later, in unrelated tests). g(r) points are only the finite
        (and, on the log axis, positive) bins; error-bar lengths are finite and >= 0; mode 2's
        empty bins are drawn at `_density_floor` on the log axis.
        """
        result = self._last_result
        if result is None:
            self._reset_plot_items()
            return
        centers = (result.bin_edges[:-1] + result.bin_edges[1:]) / 2
        if isinstance(result, PairCorrelation):
            # Bins without control counts have g = NaN; leave them out rather than hand
            # pyqtgraph an array it cannot compute bounds for (all NaN when no event has a
            # partner, e.g. a dataset with too few multiple events). On a log axis g = 0
            # cannot be shown either.
            keep = np.isfinite(result.g)
            if self._log_active():
                keep &= result.g > 0
            x, g = centers[keep], result.g[keep]
            err = np.nan_to_num(result.g_err[keep], nan=0.0, posinf=0.0, neginf=0.0)
            self._curve.setData(x, g)
            if self._log_active():
                y = np.log10(g)
                floor = self._log_floor(result)
                low = np.maximum(g - err, floor)  # a bar reaching 0 or below runs to the floor
                self._error_bars.setData(
                    x=x, y=y, top=np.log10(g + err) - y, bottom=y - np.log10(low), beam=0.0
                )
            else:
                self._error_bars.setData(x=x, y=g, top=err, bottom=err, beam=0.0)
            # The data export (issue #56): the error in data units with the curve; the error bars
            # themselves are drawn in log10 coordinates on the log axis. Every bin with a g, also
            # g = 0, which the log axis cannot draw (issue #118).
            finite = np.isfinite(result.g)
            annotate_export(
                self._curve, name="g(r)", x=centers[finite], y=result.g[finite],
                columns={"error": np.nan_to_num(result.g_err[finite], nan=0.0, posinf=0.0, neginf=0.0)},
            )  # fmt: skip
            annotate_export(self._error_bars, exclude=True)
            excluded = result.n_events_without_partner
            self._exclusion_label.setVisible(excluded > 0)
            if excluded > 0:
                in_range = (
                    ""
                    if result.multiplicity_range is None
                    else f" of multiplicity {_format_multiplicity_range(result.multiplicity_range)}"
                )
                self._exclusion_label.setText(
                    f"{format_number(excluded, grouped=True)} multiple {'event' if excluded == 1 else 'events'}{in_range} "
                    f"({format_number(result.n_pairs_excluded, grouped=True)} ion pairs) had "
                    "no partner of the same multiplicity within the window and "
                    f"{'is' if excluded == 1 else 'are'} excluded "
                    "from both distributions."
                )
        else:
            self._exclusion_label.setVisible(False)
            floor = self._density_floor(result)
            for curve, density in (
                (self._multiple_curve, result.multiple_density),
                (self._single_curve, result.single_density),
            ):
                density = np.nan_to_num(density, nan=0.0, posinf=0.0, neginf=0.0)
                # On the log axis an empty bin sits at the common floor, the axis's lower edge,
                # instead of 0 (log10 -> -inf) or NaN.
                shown = np.maximum(density, floor) if self._log_active() else density
                curve.setData(result.bin_edges, shown)
                # The data export writes the densities as computed, an empty bin as 0, not the floor
                # it is drawn at (issue #118).
                annotate_export(curve, y=density)
            ranged = (
                ""
                if result.multiplicity_range is None
                else f", multiplicity {_format_multiplicity_range(result.multiplicity_range)}"
            )
            self._legend.getLabel(self._multiple_curve).setText(
                f"Within multiple events{ranged} ({format_number(result.n_multiple_pairs, grouped=True)} pairs)"
            )
            self._legend.getLabel(self._single_curve).setText(
                f"Successive single hits, N \u2264 {result.max_pulse_gap} "
                f"({format_number(result.n_single_pairs, grouped=True)} pairs)"
            )

    def _on_failed(self, message: str) -> None:
        self._error_banner.show_error("Failed to compute pair correlation", message)

    def _is_y_auto(self, spin: QDoubleSpinBox) -> bool:
        return spin.value() <= spin.minimum()

    def _auto_y_upper(self, result) -> float:
        if isinstance(result, PairCorrelation):
            upper = result.g + result.g_err
            finite_upper = upper[np.isfinite(upper)]
            return max(float(np.max(finite_upper)) * 1.1, 1.1) if finite_upper.size else 2.0
        densities = np.concatenate([result.multiple_density, result.single_density])
        finite = densities[np.isfinite(densities)]
        return float(np.max(finite)) * 1.1 if finite.size and np.max(finite) > 0 else 1.0

    def _apply_ranges(self) -> None:
        """Set the plot's visible range from `self._last_result`, the zoom and the y-min/y-max fields.

        Called after every recompute, log toggle, field edit and reset. The zoom and the fields
        are only cleared by an explicit reset, a mode switch or a new dataset, so a recompute
        (bin width, window, N) keeps whatever range the user chose.

        x is the mouse zoom (`_zoom_x`) if there is one, else the full bin-edge range. y is the
        mouse zoom (`_zoom_y`) if there is one, else the fields: each y bound is
        `Y_RANGE_SENTINEL` ("auto") unless the user set it explicitly; the auto lower bound is
        always 0 (neither g(r) nor a density is ever negative), the auto upper bound is
        `_auto_y_upper`'s fit to the current data. Padding is only added when *both* bounds
        are auto -- an explicitly pinned bound must be exact, and padding only the auto side
        of a mixed pair would need an asymmetric padding pyqtgraph's `setYRange` has no way to
        express in one call.

        On the log axis the view range is log10 of these values. A zoom or field bound <= 0
        (e.g. after panning below 0 on the linear axis) cannot be shown there and falls back
        to the auto bound, and so does an upper bound at or below the lower one.
        """
        result = self._last_result
        if result is None:
            return

        view_box = self._plot.getViewBox()
        if self._zoom_x is not None:
            view_box.setXRange(*self._zoom_x, padding=0.0)
        else:
            view_box.setXRange(float(result.bin_edges[0]), float(result.bin_edges[-1]), padding=0.02)

        if self._zoom_y is not None:
            pinned_lo, pinned_hi = self._zoom_y
            padding = 0.0
        else:
            pinned_lo = None if self._is_y_auto(self._y_min_spin) else self._y_min_spin.value()
            pinned_hi = None if self._is_y_auto(self._y_max_spin) else self._y_max_spin.value()
            padding = 0.02 if (pinned_lo is None and pinned_hi is None) else 0.0

        if self._log_active():
            if isinstance(result, PairCorrelation):
                auto_lo = self._log_floor(result)
                upper = result.g + np.nan_to_num(result.g_err)
                finite = upper[np.isfinite(upper) & (upper > 0)]
                auto_hi = float(np.max(finite)) * 1.5 if finite.size else 10.0
            else:
                densities = np.concatenate([result.multiple_density, result.single_density])
                positive = densities[np.isfinite(densities) & (densities > 0)]
                auto_lo = self._density_floor(result)
                auto_hi = 1.5 * float(np.max(positive)) if positive.size else 1.0
                # No padding below: empty bins sit exactly at the floor, the axis's lower edge.
                padding = 0.0
            lo = auto_lo if pinned_lo is None or pinned_lo <= 0 else pinned_lo
            hi = auto_hi if pinned_hi is None or pinned_hi <= lo else pinned_hi
            if hi <= lo:  # a pinned lower bound above the auto upper one
                hi = lo * 10.0
            view_box.setYRange(np.log10(lo), np.log10(hi), padding=padding)
            return
        y_lo = 0.0 if pinned_lo is None else pinned_lo
        y_hi = self._auto_y_upper(result) if pinned_hi is None else pinned_hi
        view_box.setYRange(y_lo, y_hi, padding=padding)

    def _on_range_changed_manually(self, mask) -> None:
        """Remember the range a mouse zoom or pan left, for each axis it touched (`mask`), so
        the next recompute or log toggle restores it instead of the auto range. A touched y
        axis also sets both y fields to "auto": the zoom now decides y, not the fields."""
        (x_lo, x_hi), (y_lo, y_hi) = self._plot.getViewBox().viewRange()
        if mask[0]:
            self._zoom_x = (float(x_lo), float(x_hi))
        if mask[1]:
            self._set_y_fields_auto()
            if self._log_active():
                y_lo, y_hi = 10.0**y_lo, 10.0**y_hi
            self._zoom_y = (float(y_lo), float(y_hi))

    def _on_y_range_changed(self, *_args) -> None:
        # A field edit takes the y-axis over from a mouse zoom; x stays as it is.
        self._zoom_y = None
        self._apply_ranges()

    def _set_y_fields_auto(self) -> None:
        for spin in (self._y_min_spin, self._y_max_spin):
            spin.blockSignals(True)
            spin.setValue(spin.minimum())
            spin.blockSignals(False)

    def _clear_zoom(self) -> None:
        """Back to auto on both axes -- no mouse zoom, both y fields "auto" -- without redrawing."""
        self._zoom_x = None
        self._zoom_y = None
        self._set_y_fields_auto()

    def _reset_view(self) -> None:
        self._clear_zoom()
        self._apply_ranges()

    def _reset_x(self) -> None:
        self._zoom_x = None
        self._apply_ranges()

    def _reset_y(self) -> None:
        self._zoom_y = None
        self._set_y_fields_auto()
        self._apply_ranges()
